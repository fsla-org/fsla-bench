"""Capture held-out operands outside timing. The public time boundary is one projected sequence mixer."""

import hashlib
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from fsla_bench.measure.tests.linear_reference import errors, screen

from .checkpoint import load, save
from .identity import key
from .model import sequence


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def histogram(rows, side, terms, level, offset=0):
    counts = rows.count_nonzero(-1).flatten(0, 1)
    return [
        {
            "layer": 1,
            "writer": offset + i // terms,
            "side": side,
            "term": i % terms if side == "read" else None,
            "level": level,
            "active": int(counts[:, i].sum()),
            "samples": len(counts),
        }
        for i in range(counts.shape[-1])
    ]


def native_reference(mixer, x, rows, shape):
    from fsla.execution.prefill import block_weights
    from fsla.ops.constants import READOUT_EPS
    from fsla.ops.produce import produce_prefill
    from fsla.routing.composition import compose

    layer = mixer.layer
    r = layer.routing
    weights = layer._weights(x)
    wide = x.double()
    _, v, reads, writes = compose(wide, r, r.layout(), layer._weights(wide))
    terms = layer.read_terms
    scores = None
    structural = []
    for i, (q, k) in enumerate(zip(reads, writes, strict=True)):
        structural += histogram(q, "read", terms, i) + histogram(k, "write", 1, i)
        part = torch.einsum("brhgd,bthd->bhrtg", q[:, rows].unflatten(2, (-1, terms)), k)
        scores = part if scores is None else scores * part
    scores = scores.sum(-1).masked_fill(torch.arange(x.size(1), device=x.device) > rows[:, None], 0)
    result = (scores @ v.transpose(1, 2)) / (scores.sum(-1, keepdim=True) + READOUT_EPS)
    result = result.transpose(1, 2)[..., : layer.d_v].flatten(2) @ layer.state_dict()["o_proj.weight"].double().T
    encoded = []
    for block in shape.blocks(x.size(0), layer.num_heads):
        projection = block_weights(weights, block, layer.op_d_v)
        for start, end in shape.bounds(x.size(1)):
            part = x[slice(*block.batch), start:end]
            routes, _, _, _ = produce_prefill(part, r, projection, whole_tiles=True)
            for side, g in (("read", terms), ("write", 1)):
                for i in range(len(writes)):
                    values = routes.rows(i, side)[:, : end - start]
                    encoded.extend(
                        dict(row, start=start, end=end, batch=list(block.batch))
                        for row in histogram(values, side, g, i, block.heads[0])
                    )
    return result, {"structural_fp64": structural, "encoded": encoded, "executed_work": None}


def reference(mixer, x, rows):
    p = mixer.spec
    q, k, v = (
        F
        .linear(x.double(), mixer.qkv.weight.double())
        .unflatten(-1, (p["heads"], -1))
        .transpose(1, 2)
        .split((p["dk"], p["dk"], p["dv"]), -1)
    )
    future = torch.arange(x.size(1), device=x.device) > rows[:, None]
    if p["method"] == "attention":
        weights = (q[:, :, rows] @ k.transpose(-1, -2) / p["dk"] ** 0.5).masked_fill(future, -torch.inf).softmax(-1)
    else:
        weights = ((F.elu(q[:, :, rows]) + 1) @ (F.elu(k) + 1).transpose(-1, -2)).masked_fill(future, 0)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(p["epsilon"])
    return (weights @ v).transpose(1, 2).flatten(2) @ mixer.out.weight.double().T


@torch.no_grad()
def observe(model, task, split, device, out, checkpoint):
    inputs, labels = task.data(split)
    x, y = inputs[: split["batch"]].to(device), labels[: split["batch"]].to(device)
    captured = []

    def capture(module, args, result):
        captured.append((args[0].clone(), result.clone()))

    hook = model.mixer.register_forward_hook(capture)
    native = hasattr(model.mixer, "layer")
    if native:
        from fsla.execution.prefill import _observe_execution
    try:
        with _observe_execution() if native else nullcontext() as plans:
            model(x, y != -100)
    finally:
        hook.remove()
    ((hidden, expected),) = captured
    torch.testing.assert_close(model.mixer(hidden), expected, rtol=0, atol=0)
    rows = torch.where((y != -100).any(0))[0]
    if native:
        ((_, strategy, shape),) = plans
        plan = {"strategy": type(strategy).__name__, "parameters": asdict(strategy), "shape": asdict(shape)}
        wide, support = native_reference(model.mixer, hidden, rows, shape)
    else:
        plan = model.mixer.spec
        wide = reference(model.mixer, hidden, rows)
        support = None
    validation = screen({"output": errors(expected[:, rows], wide)})
    validation.update(rows=rows.tolist(), boundary="isolated layer", oracle="fp64")
    identity = {
        "layer": 1,
        "examples": list(range(len(x))),
        "shape": list(hidden.shape),
        "precision": str(hidden.dtype),
        "input_digest": digest(hidden),
        "output_digest": digest(expected),
        "split": key(split),
        "weights": checkpoint["artifact"]["sha256"],
        "code": checkpoint["execution"]["code"],
    }
    artifact = save(
        out / "input.pt",
        {
            "schema": "learned-input/v1",
            "identity": identity,
            "state": {k: t.detach().cpu() for k, t in model.mixer.state_dict().items()},
            "hidden": hidden.cpu(),
            "expected": expected.cpu(),
        },
    )
    return {"workload": identity, "operand": artifact, "support": support, "plan": plan, "validation": validation}


def cell(name, **params):
    return dict(name=name, **params)


def prepare(path, record, model, device):
    payload = load(path, record["operand"])
    identity = record["workload"]
    if (
        payload["schema"] != "learned-input/v1"
        or payload["identity"] != identity
        or identity["weights"] != record["checkpoint"]["artifact"]["sha256"]
        or identity["split"] != key(record["split"])
        or identity["layer"] != 1
        or record["validation"]["status"] != "passed"
    ):
        raise ValueError("wrong or unvalidated layer artifact")
    hidden = payload["hidden"].to(device)
    expected = payload["expected"].to(device)
    if (
        digest(hidden) != identity["input_digest"]
        or list(hidden.shape) != identity["shape"]
        or str(hidden.dtype) != identity["precision"]
        or digest(expected) != identity["output_digest"]
    ):
        raise ValueError("operand bytes differ")
    mixer = sequence(model["width"], model["blocks"][1]).eval().to(device)
    mixer.load_state_dict(payload["state"], strict=True)

    @torch.no_grad()
    def launch():
        return mixer(hidden)

    torch.testing.assert_close(launch(), expected, rtol=0, atol=0)
    return launch


def timed(cell, params):
    import json
    import sys

    from fsla_devtools.timing import Timed

    record = json.loads(Path("observation.json").read_text())
    if cell["case"] != record["source"]["target"] or params["run"] != record["attempt"]:
        raise ValueError("timing cell differs from the pinned observation")
    if params["native"]:
        sys.path.insert(0, str(Path(params["native"]).absolute()))
    launch = prepare(Path("input.pt"), record, record["model"], "cuda")
    return Timed(
        launch=launch,
        built={
            "workload": record["workload"],
            "selection": record["selection"],
            "checkpoint": record["checkpoint"]["artifact"],
            "source": record["source"],
            "method": record["model"]["blocks"][1],
            "validation": record["validation"],
            "boundary": "isolated layer",
        },
    )
