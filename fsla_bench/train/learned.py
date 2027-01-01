"""Capture held-out operands outside timing. The public time boundary is one projected sequence mixer."""

import hashlib
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from fsla_bench.measure.tests.linear_reference import errors, screen

from .checkpoint import load, save
from .identity import key
from .loop import restore
from .model import output, sequence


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


def _query_blocks(x, heads, terms, rows):
    """Keep a single FP64 score plane within 512 MiB, including the expanded read terms."""
    width = max(1, 2**26 // (x.size(0) * heads * terms * x.size(1)))
    return rows.split(width)


def native_reference(layer, x, rows, shape):
    from fsla.execution.prefill import block_weights
    from fsla.ops.constants import READOUT_EPS
    from fsla.ops.produce import produce_prefill
    from fsla.routing.composition import compose

    r = layer.routing
    weights = layer._weights(x)
    wide = x.double()
    _, v, reads, writes = compose(wide, r, r.layout(), layer._weights(wide))
    terms = layer.read_terms
    structural = []
    for i, (q, k) in enumerate(zip(reads, writes, strict=True)):
        structural += histogram(q, "read", terms, i) + histogram(k, "write", 1, i)

    def selected(indices):
        scores = None
        for q, k in zip(reads, writes, strict=True):
            part = torch.einsum("brhgd,bthd->bhrtg", q[:, indices].unflatten(2, (-1, terms)), k)
            if scores is None:
                scores = part
            else:
                scores.mul_(part)
        scores = scores.sum(-1).masked_fill(torch.arange(x.size(1), device=x.device) > indices[:, None], 0)
        values = (scores @ v.transpose(1, 2)) / (scores.sum(-1, keepdim=True) + READOUT_EPS)
        return values.transpose(1, 2)[..., : layer.d_v].flatten(2)

    pieces = [selected(block) for block in _query_blocks(x, layer.num_heads, terms, rows)]
    result = torch.cat(pieces, dim=1) @ layer.state_dict()["o_proj.weight"].double().T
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


def reference(mixer, spec, x, rows):
    from fsla_bench.measure.tests.layer_reference import equations

    h, k, v = spec["heads"], spec["dk"], spec["dv"]
    method = spec["method"]
    if method == "cpu-reference":
        packed = mixer.qkv.weight.unflatten(0, (h, 3, v)).transpose(0, 1).flatten(0, 2).T
        weights = {"qkv": packed, "out": mixer.out.weight}
        method = "fa4"
    else:
        weights = dict(mixer.named_parameters())
    plan = {"heads": h, "kv_heads": h, "d_v": v, "d_k": k, "method": method}
    wide = x.double()
    weights = {n: w.double() for n, w in weights.items()}
    blocks = _query_blocks(x, h, 1, rows)
    return torch.cat([equations(plan, wide, weights, block.tolist()) for block in blocks], dim=1)


@torch.no_grad()
def observe(model, task, split, device, out, checkpoint):
    inputs, labels = task.data(split)
    x, y = inputs[: split["batch"]].to(device, dtype=torch.long), labels[: split["batch"]].to(device)
    captured = []

    def capture(module, args, result):
        captured.append((args[0].clone(), output(result).clone()))

    hook = model.mixer.register_forward_hook(capture)
    native = model.spec["method"] == "fsla"
    if native:
        from fsla.execution.prefill import _observe_execution
    try:
        with _observe_execution() if native else nullcontext() as plans:
            model(x, y != -100)
    finally:
        hook.remove()
    ((hidden, expected),) = captured
    torch.testing.assert_close(output(model.mixer(hidden)), expected, rtol=0, atol=0)
    rows = torch.where((y != -100).any(0))[0]
    if native:
        ((_, strategy, shape),) = plans
        plan = {"strategy": type(strategy).__name__, "parameters": asdict(strategy), "shape": asdict(shape)}
        wide, support = native_reference(model.mixer, hidden, rows, shape)
    else:
        plan = model.spec
        wide = reference(model.mixer, model.spec, hidden, rows)
        support = None
    validation = screen({"output": errors(expected[:, rows], wide)})
    validation.update(rows=rows.tolist(), boundary="isolated layer", oracle="fp64")
    identity = {
        "layer": 1,
        "mixer": model.spec,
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
        or identity["code"] != record["checkpoint"]["execution"]["code"]
        or identity["mixer"] != model["blocks"][1]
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
    restore(mixer, payload["state"])

    @torch.no_grad()
    def launch():
        return output(mixer(hidden))

    torch.testing.assert_close(launch(), expected, rtol=0, atol=0)
    return launch


def timed(cell, params):
    import json
    import sys

    from fsla_devtools.timing import Timed

    record = json.loads(Path("observation.json").read_text())
    if cell["case"] != record["source"]["target"] or params["run"] != record["attempt"]:
        raise ValueError("timing cell differs from the pinned observation")
    native = record["model"]["blocks"][1]["method"] == "fsla"
    if native != bool(params["native"]):
        raise ValueError("learned layer and candidate binding differ")
    if native:
        root = Path(params["native"]).absolute()
        manifest = json.loads((root / "measure/bundle.bundle.json").read_bytes())
        if manifest["digest"] != record["execution"]["candidate"]["digest"]:
            raise ValueError("learned layer and observed candidate differ")
        sys.path.insert(0, str(root))
    launch = prepare(Path("input.pt"), record, record["model"], "cuda")
    return Timed(
        launch=launch,
        built={
            "workload": record["workload"],
            "selection": record["selection"],
            "checkpoint": record["checkpoint"]["artifact"],
            "source": record["source"],
            "method": record["model"]["blocks"][1],
            "plan": record["plan"],
            "validation": record["validation"],
            "boundary": "isolated layer",
        },
    )
