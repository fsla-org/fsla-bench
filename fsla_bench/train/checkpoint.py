"""Portable final weights and auditable training execution. Private update state never enters a record."""

import json
import platform
from pathlib import Path

import torch
from fsla_devtools.results.artifacts import describe
from fsla_devtools.results.store import run_id

from . import loop
from .identity import canonical, key
from .model import Backbone


def execution(device, env, sources):
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("the requested CUDA device is unavailable")
        machine = {
            "name": torch.cuda.get_device_name(device),
            "sm": list(torch.cuda.get_device_capability(device)),
            "cuda": torch.version.cuda,
            "window": None,
        }
    else:
        torch.set_num_threads(1)
        machine = {"name": platform.machine(), "threads": torch.get_num_threads()}
    native = [json.loads(p.read_bytes()) for p in sources if p.name == "bundle.bundle.json"]
    return {
        "candidate": {"stamp": native[0]["stamp"], "digest": native[0]["digest"]} if native else None,
        "device": device.type,
        "machine": machine,
        "torch": str(torch.__version__),
        "env": describe(env)["sha256"],
        "code": key({str(p): describe(p)["sha256"] for p in sources}),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def save(path, content):
    with path.open("wb") as f:
        torch.save(content, f)
    return describe(path)


def load(path, descriptor):
    if describe(path) != descriptor:
        raise ValueError("artifact identity differs")
    return torch.load(path, map_location="cpu", weights_only=True)


def construct(spec):
    device = torch.device(spec["device"])
    loop.seed_all(spec["recipe"]["seed"], device)
    model = Backbone(spec["model"], spec["train"]["vocab"]).to(device)
    return model, device


def reload_model(path, receipt, spec):
    weights = load(path, receipt["artifact"])
    if (
        receipt["fit"] != key(spec)
        or weights["schema"] != "weights/v1"
        or weights["fit"] != key(spec)
        or weights["step"] != spec["recipe"]["updates"]
        or weights["step"] != receipt["step"]
        or weights["model"] != spec["model"]
        or weights["vocab"] != spec["train"]["vocab"]
    ):
        raise ValueError("wrong final checkpoint")
    model, device = construct(spec)
    loop.restore(model, weights["state"])
    if model.inventory != receipt["inventory"]:
        raise ValueError("model geometry differs")
    return model.eval(), device


def chunk(spec, task, start, end, out, execution, prior=None):
    model, device = construct(spec)
    attempt = run_id()
    previous = None
    if prior:
        metadata = json.loads((prior / "record.json").read_bytes())
        if metadata["status"] != "ok":
            return metadata
        previous = load(prior / "resume.pt", metadata["resume"])
        attempt = metadata["attempt"]
    before = {n: p.detach().clone() for n, p in model.mixer.named_parameters()}
    record = {
        "schema": "training-result/v1",
        "stage": "fit",
        "fit": key(spec),
        "spec": spec,
        "attempt": attempt,
        "execution": execution,
        "inventory": model.inventory,
    }
    state = loop.fit(model, task, spec, device, start, end, previous, provenance=execution)
    changed = [n for n, p in model.mixer.named_parameters() if not torch.equal(before[n], p)]
    if not changed or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("mixer unchanged or nonfinite model")
    record.update(status="ok", step=end, history=state["history"], changed=changed)
    if prior:
        record["predecessor"] = metadata["resume"]["sha256"]
    if end == spec["recipe"]["updates"]:
        record["artifact"] = save(
            out / "weights.pt",
            {
                "schema": "weights/v1",
                "fit": key(spec),
                "model": spec["model"],
                "vocab": spec["train"]["vocab"],
                "step": end,
                "state": {k: v.detach().cpu() for k, v in state["model"].items()},
            },
        )
    else:
        record["resume"] = save(out / "resume.pt", state)
    return record


def measure(spec, stage, task, action, execution, out, prior=None):
    """Incomplete collection can be recorded. Infrastructure and programming errors propagate."""
    out.mkdir(exist_ok=True)
    device = torch.device(spec["device"])
    unsupported = ()
    native = spec["model"]["blocks"][1]["method"] == "fsla"
    if native:
        from fsla.execution.strategies import InfeasibleStrategy
        from fsla.ops._ext import KernelNotBuilt
        from fsla.ops.validation import BackwardNotImplemented
        from fsla.ops.window import window_of

        unsupported = (BackwardNotImplemented, KernelNotBuilt, InfeasibleStrategy)
        execution["machine"]["window"] = window_of()
    row = {
        "schema": "training-result/v1",
        "stage": stage,
        "fit": key(spec),
        "attempt": run_id(),
        "execution": execution,
    }
    try:
        if stage == "fit":
            row = chunk(spec, task, action["start"], action["end"], out, execution, prior)
        else:
            ref = json.loads((prior / "record.json").read_bytes())
            if ref["status"] != "ok":
                row.update(status=ref["status"], reason=ref["reason"])
            else:
                checkpoint = ref["checkpoint"]
                model, device = reload_model(prior / "weights.pt", checkpoint, spec)
                split = action["split"]
                window = action["window"]
                if native and window != execution["machine"]["window"]:
                    raise ValueError("different realized window")
                row.update(
                    checkpoint=checkpoint,
                    selection=ref.get("selection"),
                    split=split,
                    window=window,
                    observation=key([stage, checkpoint["artifact"], execution, split, window]),
                    status="ok",
                )
                if stage == "routing":
                    from .learned import observe

                    row.update(observe(model, task, split, device, out, checkpoint))
                else:
                    if split["split"] != ("validation" if stage == "validate" else "test"):
                        raise ValueError("wrong split")
                    row["counts"] = task.score(model, split, window, device)
    except unsupported as exc:
        row.update(status="unsupported", reason=str(exc))
    except FloatingPointError as exc:
        row.update(status="failed", reason=str(exc))
    if device.type == "cuda":
        row["peak_allocated"] = torch.cuda.max_memory_allocated(device)
    (out / "record.json").write_text(canonical(row))
    return row


if __name__ == "__main__":
    import sys

    from . import mqar

    action = json.loads(Path(sys.argv[1]).read_text())
    spec = action.get("spec")
    if spec is None:
        identity = json.loads((Path(sys.argv[3]) / "record.json").read_bytes())["checkpoint"]["fit"]
        spec = action["options"][identity]
    provenance = execution(torch.device(spec["device"]), Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]])
    measure(
        spec, action["stage"], mqar, action, provenance, Path(sys.argv[2]), Path(sys.argv[3]) if sys.argv[3] else None
    )
