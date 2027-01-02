"""Score independent splits with one verified checkpoint loaded per action."""

import json
import sys
from pathlib import Path

import torch
from fsla_devtools.results.artifacts import describe
from fsla_devtools.results.store import run_id

from . import checkpoint, mqar
from .identity import canonical, key


def _dataset_name(split):
    return f"data.{key(split)}.pt"


def score(action, prior, env, sources):
    stage = action["kind"]
    expected_split = {"validate": "validation", "evaluate": "test"}[stage]
    cases = action["cases"]
    outputs = action["outputs"]
    if not cases or cases.keys() != outputs.keys():
        raise ValueError("score cases and products differ")
    if any(case["split"]["split"] != expected_split for case in cases.values()):
        raise ValueError("wrong split for score stage")
    datasets = {Path(p).name: Path(p) for p in action["datasets"]}
    if len(datasets) != len(action["datasets"]) or datasets.keys() != {
        _dataset_name(case["split"]) for case in cases.values()
    }:
        raise ValueError("staged dataset set differs from score cases")
    ref = json.loads((prior / "record.json").read_bytes())
    if ref["status"] != "ok":
        raise ValueError("verified checkpoint is unavailable")
    weights = ref["checkpoint"]
    spec = action["spec"] if stage == "validate" else action["options"][weights["fit"]]
    device = torch.device(spec["device"])
    provenance = checkpoint.execution(device, env, sources)
    unsupported = ()
    if spec["model"]["blocks"][1]["method"] == "fsla":
        from fsla.execution.strategies import InfeasibleStrategy
        from fsla.ops._ext import KernelNotBuilt
        from fsla.ops.validation import BackwardNotImplemented
        from fsla.ops.window import window_of

        unsupported = (BackwardNotImplemented, KernelNotBuilt, InfeasibleStrategy)
        window = provenance["machine"]["window"] = window_of()
        if any(case["window"] != window for case in cases.values()):
            raise ValueError("different realized window")

    model, device = checkpoint.reload_model(prior / "weights.pt", weights, spec)
    provenance["score_worker"] = "shared-checkpoint/v1"
    descriptors = {name: describe(path) for name, path in datasets.items()}
    for name, case in cases.items():
        split, window = case["split"], case["window"]
        dataset = _dataset_name(split)
        descriptor = descriptors[dataset]
        execution = dict(provenance, datasets={dataset: {"sha256": descriptor["sha256"], "bytes": descriptor["bytes"]}})
        row = {
            "schema": "training-result/v1",
            "stage": stage,
            "fit": weights["fit"],
            "attempt": run_id(),
            "execution": execution,
            "checkpoint": weights,
            "selection": ref.get("selection"),
            "split": split,
            "window": window,
            "observation": key([stage, weights["artifact"], execution, split, window]),
            "status": "ok",
        }
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            row["counts"] = mqar.staged([datasets[dataset]]).score(model, split, device)
        except unsupported as exc:
            row.update(status="unsupported", reason=str(exc))
        except FloatingPointError as exc:
            row.update(status="failed", reason=str(exc))
        if device.type == "cuda":
            row["peak_allocated"] = torch.cuda.max_memory_allocated(device)
        out = Path(outputs[name])
        out.mkdir(exist_ok=True)
        (out / "record.json").write_text(canonical(row))


if __name__ == "__main__":
    action = json.loads(Path(sys.argv[1]).read_bytes())
    if "jit" in action:
        from fsla_devtools.timing.session import jit_environment

        jit_environment(*action["jit"])
    score(action, Path(sys.argv[3]), Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]])
