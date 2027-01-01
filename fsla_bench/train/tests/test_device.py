"""Explicit accelerator qualification. A missing native implementation is a visible blocker."""

from pathlib import Path

import pytest
import torch

from fsla_bench.train import checkpoint, evidence, learned
from fsla_bench.train.mqar import staged
from fsla_bench.train.studies import matrix


@pytest.mark.parametrize("method", ["fa4", "fla", "alt-16-g4"])
def test_device(method, tmp_path):
    files = list(Path("train").glob("data.*.pt"))
    mqar = staged(files)
    m = matrix()
    study = m["studies"]["device"]
    (slot,) = [s for s in study["roster"].values() if s["config"] == method]
    spec = m["runs"][slot["run"]]
    device = torch.device("cuda")
    for start in (0, 2):
        result = checkpoint.measure(
            spec,
            "fit",
            mqar,
            {"start": start, "end": start + 2},
            checkpoint.execution(device, Path(__file__), []),
            tmp_path / str(start + 2),
            tmp_path / "2" if start else None,
        )
        assert result["status"] == "ok", result.get("reason")
    model, _ = checkpoint.reload_model(tmp_path / "4" / "weights.pt", result, spec)
    split = study["tests"]["standard"]
    scores = mqar.score(model, split, study["window"], device)
    assert evidence.checked(split, study["window"], scores) is not None
    assert result["inventory"]["implementation"] == spec["model"]["blocks"][1]["implementation"]
    observation = learned.observe(model, mqar, split, device, result)
    execution = dict(result["execution"], datasets={p.name: checkpoint.describe(p) for p in files})
    record = dict(observation, checkpoint=result, split=split, execution=execution)
    learned.reconstruct(tmp_path / "input.pt", tmp_path / "4" / "weights.pt", record, spec, mqar, execution)
    assert observation["validation"]["status"] == "passed"
    launch = learned.prepare(tmp_path / "input.pt", record, spec["model"], device)
    assert learned.digest(launch()) == record["workload"]["output_digest"]
