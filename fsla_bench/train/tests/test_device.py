"""Explicit accelerator qualification. A missing native implementation is a visible blocker."""

from pathlib import Path

import pytest
import torch

from fsla_bench.train import checkpoint, evidence, mqar
from fsla_bench.train.studies import matrix


@pytest.mark.parametrize("method", ["attention", "linear", "alt-16-g4"])
def test_device(method, tmp_path):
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
