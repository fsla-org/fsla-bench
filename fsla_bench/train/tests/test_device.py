"""Explicit accelerator qualification. A missing native implementation is a visible blocker."""

from pathlib import Path

import pytest
import torch

from fsla_bench.train import checkpoint, evidence, learned
from fsla_bench.train.mqar import staged
from fsla_bench.train.studies import matrix


@pytest.mark.parametrize("method", ["fa4", "alt-16-g1"])
def test_device(method, tmp_path, monkeypatch):
    files = list(Path("train").glob("data.*.pt"))
    mqar = staged(files)
    m = matrix()
    study = m["studies"]["device"]
    (slot,) = [s for s in study["roster"].values() if s["config"] == method]
    spec = m["runs"][slot["run"]]
    device = torch.device("cuda")
    snapshots = []
    if method == "alt-16-g1":
        construct = checkpoint.construct

        def watch(spec):
            model, dev = construct(spec)
            model.register_forward_pre_hook(lambda module, _: snapshots.append(module.mixer.route_W.detach().clone()))
            return model, dev

        monkeypatch.setattr(checkpoint, "construct", watch)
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
        if snapshots and start == 0:
            saved = checkpoint.load(tmp_path / "2" / "resume.pt", result["resume"])
            resumed = next(v for k, v in saved["model"].items() if k.endswith(".route_W"))
    if method == "alt-16-g1":
        first, updated, restored, _ = snapshots
        n = (first.shape[1] - 2) // 2
        assert not torch.equal(first[:, :n], first[:, n:2 * n])
        assert not torch.equal(first[:, -2], first[:, -1])
        assert not torch.equal(updated[:, :n], updated[:, n:2 * n])
        assert torch.equal(restored.cpu(), resumed)
        monkeypatch.setattr(checkpoint, "construct", construct)
    model, _ = checkpoint.reload_model(tmp_path / "4" / "weights.pt", result, spec)
    split = study["tests"]["standard"]
    scores = mqar.score(model, split, device)
    assert evidence.checked(split, scores) is not None
    assert result["inventory"]["implementation"] == spec["model"]["blocks"][1]["implementation"]
    observation = learned.observe(model, mqar, split, device, result)
    execution = dict(result["execution"], datasets={p.name: checkpoint.describe(p) for p in files})
    record = dict(observation, checkpoint=result, split=split, execution=execution)
    learned.reconstruct(tmp_path / "input.pt", tmp_path / "4" / "weights.pt", record, spec, mqar, execution)
    assert observation["validation"]["status"] == "passed"
    launch = learned.prepare(tmp_path / "input.pt", record, spec["model"], device)
    validation = record["validation"]
    assert validation["errors"]["isolated"]["passed"]
    assert torch.isfinite(launch()).all()
