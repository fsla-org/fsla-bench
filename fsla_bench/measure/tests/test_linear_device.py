"""The pinned kernels and library layer on B200, with FP64 diagnostics kept outside graph capture."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from fsla_devtools.cells.form import Cell

from fsla_bench.measure import linear
from fsla_bench.measure.tests.linear_reference import check_output, recurrence, reference, screen


def _record(name, plan, checks):
    report = {"built": plan, "exact_checks": True, **screen(checks)}
    path = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"]) / f"{name}.json"
    path.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")
    return report


CASES = [(scope, segment, retain, 1025) for scope, segment in (
    ("op", 0), ("projected", 0), ("layer", 0), ("projected", 1024), ("layer", 1024))
    for retain in (False, True)]
CASES += [(scope, 1024, False, 2048) for scope in ("projected", "layer")]
NUMERICAL_CASES = {f"{scope}-{segment}-{int(retain)}-{tokens}" for scope, segment, retain, tokens in CASES}
NUMERICAL_CASES.update(("long-controlled", "long-seeded"))


@pytest.mark.parametrize("scope,segment,retain,tokens", CASES)
def test_replay_and_continuation(monkeypatch, scope, segment, retain, tokens):
    cell = Cell(kind="qkv", seed=7401, tokens=tokens, H=2, dv=16, B=2)
    params = {"scope": scope, "dk": 16, "hidden": 64, "segment": segment, "retain": int(retain)}
    with torch.cuda.stream(torch.cuda.Stream()):
        entry = linear.fla_linear(cell, params)
        subject = entry.launch.__self__
        original = reference(subject)
        checks = {}
        if segment:
            # Observe the actual handoff outside capture. Keep the replayed graph free of probes.
            handoffs = []
            with monkeypatch.context() as probe:
                probe.setattr(subject, "_check", handoffs.append)
                eager = entry.launch()
            prefix = check_output(eager[:, :segment], handoffs[0], reference(subject, stop=segment))
            checks.update({"boundary_" + k: v for k, v in prefix.items()})
            if retain:
                entry.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = entry.launch()
        graph.replay()
        first = out.clone()
        checks.update(check_output(first, subject.state, original, late=True))
        if retain:
            assert entry.built["state_bytes"] == entry.built["state_storage_bytes"] == 2 * 2 * 16 * (4 * 16 + 2)
            # Change contents at the same address. The graph must consume the previous replay's state.
            operand = subject.qkv[2] if scope == "op" else subject.x
            operand[:, :1].neg_()
            graph.replay()
            chain = reference(subject, original[1])
            checks.update({"next_" + k: v for k, v in check_output(out, subject.state, chain).items()})
            operand[:, :1].neg_()
            entry.reset()
        else:
            assert entry.reset is None and entry.built["state_bytes"] == 0
        graph.replay()
        torch.testing.assert_close(out, first, rtol=0, atol=0)
        report = _record(f"{scope}-{segment}-{int(retain)}-{tokens}", entry.built, checks)
        assert report["status"] == "passed", report


@pytest.mark.parametrize("controlled", [True, False])
def test_long_continuation_diagnostic(controlled):
    """A diagnostic of the pinned BF16 handoff. Publication requires passing both records, even if pytest succeeds."""
    cell = Cell(kind="qkv", seed=7401, tokens=65536, H=1, dv=16)
    plan = linear.prefill_plan(cell, {"scope": "projected", "hidden": 32, "dk": 16, "segment": 1024, "retain": 1})
    subject = linear._Prefill(plan, "cuda")
    if controlled:
        plan = dict(plan, feature_source="controlled")
        # Exactly 1.125 in every K feature. Each segment adds exactly 1152 before the z handoff rounds.
        subject.x.zero_()[:, :, 0] = 1
        for weight, value in zip(subject.weights, (0.0, 0.125, 1.0), strict=True):
            weight.zero_()[:, 0] = value
    y = subject.launch()
    expected = reference(subject)
    checks = check_output(y, subject.state, expected, late=True)
    # Append a fresh token via the library's recurrent path.
    qkv = tuple(torch.ones(1, 1, 1, 16, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    next_y, next_state = linear._attention(qkv, subject.state, True)
    next_expected = recurrence(*qkv, expected[1])
    checks.update({"next_" + k: v for k, v in check_output(next_y, next_state, next_expected).items()})
    name = "long-controlled" if controlled else "long-seeded"
    report = _record(name, plan, {f"{name}.{key}": value for key, value in checks.items()})
    if controlled:
        assert expected[1][1].min().item() == 73728
    assert all(not c["nonfinite"] for c in checks.values()), report
