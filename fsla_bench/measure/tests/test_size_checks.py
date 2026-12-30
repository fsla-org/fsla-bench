"""Check reference selection and bounded causal arithmetic without a GPU."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.cells.form import Cell

from fsla_bench.measure import linear
from fsla_bench.measure.tests import size_checks
from fsla_bench.measure.tests.linear_reference import reference
from fsla_bench.measure.tests.test_forward_attention import _cpu


def test_registered_workloads():
    centre = list(size_checks._members("centre"))
    extremes = list(size_checks._members("extremes"))
    assert len(centre) == 3 and len(extremes) == 9
    assert all(spec.tokens == 65536 and params["scope"] == "layer" for _, _, spec, params in centre)
    assert {p["dk"] for _, _, _, p in centre + extremes if "dk" in p} == {256, 4096}
    assert {(p["scope"], spec.H) for _, _, spec, p in extremes if spec.tokens == 65536 and "kv_heads" in p} == {
        (scope, heads) for scope in ("layer", "op") for heads in (4, 64)
    }
    assert {p["scope"] for _, _, spec, p in extremes if spec.tokens == 1 and p["context"] == 1048576} == {
        "layer", "projected"
    }
    assert {(p["scope"], p["retain"], spec.H, p["kv_heads"]) for _, _, spec, p in extremes
            if spec.tokens == 1048576} == {("layer", 0, 16, 4), ("layer", 1, 16, 4)}
    assert size_checks._rows(1) == [0]
    split = list(size_checks._members("splits"))
    assert {(p["dk"], p["segment"]) for _, _, _, p in split} == {(65536, 8192), (1048576, 512)}


def test_single_term_lengths_are_square_four_head_layer_checks():
    lengths = list(size_checks._members("one_term_lengths"))
    assert {spec.tokens for _, _, spec, _ in lengths} == {1 << i for i in range(12, 21) if i != 16}
    for _, requests, spec, params in lengths:
        assert spec.H == params["kv_heads"] == 4
        assert params["scope"] == "layer" and not params["retain"]
        assert all(r["terms"] == 1 and r["context"] == 0 for r in requests)


def test_supplemental_checks_use_the_longest_prefix_and_registered_shape():
    cases = [r for _, requests, _, _ in size_checks._members("variations") for r in requests]
    assert {r["tokens"] for r in cases if r["context"] == 1048576} == {128, 256, 1024, 4096}
    assert {r["batch"] for r in cases} == {1, 4, 16}
    assert {r["terms"] for r in cases} == {2, 4, 8}


def test_linear_samples_cross_key_blocks():
    spec = Cell(kind="qkv", seed=19, tokens=1033, H=2, dv=4, B=2)
    plan = linear.prefill_plan(spec, {"dk": 8, "hidden": 16, "scope": "layer"})
    subject = linear._Prefill(plan, "cpu")
    rows = size_checks._rows(spec.tokens)
    assert rows == [0, 63, 64, 516, 1023, 1024, 1032]
    expected = reference(subject)[0]
    torch.testing.assert_close(size_checks._linear_rows(subject, rows), expected[:, rows])
    sampled = size_checks._rows(1033, 257)
    assert {256, 257, 1027, 1028} <= set(sampled)
    actual = size_checks._linear_rows(subject, sampled, token_tile=177, feature_tile=3)
    torch.testing.assert_close(actual, expected[:, sampled])


@pytest.mark.parametrize("retain", [0, 1])
def test_fa4_sampled_checks_use_real_launch_and_validate_shape(monkeypatch, retain):
    _cpu(monkeypatch)
    spec = Cell(kind="qkv", seed=11, tokens=73, H=4, dv=64, B=2)
    params = {"impl": "FA4", "native": 1, "scope": "layer", "hidden": 32, "kv_heads": 2, "retain": retain}
    request = {"right": "reference", "reference_seed": spec.seed, "scope": "layer", "family": "fa4", "batch": 2,
               "context": 0, "tokens": 73,
               "subject": "layer_prefill_retaining" if retain else "layer_prefill_stateless", "retained": bool(retain),
               "heads": 2, "terms": 2, "d_v": 64, "hidden": 32}
    row = size_checks._check([request], spec, params)
    assert row["status"] == "passed" and row["rows"] == [0, 36, 63, 64, 72]
    assert set(row["errors"]) == ({"output", "k", "v"} if retain else {"output"})
    with pytest.raises(ValueError, match="registered workload"):
        size_checks._check([dict(request, tokens=72)], spec, params)
