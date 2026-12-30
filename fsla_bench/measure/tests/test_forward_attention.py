"""FA4 causal GQA and append, from the stored operands through each measured boundary."""
from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path

import pytest
import torch
from fsla_devtools.cells.form import Cell

from fsla_bench.measure import attention


def _oracle(query, keys, values, prefix, rows):
    """Work one KV head at a time. The attention implementation never supplies the mask or the group mapping."""
    batch, heads, _, dv = query.shape
    group = heads // keys.shape[1]
    output = query.new_empty(batch, heads, len(rows), dv, dtype=torch.float64)
    for h in range(keys.shape[1]):
        for i, r in enumerate(rows):
            stop = prefix + r + 1
            target = slice(h * group, (h + 1) * group)
            q = query[:, target, r].double()
            logits = (q @ keys[:, h, :stop].double().transpose(-1, -2)) * (dv ** -0.5)
            output[:, target, i] = logits.softmax(-1) @ values[:, h, :stop].double()
    return output


def _grade(actual, reference):
    """Provisional BF16 screen per component. Keep max error visible, including around cancellation zeros."""
    delta = actual.double() - reference
    nonfinite = int((~torch.isfinite(delta)).sum())
    if nonfinite:
        return {"passed": False, "nonfinite": nonfinite, "max_abs": None, "error_sq": None, "reference_sq": None}
    assert actual.shape == reference.shape
    passed = bool(delta.norm() <= 0.01 * reference.norm())  # zero requires an exact zero
    return {"passed": passed, "max_abs": delta.abs().max().item(), "error_sq": delta.square().sum().item(),
            "reference_sq": reference.square().sum().item(), "nonfinite": 0}


def _validate(launch, prefix, heads, kv_heads, dv, cache, operands, weights, *, report, rows=None):
    q, k, v = operands
    x, w, output = weights
    if x is not None:
        b, count, _ = x.shape
        packed = x.double() @ w.double()
        q, k, v = (z.reshape(b, count, -1, dv).transpose(1, 2) for z in
                   packed.split((heads * dv, kv_heads * dv, kv_heads * dv), dim=-1))
    elif k is None:
        k, v = cache
    # Op operands can alias the caller's buffers. Freeze the inputs before any warmup or replay.
    ready = () if x is not None else tuple((t, t.clone()) for t in (q, k, v))
    b, _, count, _ = q.shape
    rows = list(range(count)) if rows is None else rows
    writes = cache[0] is not None and (x is not None or operands[1] is not None)
    if writes:
        old = [z[:, :, :prefix].clone() for z in cache]
        for z in cache:
            z[:, :, prefix:].fill_(float("nan"))
    if q.is_cuda:
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = launch()
        if writes:
            for z in cache:
                z[:, :, prefix:].fill_(float("nan"))
        graph.replay()
    else:
        result = launch()
    if not all(bool(part.isfinite().all()) for part in result.split(4096, dim=1 if output is not None else 2)):
        raise ValueError("nonfinite FA4 output")
    for actual, original in ready:
        assert torch.equal(actual, original), "FA4 modified a ready operand"
    if writes:
        for name, z, before, target in zip(("k", "v"), cache, old, (k, v), strict=True):
            assert torch.equal(z[:, :, :prefix], before)
            if ready:
                assert torch.equal(z[:, :, prefix:], target), f"FA4 changed the copied {name} tail"
            report[name] = _grade(z[:, :, prefix:], target.double())
        k, v = (torch.cat((before.double(), z.double()), dim=2) for before, z in zip(old, (k, v), strict=True))
    reference = _oracle(q, k, v, prefix, rows)
    if output is not None:
        reference = reference.transpose(1, 2).reshape(b, len(rows), heads * dv) @ output.double().T
        report["output"] = _grade(result[:, rows], reference)
    else:
        report["output"] = _grade(result[:, :, rows], reference)


def _case_name(scope, context, count, retain, segment, kv_heads):
    suffix = "" if kv_heads == 2 else f"-kv{kv_heads}"
    return f"fa4-{scope}-{context}-{count}-{retain}-{segment}{suffix}"


def _exercise(scope, context, count, retain, segment, device, *, kv_heads=2):
    cell = Cell(kind="qkv", seed=11, tokens=count, H=4, dv=64, B=2)
    report = {}
    params = {"scope": scope, "context": context, "impl": "FA4", "native": 1, "kv_heads": kv_heads, "retain": retain,
              "segment": segment, "hidden": 0 if scope == "op" else 32}
    entry = attention.flash(cell, params, validate=partial(_validate, report=report))
    assert "output" in report and ("k" in report) == bool(retain or segment)
    built = entry.built
    assert built["level"] == built["scope"] == scope
    mode = "continued" if context else "retaining" if retain else "stateless"
    path = "decode_populated" if count == 1 and retain else f"prefill_{mode}"
    assert built["subject"] == f"{scope}_{path}"
    assert built["output_projection"] == (scope == "layer")
    assert built["retained"] == bool(retain)
    assert built["heads"] == cell.H and built["kv_heads"] == kv_heads
    assert built["state_bytes"] == (2 * cell.B * kv_heads * (context + count) * cell.dv * 2 if retain else 0)
    assert built["segments"] == ([3, 3, 1] if segment else [count])
    assert built["decode"] == (count == 1 and bool(retain))
    assert entry.launch().device.type == device
    ok = all(m["passed"] for m in report.values())
    record = {"status": "passed" if ok else "failed", "rule": {"relative_l2": 0.01, "zero_norm": "exact"},
              "errors": report, "built": built, "exact_checks": True}
    if device == "cuda":
        name = _case_name(scope, context, count, retain, segment, kv_heads)
        path = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"]) / f"{name}.json"
        path.write_text(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
    assert ok, report
    return record


def _cpu(monkeypatch):
    import fsla_devtools.cells.qkv as qkv
    from torch.nn.attention import _fa4

    realize = qkv.realize
    monkeypatch.setattr(qkv, "realize", lambda c: realize(c, device="cpu"))
    monkeypatch.setattr(attention, "DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "host")
    monkeypatch.setattr(torch.nn.attention, "current_flash_attention_impl", lambda: "FA4")
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)

    def attend(q, k, v, *, softmax_scale, causal, num_splits):
        assert causal and num_splits == 0
        stop = k.shape[1]
        mask = torch.ones(q.shape[1], stop, dtype=torch.bool).tril(stop - q.shape[1])
        o = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(),
            attn_mask=mask, scale=softmax_scale, enable_gqa=True)
        return o.transpose(1, 2).to(q.dtype)

    monkeypatch.setattr(_fa4._fa4_import_module("flash_attn.cute.interface"), "flash_attn_func", attend)


def test_native_cute_is_independent_of_torch_dispatch(monkeypatch):
    _cpu(monkeypatch)
    for name in ("current_flash_attention_impl", "activate_flash_attention_impl", "list_flash_attention_impls"):
        monkeypatch.setattr(torch.nn.attention, name, lambda *args: pytest.fail("unexpected Torch dispatch"))
    cell = Cell(kind="qkv", seed=11, tokens=7, H=4, dv=64, B=2)
    entry = attention.flash(cell, {"scope": "op", "impl": "FA4", "native": 1})
    assert entry.reset is None and entry.built["implementation"] == "FA4"
    assert entry.launch().shape == (2, 4, 7, 64)


@pytest.mark.parametrize("prefix", [0, 5])
def test_cache_append_query_layout(monkeypatch, prefix):
    _cpu(monkeypatch)
    import flash_attn.cute.interface as cute

    strides = []
    attend = cute.flash_attn_func

    def record(query, *args, **kwargs):
        strides.append(query.stride())
        return attend(query, *args, **kwargs)

    monkeypatch.setattr(cute, "flash_attn_func", record)
    cell = Cell(kind="qkv", seed=11, tokens=7, H=4, dv=64, B=2)
    params = {"scope": "layer", "impl": "FA4", "native": 1, "hidden": 32, "kv_heads": 2, "retain": 1, "context": prefix}
    outputs = []
    for layout in (0, 1):
        report = {}
        entry = attention.flash(cell, dict(params, query_view=layout),
                                validate=partial(_validate, report=report))
        assert all(r["passed"] for r in report.values())
        outputs.append(entry.launch())
        assert strides[-1][1:] == ((512, 64, 1) if layout else (64, 448, 1))
    torch.testing.assert_close(*outputs)


@pytest.mark.parametrize("scope", ["op", "projected", "layer"])
@pytest.mark.parametrize("case", [(0, 7, 0), (0, 7, 1), (5, 7, 1), (5, 1, 1)])
def test_causal_boundaries(monkeypatch, scope, case):
    _cpu(monkeypatch)
    _exercise(scope, *case, 0, "cpu")


@pytest.mark.parametrize("scope", ["projected", "layer"])
def test_segment_tail(monkeypatch, scope):
    _cpu(monkeypatch)
    _exercise(scope, 5, 7, 1, 3, "cpu")


def test_finite_wrong_output_and_nonfinite_output_fail():
    assert not _grade(torch.zeros(4), torch.ones(4, dtype=torch.float64))["passed"]
    assert not _grade(torch.ones(4), torch.zeros(4, dtype=torch.float64))["passed"]
    error = _grade(torch.full((4,), float("inf")), torch.ones(4, dtype=torch.float64))
    assert not error["passed"] and error["nonfinite"] == 4


DEVICE_CASES = [(0, 7, 0, 2), (0, 7, 0, 4), (0, 7, 1, 2), (5, 7, 1, 2), (4096, 1, 1, 2)]
NUMERICAL_CASES = {_case_name(scope, p, c, r, 0, kv) for scope in ("op", "projected", "layer")
                   for p, c, r, kv in DEVICE_CASES}
NUMERICAL_CASES.update(_case_name(scope, 5, 7, 1, 3, 2) for scope in ("projected", "layer"))


@pytest.mark.parametrize("scope", ["op", "projected", "layer"])
@pytest.mark.parametrize("kv_heads", [2, 4])
def test_stateless_binding(monkeypatch, scope, kv_heads):
    from fsla_bench.measure import forward

    _cpu(monkeypatch)
    case = _exercise(scope, 0, 7, 0, 0, "cpu", kv_heads=kv_heads)
    name = _case_name(scope, 0, 7, 0, 0, kv_heads)
    assert name in NUMERICAL_CASES
    mask = "full" if scope == "op" and kv_heads == 4 else "bottom-right"
    assert case["built"]["mask"] == mask
    suffix = "-terms1" if kv_heads == 4 else ""
    group = f"prefill-stateless-{scope}-h2048-t65536{suffix}"
    req = next(r for r in forward.requests() if r["group"] == group and r["family"] == "fa4")
    owner = req["right"]
    built = dict(case["built"], seed=req["reference_seed"], tokens=req["tokens"],
                 segments=[req["tokens"]], batch=req["batch"],
                 heads=req["heads"] * req["terms"], kv_heads=req["heads"], hidden=0 if scope == "op" else req["hidden"])
    assert forward._matches(req, "right", built)
    bundle = {"digest": "sha", "environment": "env"}
    output = {"members": [{"owner": owner, "built": built}], "bundles": {owner: bundle}}
    report = {"family": "fa4", "bundle": bundle, "tests": {"oracle": "passed"}, "complete": True,
              "cases": {name: case}, "expected_cases": [name]}
    selection = {"owner": owner, "case": name, "run": "validation", "coverage": "representative"}
    assert forward._binding(selection, output, report, "results", "revision")["status"] == "passed"
    built["mask"] = "bottom-right" if mask == "full" else "full"
    with pytest.raises(ValueError, match="wrong reference execution path"):
        forward._binding(selection, output, report, "results", "revision")


@pytest.mark.parametrize("corrupt", ["source", "tail"])
def test_ready_operands_and_cache_writes_are_exact(corrupt):
    q = torch.ones(1, 2, 2, 64, dtype=torch.bfloat16)
    k = torch.ones(1, 1, 2, 64, dtype=torch.bfloat16)
    v = torch.ones_like(k)
    cache = (torch.empty_like(k), torch.empty_like(v))

    def launch():
        cache[0].copy_(k)
        cache[1].copy_(v)
        target = k if corrupt == "source" else cache[0]
        target.flatten()[0] = 0.9921875
        return q

    with pytest.raises(AssertionError, match="ready operand|copied k tail"):
        _validate(launch, 0, 2, 1, 64, cache, (q, k, v), (None, None, None), report={})


@pytest.mark.kernel
@pytest.mark.parametrize("scope", ["op", "projected", "layer"])
def test_b200(scope):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for context, count, retain, kv_heads in DEVICE_CASES:
            _exercise(scope, context, count, retain, 0, "cuda", kv_heads=kv_heads)
        if scope != "op":
            _exercise(scope, 5, 7, 1, 3, "cuda")
    stream.synchronize()
