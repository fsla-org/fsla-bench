"""The scoped FLA entries on the host. Replace only device kernels in the pinned layer."""
from __future__ import annotations

import pytest
import torch
from fsla_devtools.cells.form import Cell

from fsla_bench.measure import linear


def _plan(scope, tokens, *, segment=0, retain=False, batch=2, dk=4):
    cell = Cell(kind="qkv", seed=12, tokens=tokens, H=2, dv=4, B=batch)
    return linear.prefill_plan(cell, {"scope": scope, "hidden": 16, "dk": dk, "retain": int(retain), "segment": segment})


@pytest.mark.parametrize("dk,whole,segmented", [
    (256, None, None),
    (4096, None, None),
    (65536, "indexing_risk", None),
    (1048576, "capacity_lower_bound", "indexing_risk"),
])
def test_preflight_estimates_and_segmented_bounds(dk, whole, segmented):
    cell = Cell(kind="qkv", seed=7401, tokens=65536, H=4, dv=64)
    capacity = 180 * 2**30
    for segment, outcome in ((0, whole), (1024, segmented)):
        for scope in (("projected", "layer") if segment else ("op", "projected", "layer")):
            p = linear.prefill_plan(cell, {"scope": scope, "dk": dk, "hidden": 2048, "segment": segment})
            assert p["qk_bytes"] == 4 * 4 * dk * (segment or cell.tokens)
            assert p["segments"] == ([1024] * 64 if segment else [65536])
            assert p["head_blocks"] == [[0, 4]]
            if outcome:
                with pytest.raises(ValueError, match=outcome):
                    linear._preflight(p, capacity, capacity)
            else:
                linear._preflight(p, capacity, capacity)
                with pytest.raises(ValueError, match="session_memory_pressure"):
                    linear._preflight(p, capacity, 0)


def test_scope_and_segment_are_explicit():
    with pytest.raises(ValueError, match="multi-segment"):
        _plan("op", 2048, segment=1024)
    with pytest.raises(ValueError, match="multi-segment"):
        _plan("layer", 1024, segment=1024)
    assert _plan("projected", 2049, segment=512)["segments"] == [512] * 4 + [1]
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="nonnegative"):
            _plan("layer", 2048, segment=invalid)
    with pytest.raises(ValueError, match="unexpected"):
        linear.prefill_plan(Cell(kind="qkv", seed=8, tokens=4096), {"scope": "layer", "hidden": 16, "dk": 8, "out": 1})
    with pytest.raises(ValueError, match="causal"):
        linear.prefill_plan(Cell(kind="qkv", seed=8, tokens=4096, causal=False), {"scope": "layer", "hidden": 16, "dk": 8})


def test_scopes_share_the_same_inputs_and_projection_weights():
    op, projected, full = (linear._Prefill(_plan(scope, 129), "cpu") for scope in ("op", "projected", "layer"))
    assert not hasattr(op, "x") and not hasattr(op, "weights")
    layer = full.layer
    assert not layer.training and isinstance(layer.norm, torch.nn.Identity)
    assert (layer.head_k_dim, layer.head_v_dim, layer.num_heads) == (4, 4, 2)
    assert layer.do_feature_map_norm and not layer.norm_q and not layer.norm_k
    assert torch.equal(projected.x, full.x)
    for w, proj in zip(projected.weights, [layer.q_proj, layer.k_proj, layer.v_proj], strict=True):
        assert w.dtype == torch.bfloat16 and torch.equal(proj.weight, w)
    q = layer.feature_map_q(layer.q_proj(full.x))
    k = layer.feature_map_k(layer.k_proj(full.x))
    assert (q >= 0).all() and (k >= 0).all()
    for got, want in zip(op.qkv, (q, k, layer.v_proj(full.x)), strict=True):
        assert torch.equal(got.flatten(2), want)


def _stand_in(monkeypatch):
    """A causal matrix implementation over the projected tensors, injected into the pinned APIs on the host."""
    import fla.layers.linear_attn as layer
    import fla.ops.linear_attn as ops

    calls = []

    def kernel(name):
        def apply(q, k, v, *, initial_state, output_final_state, normalize):
            assert normalize
            calls.append((name, q.shape[1], initial_state is not None, output_final_state))
            q, k, v = (tensor.float() for tensor in (q, k, v))
            # Bound the matrix size even on long segments.
            state = initial_state
            parts = []
            for i in range(0, q.shape[1], 64):
                q_, k_, v_ = (t[:, i:i + 64].transpose(1, 2) for t in (q, k, v))
                q_ = q_ * q.shape[-1] ** -0.5
                weights = (q_ @ k_.transpose(2, 3)).tril()
                y = weights @ v_
                z = weights.sum(-1, keepdim=True)
                s, keys = k_.transpose(2, 3) @ v_, k_.sum(2, keepdim=True).transpose(1, 2)
                if state is not None:
                    y += q_ @ state[0]
                    z += (q_ * state[1].float().transpose(1, 2)).sum(-1, keepdim=True)
                    s, keys = s + state[0], keys + state[1]
                parts.append((y / (z + 1e-10)).transpose(1, 2))
                state = s, keys
            return torch.cat(parts, 1).bfloat16(), (state[0], state[1].bfloat16()) if output_final_state else None

        return apply

    for module in (layer, ops):
        for name in ("chunk_linear_attn", "fused_recurrent_linear_attn"):
            monkeypatch.setattr(module, name, kernel(name))
    return calls


@pytest.mark.parametrize("scope", ["op", "projected", "layer"])
def test_anchored_state_chain_and_reset(monkeypatch, scope):
    from fsla_bench.measure.tests.linear_reference import check_output, reference, screen

    calls = _stand_in(monkeypatch)
    p = _plan(scope, 65 if scope == "op" else 1025, segment=0 if scope == "op" else 1024, retain=True)
    subject = linear._Prefill(p, "cpu")
    assert p["scope"] == p["level"] == scope
    assert p["subject"] == f"{scope}_prefill_retaining"
    physical = subject.inventory()["physical_bytes"]
    assert physical["state"] == 2 * 2 * 4 * (4 * 4 + 2)
    assert physical["inputs"] > 0
    assert (physical["parameters"] > 0) == (scope != "op")
    addresses = [t.data_ptr() for t in subject.state]
    y0 = subject.launch(inspect=True)
    expected = reference(subject)
    assert screen(check_output(y0, subject.state, expected))["status"] == "passed"
    assert [c[0] for c in calls] == p["backends"]
    assert [c[1] for c in calls] == p["segments"]
    assert all(c[2] and c[3] for c in calls)
    assert p["handoff_bytes"] == p["handoff_storage_bytes"] == 2 * 2 * 4 * (4 * 4 + 2)
    y1 = subject.launch()
    assert screen(check_output(y1, subject.state, reference(subject, expected[1])))["status"] == "passed"
    assert not torch.equal(y0, y1)
    subject.reset()
    assert [t.data_ptr() for t in subject.state] == addresses
    assert torch.equal(y0, subject.launch())


@pytest.mark.parametrize("scope", ["projected", "layer"])
@pytest.mark.parametrize("tokens", [2048, 1089])
def test_stateless_segments_match_whole_and_start_fresh(monkeypatch, scope, tokens):
    calls = _stand_in(monkeypatch)
    segmented = linear._Prefill(_plan(scope, tokens, segment=1024), "cpu")
    whole = linear._Prefill(_plan(scope, tokens), "cpu")
    got = segmented.launch()
    assert [c[2:] for c in calls] == [(False, True), (True, False)]
    assert segmented.state is None
    assert torch.equal(got, segmented.launch())
    expected = whole.launch()
    torch.testing.assert_close(got, expected, atol=0.01, rtol=0.02)


def test_fp64_reference_is_causal_and_needs_both_state_components():
    from fsla_bench.measure.tests.linear_reference import recurrence

    q = torch.ones(1, 3, 1, 1)
    k = torch.tensor([1., 2., 3.]).view_as(q)
    v = torch.tensor([2., 5., 1.]).view_as(q)
    joined, state = recurrence(q, k, v)
    torch.testing.assert_close(joined.flatten(), torch.tensor([2., 4., 2.5], dtype=torch.float64))
    assert state[0].item() == 15 and state[1].item() == 6
    _, (s, z) = recurrence(q[:, :2], k[:, :2], v[:, :2])
    tail = q[:, 2:], k[:, 2:], v[:, 2:]
    assert torch.equal(joined[:, 2:], recurrence(*tail, (s, z))[0])
    assert recurrence(*tail, (s, z * 0))[0].item() > 4.9
    v[:, -1] *= 1000
    assert torch.equal(joined[:, :2], recurrence(q, k, v)[0][:, :2])
    tiny = torch.full_like(q, 1e-6)
    assert 0 < recurrence(tiny, tiny, q)[0][0, 0].item() < 0.01


def test_bf16_handoff_stress_and_zero_norm_refuse_false_passes():
    from fsla_bench.measure.tests.linear_reference import errors, recurrence, screen

    q = torch.ones(1, 65536, 1, 1, dtype=torch.bfloat16)
    _, (_, z) = recurrence(q, q * 1.125, q)
    got = torch.zeros_like(z, dtype=torch.bfloat16)
    for _ in range(64):
        got += 1152
    assert z.item() == 73728 and got.item() == 69120
    assert screen({"output": errors(z, z), "running_keys": errors(got, z)})["status"] == "failed"
    assert not errors(got, z * 0)["passed"]
    assert errors(got * 0, z * 0)["passed"]
    assert not errors(got * float("nan"), z)["passed"]


def test_last_contiguous_row_keeps_its_backing_storage():
    state = torch.zeros(1, 2, 4, 4), torch.zeros(1, 11, 2, 4, dtype=torch.bfloat16)[:, -1:].contiguous()
    assert linear._state_sizes(state) == (128 + 16, 128 + 176)


def test_independent_weights_across_shapes():
    x, weights = linear._inputs(_plan("layer", 64), "cpu")
    for tokens, batch in ((128, 2), (64, 1)):
        _, other = linear._inputs(_plan("layer", tokens, batch=batch), "cpu")
        assert all(torch.equal(a, b) for a, b in zip(weights, other, strict=True))
    y, wider = linear._inputs(_plan("layer", 64, dk=8), "cpu")
    assert torch.equal(x, y)
    assert not torch.equal(weights[0], weights[1])
    assert all(torch.equal(weights[i], wider[i]) for i in (2, 3))
