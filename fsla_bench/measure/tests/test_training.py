"""Projection, causal-prefix and phase checks without a GPU."""

import pytest
import torch
from fsla_devtools.cells import cell

from fsla_bench.measure import training
from fsla_bench.measure.groups import training_matrix
from fsla_bench.measure.tests.layer_reference import equations
from fsla_bench.measure.tests.training_checks import rows_for


def test_geometry_and_streams():
    members, pairs = training_matrix()
    assert {p["tokens"] for p in pairs if p["sweep"] == "length"} == {4096 << i for i in range(9)}
    for m in members.values():
        if m["method"] == "fsla":
            continue
        p = training.plan_for(cell(m["cell"]), m["params"])
        assert p["subject"] == m["subject"]
        assert p["output_channels"] == 64 * p["heads"]
        assert ("QUERY" in p["streams"]) == (m["phase"] != "forward")
        assert len(set(p["streams"].values())) == len(p["streams"])
        if p.get("d_k") == 1048576:
            assert p["qk_bytes"] == 2**40
            with pytest.raises(ValueError, match="capacity_lower_bound"):
                training.capacity_check(p, 180 * 2**30)
        else:
            training.capacity_check(p, 180 * 2**30)


@pytest.mark.parametrize("flash", [True, False])
def test_restricted_output_gradient_includes_all_visible_inputs(flash):
    # Cross a reference block boundary. Compare with an explicit dense prefix on the selected queries.
    torch.manual_seed(43)
    t = 4101
    x = torch.randn(1, t, 4, dtype=torch.double, requires_grad=True)
    p = {"heads": 2, "kv_heads": 1 if flash else 2, "d_v": 2, "d_k": 2, "method": "fa4" if flash else "fla"}
    keys = {"qkv": (4, 8), "out": (4, 4)} if flash else {k + "_proj.weight": (4, 4) for k in "qkvo"}
    weights = {k: torch.randn(*shape, dtype=x.dtype, requires_grad=True) for k, shape in keys.items()}
    rows = rows_for(t)
    actual = equations(p, x, weights, rows)
    if flash:
        q, k, v = (x @ weights["qkv"]).split((4, 2, 2), -1)
        k, v = (z.repeat(1, 1, 2) for z in (k, v))
        out = weights["out"]
    else:
        q, k, v = (x @ weights[s + "_proj.weight"].T for s in "qkv")
        q, k = (torch.nn.functional.elu(z) + 1 for z in (q, k))
        out = weights["o_proj.weight"]
    q, k, v = (z.view(1, t, 2, 2).transpose(1, 2) for z in (q, k, v))
    scores = q[:, :, rows] @ k.transpose(-2, -1) / 2**0.5
    future = torch.arange(t) > torch.tensor(rows)[:, None]
    if flash:
        scores = scores.masked_fill(future, -torch.inf).softmax(-1)
    else:
        scores = scores.masked_fill(future, 0)
        scores = scores / (scores.sum(-1, keepdim=True) + 1e-10)
    expected = (scores @ v).transpose(1, 2).flatten(2) @ out.T
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(actual)
    inputs = (x, *weights.values())
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy))


@pytest.mark.parametrize("phase", training.PHASES)
def test_autograd_phase(phase):
    x = torch.ones(1, 7, 4, requires_grad=True)
    weight = torch.eye(4, requires_grad=True)
    calls = []

    def layer(z, use_cache):
        assert not use_cache
        calls.append(z)
        return (z @ weight,)

    call = training.Call(
        {"method": "fla", "phase": phase, "retained_graph": phase == "backward"},
        x,
        {"weight": weight},
        None if phase == "forward" else torch.ones_like(x),
        layer,
    )
    if phase == "backward":
        call.saved = call.forward()
    for _ in range(2):
        result = call.launch()
        if phase == "forward":
            assert result.grad_fn is not None
        else:
            dx, dw = result[-2:]
            assert dx.eq(1).all() and dw.eq(7).all()
            call.dy.neg_().neg_()
    assert len(calls) == (1 if phase == "backward" else 2)
    assert x.grad is weight.grad is None
