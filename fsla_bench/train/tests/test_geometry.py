"""Inspect the real FSLA module on the host, including nonuniform, tied and odd-width projections."""

from fsla_bench.train.model import Backbone
from fsla_bench.train.studies import matrix, model, routing


def test_native_serialization():
    route = routing([8, 16, 8, 16], 4, bias=True)
    route["read"][0]["levels"][0] = {"type": "tied"}
    layer = Backbone(model("fsla", 32, 2, 13, route), 128)
    assert layer.mixer.routing.widths == (8, 16, 8, 16)
    assert layer.mixer.route_bias is not None
    assert layer.mixer.read_terms == 4
    assert layer.inventory["logical_state_elements"] == 2 * 14 * 8 * 16 * 8 * 16


def test_study_layers_construct_with_native_defaults():
    m = matrix()
    for name in ("reference", "capacity", "device"):
        slots = m["studies"][name]["roster"].values()
        for run in {s["config"]: s["run"] for s in slots}.values():
            spec = m["runs"][run]
            layer = Backbone(spec["model"], spec["train"]["vocab"])
            assert layer.inventory["parameters"] > 0
            if layer.spec["method"] == "fsla":
                assert layer.mixer.routing.to_dict() == layer.spec["routing"]
                assert layer.mixer.routing.gain_bias_init is None
                assert not layer.mixer.gain_bias.any()


def test_same_weight_training_paths(monkeypatch):
    """Exercise both callers through the actual FA4 entry point, substituting only the device operations."""
    from types import SimpleNamespace

    import torch
    from fsla_devtools.cells.form import Cell
    from torch.nn.attention import _fa4

    from fsla_bench.measure import training
    from fsla_bench.train.model import output

    calls = []

    def flash(q, k, v, *, causal, softmax_scale, num_splits):
        assert causal and softmax_scale == 8**-0.5 and num_splits == 0
        calls.append("fa4")
        return q * k + v, None

    monkeypatch.setattr(_fa4._fa4_import_module("flash_attn.cute.interface"), "flash_attn_func", flash)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2**30))
    cell = Cell(kind="qkv", tokens=128, H=2, dv=8, seed=7)
    params = {"method": "fa4", "phase": "step", "hidden": 16, "kv_heads": 2}
    call = training.prepare(cell, params, "cpu")
    layer = Backbone(model("fa4", 16, 2, 8), 32).mixer
    assert type(layer) is type(call.layer)
    layer.load_state_dict(call.layer.state_dict(), strict=True)
    x = call.x.detach().clone().requires_grad_()
    y = output(layer(x))
    actual = (y, *torch.autograd.grad(y, (x, *layer.parameters()), call.dy))
    torch.testing.assert_close(actual, call.launch(), rtol=0, atol=0)
    assert calls == ["fa4"] * 3


def test_fsla_learned_inputs_across_writer_blocks(monkeypatch):
    import fsla
    import torch
    from fsla.execution.geometry import _StepShape
    from measure.forward_facts import _layer_support

    from fsla_bench.train import learned, loop

    declaration = routing([8, 16], 2, bias=True)
    declaration["read"][0]["levels"][0] = {"type": "tied"}
    spec = model("fsla", 32, 2, 13, declaration)
    original = Backbone(spec, 128).mixer
    assert type(original) is fsla.FSLA
    restored = Backbone(spec, 128).mixer
    loop.restore(restored, original.state_dict())
    x = torch.randn(2, 9, 32, dtype=torch.bfloat16)
    rows = torch.tensor([0, 7, 8])
    with torch.no_grad():
        full = _StepShape(1, 9, 2, 2)
        expected, direct = learned.native_reference(original, x, rows, full)
        synthetic = _layer_support(original, x, full, decode=False).report(2)
        actual, support = learned.native_reference(restored, x, rows, _StepShape(2, 8, 1, 1))
        monkeypatch.setattr(learned, "_query_blocks", lambda x, h, g, rows: rows.split(1))
        blocked, _ = learned.native_reference(original, x, rows, _StepShape(1, 9, 2, 2))
    # A single query uses matrix-vector reductions instead of the multi-row matrix product.
    torch.testing.assert_close(blocked, expected, atol=32 * torch.finfo(torch.float64).eps, rtol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (2, 3, 32)
    products = [row for row in synthetic if row["level"] == "product"]
    assert direct["products"] == support["products"] == products
    assert len(products) == 6 and all(row["samples"] == 18 for row in products)
    for side in ("structural_fp64", "encoded"):
        assert sum(r["samples"] for r in support[side]) == 2 * 9 * 2 * 2 * 3


def test_independent_router_initialization():
    import torch

    for width in (4, 8, 16):
        layer = Backbone(model("fsla", 32, 2, 8, routing([width] * 4, 1)), 128).mixer
        layout = layer.routing.layout()
        assert not layer.gain_bias.any() and layer.gain_bias.stride(1) == 1
        for head in layer.route_W:
            for i in range(layout.D):
                assert not torch.equal(head[layout.write_columns(i)], head[layout.read_columns(0, i)])
            assert not torch.equal(head[-2], head[-1])
