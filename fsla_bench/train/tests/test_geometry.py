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
    """Exercise both callers through the actual vendor entry points, substituting only the device operations."""
    from types import SimpleNamespace

    import fla.layers.linear_attn as linear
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

    def chunk(q, k, v, *, normalize, initial_state, output_final_state):
        assert normalize and initial_state is None and not output_final_state
        calls.append("fla")
        return q * k + v, None

    monkeypatch.setattr(_fa4._fa4_import_module("flash_attn.cute.interface"), "flash_attn_func", flash)
    monkeypatch.setattr(linear, "chunk_linear_attn", chunk)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2**30))
    cell = Cell(kind="qkv", tokens=128, H=2, dv=8, seed=7)
    for method in ("fa4", "fla"):
        params = {"method": method, "phase": "step", "hidden": 16, "kv_heads": 2}
        if method == "fla":
            params["dk"] = 8
        call = training.prepare(cell, params, "cpu")
        layer = Backbone(model(method, 16, 2, 8), 32).mixer
        assert type(layer) is type(call.layer)
        layer.load_state_dict(call.layer.state_dict(), strict=True)
        x = call.x.detach().clone().requires_grad_()
        y = output(layer(x))
        actual = (y, *torch.autograd.grad(y, (x, *layer.parameters()), call.dy))
        torch.testing.assert_close(actual, call.launch(), rtol=0, atol=0)
        assert calls == [method] * 3
        calls.clear()


def test_fsla_learned_inputs_across_writer_blocks(monkeypatch):
    import fsla
    import torch
    from fsla.execution.geometry import _StepShape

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
        expected, _ = learned.native_reference(original, x, rows, _StepShape(1, 9, 2, 2))
        actual, support = learned.native_reference(restored, x, rows, _StepShape(2, 8, 1, 1))
        monkeypatch.setattr(learned, "_query_blocks", lambda x, h, g, rows: rows.split(1))
        blocked, _ = learned.native_reference(original, x, rows, _StepShape(1, 9, 2, 2))
    # A single query uses matrix-vector reductions instead of the multi-row matrix product.
    torch.testing.assert_close(blocked, expected, atol=32 * torch.finfo(torch.float64).eps, rtol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (2, 3, 32)
    for side in ("structural_fp64", "encoded"):
        assert sum(r["samples"] for r in support[side]) == 2 * 9 * 2 * 2 * 3


def test_capacity_initialization_copies_each_head_including_gains():
    import torch

    for width in (4, 8, 16):
        spec = model("fsla", 32, 2, 8, routing([width] * 4, 1), copy_write_to_read=True)
        network = Backbone(spec, 128)
        layer = network.mixer
        layout = layer.routing.layout()
        n = layout.side_width
        with torch.no_grad():
            layer.gain_bias[:, 0].copy_(torch.tensor([1.0, -2.0]))
            original = layer.route_W.clone()
            network.initialize_fit()
            assert torch.equal(layer.route_W[:, :n], original[:, :n])
            assert torch.equal(layer.route_W[:, n:2 * n], original[:, :n])
            assert torch.equal(layer.route_W[:, -2], original[:, -2])
            assert torch.equal(layer.route_W[:, -1], original[:, -2])
            assert layer.gain_bias.tolist() == [[1.0, 1.0], [-2.0, -2.0]]
            layer.route_W[:, n:2 * n].zero_()
            layer.route_W[:, -1].zero_()
            layer.gain_bias[:, 1].zero_()
            assert torch.equal(layer.route_W[:, :n], original[:, :n])
            assert torch.equal(layer.route_W[:, -2], original[:, -2])
            assert layer.gain_bias[:, 0].tolist() == [1.0, -2.0]
