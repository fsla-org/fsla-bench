"""Inspect the real FSLA module on the host, including nonuniform, tied and odd-width projections."""

from fsla_bench.train.model import Backbone
from fsla_bench.train.studies import matrix, model, routing


def test_native_serialization():
    route = routing([8, 16, 8, 16], 4, False, bias=True)
    route["read"][0]["levels"][0] = {"type": "tied"}
    layer = Backbone(model("fsla", 32, 2, 13, route), 128)
    assert layer.mixer.layer.routing.widths == (8, 16, 8, 16)
    assert layer.mixer.layer.route_bias is not None
    assert layer.mixer.layer.read_terms == 4
    assert layer.inventory["logical_state_elements"] == 2 * 14 * 8 * 16 * 8 * 16


def test_capacity():
    m = matrix()
    for name in {v["run"] for v in m["studies"]["pilot"]["roster"].values()}:
        spec = m["runs"][name]
        layer = Backbone(spec["model"], spec["train"]["vocab"])
        assert layer.inventory["parameters"] > 0
