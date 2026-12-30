"""Native CUDA differentiation and repeated replay at tractable sizes."""

import pytest
import torch
from fsla_devtools.cells.form import Cell

from fsla_bench.measure.tests.training_checks import validate


@pytest.mark.parametrize("method,heads", [("fa4", 4), ("fa4", 16), ("fla", 4)])
@pytest.mark.parametrize("phase", ["step", "backward", "forward"])
def test_native_gradients_and_replay(method, heads, phase):
    spec = Cell(kind="qkv", tokens=129, H=heads, dv=64, seed=0)
    params = {"method": method, "phase": phase, "hidden": 2048, "kv_heads": 4}
    if method == "fla":
        params["dk"] = 256
    with torch.cuda.stream(torch.cuda.Stream()):
        result = validate(spec, params)
    expected = {"output"}
    if phase != "forward":
        expected.update(result["built"]["gradient_targets"])
    assert result["errors"].keys() == expected
    assert result["passed"], (result["errors"], result["replay_errors"])
    print(
        method,
        heads,
        phase,
        "repeatability differences",
        len(result["differences"]),
        "largest relative L2",
        max(
            (e["error_sq"] / e["reference_sq"]) ** 0.5
            for side in ("errors", "replay_errors")
            for e in result[side].values()
            if e["reference_sq"]
        ),
    )


def test_grouped_deterministic_control(monkeypatch):
    from functools import partial

    from flash_attn.cute import interface

    monkeypatch.setattr(interface, "flash_attn_func", partial(interface.flash_attn_func, deterministic=True))
    spec = Cell(kind="qkv", tokens=129, H=16, dv=64, seed=0)
    with torch.cuda.stream(torch.cuda.Stream()):
        for phase in ("step", "backward"):
            result = validate(spec, {"method": "fa4", "phase": phase, "hidden": 2048, "kv_heads": 4})
            assert not result["differences"], result["differences"][:1]
            assert result["passed"], result["errors"]
