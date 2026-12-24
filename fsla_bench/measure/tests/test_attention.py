"""The attention reference's flash implementations in the bench's environment, on the host (no device call): torch
registers FA4 from the lock's `flash-attn-4` (its CuTe DSL FlashAttention, `flash_attn.cute.interface`), and activating
FA4 and restoring torch's own FA2 move the CUDA kernel of the flash op between them and back, which is what lets an FA2
entry and an FA4 entry of `fsla_bench.measure.attention` share a process of the bench's bundle, each making its own the
process's before its call."""
from __future__ import annotations

import importlib.metadata

import pytest
import torch
from torch.nn.attention import (
    _fa4,
    activate_flash_attention_impl,
    current_flash_attention_impl,
    list_flash_attention_impls,
    restore_flash_attention_impl,
)

#: the op the attention reference's calls reach, whose CUDA kernel the implementation decides
OP = "aten::_scaled_dot_product_flash_attention"


def cuda_kernel() -> list[str]:
    return [line for line in torch._C._dispatch_dump(OP).splitlines() if line.startswith("CUDA")]


def test_fa4_resolves_from_the_lock():
    assert "FA4" in list_flash_attention_impls()
    module = _fa4._fa4_import_module("flash_attn.cute.interface")
    assert hasattr(module, "_flash_attn_fwd") and hasattr(module, "_flash_attn_bwd")
    assert importlib.metadata.version("flash-attn-4")


def test_activating_fa4_and_restoring_fa2_move_the_flash_kernel():
    assert current_flash_attention_impl() is None
    fa2 = cuda_kernel()
    try:
        for _ in range(2):
            activate_flash_attention_impl("FA4")
            assert current_flash_attention_impl() == "FA4"
            assert cuda_kernel() != fa2, "activating FA4 left the flash op's CUDA kernel FA2's"
            restore_flash_attention_impl()
            assert current_flash_attention_impl() is None
            assert cuda_kernel() == fa2, "restoring FA2 left the flash op's CUDA kernel FA4's"
    finally:
        restore_flash_attention_impl(_raise_warn=False)


def test_the_entry_is_a_timed_of_its_launch_and_the_implementation_as_its_reset():
    """`Timed` in devtools' form: a launch and a reset, no call and no instrument (devtools' stopwatch wraps the launch)."""
    import ast
    import inspect

    from fsla_devtools.timing import Timed

    from fsla_bench.measure import attention

    assert "call" not in inspect.signature(Timed).parameters and "instrument" not in inspect.signature(Timed).parameters
    built = [n for n in ast.walk(ast.parse(inspect.getsource(attention.flash)))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Timed"]
    assert len(built) == 1
    assert sorted(k.arg for k in built[0].keywords) == ["built", "launch", "reset"]
    assert {k.arg: k.value.id for k in built[0].keywords if k.arg != "built"} == {"launch": "launch", "reset": "use"}


def test_the_entry_prices_the_op_alone_and_the_layer_with_its_projection():
    """`level` is what the entry prices: `op` for bare attention, `layer` with the QKV projection (`hidden`), so a reading
    pairs it with FSLA's entries of its own level."""
    import inspect

    from fsla_bench.measure import attention

    source = inspect.getsource(attention.flash)
    assert 'level = "layer" if hidden else "op"' in source
    assert '"level": level' in source


def test_fa4s_own_interface_takes_automatic_key_splits_and_torchs_registration_pins_one():
    """What `native` is for: FA4 splits the keys across the card when `num_splits` is below one (the swap-AB decode kernel
    for one query token), and torch's registered FA4 passes `num_splits or 1` to the kernel whatever the call."""
    import inspect

    interface = _fa4._fa4_import_module("flash_attn.cute.interface")
    assert hasattr(interface, "flash_attn_func")
    assert "num_splits" in inspect.signature(interface.flash_attn_func).parameters
    assert '"num_splits": num_splits or 1' in inspect.getsource(_fa4._fa4_run_forward)
    assert "auto_splits = config is None and num_splits < 1" in inspect.getsource(interface._flash_attn_fwd)
    from flash_attn.cute.flash_fwd_decode_sm100 import FlashAttentionForwardSm100SwapAB

    assert FlashAttentionForwardSm100SwapAB is not None


def test_native_is_refused_without_fa4():
    from fsla_devtools.cells import cell as central_cell

    from fsla_bench.measure import attention

    cell = central_cell("qkv-L1024-dv64")
    for impl in (None, "FA3"):
        with pytest.raises(ValueError, match="native"):
            attention.flash(cell, {"native": 1, **({"impl": impl} if impl else {})})


def _cpu_entry(monkeypatch, params, calls, batch=1):
    """The entry built on the host: its own draws on the CPU, the cell's draw a counted stand-in, the flash op a stand-in
    that returns the query (no device call)."""
    import fsla_devtools.cells.qkv as qkv
    from fsla_devtools.cells.form import Cell

    from fsla_bench.measure import attention

    cell = Cell(kind="qkv", seed=0, tokens=1024, H=4, dv=64, B=batch)

    def realize(c):
        calls.append(c.name)
        shape = (c.B, c.H, c.tokens, c.dv)
        return tuple((torch.arange(c.H, dtype=c.torch_dtype) + i * c.H).view(1, -1, 1, 1).expand(shape).clone()
                     for i in range(3))

    monkeypatch.setattr(attention, "DEVICE", "cpu")
    monkeypatch.setattr(qkv, "realize", realize)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _=0: "host")
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention",
                        lambda query, *_a, **_k: (query,), raising=False)
    return cell, attention.flash(cell, params)


def _held(function, seen=None):
    """The tensors a function's closure holds, through the functions it calls (what stays live while the entry does)."""
    seen = {} if seen is None else seen
    for each in function.__closure__ or ():
        try:
            value = each.cell_contents
        except ValueError:  #: a name the entry never assigned (the cache of an entry with no context)
            continue
        if isinstance(value, torch.Tensor):
            seen[id(value)] = value
        elif callable(value) and getattr(value, "__closure__", None) and id(value) not in seen:
            seen[id(value)] = None
            _held(value, seen)
    return [t for t in seen.values() if t is not None]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("options", [{}, {"decode": 1}, {"context": 32}])
def test_bare_gqa_holds_only_the_query_and_compact_selected_cache(monkeypatch, batch, options):
    cell, entry = _cpu_entry(monkeypatch, {"kv_heads": 2, **options}, [], batch=batch)
    held = _held(entry.launch)
    query = entry.launch()
    assert query.shape == (batch, cell.H, 1 if options.get("decode") else cell.tokens, cell.dv)
    caches = [t for t in held if t is not query]
    assert len(caches) == 2
    assert len({t.untyped_storage().data_ptr() for t in held}) == 3
    assert all(t.is_contiguous() and t.untyped_storage().nbytes() == t.nbytes for t in held)
    assert sum(t.nbytes for t in caches) == entry.built["cache_bytes"]
    assert entry.built["inventory"]["total_bytes"] == sum(t.nbytes for t in held)
    for i in (1, 2):
        selected = (torch.arange(2) + i * cell.H).view(1, 2, 1, 1).expand(batch, 2, cell.tokens, cell.dv)
        assert any(torch.equal(t[:, :, -cell.tokens:], selected) for t in caches)


def test_a_projected_entry_draws_and_holds_no_qkv_where_the_plain_entry_holds_them(monkeypatch):
    """The projection replaces the query and overwrites the cache's tail, so a projected entry keeps neither the cell's
    queries, keys nor values live: its closures hold its cache, hidden state and weights, and the cell's draw is not made."""
    plain_calls, projected_calls = [], []
    cell, plain = _cpu_entry(monkeypatch, {}, plain_calls)
    assert plain_calls == [cell.name]
    plain_bytes = sum(t.numel() * t.element_size() for t in _held(plain.launch))
    cell, projected = _cpu_entry(monkeypatch, {"hidden": 256, "kv_heads": 2}, projected_calls)
    assert projected_calls == []
    held = _held(projected.launch)
    assert sorted(tuple(t.shape) for t in held) == sorted([(1, 2, 1024, 64), (1, 2, 1024, 64), (1, 1024, 256), (256, 512)])
    assert plain_bytes == 3 * cell.B * cell.H * cell.tokens * cell.dv * 2


def test_a_projected_entrys_cache_input_and_weights_are_the_seeded_draws_in_their_order(monkeypatch):
    calls = []
    cell, entry = _cpu_entry(monkeypatch, {"hidden": 256, "kv_heads": 2, "context": 512}, calls)
    generator = torch.Generator(device="cpu").manual_seed(cell.seed + 1)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device="cpu", dtype=torch.float32, generator=generator) * scale).to(torch.bfloat16)

    cache_k, cache_v = draw(1, 2, 512 + 1024, 64), draw(1, 2, 512 + 1024, 64)
    x, w = draw(1, 1024, 256), draw(256, (4 + 2 * 2) * 64, scale=256 ** -0.5)
    held = _held(entry.launch)
    caches = [t for t in held if t.shape == cache_k.shape]
    assert len(caches) == 2
    #: the context is the drawn cache untouched; the first launch has written the projection into the tail
    for expected in (cache_k, cache_v):
        assert any(torch.equal(t[:, :, :512], expected[:, :, :512]) for t in caches)
    assert any(torch.equal(t, x) for t in held if t.shape == x.shape)
    assert any(torch.equal(t, w) for t in held if t.shape == w.shape)
    assert calls == []


def test_packed_projection_writes_only_the_new_slot_for_each_batch():
    from fsla_bench.measure.attention import _project_packed

    generator = torch.Generator().manual_seed(31)
    b, heads, kv_heads, dv = 3, 8, 2, 16
    cache = torch.randn(2, b, kv_heads, 17, dv, generator=generator)
    prefix = cache[:, :, :, :-1].clone()
    x = torch.randn(b, 1, 64, generator=generator)
    w = torch.randn(64, (heads + 2 * kv_heads) * dv, generator=generator)
    q = _project_packed(x, w, cache[:, :, :, -1:], heads, kv_heads, dv)
    query, key, value = (x @ w).split((heads * dv, kv_heads * dv, kv_heads * dv), -1)
    assert torch.equal(q, query.reshape(b, heads, 1, dv))
    assert torch.equal(cache[0, :, :, -1], key.reshape(b, kv_heads, dv))
    assert torch.equal(cache[1, :, :, -1], value.reshape(b, kv_heads, dv))
    assert torch.equal(cache[:, :, :, :-1], prefix)


def test_projected_native_decode_compiles_only_the_packed_producer(monkeypatch):
    from fsla_devtools.cells.form import Cell

    from fsla_bench.measure import attention

    calls = []

    def compile_producer(fn, **options):
        assert fn is attention._project_packed
        assert options == {"fullgraph": True, "dynamic": False, "mode": "max-autotune-no-cudagraphs"}
        calls.append("compile")

        def compiled(x, w, slot, *shape):
            assert slot.shape == (2, 1, 2, 1, 64)
            calls.append("project")
            return fn(x, w, slot, *shape)

        return compiled

    def attend(query, key, value, **options):
        assert key.shape == value.shape == (1, 17, 2, 64)
        assert options["causal"] and options["num_splits"] == 0
        calls.append("attend")
        return query.clone()

    monkeypatch.setattr(attention, "DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "host")
    monkeypatch.setattr(torch.nn.attention, "current_flash_attention_impl", lambda: "FA4")
    monkeypatch.setattr(torch, "compile", compile_producer)
    monkeypatch.setattr(_fa4._fa4_import_module("flash_attn.cute.interface"), "flash_attn_func", attend)
    cell = Cell(kind="qkv", seed=0, tokens=1, H=4, dv=64)
    entry = attention.flash(cell, {"impl": "FA4", "native": 1, "context": 16, "hidden": 32, "kv_heads": 2})
    assert entry.built["inventory"]["physical_bytes"]["state"] == entry.built["cache_bytes"]
    assert entry.built["producer"] == "compiled_packed" and entry.built["static"]
    assert entry.built["checks"]["prefix_equal"] and entry.built["checks"]["output_close"]
    assert calls.count("compile") == 1
    calls.clear()
    entry.launch()
    assert calls == ["project", "attend"]
    sequence = Cell(kind="qkv", seed=0, tokens=17, H=4, dv=64)
    decoded = attention.flash(sequence, {"impl": "FA4", "decode": 1, "hidden": 32, "kv_heads": 2})
    assert decoded.built["native"] and torch.equal(decoded.launch(), entry.launch())


def test_rounding_differences_remain_visible_after_checking_the_cache():
    from fsla_bench.measure.attention import _check_decode, _project_packed

    cache = torch.zeros(2, 1, 1, 3, 2, dtype=torch.bfloat16)
    x = torch.ones(1, 1, 2, dtype=torch.bfloat16)
    w = torch.ones(2, 6, dtype=torch.bfloat16)

    def produce():
        return _project_packed(x, w, cache[:, :, :, -1:], 1, 1, 2) + 0.015625

    checks = _check_decode(produce, lambda q: q - 2, cache, x, w, 1, 1, 2)
    assert not checks["output_close"]
    assert checks["fp64"]["query"]["farther"] == 2


def test_double_decode_includes_the_new_token_and_shares_kv_within_groups():
    from fsla_bench.measure.attention import _decode_reference, _errors

    rng = torch.Generator().manual_seed(18)

    def draw(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    x, w = draw(2, 1, 5), draw(5, 32)
    prefix_k, prefix_v = draw(2, 2, 7, 4), draw(2, 2, 7, 4)
    q, k, v, out = _decode_reference(x, w, prefix_k, prefix_v, 4)
    projected = (x.double().unsqueeze(-1) * w.double()).sum(-2)
    torch.testing.assert_close(torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), 1), projected[:, 0])
    keys = torch.cat((prefix_k.double(), k), 2).repeat_interleave(2, dim=1)
    values = torch.cat((prefix_v.double(), v), 2).repeat_interleave(2, dim=1)
    scores = (q * keys).sum(-1) / 2
    want = (scores.softmax(-1).unsqueeze(-1) * values).sum(2, keepdim=True)
    torch.testing.assert_close(out, want)
    error = _errors(out.bfloat16(), out, out)
    assert error["rounded_mismatches"] == 0 and error["error_sq"] > 0
    assert error["farther"] == out.numel() and not error["closer"]
