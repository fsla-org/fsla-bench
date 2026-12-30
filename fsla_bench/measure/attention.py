"""FlashAttention benchmark entry.

The native FA4 scopes use ready operands, hidden inputs or the complete layer. One-token
decode compiles its packed QKV producer at a fixed shape and asks FA4 for automatic KV
splits. A populated prefix is prepared once outside measurement. A call rewrites only the
new slot. Standalone implementation and cache diagnostics also exercise torch dispatch.
"""
from __future__ import annotations

from fsla_devtools.cells.streams import PROTOCOL as DRAW_PROTOCOL
from fsla_devtools.cells.streams import Stream

PARAMS = ("context", "hidden", "heads", "impl", "kv_heads", "native", "scope", "retain", "segment", "query_view")
DEVICE = "cuda"
COMPILE_MODE = "max-autotune-no-cudagraphs"


def _project_packed(x, w, slot, heads, kv_heads, dv):
    """K and V already occupy adjacent column blocks in the projection."""
    b = x.shape[0]
    q, kv = (x @ w).split((heads * dv, 2 * kv_heads * dv), dim=-1)
    slot.copy_(kv.view(b, 1, 2, kv_heads, dv).permute(2, 0, 3, 1, 4))
    return q.view(b, 1, heads, dv).transpose(1, 2).contiguous()


def _decode_reference(x, w, prefix_k, prefix_v, heads):
    """Project the stored operands and attend to the prefix plus the new token entirely in FP64."""
    import torch

    batch, kv_heads, _, dv = prefix_k.shape
    q, k, v = (x.double() @ w.double()).split((heads * dv, kv_heads * dv, kv_heads * dv), dim=-1)
    q = q.reshape(batch, heads, 1, dv)
    k, v = (t.reshape(batch, kv_heads, 1, dv) for t in (k, v))
    #: The one new query sees every position. Handle a KV head at a time so even a
    #: million-token cache stays shared across its query heads.
    groups = q.view(batch, kv_heads, heads // kv_heads, dv)
    output = torch.empty_like(q)
    for h in range(kv_heads):
        keys = torch.cat((prefix_k[:, h].double(), k[:, h]), dim=1)
        weights = ((groups[:, h] @ keys.transpose(1, 2)) * (dv ** -0.5)).softmax(-1)
        values = torch.cat((prefix_v[:, h].double(), v[:, h]), dim=1)
        output.view_as(groups)[:, h].copy_(weights @ values)
    return q, k, v, output


def _errors(got, reference, eager):
    """Compare before rounding the reference. Count ties and wins against eager on the same coordinates."""
    import torch

    delta = got.double() - reference
    other = (eager.double() - reference).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("a projected decode error is nonfinite")
    return {"elements": delta.numel(), "error_sq": delta.square().sum().item(),
            "reference_sq": reference.square().sum().item(), "max_abs": delta.abs().max().item(),
            "rounded_mismatches": (got != reference.to(got.dtype)).sum().item(),
            "closer": (delta.abs() < other).sum().item(), "farther": (delta.abs() > other).sum().item()}


def _check_decode(produce, attend, cache, x, w, heads, kv_heads, dv):
    """Run eager and compiled on the same slot before capture. Release the snapshots before timing."""
    import torch

    prefix = cache[:, :, :, :-1].clone()
    slot = cache[:, :, :, -1:]
    query = _project_packed(x, w, slot, heads, kv_heads, dv)
    expected = attend(query)
    eager_slot = slot.clone()
    slot.zero_()
    actual = produce()
    output = attend(actual)
    if not torch.equal(prefix, cache[:, :, :, :-1]):
        raise ValueError("the decode producer changed the populated prefix")
    torch.testing.assert_close(actual, query, check_stride=True)
    torch.testing.assert_close(slot, eager_slot)

    #: A BF16 query rounding difference can change attention. Compare the writes
    #: with the same query and retain the direct output comparison in the record.
    try:
        torch.testing.assert_close(output, expected)
        output_close = True
    except AssertionError:
        torch.testing.assert_close(attend(query), expected)
        compiled_slot = slot.clone()
        slot.copy_(eager_slot)
        torch.testing.assert_close(attend(actual), output)
        slot.copy_(compiled_slot)
        output_close = False

    reference = _decode_reference(x, w, *prefix.unbind(0), heads)
    errors = {label: _errors(got, target, baseline)
              for label, got, target, baseline in zip(("query", "key", "value", "output"),
                                                      (actual, *slot.unbind(0), output), reference,
                                                      (query, *eager_slot.unbind(0), expected), strict=True)}
    return {"prefix_equal": True, "output_close": output_close, "fp64": errors}


def flash(cell, params, *, validate=None):
    """Explicit scopes time the append, use direct stateless operands and optionally include the output map.
    A validation callback can inspect the real callable and its operands outside timing, in a separate test.
    """
    import torch
    import torch.nn.functional as F
    from fsla_devtools.cells.form import DTYPES
    from fsla_devtools.cells.qkv import realize
    from fsla_devtools.timing import Timed
    from fsla_devtools.timing.memory import inventory
    if cell.kind != "qkv":
        raise TypeError(f"the attention reference takes a QKV cell (fsla_devtools.cells.qkv), got a {cell.kind} cell")
    unknown = sorted(set(params) - set(PARAMS))
    if unknown:
        raise ValueError(f"the attention reference reads {PARAMS}, got {unknown}")
    context, hidden = int(params.get("context", 0)), int(params.get("hidden", 0))
    heads = int(params.get("heads", 0)) or cell.H
    if context < 0 or hidden < 0 or heads < 1:
        raise ValueError(f"context and hidden are counts, heads at least 1: got {context}, {hidden}, {heads}")
    if heads != cell.H and not hidden:
        raise ValueError("`heads` sizes a projection: give `hidden` with it")
    kv_heads = int(params.get("kv_heads", 0)) or heads
    if kv_heads < 1 or heads % kv_heads:
        raise ValueError(f"`kv_heads` divides the query heads: got {kv_heads} for {heads}")
    grouped = kv_heads != heads
    native = int(params.get("native", 0))
    if native not in (0, 1) or (native and params.get("impl") != "FA4"):
        raise ValueError(f"`native` is 0 or 1 and calls FA4's own interface, so it takes `impl` FA4: got native {native}, "
                         f"impl {params.get('impl')!r}")
    if not native:
        from torch.nn.attention import (
            SDPBackend,
            activate_flash_attention_impl,
            current_flash_attention_impl,
            list_flash_attention_impls,
            restore_flash_attention_impl,
            sdpa_kernel,
        )

        # Torch selects flash dispatch process-wide. Verify the requested implementation in this
        # entry's fresh worker before capture and during each reset. FA2 uses torch's default.
        impl = params.get("impl")
        if impl and impl not in list_flash_attention_impls():
            raise ValueError(f"torch registers {list_flash_attention_impls()} as flash implementations, not {impl!r}")

        def use():
            if current_flash_attention_impl() != impl:
                if impl:
                    activate_flash_attention_impl(impl)
                else:
                    restore_flash_attention_impl()
            if current_flash_attention_impl() != impl:
                raise RuntimeError(f"torch dispatches flash to {current_flash_attention_impl() or 'FA2'}, not "
                                   f"{impl or 'FA2'}")

    c, dv, b = cell.tokens, cell.dv, cell.B
    scope = params.get("scope")
    retain = int(params.get("retain", 0))
    segment = int(params.get("segment", 0))
    if scope is not None:
        if scope not in ("op", "projected", "layer") or (scope == "op") != (hidden == 0):
            raise ValueError("scope needs ready operands for op or hidden inputs for projected/layer")
        if not native or not cell.causal or retain not in (0, 1) or (context and not retain):
            raise ValueError("explicit scope requires native causal FA4, explicit context and retention for a prefix")
        if segment and (segment < 1 or segment >= c or not hidden):
            raise ValueError("only projected/layer calls can split the input into shorter segments")
    elif "retain" in params or "segment" in params:
        raise ValueError("retain and segment require an explicit scope")
    append = scope == "op" and bool(retain)
    direct = scope is not None and not retain and not segment
    projected_decode = bool(native and hidden and c == 1 and retain)
    query_view = params.get("query_view", 0)
    if type(query_view) is not int or query_view not in (0, 1) or (
            query_view and not (native and hidden and retain and c > 1 and scope)):
        raise ValueError("the packed Q view experiment requires native projected retaining or continued prefill")
    dtype = cell.torch_dtype
    #: A PROJECTED ENTRY (`hidden`) draws no QKV: the projection replaces its query and overwrites the cache's tail, so the
    #: cell's tensors would stay live, three of them at the cell's size, in every process that holds the entry. Its cache,
    #: input and weights come from the entry's own generator, which `realize` does not touch
    q, k, v = realize(cell) if not hidden and heads == cell.H else (None, None, None)

    def draw(role, *shape, scale=1.0):
        generator = role.generator(cell.seed, DEVICE)
        return (torch.randn(*shape, device=DEVICE, dtype=torch.float32, generator=generator) * scale).to(dtype)

    tail_k = tail_v = x = w = out_weight = None
    if append:
        tail_k, tail_v = (t[:, :kv_heads].clone(memory_format=torch.contiguous_format) for t in (k, v))
        cache_k = draw(Stream.CACHE_KEY, b, kv_heads, context + c, dv)
        cache_v = draw(Stream.CACHE_VALUE, b, kv_heads, context + c, dv)
    elif direct and hidden:
        cache_k = cache_v = None
    elif not hidden and not context:
        #: A one-batch head slice may already be contiguous while retaining every discarded head.
        cache_k = k[:, :kv_heads].clone(memory_format=torch.contiguous_format) if grouped else k
        cache_v = v[:, :kv_heads].clone(memory_format=torch.contiguous_format) if grouped else v
    elif projected_decode:
        cache = torch.empty((2, b, kv_heads, context + c, dv), device=DEVICE, dtype=dtype)
        cache_k, cache_v = cache.unbind(0)
        cache_k.copy_(draw(Stream.CACHE_KEY, b, kv_heads, context + c, dv))
        cache_v.copy_(draw(Stream.CACHE_VALUE, b, kv_heads, context + c, dv))
    else:
        cache_k = draw(Stream.CACHE_KEY, b, kv_heads, context + c, dv)
        cache_v = draw(Stream.CACHE_VALUE, b, kv_heads, context + c, dv)
        if q is not None:
            cache_k[:, :, context:] = k[:, :kv_heads]
            cache_v[:, :, context:] = v[:, :kv_heads]
    del k, v
    if hidden:
        x = draw(Stream.HIDDEN, b, c, hidden)
        w = torch.empty((hidden, (heads + 2 * kv_heads) * dv), device=DEVICE, dtype=dtype)
        # Keep the single packed GEMM. Changing the query count must not move K or V.
        roles = (Stream.QUERY_WEIGHT, Stream.KEY_WEIGHT, Stream.VALUE_WEIGHT)
        for block, role in zip(w.split((heads * dv, kv_heads * dv, kv_heads * dv), dim=1), roles, strict=True):
            block.copy_(draw(role, *block.shape, scale=hidden ** -0.5))

        if scope == "layer":
            out_weight = draw(Stream.OUTPUT_WEIGHT, hidden, heads * dv, scale=(heads * dv) ** -0.5)

    #: the chunk over the cache: torch's own flash op, whose `is_causal` is bottom-right -- the op torch's
    #: `causal_lower_right` dispatches to, called directly because that bias is a tensor subclass whose construction
    #: allocates an uninitialized c x (T + c) host tensor (36 GB at T = 1M, c = 16K)
    def attend(query, keys=cache_k, values=cache_v):
        if native:
            from flash_attn.cute.interface import flash_attn_func

            with torch.no_grad():
                out = flash_attn_func(query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                                      softmax_scale=dv ** -0.5, causal=cell.causal, num_splits=0)
            return (out[0] if isinstance(out, tuple) else out).transpose(1, 2)
        with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            if not (context or hidden or grouped):
                return F.scaled_dot_product_attention(query, cache_k, cache_v, is_causal=cell.causal)
            return torch.ops.aten._scaled_dot_product_flash_attention(query, cache_k, cache_v, 0.0,
                                                                      is_causal=cell.causal, return_debug_mask=False,
                                                                      scale=dv ** -0.5)[0]

    if projected_decode:
        project = torch.compile(_project_packed, fullgraph=True, mode=COMPILE_MODE, dynamic=False)
        slot = cache[:, :, :, -1:]

        def produce():
            query = project(x, w, slot, heads, kv_heads, dv)
            #: Inductor can preserve the combined width as a singleton stride. Give FA4
            #: exactly the eager strides on the one-token view, without a copy.
            if b > 1:
                return query.view(b, heads, 1, dv)
            return query.view(b, 1, heads, dv).transpose(1, 2)

    def projected(start, end):
        qkv = torch.matmul(x[:, start:end], w)
        new_q, new_k, new_v = (part.view(b, end - start, n, dv).transpose(1, 2) for part, n in
                              zip(qkv.split((heads * dv, kv_heads * dv, kv_heads * dv), dim=-1),
                                  (heads, kv_heads, kv_heads), strict=True))
        if direct:
            return attend(new_q, new_k, new_v)
        stop = context + end
        cache_k[:, :, context + start:stop] = new_k
        cache_v[:, :, context + start:stop] = new_v
        return attend(new_q if query_view else new_q.contiguous(), cache_k[:, :, :stop], cache_v[:, :, :stop])

    def launch():
        with torch.no_grad():
            if not hidden:
                if append:
                    cache_k[:, :, context:].copy_(tail_k)
                    cache_v[:, :, context:].copy_(tail_v)
                return attend(q)
            if projected_decode:
                vectors = attend(produce())
            elif segment:
                vectors = torch.cat([projected(i, min(i + segment, c)) for i in range(0, c, segment)], dim=2)
            else:
                vectors = projected(0, c)
            if out_weight is None:
                return vectors
            joined = vectors.transpose(1, 2).reshape(b, c, heads * dv)
            return F.linear(joined, out_weight)

    if not native:
        use()
    if projected_decode and validate is not None:
        with torch.no_grad():
            checks = _check_decode(produce, attend, cache, x, w, heads, kv_heads, dv)
    if validate is not None:
        validate(launch, context, heads, kv_heads, dv, (cache_k, cache_v), (q, tail_k, tail_v), (x, w, out_weight))
    launch()

    level = scope or ("projected" if hidden else "op")
    retained = bool(retain) if scope else bool(context)
    decode = c == 1 and retained
    mode = "populated" if decode else "continued" if context else "retaining" if retained else "stateless"
    operation = "decode" if decode else "prefill"
    built = {"cell": cell.name, "level": level, "scope": level, "subject": f"{level}_{operation}_{mode}",
             "library": "flash_attn" if native else "torch", "torch": torch.__version__, "backend": "flash",
             "implementation": "FA4" if native else current_flash_attention_impl() or "FA2",
             "dispatch": "flash_attn.cute.interface.flash_attn_func" if native else "torch", "tokens": c, "context": context,
             "hidden": hidden, "decode": bool(decode), "kv_heads": kv_heads, "group": heads // kv_heads,
             "projection": "torch.compile" if projected_decode else "cublas" if hidden else None,
             "d_v": dv,
             "heads": heads, "batch": b, "dtype": DTYPES[cell.dtype], "causal": cell.causal,
             "mask": "bottom-right" if (context or hidden or grouped) else "full", "native": bool(native),
             "cache_bytes": 2 * b * kv_heads * (context + c) * dv * dtype.itemsize,
             "device": torch.cuda.get_device_name(0)}
    if projected_decode:
        built.update(producer="compiled_packed", packed=True, compile_mode=COMPILE_MODE, static=True)
        if validate is not None:
            built["checks"] = checks
    if native and hidden and c > 1:
        built["query_layout"] = "packed_view" if direct or query_view else "contiguous"
    if scope is not None:
        lengths = [min(segment, c - i) for i in range(0, c, segment)] if segment else [c]
        built.update(retained=retained, seed=cell.seed, draw_protocol=DRAW_PROTOCOL,
                     input_projection=bool(hidden), output_width=hidden if out_weight is not None else heads * dv,
                     prefix_source="drawn" if context else "empty" if retained else "none",
                     tail=[context, context + c] if retained else None, num_splits=0,
                     output_projection=out_weight is not None, segments=lengths, segment_count=len(lengths),
                     head_blocks=[[0, kv_heads]], split_owner="caller" if segment else "none",
                     state_bytes=built["cache_bytes"] if retained else 0, decode=c == 1 and retained,
                     workload=("decode" if c == 1 and retained else "continued" if context
                               else "retaining" if retained else "stateless"))
        if direct:
            built["cache_bytes"] = 0
    kv = (cache_k, cache_v)
    state = retained
    built["inventory"] = inventory(state=kv if state else (),
                                   inputs=(q, tail_k, tail_v, x, kv if not state and not hidden else ()),
                                   parameters=(w, out_weight), outputs=(),
                                   workspace=kv if hidden and not state else (), benchmark_only=())
    return Timed(launch=launch, built=built, reset=None if native else use)

