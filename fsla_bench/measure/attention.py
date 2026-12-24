"""THE ATTENTION REFERENCE: causal attention through torch's forced flash backend, on a central QKV cell.

    flash(cell, params) -> Timed    a timing entry of fsla-devtools' timing system: its launch, what it built, its reset

`measure/sessions.bzl` declares it a timing entry on every QKV cell a group names, in the bench's bundle. The cell is
fsla-devtools' (`fsla_devtools.cells.qkv`, in the one form: tokens, value width, heads `H`, batch `B`, dtype, causal)
and its tensors are the central draw (`fsla_devtools.cells.qkv.realize`), so every library timed on a QKV cell reads
the same queries, keys and values. The call runs through Dao's FlashAttention-2 as torch compiles it, or -- parameter
`impl` -- FA3 (Hopper) or FA4 (Blackwell: the CuTe DSL FlashAttention, the lock's `flash-attn-4`), which torch
registers. Torch dispatches every flash call of a process to the one implementation active, and the entries of a bundle
share its processes, so each entry makes its own implementation the process's before its every call, outside the
stopwatch's window (its `reset`): entries of two implementations interleave in one session, and each call runs on its
entry's. The backend is forced, so torch refuses a call flash cannot take rather than timing its math or memory-
efficient backend; building the entry makes one call, so that refusal is recorded as the entry's failure before anything
is timed. Each sample is one call under devtools' stopwatch, which captures the entry's `launch` itself into a CUDA graph and
replays it (its GPU time, and the kernels' breakdown where the session traces). The entry records torch's version and the
active implementation.

THE INCREMENTAL CELL: with parameter `context` = T the cell's tokens are c
NEW tokens after T already absorbed -- their queries attend over a KV cache of T + c keys, bottom-right causal (each new
token sees the whole context and the chunk before it); the context's keys and values are drawn once at build from the
cell's seed plus one, the chunk's are the cell's. With `hidden` = h the call also projects the chunk: one matrix product
of the c tokens' hidden states `[batch, c, h]` by the QKV weights `[h, 3 x heads x dv]` for every head at once, the new
keys and values written into the cache's tail -- the layer level, the side an FSLA layer's producer stands beside.
`heads` overrides the cell's heads (a layer's projection is one GEMM for all of them). A call with `hidden` draws none of
the cell's queries, keys or values (its projection replaces the query and overwrites the cache's tail): the entry holds its
cache, its hidden state and its weights, drawn from the cell's seed plus one. Without parameters the call is
the whole causal sequence from zero tokens, N = L's whole-sequence case.

THE DECODED TOKEN (parameter `decode`): the cell's tokens are a sequence of `T`, and the call decodes its LAST one --
its query attends over the cache of all `T` keys (bottom-right causal, so over every one): without `hidden` the cell's
own last query over its own keys and values; with `hidden` that one token's hidden state `[batch, 1, h]` projected by
the QKV GEMM for every head, its key and value written at the cache's last place and its query attending, over a cache
of `T - 1` keys drawn as a context's are -- the layer level, beside an FSLA layer's decoded token (fsla's
`layer_decode`). `context` is then the cell's (`T - 1`) and is not given.

GROUPED-QUERY ATTENTION (parameter `kv_heads` = H_kv): the cell's `H` heads are the QUERY heads and keys and values have
H_kv of them, each shared by G = H / H_kv query heads (G = 1 is multi-head attention). The cell's own draw supplies the
queries and the first H_kv heads of its keys and values; the call is torch's flash op on the unequal head counts, which both
FA2 and FA4 take natively -- keys and values are never repeated to H heads. With `hidden` the projection is one GEMM of
`[hidden, (H + 2 x H_kv) x dv]`: the queries' heads and the two H_kv-head blocks.

FA4'S OWN DECODE PATH (parameter `native` = 1, with `impl` FA4): torch's registered FA4 hands the kernel `num_splits = 1`
whatever the call, so one query token over a long cache runs on `batch x kv_heads` CTAs. FA4's own interface
(`flash_attn.cute.interface.flash_attn_func`) takes `num_splits < 1` as automatic: for one query token per sequence on
Blackwell it selects the swap-AB decode kernel (`flash_fwd_decode_sm100`) and splits the keys across the card, then
combines. A `native` call is that call, on the same cache and the same projection; the kernels the call launched are in the
session's breakdown (a group that holds it traces `cuda`). The prefix's cache is built once and the call rewrites only its
new tokens' keys and values with the bytes it wrote before, so every call reads the same cache and nothing needs
restoring between calls. What the entry reports records the cache's bytes.

Native FA4 projects one new token with a fixed-shape compiled producer and one packed KV write.
Setup uses the same producer eagerly for validation and records the errors against FP64. The stopwatch
captures the compiled producer and native attention together.

Which attention cell stands beside which FSLA cells is a group's (`groups.py`).
"""
from __future__ import annotations

#: the parameters the entry reads: the context T, the hidden width h (0: attention alone), the heads (the cell's when
#: 0), the flash implementation torch is to dispatch to (`FA3` on Hopper, `FA4` on Blackwell; torch's own FA2 when
#: absent), whether the call decodes the cell's last token alone (`decode`, 1), and the key and value heads (`kv_heads`,
#: grouped-query attention: the heads' divisor; the heads when 0), and whether the call goes through FA4's own interface
#: with its automatic key splits (`native`, 1: FA4's decode path for one query token)
PARAMS = ("context", "hidden", "heads", "impl", "decode", "kv_heads", "native", "scope", "retain", "segment")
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
    from torch.nn.attention import (
        SDPBackend,
        activate_flash_attention_impl,
        current_flash_attention_impl,
        list_flash_attention_impls,
        restore_flash_attention_impl,
        sdpa_kernel,
    )

    if cell.kind != "qkv":
        raise TypeError(f"the attention reference takes a QKV cell (fsla_devtools.cells.qkv), got a {cell.kind} cell")
    unknown = sorted(set(params) - set(PARAMS))
    if unknown:
        raise ValueError(f"the attention reference reads {PARAMS}, got {unknown}")
    context, hidden = int(params.get("context", 0)), int(params.get("hidden", 0))
    decode = int(params.get("decode", 0))
    if decode not in (0, 1) or (decode and context):
        raise ValueError(f"`decode` is 0 or 1, and a decoded token's context is its cell's tokens less one (no "
                         f"`context`): got decode {decode}, context {context}")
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
    #: THE IMPLEMENTATION is the entry's: torch dispatches every flash call of the process to the one active, and the
    #: bundle's entries share the process, so `use` makes this entry's the active one before each call (FA2: none
    #: activated) and refuses a call torch would not dispatch to it, never timing it on another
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
    if decode:
        c, context = 1, cell.tokens - 1
    scope = params.get("scope")
    retain = int(params.get("retain", 0))
    segment = int(params.get("segment", 0))
    if scope is not None:
        if scope not in ("op", "projected", "full") or (scope == "op") != (hidden == 0):
            raise ValueError("scope needs ready operands for op or hidden inputs for projected/full")
        if not native or decode or not cell.causal or retain not in (0, 1) or (context and not retain):
            raise ValueError("explicit scope requires native causal FA4, explicit context and retention for a prefix")
        if segment and (segment < 1 or segment >= c or not hidden):
            raise ValueError("only projected/full calls can split the input into shorter segments")
    elif "retain" in params or "segment" in params:
        raise ValueError("retain and segment require an explicit scope")
    append = scope == "op" and bool(retain)
    direct = scope is not None and not retain and not segment
    projected_decode = bool(impl == "FA4" and hidden and c == 1 and not direct and (native or decode or context))
    native = native or projected_decode
    dtype = cell.torch_dtype
    #: A PROJECTED ENTRY (`hidden`) draws no QKV: the projection replaces its query and overwrites the cache's tail, so the
    #: cell's tensors would stay live, three of them at the cell's size, in every process that holds the entry. Its cache,
    #: input and weights come from the entry's own generator, which `realize` does not touch
    q, k, v = realize(cell) if not hidden and heads == cell.H else (None, None, None)
    generator = torch.Generator(device=DEVICE).manual_seed(cell.seed + 1)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEVICE, dtype=torch.float32, generator=generator) * scale).to(dtype)

    tail_k = tail_v = x = w = out_weight = None
    if append:
        tail_k, tail_v = (t[:, :kv_heads].clone(memory_format=torch.contiguous_format) for t in (k, v))
        cache_k = draw(b, kv_heads, context + c, dv)
        cache_v = draw(b, kv_heads, context + c, dv)
    elif direct and hidden:
        cache_k = cache_v = None
    elif not hidden and (decode or not context):
        if decode:
            q = q[:, :, -1:].clone(memory_format=torch.contiguous_format)
        #: A one-batch head slice may already be contiguous while retaining every discarded head.
        cache_k = k[:, :kv_heads].clone(memory_format=torch.contiguous_format) if grouped else k
        cache_v = v[:, :kv_heads].clone(memory_format=torch.contiguous_format) if grouped else v
    elif projected_decode:
        cache = torch.empty((2, b, kv_heads, context + c, dv), device=DEVICE, dtype=dtype)
        cache_k, cache_v = cache.unbind(0)
        cache_k.copy_(draw(b, kv_heads, context + c, dv))
        cache_v.copy_(draw(b, kv_heads, context + c, dv))
    else:
        cache_k = draw(b, kv_heads, context + c, dv)
        cache_v = draw(b, kv_heads, context + c, dv)
        if q is not None:
            cache_k[:, :, context:] = k[:, :kv_heads]
            cache_v[:, :, context:] = v[:, :kv_heads]
    del k, v
    if hidden:
        x = draw(b, c, hidden)
        w = draw(hidden, (heads + 2 * kv_heads) * dv, scale=hidden ** -0.5)

        if scope == "full":
            out_weight = draw(hidden, heads * dv, scale=(heads * dv) ** -0.5)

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
            if not (context or hidden or decode or grouped):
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
        return attend(new_q.contiguous(), cache_k[:, :, :stop], cache_v[:, :, :stop])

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

    use()
    if projected_decode:
        with torch.no_grad():
            checks = _check_decode(produce, attend, cache, x, w, heads, kv_heads, dv)
    if validate is not None:
        validate(launch, context, heads, kv_heads, dv, (cache_k, cache_v), (q, tail_k, tail_v), (x, w, out_weight))
    launch()

    #: THE ENTRY'S LEVEL (Blake, 2026-12-14): attention alone prices the op, attention with its QKV projection (`hidden`) the
    #: layer, so a reading pairs it with FSLA's entries of its own level (a prefill beside the bare call, a layer's
    #: prefill beside the projected one)
    level = "layer" if hidden else "op"
    built = {"cell": cell.name, "level": level, "library": "torch", "torch": torch.__version__, "backend": "flash",
             "implementation": current_flash_attention_impl() or "FA2", "tokens": c, "context": context,
             "hidden": hidden, "decode": bool(decode), "kv_heads": kv_heads, "group": heads // kv_heads,
             "projection": "torch.compile" if projected_decode else "cublas" if hidden else None,
             "d_v": dv,
             "heads": heads, "batch": b, "dtype": DTYPES[cell.dtype], "causal": cell.causal,
             "mask": "bottom-right" if (context or hidden or decode or grouped) else "full", "native": bool(native),
             "cache_bytes": 2 * b * kv_heads * (context + c) * dv * dtype.itemsize,
             "device": torch.cuda.get_device_name(0)}
    if projected_decode:
        built.update(producer="compiled_packed", packed=True, compile_mode=COMPILE_MODE, static=True, checks=checks)
    if scope is not None or projected_decode:
        retained = bool(retain) if scope else True
        lengths = [min(segment, c - i) for i in range(0, c, segment)] if segment else [c]
        built.update(scope=scope or "projected", retained=retained, seed=cell.seed, draw_seed=cell.seed + 1,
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
    state = built.get("retained", bool(context or decode))
    built["inventory"] = inventory(state=kv if state else (),
                                   inputs=(q, tail_k, tail_v, x, kv if not state and not hidden else ()),
                                   parameters=(w, out_weight), outputs=(),
                                   workspace=kv if hidden and not state else (), benchmark_only=())
    return Timed(launch=launch, built=built, reset=use)

