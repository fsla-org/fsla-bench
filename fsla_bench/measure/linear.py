"""THE DENSE LINEAR-ATTENTION REFERENCE: standard linear attention from flash-linear-attention (FLA), on a central QKV cell.

    fla_linear(cell, params) -> Timed    a timing entry of fsla-devtools' timing system: its launch, what it built, its reset

`measure/sessions.bzl` declares it a timing entry on every QKV cell a group names it on, in the bench's bundle. FLA's
`chunk_linear_attn` (the fork the bench's environment holds) is the recurrence `S_t = S_{t-1} + k_t v_t^T`,
`o_t = q_t S_t` with a state `S` of `d_k x d_v` per head, in bf16 over 64-token chunks: the state a
sparse FSLA state of N = d_k leaves stands against. The cell is fsla-devtools' (`fsla_devtools.cells.qkv`): its tokens,
its value width and its heads, its values the central draw's; the queries and keys are not the cell's, which are
`dv` wide: parameter `dk` is their feature dimension (65,536 is FSLA's N), drawn from the cell's seed plus one at build.
The entry is evidence of what a dense state of that width costs, not a competitor: where FLA refuses the width or the
device cannot hold it, building the entry makes one call and that refusal is recorded as the entry's failure, as torch's
refusal of a flash call is, before anything is timed. Each sample is one call under devtools' stopwatch, which captures the
entry's `launch` into a CUDA graph and replays it; a call carries no state.

THE SCOPED ENTRIES: with an explicit scope the call is causal, normalized BF16 prefill. It starts at positive
projected features (op), hidden states (projected) or the provided LinearAttention layer's input (full). An explicit
segment length of 1024 splits hidden input before projection. A retaining call writes both recurrence components
to stable storage. The other entries below keep their original parameter sets and meanings.

THE HISTORICAL ENTRY'S LEVEL: without parameter `hidden` the call is the OP, `chunk_linear_attn` alone on the queries and keys
drawn at build, NORMALIZED (`normalize=True`: the output divided by the queries' product with the running sum of the keys,
as FSLA's and FA4's attention-only outputs are), and the cell's values; parameter `norm` = 0 (the op only) leaves it
unnormalized, the form of the records stored in it. With `hidden` = h (the model width of the layer, the cell family's
256) the call is the LAYER, timed in the one call: a hidden state `x` of `[batch, tokens, h]` (drawn once at build from
the cell's seed plus one) is projected by bf16 GEMMs to the queries and keys of width `dk` and the values of width `dv`
for each of the cell's heads, the feature map `elu + 1` (standard linear attention's) is applied to the queries and keys,
FLA's `chunk_linear_attn` runs NORMALIZED (`normalize=True`: the output divided by the queries' product with the running
sum of the keys), and the call returns the heads' values `[batch, tokens, heads * dv]`: the scope of FSLA's and FA4's layer
entries, which leave the output projection out. Parameter `out` = 1 adds the output projection back to `h` (the scope of the
records stored with it, kept under its own parameter). The weights are drawn once
at build, scaled by one over the root of their input width. A dense map's projections cost `h x dk` a token where a
factored map's cost `h x` the sum of its factors, so the layer level prices what the op level leaves out.
"""
from __future__ import annotations

#: the parameters the entry reads: the queries' and keys' feature dimension `dk`, the layer's model width `hidden` (0: the
#: op alone), `out` (1: the layer's output projection too; 0, the default: none, as FSLA's and FA4's layer entries) and
#: `norm` (0: the op unnormalized; 1, the default: normalized, as the layer always is)
PARAMS = ("dk", "hidden", "out", "norm")


def fla_linear(cell, params):
    if "scope" in params:
        return _prefill(cell, params)
    return _legacy(cell, params)


def _legacy(cell, params):
    import torch
    from fla.ops.linear_attn import chunk_linear_attn
    from fsla_devtools.cells.form import DTYPES
    from fsla_devtools.cells.qkv import realize
    from fsla_devtools.timing import Timed
    from fsla_devtools.timing.memory import inventory

    if cell.kind != "qkv":
        raise TypeError(f"the linear-attention reference takes a QKV cell (fsla_devtools.cells.qkv), got a {cell.kind} cell")
    unknown = sorted(set(params) - set(PARAMS))
    if unknown or "dk" not in params:
        raise ValueError(f"the linear-attention reference reads {PARAMS} and needs `dk`, got {sorted(params)}")
    dk, hidden, out, norm = (int(params["dk"]), int(params.get("hidden", 0)), int(params.get("out", 0)),
                             int(params.get("norm", 1)))
    if dk < 1 or hidden < 0 or out not in (0, 1) or (out and not hidden) or norm not in (0, 1) or (hidden and not norm):
        raise ValueError(f"`dk` is a feature dimension of at least 1, `hidden` a width, `out` 0 or 1 (1 only with a "
                         f"`hidden`) and `norm` 0 or 1 (0 only without one): got {dk}, {hidden}, {out}, {norm}")
    b, h, t, dv = cell.B, cell.H, cell.tokens, cell.dv
    dtype = cell.torch_dtype
    generator = torch.Generator(device="cuda").manual_seed(cell.seed + 1)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", dtype=torch.float32, generator=generator) * scale).to(dtype)

    if hidden:
        #: the layer's hidden state and weights: the queries and keys come out of the GEMMs, never drawn
        x = draw(b, t, hidden)
        w_q, w_k = (draw(hidden, h * dk, scale=hidden ** -0.5) for _ in range(2))
        w_v = draw(hidden, h * dv, scale=hidden ** -0.5)
        if out:
            w_o = draw(h * dv, hidden, scale=(h * dv) ** -0.5)
    else:
        _, _, v = realize(cell)
        v = v.transpose(1, 2).contiguous()
        #: drawn a block of tokens at a time, so the float32 draw never holds a width-`dk` tensor whole
        q, k = (torch.empty(b, t, h, dk, device="cuda", dtype=dtype) for _ in range(2))
        for tensor in (q, k):
            for start in range(0, t, 1024):
                tensor[:, start:start + 1024] = draw(b, min(1024, t - start), h, dk)

    def feature_map(tensor):
        #: `elu + 1` in place: the projection's output is the only tensor of its width
        return torch.nn.functional.elu(tensor, inplace=True).add_(1)

    def launch():
        with torch.no_grad():
            if not hidden:
                return chunk_linear_attn(q, k, v, normalize=bool(norm))[0]
            q_, k_ = (feature_map(torch.matmul(x, w).view(b, t, h, dk)) for w in (w_q, w_k))
            v_ = torch.matmul(x, w_v).view(b, t, h, dv)
            o = chunk_linear_attn(q_, k_, v_, normalize=True)[0].reshape(b, t, h * dv)
            return torch.matmul(o, w_o) if out else o

    launch()
    built = {"cell": cell.name, "level": "layer" if hidden else "op", "library": "fla",
             "torch": torch.__version__, "backend": "chunk_linear_attn",
             "tokens": t, "d_k": dk, "hidden": hidden, "d_v": dv, "heads": h, "batch": b, "dtype": DTYPES[cell.dtype],
             "normalize": bool(norm), "feature_map": "elu+1" if hidden else None,
             "projection": "cublas" if hidden else None, "output_projection": bool(out), "state_per_head": dk * dv,
             "device": torch.cuda.get_device_name(0)}
    built["inventory"] = inventory(state=(), inputs=x if hidden else (q, k, v),
                                   parameters=(w_q, w_k, w_v, w_o if out else None) if hidden else (),
                                   outputs=(), workspace=(), benchmark_only=())
    return Timed(launch=launch, built=built)


def prefill_plan(cell, params):
    """The plan a host can check before any device allocation. One explicit plan per label, never an implicit retry."""
    if cell.kind != "qkv" or cell.dtype != "bf16" or not cell.causal:
        raise ValueError("normalized FLA prefill needs a causal bf16 QKV cell")
    if set(params) - {"dk", "hidden", "scope", "segment", "retain"}:
        raise ValueError(f"unexpected FLA prefill parameters {params}")
    dk, hidden, scope = params.get("dk"), params.get("hidden"), params.get("scope")
    segment, retain = params.get("segment", 0), params.get("retain", 0)
    if not all(type(x) is int and x > 0 for x in (dk, hidden)) or scope not in ("op", "projected", "full"):
        raise ValueError("FLA prefill needs positive integer dk and hidden, and scope op, projected or full")
    if (type(segment) is not int or segment not in (0, 1024)
            or not isinstance(retain, int) or retain not in (0, 1)):
        raise ValueError("FLA prefill accepts segment 0 or 1024 and retain 0 or 1")
    b, c, h, dv = cell.B, cell.tokens, cell.H, cell.dv
    if min(b, c, h, dv) < 1:
        raise ValueError("FLA prefill dimensions must be positive")
    if segment and (scope == "op" or c <= segment):
        raise ValueError("only a multi-segment projected or full prefill can split the hidden input")
    length = segment or c
    segments = [min(length, c - i) for i in range(0, c, length)]
    backends = ["fused_recurrent_linear_attn" if n <= 64 else "chunk_linear_attn" for n in segments]
    # The token-stride products in chunk_fwd_kernel_h and chunk_global_cumsum_vector_kernel and the
    # chunk-state address range need separate checks. Crossing a bound is unresolved risk, never a proven fault.
    extents = {"qk": b * length * h * dk, "v": b * length * h * dv, "state": b * h * dk * dv}
    if length > 64:
        extents["chunks"] = ((length + 63) // 64) * extents["state"]
    # The op also forms its features from these weights at setup. The layer keeps its input and weights.
    qk_bytes = 4 * extents["qk"]
    weights = 2 * hidden * h * (2 * dk + dv + (dv if scope == "full" else 0))
    hidden_bytes = 2 * b * c * hidden
    lower = weights + hidden_bytes + qk_bytes
    resident = qk_bytes + 2 * extents["v"] if scope == "op" else weights + hidden_bytes
    if retain:
        resident += b * h * dk * (4 * dv + 2)
    return {"scope": scope, "level": "op" if scope == "op" else "layer",
            "workload": "retaining_prefill" if retain else "stateless_prefill",
            "context": 0, "tokens": c, "batch": b, "heads": h, "d_k": dk, "d_v": dv, "hidden": hidden,
            "dtype": "bfloat16", "causal": True, "retained": bool(retain), "normalize": True,
            "feature_map": "elu+1", "feature_source": "seeded_projection", "projection": scope != "op",
            "output_projection": scope == "full", "seed": cell.seed, "draw_seed": cell.seed + 1,
            "segments": segments, "segment_count": len(segments), "split_owner": "caller" if segment else "none",
            "head_blocks": [[0, h]], "backend": backends[0] if len(set(backends)) == 1 else "mixed",
            "backends": backends, "state_per_head": dk * dv, "qk_bytes": qk_bytes,
            "weight_bytes": weights, "lower_bound_bytes": lower, "resident_bytes": resident,
            "index_extents": extents}


def _preflight(plan, capacity, available):
    request = (f"FLA {plan['scope']} B={plan['batch']} H={plan['heads']} N={plan['d_k']} C={plan['tokens']} "
               f"segment={plan['segments'][0]} count={plan['segment_count']}")
    need = plan["lower_bound_bytes"]
    if need > capacity:
        raise ValueError(f"estimated_infeasible: {request} needs at least {need} bytes, capacity {capacity}")
    for what, count in plan["index_extents"].items():
        if count > 2**31:
            raise ValueError(f"indexing_risk: {request} {what} spans {count} elements, signed offsets unverified")
    if need > available:
        raise ValueError(f"session_memory_pressure: {request} needs at least {need} bytes, available {available}")


def _inputs(plan, device):
    """Same BF16 operands across scopes. Draw each weight in [in,out] order, store only Linear's [out,in]."""
    import torch

    generator = torch.Generator(device=device).manual_seed(plan["draw_seed"])
    d, h, dk, dv = plan["hidden"], plan["heads"], plan["d_k"], plan["d_v"]
    options = {"generator": generator, "device": device, "dtype": torch.float32}
    x = torch.randn(plan["batch"], plan["tokens"], d, **options).bfloat16()

    def weight(inputs, outputs):
        w = torch.empty(outputs, inputs, device=device, dtype=torch.bfloat16)
        rows = max(1, 2**23 // outputs)
        for start in range(0, inputs, rows):
            shape = min(inputs - start, rows), outputs
            draw = torch.randn(*shape, **options).mul_(inputs ** -0.5)
            w[:, start:start + rows].copy_(draw.T)
        return w

    weights = weight(d, h * dk), weight(d, h * dk), weight(d, h * dv)
    if plan["scope"] == "full":
        weights += (weight(h * dv, d),)
    return x, weights


def _project(x, weights, heads):
    import torch.nn.functional as F

    q, k, v = (F.linear(x, w).unflatten(-1, (heads, -1)) for w in weights)
    return F.elu(q, inplace=True).add_(1), F.elu(k, inplace=True).add_(1), v


def _layer(plan, weights):
    import torch
    from fla.layers import LinearAttention

    d, h, dk, dv = plan["hidden"], plan["heads"], plan["d_k"], plan["d_v"]
    # Do not materialize another set of initialized weights before binding the seeded draws.
    with torch.device("meta"):
        layer = LinearAttention(mode="chunk", hidden_size=d, num_heads=h, num_kv_heads=h,
                                expand_k=h * dk / d, expand_v=h * dv / d, feature_map="elu",
                                do_feature_map_norm=True, output_norm="identity", norm_q=False, norm_k=False,
                                layer_idx=0)
    if (layer.head_k_dim, layer.head_v_dim) != (dk, dv) or not layer.do_feature_map_norm:
        raise ValueError("FLA layer changed the requested dimensions or normalization")
    projections = layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj
    for proj, w in zip(projections, weights, strict=True):
        if proj.weight.shape != w.shape or not w.is_contiguous():
            raise ValueError("FLA projection weight layout mismatch")
        proj.weight = torch.nn.Parameter(w, requires_grad=False)
    return layer.eval()


def _state_sizes(state):
    if state is None:
        return 0, 0
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in state}
    return sum(t.numel() * t.element_size() for t in state), sum(storage.values())


def _attention(qkv, state, keep):
    from fla.ops.linear_attn import chunk_linear_attn, fused_recurrent_linear_attn

    fn = fused_recurrent_linear_attn if qkv[0].shape[1] <= 64 else chunk_linear_attn
    return fn(*qkv, initial_state=state, output_final_state=keep, normalize=True)


class _Prefill:
    """One draw. A graph writes continuation to the very addresses its next replay reads."""

    def __init__(self, plan, device):
        import torch

        self.plan = plan
        self.layer = self.state = None
        b, h, dk, dv = plan["batch"], plan["heads"], plan["d_k"], plan["d_v"]
        x, weights = _inputs(plan, device)
        if plan["scope"] == "op":
            self.qkv = _project(x, weights, h)
        else:
            self.x = x
            if plan["scope"] == "full":
                self.layer = _layer(plan, weights)
            else:
                self.weights = weights
        if plan["retained"]:
            self.state = (torch.zeros(b, h, dk, dv, device=device, dtype=torch.float32),
                          torch.zeros(b, 1, h, dk, device=device, dtype=torch.bfloat16))

    def inventory(self):
        from fsla_devtools.timing.memory import inventory

        weights = tuple(self.layer.parameters()) if self.layer is not None else getattr(self, "weights", ())
        buffers = tuple(self.layer.buffers()) if self.layer is not None else ()
        return inventory(state=self.state, inputs=self.qkv if self.plan["scope"] == "op" else self.x,
                         parameters=weights, outputs=(), workspace=buffers, benchmark_only=())

    def reset(self):
        for t in self.state:
            t.zero_()

    def _check(self, state):
        import torch

        p = self.plan
        b, h, dk, dv = p["batch"], p["heads"], p["d_k"], p["d_v"]
        kv, z = state
        if kv is None or z is None or kv.shape != (b, h, dk, dv) or z.shape != (b, 1, h, dk):
            raise ValueError("FLA continuation needs both numerator [B,H,N,dv] and running key sum [B,1,H,N]")
        if kv.dtype != torch.float32 or z.dtype != torch.bfloat16:
            raise ValueError("FLA continuation precision changed")

    def launch(self, *, inspect=False):
        import torch

        with torch.no_grad():
            state = self.state
            p = self.plan
            cache = None
            if self.layer is not None and (state is not None or p["segment_count"] > 1):
                from fla.models.utils import Cache

                cache = Cache()
                if state is not None:
                    cache.update(recurrent_state=state, layer_idx=0, offset=0)
            parts = []
            start = 0
            for length in p["segments"]:
                end = start + length
                keep = p["retained"] or end < p["tokens"]
                if self.layer is not None:
                    y, _, _ = self.layer(self.x[:, start:end], past_key_values=cache, use_cache=keep)
                    state = cache[0]["recurrent_state"] if keep else None
                elif p["scope"] == "op":
                    y, state = _attention(self.qkv, state, keep)
                else:
                    qkv = _project(self.x[:, start:end], self.weights, p["heads"])
                    y, state = _attention(qkv, state, keep)
                    del qkv
                    y = y.flatten(2)
                if keep:
                    self._check(state)
                    if inspect:
                        logical, backing = _state_sizes(state)
                        p["handoff_bytes"] = logical
                        p["handoff_storage_bytes"] = max(p.get("handoff_storage_bytes", 0), backing)
                parts.append(y)
                start = end
            if self.state is not None:
                for dst, src in zip(self.state, state, strict=True):
                    dst.copy_(src)
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def _prefill(cell, params):
    import torch
    from fsla_devtools.timing import Timed

    plan = prefill_plan(cell, params)
    free, capacity = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    _preflight(plan, capacity, available)
    if plan["segment_count"] > 1:
        whole = prefill_plan(cell, dict(params, segment=0))
        try:
            _preflight(whole, capacity, available)
        except ValueError as exc:
            plan["fallback_reason"] = str(exc)
        else:
            plan["fallback_reason"] = "explicit segmented validation"
    subject = _Prefill(plan, "cuda")
    y = subject.launch(inspect=True)
    width = plan["hidden"] if plan["scope"] == "full" else plan["heads"] * plan["d_v"]
    tail = (plan["heads"], plan["d_v"]) if plan["scope"] == "op" else (width,)
    if y.shape != (plan["batch"], plan["tokens"], *tail):
        raise ValueError(f"FLA output {tuple(y.shape)} has incorrect dimensions")
    if subject.state is not None:
        subject.reset()
    logical, backing = _state_sizes(subject.state)
    built = dict(plan, cell=cell.name, library="fla", torch=torch.__version__, device=torch.cuda.get_device_name(0),
                 state_bytes=logical, state_storage_bytes=backing, inventory=subject.inventory())
    return Timed(launch=subject.launch, built=built, reset=subject.reset if subject.state is not None else None)
