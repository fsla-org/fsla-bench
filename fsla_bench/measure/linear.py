"""FLA causal BF16 prefill with matching op, projected and layer boundaries.

All scopes use the same seeded projections and normalized linear attention. The layer
includes the output map. A segmented call hands its recurrence to the next segment and
a retaining call copies both state components into stable storage for graph replay.
"""
from __future__ import annotations

from fsla_devtools.cells.streams import PROTOCOL as DRAW_PROTOCOL
from fsla_devtools.cells.streams import Stream


def prefill_plan(cell, params):
    """The plan a host can check before any device allocation. One explicit plan per label, never an implicit retry."""
    if cell.kind != "qkv" or cell.dtype != "bf16" or not cell.causal:
        raise ValueError("normalized FLA prefill needs a causal bf16 QKV cell")
    if set(params) - {"dk", "hidden", "scope", "segment", "retain"}:
        raise ValueError(f"unexpected FLA prefill parameters {params}")
    dk, hidden, scope = params.get("dk"), params.get("hidden"), params.get("scope")
    segment, retain = params.get("segment", 0), params.get("retain", 0)
    if not all(type(x) is int and x > 0 for x in (dk, hidden)) or scope not in ("op", "projected", "layer"):
        raise ValueError("FLA prefill needs positive integer dk and hidden, and scope op, projected or layer")
    if (type(segment) is not int or segment not in (0, 1024)
            or not isinstance(retain, int) or retain not in (0, 1)):
        raise ValueError("FLA prefill accepts segment 0 or 1024 and retain 0 or 1")
    b, c, h, dv = cell.B, cell.tokens, cell.H, cell.dv
    if min(b, c, h, dv) < 1:
        raise ValueError("FLA prefill dimensions must be positive")
    if segment and (scope == "op" or c <= segment):
        raise ValueError("only a multi-segment projected or layer prefill can split the hidden input")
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
    weights = 2 * hidden * h * (2 * dk + dv + (dv if scope == "layer" else 0))
    hidden_bytes = 2 * b * c * hidden
    lower = weights + hidden_bytes + qk_bytes
    resident = qk_bytes + 2 * extents["v"] if scope == "op" else weights + hidden_bytes
    if retain:
        resident += b * h * dk * (4 * dv + 2)
    return {"scope": scope, "level": scope,
            "workload": "retaining" if retain else "stateless",
            "subject": f"{scope}_prefill_{'retaining' if retain else 'stateless'}",
            "context": 0, "tokens": c, "batch": b, "heads": h, "d_k": dk, "d_v": dv, "hidden": hidden,
            "dtype": "bfloat16", "causal": True, "retained": bool(retain), "normalize": True,
            "feature_map": "elu+1", "feature_source": "seeded_projection", "projection": scope != "op",
            "output_projection": scope == "layer", "seed": cell.seed, "draw_protocol": DRAW_PROTOCOL,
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

    seed = plan["seed"]
    d, h, dk, dv = plan["hidden"], plan["heads"], plan["d_k"], plan["d_v"]
    options = {"device": device, "dtype": torch.float32}
    x = torch.randn(plan["batch"], plan["tokens"], d,
                    generator=Stream.HIDDEN.generator(seed, device), **options).bfloat16()

    def weight(role, inputs, outputs):
        generator = role.generator(seed, device)
        w = torch.empty(outputs, inputs, device=device, dtype=torch.bfloat16)
        rows = max(1, 2**23 // outputs)
        for start in range(0, inputs, rows):
            shape = min(inputs - start, rows), outputs
            draw = torch.randn(*shape, generator=generator, **options).mul_(inputs ** -0.5)
            w[:, start:start + rows].copy_(draw.T)
        return w

    weights = (weight(Stream.QUERY_WEIGHT, d, h * dk), weight(Stream.KEY_WEIGHT, d, h * dk),
               weight(Stream.VALUE_WEIGHT, d, h * dv))
    if plan["scope"] == "layer":
        weights += (weight(Stream.OUTPUT_WEIGHT, h * dv, d),)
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
            if plan["scope"] == "layer":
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


def fla_linear(cell, params):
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
    width = plan["hidden"] if plan["scope"] == "layer" else plan["heads"] * plan["d_v"]
    tail = (plan["heads"], plan["d_v"]) if plan["scope"] == "op" else (width,)
    if y.shape != (plan["batch"], plan["tokens"], *tail):
        raise ValueError(f"FLA output {tuple(y.shape)} has incorrect dimensions")
    if subject.state is not None:
        subject.reset()
    logical, backing = _state_sizes(subject.state)
    built = dict(plan, cell=cell.name, library="fla", torch=torch.__version__, device=torch.cuda.get_device_name(0),
                 state_bytes=logical, state_storage_bytes=backing, inventory=subject.inventory())
    return Timed(launch=subject.launch, built=built, reset=subject.reset if subject.state is not None else None)
