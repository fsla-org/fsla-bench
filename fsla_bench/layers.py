"""Trainable layer implementations. Callers own inputs, initialization and state storage."""

import torch
from torch import nn
from torch.nn import functional as F


def fa4(query, keys, values, *, causal=True):
    """The native CuTe entry consumes [batch, tokens, heads, width]."""
    from flash_attn.cute.interface import flash_attn_func

    out = flash_attn_func(query, keys, values, causal=causal, softmax_scale=query.size(-1) ** -0.5, num_splits=0)
    y = out[0] if isinstance(out, tuple) else out
    if torch.is_grad_enabled() and query.requires_grad and y.grad_fn is None:
        raise RuntimeError("unsupported_derivative: detached native FA4 output")
    return y


def project_packed(x, w, slot, heads, kv_heads, dv):
    """Single-token specialization. K and V occupy adjacent blocks of the packed projection."""
    b = x.shape[0]
    q, kv = (x @ w).split((heads * dv, 2 * kv_heads * dv), dim=-1)
    slot.copy_(kv.view(b, 1, 2, kv_heads, dv).permute(2, 0, 3, 1, 4))
    return q.view(b, 1, heads, dv).transpose(1, 2).contiguous()


def _qkv(x, w, heads, kv_heads, dv):
    parts = (x @ w).split((heads * dv, kv_heads * dv, kv_heads * dv), dim=-1)
    return tuple(block.unflatten(-1, (-1, dv)) for block in parts)


def projected(x, w, heads, kv_heads, dv, attend, *, cache=None, context=0, segment=0, query_view=False):
    """Return head-first vectors. Segments append to caller storage before attending to the prefix."""
    def part(start, end):
        part_x = x[:, start:end] if segment else x
        q, k, v = (block.transpose(1, 2) for block in _qkv(part_x, w, heads, kv_heads, dv))
        if cache is None:
            return attend(q, k, v)
        keys, values = cache
        stop = context + end
        keys[:, :, context + start:stop] = k
        values[:, :, context + start:stop] = v
        return attend(q if query_view else q.contiguous(), keys[:, :, :stop], values[:, :, :stop])

    tokens = x.shape[1]
    if segment:
        return torch.cat([part(i, min(i + segment, tokens)) for i in range(0, tokens, segment)], dim=2)
    return part(0, tokens)


def native_heads(q, k, v, *, causal=True):
    return fa4(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal).transpose(1, 2)


class FlashAttention(nn.Module):
    """Packed [in, Q|K|V] projection, native causal FA4 and the output map."""

    def __init__(self, hidden, heads, kv_heads, dv, *, weights=None, trainable=True):
        super().__init__()
        self.heads, self.kv_heads, self.dv = heads, kv_heads, dv
        width = (heads + 2 * kv_heads) * dv
        if weights is None:
            qkv = torch.empty(hidden, width, dtype=torch.bfloat16)
            nn.init.kaiming_uniform_(qkv.T, a=5**0.5)
            out = nn.Linear(heads * dv, hidden, bias=False, dtype=torch.bfloat16).weight
        else:
            qkv, out = weights
        if (heads % kv_heads or qkv.shape != (hidden, width) or out.shape != (hidden, heads * dv)
                or not qkv.is_contiguous() or not out.is_contiguous()):
            raise ValueError("invalid packed attention projections")
        self.qkv = nn.Parameter(qkv, requires_grad=trainable)
        self.out = nn.Parameter(out, requires_grad=trainable)

    def forward(self, x, *, cache=None, context=0, segment=0, query_view=False, produce=None):
        if cache is None:
            if context or segment or produce is not None:
                raise ValueError("continued, segmented and decode calls require KV storage")
            vectors = fa4(*_qkv(x, self.qkv, self.heads, self.kv_heads, self.dv))
            return F.linear(vectors.flatten(2), self.out)
        if produce is None:
            vectors = projected(x, self.qkv, self.heads, self.kv_heads, self.dv, native_heads,
                                cache=cache, context=context, segment=segment, query_view=query_view)
        else:
            vectors = native_heads(produce(), *cache)
        return F.linear(vectors.transpose(1, 2).flatten(2), self.out)


def normalized_linear(hidden, heads, dk, dv, *, weights=None, trainable=True):
    """The FLA layer owns normalization, recurrence, short-sequence dispatch and all projections."""
    from fla.layers import LinearAttention

    with torch.device("meta" if weights is not None else "cpu"):
        layer = LinearAttention(mode="chunk", hidden_size=hidden, num_heads=heads, num_kv_heads=heads,
                                expand_k=heads * dk / hidden, expand_v=heads * dv / hidden, feature_map="elu",
                                do_feature_map_norm=True, output_norm="identity", norm_q=False, norm_k=False,
                                layer_idx=0)
    if (layer.head_k_dim, layer.head_v_dim) != (dk, dv) or not layer.do_feature_map_norm or layer.mode != "chunk":
        raise ValueError("FLA layer changed the requested dimensions, mode or normalization")
    if weights is None:
        layer.bfloat16().requires_grad_(trainable)
    else:
        for proj, w in zip((layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj), weights, strict=True):
            if proj.weight.shape != w.shape or not w.is_contiguous():
                raise ValueError("FLA projection weight layout mismatch")
            proj.weight = nn.Parameter(w, requires_grad=trainable)
    return layer.train(trainable)
