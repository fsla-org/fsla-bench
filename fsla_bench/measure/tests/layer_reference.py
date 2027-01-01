"""Independent FP64 layer projections and causal-prefix equations for measured and learned operands."""

from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


def equations(p, x, weights, rows):
    """Differentiate the selected output rows against every earlier K/V in FP64.

    Checkpoint short blocks of projected keys and values to avoid retaining all feature planes.
    Independent of the native backward, chunk indexing, saves and recomputation.
    """
    h, kv, dv, dk = (p[k] for k in ("heads", "kv_heads", "d_v", "d_k"))
    flash = p["method"] == "fa4"
    if flash:
        wq, wk, wv = weights["qkv"].split((h * dv, kv * dv, kv * dv), dim=1)
        out = weights["out"]
    else:
        wq, wk, wv = (weights[k + "_proj.weight"].T for k in ("q", "k", "v"))
        out = weights["o_proj.weight"]

    def features(z):
        return z if flash else torch.where(z > 0, z + 1, z.exp())

    selected = torch.tensor(rows, device=x.device)
    q = features((x.index_select(1, selected) @ wq).unflatten(-1, (h, dk))).transpose(1, 2) * dk**-0.5

    def part(block, *, start):
        k = features((block @ wk).unflatten(-1, (kv, dk))).transpose(1, 2)
        v = (block @ wv).unflatten(-1, (kv, dv)).transpose(1, 2)
        scores = q @ k.repeat_interleave(h // kv, dim=1).transpose(-1, -2)
        visible = selected[:, None] >= torch.arange(start, start + block.shape[1], device=x.device)
        if flash:
            scores = scores.masked_fill(~visible, -torch.inf)
            shift = scores.amax(-1, keepdim=True).clamp_min(0).detach()
            scores = (scores - shift).exp()
        else:
            scores = scores.masked_fill(~visible, 0)
            shift = torch.zeros_like(scores[..., :1])
        return scores @ v.repeat_interleave(h // kv, dim=1), scores.sum(-1, keepdim=True), shift

    step = min(4096, max(1, 2**24 // (kv * dk)))
    parts = []
    for i, block in enumerate(x.split(step, dim=1)):
        fn = partial(part, start=i * step)
        if x.shape[1] > step:
            parts.append(checkpoint(fn, block, use_reentrant=False, preserve_rng_state=False))
        else:
            parts.append(fn(block))
    num, den, shifts = (torch.stack(ts) for ts in zip(*parts, strict=True))
    scale = (shifts - shifts.amax(0)).exp()
    y = (num * scale).sum(0) / ((den * scale).sum(0) + (0 if flash else 1e-10))
    return y.transpose(1, 2).flatten(2) @ out.T
