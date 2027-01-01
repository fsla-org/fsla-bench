"""Quality controls. Both expose the projected, causal layer including its output projection."""

import torch
from torch import nn
from torch.nn import functional as F


class Control(nn.Module):
    def __init__(self, width, spec):
        super().__init__()
        self.spec = spec
        h, k, v = spec["heads"], spec["dk"], spec["dv"]
        self.qkv = nn.Linear(width, h * (2 * k + v), bias=False, dtype=torch.bfloat16)
        self.out = nn.Linear(h * v, width, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        p = self.spec
        k, v = p["dk"], p["dv"]
        q, keys, values = self.qkv(x).view(*x.shape[:2], p["heads"], 2 * k + v).transpose(1, 2).split([k, k, v], -1)
        if p["method"] == "attention":
            result = F.scaled_dot_product_attention(q, keys, values, is_causal=True, dropout_p=0.0)
        else:
            # Stream prefix sufficient statistics. Never materialize [B,H,T,K,V].
            a, b = (F.elu(t.float()) + 1 for t in (q, keys))
            state = a.new_zeros((*a.shape[:2], k, v))
            running = a.new_zeros((*a.shape[:2], 1, k))
            chunks = []
            for qi, ki, vi in zip(*(t.split(p["chunk"], dim=2) for t in (a, b, values.float())), strict=False):
                weights = (qi @ ki.transpose(-1, -2)).tril()
                numerator = qi @ state + weights @ vi
                denominator = (qi * (ki.cumsum(2) + running)).sum(-1, keepdim=True)
                chunks.append(numerator / denominator.clamp_min(p["epsilon"]))
                state = state + ki.transpose(-1, -2) @ vi
                running = running + ki.sum(2, keepdim=True)
            result = torch.cat(chunks, dim=2).bfloat16()
        return self.out(result.transpose(1, 2).flatten(2))
