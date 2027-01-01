"""Small explicit CPU-only causal softmax for exercising the host study pipeline."""

import torch
from torch import nn


class CPUReference(nn.Module):
    def __init__(self, width, heads, dv):
        super().__init__()
        self.heads = heads
        self.dv = dv
        self.qkv = nn.Linear(width, 3 * heads * dv, bias=False, dtype=torch.bfloat16)
        self.out = nn.Linear(heads * dv, width, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        if x.device.type != "cpu":
            raise ValueError("the host reference requires CPU inputs")
        q, k, v = self.qkv(x).view(*x.shape[:2], self.heads, 3 * self.dv).float().transpose(1, 2).chunk(3, -1)
        scores = q @ k.transpose(-1, -2) / self.dv**0.5
        future = torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1)
        y = scores.masked_fill(future, -torch.inf).softmax(-1) @ v
        return self.out(y.transpose(1, 2).flatten(2).bfloat16())
