"""Two pre-normalized sequence blocks with the same local mixer and tied masked readout for every arm."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from zoology.mixers.base_conv import BaseConv
from zoology.model import TransformerBlock


def sequence(width, spec):
    if spec["method"] == "fsla":
        from .native import Native

        return Native(width, spec)
    from .controls import Control

    return Control(width, spec)


class Boundary(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer

    def forward(self, x):
        return self.mixer(x.bfloat16()).float()


def block(i, width, mixer):
    config = SimpleNamespace(
        d_model=width,
        embed_dropout=0.0,
        resid_dropout=0.0,
        drop_path=0.0,
        sequence_mixer=SimpleNamespace(instantiate=lambda **_: mixer),
        state_mixer=SimpleNamespace(instantiate=lambda **_: nn.Identity()),
    )
    return TransformerBlock(config, i)


class Backbone(nn.Module):
    def __init__(self, spec, vocab):
        super().__init__()
        w = spec["width"]
        self.embedding = nn.Embedding(vocab, w)
        local, mixer = spec["blocks"]
        self.first = block(0, w, BaseConv(d_model=w, l_max=1, kernel_size=local["kernel"]))
        self.second = block(1, w, Boundary(sequence(w, mixer)))
        self.norm = nn.LayerNorm(w)
        self.inventory = self.inspect(spec, vocab)

    @property
    def mixer(self):
        return self.second.sequence_mixer.mixer

    def inspect(self, spec, vocab):
        w = spec["width"]
        local, p = spec["blocks"]
        h, v = p["heads"], p["dv"]
        native = p["method"] == "fsla"
        expected = vocab * w + 10 * w + w * w + w + 4 * w
        if native:
            r = p["routing"]
            widths = r["widths"]
            logits = sum(widths) + sum(
                d for t in r["read"] for d, a in zip(widths, t["levels"], strict=True) if a["type"] != "tied"
            )
            gains = sum(t["gain"] for t in [r["write"], *r["read"]])
            expected += h * ((logits + gains) * w + r["bias"] * logits + gains + 2 * w * ((v + 7) // 8 * 8))
        else:
            expected += 2 * w * h * (p["dk"] + v)
        params = sum(t.numel() for t in self.parameters())
        if (
            params != expected
            or local != {"method": "base-conv", "kernel": 3}
            or self.first.sequence_mixer.conv.conv.kernel_size != (3,)
            or spec["dropout"] != 0
            or spec["residual"] != "fp32"
            or spec["loss"] != "fp32"
        ):
            raise ValueError(f"backbone geometry differs: {params} versus {expected}")
        for name, param in self.named_parameters():
            dtype = (
                torch.bfloat16
                if name.startswith("second.sequence_mixer.") and not name.endswith("bias")
                else torch.float32
            )
            if param.dtype != dtype:
                raise TypeError(f"precision mismatch for {name}")
        return {
            "parameters": params,
            "sequence": [type(self.first.sequence_mixer).__name__, type(self.mixer).__name__],
            "layout": {n: [list(t.shape), str(t.dtype)] for n, t in self.named_parameters()},
            "logical_state_elements": h * (v + 1) * (p["slots"] if native else p.get("dk", 0))
            if p["method"] != "attention"
            else None,
        }

    def forward(self, tokens, mask=None):
        hidden, residual = self.first(self.embedding(tokens))
        hidden, residual = self.second(hidden, residual)
        z = self.norm(hidden + residual)
        return F.linear(z if mask is None else z[mask], self.embedding.weight)
