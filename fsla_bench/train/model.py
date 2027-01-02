"""Two pre-normalized sequence blocks with the same local mixer and tied masked readout for every arm."""

import torch
from torch import nn
from zoology.config import ModelConfig, ModuleConfig
from zoology.model import LanguageModel


def sequence(width, spec):
    method, h, dv = spec["method"], spec["heads"], spec["dv"]
    if method == "fsla":
        import fsla

        routing = fsla.Routing.from_dict(spec["routing"])
        if routing.to_dict() != spec["routing"]:
            raise ValueError("unresolved or mismatched routing")
        layer = fsla.FSLA(routing, hidden_size=width, num_heads=h, d_v=dv)
        if layer.route_W.shape != (h, routing.columns(), width):
            raise ValueError("different producer geometry")
        return layer
    if method == "fa4":
        from fsla_bench.layers import FlashAttention

        return FlashAttention(width, h, h, dv)
    if method == "fla":
        from fsla_bench.layers import normalized_linear

        return normalized_linear(width, h, spec["dk"], dv)
    if method == "cpu-reference":
        from .reference import CPUReference

        return CPUReference(width, h, dv)
    raise ValueError(f"unknown sequence mixer {method}")


def output(result):
    return result[0] if isinstance(result, tuple) else result


class Boundary(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer

    def forward(self, x):
        return output(self.mixer(x.bfloat16())).float()


class Backbone(LanguageModel):
    def __init__(self, spec, vocab):
        local, mixer = spec["blocks"]
        # Let Zoology finish both initialization passes and tie the head before installing native parameters.
        config = ModelConfig(
            d_model=spec["width"],
            vocab_size=vocab,
            max_position_embeddings=0,
            embed_dropout=spec["embed_dropout"],
            resid_dropout=spec["resid_dropout"],
            drop_path=spec["drop_path"],
            sequence_mixer=ModuleConfig(
                name="zoology.mixers.hybrid.Hybrid",
                kwargs={"configs": [
                    {"name": "zoology.mixers.base_conv.BaseConv",
                     "kwargs": {"kernel_size": local["kernel"], "l_max": local["l_max"], "implicit_long_conv": True}},
                    {"name": "torch.nn.Identity"},
                ]},
            ),
            state_mixer=ModuleConfig(name="torch.nn.Identity"),
        )
        super().__init__(config)
        self.spec = mixer
        self.backbone.layers[1].sequence_mixer = Boundary(sequence(spec["width"], mixer))
        self.inventory = self.inspect(spec, vocab)

    @property
    def mixer(self):
        return self.backbone.layers[1].sequence_mixer.mixer

    @torch.no_grad()
    def initialize_fit(self):
        """Start independent read rows at their corresponding write values."""
        if "initialization" not in self.spec:
            return
        if self.spec["method"] != "fsla" or self.spec["initialization"] != "copy_write_to_read_v1":
            raise ValueError("unknown mixer initialization")
        layer = self.mixer
        layout = layer.routing.layout()
        if (
            layout.gain_offsets != (0, 1)
            or layout.packed_router_width != 2 * layout.side_width
            or layer.route_bias is not None
        ):
            raise ValueError("expected one untied read term, both gains and no route bias")
        for level in range(layout.D):
            layer.route_W[:, layout.read_columns(0, level)].copy_(layer.route_W[:, layout.write_columns(level)])
        gain = layout.packed_router_width
        layer.route_W[:, gain + 1].copy_(layer.route_W[:, gain])
        layer.gain_bias[:, 1].copy_(layer.gain_bias[:, 0])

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
        conv = self.backbone.layers[0].sequence_mixer.mixer
        params = sum(t.numel() for t in self.parameters())
        if (
            params != expected
            or local["method"] != "base-conv"
            or conv.conv.conv.kernel_size != (3,)
            or self.lm_head.weight is not self.backbone.embeddings.word_embeddings.weight
            or spec["residual"] != "fp32"
            or spec["loss"] != "fp32"
        ):
            raise ValueError(f"backbone geometry differs: {params} versus {expected}")
        for name, param in self.named_parameters():
            dtype = (
                torch.bfloat16
                if name.startswith("backbone.layers.1.sequence_mixer.") and not name.endswith("bias")
                else torch.float32
            )
            if param.dtype != dtype:
                raise TypeError(f"precision mismatch for {name}")
        return {
            "parameters": params,
            "implementation": p["implementation"],
            "sequence": [type(conv).__name__, type(self.mixer).__name__],
            "layout": {n: [list(t.shape), str(t.dtype)] for n, t in self.named_parameters()},
            "logical_state_elements": h * (v + 1) * (p["slots"] if native else p.get("dk", 0))
            if p["method"] in ("fsla", "fla")
            else None,
        }

    def forward(self, tokens, mask=None):
        hidden = self.backbone(tokens)
        return self.lm_head(hidden if mask is None else hidden[mask])
