"""FSLA's native layer, constructed from the FLA fork's complete routing serialization."""

from torch import nn


class Native(nn.Module):
    def __init__(self, width, spec):
        import fsla
        from fla.layers.fsla import decode, encode

        super().__init__()
        self.layer = fsla.FSLA(decode(spec["routing"]), hidden_size=width, num_heads=spec["heads"], d_v=spec["dv"])
        if encode(self.layer.routing) != spec["routing"]:
            raise ValueError("unresolved or mismatched routing")
        if self.layer.route_W.shape != (spec["heads"], self.layer.routing.columns(), width):
            raise ValueError("different producer geometry")

    def forward(self, x):
        return self.layer(x)[0]
