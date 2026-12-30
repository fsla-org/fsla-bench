"""Native stateless training calls. The only retained graph belongs to the backward-only phase."""

from __future__ import annotations

from dataclasses import dataclass

from fsla_devtools.cells.streams import PROTOCOL, Stream

from fsla_bench.measure import linear

PHASES = ("step", "forward", "backward")


def plan_for(cell, params):
    """Only geometry and simultaneous storage known before constructing the layer."""
    method, phase = params["method"], params["phase"]
    keys = {"method", "phase", "hidden", "kv_heads"}
    if method == "fla":
        keys.add("dk")
    if (
        method not in ("fa4", "fla")
        or phase not in PHASES
        or set(params) != keys
        or cell.kind != "qkv"
        or cell.dtype != "bf16"
        or not cell.causal
    ):
        raise ValueError("training requires a registered causal BF16 reference and phase")
    h, kv, d = cell.H, params["kv_heads"], params["hidden"]
    if min(kv, d, h, cell.dv, cell.tokens, cell.B) < 1 or h % kv:
        raise ValueError("invalid training projection or head count")
    if method == "fla":
        if kv != h:
            raise ValueError("normalized FLA uses one key/value projection per head")
        plan = linear.prefill_plan(cell, {"hidden": d, "dk": params["dk"], "scope": "layer"})
    else:
        plan = {
            "tokens": cell.tokens,
            "heads": h,
            "hidden": d,
            "d_k": cell.dv,
            "d_v": cell.dv,
            "batch": cell.B,
            "segments": [cell.tokens],
            "backend": "flash_attn.cute.interface.flash_attn_func",
            "packed_qkv": True,
            "causal": True,
            "seed": cell.seed,
        }
    streams = [Stream.HIDDEN, Stream.QUERY_WEIGHT, Stream.KEY_WEIGHT, Stream.VALUE_WEIGHT, Stream.OUTPUT_WEIGHT]
    if phase != "forward":
        streams.append(Stream.QUERY)
    plan.update(
        method=method,
        phase=phase,
        cell=cell.name,
        kv_heads=kv,
        scope="layer",
        dtype="bf16",
        subject=f"layer_training_{phase}_stateless",
        workload="training",
        retained_graph=phase == "backward",
        training_saves=True,
        input_projection=True,
        output_projection=True,
        output_channels=h * cell.dv,
        bias=False,
        dropout=0,
        optimizer=False,
        gradient_accumulation=False,
        retained=False,
        context=0,
        draw_protocol=PROTOCOL,
        streams={s.name: s.seed(cell.seed) for s in streams},
    )
    return plan


def capacity_check(plan, capacity):
    """Both materialized BF16 feature tensors coexist in the native normalized layer."""
    if plan["method"] == "fla" and plan["lower_bound_bytes"] > capacity:
        raise ValueError(
            f"capacity_lower_bound: Q/K={plan['qk_bytes']} bytes, weights and input included "
            f"need at least {plan['lower_bound_bytes']} bytes, capacity={capacity}"
        )


def _flash(x, weights, p):
    from flash_attn.cute.interface import flash_attn_func
    from torch.nn.functional import linear as project

    h, kv, dv = p["heads"], p["kv_heads"], p["d_v"]
    packed = x @ weights["qkv"]
    q, k, v = (block.unflatten(-1, (-1, dv)) for block in packed.split((h * dv, kv * dv, kv * dv), dim=-1))
    out = flash_attn_func(q, k, v, causal=True, softmax_scale=dv**-0.5, num_splits=0)
    y = out[0] if isinstance(out, tuple) else out
    if y.grad_fn is None:
        raise RuntimeError("unsupported_derivative: detached native FA4 output")
    return project(y.flatten(2), weights["out"])


def _packed(plan, device):
    import torch

    b, t, d, h, kv, dv = (plan[k] for k in ("batch", "tokens", "hidden", "heads", "kv_heads", "d_v"))

    def draw(stream, *shape, scale=1.0):
        return (
            torch
            .randn(*shape, device=device, dtype=torch.float32, generator=stream.generator(plan["seed"], device))
            .mul_(scale)
            .bfloat16()
        )

    x = draw(Stream.HIDDEN, b, t, d)
    packed = torch.empty(d, (h + 2 * kv) * dv, dtype=x.dtype, device=device)
    roles = Stream.QUERY_WEIGHT, Stream.KEY_WEIGHT, Stream.VALUE_WEIGHT
    for w, stream in zip(packed.split((h * dv, kv * dv, kv * dv), dim=-1), roles, strict=True):
        w.copy_(draw(stream, *w.shape, scale=d**-0.5))
    out = draw(Stream.OUTPUT_WEIGHT, d, h * dv, scale=(h * dv) ** -0.5)
    return x, {"qkv": packed.requires_grad_(), "out": out.requires_grad_()}


@dataclass
class Call:
    plan: dict
    x: object
    weights: dict
    dy: object
    layer: object = None
    saved: object = None

    def forward(self):
        if self.layer is None:
            return _flash(self.x, self.weights, self.plan)
        return self.layer(self.x, use_cache=False)[0]

    def targets(self):
        return {"hidden_states": self.x, **self.weights}

    def launch(self):
        import torch

        with torch.enable_grad():
            y = self.saved if self.saved is not None else self.forward()
            if self.plan["phase"] == "forward":
                return y
            gradients = torch.autograd.grad(
                y, tuple(self.targets().values()), self.dy, retain_graph=self.plan["retained_graph"]
            )
            return gradients if self.saved is not None else (y, *gradients)


def prepare(cell, params, device="cuda"):
    import torch
    from fsla_devtools.timing.memory import inventory

    plan = plan_for(cell, params)
    capacity_check(plan, torch.cuda.get_device_properties(device).total_memory)
    layer = None
    if plan["method"] == "fa4":
        x, weights = _packed(plan, device)
    else:
        x, initial = linear._inputs(plan, device)
        layer = linear._layer(plan, initial, trainable=True)
        weights = dict(layer.named_parameters())
        if layer.mode != "chunk" or len(weights) != 4:
            raise RuntimeError("unexpected FLA training path")
    dy = None
    if plan["phase"] != "forward":
        dy = torch.randn(x.shape, dtype=x.dtype, device=device, generator=Stream.QUERY.generator(cell.seed, device))
    call = Call(plan, x.requires_grad_(), weights, dy, layer)
    with torch.enable_grad():
        y = call.forward()
    if y.shape != x.shape or y.grad_fn is None or not all(t.requires_grad for t in weights.values()):
        raise RuntimeError("unsupported_derivative: invalid training output or frozen projections")
    if plan["retained_graph"]:
        call.saved = y
    plan.update(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gradient_targets=list(call.targets()),
        parameters={k: {"shape": list(v.shape), "elements": v.numel(), "dtype": str(v.dtype)} for k, v in weights.items()},
        inventory=inventory(inputs=(x, dy), parameters=weights, outputs=call.saved),
    )
    return call


def timed(cell, params):
    from fsla_devtools.timing import Timed

    call = prepare(cell, params)
    return Timed(launch=call.launch, built=call.plan)
