"""Ordered epoch training with resumable optimizer, scheduler and dropout streams."""

import random

import torch

from .identity import epoch_segments, key


def seed_all(seed, device):
    random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def rng(device):
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def schema(state):
    return {k: (list(v.shape), str(v.dtype)) for k, v in state.items()}


def restore(model, state):
    if schema(model.state_dict()) != schema(state):
        raise ValueError("checkpoint tensor schema differs")
    model.load_state_dict(state, strict=True)


def _batches(task, train, epoch, steps):
    batches = []
    for split in epoch_segments(train, epoch):
        tensors = task.data(split)
        size, batch = split["examples"], split["batch"]
        if any(len(t) != size for t in tensors):
            raise ValueError("invalid dataset size")
        batches.extend(tuple(t[i:i + batch] for t in tensors) for i in range(0, size, batch))
    if len(batches) != steps:
        raise ValueError("invalid epoch geometry")
    return batches


def fit(model, task, spec, device, start, end, previous=None, *, provenance=None, tracked=()):
    """The task owns batching semantics and loss. Data generation uses a split-local generator."""
    recipe = spec["recipe"]
    if not 0 <= start < end <= recipe["updates"] or bool(start) != (previous is not None):
        raise ValueError("invalid update interval or missing predecessor")
    if recipe["schedule"] != "CosineAnnealingLR" or recipe["optimizer"] != "AdamW":
        raise ValueError("unsupported update policy")
    steps = recipe["steps_per_epoch"]
    if steps <= 0 or recipe["updates"] != steps * recipe["epochs"]:
        raise ValueError("invalid epoch geometry")
    model.train()
    params = list(model.parameters())
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    optimizer = torch.optim.AdamW(masters, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe["epochs"], eta_min=recipe["eta_min"]
    )
    history = []
    epochs = []
    if previous is not None:
        if (
            previous["schema"] != "resume/v2"
            or previous["fit"] != key(spec)
            or previous["step"] != start
            or previous["provenance"] != provenance
            or len(previous["history"]) != start
        ):
            raise ValueError("resume predecessor mismatch")
        restore(model, previous["model"])
        for m, p, saved in zip(masters, params, previous["masters"], strict=True):
            if saved.dtype != torch.float32 or p.shape != saved.shape or not torch.equal(saved.to(p), p):
                raise ValueError("invalid master weights")
            m.data.copy_(saved)
        optimizer.load_state_dict(previous["optimizer"])
        for m in masters:
            state = optimizer.state[m]
            if int(state["step"]) != start or any(
                state[k].shape != m.shape or state[k].dtype != m.dtype for k in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("invalid optimizer state")
        scheduler.load_state_dict(previous["scheduler"])
        if scheduler.last_epoch != start // steps or len(previous["epochs"]) != start // steps:
            raise ValueError("invalid epoch position")
        history = previous["history"].copy()
        epochs = previous["epochs"].copy()
        random.setstate(previous["rng"]["python"])
        torch.set_rng_state(previous["rng"]["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(previous["rng"]["cuda"], device)
    before = {name: (p, p.detach().clone()) for name, p in tracked}
    for step in range(start, end):
        if step == start or step % steps == 0:
            batches = _batches(task, spec["train"], step // steps, steps)
        model.zero_grad(set_to_none=True)
        args, targets = task.supervision(*(t.to(device) for t in batches[step % steps]))
        loss = task.loss(model(*args), targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        for m, p in zip(masters, params, strict=True):
            if p.grad is None:
                if p.numel():
                    raise ValueError("unreachable trainable parameter")
                m.grad = torch.zeros_like(m)
            else:
                m.grad = p.grad.float()
        norm = torch.nn.utils.get_total_norm([m.grad for m in masters])
        if not torch.isfinite(norm):
            raise FloatingPointError("nonfinite gradient")
        optimizer.step()
        with torch.no_grad():
            for p, m in zip(params, masters, strict=False):
                p.copy_(m)
        history.append({
            "update": step + 1,
            "examples": len(args[0]),
            "tokens": args[0].numel(),
            "labels": targets.numel(),
            "loss": loss.detach().item(),
            "grad_norm": norm.item(),
            "lr": optimizer.param_groups[0]["lr"],
        })
        if (step + 1) % steps == 0:
            stop = recipe["stop"]
            valid = task.validation(model, stop["validation"], device) if stop else None
            epochs.append({"epoch": (step + 1) // steps, "valid/accuracy": valid})
            if stop and valid > stop["threshold"]:
                break
            scheduler.step()
            model.train()
    return {
        "changed": [name for name, (p, original) in before.items() if not torch.equal(p, original)],
        "schema": "resume/v2",
        "fit": key(spec),
        "provenance": provenance,
        "step": len(history),
        "model": model.state_dict(),
        # The last update copied each master into its parameter. For FP32 the bytes
        # are identical, so share the state dict storage in the serialized snapshot.
        "masters": [p.detach() if p.dtype == torch.float32 else m.detach() for p, m in zip(params, masters, strict=True)],
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "epochs": epochs,
        "rng": rng(device),
    }
