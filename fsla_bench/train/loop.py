"""Fixed-budget updates. All boundaries are between optimizer steps."""

import random

import torch

from .identity import key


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


def fit(model, task, spec, device, start, end, previous=None, *, provenance=None, tracked=()):
    """The task owns batching semantics and loss. Data generation uses a split-local generator."""
    recipe = spec["recipe"]
    if not 0 <= start < end <= recipe["updates"] or bool(start) != (previous is not None):
        raise ValueError("invalid update interval or missing predecessor")
    if recipe["schedule"] != "constant" or recipe["scaler"] or recipe["optimizer"] != "AdamW":
        raise ValueError("unsupported update policy")
    dataset = task.data(spec["train"])
    size, batch = spec["train"]["examples"], spec["train"]["batch"]
    if (
        any(len(t) != size for t in dataset)
        or size % batch
        or recipe["accumulation"] * batch != spec["effective_batch"]
    ):
        raise ValueError("invalid dataset or effective batch")
    model.train()
    params = list(model.parameters())
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    optimizer = torch.optim.AdamW(
        masters,
        lr=recipe["lr"],
        betas=tuple(recipe["betas"]),
        eps=recipe["eps"],
        weight_decay=recipe["weight_decay"],
        foreach=False,
        fused=False,
    )
    shuffle = torch.Generator().manual_seed(recipe["shuffle_seed"])
    order = torch.empty(0, dtype=torch.long)
    cursor = 0
    history = []
    if previous is not None:
        if (
            previous["schema"] != "resume/v1"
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
        order, cursor = previous["order"], previous["cursor"]
        if cursor != (start * spec["effective_batch"] - 1) % size + 1 or not torch.equal(
            order.sort().values, torch.arange(size)
        ):
            raise ValueError("invalid sampler position")
        history = previous["history"].copy()
        shuffle.set_state(previous["shuffle"])
        random.setstate(previous["rng"]["python"])
        torch.set_rng_state(previous["rng"]["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(previous["rng"]["cuda"], device)
    before = {name: (p, p.detach().clone()) for name, p in tracked}
    for step in range(start, end):
        model.zero_grad(set_to_none=True)
        queries = tokens = 0
        loss_sum = 0.0
        for _ in range(recipe["accumulation"]):
            if cursor == len(order):
                order = torch.randperm(size, generator=shuffle)
                cursor = 0
            ids = order[cursor : cursor + batch]
            cursor += batch
            args, targets = task.supervision(*(t[ids].to(device) for t in dataset))
            loss = task.loss(model(*args), targets) / recipe["accumulation"]
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            loss_sum += loss.detach().item()
            queries += targets.numel()
            tokens += args[0].numel()
        for m, p in zip(masters, params, strict=True):
            if p.grad is None:
                if p.numel():
                    raise ValueError("unreachable trainable parameter")
                m.grad = torch.zeros_like(m)
            else:
                m.grad = p.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(masters, recipe["clip"])
        if not torch.isfinite(norm):
            raise FloatingPointError("nonfinite gradient")
        optimizer.step()
        with torch.no_grad():
            for p, m in zip(params, masters, strict=False):
                p.copy_(m)
        history.append({
            "update": step + 1,
            "examples": spec["effective_batch"],
            "tokens": tokens,
            "labels": queries,
            "loss": loss_sum,
            "grad_norm": norm.item(),
            "lr": recipe["lr"],
        })
    return {
        "changed": [name for name, (p, original) in before.items() if not torch.equal(p, original)],
        "schema": "resume/v1",
        "fit": key(spec),
        "provenance": provenance,
        "step": end,
        "model": model.state_dict(),
        "masters": [m.detach() for m in masters],
        "optimizer": optimizer.state_dict(),
        "history": history,
        "order": order,
        "cursor": cursor,
        "shuffle": shuffle.get_state(),
        "rng": rng(device),
    }
