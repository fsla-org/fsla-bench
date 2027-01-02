"""Single-pass Zoology MQAR. A query's origin is always in the designated key/value prefix."""

import torch
from torch.nn import functional as F

from .identity import key


def staged(paths):
    """Map token storage and restore ignored labels once per worker. Widen tokens by batch."""
    files = {}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        split = payload["split"]
        identity = key(split)
        if identity in files or path.name != f"data.{identity}.pt":
            raise ValueError("unexpected or duplicate dataset identity")
        inputs, queries = payload["inputs"], payload["queries"]
        dtype = torch.uint16 if split["vocab"] <= 65536 else torch.int32
        n, length, pairs = split["examples"], split["length"], split["pairs"]
        if inputs.dtype != dtype or queries.dtype != dtype or inputs.shape != (n, length) or queries.shape != (n, pairs, 2):
            raise ValueError("wrong staged split storage")
        positions, targets = queries.int().unbind(-1)
        if (
            not torch.all((positions >= 2 * pairs) & (positions < length))
            or not torch.all(positions[:, 1:] > positions[:, :-1])
            or not torch.all((targets >= split["vocab"] // 2) & (targets < split["vocab"]))
        ):
            raise ValueError("invalid staged queries")
        labels = torch.full((n, length), -100, dtype=torch.int32)
        files[identity] = inputs, labels.scatter_(1, positions.long(), targets)

    def load(split):
        identity = key(split)
        if identity not in files:
            raise ValueError("missing staged split")
        return files[identity]

    return Task(load)


def supervision(inputs, labels):
    mask = labels != -100
    return (inputs.long(), mask), labels[mask].long()


def loss(logits, targets):
    return F.cross_entropy(logits.float(), targets)


class Task:
    supervision = staticmethod(supervision)
    loss = staticmethod(loss)

    def __init__(self, data):
        self.data = data

    @torch.no_grad()
    def score(self, model, split, device):
        inputs, labels = self.data(split)
        length, pairs, vocab = split["length"], split["pairs"], split["vocab"]
        if inputs.shape != labels.shape or inputs.shape != (split["examples"], length):
            raise ValueError("invalid scoring data shape")
        correct = total = 0
        model.eval()
        for x, y in zip(inputs.split(split["batch"]), labels.split(split["batch"]), strict=True):
            tokens = x.long()
            mask = y != -100
            targets = y[mask]
            if (
                not torch.all(mask.sum(-1) == pairs)
                or mask[:, :2 * pairs].any()
                or not torch.all((tokens >= 0) & (tokens < vocab))
                or not torch.all((targets >= vocab // 2) & (targets < vocab))
            ):
                raise ValueError("invalid MQAR inputs or designated labels")
            logits = model(tokens.to(device), mask.to(device))
            if logits.shape != (targets.numel(), vocab):
                raise ValueError("wrong number of query predictions or vocabulary size")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite logits")
            correct += int((logits.argmax(-1).cpu() == targets).sum())
            total += targets.numel()
        return {"length": length, "pairs": pairs, "all": {"correct": correct, "total": total}}

    @torch.no_grad()
    def validation(self, model, splits, device):
        """Zoology averages per-example accuracies. Each segment has a fixed query count per example."""
        model.eval()
        correct, examples = 0.0, 0
        for split in splits.values():
            if split["split"] != "validation":
                raise ValueError("early stopping requires validation inputs")
            inputs, labels = self.data(split)
            for x, y in zip(inputs.split(split["batch"]), labels.split(split["batch"]), strict=True):
                args, targets = self.supervision(x.to(device), y.to(device))
                logits = model(*args)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite validation logits")
                correct += (logits.argmax(-1) == targets).sum().item() / split["pairs"]
                examples += len(x)
        return correct / examples
