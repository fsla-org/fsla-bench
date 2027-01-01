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
        pair = payload["inputs"], payload["labels"]
        dtype = torch.uint16 if split["vocab"] <= 65536 else torch.int32
        if any(t.shape != (split["examples"], split["length"]) or t.dtype != dtype for t in pair):
            raise ValueError("invalid stored split")
        labels = pair[1].int()
        files[identity] = pair[0], labels.masked_fill_(labels == 0, -100)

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


def positions(inputs, labels, pairs):
    row, query = torch.where(labels != -100)
    prefix = inputs[row, : 2 * pairs : 2]
    match = prefix == inputs[row, query, None]
    source = match.long().argmax(-1) * 2 + 1
    if (
        not torch.all(match.sum(-1) == 1)
        or not torch.all((labels != -100).sum(-1) == pairs)
        or not torch.all(inputs[row, source] == labels[row, query])
        or not torch.all(query >= 2 * pairs)
    ):
        raise ValueError("the designated MQAR source or scored query is inconsistent")
    return row, source, query


class Task:
    supervision = staticmethod(supervision)
    loss = staticmethod(loss)

    def __init__(self, data):
        self.data = data

    @torch.no_grad()
    def score(self, model, split, window, device):
        inputs, labels = self.data(split)
        counts = {name: {"correct": 0, "total": 0} for name in ("all", "same", "cross")}
        model.eval()
        for x, y in zip(inputs.split(split["batch"]), labels.split(split["batch"]), strict=False):
            row, source, query = positions(x.long(), y, split["pairs"])
            cross = (query // window) != (source // window)
            output = model(x.to(device, dtype=torch.long), (y != -100).to(device))
            if not torch.isfinite(output).all():
                raise FloatingPointError("nonfinite logits")
            correct = output.argmax(-1).cpu() == y[row, query]
            for name, mask in (("all", torch.ones_like(cross)), ("same", ~cross), ("cross", cross)):
                counts[name]["correct"] += int(correct[mask].sum())
                counts[name]["total"] += int(mask.sum())
        return dict(length=split["length"], pairs=split["pairs"], window=window, **counts)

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
