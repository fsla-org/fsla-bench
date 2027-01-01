"""Single-pass Zoology MQAR. A query's origin is always in the designated key/value prefix."""

import torch
from torch.nn import functional as F
from zoology.data.multiquery_ar import MQAR_GEN_VERSION, multiquery_ar


def data(split):
    if (
        split["generator"] != f"zoology.multiquery_ar/v{MQAR_GEN_VERSION}"
        or split["passes"] != 1
        or split["labels"] != "designated-query"
    ):
        raise ValueError("wrong generator or label policy")
    segment = multiquery_ar(
        vocab_size=split["vocab"],
        input_seq_len=split["length"],
        num_examples=split["examples"],
        seed=split["seed"],
        num_kv_pairs=split["pairs"],
        num_passes=1,
        power_a=split["power_a"],
        random_non_queries=split["random_non_queries"],
    )
    return segment.inputs, segment.labels


def supervision(inputs, labels):
    mask = labels != -100
    return (inputs, mask), labels[mask]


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


@torch.no_grad()
def score(model, split, window, device):
    inputs, labels = data(split)
    counts = {name: {"correct": 0, "total": 0} for name in ("all", "same", "cross")}
    model.eval()
    for x, y in zip(inputs.split(split["batch"]), labels.split(split["batch"]), strict=False):
        row, source, query = positions(x, y, split["pairs"])
        cross = (query // window) != (source // window)
        output = model(x.to(device), (y != -100).to(device))
        if not torch.isfinite(output).all():
            raise FloatingPointError("nonfinite logits")
        correct = output.argmax(-1).cpu() == y[row, query]
        for name, mask in (("all", torch.ones_like(cross)), ("same", ~cross), ("cross", cross)):
            counts[name]["correct"] += int(correct[mask].sum())
            counts[name]["total"] += int(mask.sum())
    return dict(length=split["length"], pairs=split["pairs"], window=window, **counts)


@torch.no_grad()
def validation(model, splits, device):
    """Zoology averages per-example accuracies. Each segment has a fixed query count per example."""
    model.eval()
    correct, examples = 0.0, 0
    for split in splits.values():
        if split["split"] != "validation":
            raise ValueError("early stopping requires validation inputs")
        inputs, labels = data(split)
        for x, y in zip(inputs.split(split["batch"]), labels.split(split["batch"]), strict=True):
            args, targets = supervision(x.to(device), y.to(device))
            logits = model(*args)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite validation logits")
            correct += (logits.argmax(-1) == targets).sum().item() / split["pairs"]
            examples += len(x)
    return correct / examples
