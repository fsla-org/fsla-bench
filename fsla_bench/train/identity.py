"""Portable identities. No display name or study membership participates in a fit."""

import hashlib
import json


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def key(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def epoch_segments(train, epoch):
    """Resolve the ordered segments for a zero-based epoch independently of model RNG."""
    stride = train.get("epoch_seed_stride", 0)
    if not stride:
        return train["segments"]
    return [dict(split, seed=split["seed"] + epoch * stride) for split in train["segments"]]


def complete(recipe, step, epochs):
    """An earlier checkpoint is final only on the first qualifying validation boundary."""
    if not 0 < step <= recipe["updates"]:
        return False
    if step % recipe["steps_per_epoch"] or len(epochs) != step // recipe["steps_per_epoch"]:
        return False
    stop = recipe["stop"]
    for i, row in enumerate(epochs, 1):
        if row["epoch"] != i:
            return False
        if stop:
            score = row[stop["metric"]]
            if not 0 <= score <= 1:
                return False
            if score > stop["threshold"]:
                return i == len(epochs)
    return step == recipe["updates"]
