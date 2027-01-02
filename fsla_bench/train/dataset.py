"""Generate one Zoology split once on the host, preserving the generator's random draw order."""

import json
import sys
from pathlib import Path

import torch
from zoology.data.multiquery_ar import MQAR_GEN_VERSION, multiquery_ar


def generate(split):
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


def build(split, path):
    inputs, labels = generate(split)
    dtype = torch.uint16 if split["vocab"] <= 65536 else torch.int32
    if split["vocab"] > 2**31:
        raise ValueError("vocabulary exceeds signed 32-bit storage")
    # Positions fit the token type because every split has length < vocab.
    live = labels != -100
    if not torch.all(live.sum(1) == split["pairs"]):
        raise ValueError("wrong designated query count")
    columns = live.nonzero(as_tuple=True)[1]
    queries = torch.stack((columns, labels[live]), dim=-1).view(split["examples"], split["pairs"], 2)
    with path.open("wb") as stream:
        torch.save({"split": split, "inputs": inputs.to(dtype), "queries": queries.to(dtype)}, stream)


if __name__ == "__main__":
    torch.set_num_threads(1)
    build(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]))
