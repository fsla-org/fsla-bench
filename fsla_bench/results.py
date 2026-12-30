"""THE BENCH'S MQAR RECORDS: every cell's row, stored through `fsla_devtools.results` by its grid's store target
(`mqar/grids.bzl`'s `results_store`, at `@fsla_bench//mqar:grid.<config>[.<tier>]`): one sample a row, whose semantics are the
row's file and the digests of what produced it (the bench's package and specs, the fsla bundle's tree), so a cell is
stored once for the code that trained it and again when that code moves. A reading (`rows`) takes one bench config's
successful samples at every one of its labels (its tiers', its other architectures'), the newest ok row per run id.
"""
from __future__ import annotations

from pathlib import Path

from fsla_devtools.results import outputs
from fsla_devtools.timing.session import INDEPENDENT

#: the MQAR grids' store targets' package
MQAR = "@fsla_bench//mqar:"


def grid_of(label: str) -> str:
    """The config a grid store's label names (`@fsla_bench//mqar:grid.graph_grid.sm_90a.decoupling` -> graph_grid); a label
    with no `grid.` prefix names its config first (`@fsla_bench//mqar:graph_grid.sm_90a.decoupling`)."""
    return label.removeprefix(MQAR).removeprefix("grid.").split(".", 1)[0]


def rows(bench: str, config: str | None = None, root: Path | str | None = None) -> list[dict]:
    """Every completed cell of the MQAR `config` (every config when None): the newest ok row per run id, each naming its
    `run_id` (a refused cell's row is stored, and read by its record, not here). `bench` is "mqar", the one bench the
    graph trains."""
    if bench != "mqar":
        raise ValueError(f"no bench {bench!r}: the grids are MQAR's")
    found = []
    for sample, row in outputs(MQAR, root):
        if config is None or grid_of(sample["label"]) == config:
            found.append((sample["utc"], sample["run"], row))
    newest = {}
    for _utc, _run, row in sorted(found, key=lambda f: (f[0], f[1])):
        if row.get("ok") and row.get("run_id"):
            newest[row["run_id"]] = row
    return list(newest.values())


#: the owners of a session's FSLA members, one per bundle; every other member (`//measure:flash.<arm>.<cell>`,
#: `//measure:linear.<arm>.<cell>`) is the attention or linear-attention reference's
BUNDLES = ("@candidate", "@baseline")
REFERENCE = "reference"


def side_of(owner: str) -> str:
    """The side of a session a member stands on: its FSLA bundle (`@candidate`, `@baseline`), or the `reference`."""
    return next((b for b in BUNDLES if owner.startswith(b + "//")), REFERENCE)


def unmeasured(sample: dict) -> list[str]:
    """The sides of a session record that declared members and measured none of them (each failed): a pair stands only
    between sides that both measured. The members' own rows stay readable alone, whatever the pair."""
    measured: dict[str, bool] = {}
    for member in sample["summary"]["members"]:
        side = side_of(member["owner"])
        measured[side] = measured.get(side, False) or member["status"] == "ok"
    return sorted(side for side, ok in measured.items() if not ok)


def comparable(samples: list[dict]) -> list[dict]:
    """Discover independent records with at least one observed member. The reader checks each selected pair."""
    return [sample for sample in samples if sample.get("ok") and sample.get("semantics", {}).get("protocol") == INDEPENDENT
            and any(member["status"] == "ok" for member in sample["summary"]["members"])]


__all__ = ["BUNDLES", "MQAR", "REFERENCE", "comparable", "grid_of", "rows", "side_of", "unmeasured"]
