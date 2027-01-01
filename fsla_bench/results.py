"""Standalone observations in measured sessions."""
from __future__ import annotations

from fsla_devtools.timing.session import INDEPENDENT


def side_of(owner: str) -> str:
    """Which side of the comparison owns a session member."""
    if owner.startswith("@candidate//:"):
        return "@candidate"
    if owner.startswith("//measure:"):
        return "reference"
    raise ValueError(f"unknown measurement owner {owner}")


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


__all__ = ["comparable", "side_of", "unmeasured"]
