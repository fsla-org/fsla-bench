"""Export selected forward comparisons as a deterministic JSON table. No device or source bundle is loaded."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from fsla_bench.measure import forward

REVISIONS = ("candidate", "baseline", "bench")
PAPER_REVISIONS = ("candidate", "bench")
SIDES = ("left", "right")
SELECTORS = ("group", *SIDES)
METADATA = ("key", "column", "section")


def _full_commits(pins):
    return all(isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value) for value in pins.values())


def _identity(owner, bundle, pins):
    role = "candidate" if owner.startswith("@candidate//") else "baseline" if owner.startswith("@baseline//") else "bench"
    stamp = bundle["stamp"]
    if not re.fullmatch("[a-f0-9]{64}", bundle["digest"]):
        raise ValueError("invalid bundle digest")
    if role not in pins or stamp["git_sha"] != pins[role] or stamp.get("diff_sha256"):
        raise ValueError(f"{owner} has the wrong {role} revision")
    return {"git_sha": stamp["git_sha"], "digest": bundle["digest"],
            "environment_sha256": hashlib.sha256(bundle["environment"].encode()).hexdigest()}


def _unique(values, what):
    seen = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {what}: {value}")
        seen.add(value)


def _session(repository, pins, target, run):
    record, output = forward.load_session(repository, pins["results_commit"], target, run)
    memory = target.startswith(("//measure:memory.", forward.PAPER_MEMORY))
    if memory != (record["semantics"].get("mode") == "memory"):
        raise ValueError("wrong session mode")
    owners = [entry["owner"] for entry in record["semantics"]["entries"]]
    _unique(owners, "entry")
    for entry in record["semantics"]["entries"]:
        _unique((cell["name"] for cell in entry["cells"]), "declared cell")
    members = output["rows" if memory else "members"]
    _unique(((m["owner"], m["cell"]) for m in members), "member")
    if not memory:
        _unique((m["id"] for m in members), "member id")
        ids = {m["id"] for m in members}
        if any(sample["member"] not in ids for sample in output["samples"]):
            raise ValueError("unknown sample member")
    identities = {owner: _identity(owner, output["bundles"][owner], pins) for owner in owners}
    return record, output, identities


def _gap(req, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("a missing comparison needs a reason")
    row = {"request": req, "run": None, "memory_run": None, "status": "missing", "reason": reason,
           "ratio": None, "ratio_iqr": None, "rounds": [], "sampling_limited": False, "prior_status": "missing"}
    for side in SIDES:
        row[side] = {"owner": req[side], "status": "missing", "reason": reason, "samples": 0, "bundle": None,
                     "memory": None, "state_bytes": None, "peak_allocated_bytes": None,
                     "settled": None, "sampling_limited": False, "prior_status": "missing"}
    return row


def _memory_peak(memory, calls):
    if not memory or memory["status"] != "ok":
        return None
    peaks = [sample["peak"]["allocated"] for sample in memory["eager"]]
    if (len(peaks) != calls or any(type(n) is not int or n < 0 for n in peaks)
            or max(peaks) != memory["peak_allocated_bytes"]):
        raise ValueError("inconsistent eager peak")
    return max(peaks)


def _retained(built):
    state = built["inventory"]["physical_bytes"]["state"]
    if (type(state) is not int or state < 0 or bool(state) != built["retained"]
            or state != built.get("state_storage_bytes", built["state_bytes"])):
        raise ValueError("inconsistent retained storage")
    return state


def _support(built):
    """Pool per-head product observations, keeping each read term distinct."""
    if not built.get("support"):
        return None
    products = [r for r in built["support"] if r["level"] == "product"]

    def weighted(side, term):
        rows = [r for r in products if r["side"] == side and r["term"] == term]
        if (sorted(r["head"] for r in rows) != list(range(built["heads"]))
                or any(type(r["samples"]) is not int or r["samples"] <= 0 or not math.isfinite(r["mean"]) for r in rows)):
            raise ValueError("incomplete product support")
        count = sum(r["samples"] for r in rows)
        return {"samples": count, "mean": math.fsum(r["samples"] * r["mean"] for r in rows) / count}

    return {"write": weighted("write", None),
            "read": {str(t): weighted("read", t) for t in range(built["terms"])}}


def _observed(req, point, repository, pins, session):
    record, output, bundles = session(req["target"], point["run"], **pins)
    selections = point["records"]
    _unique((s["owner"] for s in selections), "validation owner")
    if any(s["owner"] not in (req["left"], req["right"]) for s in selections):
        raise ValueError("evidence outside this pair")
    evidence = forward.load_evidence(repository, {"results_commit": pins["results_commit"], "records": selections}, output)
    for binding in evidence:
        if binding["oracle_revision"] != bundles[binding["owner"]]["git_sha"]:
            raise ValueError("wrong numerical revision")
    row = forward.compare(req, record, output, evidence)
    memory_run = point.get("memory_run")
    calls = None
    if memory_run is not None:
        _, memory, identities = session(req["memory_target"], memory_run, **pins)
        for side in SIDES:
            owner = req[side]
            if identities[owner] != bundles[owner]:
                raise ValueError("memory bundle differs from timing")
        forward.attach_memory(row, memory)
        calls = memory["calls"]
    row.update(memory_run=memory_run, clock=output["clock"], timer=record["semantics"]["timer"],
               sampling=output["sampling"], session_seed=output.get("seed"), trace=output["trace"],
               reason=None if row["status"] == "ok" else row["status"])
    row.setdefault("rounds", [])
    row.setdefault("ratio_iqr", None)
    for side in SIDES:
        member = row[side]
        owner = req[side]
        if member["status"] in ("ambiguous match", "workload mismatch"):
            raise ValueError(f"{owner}: {member['status']}")
        measurement = member.setdefault("memory", None)
        source = next((m for m in output["members"] if m["owner"] == owner), {})
        member.update(bundle=bundles[owner], samples=sum(s["member"] == member.get("id") for s in output["samples"]),
                      throttled=source.get("throttled", 0), reason=None, state_bytes=None,
                      peak_allocated_bytes=_memory_peak(measurement, calls))
        if measurement and measurement["status"] == "unmatched" and "built" in member:
            raise ValueError("memory member does not match timing")
        if measurement and measurement["status"] == "ok":
            member["state_bytes"] = _retained(measurement["built"])
        elif member["status"] == "ok":
            member["state_bytes"] = _retained(member["built"])
        if member["status"] == "ok":
            member["product_support"] = _support(member["built"])
        else:
            error = member.get("error", "").strip()
            member["reason"] = error.splitlines()[-1] if error else member["status"]
            if member.get("failure") == "blocking kernel timeout":
                member["reason"] = member["failure"]
            for field in ("gpu_ms", "gpu_iqr_ms", "spread_ms", "processes", "calls", "sm_ghz"):
                member.pop(field, None)
            member["validation"] = next((e for e in evidence if e["owner"] == owner), None)
    return row


def export(selection: bytes, repository: Path | None = None) -> dict:
    """One row per explicit request, including named gaps. Reuse only identical session selectors."""
    spec = json.loads(selection, object_pairs_hook=forward.unique_fields)
    collection = spec.get("collection", "regression")
    if collection not in forward.COLLECTIONS:
        raise ValueError("unknown collection")
    roles = REVISIONS if collection == "regression" else PAPER_REVISIONS
    fields = {"schema", "rows", "results_commit", *roles}
    metadata = {"collection": collection} if "collection" in spec else {}
    if set(spec) != fields | metadata.keys() or spec["schema"] != "forward-selection/v1":
        raise ValueError("expected forward-selection/v1 and its exact revision fields")
    points = spec["rows"]
    if not isinstance(points, list) or not points:
        raise ValueError("empty selection")
    pins = {k: spec[k] for k in ("results_commit", *roles)}
    observed = any("reason" not in p for p in points)
    pinned = observed or any(value is not None for value in pins.values())
    if pinned and not _full_commits(pins):
        raise ValueError("expected full commit pins")
    if observed and repository is None:
        raise ValueError("measured rows require --results")

    def selector(point):
        return tuple(point[k] for k in SELECTORS)

    _unique((p["key"] for p in points), "row key")
    _unique(map(selector, points), "comparison")
    roster = {selector(req): req for req in forward.requests(collection)}

    @lru_cache(maxsize=2)
    def session(target, run, **selected):
        # The cache key includes the expected revisions even for two pairs from the same session.
        return _session(repository, selected, target, run)

    rows = []
    for point in sorted(points, key=selector):
        key = point["key"]
        if not isinstance(key, str) or not key.strip() or selector(point) not in roster:
            raise ValueError(f"unknown forward request or empty key: {key}")
        req = roster[selector(point)]
        extra = set(point) - set(SELECTORS) - set(METADATA)
        if extra == {"reason"}:
            row = _gap(req, point["reason"])
        elif extra - {"revisions"} in ({"run", "records"}, {"run", "memory_run", "records"}):
            selected = pins
            if "revisions" in point:
                revisions = point["revisions"]
                if not isinstance(revisions, dict) or set(revisions) != set(roles) or not _full_commits(revisions):
                    raise ValueError(f"{key}: revisions must supply full {', '.join(roles)} commits")
                selected = pins | revisions
            try:
                row = _observed(req, point, repository, selected, session)
            except (KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
            if "revisions" in point:
                row["revisions"] = point["revisions"]
        else:
            raise ValueError(f"{key}: select a run and records, or supply only a reason")
        row.update({k: point[k] for k in METADATA if k in point})
        rows.append(row)
    return dict(schema="forward-table/v1", policy=forward.PAPER_POLICY, selection_sha256=hashlib.sha256(selection).hexdigest(),
                rows=sorted(rows, key=lambda r: r["key"]), **metadata, **pins)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--results", type=Path, help="fsla-results Git checkout")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        table = export(args.selection.read_bytes(), args.results)
        args.out.write_text(json.dumps(table, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"invalid forward selection or record: {exc}")


if __name__ == "__main__":
    main()
