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

REVISIONS = ("candidate", "bench")
SIDES = ("left", "right")
SELECTORS = ("group", *SIDES)
METADATA = ("key", "column", "section")


def _full_commits(pins):
    return all(isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value) for value in pins.values())


def _identity(owner, bundle, pins):
    if owner.startswith("@candidate//:"):
        role = "candidate"
    elif owner.startswith("//measure:"):
        role = "bench"
    else:
        raise ValueError(f"unknown measurement owner {owner}")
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


def _session(repository, pins, target, run, selected=None):
    record, output = forward.load_session(repository, pins["results_commit"], target, run)
    memory = target.startswith(("//measure:memory.", forward.PAPER_MEMORY,
                                "//measure:candidate_memory.", "//measure:reference_memory."))
    if memory != (record["semantics"].get("mode") == "memory"):
        raise ValueError("wrong session mode")
    if memory and output["calls"] != 5:
        raise ValueError("memory protocol requires five calls per phase")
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
    if selected is not None and selected not in owners:
        raise ValueError(f"missing requested owner {selected}")
    identities = {owner: _identity(owner, output["bundles"][owner], pins) for owner in owners
                  if selected is None or owner == selected}
    return record, output, identities


def _gap(req, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("a missing comparison needs a reason")
    row = {"request": req, "run": None, "memory_run": None, "status": "missing", "reason": reason,
           "ratio": None, "sampling_limited": False}
    for side in SIDES:
        row[side] = {"owner": req[side], "status": "missing", "reason": reason, "samples": 0, "bundle": None,
                     "memory": None, "state_bytes": None, "peak_allocated_bytes": None, **_application_peak(None, None),
                     "settled": None, "sampling_limited": False}
    return row


def _memory_peak(memory, calls):
    if not memory or memory["status"] != "ok":
        return None
    peaks = [sample["peak"]["allocated"] for sample in memory["eager"]]
    if (len(peaks) != calls or any(type(n) is not int or n < 0 for n in peaks)
            or max(peaks) != memory["peak_allocated_bytes"]):
        raise ValueError("inconsistent eager peak")
    return max(peaks)


def _application_peak(memory, raw):
    """Deduct only exclusive, persistently resident fixture storage from a verified eager peak."""
    def result(status, deduction=None):
        return {"memory_accounting": status, "benchmark_only_bytes": deduction,
                "application_peak_allocated_bytes": None if deduction is None else raw - deduction}

    if raw is None:
        return result("unavailable")
    built = memory.get("built") or {}
    inventory = built.get("inventory")
    if not isinstance(inventory, dict) or not {"physical_bytes", "total_bytes", "shared"} <= inventory.keys():
        return result("unknown")
    physical = inventory["physical_bytes"]
    total = inventory["total_bytes"]
    shared = inventory["shared"]
    if (not isinstance(physical, dict) or any(type(n) is not int or n < 0 for n in physical.values())
            or type(total) is not int or total != sum(physical.values()) or total > raw or not isinstance(shared, list)):
        return result("inconsistent")
    # Stateless training declares only operands, parameters and saved outputs. It has no reset.
    training = built.get("workload") == "training"
    if "benchmark_only" not in physical and not (training and set(physical) == {"inputs", "parameters", "outputs"}):
        return result("unknown")
    deduction = physical.get("benchmark_only", 0)
    if training and deduction:
        return result("inconsistent")
    for item in shared:
        if not isinstance(item, dict) or not isinstance(item.get("categories"), list):
            return result("inconsistent")
        names = item["categories"]
        if (len(names) < 2 or any(not isinstance(k, str) or k not in physical for k in names)
                or len(set(names)) != len(names) or type(item.get("bytes")) is not int
                or not 0 <= item["bytes"] <= physical[names[0]]):
            return result("inconsistent")
        # The first category owns shared backing. Never deduct another category's storage.
        if names[0] == "benchmark_only":
            deduction -= item["bytes"]
    if deduction < 0:
        return result("inconsistent")
    if deduction:
        # The populated reset snapshot is a clone of the plane and is held by reset between calls.
        if not built.get("retained") or not built.get("context") or deduction != physical.get("state"):
            return result("inconsistent")
        for sample in memory["eager"]:
            for phase in ("before", "live", "after_release"):
                point = sample.get(phase)
                if not isinstance(point, dict) or "allocated" not in point:
                    return result("unknown")
                allocated = point["allocated"]
                if type(allocated) is not int or not total <= allocated <= sample["peak"]["allocated"]:
                    return result("inconsistent")
    return result("ok", deduction)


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


def _sources(req, point):
    """Expand the original grouped selector into a source for each side."""
    if "sources" not in point:
        source = {"target": req["target"], "run": point["run"], "memory_target": req["memory_target"],
                  "memory_run": point.get("memory_run")}
        return dict.fromkeys(SIDES, source)
    sources = point["sources"]
    if not isinstance(sources, dict) or set(sources) != set(SIDES):
        raise ValueError("sources must name left and right")
    resolved = {}
    for side, source in sources.items():
        if not isinstance(source, dict):
            raise ValueError(f"{side}: expected an explicit run or a reason")
        if set(source) == {"reason"}:
            _gap(req, source["reason"])
            continue
        if ("run" not in source or set(source) - {"target", "run", "memory_target", "memory_run"}
                or ("memory_target" in source and not source.get("memory_run"))):
            raise ValueError(f"{side}: invalid source fields")
        resolved[side] = dict(source, target=forward.source_target(req, side, source.get("target")),
                              memory_target=forward.source_target(req, side, source.get("memory_target"), memory=True))
    if not resolved:
        raise ValueError("use a row reason for a wholly missing comparison")
    return resolved


def _observed(req, point, repository, pins, session):
    selectors = _sources(req, point)
    split = "sources" in point
    selections = point["records"]
    _unique((s["owner"] for s in selections), "validation owner")
    if any(s["owner"] not in {req[k] for k in selectors} for s in selections):
        raise ValueError("evidence outside this pair")
    identities, sources = {}, {}
    for side, source in selectors.items():
        owner = req[side]
        record, output, bundles = session(source["target"], source["run"], owner if split else None, **pins)
        identities[side] = bundles[owner]
        evidence = forward.load_evidence(repository, {"results_commit": pins["results_commit"],
                                         "records": [s for s in selections if s["owner"] == owner]}, output)
        if any(binding["oracle_revision"] != bundles[owner]["git_sha"] for binding in evidence):
            raise ValueError("wrong numerical revision")
        sources[side] = record, output, evidence

    if split:
        row = forward.compare_members(req, sources)
        row.update(run=None, memory_run=None, protocol=forward.INDEPENDENT)
    else:
        record, output, _ = sources["left"]
        evidence = {e["owner"]: e for _, _, rows in sources.values() for e in rows}
        row = forward.compare(req, record, output, list(evidence.values()))
        row.update(memory_run=point.get("memory_run"), clock=output["clock"], timer=record["semantics"]["timer"],
                   sampling=output["sampling"], session_seed=output.get("seed"), trace=output["trace"])
    row["reason"] = None if row["status"] == "ok" else row["status"]
    for side in sources:
        if row[side]["status"] in ("ambiguous match", "workload mismatch"):
            raise ValueError(f"{req[side]}: {row[side]['status']}")
    for side in SIDES:
        if side not in sources:
            row[side] = _gap(req, point["sources"][side]["reason"])[side]
            continue
        record, output, evidence = sources[side]
        member = row[side]
        owner, selector = req[side], selectors[side]
        calls = None
        if split:
            entry = forward.source_entry(req, side, record, output)
            member["source"] = dict(selector, entry=entry, box=output["box"], devices=output["machine"]["devices"],
                                    clock=output["clock"], timer=record["semantics"]["timer"],
                                    sampling=output["sampling"], session_seed=output["seed"], exit=output["exit"],
                                    attempts_per_round=output["reps"], stopping=output["stopping"])
        if selector.get("memory_run") is not None:
            mem_record, memory, bundles = session(selector["memory_target"], selector["memory_run"],
                                                  owner if split else None, **pins)
            if identities[side] != bundles[owner]:
                raise ValueError("memory bundle differs from timing")
            if split and forward.source_entry(req, side, mem_record, memory) != entry:
                raise ValueError("memory entry differs from timing")
            if split or side == "left":
                forward.attach_memory(row, memory, side_only=side if split else None)
            calls = memory["calls"]
        measurement = member.setdefault("memory", None)
        source = next((m for m in output["members"] if m["owner"] == owner), {})
        member.update(bundle=identities[side], samples=sum(s["member"] == member.get("id") for s in output["samples"]),
                      throttled=source.get("throttled", 0), reason=None, state_bytes=None,
                      peak_allocated_bytes=_memory_peak(measurement, calls))
        member.update(_application_peak(measurement, member["peak_allocated_bytes"]))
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
            member["validation"] = next((e for e in evidence if e["owner"] == owner), None)
    return row


def export(selection: bytes, repository: Path | None = None) -> dict:
    """One row per explicit request, including named gaps. Reuse only identical session selectors."""
    spec = json.loads(selection, object_pairs_hook=forward.unique_fields)
    collection = spec.get("collection", "standard")
    if collection not in forward.COLLECTIONS:
        raise ValueError("unknown collection")
    fields = {"schema", "rows", "results_commit", *REVISIONS}
    metadata = {"collection": collection} if "collection" in spec else {}
    if set(spec) != fields | metadata.keys() or spec["schema"] != "forward-selection/v2":
        raise ValueError("expected forward-selection/v2 and its exact revision fields")
    points = spec["rows"]
    if not isinstance(points, list) or not points:
        raise ValueError("empty selection")
    pins = {k: spec[k] for k in ("results_commit", *REVISIONS)}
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
    def session(target, run, owner, **selected):
        # The cache key includes the expected revisions even for two pairs from the same session.
        return _session(repository, selected, target, run, owner)

    rows = []
    for point in sorted(points, key=selector):
        key = point["key"]
        if not isinstance(key, str) or not key.strip() or selector(point) not in roster:
            raise ValueError(f"unknown forward request or empty key: {key}")
        req = roster[selector(point)]
        extra = set(point) - set(SELECTORS) - set(METADATA)
        if extra == {"reason"}:
            row = _gap(req, point["reason"])
        elif extra - {"revisions"} in ({"run", "records"}, {"run", "memory_run", "records"}, {"sources", "records"}):
            selected = pins
            if "revisions" in point:
                revisions = point["revisions"]
                if not isinstance(revisions, dict) or set(revisions) != set(REVISIONS) or not _full_commits(revisions):
                    raise ValueError(f"{key}: revisions must supply full {', '.join(REVISIONS)} commits")
                selected = pins | revisions
            try:
                row = _observed(req, point, repository, selected, session)
            except (KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
            if "revisions" in point:
                row["revisions"] = point["revisions"]
        else:
            raise ValueError(f"{key}: select sources and records, or supply only a reason")
        row.update({k: point[k] for k in METADATA if k in point})
        rows.append(row)
    return dict(schema="forward-table/v2", policy=forward.PAPER_POLICY,
                selection_sha256=hashlib.sha256(selection).hexdigest(),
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
