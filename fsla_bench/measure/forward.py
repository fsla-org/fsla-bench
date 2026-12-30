"""Requested forward comparisons and the reader for one stored session at a time.

Run with --manifest to list the requests. With a session record, read its sibling output and a manifest of
pinned validation records. No validation records means diagnostic coverage only. Never choose a different run on a miss.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import median

from fsla_devtools.cells import cell
from fsla_devtools.cells.streams import PROTOCOL as DRAW_PROTOCOL
from fsla_devtools.compare.evidence import complete
from fsla_devtools.results import verdict
from fsla_devtools.results.store import FORMAT, key, label_path
from fsla_devtools.timing.memory import PROTOCOL as MEMORY_PROTOCOL
from fsla_devtools.timing.session import (
    CALLS_INSTEAD_OF_TIME,
    MAX_NOISE,
    MIN_CALLS,
    MIN_TIME_S,
    STABLE_NOISE,
    STABLE_WINDOW,
    TIMEOUT_S,
    noise_history,
    pooled,
    settled,
)
from fsla_devtools.timing.stopwatch import protocol

from .groups import PAPER, PILOT, STANDARD

COLLECTIONS = {"regression": STANDARD, "paper": PAPER, "pilot": PILOT}
TIMING = {"regression": "//measure:session.", "paper": "//measure:paper_session.", "pilot": "//measure:pilot_session."}
PAPER_MEMORY = "//measure:paper_memory."


def _request(group, name, ref, kind, collection):
    subject = group.arms[0]
    spec = cell(name)
    p, c = (spec.tokens, 1) if spec.decode_steps else (spec.context, spec.tokens)
    left = f"@candidate//:{subject}_{name}"
    right = (f"@candidate//:{subject}_{ref}" if kind == "routing" else
             f"//measure:{ref.replace('@', '.')}.{group.cells[-1]}")
    reference = ref if kind == "routing" else group.cells[-1]
    memory = "//measure:memory." if collection == "regression" else PAPER_MEMORY
    return {"target": TIMING[collection] + group.name, "memory_target": memory + group.name, "group": group.name,
            "family": kind, "left": left, "right": right, "cell": name,
            "reference_cell": reference, "reference_seed": cell(reference).seed, "seed": spec.seed,
            "subject": subject, "scope": subject.partition("_")[0], "context": p, "tokens": c,
            "hidden": spec.hidden_size, "batch": spec.B,
            "heads": spec.H, "terms": spec.group, "slots": spec.routing.N, "d_v": spec.dv,
            "retained": bool(p or subject.endswith("_retaining"))}


def requests(collection="regression"):
    """The candidate roster and central cells determine the expected pairs independently of successful runs."""
    for group in COLLECTIONS[collection].values():
        if not group.forward:
            continue
        refs = group.flash_arms or group.linear_arms
        for name in group.cells[:-1]:
            spec = cell(name)
            p = spec.tokens if spec.decode_steps else spec.context
            for ref, params in refs:
                if params.get("context", 0) == p:
                    yield _request(group, name, ref, "fa4" if group.flash_arms else "fla", collection)
        for dense in group.cells[:-1]:
            if dense.startswith("layer-dense-softmax-"):
                alternating = dense.replace("layer-dense-softmax-", "layer-alt-entmax1.5-", 1)
                if alternating not in group.cells:
                    raise ValueError(f"{group.name} lacks the matching alternating cell for {dense}")
                yield _request(group, alternating, dense, "routing", collection)


PAPER_POLICY = "paper-forward/v1"
MIN_ROUNDS = 8
ORDER_FIELDS = ("round", "rep", "process", "position", "generation", "previous_member")
TARGET = {"relative_sd": MAX_NOISE, "stability": STABLE_NOISE, "window": STABLE_WINDOW,
          "wall_seconds_per_live_member": TIMEOUT_S, "min_rounds": MIN_ROUNDS}
SAMPLING = {"min_calls": MIN_CALLS, "min_gpu_ms": MIN_TIME_S * 1000, "calls_instead_of_time": CALLS_INSTEAD_OF_TIME}


def _paper_roster(record, output):
    """Bind the complete prospective roster, including failed members and candidate-only gain controls."""
    target = output["session"]
    for prefix, groups in ((TIMING["paper"], PAPER), (TIMING["pilot"], PILOT), (PAPER_MEMORY, PAPER)):
        if target.startswith(prefix):
            group = groups.get(target.removeprefix(prefix))
            if group is None:
                raise ValueError("unregistered paper session")
            cells = group.cells[:-1] if group.forward else group.cells
            expected = {f"@candidate//:{group.arms[0]}_{name}": name for name in cells}
            for ref, _ in group.flash_arms or group.linear_arms:
                expected[f"//measure:{ref.replace('@', '.')}.{group.cells[-1]}"] = group.cells[-1]
            entries = record["semantics"]["entries"]
            members = output["rows" if prefix == PAPER_MEMORY else "members"]
            if (len(entries) != len(expected) or len(members) != len(expected)
                    or {e["owner"]: [c["name"] for c in e["cells"]] for e in entries} != {k: [v] for k, v in expected.items()}
                    or {m["owner"]: m["cell"] for m in members} != expected
                    or output["bundles"].keys() != expected.keys()
                    or record["provenance"]["checkouts"].keys() != expected.keys()):
                raise ValueError("unexpected paper session roster")
            return


def _standard(record, output):
    semantics = record["semantics"]
    devices = output.get("machine", {}).get("devices", [])
    pilot = output["session"].startswith(TIMING["pilot"])
    if pilot and output["session"].removeprefix(TIMING["pilot"]) not in PILOT:
        return False
    return (record["run"] == output["run"] and semantics.get("session") == output["session"]
            and record["label"] == "@fsla_bench" + output["session"]
            and semantics.get("sampling") == output.get("sampling") == SAMPLING
            and semantics.get("timer") == protocol() and semantics.get("clock") == "unlocked"
            and semantics.get("trace") == output.get("trace") == []
            and output.get("clock", {}).get("locked") is False
            and semantics.get("warmup") == output.get("warmup") == 10
            and output.get("instrument") == protocol()["instrument"]
            and output.get("first_round") == 0 and type(output.get("rounds")) is int
            and output["rounds"] >= MIN_ROUNDS and output.get("exit") in ("settled", "timeout")
            and semantics.get("rounds") == MIN_ROUNDS and type(output.get("reps")) is int
            and semantics.get("reps") == output.get("reps") == (3 if pilot else 11)
            and semantics.get("processes_per_bundle") == output.get("processes_per_bundle") == 2
            and semantics.get("stopping") == output.get("stopping") == "stdrel"
            and len(devices) == 1 and "B200" in devices[0].get("name", ""))


def _matches(req, side, built):
    scope = req["scope"]
    if any(built.get(k) != req[k] for k in ("subject", "batch", "tokens", "context", "scope", "d_v", "retained")):
        return False
    if built.get("level") != scope:
        return False
    if built.get("dtype") not in ("bf16", "bfloat16") or built.get("causal") is not True:
        return False
    if built.get("output_projection") != (scope == "layer") or not built.get("backend"):
        return False
    if scope != "op" and built.get("hidden") != req["hidden"]:
        return False
    lengths = built.get("segments")
    if not lengths or any(type(n) is not int or n <= 0 for n in lengths) or sum(lengths) != req["tokens"]:
        return False
    if scope == "op" and len(lengths) != 1:
        return False
    if built.get("draw_protocol") != DRAW_PROTOCOL or built.get("seed") != req["seed" if side == "left" else "reference_seed"]:
        return False
    if side == "left" or req["family"] == "routing":
        spec = cell(req["cell" if side == "left" else "reference_cell"])
        routing = json.loads(json.dumps(dataclasses.asdict(spec.routing)))
        return (all(built.get(k) == req[k] for k in ("heads", "terms", "slots", "hidden"))
                and built.get("routing") == routing and built.get("gain") == spec.gain
                and built["backend"] == ("decode" if spec.decode_steps else "prefill")
                and (not req["context"] or built.get("prefix_source") == "production"))
    if req["family"] == "fla":
        arm, = STANDARD[req["group"]].linear_arms
        size = arm[1]["segment"] or req["tokens"]
        return (built.get("library") == "fla" and built.get("heads") == req["heads"]
                and built.get("d_k") == req["slots"]
                and built.get("normalize") is True and built.get("feature_map") == "elu+1"
                and lengths == [min(size, req["tokens"] - i) for i in range(0, req["tokens"], size)])
    end = req["context"] + req["tokens"]
    return (built.get("backend") == "flash" and built.get("implementation") == "FA4"
            and built.get("native") is True and built.get("num_splits") == 0
            and built.get("heads") == req["heads"] * req["terms"] and built.get("kv_heads") == req["heads"]
            and built.get("tail") == ([req["context"], end] if req["retained"] else None)
            and built.get("state_bytes") == (4 * req["batch"] * req["heads"] * end * req["d_v"] if req["retained"] else 0)
            and (scope == "op" or req["tokens"] != 1 or
                 (built.get("producer") == "compiled_packed" and built.get("static") is True)))


_STORES = {
    "fa4": "@fsla_bench//fsla_bench/measure/tests:store_fa4_numerics",
    "fla": "@fsla_bench//fsla_bench/measure/tests:store_fla_numerics",
    "fsla": "@fsla//measure/tests:store_forward_numerics",
}
_PATH = ("scope", "backend", "segments", "dtype", "retained", "context", "tokens")


def _path(owner, built):
    """Include the actual prefill and prefix traversal in the identity reused across timing sessions."""
    keys = _PATH
    if owner.startswith("@candidate"):
        keys += ("cell_fields", "strategy", "strategy_limits", "segment_bounds", "head_blocks", "prefix_plan")
    return {key: built[key] for key in keys}


def unique_fields(pairs):
    """Reject ambiguous selectors, member maps and stored data before JSON drops an earlier value."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key")
    return fields


def _blob(repository, revision, path):
    result = subprocess.run(["git", "--no-replace-objects", "-C", str(repository), "cat-file", "blob",
                             f"{revision}:{path}"], capture_output=True, check=True)
    return json.loads(result.stdout, object_pairs_hook=unique_fields)


def _pinned(repository, revision, family, run):
    """Only read the selected immutable pair of store envelope and output."""
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9.-]+", run):
        raise ValueError("evidence needs a full results commit and a run ID")
    label = _STORES[family]
    base = Path("records") / label_path(label)
    row = _blob(repository, revision, base / f"{run}.json")
    source = label.split("//", 1)[1].replace(":store_", ":")
    semantics = row["semantics"]
    stamp = row["provenance"]["checkouts"][semantics["source"]]
    if (row["format"] != FORMAT or row["label"] != label or row["run"] != run or row["ok"] is not True
            or row["output"] != f"{run}/output.json" or row["key"] != key(semantics)
            or semantics["source"] != "//" + source or not semantics.get("inputs")
            or stamp.get("diff_sha256") or not stamp.get("git_sha")):
        raise ValueError("inconsistent numerical record")
    report = _blob(repository, revision, base / row["output"])
    if (report.get("schema") != "forward-numerics/v1" or report.get("family") != family
            or "B200" not in report.get("device", "")):
        raise ValueError("wrong numerical instrument or platform")
    return report, stamp["git_sha"]


def _binding(selection, output, report, revision, commit):
    owner, name = selection["owner"], selection["case"]
    member, = [m for m in output["members"] if m["owner"] == owner]
    built = member["built"]
    family = ("fsla" if owner.startswith("@candidate") else "fla" if built.get("library") == "fla" else "fa4")
    bundle = output["bundles"][owner]
    if report["family"] != family or any(not bundle.get(k) or report["bundle"][k] != bundle[k]
                                         for k in ("digest", "environment")):
        raise ValueError("numerical evidence belongs to another implementation")
    row = report["cases"][name]
    tested = row["built"]
    coverage = selection["coverage"]
    if family == "fsla":
        oracle = built["oracle"]
        if tested["subject"] != oracle["subject"] or tested["scope"] != built["scope"]:
            raise ValueError("wrong FSLA oracle boundary")
        if tested.get("execution") != "graph":
            raise ValueError("FSLA validation must exercise replay")
        if coverage == "exact" and tested.get("fixture") != "seeded":
            raise ValueError("controlled inputs are representative evidence only")
        if coverage == "exact":
            expected = _path(owner, built)
            if any(k not in tested or tested[k] != v for k, v in expected.items()):
                raise ValueError("exact FSLA coverage needs the same cell and traversal")
        target = "//measure/tests:test_forward_oracle_device"
    else:
        target = "//fsla_bench/measure/tests:" + ("test_linear_device" if family == "fla" else "test_forward_attention_kernel")
        required = ("subject", "scope", "dtype", "retained", "backend", "causal", "output_projection")
        if family == "fa4":
            required += ("implementation", "native", "num_splits", "decode", "producer", "static",
                         "prefix_source", "mask", "projection", "compile_mode")
        else:
            required += ("feature_map", "normalize", "feature_source")
        if (name.startswith("long-") or any(tested.get(k) != built.get(k) for k in required)
                or (len(tested["segments"]) > 1) != (len(built["segments"]) > 1)):
            raise ValueError("wrong reference execution path")
        if coverage == "exact" and any(tested.get(k) != built.get(k) for k in (
                *_PATH, "seed", "heads", "kv_heads", "batch", "d_k", "d_v", "hidden", "head_blocks")):
            raise ValueError("exact coverage needs the same workload")
    selected = {name: row}
    if family == "fla" and len(built["segments"]) > 1:
        for stress in ("long-controlled", "long-seeded"):
            selected[stress] = report["cases"][stress]
    observed = complete(report.get("tests", {}), report.get("expected_cases", ()), report["cases"])
    status = "passed" if report["complete"] is True and observed else "incomplete"
    if any(r["status"] == "failed" for r in selected.values()):
        status = "failed"
    elif any(r["status"] != "passed" or r["rule"] != row["rule"] for r in selected.values()):
        status = "incomplete"
    return {"owner": owner, "path": _path(owner, built), "digest": bundle["digest"], "target": target,
            "run": selection["run"], "artifact": _STORES[family], "results_commit": revision, "oracle_revision": commit,
            "coverage": coverage, "reason": selection.get("reason"), "size_checks": selection.get("size_checks"),
            "cases": list(selected), "errors": {k: v for r in selected.values() for k, v in r["errors"].items()},
            "rule": row["rule"], "exact_checks": all(r["exact_checks"] is True for r in selected.values()), "status": status}


def load_evidence(repository, manifest, output):
    revision = manifest["results_commit"]
    rows = []
    for selection in manifest["records"]:
        if set(selection) - {"family", "run", "owner", "case", "coverage", "reason", "size_checks"}:
            raise ValueError("select evidence by run and case without supplying verdicts")
        report, commit = _pinned(repository, revision, selection["family"], selection["run"])
        rows.append(_binding(selection, output, report, revision, commit))
    return rows


def _evidence(member, digest, evidence):
    """Validation is reusable across sessions of the same bundle, owner and realized execution path."""
    built = member["built"]
    path = _path(member["owner"], built)
    matches = [e for e in evidence if e.get("owner") == member["owner"] and e.get("digest") == digest
               and e.get("path") == path]
    if not digest or len(matches) != 1:
        return "unverified"
    e, = matches
    if e.get("status") == "failed":
        return "numerical failure"
    if e.get("status") != "passed" or not all(e.get(k) for k in (
            "target", "run", "artifact", "oracle_revision", "rule", "cases", "errors")):
        return "unverified"
    if e.get("coverage") == "representative" and not (e.get("reason") and e.get("size_checks")):
        return "unverified"
    if e.get("coverage") not in ("exact", "representative"):
        return "unverified"
    required = {"output"}
    if built["backend"] == "flash" and built["retained"]:
        required.update(("k", "v"))
    if built.get("library") == "fla" and built["retained"]:
        required.update(("numerator", "running_keys"))
    if built.get("library") == "fla" and len(built["segments"]) > 1:
        required.update(f"long-{case}.{part}" for case in ("controlled", "seeded") for part in
                        ("output", "late", "numerator", "running_keys", "next_output", "next_numerator", "next_running_keys"))
    if member["owner"].startswith("@candidate") and built["retained"]:
        required.add("state")
    if not isinstance(e["errors"], dict) or not required.issubset(e["errors"]):
        return "unverified"
    if e.get("exact_checks") is not True:
        return "numerical failure"
    for error in e["errors"].values():
        if error.get("nonfinite") != 0 or error.get("passed") is not True:
            return "numerical failure"
        for field in ("max_abs", "reference_sq", "error_sq"):
            value = error.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                return "unverified"
        if error["reference_sq"] == 0 and error["error_sq"] != 0:
            return "numerical failure"
    if built.get("oracle") and e["target"] != built["oracle"]["target"]:
        return "unverified"
    return e


def _member(req, side, output, evidence, standard):
    owner = req[side]
    matches = [m for m in output["members"] if m["owner"] == owner]
    if len(matches) != 1:
        return {"status": "ambiguous match" if matches else "missing match", "owner": owner}
    m, = matches
    result = {"id": m["id"], "owner": owner, "cell": m["cell"], "status": m["status"]}
    if m["status"] != "ok":
        error = str(m.get("error") or m.get("reason") or "")
        kinds = ("estimated_infeasible", "indexing_risk", "session_memory_pressure", "numerical_failure",
                 "KernelNotBuilt", "OutOfMemoryError", "illegal memory access")
        failure = next((key for key in kinds if key in error), "member failure")
        if "blocking kernel timed out" in error:
            failure = "blocking kernel timeout"
        result.update(error=error, failure=failure)
    if not standard:
        return result if m["status"] != "ok" else dict(result, status="wrong protocol")
    if not m.get("id") or sum(other.get("id") == m["id"] for other in output["members"]) != 1:
        return dict(result, status="ambiguous match")
    name = req["cell" if side == "left" else "reference_cell"]
    if m["cell"] != name:
        return dict(result, status="workload mismatch")
    digest = output["bundles"][owner]["digest"]
    result["digest"] = digest
    # A failed call can still describe the realized workload for a separate memory pass.
    # A setup refusal without that description can carry a reason but cannot establish a match.
    built = m.get("built")
    if built and not _matches(req, side, built):
        return dict(result, status="workload mismatch")
    if built:
        result["built"] = built
    if m["status"] != "ok":
        return result
    if not built:
        return dict(result, status="workload mismatch")
    validation = _evidence(m, digest, evidence)
    if isinstance(validation, str):
        return dict(result, status=validation)
    result["validation"] = validation
    return _observations(result, m, output)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _observations(result, member, output):
    """Reproduce the recorded stop independently of the paper's observation rule."""
    samples = [s for s in output["samples"] if s["member"] == member["id"]]
    if not samples:
        return dict(result, status="invalid samples")
    seen = set()
    for sample in samples:
        rnd, rep, process, pos, generation = (sample.get(k) for k in ORDER_FIELDS[:-1])
        if (any(type(v) is not int for v in (rnd, rep, process, pos, generation))
                or not 0 <= rnd < output["rounds"] or not 0 <= rep < output["reps"]
                or not 0 <= pos < len(output["members"]) or generation < 0
                or process != (rnd * output["reps"] + rep) % 2 or (rnd, rep) in seen
                or not _positive(sample.get("gpu_ms")) or not _positive(sample.get("sm_ghz"))):
            return dict(result, status="invalid samples")
        seen.add((rnd, rep))
    samples.sort(key=lambda s: (s["round"], s["rep"]))
    times = [s["gpu_ms"] for s in samples]
    history = noise_history(samples)
    minimum = (len(times) >= MIN_CALLS and
               (sum(times) >= MIN_TIME_S * 1000 or len(times) >= CALLS_INSTEAD_OF_TIME))
    if not minimum or len(history) < MIN_ROUNDS:
        return dict(result, status="insufficient samples")
    converged = settled(times, history)
    if member.get("settled") is not converged:
        return dict(result, status="inconsistent convergence")
    if not converged and output["exit"] != "timeout":
        return dict(result, status="inconsistent stopping outcome")
    pool = member.get("pooled") or {}
    actual = pooled(samples, 2)
    # Python's stdev implementation can round the last bits differently across versions.
    # Retain the verified recorded value so replay emits identical JSON on each interpreter.
    noise = pool.get("gpu_noise")
    if (type(noise) not in (float, int) or not math.isfinite(noise) or noise < 0
            or abs(noise - actual["gpu_noise"]) > 4 * math.ulp(actual["gpu_noise"])
            or any(pool.get(k) != actual[k] for k in ("gpu_ms", "gpu_iqr_ms", "sm_ghz", "generations"))):
        return dict(result, status="inconsistent samples")
    calls = actual["calls"]
    if (any(pool.get(k) != actual[k] for k in ("calls", "processes", "spread_ms"))
            or min(calls) <= 0 or sum(calls) != len(samples)
            or actual["spread_ms"] is None or not math.isfinite(actual["spread_ms"])):
        return dict(result, status="missing process evidence")
    rejected = member.get("throttled", 0)
    if type(rejected) is not int or rejected < 0 or len(samples) + rejected != output["rounds"] * output["reps"]:
        return dict(result, status="incomplete samples")
    previous = _predecessors(output)
    owners = {m["id"]: m["owner"] for m in output["members"] if "id" in m}
    after_fsla, after_fa4, order = [], [], []
    for s in samples:
        key = (s["round"], s["rep"], s["position"])
        if key not in previous:
            return dict(result, status="invalid samples")
        order.append([*(s[k] for k in ORDER_FIELDS[:-1]), previous[key]])
        owner = owners.get(previous[key], "")
        if owner.startswith(("@candidate//", "@baseline//")):
            after_fsla.append(s["gpu_ms"])
        elif owner.startswith("//measure:flash."):
            after_fa4.append(s["gpu_ms"])
    result.update({k: actual[k] for k in ("gpu_ms", "gpu_iqr_ms", "gpu_noise", "sm_ghz",
                                           "processes", "spread_ms", "calls")})
    result.update(order=order, samples=len(samples), sampling_limited=not converged, gpu_noise=noise,
                  after_fsla_ms=median(after_fsla) if after_fsla else None, after_fsla_n=len(after_fsla),
                  after_fa4_ms=median(after_fa4) if after_fa4 else None, after_fa4_n=len(after_fa4))
    return result


def _predecessors(output):
    """Order of accepted calls across all arms. Duplicate positions invalidate those samples."""
    slots = {}
    for s in output["samples"]:
        key = (s.get("round"), s.get("rep"), s.get("position"))
        if all(type(i) is int for i in key):
            slots[key] = s["member"] if key not in slots else None
    previous, prior = {}, None
    for key, ident in sorted(slots.items()):
        if ident is not None:
            previous[key] = prior
        prior = ident
    return previous


def _read(req, side, output, evidence, standard):
    result = _member(req, side, output, evidence, standard)
    recorded = next((m.get("settled") for m in output["members"] if m["owner"] == req[side]), None)
    result["settled"] = recorded
    result.setdefault("sampling_limited", False)
    result["prior_status"] = "unsettled" if recorded is False else result["status"]
    return result


def _order_effects(output, members, rounds):
    """Compare paired round medians and stratify matching repetitions by which side ran first."""
    matched = {}
    for sample in output["samples"]:
        if sample["member"] in members:
            key = sample["round"], sample["rep"]
            matched.setdefault(key, {})[sample["member"]] = sample
    left, right = members
    strata = {"left_first": {}, "right_first": {}}
    for (rnd, _), pair in matched.items():
        if len(pair) == 2:
            a, b = pair[left], pair[right]
            by_round = strata["left_first" if a["position"] < b["position"] else "right_first"]
            x, y = by_round.setdefault(rnd, ([], []))
            x.append(a["gpu_ms"])
            y.append(b["gpu_ms"])
    summaries = {}
    for name, entries in strata.items():
        ratios = [median(x) / median(y) for x, y in entries.values()]
        summaries[name] = {"ratio": median(ratios) if ratios else None, "rounds": len(ratios),
                           "pairs": sum(len(x) for x, _ in entries.values())}
    ratios = [median(rounds[0][i]) / median(rounds[1][i]) for i in sorted(rounds[0])]
    by_order = [s["ratio"] for s in summaries.values() if s["ratio"] is not None]
    by_round = min(ratios) < 1 < max(ratios)
    reversal = len(by_order) == 2 and min(by_order) < 1 < max(by_order)
    return {"ratio_range": [min(ratios), max(ratios)], "order_strata": summaries,
            "round_sensitive": by_round, "order_sensitive": reversal, "direction_sensitive": by_round or reversal}


def compare(req, record, output, evidence):
    """One explicit request, with separate member eligibility even when a peer failed or the session timed out."""
    if output["session"] != req["target"]:
        raise ValueError("requested target and stored session differ")
    standard = _standard(record, output)
    left, right = (_read(req, s, output, evidence, standard) for s in ("left", "right"))
    row = {"request": req, "run": record["run"], "exit": output.get("exit"), "restarts": output.get("restarts", []),
           "devices": output.get("machine", {}).get("devices"), "left": left, "right": right, "ratio": None}
    row.update(policy=PAPER_POLICY, sampling_limited=left["sampling_limited"] or right["sampling_limited"],
               stopping_target=TARGET, order_fields=ORDER_FIELDS, executed_rounds=output.get("rounds"),
               attempts_per_round=output.get("reps"), stopping=output.get("stopping"),
               arms=[{"id": m.get("id"), "owner": m["owner"], "status": m["status"],
                      "settled": m.get("settled")} for m in output["members"]])
    prior = next((m["prior_status"] for m in (left, right) if m["prior_status"] != "ok"), None)
    row["prior_status"] = prior
    verdict_row = _paired(req, row, output)
    if prior is None:
        verdict_row["prior_status"] = verdict_row["status"]
    return verdict_row


def _paired(req, row, output):
    left, right = row["left"], row["right"]
    for member in (left, right):
        if member["status"] != "ok":
            return dict(row, status=member["status"])
    if req["family"] == "routing" and (left["digest"] != right["digest"] or any(
            left["built"].get(k) != right["built"].get(k) for k in ("seed", "gain", "segments", "strategy", "head_blocks"))):
        return dict(row, status="routing mismatch")
    rounds = [{}, {}]
    for sample in output["samples"]:
        for i, member in enumerate((left, right)):
            if sample["member"] == member["id"]:
                rounds[i].setdefault(sample["round"], []).append(sample["gpu_ms"])
    if len(rounds[0]) < max(MIN_ROUNDS, verdict.MIN_ROUNDS) or rounds[0].keys() != rounds[1].keys():
        return dict(row, status="insufficient matching rounds")
    row["rounds"] = sorted(rounds[0])
    stats = verdict.session(*[[r[key] for key in row["rounds"]] for r in rounds],
                            spread_ms=max(left["spread_ms"], right["spread_ms"]))
    row.update(_order_effects(output, (left["id"], right["id"]), rounds))
    if not stats["resolved"] or stats["within_spread"]:
        return dict(row, status="within spread" if stats["within_spread"] else "unresolved")
    return dict(row, status="ok", ratio=stats["ratio"], ratio_iqr=stats["ratio_iqr"])


def attach_memory(row, memory):
    """Join an explicitly selected memory pass. Never borrow another shape, scope, or checkout's allocation."""
    if memory["session"] != row["request"]["memory_target"]:
        raise ValueError("wrong memory target")
    if memory.get("protocol") != MEMORY_PROTOCOL:
        raise ValueError("incompatible memory protocol")
    if not row.get("devices") or row["devices"] != memory.get("machine", {}).get("devices"):
        raise ValueError("memory pass used a different device or driver")

    def workload(built):
        # Results of numerical checks and free-memory diagnostics may vary between fresh workers.
        return {k: v for k, v in built.items() if k not in ("checks", "support", "fallback_reason")}

    for side in ("left", "right"):
        member = row[side]
        owner = member["owner"]
        matches = [m for m in memory["rows"] if m["owner"] == owner and m["cell"] == member.get("cell")]
        digest = memory["bundles"].get(owner, {}).get("digest")
        if len(matches) != 1 or not digest or digest != member.get("digest"):
            member["memory"] = {"status": "unmatched"}
            continue
        measurement, = matches
        if measurement.get("protocol") != MEMORY_PROTOCOL:
            raise ValueError("incompatible member memory protocol")
        if measurement.get("run", memory["run"]) != memory["run"]:
            raise ValueError("memory member belongs to another run")
        if measurement["status"] == "ok":
            if "built" not in member:
                member["memory"] = {"status": "unmatched"}
                continue
            if workload(member["built"]) != workload(measurement["built"]):
                raise ValueError("memory pass measured a different workload or execution strategy")
            if (measurement.get("graph_status") not in ("ok", "failed") or not measurement.get("eager")
                    or (measurement["graph_status"] == "ok" and not measurement.get("replay"))):
                raise ValueError("missing memory samples")
        member["memory"] = {"run": memory["run"], **measurement}
    return row


def _load(path):
    def read(rel):
        return json.loads((path.parent / rel).read_bytes(), object_pairs_hook=unique_fields)

    return _session(read(path.name), read)


def load_session(repository, revision, target, run):
    """Read a specific timing or memory session from the same immutable store as its evidence."""
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9.-]+", run):
        raise ValueError("session needs a full results commit and a run ID")
    label = "@fsla_bench" + target
    base = Path("records") / label_path(label)

    def read(rel):
        return _blob(repository, revision, base / rel)

    record = read(f"{run}.json")
    if record["run"] != run or record["label"] != label:
        raise ValueError("session label or run differs from selection")
    return _session(record, read)


def _session(record, read):
    """Check the envelope before following its output path, for both local and pinned records."""
    run, semantics, provenance = record["run"], record["semantics"], record["provenance"]
    if (record["format"] != FORMAT or record.get("ok") is not True or record["key"] != key(semantics)
            or record["label"] != "@fsla_bench" + semantics["session"] or provenance.get("run") != run
            or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9.-]+", run)
            or record.get("output") != f"{run}/output.json"):
        raise ValueError("inconsistent session envelope")
    output = read(record["output"])
    if run != output["run"] or any(semantics[k] != output[k] for k in ("session", "machine")):
        raise ValueError("record and output selectors differ")
    memory = semantics.get("mode") == "memory"
    if memory and (semantics["protocol"] != output["protocol"] or semantics["calls"] != output["calls"]):
        raise ValueError("memory protocol differs from the stored record")
    declared = set()
    for entry in semantics["entries"]:
        owner = entry["owner"]
        bundle = output["bundles"][owner]
        stamp = provenance["checkouts"][owner]
        if (stamp != bundle["stamp"] or not stamp.get("git_sha") or stamp.get("diff_sha256")
                or any(not bundle.get(k) or entry["bundle"][k] != bundle[k] for k in ("digest", "environment"))):
            raise ValueError(f"inconsistent bundle for {owner}")
        declared.update((owner, cell["name"]) for cell in entry["cells"])
    for member in output["rows" if memory else "members"]:
        if (member["owner"], member["cell"]) not in declared:
            raise ValueError("session contains an undeclared member")
    _paper_roster(record, output)
    return record, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--collection", choices=COLLECTIONS, default="regression")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--results", type=Path, help="fsla-results Git checkout")
    parser.add_argument("--memory", type=Path)
    parser.add_argument("record", type=Path, nargs="?")
    args = parser.parse_args()
    if args.manifest:
        rows = list(requests(args.collection))
    else:
        if not args.record:
            parser.error("supply a stored session record or --manifest")
        record, output = _load(args.record)
        if args.evidence and not args.results:
            parser.error("--evidence requires --results")
        evidence = load_evidence(args.results, json.loads(args.evidence.read_text()), output) if args.evidence else []
        rows = [compare(r, record, output, evidence) for r in requests(args.collection) if r["target"] == output["session"]]
        if args.memory:
            _, memory = _load(args.memory)
            for row in rows:
                attach_memory(row, memory)
        if not rows:
            parser.error("session is outside the forward manifest")
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
