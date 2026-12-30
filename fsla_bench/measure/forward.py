"""Requested forward comparisons and independently selected stored members.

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

from fsla_devtools.cells import cell, central
from fsla_devtools.cells.streams import PROTOCOL as DRAW_PROTOCOL
from fsla_devtools.compare.evidence import complete
from fsla_devtools.results.store import FORMAT, key, label_path
from fsla_devtools.timing.memory import PROTOCOL as MEMORY_PROTOCOL
from fsla_devtools.timing.session import (
    CALLS_INSTEAD_OF_TIME,
    INDEPENDENT,
    MAX_NOISE,
    MIN_CALLS,
    MIN_TIME_S,
    STABLE_NOISE,
    STABLE_WINDOW,
    TIMEOUT_S,
    check_independent,
    schedule,
    seed_of,
)
from fsla_devtools.timing.stopwatch import protocol

from .groups import GAIN_CELLS, PAPER, PILOT, STANDARD

COLLECTIONS = {"regression": STANDARD, "paper": PAPER, "pilot": PILOT}
TIMING = {"regression": "//measure:session.", "paper": "//measure:paper_session.", "pilot": "//measure:pilot_session."}
PAPER_MEMORY = "//measure:paper_memory."


def member_targets(owner):
    """A stored owner identifies one method, boundary, configuration and registered cell."""
    prefix, sep, name = owner.partition(":")
    if not sep or prefix not in ("@candidate//", "//measure") or not name:
        raise ValueError(f"unknown measurement owner {owner}")
    role = "candidate" if prefix == "@candidate//" else "reference"
    return {"target": f"//measure:{role}_session.{name}", "memory_target": f"//measure:{role}_memory.{name}"}


def _roster(group):
    cells = group.cells[:-1] if group.forward else group.cells
    result = {f"@candidate//:{group.arms[0]}_{name}": name for name in cells}
    for ref, _ in group.flash_arms or group.linear_arms:
        result[f"//measure:{ref.replace('@', '.')}.{group.cells[-1]}"] = group.cells[-1]
    return result


def members():
    """Deduplicate configurations shared by workload sweeps, retaining every comparison group."""
    entries = {}
    for name, group in sorted(PAPER.items()):
        for owner, spec in _roster(group).items():
            role = "candidate" if owner.startswith("@candidate//") else "reference"
            row = entries.setdefault(owner, dict(owner=owner, cell=spec, role=role, groups=[], **member_targets(owner)))
            if row["cell"] != spec:
                raise ValueError(f"conflicting cells for {owner}")
            row["groups"].append(name)
    return entries


_MEMBERS = members()
_SINGLE = {row[key]: {row["owner"]: row["cell"]} for row in _MEMBERS.values() for key in ("target", "memory_target")}


def source_target(req, side, target=None, *, memory=False):
    """Allow a single-member label or a registered group containing that exact owner and cell."""
    owner = req[side]
    key = "memory_target" if memory else "target"
    expected = member_targets(owner)[key]
    if target is None:
        return expected
    if target == expected or target == req[key]:
        return target
    prefix = PAPER_MEMORY if memory else TIMING["paper"]
    if target not in {prefix + name for name in _MEMBERS[owner]["groups"]}:
        raise ValueError(f"{side}: {target} does not collect {owner}")
    return target


def source_entry(req, side, record, output):
    """Bind the selected worker to the registered workload and executor, independent of its peers."""
    owner = req[side]
    name = req["cell" if side == "left" else "reference_cell"]
    entry, = [e for e in record["semantics"]["entries"] if e["owner"] == owner]
    declared, = entry["cells"]
    roster = output["rows"] if "rows" in output else output["members"]
    member, = [m for m in roster if m["owner"] == owner and m["cell"] == name]
    if owner.startswith("@candidate//"):
        executor = "measure.provider:timed"
        params = {"arm": req["subject"], "scope": req["scope"]}
    else:
        group = STANDARD[req["group"]]
        executor = "fsla_bench.measure." + ("attention:flash" if group.flash_arms else "linear:fla_linear")
        params, = [p for arm, p in group.flash_arms or group.linear_arms
                   if owner == f"//measure:{arm.replace('@', '.')}.{name}"]
    draw = declared.get("draw")
    if (entry.get("kind") != "timed" or entry.get("params") != params or entry.get("executor") != executor
            or member.get("executor") != executor or not isinstance(draw, str) or not re.fullmatch("[0-9a-f]{64}", draw)
            or declared != dict(central().cell(name), draw=draw)):
        raise ValueError(f"{owner}: workload declaration or executor mismatch")
    return {"draw": draw, "executor": executor, "params": params}


def _request(group, name, ref, kind, collection):
    subject = group.arms[0]
    spec = cell(name)
    p, c = (spec.tokens, 1) if spec.decode_steps else (spec.context, spec.tokens)
    left = f"@candidate//:{subject}_{name}"
    right = (f"@candidate//:{subject}_{ref}" if kind in ("routing", "gain") else
             f"//measure:{ref.replace('@', '.')}.{group.cells[-1]}")
    reference = ref if kind in ("routing", "gain") else group.cells[-1]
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
        if group.cells == GAIN_CELLS and collection == "paper":
            reference, = [name for name in group.cells if cell(name).gain == 4]
            for name in group.cells:
                yield _request(group, name, reference, "gain", collection)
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


PAPER_POLICY = "paper-forward/v2"
MIN_ROUNDS = 8
TARGET = {"relative_sd": MAX_NOISE, "stability": STABLE_NOISE, "window": STABLE_WINDOW,
          "wall_seconds_per_worker": TIMEOUT_S, "min_rounds": MIN_ROUNDS}
SAMPLING = {"min_calls": MIN_CALLS, "min_gpu_ms": MIN_TIME_S * 1000, "calls_instead_of_time": CALLS_INSTEAD_OF_TIME}


def _paper_roster(record, output):
    """Bind the prospectively declared roster even when some members failed."""
    target = output["session"]
    expected = _SINGLE.get(target)
    for prefix, groups in ((TIMING["paper"], PAPER), (TIMING["pilot"], PILOT), (PAPER_MEMORY, PAPER)):
        if target.startswith(prefix):
            group = groups.get(target.removeprefix(prefix))
            if group is None:
                raise ValueError("unregistered paper session")
            expected = _roster(group)
            break
    if expected is None:
        if target.startswith(("//measure:candidate_", "//measure:reference_")):
            raise ValueError("unregistered single-member collection")
        return
    entries = record["semantics"]["entries"]
    roster = output["rows" if record["semantics"].get("mode") == "memory" else "members"]
    if (len(entries) != len(expected) or len(roster) != len(expected)
            or {e["owner"]: [c["name"] for c in e["cells"]] for e in entries} != {k: [v] for k, v in expected.items()}
            or {m["owner"]: m["cell"] for m in roster} != expected
            or output["bundles"].keys() != expected.keys()
            or record["provenance"]["checkouts"].keys() != expected.keys()):
        raise ValueError("unexpected paper session roster")


def _isolated_roster(output):
    """Check the seeded worker order and that accepted calls from separate processes never overlap."""
    if output.get("seed") != seed_of(output["run"]) or not output.get("box") or output.get("restarts"):
        return False
    ids = [m["id"] for m in output["members"]]
    expected = schedule(ids, 2, output["seed"])
    workers = [(m["id"], w) for m in output["members"] for w in m.get("workers", [])]
    if len(workers) != len(expected) or len(set(ids)) != len(ids):
        return False
    positions = {}
    for ident, w in workers:
        index = w.get("index")
        if (type(index) is not int or not 0 <= index < len(expected) or type(w.get("process")) is not int
                or index in positions.values() or expected[index] != (ident, w["process"])):
            return False
        positions[ident, w["process"]] = index
    previous = -1
    for sample in output["samples"]:
        index = positions.get((sample.get("member"), sample.get("process")), -1)
        if index < 0 or index < previous or "position" in sample or "generation" in sample:
            return False
        previous = index
    good = [w for _, w in workers if w.get("status") == "ok"]
    return (output["rounds"] == max((w.get("rounds", 0) for _, w in workers), default=0)
            and output.get("exit") == ("timeout" if any(w.get("exit") == "timeout" for w in good) else "settled"))


def _standard(record, output):
    semantics = record["semantics"]
    devices = output.get("machine", {}).get("devices", [])
    pilot = output["session"].startswith(TIMING["pilot"])
    if pilot and output["session"].removeprefix(TIMING["pilot"]) not in PILOT:
        return False
    return (output.get("protocol") == semantics.get("protocol") == INDEPENDENT
            and semantics.get("processes_per_member") == output.get("processes_per_member") == 2
            and "primer" not in output and "primer" not in semantics
            and record["run"] == output["run"] and semantics.get("session") == output["session"]
            and record["label"] == "@fsla_bench" + output["session"]
            and semantics.get("sampling") == output.get("sampling") == SAMPLING
            and semantics.get("timer") == protocol() and semantics.get("clock") == "unlocked"
            and semantics.get("trace") == output.get("trace") == []
            and output.get("clock", {}).get("locked") is False and semantics.get("clock_mhz") is None
            and output["clock"].get("declared") is None and output["clock"].get("mhz") is None
            and semantics.get("warmup") == output.get("warmup") == 10
            and output.get("instrument") == protocol()["instrument"]
            and output.get("first_round") == 0 and type(output.get("rounds")) is int
            and output["rounds"] >= MIN_ROUNDS and output.get("exit") in ("settled", "timeout")
            and semantics.get("rounds") == MIN_ROUNDS and type(output.get("reps")) is int
            and semantics.get("reps") == output.get("reps") == (3 if pilot else 11)
            and semantics.get("stopping") == output.get("stopping") == "stdrel"
            and len(devices) == 1 and "B200" in devices[0].get("name", "") and _isolated_roster(output))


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
    if side == "left" or req["family"] in ("routing", "gain"):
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
            and (not req["context"] or built.get("prefix_source") == "drawn")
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


def _record(repository, revision, label, run):
    """Only read the selected immutable pair of store envelope and output."""
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9.-]+", run):
        raise ValueError("evidence needs a full results commit and a run ID")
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
    return report, stamp["git_sha"]


def _pinned(repository, revision, family, run):
    report, commit = _record(repository, revision, _STORES[family], run)
    if (report.get("schema") != "forward-numerics/v1" or report.get("family") != family
            or "B200" not in report.get("device", "")):
        raise ValueError("wrong numerical instrument or platform")
    return report, commit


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
    stress = {}
    if family == "fla" and len(built["segments"]) > 1:
        stress = {k: report["cases"].get(k) for k in ("long-controlled", "long-seeded")}
    observed = complete(report.get("tests", {}), report.get("expected_cases", ()), report["cases"])
    case_tests = [v for k, v in report.get("tests", {}).items() if k.endswith(f"[{name}]")]
    covered = (report["complete"] is True and observed) or (
        name in report.get("expected_cases", ()) and case_tests == ["passed"])
    status = "passed" if covered else "incomplete"
    if any(r["status"] == "failed" for r in selected.values()):
        status = "failed"
    elif any(r["status"] != "passed" or r["rule"] != row["rule"] for r in selected.values()):
        status = "incomplete"
    return {"stress": stress, "owner": owner, "path": _path(owner, built), "digest": bundle["digest"], "target": target,
            "run": selection["run"], "artifact": _STORES[family], "results_commit": revision, "oracle_revision": commit,
            "coverage": coverage, "reason": selection.get("reason"), "size_checks": selection.get("size_checks"),
            "cases": list(selected), "errors": {k: v for r in selected.values() for k, v in r["errors"].items()},
            "rule": row["rule"], "exact_checks": all(r["exact_checks"] is True for r in selected.values()), "status": status}


_SIZE_STORES = {
    "fsla": {"@fsla//measure/tests:store_forward_" + suffix for suffix in ("sizes", "variations")},
    "reference": {"@fsla_bench//fsla_bench/measure/tests:store_reference_" + suffix
                  for suffix in ("sizes", "variations", "one_term_lengths", "extremes", "splits")},
}


def _size(repository, revision, citation, family, member, bundle, commit):
    """Resolve the exact envelope, then distinguish a representative case from the timed traversal."""
    fsla = family == "fsla"
    if not isinstance(citation, dict) or not all(isinstance(v, str) and v for v in citation.values()):
        raise ValueError("invalid size-check citation")
    label = citation.get("store")
    if (set(citation) != {"store", "run", "revision", "source", "case"}
            or label not in _SIZE_STORES["fsla" if fsla else "reference"]
            or citation["revision"] != commit
            or citation["source"] != f"records/{label_path(label)}/{citation['run']}/output.json"):
        raise ValueError("wrong size-check citation")
    report, source = _record(repository, revision, label, citation["run"])
    if (source != commit or report.get("schema") != ("forward-numerics/v1" if fsla else "reference-size-checks/v1")
            or "B200" not in report.get("device", "")
            or any(not bundle.get(k) or report["bundle"][k] != bundle[k] for k in ("digest", "environment"))):
        raise ValueError("size evidence belongs to another implementation")
    case = report["cases"][citation["case"]]
    built = member["built"]
    if case["status"] != "passed":
        return dict(citation, status=case["status"], reason=case.get("reason"), matching_workload=False)
    tested = case["built"]
    if fsla:
        oracle = tested["oracle"]
        if report["family"] != family or citation["case"] != oracle["subject"] + "." + oracle["cell"]:
            raise ValueError("wrong seeded FSLA case")
        tested = dict(tested, subject=oracle["subject"], level=tested["scope"])
        # Transfer between grid sizes may change depth. Preserve the routing family
        # and, at the same topology, the actual per-level pattern.
        route, measured = tested["routing"], built["routing"]
        if (set(route["write"]) != set(measured["write"])
                or {v for term in route["read"] for v in term} != {v for term in measured["read"] for v in term}
                or (route["topology"] == measured["topology"] and route != measured)):
            raise ValueError("wrong routing for seeded size check")
        checked = case["checked_output_tokens"]
        boundary = "stored FSLA operands"
        same_owner = oracle["cell"] == member["cell"]
    else:
        group = STANDARD.get(citation["case"])
        arms = group and (group.flash_arms or group.linear_arms)
        owners = {f"//measure:{arm.replace('@', '.')}.{group.cells[-1]}" for arm, _ in arms or ()}
        if case["family"] != family or case["owner"] not in owners:
            raise ValueError("wrong reference family")
        rows = case["rows"]
        if not rows or rows != sorted(set(rows)) or any(type(i) is not int or not 0 <= i < tested["tokens"] for i in rows):
            raise ValueError("invalid sampled rows")
        checked = len(rows)
        boundary = "ready operands" if tested["scope"] == "op" else "FP64 reprojection"
        same_owner = case["owner"] == member["owner"]
    required = ("backend", "draw_protocol", "dtype", "causal", "seed", "heads", "kv_heads", "batch",
                "terms", "gain", "implementation", "native", "d_k", "d_v", "normalize", "feature_map")
    if (case["execution"] != "graph" or type(checked) is not int or not 0 < checked <= tested["tokens"]
            or any(tested.get(k) != built.get(k) for k in required)
            or bool(tested["context"]) != bool(built["context"])):
        raise ValueError("inapplicable size check")
    fields = (*_PATH, "subject", "head_blocks", "strategy", "strategy_limits", "prefix_plan", "cell_fields",
              "hidden", "prefix_source", "producer", "projection", "static", "query_layout", "output_projection")
    matched = same_owner and all(tested.get(k) == built.get(k) for k in fields)
    errors = case["errors"]
    expected = {"output"}
    if tested["retained"]:
        expected.update(("mass", "numerator") if fsla else ("k", "v"))
    passed = (expected <= errors.keys() and case.get("finite_whole_output") is not False
              and all(e.get("passed") is True and e.get("nonfinite") == 0 and
                      all(type(e.get(k)) in (float, int) and math.isfinite(e[k]) and e[k] >= 0
                          for k in ("error_sq", "max_abs", "reference_sq"))
                      and e["error_sq"] <= case["rule"]["relative_l2"] ** 2 * e["reference_sq"]
                      for e in errors.values()))
    return dict(citation, status="passed" if passed else "failed", matching_workload=matched,
                reference=boundary, subject=tested["subject"], tokens=tested["tokens"], context=tested["context"],
                dimensions={k: tested[k] for k in ("hidden", "heads", "slots", "d_k", "terms", "batch") if k in tested},
                checked_output_tokens=checked, rows=case.get("rows"), segments=tested["segments"],
                head_blocks=tested["head_blocks"], checked_all_outputs=checked == tested["tokens"],
                finite_whole_output=case.get("finite_whole_output"), state_checks=sorted(expected - {"output"}))


def load_evidence(repository, manifest, output):
    revision = manifest["results_commit"]
    rows = []
    for selection in manifest["records"]:
        if set(selection) - {"family", "run", "owner", "case", "coverage", "reason", "size_checks"}:
            raise ValueError("select evidence by run and case without supplying verdicts")
        report, commit = _pinned(repository, revision, selection["family"], selection["run"])
        seeded = selection["coverage"] == "exact" and bool(selection.get("size_checks"))
        control = dict(selection, coverage="representative") if seeded else selection
        row = _binding(control, output, report, revision, commit)
        owner = selection["owner"]
        member, = [m for m in output["members"] if m["owner"] == owner]
        sizes = [_size(repository, revision, c, selection["family"], member, output["bundles"][owner], commit)
                 for c in selection.get("size_checks", ())]
        row["size_checks"] = sizes
        row["matching_workload"] = any(c["matching_workload"] for c in sizes)
        if seeded:
            if not row["matching_workload"]:
                raise ValueError("exact coverage needs a matching seeded workload and plan")
            row["coverage"] = "exact"
        if sizes:
            row["reason"] = " ".join(
                f"{c['case']} at prefix {c['context']} checked {c['checked_output_tokens']} of "
                f"{c['tokens']} output positions per sequence against {c['reference']}. "
                f"Segment count {len(c['segments'])}, head block count {len(c['head_blocks'])}."
                if c["status"] == "passed" else f"{c['case']} did not pass." for c in sizes)
        if any(c["status"] != "passed" for c in sizes):
            row["status"] = "failed"
        rows.append(row)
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
    if built.get("library") == "fla" and len(built["segments"]) > 1 and not e.get("matching_workload"):
        return "unverified"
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
        kinds = ("unsupported_call", "capacity_lower_bound", "estimated_infeasible", "indexing_risk",
                 "session_memory_pressure", "numerical_failure", "KernelNotBuilt", "OutOfMemoryError", "illegal memory access")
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
    result = _independent(result, m, output)
    validation = _evidence(m, digest, evidence)
    if isinstance(validation, str):
        return dict(result, status=validation, timing_status=result["status"], validation_status=validation)
    result.update(timing_status=result["status"], validation_status="passed")
    result["validation"] = validation
    return result


def _independent(result, member, output):
    """Report each worker's own stopping outcome. A healthy worker cannot rescue a short peer."""
    try:
        checked = check_independent(member, output)
    except (KeyError, TypeError, ValueError) as exc:
        return dict(result, status=str(exc) if isinstance(exc, ValueError) else "invalid worker observations")
    workers, pool = checked["workers"], checked["pooled"]
    limited = not member["settled"]
    result.update(workers=workers, worker_plans_verified=True, samples=member["calls"], sampling_limited=limited)
    observed = [{s["round"] for s in output["samples"] if s["member"] == member["id"] and s["process"] == w["process"]}
                for w in workers]
    if not checked["minimum"] or any(len(rounds) < MIN_ROUNDS for rounds in observed):
        return dict(result, status="insufficient samples")
    for w in workers:
        w.update(low_variation=w["noise"] <= MAX_NOISE, stable_only=w["settled"] and w["noise"] > MAX_NOISE)
    result.update(low_variation=all(w["low_variation"] for w in workers),
                  stable_only=not limited and any(w["stable_only"] for w in workers))
    result.update({k: pool[k] for k in ("gpu_ms", "gpu_iqr_ms", "gpu_noise", "sm_ghz", "processes", "spread_ms", "calls")})
    return result


def _read(req, side, output, evidence, standard):
    result = _member(req, side, output, evidence, standard)
    recorded = next((m.get("settled") for m in output["members"] if m["owner"] == req[side]), None)
    result["settled"] = recorded
    result.setdefault("sampling_limited", False)
    return result


def compare_members(req, sources):
    """Validate and pool each side in its own session before computing a ratio."""
    row = {"request": req, "ratio": None, "policy": PAPER_POLICY, "stopping_target": TARGET}
    for side in ("left", "right"):
        if side not in sources:
            row[side] = {"owner": req[side], "status": "missing", "settled": None, "sampling_limited": False}
            continue
        record, output, evidence = sources[side]
        source_target(req, side, output["session"])
        row[side] = _read(req, side, output, evidence, _standard(record, output))
    row["sampling_limited"] = row["left"]["sampling_limited"] or row["right"]["sampling_limited"]
    for side in ("left", "right"):
        if row[side]["status"] != "ok":
            return dict(row, status=row[side]["status"])
    a, b = (sources[side][1] for side in ("left", "right"))
    if a.get("machine") != b.get("machine"):
        return dict(row, status="device or driver mismatch")
    devices = a.get("machine", {}).get("devices", [])
    if len(devices) != 1 or not all(devices[0].get(k) for k in ("driver", "compute_cap")):
        return dict(row, status="incomplete device identity")
    draws = {source_entry(req, side, record, output)["draw"]
             for side, (record, output, _) in sources.items()}
    if len(draws) != 1:
        return dict(row, status="draw implementation mismatch")
    if req["family"] in ("routing", "gain") and (
            a["bundles"][req["left"]]["environment"] != b["bundles"][req["right"]]["environment"]):
        return dict(row, status="dependency environment mismatch")
    if a.get("reps") != b.get("reps"):
        return dict(row, status="sampling protocol mismatch")
    return _comparison(req, row)


def compare(req, record, output, evidence):
    """The compact shared-run selection resolves both sides in the same envelope."""
    if output["session"] != req["target"]:
        raise ValueError("requested target and stored session differ")
    row = compare_members(req, dict.fromkeys(("left", "right"), (record, output, evidence)))
    return dict(row, run=record["run"], exit=output.get("exit"), protocol=output.get("protocol"),
                devices=output.get("machine", {}).get("devices"), attempts_per_round=output.get("reps"),
                stopping=output.get("stopping"),
                arms=[{"id": m.get("id"), "owner": m["owner"], "status": m["status"],
                       "settled": m.get("settled")} for m in output["members"]])


def _comparison(req, row):
    left, right = row["left"], row["right"]
    if req["family"] == "gain" and (left["digest"] != right["digest"] or any(
            left["built"].get(k) != right["built"].get(k) for k in ("seed", "routing", "heads", "terms", "tokens"))):
        return dict(row, status="gain control mismatch")
    if req["family"] == "routing" and (left["digest"] != right["digest"] or any(
            left["built"].get(k) != right["built"].get(k) for k in ("seed", "gain", "segments", "strategy", "head_blocks"))):
        return dict(row, status="routing mismatch")
    a, b = left["gpu_ms"], right["gpu_ms"]
    within = abs(a - b) <= max(left["spread_ms"], right["spread_ms"])
    overlap = max(min(left["processes"]), min(right["processes"])) <= min(max(left["processes"]), max(right["processes"]))
    return dict(row, status="ok", ratio=a / b, speedup=b / a, within_process_spread=within,
                worker_overlap=overlap, uncertain=within or overlap or row["sampling_limited"])


def _workload(built):
    return {k: v for k, v in built.items() if k not in ("checks", "support")}


def attach_memory(row, memory, *, side_only=None):
    """Join an explicitly selected memory pass. Never borrow another shape, scope, or checkout's allocation."""
    if side_only is None and memory["session"] != row["request"]["memory_target"]:
        raise ValueError("wrong memory target")
    if side_only is not None:
        source_target(row["request"], side_only, memory["session"], memory=True)
    if memory.get("protocol") != MEMORY_PROTOCOL:
        raise ValueError("incompatible memory protocol")
    source = row if side_only is None else row[side_only]["source"]
    if not source.get("devices") or source["devices"] != memory.get("machine", {}).get("devices"):
        raise ValueError("memory pass used a different device or driver")

    for side in (("left", "right") if side_only is None else (side_only,)):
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
            if not _matches(row["request"], side, measurement["built"]):
                raise ValueError("memory pass measured a different workload or execution strategy")
            if "built" in member and _workload(member["built"]) != _workload(measurement["built"]):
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
    if memory:
        if (semantics.get("protocol") != MEMORY_PROTOCOL or output.get("protocol") != MEMORY_PROTOCOL
                or semantics["calls"] != output["calls"]):
            raise ValueError("memory protocol differs from the stored record")
    else:
        if output.get("protocol") != INDEPENDENT or semantics.get("protocol") != INDEPENDENT:
            raise ValueError("independent timing protocol required")
        if not output.get("box") or provenance.get("box") != output["box"]:
            raise ValueError("independent timing requires the recorded GPU identity")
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
    parser.add_argument("--members", choices=("candidate", "reference", "all"),
                        help="List deduplicated timing and memory targets, one per configuration")
    parser.add_argument("--collection", choices=COLLECTIONS, default="regression")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--results", type=Path, help="fsla-results Git checkout")
    parser.add_argument("--memory", type=Path)
    parser.add_argument("record", type=Path, nargs="?")
    args = parser.parse_args()
    if args.members:
        rows = [r for r in _MEMBERS.values() if args.members in ("all", r["role"])]
    elif args.manifest:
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
