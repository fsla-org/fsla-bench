"""Stored timing, memory and numerical envelopes, selected exactly as in a paper build."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
from fsla_devtools.timing.session import pooled

from fsla_bench.measure import forward
from fsla_bench.measure.tests.test_forward import _session
from fsla_bench.report.forward import SELECTORS, export, main

PINS = {"candidate": "a" * 40, "baseline": "b" * 40, "bench": "c" * 40, "results_commit": "d" * 40}
RUN = "20261101T000000Z-time"
MEMORY = "20261101T000000Z-memory"


def _record(label, run, semantics, checkouts):
    return {"label": label, "run": run, "semantics": semantics, "provenance": {"run": run, "checkouts": checkouts},
            "key": forward.key(semantics), "format": forward.FORMAT, "ok": True, "output": f"{run}/output.json"}


@pytest.fixture
def fixture(monkeypatch, request):
    req, record, output, evidence = _session()
    paper = getattr(request, "param", None) == "paper"
    if paper:
        req = next(r for r in forward.requests("paper") if r["group"] == req["group"])
        output["session"] = record["semantics"]["session"] = req["target"]
        record["label"] = "@fsla_bench" + req["target"]
    point = dict(key="decode", section="4.4", run=RUN, memory_run=MEMORY, records=[], **{k: req[k] for k in SELECTORS})
    selection = dict(schema="forward-selection/v1", rows=[point], **PINS)
    output["run"] = RUN
    blobs = {}

    def store(row, data):
        base = Path("records") / forward.label_path(row["label"])
        blobs[base / (row["run"] + ".json")] = row
        blobs[base / row["output"]] = data

    def blob(repo, revision, path):
        assert repo == Path("results")
        if revision != PINS["results_commit"]:
            raise ValueError("wrong results revision")
        return deepcopy(blobs[path])

    monkeypatch.setattr(forward, "_blob", blob)
    entries, stamps, reports = [], {}, []
    memory = {"session": req["memory_target"], "machine": output["machine"], "run": MEMORY, "calls": 2,
              "protocol": forward.MEMORY_PROTOCOL, "rows": [], "bundles": {}}
    for i, (role, family) in enumerate((("candidate", "fsla"), ("bench", "fa4"))):
        member = output["members"][i]
        owner, built = member["owner"], member["built"]
        stamp = stamps[owner] = {"git_sha": PINS[role]}
        state = built.setdefault("state_bytes", 50 << 20)
        built.update(inventory={"physical_bytes": {"state": state, "benchmark_only": state}})
        if not i:
            built["oracle"] = {"target": "//measure/tests:test_forward_oracle_device", "subject": req["subject"]}
            built["support"] = [{"side": "write" if term is None else "read", "head": head, "term": term,
                                 "level": "product", "mean": head + 1, "samples": head + 1}
                                for term in (None, *range(built["terms"])) for head in range(built["heads"])]
        bundle = {"digest": str(i) * 64, "environment": "pinned"}
        output["bundles"][owner] = dict(bundle, stamp=stamp)
        memory["rows"].append({"owner": owner, "cell": member["cell"], "built": deepcopy(built), "status": "ok",
                               "protocol": forward.MEMORY_PROTOCOL, "graph_status": "failed", "peak_allocated_bytes": 90 << 20,
                               "eager": [{"peak": {"allocated": n << 20}} for n in (80, 90)]})
        entries.append({"owner": owner, "cells": [{"name": member["cell"]}], "bundle": bundle})
        run = f"20261101T000000Z-{family}"
        label = forward._STORES[family]
        source = "//" + label.split("//")[1].replace(":store_", ":")
        case = dict(evidence[i], built=dict(built, execution="graph", fixture="seeded"))
        report = {"schema": "forward-numerics/v1", "device": "NVIDIA B200", "family": family, "bundle": deepcopy(bundle),
                  "cases": {"test": case}, "complete": True, "tests": {"suite": "passed"}, "expected_cases": ["test"]}
        oracle = _record(label, run, {"source": source, "inputs": {"test": "abc"}}, {source: dict(stamp)})
        store(oracle, report)
        reports.append((oracle, report))
        point["records"].append({"owner": owner, "family": family, "run": run, "case": "test", "coverage": "exact"})

    if paper:
        selection.pop("baseline")
        selection.update(collection="paper")
    else:
        base = req["left"].replace("@candidate", "@baseline")
        stamps[base] = {"git_sha": PINS["baseline"]}
        baseline = {"digest": "e" * 64, "environment": "other"}
        entries.append({"owner": base, "cells": [{"name": req["cell"]}], "bundle": baseline})
        output["bundles"][base] = dict(baseline, stamp=stamps[base])
    memory["bundles"] = deepcopy(output["bundles"])
    timing = _record(record["label"], RUN, dict(record["semantics"], entries=entries, machine=output["machine"]), stamps)
    mem = _record("@fsla_bench" + memory["session"], MEMORY,
                  {"session": memory["session"], "mode": "memory", "protocol": forward.MEMORY_PROTOCOL,
                   "calls": memory["calls"], "machine": memory["machine"], "entries": deepcopy(entries)}, deepcopy(stamps))
    store(timing, output)
    store(mem, memory)
    return selection, output, memory, reports


def _row(selection):
    return export(json.dumps(selection).encode(), Path("results"))["rows"][0]


def test_paired_result_is_regenerable(fixture, tmp_path):
    selection, output, _, _ = fixture
    source, dest = tmp_path / "selection.json", tmp_path / "table.json"
    source.write_text(json.dumps(selection))
    args = ["--results", "results", "--selection", str(source), "--out", str(dest)]
    main(args)
    data = dest.read_bytes()
    table = json.loads(data)
    assert table["selection_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert all(table[p] == v for p, v in PINS.items())
    row, = table["rows"]
    assert row["ratio"] == pytest.approx(0.5, abs=1e-5)
    assert row["status"] == "ok" and row["rounds"] == list(range(100))
    assert row["exit"] == "timeout" and row["clock"]["locked"] is False
    left = row["left"]
    assert left["samples"] == 1100 and left["calls"] == [550, 550] and len(left["processes"]) == 2
    assert left["state_bytes"] == 50 << 20 and left["peak_allocated_bytes"] == 90 << 20
    assert left["memory"]["graph_status"] == "failed" and left["memory"]["run"] == MEMORY
    assert left["built"]["support"] and left["validation"]["oracle_revision"] == PINS["candidate"]
    assert left["product_support"]["write"] == {"mean": 3.0, "samples": 10}
    assert left["product_support"]["read"]["3"]["mean"] == 3.0
    assert left["bundle"]["digest"] == output["bundles"][left["owner"]]["digest"]
    main(args)
    assert data == dest.read_bytes()


def test_preserve_valid_side_and_refusal(fixture):
    selection, output, _, _ = fixture
    peer = output["members"][1]
    peer.update(status="failed", error="indexing_risk")
    selection["rows"][0]["records"].pop()
    row = _row(selection)
    assert row["ratio"] is row["ratio_iqr"] is None
    assert row["right"]["reason"] == "indexing_risk" and "gpu_ms" not in row["right"]
    assert row["left"]["gpu_ms"] > 0 and row["left"]["peak_allocated_bytes"] > 0


def test_blocking_timeout_after_setup_preserves_independent_eager_memory(fixture):
    selection, output, memory, _ = fixture
    member = output["members"][0]
    error = ("Traceback (most recent call last):\n"
             "fsla_devtools.timing.stopwatch.StopwatchError: the blocking kernel timed out after 5 s "
             "before the host released the stream: the sample is rejected\n")
    member.update(status="failed", error=error)
    del member["pooled"], member["settled"]
    output["samples"] = [s for s in output["samples"] if s["member"] != member["id"]]
    selection["rows"][0]["records"].pop(0)
    row = _row(selection)
    left = row["left"]
    assert left["status"] == "failed" and left["error"] == error
    assert left["reason"] == "blocking kernel timeout"
    assert left["memory"]["run"] == MEMORY and left["memory"]["status"] == "ok"
    assert left["peak_allocated_bytes"] == 90 << 20 and left["state_bytes"] == 50 << 20
    assert "gpu_ms" not in left and left["samples"] == 0 and row["right"]["gpu_ms"] > 0
    assert row["ratio"] is row["ratio_iqr"] is None
    memory["rows"][0]["built"]["head_blocks"] = []
    with pytest.raises(ValueError, match="strategy"):
        _row(selection)


def test_setup_refusal_without_execution_plan_cannot_borrow_memory(fixture):
    selection, output, memory, _ = fixture
    member = output["members"][1]
    member.update(status="failed", error="Traceback\nValueError: indexing_risk")
    del member["built"]
    selection["rows"][0]["records"].pop()
    peer = _row(selection)["right"]
    assert peer["memory"]["status"] == "unmatched" and peer["reason"] == "ValueError: indexing_risk"
    assert peer["peak_allocated_bytes"] is peer["state_bytes"] is None
    memory["rows"][1].update(status="failed", error="allocation refused")
    peer = _row(selection)["right"]
    assert peer["memory"]["error"] == "allocation refused" and peer["failure"] == "indexing_risk"
    assert peer["peak_allocated_bytes"] is peer["state_bytes"] is None


def test_failed_member_still_checks_the_requested_workload(fixture):
    selection, output, memory, _ = fixture
    member = output["members"][0]
    member.update(status="failed", error="failed after setup")
    selection["rows"][0]["records"].pop(0)
    for source in (member, memory["rows"][0]):
        source["built"]["tokens"] += 1
    with pytest.raises(ValueError, match="workload mismatch"):
        _row(selection)


@pytest.mark.parametrize(("reference", "status"), [(1.0, "within spread"), (2.0, "unresolved")])
def test_unresolved_comparison_retains_observations(fixture, reference, status):
    selection, output, _, _ = fixture
    for member in output["members"]:
        samples = [s for s in output["samples"] if s["member"] == member["id"]]
        for sample in samples:
            sample["gpu_ms"] = reference if member["id"] == "right" else 1.0
        member["pooled"] = pooled(samples, 2)
    row = _row(selection)
    assert row["ratio"] is row["ratio_iqr"] is None and row["status"] == status
    assert row["left"]["gpu_ms"] == 1.0 and row["right"]["gpu_ms"] == reference


def test_failed_evidence_disqualifies_only_its_owner(fixture):
    selection, _, _, reports = fixture
    reports[1][1]["cases"]["test"]["status"] = "failed"
    row = _row(selection)
    assert row["right"]["status"] == "numerical failure"
    assert row["right"]["validation"]["cases"] == ["test"]
    assert row["right"]["peak_allocated_bytes"] == 90 << 20
    assert row["ratio"] is None and row["left"]["status"] == "ok"


@pytest.mark.parametrize("pin", PINS)
def test_other_revision_never_enters_table(fixture, pin):
    selection, *_ = fixture
    selection[pin] = "f" * 40
    with pytest.raises(ValueError, match="revision"):
        _row(selection)


def test_explicit_replacement_keeps_table_pins_and_all_observations(fixture):
    selection, *_ = fixture
    inherited = _row(selection)
    assert "revisions" not in inherited
    revisions = {k: PINS[k] for k in ("candidate", "baseline", "bench")}
    selection.update(candidate="1" * 40, baseline="2" * 40, bench="3" * 40)
    selection["rows"][0]["revisions"] = revisions
    table = export(json.dumps(selection).encode(), Path("results"))
    assert all(table[k] == selection[k] for k in PINS)
    assert table["rows"] == [dict(inherited, revisions=revisions)]


@pytest.mark.parametrize("role", ["candidate", "baseline", "bench"])
def test_replacement_cannot_reuse_default_revision_for_one_role(fixture, role):
    selection, *_ = fixture
    revisions = {k: PINS[k] for k in ("candidate", "baseline", "bench")}
    selection["rows"][0]["revisions"] = revisions
    revisions[role] = "f" * 40
    with pytest.raises(ValueError, match=f"wrong {role} revision"):
        _row(selection)


@pytest.mark.parametrize("invalid", [None, {}, {"candidate": "a" * 40}, PINS,
                                     {"candidate": "ABC", "baseline": "b" * 40, "bench": "c" * 40}])
def test_replacement_requires_all_three_code_pins_and_no_results_pin(fixture, invalid):
    selection, *_ = fixture
    selection["rows"][0]["revisions"] = invalid
    with pytest.raises(ValueError, match="revisions"):
        _row(selection)


def test_replacement_checks_numerical_and_memory_revisions(fixture):
    selection, _, memory, reports = fixture
    point = selection["rows"][0]
    point["revisions"] = {k: PINS[k] for k in ("candidate", "baseline", "bench")}
    selection["bench"] = "f" * 40
    stamp, = reports[1][0]["provenance"]["checkouts"].values()
    stamp["git_sha"] = selection["bench"]
    with pytest.raises(ValueError, match="numerical revision"):
        _row(selection)
    stamp["git_sha"] = PINS["bench"]
    memory["bundles"][point["right"]]["stamp"]["git_sha"] = selection["bench"]
    with pytest.raises(ValueError, match="bundle"):
        _row(selection)


def test_wrong_numerical_commit_and_bundle(fixture):
    selection, _, _, reports = fixture
    record, data = reports[0]
    stamp, = record["provenance"]["checkouts"].values()
    stamp["git_sha"] = PINS["baseline"]
    with pytest.raises(ValueError, match="numerical revision"):
        _row(selection)
    stamp["git_sha"] = PINS["candidate"]
    data["bundle"]["digest"] = "f" * 64
    with pytest.raises(ValueError, match="implementation"):
        _row(selection)


def test_memory_requires_identical_workload_and_valid_eager_peaks(fixture):
    selection, _, memory, _ = fixture
    left = memory["rows"][0]
    left["peak_allocated_bytes"] += 1
    with pytest.raises(ValueError, match="peak"):
        _row(selection)
    left["built"]["head_blocks"] = []
    with pytest.raises(ValueError, match="strategy"):
        _row(selection)


def test_unverified_member_has_no_published_time(fixture):
    selection, *_ = fixture
    record = selection["rows"][0]["records"][0]
    record.update(coverage="representative", reason="matches execution path")
    row = _row(selection)
    assert row["left"]["status"] == "unverified" and "gpu_ms" not in row["left"]
    assert row["ratio"] is None and row["right"]["gpu_ms"] > 0
    record["size_checks"] = ["size-case"]
    assert _row(selection)["ratio"] is not None


def test_memory_revision_is_independent_of_session_revision(fixture):
    selection, _, memory, _ = fixture
    owner = selection["rows"][0]["right"]
    memory["bundles"][owner]["stamp"]["git_sha"] = PINS["baseline"]
    with pytest.raises(ValueError, match="bundle"):
        _row(selection)


def test_physical_storage_excludes_snapshot_and_checks_the_inventory(fixture):
    selection, output, *_ = fixture
    selection["rows"][0]["memory_run"] = None
    output["members"][0]["built"]["inventory"]["physical_bytes"]["state"] -= 1
    with pytest.raises(ValueError, match="retained storage"):
        _row(selection)


def test_no_implicit_fallback_to_another_session(fixture):
    selection, output, _, _ = fixture
    selection["rows"][0]["memory_run"] = None
    assert _row(selection)["left"]["memory"] is None
    output["run"] = MEMORY
    with pytest.raises(ValueError, match="selectors"):
        _row(selection)


def test_duplicate_identifiers(fixture):
    selection, output, _, _ = fixture
    point = selection["rows"][0]
    output["members"].append(output["members"][0])
    with pytest.raises(ValueError, match="duplicate member"):
        _row(selection)
    output["members"].pop()
    point["records"].append(point["records"][0])
    with pytest.raises(ValueError, match="duplicate validation"):
        _row(selection)
    selection["rows"].append(dict(point))
    with pytest.raises(ValueError, match="duplicate row key"):
        _row(selection)
    selection["rows"][1]["key"] = "renamed"
    with pytest.raises(ValueError, match="duplicate comparison"):
        _row(selection)
    with pytest.raises(ValueError, match="duplicate JSON"):
        export(b'{"key":"one","key":"two"}')


def test_explicit_gap_has_no_observations(fixture):
    selection, *_ = fixture
    point = selection["rows"][0]
    for k in ("run", "records", "memory_run"):
        del point[k]
    point["reason"] = "No matching measurement"
    selection.update(dict.fromkeys(PINS))
    row, = export(json.dumps(selection).encode())["rows"]
    assert row["status"] == "missing" and row["left"]["samples"] == 0
    assert row["run"] is row["ratio"] is None
    point["ratio"] = 0.1
    with pytest.raises(ValueError):
        _row(selection)


def _limited(output):
    output["rounds"] = 8
    output["samples"] = [s for s in output["samples"] if s["round"] < 8]
    for member in output["members"]:
        samples = [s for s in output["samples"] if s["member"] == member["id"]]
        for sample in samples:
            sample["gpu_ms"] *= 10
        if member["id"] == "left":
            samples[-1]["gpu_ms"] += 1
            member["settled"] = False
        member["pooled"] = pooled(samples, 2)


def test_valid_timeout_retains_every_sample_and_reports_stop_separately(fixture):
    selection, output, *_ = fixture
    _limited(output)
    row = _row(selection)
    assert row["policy"] == forward.PAPER_POLICY
    assert row["status"] == "ok" and row["prior_status"] == "unsettled"
    assert row["exit"] == "timeout" and row["sampling_limited"]
    assert row["ratio_range"][0] <= row["ratio"] <= row["ratio_range"][1]
    left = row["left"]
    assert left["sampling_limited"] and left["settled"] is False
    assert left["gpu_noise"] > 0.005 and len(left["processes"]) == 2 and left["calls"] == [44, 44]
    assert len(left["order"]) == 88 and left["after_fa4_n"] > 0
    assert not row["right"]["sampling_limited"]


@pytest.mark.parametrize("problem", ["settled", "exit", "evidence", "noise", "duration", "coordinate", "position",
                                     "generation", "clock", "coverage", "processes", "spread"])
def test_timeout_never_bypasses_validation(fixture, problem):
    selection, output, *_ = fixture
    _limited(output)
    left = output["members"][0]
    first = output["samples"][0]
    if problem == "settled":
        left["settled"] = True
    elif problem == "exit":
        output["exit"] = "settled"
    elif problem == "evidence":
        selection["rows"][0]["records"].pop(0)
    elif problem == "noise":
        left["pooled"]["gpu_noise"] += 1e-7
    elif problem == "duration":
        first["gpu_ms"] = float("nan")
    elif problem == "coordinate":
        first["rep"] = 11
    elif problem == "position":
        first["position"] = -1
    elif problem == "generation":
        first["generation"] = -1
    elif problem == "clock":
        first["sm_ghz"] = 0.0
    elif problem == "coverage":
        output["samples"] = [s for s in output["samples"] if s["member"] != "left" or s["rep"] < 3]
    elif problem == "processes":
        left["pooled"]["processes"][0] += 0.5
    else:
        left["pooled"]["spread_ms"] += 0.5
    row = _row(selection)
    assert row["ratio"] is None and "gpu_ms" not in row["left"]
    assert row["right"]["status"] == "ok"
    assert row["left"]["peak_allocated_bytes"] == 90 << 20


def test_rounding_in_verified_relative_sd_is_portable(fixture):
    import math
    selection, output, *_ = fixture
    _limited(output)
    stats = output["members"][0]["pooled"]
    stats["gpu_noise"] = math.nextafter(stats["gpu_noise"], 1.0)
    assert _row(selection)["left"]["gpu_noise"] == stats["gpu_noise"]


def test_detect_direction_changes_by_round_and_launch_order(fixture):
    selection, output, *_ = fixture
    for member in output["members"]:
        samples = [s for s in output["samples"] if s["member"] == member["id"]]
        for s in samples:
            late = s["position"] == 1
            s["gpu_ms"] = 10 + late * 0.04 + (s["round"] % 3) * 0.0001
        member["pooled"] = pooled(samples, 2)
    row = _row(selection)
    assert row["direction_sensitive"] and row["round_sensitive"] and row["order_sensitive"]
    assert row["order_strata"]["left_first"]["ratio"] < 1 < row["order_strata"]["right_first"]["ratio"]
    assert row["ratio"] is None and row["status"] == "within spread"


@pytest.mark.parametrize("fixture", ["paper"], indirect=True)
def test_pinned_paper_collection(fixture):
    selection, output, memory, _ = fixture
    point, = selection["rows"]
    point["revisions"] = {k: PINS[k] for k in ("candidate", "bench")}
    table = export(json.dumps(selection).encode(), Path("results"))
    assert table["collection"] == "paper" and "baseline" not in table
    row, = table["rows"]
    assert row["status"] == "ok" and row["memory_run"] == MEMORY
    assert row["attempts_per_round"] == 11 and len(row["arms"]) == 2
    assert row["request"]["memory_target"] == memory["session"]
    with pytest.raises(ValueError, match="revision fields"):
        _row(dict(selection, baseline=PINS["baseline"]))
    output["members"].pop()
    with pytest.raises(ValueError, match="roster"):
        _row(selection)


def test_paper_protocol_cannot_be_assigned_to_a_regression_run(fixture):
    selection, _, _, _ = fixture
    selection.pop("baseline")
    selection.update(collection="paper")
    with pytest.raises(ValueError, match="paper_session"):
        _row(selection)
