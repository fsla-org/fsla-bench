"""Stored timing, memory and numerical envelopes, selected exactly as in a paper build."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from fsla_bench.measure import forward
from fsla_bench.measure.tests.test_forward import _observations, _session
from fsla_bench.report.forward import SELECTORS, export, main

PINS = {"candidate": "a" * 40, "bench": "c" * 40, "results_commit": "d" * 40}
RUN = "20261101T000000Z-time"
MEMORY = "20261101T000000Z-memory"


def _record(label, run, semantics, checkouts):
    return {"label": label, "run": run, "semantics": semantics, "provenance": {"run": run, "checkouts": checkouts},
            "key": forward.key(semantics), "format": forward.FORMAT, "ok": True, "output": f"{run}/output.json"}


@pytest.fixture
def fixture(monkeypatch, request):
    kind = getattr(request, "param", "standard")
    gain = kind == "gain"
    args = ("prefill-stateless-layer-h2048-t65536-gain", "gain") if gain else ()
    req, record, output, evidence = _session(*args, run=RUN)
    if kind == "paper":
        req = next(r for r in forward.requests("paper") if r["group"] == req["group"])
        output["session"] = record["semantics"]["session"] = req["target"]
        record["label"] = "@fsla_bench" + req["target"]
    point = dict(key="decode", section="4.4", run=RUN, memory_run=MEMORY, records=[], **{k: req[k] for k in SELECTORS})
    selection = dict(schema="forward-selection/v2", rows=[point], **PINS)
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
    memory = {"session": req["memory_target"], "machine": output["machine"], "run": MEMORY, "calls": 5,
              "protocol": forward.MEMORY_PROTOCOL, "rows": [], "bundles": {}}
    for i, member in enumerate(output["members"]):
        owner, built = member["owner"], member["built"]
        role, family = ("candidate", "fsla") if owner.startswith("@candidate") else ("bench", "fa4")
        stamp = stamps[owner] = {"git_sha": PINS[role]}
        state = built.setdefault("state_bytes", 50 << 20 if built["retained"] else 0)
        built.update(inventory={"physical_bytes": {"state": state, "benchmark_only": state}})
        if family == "fsla":
            built["oracle"] = {"target": "//measure/tests:test_forward_oracle_device", "subject": req["subject"]}
            built["support"] = [{"side": "write" if term is None else "read", "head": head, "term": term,
                                 "level": "product", "mean": head + 1, "samples": head + 1}
                                for term in (None, *range(built["terms"])) for head in range(built["heads"])]
        bundle = {"digest": str(0 if gain else i) * 64, "environment": "pinned"}
        output["bundles"][owner] = dict(bundle, stamp=stamp)
        memory["rows"].append({"owner": owner, "cell": member["cell"], "built": deepcopy(built), "status": "ok",
                               "protocol": forward.MEMORY_PROTOCOL, "graph_status": "failed", "peak_allocated_bytes": 90 << 20,
                               "eager": [{"peak": {"allocated": n << 20}} for n in (80, 87, 90, 85, 84)]})
        memory["rows"][-1]["executor"] = member["executor"]
        entries.append(dict(record["semantics"]["entries"][i], bundle=bundle))
        run = f"20261101T000000Z-{family}-{i}"
        label = forward._STORES[family]
        source = "//" + label.split("//")[1].replace(":store_", ":")
        case = dict(evidence[i], built=dict(built, execution="graph", fixture="seeded"))
        report = {"schema": "forward-numerics/v1", "device": "NVIDIA B200", "family": family, "bundle": deepcopy(bundle),
                  "cases": {"test": case}, "complete": True, "tests": {"suite": "passed"}, "expected_cases": ["test"]}
        oracle = _record(label, run, {"source": source, "inputs": {"test": "abc"}}, {source: dict(stamp)})
        store(oracle, report)
        reports.append((oracle, report))
        if owner in (req["left"], req["right"]):
            point["records"].append({"owner": owner, "family": family, "run": run, "case": "test", "coverage": "exact"})

    if kind != "standard":
        selection.update(collection="paper")
    memory["bundles"] = deepcopy(output["bundles"])
    timing = _record(record["label"], RUN, dict(record["semantics"], entries=entries, machine=output["machine"]), stamps)
    mem = _record("@fsla_bench" + memory["session"], MEMORY,
                  {"session": memory["session"], "mode": "memory", "protocol": forward.MEMORY_PROTOCOL,
                   "calls": memory["calls"], "machine": memory["machine"], "entries": deepcopy(entries)}, deepcopy(stamps))
    timing["provenance"]["box"] = output["box"]
    _observations(output)
    store(timing, output)
    store(mem, memory)
    return selection, output, memory, reports


def _row(selection):
    return export(json.dumps(selection).encode(), Path("results"))["rows"][0]


@pytest.mark.parametrize("fixture", ["gain"], indirect=True)
def test_gain_export_includes_same_session_centre(fixture):
    selection, output, *_ = fixture
    point, = selection["rows"]
    centre = dict(point, key="centre", left=point["right"], records=point["records"][1:])
    selection["rows"].append(centre)
    control, gain = export(json.dumps(selection).encode(), Path("results"))["rows"]
    assert control["request"]["family"] == gain["request"]["family"] == "gain"
    assert len(control["arms"]) == 5
    assert control["ratio"] == 1.0 and gain["ratio"] == 0.5
    assert control["left"]["validation"] == gain["right"]["validation"]
    output["members"].pop()
    with pytest.raises(ValueError, match="roster"):
        _row(selection)


def test_export_is_regenerable(fixture, tmp_path):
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
    assert row["status"] == "ok" and row["protocol"] == forward.INDEPENDENT
    assert row["exit"] == "settled" and row["clock"]["locked"] is False
    left = row["left"]
    assert left["samples"] == 176 and left["calls"] == [88, 88] and len(left["processes"]) == 2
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
    assert row["ratio"] is None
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
    assert row["ratio"] is None
    memory["rows"][0]["built"]["head_blocks"] = []
    with pytest.raises(ValueError, match="strategy"):
        _row(selection)


def test_setup_refusal_keeps_separately_verified_memory(fixture):
    selection, output, memory, _ = fixture
    member = output["members"][1]
    member.update(status="failed", error="Traceback\nValueError: indexing_risk")
    del member["built"]
    selection["rows"][0]["records"].pop()
    peer = _row(selection)["right"]
    assert peer["memory"]["status"] == "ok" and peer["reason"] == "ValueError: indexing_risk"
    assert peer["peak_allocated_bytes"] > 0 and peer["state_bytes"] > 0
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


def test_equal_worker_times_are_uncertain(fixture):
    selection, output, _, _ = fixture
    _observations(output, timings={("right", i): (6.0, 8) for i in (0, 1)})
    row = _row(selection)
    assert row["ratio"] == row["speedup"] == 1.0
    assert row["worker_overlap"] and row["uncertain"] and row["within_process_spread"]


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
    revisions = {k: PINS[k] for k in ("candidate", "bench")}
    selection.update(candidate="1" * 40, bench="3" * 40)
    selection["rows"][0]["revisions"] = revisions
    table = export(json.dumps(selection).encode(), Path("results"))
    assert all(table[k] == selection[k] for k in PINS)
    assert table["rows"] == [dict(inherited, revisions=revisions)]


@pytest.mark.parametrize("role", ["candidate", "bench"])
def test_replacement_cannot_reuse_default_revision_for_one_role(fixture, role):
    selection, *_ = fixture
    revisions = {k: PINS[k] for k in ("candidate", "bench")}
    selection["rows"][0]["revisions"] = revisions
    revisions[role] = "f" * 40
    with pytest.raises(ValueError, match=f"wrong {role} revision"):
        _row(selection)


@pytest.mark.parametrize("invalid", [None, {}, {"candidate": "a" * 40}, PINS,
                                     {"candidate": "ABC", "bench": "c" * 40}])
def test_replacement_requires_both_code_pins_and_no_results_pin(fixture, invalid):
    selection, *_ = fixture
    selection["rows"][0]["revisions"] = invalid
    with pytest.raises(ValueError, match="revisions"):
        _row(selection)


def test_replacement_checks_numerical_and_memory_revisions(fixture):
    selection, _, memory, reports = fixture
    point = selection["rows"][0]
    point["revisions"] = {k: PINS[k] for k in ("candidate", "bench")}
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
    stamp["git_sha"] = "b" * 40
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


def test_unverified_member_has_diagnostic_time_but_no_ratio(fixture):
    selection, *_ = fixture
    record = selection["rows"][0]["records"][0]
    record.update(coverage="representative", reason="matches execution path")
    row = _row(selection)
    assert row["left"]["status"] == "unverified" and row["left"]["gpu_ms"] > 0
    assert row["ratio"] is None and row["right"]["gpu_ms"] > 0
    record["size_checks"] = ["size-case"]
    with pytest.raises(ValueError, match="citation"):
        _row(selection)


def test_memory_revision_is_independent_of_session_revision(fixture):
    selection, _, memory, _ = fixture
    owner = selection["rows"][0]["right"]
    memory["bundles"][owner]["stamp"]["git_sha"] = "b" * 40
    with pytest.raises(ValueError, match="bundle"):
        _row(selection)


def test_physical_storage_excludes_snapshot_and_checks_the_inventory(fixture):
    selection, output, *_ = fixture
    selection["rows"][0]["memory_run"] = None
    output["members"][0]["built"]["inventory"]["physical_bytes"]["state"] -= 1
    _observations(output)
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
    _observations(output, timings={("left", 0): (lambda r, j: 7.0 if (r, j) == (7, 10) else 6.0, 8)})


def test_valid_timeout_retains_every_sample_and_reports_stop_separately(fixture):
    selection, output, *_ = fixture
    _limited(output)
    row = _row(selection)
    assert row["policy"] == forward.PAPER_POLICY
    assert row["status"] == "ok" and row["uncertain"]
    assert row["exit"] == "timeout" and row["sampling_limited"]
    assert row["ratio"] == 0.5
    left = row["left"]
    assert left["sampling_limited"] and left["settled"] is False
    assert left["gpu_noise"] > 0.005 and len(left["processes"]) == 2 and left["calls"] == [88, 88]
    assert [w["exit"] for w in left["workers"]] == ["timeout", "settled"]
    assert not row["right"]["sampling_limited"]


@pytest.mark.parametrize("problem", ["settled", "exit", "evidence", "noise", "duration", "coordinate", "elapsed",
                                     "worker_rounds", "clock", "coverage", "processes", "spread"])
def test_timeout_never_bypasses_validation(fixture, problem):
    selection, output, *_ = fixture
    _limited(output)
    left = output["members"][0]
    first = next(s for s in output["samples"] if s["member"] == "left")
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
    elif problem == "elapsed":
        left["workers"][0]["elapsed_s"] = 0.1
    elif problem == "worker_rounds":
        left["workers"][0]["rounds"] = 1
    elif problem == "clock":
        first["sm_ghz"] = 0.0
    elif problem == "coverage":
        output["samples"] = [s for s in output["samples"] if s["member"] != "left" or s["rep"] < 3]
    elif problem == "processes":
        left["pooled"]["processes"][0] += 0.5
    else:
        left["pooled"]["spread_ms"] += 0.5
    row = _row(selection)
    assert row["ratio"] is None
    assert ("gpu_ms" in row["left"]) == (problem == "evidence")
    if problem == "exit":
        assert row["right"]["status"] == "wrong protocol"
    else:
        assert row["right"]["status"] == "ok"
        assert row["left"]["peak_allocated_bytes"] == 90 << 20


def test_rounding_in_verified_relative_sd_is_portable(fixture):
    import math
    selection, output, *_ = fixture
    _limited(output)
    stats = output["members"][0]["pooled"]
    stats["gpu_noise"] = math.nextafter(stats["gpu_noise"], 1.0)
    assert _row(selection)["left"]["gpu_noise"] == stats["gpu_noise"]


def test_distinct_worker_medians_can_overlap(fixture):
    selection, output, *_ = fixture
    _observations(output, timings={("left", 1): (14.0, 8)})
    row = _row(selection)
    assert row["worker_overlap"] and row["within_process_spread"] and row["uncertain"]
    assert row["ratio"] == 10 / 12 and row["speedup"] == 12 / 10


@pytest.mark.parametrize("fixture", ["paper"], indirect=True)
def test_pinned_paper_collection(fixture):
    selection, output, memory, _ = fixture
    point, = selection["rows"]
    point["revisions"] = {k: PINS[k] for k in ("candidate", "bench")}
    table = export(json.dumps(selection).encode(), Path("results"))
    assert table["collection"] == "paper"
    row, = table["rows"]
    assert row["status"] == "ok" and row["memory_run"] == MEMORY
    assert row["attempts_per_round"] == 11 and len(row["arms"]) == 2
    assert row["request"]["memory_target"] == memory["session"]
    output["members"].pop()
    with pytest.raises(ValueError, match="roster"):
        _row(selection)


def test_paper_protocol_cannot_be_assigned_to_a_standard_run(fixture):
    selection, _, _, _ = fixture
    selection.update(collection="paper")
    with pytest.raises(ValueError, match="paper_session"):
        _row(selection)


@pytest.fixture
def independent(fixture):
    """Two independent workers per arm with different stopping rounds."""
    _observations(fixture[1], timings={("left", 0): (9.0, 8), ("left", 1): (4.0, 12)})
    return fixture


def test_independent_export_uses_worker_medians_without_alignment(independent):
    selection, *_ = independent
    table = export(json.dumps(selection).encode(), Path("results"))
    assert table["schema"] == "forward-table/v2" and table["policy"] == forward.PAPER_POLICY
    row, = table["rows"]
    assert row["status"] == "ok" and row["protocol"] == forward.INDEPENDENT
    assert row["ratio"] == 6.5 / 12 and row["speedup"] == 12 / 6.5
    assert row["left"]["calls"] == [88, 132] and row["right"]["calls"] == [88, 88]
    assert row["left"]["peak_allocated_bytes"] == 90 << 20
    selection["schema"] = "unknown"
    with pytest.raises(ValueError, match="forward-selection/v2"):
        _row(selection)


def test_missing_protocol_cannot_supply_measurements(fixture):
    del fixture[1]["protocol"]
    with pytest.raises(ValueError, match="protocol"):
        _row(fixture[0])


@pytest.mark.parametrize("what", ["order", "duplicate", "worker", "plan", "calls", "timing", "budget", "pooled"])
def test_inconsistent_independent_observations_cannot_claim_a_speedup(independent, what):
    selection, output, *_ = independent
    left = output["members"][0]
    worker = left["workers"][0]
    samples = [s for s in output["samples"] if s["member"] == left["id"]]
    if what == "order":
        output["samples"].reverse()
    elif what == "duplicate":
        samples[1].update(samples[0])
    elif what == "worker":
        left["workers"].pop()
    elif what == "plan":
        worker["built"]["strategy"] = "different"
    elif what == "calls":
        worker["calls"] -= 1
    elif what == "timing":
        samples[0]["gpu_ms"] *= 2
    elif what == "budget":
        worker["exit"] = "timeout"
    else:
        left["pooled"]["gpu_ms"] = 9.0
    assert _row(selection)["ratio"] is None


def test_one_worker_cannot_meet_the_other_workers_minimum(independent):
    selection, output, *_ = independent
    _observations(output, timings={("left", 0): (1.0, 8)})
    row = _row(selection)
    assert row["ratio"] is None and row["left"]["status"] == "insufficient samples"
    assert row["right"]["status"] == "ok" and row["left"]["peak_allocated_bytes"] > 0


@pytest.fixture
def split(fixture, monkeypatch):
    """Give each owner an immutable timing and memory label in addition to the original group."""
    selection, grouped, _, reports = fixture
    point, = selection["rows"]
    sources = point["sources"] = {}
    results = Path("results")
    base = PINS["results_commit"]
    stored = {}
    original = forward._blob

    def blob(repo, revision, path):
        if path in stored:
            assert repo == results and revision == base
            return deepcopy(stored[path])
        return original(repo, revision, path)

    snapshots = {}
    # A replacement B200 may have a different UUID but has the same environment contract.
    for key, data_key, target in (("run", "members", grouped["session"]),
                                  ("memory_run", "rows", grouped["session"].replace(":session.", ":memory."))):
        original_run = point.pop(key)
        label = "@fsla_bench" + target
        folder = Path("records") / forward.label_path(label)
        for side in ("left", "right"):
            owner = point[side]
            targets = forward.member_targets(owner)
            actual = targets["target" if key == "run" else "memory_target"]
            stamp = {"git_sha": PINS["candidate" if side == "left" else "bench"]}
            src = sources.setdefault(side, {})
            run = src[key] = original_run + "-" + side
            envelope = original(results, base, folder / f"{original_run}.json")
            output = original(results, base, folder / envelope["output"])
            output.update(run=run, session=actual, bundles={owner: output["bundles"][owner]})
            output[data_key] = [m for m in output[data_key] if m["owner"] == owner]
            semantics = dict(envelope["semantics"], session=actual, machine=output["machine"])
            semantics["entries"] = [e for e in semantics["entries"] if e["owner"] == owner]
            record = _record("@fsla_bench" + actual, run, semantics, {owner: stamp})
            if key == "run":
                record["provenance"]["box"] = output["box"] = side + "-gpu"
                _observations(output)
            root = Path("records") / forward.label_path(record["label"])
            stored[root / (run + ".json")] = record
            stored[root / record["output"]] = output
            snapshots[side, key] = record, output
    monkeypatch.setattr(forward, "_blob", blob)
    return selection, snapshots, reports


def test_join_two_single_owner_runs_and_separate_memory(split):
    selection, _, _ = split
    row = _row(selection)
    assert row["speedup"] == 2.0 and row["run"] is row["memory_run"] is None
    for side in ("left", "right"):
        member = row[side]
        assert member["source"]["run"] == RUN + "-" + side
        assert member["memory"]["run"] == MEMORY + "-" + side
        assert member["source"]["box"] == side + "-gpu"
        assert member["source"]["clock"]["locked"] is False
        assert len(member["workers"]) == 2 and member["peak_allocated_bytes"] == 90 << 20


def test_reuse_reference_from_a_group_with_another_candidate(split):
    selection, snapshots, reports = split
    point, = selection["rows"]
    # Pick the old group for the peer. Its FSLA stamp is irrelevant to the selected reference.
    req = next(r for r in forward.requests() if r["group"] == point["group"])
    point["sources"]["right"] = {"run": RUN, "target": req["target"], "memory_run": MEMORY,
                                 "memory_target": req["memory_target"]}
    for key in ("run", "memory_run"):
        record, data = snapshots["left", key]
        record["provenance"]["checkouts"][point["left"]]["git_sha"] = "f" * 40
        data["bundles"][point["left"]]["stamp"]["git_sha"] = "f" * 40
    evidence = reports[0][0]
    next(iter(evidence["provenance"]["checkouts"].values()))["git_sha"] = selection["candidate"] = "f" * 40
    row = _row(selection)
    assert row["speedup"] == 2 and row["right"]["source"]["run"] == RUN
    assert row["left"]["bundle"]["git_sha"] == "f" * 40


@pytest.mark.parametrize("field", ["driver", "compute_cap", "name"])
def test_split_sessions_require_a_matching_platform(split, field):
    selection, snapshots, _ = split
    for key in ("run", "memory_run"):
        record, data = snapshots["right", key]
        data["machine"]["devices"][0][field] += "x"
        record["key"] = forward.key(record["semantics"])
    row = _row(selection)
    assert row["status"] == "device or driver mismatch" and row["ratio"] is None
    assert all(row[s]["gpu_ms"] > 0 for s in ("left", "right"))


def test_reference_only_diagnostic_and_later_completion(split):
    selection, _, _ = split
    point, = selection["rows"]
    point["sources"]["left"] = {"reason": "candidate unavailable"}
    point["records"].pop(0)
    row = _row(selection)
    assert row["status"] == "missing" and row["ratio"] is None
    assert row["left"]["reason"] == "candidate unavailable"
    assert row["right"]["status"] == "ok" and row["right"]["gpu_ms"] == 12


def test_split_must_validate_the_selected_member(split):
    selection, snapshots, reports = split
    _, output = snapshots["right", "run"]
    output["clock"]["locked"] = True
    assert _row(selection)["ratio"] is None
    output["clock"]["locked"] = False
    reports[1][1]["bundle"]["environment"] = "different build"
    with pytest.raises(ValueError, match="implementation"):
        _row(selection)


def test_single_member_collection_rejects_extra_members(split):
    selection, snapshots, _ = split
    _, output = snapshots["right", "run"]
    output["members"].append(deepcopy(output["members"][0]))
    with pytest.raises(ValueError, match="roster"):
        _row(selection)


def test_split_rejects_short_memory_protocol_even_with_consistent_envelope(split):
    selection, snapshots, _ = split
    record, output = snapshots["right", "memory_run"]
    record["semantics"]["calls"] = output["calls"] = 4
    output["rows"][0]["eager"].pop()
    record["key"] = forward.key(record["semantics"])
    with pytest.raises(ValueError, match="five calls"):
        _row(selection)


def test_split_rejects_unregistered_target_before_reading(split):
    selection, *_ = split
    selection["rows"][0]["sources"]["right"]["target"] = "//measure:reference_session.unknown"
    with pytest.raises(ValueError, match="does not collect"):
        _row(selection)


def test_changed_draw_implementation_cannot_supply_a_comparison(split):
    selection, snapshots, _ = split
    for key in ("run", "memory_run"):
        record, _ = snapshots["right", key]
        record["semantics"]["entries"][0]["cells"][0]["draw"] = "9" * 64
        record["key"] = forward.key(record["semantics"])
    row = _row(selection)
    assert row["ratio"] is None and row["status"] == "draw implementation mismatch"


def test_independent_entry_must_match_its_registered_parameters(split):
    selection, snapshots, _ = split
    record, _ = snapshots["right", "run"]
    record["semantics"]["entries"][0]["params"]["native"] = 0
    record["key"] = forward.key(record["semantics"])
    with pytest.raises(ValueError, match="workload declaration"):
        _row(selection)


def test_application_peak_preserves_real_storage():
    from fsla_bench.report.forward import _application_peak

    physical = {"state": 50, "benchmark_only": 50, "workspace": 10}
    inventory = {"physical_bytes": physical, "total_bytes": 110, "shared": []}
    sample = {k: {"allocated": 139} for k in ("before", "live", "peak", "after_release")}
    built = {"inventory": inventory, "retained": True, "context": 65536}
    memory = {"built": built, "eager": [sample]}
    assert _application_peak(memory, 139) == {
        "memory_accounting": "ok", "benchmark_only_bytes": 50, "application_peak_allocated_bytes": 89}
    sample["after_release"]["allocated"] = 109
    assert _application_peak(memory, 139)["memory_accounting"] == "inconsistent"
    sample["after_release"]["allocated"] = 139
    inventory["shared"] = [{"categories": ["benchmark_only", "state"], "bytes": 50}]
    assert _application_peak(memory, 139)["application_peak_allocated_bytes"] == 139
    inventory["shared"] = []
    physical["benchmark_only"] = -1
    assert _application_peak(memory, 139)["application_peak_allocated_bytes"] is None
    physical["benchmark_only"] = 0
    inventory["total_bytes"] = 60
    assert _application_peak(memory, 139)["application_peak_allocated_bytes"] == 139
    del physical["benchmark_only"]
    assert _application_peak(memory, 139)["memory_accounting"] == "unknown"
    assert _application_peak(None, None)["memory_accounting"] == "unavailable"


def test_stateless_training_saved_outputs_remain_in_peak():
    from fsla_bench.report.forward import _application_peak

    inventory = {"physical_bytes": {"inputs": 16, "parameters": 32, "outputs": 16}, "total_bytes": 64, "shared": []}
    memory = {"built": {"inventory": inventory, "workload": "training"}}
    assert _application_peak(memory, 80)["application_peak_allocated_bytes"] == 80
