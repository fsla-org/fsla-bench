"""Independent timing, validation and two-process evidence on stored-session shaped host data."""
from __future__ import annotations

import dataclasses
import json
import statistics
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from fsla_devtools.cells import cell, central
from fsla_devtools.timing import session
from fsla_devtools.timing.stopwatch import protocol

from fsla_bench.measure import forward
from fsla_bench.measure.forward import attach_memory, compare, requests
from fsla_bench.measure.groups import STANDARD, training_matrix


def _observations(output, *, timings=None, skipped=()):
    """Build a full roster in worker order, with independent histories and optional discarded rounds."""
    output.update(seed=session.seed_of(output["run"]), samples=[], rounds=0, exit="settled")
    by_id = {m["id"]: m for m in output["members"]}
    for m in by_id.values():
        m.update(workers=[], instrument=output["instrument"])
    for index, (ident, process) in enumerate(session.schedule(list(by_id), 2, output["seed"])):
        m = by_id[ident]
        worker = {"process": process, "index": index, "status": m["status"], "throttled": 0}
        m["workers"].append(worker)
        if m["status"] != "ok":
            worker["error"] = m["error"]
            continue
        ms, rounds = (timings or {}).get((ident, process), (6.0 if ident in ("left", "gain-0") else 12.0, 8))
        samples = [{"member": ident, "process": process, "round": r, "rep": j, "sm_ghz": 1.9,
                    "gpu_ms": ms(r, j) if callable(ms) else ms}
                   for r in range(rounds) for j in range(output["reps"]) if (ident, process, r) not in skipped]
        output["samples"].extend(samples)
        times = [s["gpu_ms"] for s in samples]
        settled = session.settled(times, session.noise_history(samples))
        q = statistics.quantiles(times, n=4)
        worker.update(built=deepcopy(m["built"]), instrument=m["instrument"], rounds=rounds,
                      calls=len(times), accepted_gpu_ms=sum(times), throttled=rounds * output["reps"] - len(times),
                      gpu_ms=statistics.median(times), mean=statistics.mean(times), iqr=q[2] - q[0],
                      noise=statistics.stdev(times) / statistics.mean(times), elapsed_s=2.0 if settled else 16.0,
                      settled=settled, exit="settled" if settled else "timeout")
        output["rounds"] = max(output["rounds"], rounds)
        if not settled:
            output["exit"] = "timeout"
    for ident, m in by_id.items():
        if m["status"] != "ok":
            continue
        mine = [s for s in output["samples"] if s["member"] == ident]
        workers = m["workers"]
        m.update(calls=len(mine), accepted_gpu_ms=sum(w["accepted_gpu_ms"] for w in workers),
                 settled=all(w["settled"] for w in workers), throttled=sum(w["throttled"] for w in workers),
                 pooled=session.independent_stats(mine, 2))


def _session(group="decode-populated-layer-h2048-pilot", family="fa4", *, run="a"):
    collection = "paper" if family == "gain" else "standard"
    req = next(r for r in requests(collection) if r["group"] == group and r["family"] == family)
    common = {"session": req["target"], "reps": 11, "processes_per_member": 2, "protocol": session.INDEPENDENT, "trace": [],
              "sampling": dict(forward.SAMPLING), "stopping": "stdrel"}
    record = {"run": run, "label": "@fsla_bench" + req["target"],
              "semantics": dict(common, timer=protocol(), clock="unlocked", rounds=8, stopping="stdrel")}
    device = {"name": "NVIDIA B200", "driver": "600", "compute_cap": "10.0"}
    output = dict(common, run=run, box="gpu", machine={"devices": [device]}, clock={"locked": False},
                  members=[], bundles={}, first_round=0,
                  instrument=protocol()["instrument"], warmup=10)
    record["semantics"]["warmup"] = 10
    evidence = []
    configs = [(side, req[side], req[field]) for side, field in (("left", "cell"), ("right", "reference_cell"))]
    if family == "gain":
        configs = [(f"gain-{i}", r["left"], r["cell"]) for i, r in enumerate(
            r for r in requests("paper") if r["group"] == group)]
    for i, (side, owner, name) in enumerate(configs):
        spec = cell(name)
        b = {k: req[k] for k in ("tokens", "context", "hidden", "scope", "batch", "retained", "d_v", "heads")}
        b.update(subject=req["subject"], level=req["scope"], seed=spec.seed, draw_protocol=forward.DRAW_PROTOCOL,
                 dtype="bf16", causal=True,
                 segments=[req["tokens"]], output_projection=req["scope"] == "layer")
        if not i or family in ("routing", "gain"):
            b.update(backend="decode" if spec.decode_steps else "prefill", gain=spec.gain,
                     routing=json.loads(json.dumps(dataclasses.asdict(spec.routing))), prefix_source="production",
                     terms=spec.group, slots=spec.routing.N, cell_fields={"name": name},
                     strategy=None, strategy_limits=None, segment_bounds=[[0, req["tokens"]]],
                     head_blocks=[{"batch": [0, spec.B], "heads": [0, spec.H]}], prefix_plan=None)
        elif family == "fa4":
            b.update(backend="flash", native=True, implementation="FA4", prefix_source="drawn", num_splits=0, heads=16,
                     kv_heads=4, tail=[4096, 4097], state_bytes=4097 * 1024, producer="compiled_packed", static=True)
        else:
            b.update(backend="chunk_linear_attn", library="fla", d_k=req["slots"], normalize=True, feature_map="elu+1")
            if group.endswith("-s1024"):
                b.update(segments=[1024] * 64)
        bundle = output["bundles"][owner] = {"digest": "sha", "environment": "env"}
        if owner.startswith("@candidate"):
            executor = "measure.provider:timed"
            params = {"arm": req["subject"], "scope": req["scope"]}
        else:
            executor = "fsla_bench.measure." + ("attention:flash" if family == "fa4" else "linear:fla_linear")
            params = (STANDARD[group].flash_arms or STANDARD[group].linear_arms)[0][1]
        record["semantics"].setdefault("entries", []).append(
            {"owner": owner, "cells": [dict(central().cell(name), draw="1" * 64)], "bundle": bundle,
             "kind": "timed", "executor": executor, "params": deepcopy(params)})
        output["members"].append({"id": side, "owner": owner, "cell": name, "status": "ok", "built": b,
                                  "executor": executor})
        path = forward._path(owner, b)
        evidence.append({"status": "passed", "digest": "sha", "owner": owner, "path": path, "target": "test",
                         "oracle_revision": "oracle1", "rule": "fixture", "cases": [name], "exact_checks": True,
                         "errors": {k: {"passed": True, "nonfinite": 0, "max_abs": 0, "error_sq": 0, "reference_sq": 1}
                                    for k in ("output", "state", "k", "v")},
                         "coverage": "exact",
                         "artifact": "test.json", "run": "validation"})
    _observations(output)
    return req, record, output, evidence


class Forward(unittest.TestCase):
    def test_timing_requires_the_pinned_stream_policy(self):
        _, record, output, _ = _session()
        self.assertTrue(forward._standard(record, output))
        record["semantics"]["timer"]["stream"] = "unknown"
        self.assertFalse(forward._standard(record, output))

    def test_pilot_attempts_require_registered_long_prompt(self):
        group = "prefill-stateless-layer-h2048-t1048576"
        _, record, output, _ = _session(group)
        output["reps"] = record["semantics"]["reps"] = 3
        self.assertFalse(forward._standard(record, output))
        pilot = next(r for r in requests("pilot") if r["group"] == group)
        self.assertEqual(pilot["memory_target"], "//measure:paper_memory." + group)
        for name, eligible in ((group, True), ("decode-populated-layer-h2048-pilot", False)):
            target = "//measure:pilot_session." + name
            record["label"] = "@fsla_bench" + target
            output["session"] = record["semantics"]["session"] = target
            self.assertEqual(forward._standard(record, output), eligible)

    def test_forward_measurements_must_use_registered_streams(self):
        for key, value in (("draw_protocol", "unknown"), ("seed", 123)):
            req, record, output, evidence = _session()
            output["members"][1]["built"][key] = value
            row = compare(req, record, output, evidence)
            self.assertEqual(row["right"]["status"], "workload mismatch")
            self.assertIsNone(row["ratio"])

    def test_sweeps_keep_root_seeds_fixed(self):
        for r in requests():
            root = 7430 if "_decode_" in r["subject"] else 7431 if r["context"] else 7401
            self.assertEqual(cell(r["cell"]).seed, root, r)
            self.assertEqual(cell(r["reference_cell"]).seed, root if r["family"] == "routing" else 0, r)

    def test_manifest(self):
        pairs = list(requests())
        for r in pairs:
            self.assertLessEqual(len(r["target"].split(":")[1] + ".program.sh.repo_mapping"), 255)
            group = STANDARD[r["group"]]
            self.assertIn(r["cell"], group.cells)
            self.assertIn(r["reference_cell"], group.cells)
        self.assertEqual({r["scope"] for r in pairs if r["group"].endswith("-pilot")}, {"op", "projected", "layer"})
        self.assertEqual({r["slots"] for r in pairs if r["family"] == "routing"}, {256, 4096, 65536, 1048576})
        self.assertEqual(len({(r["target"], r["left"], r["right"]) for r in pairs}), len(pairs))

    def test_member_manifest_covers_each_distinct_paper_configuration_once(self):
        entries = forward.members()
        owners = set()
        for req in requests("paper"):
            for side, field in (("left", "cell"), ("right", "reference_cell")):
                owner = req[side]
                owners.add(owner)
                entry = entries[owner]
                self.assertEqual(entry["cell"], req[field])
                self.assertIn(req["group"], entry["groups"])
                self.assertEqual(forward.source_target(req, side), entry["target"])
                self.assertEqual(forward.source_target(req, side, memory=True), entry["memory_target"])
        self.assertEqual(owners, entries.keys())
        self.assertEqual(len({row["target"] for row in entries.values()}), len(entries))
        self.assertTrue(any(len(row["groups"]) > 1 for row in entries.values()))

    def test_dense_populated_decode_uses_the_same_prefix_and_seed_in_each_scope(self):
        pairs = [r for r in requests() if r["family"] == "routing" and r["tokens"] == 1]
        self.assertEqual(len(pairs), 15)
        for req in pairs:
            a, b = cell(req["cell"]), cell(req["reference_cell"])
            self.assertEqual((a.seed, a.tokens, a.hidden_size), (b.seed, b.tokens, b.hidden_size))
            self.assertNotEqual(a.routing, b.routing)
            self.assertTrue(req["retained"])
            self.assertEqual(req["context"], a.tokens)

    def test_invalid_sample_coordinates_and_false_settling(self):
        for update in ({"round": -1}, {"rep": 2}):
            args = _session()
            args[2]["samples"][0].update(update)
            self.assertEqual(compare(*args)["status"], "invalid samples")
        req, record, output, evidence = _session()
        _observations(output, timings={("left", 1): (1.0, 8)})
        self.assertEqual(compare(req, record, output, evidence)["status"], "insufficient samples")
        output["sampling"]["min_calls"] = 1
        self.assertEqual(compare(req, record, output, evidence)["status"], "wrong protocol")

    def test_controlled_fsla_observations_cannot_claim_exact_seeded_coverage(self):
        req, _, output, evidence = _session()
        member = output["members"][0]
        member["built"]["oracle"] = {"subject": req["subject"]}
        select = {"owner": req["left"], "case": "row", "run": "run", "coverage": "exact"}
        bundle = output["bundles"][req["left"]]
        bundle["environment"] = "env"
        case = dict(evidence[0], built=dict(member["built"], execution="graph", fixture="controlled"))
        report = {"family": "fsla", "bundle": bundle, "cases": {"row": case}, "tests": {"oracle": "passed"},
                  "complete": True, "expected_cases": ["row"]}
        with self.assertRaisesRegex(ValueError, "representative"):
            forward._binding(select, output, report, "r", "c")
        case["built"]["fixture"] = "seeded"
        binding = forward._binding(select, output, report, "r", "c")
        self.assertEqual(binding["status"], "passed")
        for field, value in (("head_blocks", []), ("prefix_plan", {"strategy": "TokenFirst"})):
            case["built"][field] = value
            with self.assertRaisesRegex(ValueError, "traversal"):
                forward._binding(select, output, report, "r", "c")
            case["built"][field] = member["built"][field]
            changed = dict(member, built=dict(member["built"], **{field: value}))
            self.assertEqual(forward._evidence(changed, "sha", [binding]), "unverified")
        case["built"]["fixture"] = "controlled"
        select.update(coverage="representative", reason="same path", size_checks=["dimensions"])
        self.assertEqual(forward._binding(select, output, report, "r", "c")["status"], "passed")
        case["built"]["execution"] = "eager"
        with self.assertRaisesRegex(ValueError, "replay"):
            forward._binding(select, output, report, "r", "c")

    def test_envelope_binds_the_output_and_bundle(self):
        req, record, output, _ = _session()
        owner = req["left"]
        run = "20261223T010203Z-12345678"
        stamp = {"git_sha": "c" * 40}
        bundle = {"digest": "sha", "environment": "env"}
        output.update(run=run, members=output["members"][:1], bundles={owner: dict(bundle, stamp=stamp)})
        record["semantics"].update(machine=output["machine"], entries=[
            {"owner": owner, "cells": [{"name": req["cell"]}], "bundle": bundle}])
        record.update(run=run, format=forward.FORMAT, key=forward.key(record["semantics"]), ok=True,
                      output=f"{run}/output.json", provenance={"run": run, "box": output["box"], "checkouts": {owner: stamp}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            sub = path.parent / record["output"]
            sub.parent.mkdir()
            sub.write_text(json.dumps(output))
            path.write_text(json.dumps(record))
            self.assertEqual(forward._load(path)[0], record)
            for bad in ({"ok": False}, {"label": "@other" + output["session"]}, {"key": "wrong"}):
                path.write_text(json.dumps(dict(record, **bad)))
                with self.assertRaises(ValueError):
                    forward._load(path)
            path.write_text(json.dumps(record))
            output["bundles"][owner]["digest"] = "other"
            sub.write_text(json.dumps(output))
            with self.assertRaisesRegex(ValueError, "bundle"):
                forward._load(path)

    def test_representative_coverage_requires_the_same_subject_and_all_tests(self):
        req, _, output, evidence = _session()
        member = output["members"][1]
        select = {"owner": req["right"], "case": "row", "run": "run", "coverage": "representative"}
        bundle = output["bundles"][req["right"]]
        bundle["environment"] = "env"
        case = dict(evidence[1], built=dict(member["built"]))
        report = {"family": "fa4", "bundle": bundle, "cases": {"row": case}, "tests": {"oracle": "unbuilt"},
                  "complete": True, "expected_cases": ["row"]}
        self.assertEqual(forward._binding(select, output, report, "r", "c")["status"], "incomplete")
        report["tests"]["oracle"] = "passed"
        self.assertEqual(forward._binding(select, output, report, "r", "c")["status"], "passed")
        case["built"]["subject"] = "layer_prefill_continued"
        with self.assertRaisesRegex(ValueError, "execution path"):
            forward._binding(select, output, report, "r", "c")

    def test_zero_spread_and_unrelated_timeout(self):
        req, record, output, evidence = _session()
        output["members"].append({"id": "other", "owner": "//measure:other", "status": "ok", "built": {}})
        _observations(output, timings={("other", 1): (1.0, 8)})
        row = compare(req, record, output, evidence)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["left"]["spread_ms"], 0.0)
        self.assertEqual(row["ratio"], 0.50)
        self.assertEqual(row["exit"], "timeout")
        self.assertFalse(row["sampling_limited"])

    def test_each_worker_needs_eight_observed_rounds_and_verified_spread(self):
        args = _session()
        _observations(args[2], skipped={("right", 0, 1)})
        row = compare(*args)
        self.assertIsNone(row["ratio"])
        self.assertEqual(row["right"]["status"], "insufficient samples")
        self.assertGreater(row["left"]["gpu_ms"], 0)
        for spread in (None, float("nan")):
            args = _session()
            args[2]["members"][1]["pooled"]["spread_ms"] = spread
            self.assertIsNone(compare(*args)["ratio"])

    def test_different_worker_histories_and_workload_checks(self):
        args = _session()
        _observations(args[2], timings={("left", 1): (4.0, 13)}, skipped={("left", 1, 4)})
        self.assertEqual(compare(*args)["ratio"], 5 / 12)
        for key, value in (("context", 42), ("subject", "op_decode_empty"), ("scope", "op"), ("level", "projected"),
                           ("kv_heads", 1), ("retained", False), ("native", False)):
            args = _session()
            args[2]["members"][1]["built"][key] = value
            self.assertEqual(compare(*args)["status"], "workload mismatch")
        args = _session()
        args[2]["members"].append(args[2]["members"][1])
        self.assertEqual(compare(*args)["status"], "wrong protocol")
        args[2]["members"].pop()
        args[2]["trace"] = ["cuda"]
        self.assertEqual(compare(*args)["status"], "wrong protocol")

    def test_oracle_eligibility_is_per_member(self):
        args = _session()
        evidence = args[-1]
        for change in ({"status": "failed"}, {"coverage": "representative"}, {"digest": "old"}, {"path": {}},
                      {"errors": {"state": {"passed": False, "nonfinite": 0}}}):
            row = compare(*args[:3], [evidence[0], dict(evidence[1], **change)])
            self.assertIn("gpu_ms", row["right"])
            self.assertIn("gpu_ms", row["left"])
            self.assertIsNone(row["ratio"])
        self.assertIsNone(compare(*args[:3], evidence[:1])["ratio"])
        evidence[1].update(coverage="representative", reason="large cache", size_checks=["long-prefix"])
        self.assertIsNotNone(compare(*args)["ratio"])

    def test_memory_is_an_independent_pass_at_the_same_scope(self):
        req, record, output, evidence = _session()
        row = compare(req, record, output, evidence)
        rows = [dict(m, protocol=forward.MEMORY_PROTOCOL, eager=[{"peak": {"allocated": 42}}], graph_status="failed",
                     built=dict(m["built"])) for m in output["members"]]
        memory = {"session": req["memory_target"], "rows": rows, "run": "mem", "bundles": output["bundles"],
                  "protocol": forward.MEMORY_PROTOCOL, "machine": output["machine"]}
        self.assertEqual(attach_memory(row, memory)["left"]["memory"]["run"], "mem")
        with self.assertRaisesRegex(ValueError, "device"):
            attach_memory(row, dict(memory, machine={"devices": [{"name": "other"}]}))
        with self.assertRaisesRegex(ValueError, "protocol"):
            attach_memory(row, dict(memory, protocol="other"))
        rows[0]["built"]["strategy"] = "changed"
        with self.assertRaisesRegex(ValueError, "strategy"):
            attach_memory(row, memory)
        memory["bundles"][req["left"]]["digest"] = "other"
        self.assertEqual(attach_memory(row, memory)["left"]["memory"]["status"], "unmatched")
        with self.assertRaises(ValueError):
            attach_memory(row, dict(memory, session="different"))

    def test_pinned_run_binds_the_actual_bundle_and_cannot_omit_failed_long_cases(self):
        req, record, output, evidence = _session("prefill-stateless-layer-h2048-t65536-n65536-fla-s1024", "fla")
        owner = req["right"]
        bundle = output["bundles"][owner]
        bundle["environment"] = "pinned"
        select = {"family": "fla", "run": "20261223T010203Z-12345678", "owner": owner, "case": "layer", "coverage": "exact"}
        manifest = {"results_commit": "a" * 40, "records": [select]}
        case = dict(evidence[1], built=output["members"][1]["built"])
        report = {"family": "fla", "bundle": dict(bundle), "complete": True, "tests": {"suite": "passed"},
                  "expected_cases": ["layer", "long-controlled", "long-seeded"],
                      "cases": {"layer": case, "long-controlled": case, "long-seeded": dict(case, status="failed")}}
        with patch.object(forward, "_pinned", return_value=(report, "b" * 40)):
            rows = forward.load_evidence(None, manifest, output)
            self.assertEqual(rows[0]["stress"]["long-seeded"]["status"], "failed")
            self.assertEqual(compare(req, record, output, [evidence[0], *rows])["status"], "unverified")
            select["status"] = "passed"
            with self.assertRaises(ValueError):
                forward.load_evidence(None, manifest, output)
            del select["status"]
            report["bundle"]["digest"] = "other"
            with self.assertRaises(ValueError):
                forward.load_evidence(None, manifest, output)

    def test_pinned_output_must_belong_to_its_selected_run(self):
        run = "20261223T010203Z-12345678"
        source = "//fsla_bench/measure/tests:fa4_numerics"
        semantics = {"source": source, "inputs": {"tool": "abc"}}
        row = {"format": forward.FORMAT, "label": forward._STORES["fa4"], "key": forward.key(semantics),
                   "semantics": semantics, "provenance": {"checkouts": {source: {"git_sha": "b" * 40}}},
                   "run": run, "output": f"{run}/output.json", "ok": True}
        report = {"schema": "forward-numerics/v1", "family": "fa4", "device": "NVIDIA B200"}
        with patch.object(forward, "_blob", side_effect=[row, report, row]):
            self.assertEqual(forward._pinned(None, "a" * 40, "fa4", run), (report, "b" * 40))
            row["output"] = "other/output.json"
            with self.assertRaises(ValueError):
                forward._pinned(None, "a" * 40, "fa4", run)

    def test_realized_split_needs_matching_validation_independent_of_narrow_stress(self):
        args = _session("prefill-stateless-layer-h2048-t65536-n65536-fla-s1024", "fla")
        self.assertEqual(compare(*args)["status"], "unverified")
        args[3][1].update(matching_workload=True, stress={"long-controlled": {"status": "failed"}})
        self.assertEqual(compare(*args)["status"], "ok")
        args[3][1]["status"] = "failed"
        self.assertIsNone(compare(*args)["ratio"])

    def test_worker_plans_must_agree(self):
        args = _session()
        member = args[2]["members"][0]
        member["workers"][1]["built"]["strategy"] = "other"
        self.assertEqual(compare(*args)["status"], "worker plan mismatch")

    def test_systems_routing_and_representative_gain(self):
        layers = {row["cell"] for row in requests("paper") if row["family"] != "gain"}
        training, _ = training_matrix()
        layers.update(m["cell"] for m in training.values() if m["method"] == "fsla")
        for name in layers:
            spec = cell(name)
            self.assertEqual(spec.gain, 2)
            sparse = name.startswith("layer-alt-")
            for side, factors in enumerate((spec.routing.write, *spec.routing.read)):
                for level, factor in enumerate(factors):
                    expected = "entmax2" if sparse and level % 2 == int(side != 0) else "softmax"
                    self.assertEqual(factor, expected, name)

    def test_gain_manifest_and_controls(self):
        group = "prefill-stateless-layer-h2048-t65536-gain"
        rows = [r for r in requests("paper") if r["group"] == group]
        self.assertEqual([cell(r["cell"]).gain for r in rows], [0.25, 0.5, 1, 2, 4])
        self.assertTrue(all(r["right"] == rows[3]["left"] for r in rows))
        args = _session(group, "gain")
        self.assertEqual(compare(*args)["ratio"], 0.5)
        self.assertEqual(compare(rows[3], *args[1:])["ratio"], 1.0)

    def test_priming_is_refused(self):
        args = _session()
        args[2]["primer"] = True
        self.assertEqual(compare(*args)["status"], "wrong protocol")

    def test_size_citation_must_resolve_to_selected_revision(self):
        bad = {"store": "@fsla//measure/tests:store_forward_sizes", "run": "other", "source": "placeholder",
               "revision": "b" * 40, "case": "test"}
        with self.assertRaisesRegex(ValueError, "citation"):
            forward._size(None, "a" * 40, bad, "fsla", {}, {}, "c" * 40)

    def test_routing_pair_survives_fla_failure(self):
        args = _session("prefill-stateless-layer-h2048-t65536-n256-fla", "routing")
        args[2]["members"].append({"id": "third", "owner": "//measure:linear.failed", "status": "failed", "error": "oom"})
        _observations(args[2])
        # A worker that discarded every attempt can determine the session's maximum round count.
        args[2]["members"][-1]["workers"][0].update(rounds=12, throttled=132)
        args[2]["rounds"] = 12
        self.assertEqual(compare(*args)["status"], "ok")
        args[2]["members"][1]["built"]["seed"] += 1
        self.assertIsNone(compare(*args)["ratio"])
        self.assertEqual(compare(*_session("prefill-stateless-layer-h2048-t65536-n256-fla", "fla"))["status"], "ok")
