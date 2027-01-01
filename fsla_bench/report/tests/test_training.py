"""Independent training sources, validation bindings, and partial reports."""

import hashlib
import json
import math
from copy import deepcopy

import pytest
from fsla_devtools.cells import cell, central
from fsla_devtools.cells.streams import PROTOCOL, Stream

from fsla_bench.measure import forward
from fsla_bench.measure.tests.test_forward import _observations, _session
from fsla_bench.measure.training import plan_for
from fsla_bench.report import training


def _built(m):
    c = cell(m["cell"])
    if m["method"] == "fsla":
        names = ["route_W", "route_bias", "gain_bias", "v_proj.weight", "o_proj.weight"]
        params = {
            name: {"shape": [1], "elements": 1, "dtype": "torch.float32" if name.endswith("_bias") else "torch.bfloat16"}
            for name in names
        }
        streams = [Stream.HIDDEN, Stream.ROUTER, Stream.VALUE_WEIGHT, Stream.OUTPUT_WEIGHT, Stream.QUERY]
        return {
            "parameters": params,
            "streams": {s.name: s.seed(c.seed) for s in streams},
            "cell": c.name,
            "subject": m["subject"],
            "scope": "layer",
            "workload": "training",
            "input_projection": True,
            "training_saves": True,
            "output_projection": True,
            "phase": m["phase"],
            "tokens": c.tokens,
            "hidden": 2048,
            "heads": 4,
            "batch": 1,
            "gain": c.gain,
            "seed": c.seed,
            "terms": c.group,
            "d_v": 64,
            "widths": list(c.routing.topology),
            "causal": True,
            "dtype": "bf16",
            "bias": True,
            "draw_protocol": PROTOCOL,
            "optimizer": False,
            "gradient_accumulation": False,
            "retained_graph": False,
            "forward_order": "HeadFirst",
            "scan_order": "ReadFirst",
            "head_blocks": [[0, 4]],
            "segments": [c.tokens],
            "dy_seed": Stream.QUERY.seed(c.seed),
            "dy_stream": "QUERY",
            "gradient_targets": ["hidden_states", "route_W", "route_bias", "gain_bias", "v_proj.weight", "o_proj.weight"],
        }
    p = plan_for(c, m["params"])
    shapes = {"qkv": [2048, 1536], "out": [2048, 1024]}
    p.update(
        parameters={k: {"shape": s, "elements": math.prod(s), "dtype": "torch.bfloat16"} for k, s in shapes.items()},
        gradient_targets=["hidden_states", *shapes],
    )
    return p


@pytest.fixture
def sources(monkeypatch):
    roster = training.manifest()
    pair = roster["comparisons"][0]
    pins = {
        "schema": "training-selection/v1",
        "candidate": "a" * 40,
        "bench": "b" * 40,
        "results_commit": "c" * 40,
        "members": {},
    }
    records, reports = {}, {}
    for side in ("candidate", "reference"):
        key = pair[side]
        m = roster["members"][key]
        owner = m["owner"]
        run = "20261201T000000Z-" + side
        pins["members"][key] = {"timing": run, "validation": run + "-check"}
        _, rec, out, _ = _session(run=run)
        built = _built(m)
        rev = pins["candidate" if side == "candidate" else "bench"]
        bundle = {"digest": rev[0] * 64, "environment": side, "stamp": {"git_sha": rev}}
        rec["label"] = "@fsla_bench" + m["timing"]
        decl = dict(central().cell(m["cell"]), draw="f" * 64)
        rec["semantics"].update(
            session=m["timing"],
            entries=[{"owner": owner, "cells": [decl], "kind": "timed", "executor": m["executor"], "params": m["params"]}],
        )
        ident = "left" if side == "candidate" else "right"
        member = {"id": ident, "owner": owner, "cell": m["cell"], "built": built, "status": "ok", "executor": m["executor"]}
        out.update(session=m["timing"], members=[member], bundles={owner: bundle})
        _observations(out)
        records[run] = rec, out
        reports[run + "-check"] = (
            {
                "schema": "training-check/v1",
                "subject": m["subject"],
                "cell": m["cell"],
                "device": "B200",
                "bundle": deepcopy(bundle),
                "built": deepcopy(built),
                "passed": True,
                "rows": [0, 63, 64, 2048, 4095],
                "restricted": True,
                "finite_full": True,
                "replay": True,
                "relative_l2": 0.04,
                "coverage": "compact stored-operand sequence",
                "errors": {
                    s: {"passed": True, "reference_sq": 1.0, "error_sq": 1e-6} for s in ["output", *built["gradient_targets"]]
                },
            },
            rev,
        )
        report = reports[run + "-check"][0]
        report["replay_errors"] = deepcopy(report["errors"])
    monkeypatch.setattr(forward, "load_session", lambda repo, sha, label, run: records[run])
    monkeypatch.setattr(forward, "_record", lambda repo, sha, label, run: reports[run])
    return pins, records, reports, pair


def test_independent_completion_and_missing_peer(sources):
    pins, records, _, pair = sources
    candidate = pins["members"].pop(pair["candidate"])
    table = training.export(json.dumps(pins), None)
    assert table["comparisons"][0]["speedup"] is None
    assert table["comparisons"][0]["reference_ms"] == 12
    pins["members"][pair["candidate"]] = candidate
    row = training.export(json.dumps(pins), None)["comparisons"][0]
    assert row["speedup"] == 2 and not row["uncertain"]
    records[candidate["timing"]][1]["machine"]["devices"][0]["driver"] = "999"
    row = training.export(json.dumps(pins), None)["comparisons"][0]
    assert row["speedup"] is None and row["reason"] == "machine mismatch"


@pytest.mark.parametrize("bad", ["digest", "gradient", "phase", "clock", "draw", "missing", "numerics"])
def test_bad_evidence_cannot_yield_speedup(sources, bad):
    pins, records, reports, pair = sources
    chosen = pins["members"][pair["reference"]]
    report, _ = reports[chosen["validation"]]
    rec, out = records[chosen["timing"]]
    if bad == "digest":
        report["bundle"]["digest"] = "0" * 64
    elif bad == "gradient":
        del report["errors"]["qkv"]
    elif bad == "phase":
        out["members"][0]["built"]["phase"] = "backward"
    elif bad == "clock":
        out["clock"]["locked"] = True
    elif bad == "draw":
        rec["semantics"]["entries"][0]["cells"][0]["draw"] = "7" * 64
    elif bad == "missing":
        del chosen["validation"]
    else:
        report["errors"]["out"]["error_sq"] = 5.0
    row = training.export(json.dumps(pins), None)["comparisons"][0]
    assert row["speedup"] is None and row["reason"]
    assert row["candidate_ms"] == 6


def test_memory_survives_missing_timing_and_capture_failure(sources):
    pins, records, _, pair = sources
    chosen = pins["members"][pair["reference"]]
    rec, out = records[chosen.pop("timing")]
    (member,) = out.pop("members")
    chosen["memory"] = "20261201T000000Z-memory"
    records[chosen["memory"]] = rec, out
    rec["semantics"]["mode"] = "memory"
    out.update(rows=[member], protocol=forward.MEMORY_PROTOCOL, calls=5)
    member.update(
        protocol=forward.MEMORY_PROTOCOL,
        eager=[{"peak": {"allocated": 200}}] * 5,
        graph_status="failed",
        graph_error="capture error",
        peak_allocated_bytes=200,
    )
    table = training.export(json.dumps(pins), None)
    row = table["comparisons"][0]
    assert row["reference_peak_bytes"] == 200 and row["reference_ms"] is None and row["speedup"] is None
    assert table["members"][pair["reference"]]["memory"]["observation"]["graph_status"] == "failed"


def test_refused_singleton_preserves_its_own_evidence(sources):
    pins, _, reports, pair = sources
    chosen = pins["members"][pair["reference"]]
    del chosen["timing"]
    report, _ = reports[chosen["validation"]]
    report.update(passed=False, reason="OutOfMemoryError: CUDA out of memory")
    table = training.export(json.dumps(pins), None)
    member = table["members"][pair["reference"]]
    assert member["validation"]["failure"] == "runtime OOM"
    assert table["comparisons"][0]["candidate_ms"] == 6
    assert table["comparisons"][0]["speedup"] is None


@pytest.mark.parametrize("bad", [None, "pin", "files", "hash", "digest", "unreviewed"])
def test_reviewed_timing_harness_provenance(sources, bad):
    pins, records, reports, pair = sources
    chosen = pins["members"][pair["reference"]]
    _, out = records[chosen["timing"]]
    (timing,) = out["bundles"].values()
    base = reports[chosen["validation"]][0]["bundle"]
    file = "executor" if bad == "files" else "timing/session"
    path = f"external/fsla_devtools++environment+bench_env/fsla_devtools/{file}.py "
    timing["environment"] = base["environment"] = path + "1" * 64
    chosen["memory"] = "20261201T000000Z-memory"
    rec, memory = records[chosen["memory"]] = deepcopy(records[chosen["timing"]])
    rec["semantics"]["mode"] = "memory"
    (member,) = memory.pop("members")
    memory.update(rows=[member], protocol=forward.MEMORY_PROTOCOL, calls=5)
    member.update(protocol=forward.MEMORY_PROTOCOL, eager=[{"peak": {"allocated": 200}}] * 5,
                  graph_status="failed", graph_error="capture error", peak_allocated_bytes=200)
    timing["stamp"]["git_sha"] = "d" * 40
    timing["environment"] = path + "2" * 64
    if bad == "digest":
        timing["digest"] = "3" * 64
    if bad != "unreviewed":
        chosen["timing_harness"] = {
            "bench": ("e" if bad == "pin" else "d") * 40,
            "evidence_sha256": hashlib.sha256(base["environment"].encode()).hexdigest(),
            "timing_sha256": "0" * 64 if bad == "hash" else hashlib.sha256(timing["environment"].encode()).hexdigest(),
        }
    row = training.export(json.dumps(pins), None)["comparisons"][0]
    if bad:
        assert row["reason"] and row["speedup"] is None
    else:
        assert row["reference_peak_bytes"] == 200 and row["speedup"] == 2
