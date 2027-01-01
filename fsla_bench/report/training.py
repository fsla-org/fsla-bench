"""Pinned independent training members and a separate table of eligible comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

from fsla_devtools.cells import cell, central
from fsla_devtools.cells.streams import PROTOCOL, Stream

from fsla_bench.measure import forward
from fsla_bench.measure.groups import training_matrix
from fsla_bench.measure.training import plan_for
from fsla_bench.report.forward import _application_peak, _identity, _memory_peak


def manifest():
    members, pairs = training_matrix()
    for key, m in members.items():
        package = "@fsla//measure/tests" if m["method"] == "fsla" else "@fsla_bench//fsla_bench/measure/tests"
        m["validation"] = package + ":store_training." + key
    return {"schema": "training-manifest/v1", "members": members, "comparisons": pairs}


def _check_call(m, built):
    spec = cell(m["cell"])
    phase = m["phase"]
    expected = {
        "cell": spec.name,
        "scope": "layer",
        "subject": m["subject"],
        "phase": phase,
        "workload": "training",
        "tokens": spec.tokens,
        "hidden": 2048,
        "batch": 1,
        "dtype": "bf16",
        "heads": spec.H,
        "d_v": 64,
        "seed": spec.seed,
        "causal": True,
        "training_saves": True,
        "input_projection": True,
        "output_projection": True,
        "optimizer": False,
        "gradient_accumulation": False,
        "retained_graph": phase == "backward",
        "draw_protocol": PROTOCOL,
    }
    if m["method"] == "fsla":
        expected.update(
            terms=spec.group,
            gain=spec.gain,
            bias=True,
            widths=list(spec.routing.topology),
            dy_stream=None if phase == "forward" else "QUERY",
            dy_seed=None if phase == "forward" else Stream.QUERY.seed(spec.seed),
        )
        if (
            built.get("scan_order") not in ("ReadFirst", "WriteFirst")
            or built.get("forward_order") not in ("HeadFirst", "TokenFirst")
            or not built.get("head_blocks")
            or sum(built.get("segments", [])) != spec.tokens
        ):
            raise ValueError("missing training execution plan")
        names = {"route_W", "route_bias", "gain_bias", "v_proj.weight", "o_proj.weight"}
        streams = [Stream.HIDDEN, Stream.ROUTER, Stream.VALUE_WEIGHT, Stream.OUTPUT_WEIGHT]
        if phase != "forward":
            streams.append(Stream.QUERY)
        expected["streams"] = {s.name: s.seed(spec.seed) for s in streams}
        if set(built.get("parameters", {})) != names:
            raise ValueError("missing candidate parameters")
    else:
        expected.update(plan_for(spec, m["params"]))
        names = {"qkv", "out"} if m["method"] == "fa4" else {k + "_proj.weight" for k in "qkvo"}
        channels = spec.H * spec.dv
        if m["method"] == "fa4":
            shapes = {"qkv": [2048, channels + 8 * spec.dv], "out": [2048, channels]}
        else:
            shapes = {
                "q_proj.weight": [4 * m["params"]["dk"], 2048],
                "k_proj.weight": [4 * m["params"]["dk"], 2048],
                "v_proj.weight": [channels, 2048],
                "o_proj.weight": [2048, channels],
            }
        expected["parameters"] = {
            k: {"shape": s, "elements": math.prod(s), "dtype": "torch.bfloat16"} for k, s in shapes.items()
        }
    for name, param in built.get("parameters", {}).items():
        dtype = "torch.float32" if name.endswith("_bias") else "torch.bfloat16"
        if param["dtype"] != dtype or not param["shape"] or param["elements"] != math.prod(param["shape"]):
            raise ValueError("training parameter mismatch")
    targets = built.get("gradient_targets", [])
    if len(targets) != len(names) + 1 or set(targets) != names | {"hidden_states"}:
        raise ValueError("gradient target mismatch")
    if any(k not in built or built[k] != v for k, v in expected.items()):
        raise ValueError("training workload or phase mismatch")


def failure(reason):
    message = reason.lower()
    for part, category in (
        ("capacity_lower_bound", "capacity lower bound"),
        ("outofmemory", "runtime OOM"),
        ("out of memory", "runtime OOM"),
        ("kernelnotbuilt", "unsupported derivative"),
        ("unsupported_derivative", "unsupported derivative"),
        ("notimplementederror", "unsupported derivative"),
        ("capture", "capture failure"),
        ("numerical", "numerical failure"),
        ("nonfinite", "numerical failure"),
    ):
        if part in message:
            return category
    return "execution failure"


def _source(repo, pins, m, kind, run):
    record, out = forward.load_session(repo, pins["results_commit"], m[kind], run)
    memory = kind == "memory"
    (entry,) = record["semantics"]["entries"]
    (member,) = out["rows" if memory else "members"]
    owner = m["owner"]
    (decl,) = entry["cells"]
    draw = decl["draw"]
    if (
        memory != (record["semantics"].get("mode") == "memory")
        or entry["owner"] != owner
        or set(out["bundles"]) != {owner}
        or member["owner"] != owner
        or entry.get("kind") != "timed"
        or entry["executor"] != m["executor"]
        or member["executor"] != m["executor"]
        or entry["params"] != m["params"]
        or member["cell"] != m["cell"]
        or not re.fullmatch("[0-9a-f]{64}", draw)
        or decl != dict(central().cell(m["cell"]), draw=draw)
    ):
        raise ValueError("wrong training entry, owner or draw")
    bundle = out["bundles"][owner]
    identity = _identity(owner, bundle, pins)
    devices = out["machine"]["devices"]
    if (
        len(devices) != 1
        or "B200" not in devices[0]["name"]
        or not devices[0].get("driver")
        or not devices[0].get("compute_cap")
    ):
        raise ValueError("unknown training device")
    src = {
        "run": run,
        "target": m[kind],
        "machine": out["machine"],
        "box": out.get("box"),
        "bundle": identity,
        "draw": draw,
        "protocol": out["protocol"],
        "status": member["status"],
        "built": member.get("built"),
    }
    if member.get("built"):
        _check_call(m, member["built"])
    if member["status"] != "ok":
        reason = member.get("error") or member["status"]
        return dict(src, reason=reason, failure=failure(reason)), bundle
    if not member.get("built"):
        raise ValueError("missing actual workload")
    if memory:
        if (
            member.get("protocol") != forward.MEMORY_PROTOCOL
            or out["calls"] != 5
            or member.get("run", run) != run
            or member.get("graph_status") not in ("ok", "failed")
        ):
            raise ValueError("incompatible allocator protocol")
        peak = _memory_peak(member, out["calls"])
        if member["graph_status"] == "ok":
            if len(member["replay"]) != 5:
                raise ValueError("incomplete replay memory observations")
            src["replay_peak_bytes"] = max(s["peak"]["allocated"] for s in member["replay"])
        return dict(src, peak_bytes=peak, observation=member, **_application_peak(member, peak)), bundle
    if not forward._standard(record, out) or any(s["member"] != member["id"] for s in out["samples"]):
        raise ValueError("incompatible independent sampling")
    src.update(clock=out["clock"], timer=record["semantics"]["timer"], sampling=out["sampling"], id=member["id"])
    return forward._independent(src, member, out), bundle


def _validate(repo, pins, m, run, bundle, built):
    report, revision = forward._record(repo, pins["results_commit"], m["validation"], run)
    if (
        report.get("schema") != "training-check/v1"
        or (report.get("subject"), report.get("cell")) != (m["subject"], m["cell"])
        or revision != pins["candidate" if m["method"] == "fsla" else "bench"]
        or "B200" not in report["device"]
        or (bundle and any(report["bundle"][k] != bundle[k] for k in ("digest", "environment")))
    ):
        raise ValueError("validation implementation mismatch")
    if not report.get("passed"):
        return {"status": "failed", "run": run, "reason": report.get("reason", "numerical failure"), "report": report}
    if not built or not bundle:
        return {"status": "unmatched", "run": run, "reason": "no measured workload", "report": report}
    if report["built"] != built or report.get("replay") is not True or report.get("finite_full") is not True:
        raise ValueError("validation workload or replay mismatch")
    slots = {"output"}
    if m["phase"] != "forward":
        slots.update(built["gradient_targets"])
    if set(report["errors"]) != slots:
        raise ValueError("incomplete gradient evidence")
    n = m["tokens"]
    if report["rows"] != [0, 63, 64, n // 2, n - 1]:
        raise ValueError("wrong selected rows")
    checks = list(report["errors"].values())
    if m["method"] == "fsla":
        if report["coverage"] != "compact stored-operand sequence":
            raise ValueError("unknown FSLA coverage")
    else:
        if report["restricted"] is not True or report["relative_l2"] != 0.04 or set(report["replay_errors"]) != slots:
            raise ValueError("wrong reference coverage")
        checks.extend(report["replay_errors"].values())
    for error in checks:
        if error["passed"] is not True:
            raise ValueError("inconsistent numerical result")
        if m["method"] != "fsla":
            actual, scale = error["error_sq"], error["reference_sq"]
            if not (0 <= scale < math.inf and 0 <= actual <= report["relative_l2"] ** 2 * scale):
                raise ValueError("numerical screen failed")
    return {"status": "passed", "run": run, "report": report}


def _reviewed_harness(timing, evidence, review):
    """Verify an explicitly reviewed pair of environments, including every non-timer input."""
    if timing["digest"] != evidence["digest"]:
        return False
    before, after = evidence["environment"], timing["environment"]
    if any(hashlib.sha256(data.encode()).hexdigest() != review[key]
           for data, key in ((before, "evidence_sha256"), (after, "timing_sha256"))):
        return False
    prefix = "external/fsla_devtools++environment+bench_env/fsla_devtools/timing/"
    allowed = {prefix + name + ".py" for name in ("entry_worker", "session", "stopwatch")}
    old, new = before.splitlines(), after.splitlines()
    if len(old) != len(new) or old == new:
        return False
    for a, b in zip(old, new, strict=True):
        if a == b:
            continue
        path, _, digest = a.partition(" ")
        other, _, replacement = b.partition(" ")
        if path not in allowed or path != other or not all(re.fullmatch("[0-9a-f]{64}", d) for d in (digest, replacement)):
            return False
    return True


def _member(repo, pins, m, chosen):
    if set(chosen) - {"timing", "memory", "validation", "reason", "timing_harness"}:
        raise ValueError("unexpected source fields")
    if "reason" in chosen and (not isinstance(chosen["reason"], str) or not chosen["reason"].strip()):
        raise ValueError("missing source requires a nonempty reason")
    result = {"owner": m["owner"], "reason": chosen.get("reason", "unmeasured")}
    review = chosen.get("timing_harness")
    if "timing_harness" in chosen and (
        m["method"] == "fsla" or not {"timing", "memory", "validation"} <= chosen.keys()
        or not isinstance(review, dict) or set(review) != {"bench", "evidence_sha256", "timing_sha256"}
        or not isinstance(review["bench"], str) or not re.fullmatch("[0-9a-f]{40}", review["bench"])
    ):
        raise ValueError("expected a pinned reference timing harness and all three runs")
    bundle = built = None
    for kind in ("timing", "memory"):
        if kind not in chosen:
            continue
        try:
            source_pins = dict(pins, bench=review["bench"]) if review and kind == "timing" else pins
            src, source_bundle = _source(repo, source_pins, m, kind, chosen[kind])
            if "timing" in result and result["timing"].get("bundle"):
                previous = result["timing"]
                same = _reviewed_harness(bundle, source_bundle, review) if review else src["bundle"] == previous["bundle"]
                if not same or any(src[k] != previous[k] for k in ("draw", "machine")) or (
                    built and src["built"] and src["built"] != built
                ):
                    raise ValueError("memory source differs from timing")
            bundle, built = source_bundle, src["built"] or built
        except (ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
            src = {"status": "invalid", "run": chosen[kind], "reason": str(exc)}
        result[kind] = src
    check = {"status": "missing"}
    if review and result["memory"]["status"] != "ok":
        result["reason"] = "unverified timing harness transition"
        result["validation"] = check
        return result
    if "validation" in chosen:
        try:
            check = _validate(repo, pins, m, chosen["validation"], bundle, built)
        except (ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
            check = {"status": "invalid", "run": chosen["validation"], "reason": str(exc)}
    if check["status"] == "failed":
        check["failure"] = failure(check["reason"])
        if result["reason"] == "unmeasured":
            result["reason"] = check["reason"]
    result["validation"] = check
    timing = result.get("timing")
    if timing:
        result["reason"] = (
            timing.get("reason", timing["status"])
            if timing["status"] != "ok"
            else None
            if check["status"] == "passed"
            else check.get("reason", "missing numerical evidence")
        )
    return result


def _compare(pair, members):
    a, b = (members[key] for key in (pair["candidate"], pair["reference"]))
    row = dict(
        pair,
        speedup=None,
        reason=a["reason"] or b["reason"],
        candidate_output_channels=256,
        reference_output_channels=64 * pair["terms"] * 4 if pair["sweep"] == "length" else 256,
    )
    for side, member in (("candidate", a), ("reference", b)):
        row[side + "_ms"] = member.get("timing", {}).get("gpu_ms")
        row[side + "_peak_bytes"] = member.get("memory", {}).get("peak_bytes")
        row[side + "_application_peak_allocated_bytes"] = member.get("memory", {}).get("application_peak_allocated_bytes")
    if row["reason"] is not None:
        return row
    left, right = a["timing"], b["timing"]
    for field in ("machine", "draw", "protocol", "timer", "sampling"):
        if left[field] != right[field]:
            return dict(row, reason=field + " mismatch")
    x, y = left["gpu_ms"], right["gpu_ms"]
    overlap = max(min(left["processes"]), min(right["processes"])) <= min(max(left["processes"]), max(right["processes"]))
    within = abs(x - y) <= max(left["spread_ms"], right["spread_ms"])
    return dict(
        row,
        speedup=y / x,
        within_process_spread=within,
        worker_overlap=overlap,
        uncertain=within or overlap or left["sampling_limited"] or right["sampling_limited"],
    )


def export(selection, repository):
    spec = json.loads(selection, object_pairs_hook=forward.unique_fields)
    if (
        set(spec) != {"schema", "results_commit", "bench", "candidate", "members"}
        or spec["schema"] != "training-selection/v1"
        or not all(re.fullmatch("[0-9a-f]{40}", spec[k]) for k in ("results_commit", "bench", "candidate"))
    ):
        raise ValueError("expected training-selection/v1 with full commit IDs")
    roster = manifest()
    if not isinstance(spec["members"], dict) or spec["members"].keys() - roster["members"].keys():
        raise ValueError("unknown training selection")
    members = {k: _member(repository, spec, m, spec["members"].get(k, {})) for k, m in roster["members"].items()}
    rows = [_compare(p, members) for p in roster["comparisons"]]
    return {"schema": "training-table/v1", "selection": spec, "members": members, "comparisons": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.selection) != bool(args.results):
        parser.error("supply both --selection and --results for an export")
    result = export(args.selection.read_bytes(), args.results) if args.selection else manifest()
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
