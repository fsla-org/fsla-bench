"""Independent sampled FP64 checks on the actual reference entries, outside timing."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from fsla_devtools.cells import cell

from fsla_bench.measure import attention, forward, linear
from fsla_bench.measure.groups import LENGTHS, STANDARD
from fsla_bench.measure.tests.linear_reference import errors, screen
from fsla_bench.measure.tests.test_forward_attention import _validate

# Each selector names an existing comparison group and the prefix it should consume.
SUITES = {
    "splits": (("prefill-stateless-layer-h2048-t65536-n65536-fla-s8192", 0),
               ("prefill-stateless-layer-h2048-t65536-n1048576-fla-s512", 0)),
    "one_term_lengths": tuple((f"prefill-stateless-layer-h2048-t{tokens}-terms1", 0) for tokens in LENGTHS),
    "variations": (
        ("prefill-continued-layer-h2048-c128", 1048576),
        ("prefill-continued-layer-h2048-c256", 1048576),
        ("prefill-continued-layer-h2048-c1024", 1048576),
        ("prefill-continued-layer-h2048-c4096", 1048576),
        ("prefill-stateless-layer-h2048-t65536-d2", 0),
        ("prefill-stateless-layer-h2048-t65536-d3", 0),
        ("prefill-stateless-layer-h2048-t65536-b4", 0),
        ("prefill-stateless-layer-h2048-t65536-b16", 0),
        ("prefill-stateless-layer-h2048-t65536-terms2", 0),
        ("prefill-stateless-layer-h2048-t65536-terms8", 0),
    ),
    "centre": (
        ("prefill-stateless-layer-h2048-t65536", 0),
        ("prefill-retaining-layer-h2048-t65536", 0),
        ("prefill-stateless-layer-h2048-t65536-n256-fla", 0),
    ),
    "extremes": (
        ("prefill-stateless-layer-h2048-t1048576", 0),
        ("prefill-retaining-layer-h2048-t1048576", 0),
        ("prefill-stateless-layer-h2048-t65536-n4096-fla", 0),
        ("prefill-stateless-op-h2048-t65536-terms1", 0),
        ("prefill-stateless-layer-h2048-t65536-terms1", 0),
        ("prefill-stateless-op-h2048-t65536-terms16", 0),
        ("prefill-stateless-layer-h2048-t65536-terms16", 0),
        ("decode-populated-projected-h2048", 1048576),
        ("decode-populated-layer-h2048", 1048576),
    ),
}


def _members(suite):
    """Alternating and dense comparisons can share a single reference member."""
    requests = list(forward.requests())
    for name, prefix in SUITES[suite]:
        group = STANDARD[name]
        arms = group.flash_arms or group.linear_arms
        (arm, params), = [item for item in arms if item[1].get("context", 0) == prefix]
        spec = cell(group.cells[-1])
        owner = f"//measure:{arm.replace('@', '.')}.{spec.name}"
        matches = [r for r in requests if r["group"] == name and r["right"] == owner and r["context"] == prefix]
        if not matches:
            raise ValueError(f"no matching forward request for {name} and {owner}")
        yield name, matches, spec, params


def _rows(tokens, segment=0):
    edges = [0, 63, 64, 1023, 1024, tokens // 2, tokens - 1]
    if segment:
        last = (tokens - 1) // segment * segment
        edges.extend((segment - 1, segment, last - 1, last))
    return sorted({i for i in edges if 0 <= i < tokens})


def _linear_rows(subject, rows, *, token_tile=1024, feature_tile=2048):
    """Reproject in FP64. Scratch covers one head, one feature slab and one key block."""
    layer, x = subject.layer, subject.x
    heads, width, dv = (subject.plan[k] for k in ("heads", "d_k", "d_v"))

    def elu1(t):
        return torch.where(t > 0, t + 1, torch.exp(t))

    stop = torch.tensor(rows, device=x.device).view(-1, 1)
    selected = x[:, rows].double()
    result = torch.zeros_like(selected)
    for head in range(heads):
        values = slice(head * dv, (head + 1) * dv)
        value_weight = layer.v_proj.weight[values].double().T
        numerator = selected.new_zeros((*selected.shape[:2], dv))
        denominator = torch.zeros_like(numerator[..., :1])
        for start in range(0, max(rows) + 1, token_tile):
            block = x[:, start:start + token_tile].double()
            scores = selected.new_zeros((*selected.shape[:2], block.size(1)))
            for offset in range(0, width, feature_tile):
                features = slice(head * width + offset, head * width + min(width, offset + feature_tile))
                query = elu1(selected @ layer.q_proj.weight[features].double().T)
                keys = elu1(block @ layer.k_proj.weight[features].double().T)
                scores += query @ keys.transpose(-1, -2)
            positions = torch.arange(start, start + block.size(1), device=x.device)
            scores.mul_(width ** -0.5).masked_fill_(positions > stop, 0)
            numerator += scores @ (block @ value_weight)
            denominator += scores.sum(-1, keepdim=True)
        result += (numerator / (denominator + 1e-10)) @ layer.o_proj.weight[:, values].double().T
    return result


def _linear(spec, params, rows, checks):
    entry = linear.fla_linear(spec, params)
    if entry.built["scope"] != "layer" or entry.built["retained"]:
        raise ValueError("size check requires stateless FLA layer")
    reference = _linear_rows(entry.launch.__self__, rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = entry.launch()
    graph.replay()
    if not all(bool(t.isfinite().all()) for t in output.split(1024, dim=1)):
        raise ValueError("nonfinite FLA output")
    checks["output"] = errors(output[:, rows], reference)
    checks["last"] = errors(output[:, -1], reference[:, -1])
    return entry


@torch.no_grad()
def _check(requests, spec, params):
    checks = {}
    rows = _rows(spec.tokens, params.get("segment", 0))
    if requests[0]["family"] == "fa4":
        # The regular oracle also checks ready operands, cache writes and prefix preservation on replay.
        entry = attention.flash(spec, params, validate=partial(_validate, report=checks, rows=rows))
    else:
        entry = _linear(spec, params, rows, checks)
    if not all(forward._matches(req, "right", entry.built) for req in requests):
        raise ValueError("reference builder does not match the registered workload")
    if "output" not in checks or (entry.built["retained"] and not {"k", "v"} <= checks.keys()):
        raise ValueError("missing replay checks")
    return {"owner": requests[0]["right"], "family": requests[0]["family"], "built": entry.built,
            "rows": rows, "execution": "graph", "finite_whole_output": True,
            "reference": "FP64 reprojection" if params["scope"] != "op" else "ready operands", **screen(checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    cases = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, requests, spec, params in _members(args.suite):
            try:
                cases[name] = _check(requests, spec, params)
                stream.synchronize()
            except (ValueError, AssertionError, torch.cuda.OutOfMemoryError) as exc:
                cases[name] = {"status": "failed", "owner": requests[0]["right"],
                               "reason": f"{type(exc).__name__}: {exc}"}
            # Save each finished case even if a later asynchronous fault ends the process.
            args.json.write_text(json.dumps({"schema": "reference-size-checks/v1", "cases": cases,
                                             "passed": False}, sort_keys=True, allow_nan=False) + "\n")
    report = {"schema": "reference-size-checks/v1", "suite": args.suite,
              "bundle": {k: bundle[k] for k in ("digest", "environment")},
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cases": cases, "passed": all(case["status"] == "passed" for case in cases.values())}
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
