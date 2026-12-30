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


def _rows(tokens):
    return sorted({i for i in (0, 63, 64, 1023, 1024, tokens // 2, tokens - 1) if i < tokens})


def _linear_rows(subject, rows):
    """Evaluate selected causal sums directly in FP64, with at most 1024 key and value rows live."""
    layer, x = subject.layer, subject.x
    heads, width = subject.plan["heads"], subject.plan["d_k"]

    def project(inputs, projection):
        return (inputs @ projection.weight.double().T).unflatten(-1, (heads, -1)).transpose(1, 2)

    def elu1(t):
        return torch.where(t > 0, t + 1, torch.exp(t))

    query = elu1(project(x[:, rows].double(), layer.q_proj)) * width ** -0.5
    stop = torch.tensor(rows, device=x.device).view(-1, 1)
    numerator = query.new_zeros(*query.shape[:-1], subject.plan["d_v"])
    denominator = torch.zeros_like(query[..., :1])
    for start in range(0, x.shape[1], 1024):
        block = x[:, start:start + 1024].double()
        keys = elu1(project(block, layer.k_proj))
        scores = query @ keys.transpose(-1, -2)
        positions = torch.arange(start, start + block.shape[1], device=x.device)
        scores.masked_fill_(positions > stop, 0)
        numerator += scores @ project(block, layer.v_proj)
        denominator += scores.sum(-1, keepdim=True)
    vectors = (numerator / (denominator + 1e-10)).transpose(1, 2).flatten(2)
    return vectors @ layer.o_proj.weight.double().T


def _linear(spec, params, rows, checks):
    entry = linear.fla_linear(spec, params)
    if entry.built["scope"] != "layer" or entry.built["retained"] or entry.built["segment_count"] != 1:
        raise ValueError("size check requires single-call stateless FLA layer")
    reference = _linear_rows(entry.launch.__self__, rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = entry.launch()
    graph.replay()
    checks["output"] = errors(output[:, rows], reference)
    checks["last"] = errors(output[:, -1], reference[:, -1])
    return entry


@torch.no_grad()
def _check(requests, spec, params):
    checks = {}
    rows = _rows(spec.tokens)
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
            "rows": rows, "execution": "graph", **screen(checks)}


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
            cases[name] = _check(requests, spec, params)
            stream.synchronize()
    report = {"schema": "reference-size-checks/v1", "suite": args.suite,
              "bundle": {k: bundle[k] for k in ("digest", "environment")},
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cases": cases, "passed": all(case["status"] == "passed" for case in cases.values())}
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
