"""Independent layer equations, exact causal prefixes for selected outputs, and graph checks."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from fsla_devtools.cells import cell

from fsla_bench.measure import training
from fsla_bench.measure.groups import training_matrix
from fsla_bench.measure.tests.layer_reference import equations

# Component-wise BF16 diagnostic screen, specified before either device run.
RELATIVE_L2 = 0.04


def rows_for(tokens):
    return list(range(tokens)) if tokens <= 256 else sorted({0, 63, 64, tokens // 2, tokens - 1})


def compare(actual, expected):
    if actual.shape != expected.shape:
        raise AssertionError("reference shape mismatch")
    delta = total = 0.0
    for a, e in zip(actual.detach().reshape(-1).split(2**22), expected.detach().reshape(-1).split(2**22), strict=True):
        delta += (a.double() - e).square().sum().item()
        total += e.square().sum().item()
    if not (0 <= delta < float("inf") and 0 <= total < float("inf")):
        raise AssertionError("nonfinite reference or result")
    return {"error_sq": delta, "reference_sq": total, "passed": delta <= RELATIVE_L2**2 * total}


def check_equations(call):
    rows = rows_for(call.x.shape[1])
    if call.dy is not None and len(rows) != call.x.shape[1]:
        # Restrict the output cotangent only. Every contributing input remains active.
        values = call.dy[:, rows].clone()
        call.dy.zero_()
        call.dy[:, rows] = values
    # Compare both execution paths directly to the same reference. Native parallel
    # reductions can reorder the last few rounding operations across invocations.
    # Release graph objects from prior cases before capture starts.
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = _outputs(call, call.launch())
    graph.replay()
    eager = _outputs(call, call.launch())
    x = call.x.detach().double().requires_grad_()
    w = {k: t.detach().double().requires_grad_() for k, t in call.weights.items()}
    ref = equations(call.plan, x, w, rows)
    expected = {"output": ref}
    if call.dy is not None:
        want = torch.autograd.grad(ref, (x, *w.values()), call.dy[:, rows].double())
        expected.update(zip(call.targets(), want, strict=True))

    def judge(result):
        values = (result[0][:, rows], *result[1:])
        return {key: compare(t, expected[key]) for key, t in zip(expected, values, strict=True)}

    return judge(eager), judge(captured)


def _outputs(call, result):
    if call.dy is None:
        return (result,)
    return (call.saved, *result) if call.saved is not None else result


def replay(call):
    """Replay twice with the original full cotangent and then changed data. Restore the ordinary fixture."""
    for _ in range(3):
        call.launch()
    # Release graph objects from prior cases before capture starts.
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = _outputs(call, call.launch())
    changed = ([call.x] if call.saved is None else []) + ([] if call.dy is None else [call.dy])
    repeatability = []
    for change in (False, True):
        if change:
            with torch.no_grad():
                for t in changed:
                    t.neg_()
        graph.replay()
        eager = _outputs(call, call.launch())

        def compare_replay(outputs, source, changed):
            for i, (actual, expected) in enumerate(zip(captured, outputs, strict=True)):
                a = actual.detach().reshape(-1)
                b = expected.detach().reshape(-1)
                for part, (u, v) in enumerate(zip(a.split(2**22), b.split(2**22), strict=True)):
                    if not torch.isfinite(u).all() or not torch.isfinite(v).all():
                        raise AssertionError("nonfinite replay")
                    try:
                        torch.testing.assert_close(u, v)
                    except AssertionError as exc:
                        if call.plan["method"] != "fa4" or i == 0:
                            raise
                        repeatability.append({
                            "source": source,
                            "slot": i,
                            "part": part,
                            "changed": changed,
                            "detail": str(exc),
                        })
                        # Keep the pointwise diagnostic, and require the same independent screen
                        # on the full draw as on each restricted FP64 derivative.
                        if not compare(u, v.double())["passed"]:
                            raise

        compare_replay(eager, "eager", change)
        if call.saved is not None:
            fresh = call.forward()
            grads = torch.autograd.grad(fresh, tuple(call.targets().values()), call.dy)
            compare_replay((fresh, *grads), "fresh", change)
            del fresh, grads
        del eager
    with torch.no_grad():
        for t in changed:
            t.neg_()
    if any(t.grad is not None for t in call.targets().values()):
        raise AssertionError("training benchmark accumulated gradients")
    return repeatability


def validate(spec, params):
    entry = training.timed(spec, params)
    call = entry.launch.__self__
    differences = replay(call)
    checks, captured = check_equations(call)
    return {
        "built": entry.built,
        "rows": rows_for(spec.tokens),
        "finite_full": True,
        "replay": True,
        "restricted": spec.tokens > 256,
        "errors": checks,
        "replay_errors": captured,
        "differences": differences,
        "passed": all(v["passed"] for slots in (checks, captured) for v in slots.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member")
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    member = training_matrix()[0][args.member]
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    report = {
        "schema": "training-check/v1",
        "subject": member["subject"],
        "cell": member["cell"],
        "relative_l2": RELATIVE_L2,
        "bundle": {k: bundle[k] for k in ("digest", "environment")},
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            report.update(validate(cell(member["cell"]), member["params"]))
        except (ValueError, RuntimeError, AssertionError, NotImplementedError) as exc:
            report.update(passed=False, reason=f"{type(exc).__name__}: {exc}")
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
