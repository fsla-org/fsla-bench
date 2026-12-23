"""An independent FP64 recurrence for small FLA cases and long, narrow prompts."""
from __future__ import annotations

import math

import torch


def recurrence(q, k, v, state=None, *, normalize=True):
    """Widen stored operands before arithmetic. Keep at most 128 timesteps of outer products live."""
    b, _, h, n = q.shape
    if state is None:
        s = q.new_zeros((b, h, n, v.shape[-1]), dtype=torch.float64)
        z = q.new_zeros((b, 1, h, n), dtype=torch.float64)
    else:
        s, z = (t.double() for t in state)
    parts = []
    for start in range(0, q.shape[1], 128):
        q_, k_, v_ = (t[:, start:start + 128].double() for t in (q, k, v))
        query = q_ / math.sqrt(n)
        nums = s[:, None] + (k_.unsqueeze(-1) * v_.unsqueeze(-2)).cumsum(1)
        sums = z + k_.cumsum(1)
        y = (query.unsqueeze(-1) * nums).sum(-2)
        if normalize:
            y /= (query * sums).sum(-1, keepdim=True) + 1e-10
        parts.append(y)
        s, z = nums[:, -1].clone(), sums[:, -1:].clone()
    return torch.cat(parts, dim=1), (s, z)


def reference(subject, state=None, *, stop=None):
    """Use the timed boundary's inputs. Recompute even the features for projected and full calls."""
    p = subject.plan
    if p["scope"] == "op":
        return recurrence(*(t[:, :stop] for t in subject.qkv), state)
    layer = subject.layer
    weights = ((layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight)
               if layer is not None else subject.weights)
    x = subject.x[:, :stop].double()
    q, k, v = ((x @ w.double().T).reshape(*x.shape[:2], p["heads"], -1) for w in weights)

    def elu1(t):
        return torch.where(t > 0, t + 1, torch.exp(t))

    y, final = recurrence(elu1(q), elu1(k), v, state)
    y = y.flatten(2)
    return (y @ layer.o_proj.weight.double().T if layer is not None else y), final


# A provisional BF16 screen. Each component must pass independently, including at the end of a long chain.
RELATIVE_L2 = 0.01


def errors(got, expected):
    assert got.shape == expected.shape and expected.dtype == torch.float64
    actual = got.double()
    nonfinite = int((~torch.isfinite(actual) | ~torch.isfinite(expected)).sum())
    if nonfinite:
        return {"passed": False, "nonfinite": nonfinite, "max_abs": None, "error_sq": None, "reference_sq": None}
    delta = actual - expected
    error_sq, reference_sq = delta.square().sum().item(), expected.square().sum().item()
    passed = error_sq <= RELATIVE_L2 ** 2 * reference_sq if reference_sq else not delta.count_nonzero().item()
    return {"passed": passed, "nonfinite": 0, "max_abs": delta.abs().max().item(), "error_sq": error_sq,
            "reference_sq": reference_sq}


def check_output(y, state, expected, *, late=False):
    ref_y, ref_state = expected
    checks = {"output": errors(y, ref_y)}
    if late:
        checks["late"] = errors(y[:, -64:], ref_y[:, -64:])
    if state is not None:
        checks["numerator"] = errors(state[0], ref_state[0])
        checks["running_keys"] = errors(state[1], ref_state[1])
    return checks


def screen(checks):
    passed = bool(checks) and all(c["passed"] for c in checks.values())
    return {"status": "passed" if passed else "failed", "reason": None if passed else "numerical_failure",
            "rule": {"relative_l2": RELATIVE_L2, "zero_norm": "exact"}, "errors": checks}
