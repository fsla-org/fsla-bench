"""Offline study selection and locked held-out reporting. Nothing here imports a model."""

import json
import re
from fractions import Fraction
from pathlib import Path
from statistics import mean, pstdev

from fsla_devtools.results import artifacts
from fsla_devtools.results.store import FORMAT
from fsla_devtools.results.store import key as store_key

from .identity import complete, key


def checked(condition, window, counts):
    if (counts["length"], counts["pairs"], counts["window"]) != (condition["length"], condition["pairs"], window):
        raise ValueError("wrong condition")
    for side in ("all", "same", "cross"):
        a, n = counts[side]["correct"], counts[side]["total"]
        if type(a) is not int or type(n) is not int or not 0 <= a <= n:
            raise ValueError("invalid query counts")
    for field in ("correct", "total"):
        if counts["same"][field] + counts["cross"][field] != counts["all"][field]:
            raise ValueError("joint slices do not sum to overall counts")
    if counts["all"]["total"] != condition["examples"] * condition["pairs"]:
        raise ValueError("incomplete query coverage")
    return accuracy(counts["all"])


def accuracy(counts):
    return Fraction(counts["correct"], counts["total"]) if counts["total"] else None


def read_record(name, run, record, output):
    """An explicit immutable pair of files. An absent or failed pin is never replaced."""
    label = "@fsla_bench//train:" + name
    head = json.loads(Path(record).read_bytes())
    if (
        head["format"] != FORMAT
        or head["run"] != run
        or head["label"] != label
        or head["key"] != store_key(head["semantics"])
    ):
        raise ValueError("wrong record identity")
    if not head["ok"]:
        return {"status": "failed", "reason": head["error"], "attempt": run}
    if head["output"] != run + "/output.json" or output is None:
        raise ValueError("missing record output")
    row = json.loads(Path(output).read_bytes())
    if (
        row["schema"] != "training-result/v1"
        or row["attempt"] != run
        or head["semantics"]["result"] != key(row)
        or row["stage"] != name.split(".")[0]
    ):
        raise ValueError("record does not match pinned content")
    if row["status"] not in {"ok", "failed", "unsupported", "missing"}:
        raise ValueError("invalid observation status")
    if row["execution"].get("candidate"):
        native = row["execution"]["candidate"]
        if (
            native["stamp"] != head["provenance"]["checkouts"]["candidate"]
            or native["stamp"].get("diff_sha256")
            or not re.fullmatch("[0-9a-f]{40}", native["stamp"]["git_sha"])
            or not re.fullmatch("[0-9a-f]{64}", native["digest"])
        ):
            raise ValueError("invalid candidate identity")
    if row["stage"] == "fit" and row["status"] == "ok":
        remote = head["artifacts"]["weights.pt"]
        if not isinstance(remote["asset_id"], int) or remote != dict(row["artifact"], asset_id=remote["asset_id"]):
            raise ValueError("wrong release asset")
    stamp = head["provenance"]["checkouts"]["bench"]
    if stamp["diff_sha256"] or not re.fullmatch("[a-f0-9]{40}", stamp["git_sha"]):
        raise ValueError("uncommitted evidence")
    return dict(row, source={"target": name, "run": run, "revision": stamp["git_sha"], "digest": head["key"]})


def missing(reason):
    return {"status": "missing", "reason": reason}


def checkpoint(receipt, identity):
    if receipt.get("fit", identity) != identity:
        raise ValueError("wrong attempt for fit")
    if receipt["status"] != "ok":
        return receipt
    spec = receipt["spec"]
    a = receipt["artifact"]
    if (
        receipt["stage"] != "fit"
        or receipt["fit"] != identity
        or key(spec) != identity
        or not complete(spec["recipe"], receipt["step"], receipt["epochs"])
        or not re.fullmatch("[a-f0-9]{64}", a["sha256"])
        or a["url"] != artifacts.url(a["sha256"])
        or a["bytes"] <= 0
    ):
        raise ValueError("wrong fit or checkpoint")
    return {k: receipt[k] for k in ("fit", "step", "epochs", "artifact", "inventory", "attempt", "execution", "source")}


def check_observation(row, ref, stage, split, window, selection=None):
    if (
        row["fit"] != ref["fit"]
        or row["checkpoint"] != ref
        or row["stage"] != stage
        or row["split"] != split
        or row["window"] != window
        or row["selection"] != selection
        or row["observation"] != key([stage, ref["artifact"], row["execution"], split, window])
    ):
        raise ValueError("wrong checkpoint, selection or workload")


def select(study, records):
    """Choose a rate for a configuration using the full validation rectangle or abstain."""
    criteria = {k: study[k] for k in ("roster", "seeds", "rates", "validation", "selection", "window", "metric")}
    if study["selection"] != "mean-condition-seed-accuracy/lower-lr" or not study["validation"]:
        raise ValueError("unknown or empty selection")
    outcome = {"schema": "selection/v1", "criteria": key(criteria), "configs": {}}
    for config in sorted({s["config"] for s in study["roster"].values()}):
        cells = [(k, v) for k, v in study["roster"].items() if v["config"] == config]
        grid = {(s["lr"], s["seed"]): (k, s["run"]) for k, s in cells}
        if len(grid) != len(cells) or set(grid) != {(r, s) for r in study["rates"] for s in study["seeds"]}:
            raise ValueError("incomplete expected tuning roster")
        attempts = []
        scores = {}
        for rate in study["rates"]:
            values = []
            for seed in study["seeds"]:
                identity, run = grid[rate, seed]
                fit = records.get("fit." + run, missing("fit not pinned"))
                ref = checkpoint(fit, identity)
                if fit["status"] == "ok" and (fit["spec"]["recipe"]["lr"], fit["spec"]["recipe"]["seed"]) != (
                    rate,
                    seed,
                ):
                    raise ValueError("fit does not match tuning slot")
                for case, split in study["validation"].items():
                    target = "validate." + run + "." + case
                    row = records.get(target, missing("validation not pinned")) if fit["status"] == "ok" else fit
                    attempt = {
                        "target": target,
                        "status": row["status"],
                        "reason": row.get("reason"),
                        "run": row.get("attempt"),
                    }
                    attempts.append(attempt)
                    if row["status"] != "ok":
                        continue
                    check_observation(row, ref, "validate", split, study["window"])
                    value = checked(split, study["window"], row["counts"])
                    attempt.update(source=row["source"], counts=row["counts"])
                    values.append(value)
            if len(values) == len(study["seeds"]) * len(study["validation"]):
                scores[rate] = mean(values)
        result = {"status": "incomplete", "attempts": attempts}
        if len(scores) == len(study["rates"]):
            rate = min(scores, key=lambda r: (-scores[r], r))
            winners = {}
            for seed in study["seeds"]:
                identity, run = grid[rate, seed]
                winners[str(seed)] = checkpoint(records["fit." + run], identity)
            result.update(
                status="ok", rate=rate, scores={str(k): float(v) for k, v in scores.items()}, winners=winners
            )
        outcome["configs"][config] = result
    return outcome


def report(study, selection, records, name):
    if selection != select(study, records):
        raise ValueError("selection differs from pinned validation")
    groups = []
    for config, result in selection["configs"].items():
        for case, split in study["tests"].items():
            seeds = []
            for seed in study["seeds"]:
                target = f"evaluate.{name}.{config}.{seed}.{case}"
                row = records.get(target, missing("test not pinned"))
                if result["status"] != "ok":
                    row = missing("selection incomplete")
                if row["status"] == "ok":
                    ref = result["winners"][str(seed)]
                    check_observation(row, ref, "evaluate", split, study["window"], key(selection))
                    checked(split, study["window"], row["counts"])
                entry = {"seed": seed, "result": row}
                if result["status"] == "ok":
                    from .cost import joined

                    entry["cost"] = joined(
                        records,
                        f"{name}.{config}.{seed}.{case}",
                        result["winners"][str(seed)],
                        split,
                        study["window"],
                        key(selection),
                    )
                seeds.append(entry)
            stats = {}
            for side in ("all", "same", "cross"):
                scores = [accuracy(r["result"]["counts"][side]) for r in seeds if r["result"]["status"] == "ok"]
                if len(scores) == len(seeds) and None not in scores:
                    scores = list(map(float, scores))
                    stats[side] = {"mean": mean(scores), "population_sd": pstdev(scores)}
                else:
                    stats[side] = None
            groups.append({"config": config, "case": case, "seeds": seeds, "scores": stats})
    # Pair the same held-out condition and roster. No cost claim follows from a quality delta.
    lookup = {(g["config"], g["case"]): g["scores"] for g in groups}
    comparisons = []
    for case in study["tests"]:
        for left, right in study["comparisons"]:
            a, b = lookup[left, case], lookup[right, case]
            delta = {k: a[k]["mean"] - b[k]["mean"] if a[k] and b[k] else None for k in a}
            comparisons.append({
                "left": left,
                "right": right,
                "case": case,
                "accuracy_delta": delta,
                "reason": "incomplete test evidence" if delta["all"] is None else None,
            })
    return {
        "schema": "training-table/v1",
        "selection": selection,
        "study": key(study),
        "groups": groups,
        "comparisons": comparisons,
    }


def pinned_weights(learning, pins):
    """Resolve Bazel file dependencies using exactly the same validation decision as the report."""
    records = {name: read_record(name, **pin) for name, pin in pins.items()}
    fits = {row["fit"]: name for name, row in records.items() if row["status"] == "ok" and row["stage"] == "fit"}
    assets = {name: records[name]["artifact"] for name in fits.values()}
    selected = {}
    for study, spec in learning["studies"].items():
        for config, decision in select(spec, records)["configs"].items():
            if decision["status"] == "ok":
                for seed, winner in decision["winners"].items():
                    selected[f"{study}.{config}.{seed}"] = fits[winner["fit"]]
    return {"assets": assets, "selected": selected}
