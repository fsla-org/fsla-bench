"""Host actions. Only the store step writes evidence. Import by digest never schedules a fit."""

import json
import shutil
import sys
from pathlib import Path

from fsla_devtools.results import artifacts, store_step

from .evidence import checkpoint, missing, read_record, report, select
from .identity import canonical, key


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(source, out, target, status):
    row = read(source / "record.json")
    stamp = dict(
        line.split(" ", 1)
        for line in status.read_text().splitlines()
        if line.startswith("STABLE_GIT_") and " " in line
    )
    checkout = {"git_sha": stamp["STABLE_GIT_COMMIT"], "diff_sha256": stamp.get("STABLE_GIT_DIFF_SHA256") or None}
    checkouts = {"bench": checkout}
    if row["execution"].get("candidate"):
        checkouts["candidate"] = row["execution"]["candidate"]["stamp"]
    out.mkdir(exist_ok=True)
    files = {}
    if row["stage"] == "fit" and "artifact" in row:
        shutil.copyfile(source / "weights.pt", out / "weights.pt")
        files["weights.pt"] = row["artifact"]
    shutil.copyfile(source / "record.json", out / "result.json")
    store_step.write_sample(
        out,
        label="@fsla_bench//train:" + target,
        run=row["attempt"],
        output="result.json",
        semantics={"fit": row["fit"], "stage": row["stage"], "result": key(row)},
        provenance={"checkouts": checkouts},
        artifacts=files,
    )


def fetch(ref, weights, out):
    out.mkdir(exist_ok=True)
    if ref["status"] == "ok":
        path = artifacts.verify(Path(weights), ref["checkpoint"]["artifact"])
        shutil.copyfile(path, out / "weights.pt")
    (out / "record.json").write_text(canonical(ref))


def dispatch(action, out):
    stage = action["stage"]
    if stage == "sample":
        publish(Path(action["source"]), out, action["target"], Path(action["stamp"]))
        return
    records = {}
    for target, pin in action.get("pins", {}).items():
        if target.startswith(("learned_memory.", "learned_session.")):
            from .cost import session

            records[target] = session(target, **pin)
        else:
            records[target] = read_record(target, **pin)
    if stage == "replay_checkpoint":
        fetch(read(action["selected"]), action["weights"], out)
        return
    if stage == "workload":
        ref = records.get(action["target"])
        selected = read(action["selected"])
        if not ref or ref["status"] != "ok" or ref["selection"] != key(selected):
            raise ValueError("missing or stale routing observation")
        winner = selected["configs"][action["config"]]["winners"][str(action["seed"])]
        from .evidence import check_observation

        check_observation(ref, winner, "routing", action["split"], action["window"], key(selected))
        if ref["validation"]["status"] != "passed":
            raise ValueError("routing observation failed numerical validation")
        ref["model"] = action["options"][winner["fit"]]["model"]
        out.write_text(canonical(ref))
        return
    if stage == "validation_input":
        row = records.get(action["target"], missing("fit not pinned"))
        if row["status"] != "ok":
            raise ValueError(row.get("reason", "fit unavailable"))
        fetch({"status": "ok", "checkpoint": checkpoint(row, action["identity"])}, action["weights"], out)
        return
    if stage == "test_input":
        selection = read(action["selected"])
        result = selection["configs"][action["config"]]
        if result["status"] != "ok":
            raise ValueError("selection incomplete")
        chosen = result["winners"][str(action["seed"])]
        fetch({"status": "ok", "checkpoint": chosen, "selection": key(selection)}, action["weights"], out)
        return
    if stage == "select":
        result = select(action["study"], records)
    elif stage == "report":
        result = report(action["study"], read(action["selected"]), records, action["name"])
        result["pins"] = {k: p["run"] for k, p in action["pins"].items()}
    else:
        raise ValueError(stage)
    out.write_text(canonical(result) + "\n")


if __name__ == "__main__":
    dispatch(read(sys.argv[1]), Path(sys.argv[2]))
