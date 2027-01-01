"""Read pinned learned-layer cost observations with the benchmark's sampling and memory checks."""

import json
from pathlib import Path

from fsla_bench.measure import forward
from fsla_bench.report.forward import _application_peak, _memory_peak

from .evidence import check_observation, missing


def session(name, run, record, output):
    head = json.loads(Path(record).read_bytes())
    if head["run"] != run or head["label"] != "@fsla_bench//train:" + name:
        raise ValueError("different learned cost pin")
    if not head["ok"]:
        return {"status": "failed", "reason": head["error"], "run": run}
    envelope, out = forward._session(head, lambda _: json.loads(Path(output).read_bytes()))
    memory = name.startswith("learned_memory.")
    case = name.split(".", 1)[1]
    owner = "//train:learned." + case
    (entry,) = envelope["semantics"]["entries"]
    (member,) = out["rows" if memory else "members"]
    (declared,) = entry["cells"]
    if (
        entry["owner"] != owner
        or member["owner"] != owner
        or declared["name"] != case
        or member["cell"] != case
        or declared["params"]["case"] != "routing." + case
        or entry["executor"] != "fsla_bench.train.learned:timed"
        or member["executor"] != entry["executor"]
        or entry["kind"] != "timed"
        or set(out["bundles"]) != {owner}
    ):
        raise ValueError("wrong learned timing member")
    row = {
        "run": run,
        "session": out["session"],
        "machine": out["machine"],
        "bundle": out["bundles"][owner],
        "built": member.get("built"),
        "draw": declared["draw"],
        "observation": entry["params"]["run"],
        "status": member["status"],
    }
    if row["status"] != "ok":
        return dict(row, reason=member.get("error") or row["status"])
    if memory:
        if (
            member["protocol"] != forward.MEMORY_PROTOCOL
            or out["calls"] != 5
            or member.get("run", run) != run
            or member["graph_status"] not in ("ok", "failed")
        ):
            raise ValueError("invalid learned memory protocol")
        peak = _memory_peak(member, out["calls"])
        return dict(row, peak_allocated_bytes=peak, graph_status=member["graph_status"], **_application_peak(member, peak))
    if not forward._standard(head, out) or any(s["member"] != member["id"] for s in out["samples"]):
        raise ValueError("invalid independent timing")
    return forward._independent(dict(row, id=member["id"]), member, out)


def joined(records, case, winner, split, window, frozen):
    route = records.get("routing." + case, missing("routing not pinned"))
    timing = records.get("learned_session." + case, missing("timing not pinned"))
    memory = records.get("learned_memory." + case, missing("memory not pinned"))
    if route["status"] == "ok":
        check_observation(route, winner, "routing", split, window, frozen)
    for obs in (timing, memory):
        if obs["status"] != "ok":
            continue
        built = obs["built"]
        if (
            route["status"] != "ok"
            or route["validation"]["status"] != "passed"
            or obs["observation"] != route["attempt"]
            or built["source"] != route["source"]
            or built["method"] != route["workload"]["mixer"]
            or built["method"]["implementation"] != winner["inventory"]["implementation"]
            or built["plan"] != route["plan"]
            or built["selection"] != frozen
            or built["workload"] != route["workload"]
            or built["checkpoint"] != winner["artifact"]
            or built["validation"] != route["validation"]
            or built["boundary"] != "isolated layer"
        ):
            raise ValueError("unmatched learned operands or numerical evidence")
    if timing["status"] == memory["status"] == "ok" and any(
        timing[k] != memory[k] for k in ("machine", "bundle", "draw", "built")
    ):
        raise ValueError("incompatible learned timing and memory")
    return {"routing": route, "timing": timing, "memory": memory}
