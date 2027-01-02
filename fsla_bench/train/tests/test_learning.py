"""Exercise fit, interruption and independent held-out scoring with the CPU reference."""

import copy
from pathlib import Path

import pytest
import torch

from fsla_bench.train import loop
from fsla_bench.train.dataset import generate
from fsla_bench.train.model import Backbone
from fsla_bench.train.mqar import Task
from fsla_bench.train.studies import Split, matrix

mqar = Task(generate)


def small():
    m = matrix()
    s = m["studies"]["smoke"]
    spec = m["runs"][next(iter(s["roster"].values()))["run"]]
    loop.seed_all(spec["recipe"]["seed"], torch.device("cpu"))
    return spec, s, Backbone(spec["model"], spec["train"]["vocab"])


def test_fit(tmp_path):
    spec, study, model = small()
    device = torch.device("cpu")
    original = copy.deepcopy(model)
    end = spec["recipe"]["updates"]
    initial_rng = torch.get_rng_state()
    state = loop.fit(model, mqar, spec, device, 0, end)
    assert not torch.equal(model.mixer.qkv.weight, original.mixer.qkv.weight)
    assert state["history"][-1]["loss"] < state["history"][0]["loss"]
    torch.set_rng_state(initial_rng)
    first = loop.fit(original, mqar, spec, device, 0, 3)
    torch.save(first, tmp_path / "state")
    resumed = small()[-1]
    previous = torch.load(tmp_path / "state", weights_only=True)
    for (name, param), master in zip(original.named_parameters(), previous["masters"], strict=True):
        assert master.dtype == torch.float32
        shared = master.untyped_storage().data_ptr() == previous["model"][name].untyped_storage().data_ptr()
        assert shared == (param.dtype == torch.float32)
    result = loop.fit(resumed, mqar, spec, device, 3, end, previous)
    assert result["history"] == state["history"]
    for x, y in zip(model.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(x, y)
    assert mqar.score(resumed, study["tests"]["standard"], device)["all"]["total"] == 8
    with pytest.raises(ValueError, match="predecessor"):
        loop.fit(resumed, mqar, spec, device, 2, end, previous)


def test_other_task():
    class Regression:
        @staticmethod
        def data(_):
            x = torch.arange(4.0).view(-1, 1)
            return x, x + 1

        @staticmethod
        def supervision(x, y):
            return (x,), y

        loss = staticmethod(torch.nn.functional.mse_loss)

    spec, _, _ = small()
    spec["train"] = {"segments": [{"examples": 4, "batch": 2}]}
    spec["model"] = "scalar regression"
    end = loop.fit(torch.nn.Linear(1, 1), Regression, spec, torch.device("cpu"), 0, 2)
    assert end["history"][-1]["labels"] == 2


def test_label_projection_and_causality():
    spec, _, layer = small()
    layer.eval()
    inputs, labels = mqar.data(spec["train"]["segments"][0])
    mask = labels != -100
    full = layer(inputs)
    loss = mqar.loss(full.flatten(0, 1), labels.flatten())
    gradients = torch.autograd.grad(loss, tuple(layer.parameters()))
    selected = mqar.loss(layer(inputs, mask), labels[mask])
    torch.testing.assert_close(loss, selected)
    for a, b in zip(gradients, torch.autograd.grad(selected, tuple(layer.parameters())), strict=True):
        torch.testing.assert_close(a, b)
    inputs[:, 8:] = 0
    torch.testing.assert_close(layer(inputs)[:, :8], full[:, :8])


def test_designated_queries_only():
    # Repeated filler keys outside the labels must contribute nothing.
    x = torch.tensor([[1, 6, 2, 7, 1, 2, 1, 2], [2, 7, 1, 6, 2, 1, 1, 2]])
    y = torch.tensor([[-100, -100, -100, -100, 6, -100, -100, 7],
                      [-100, -100, -100, -100, 7, -100, 6, -100]])

    class Predict(torch.nn.Module):
        def forward(self, inputs, mask):
            return torch.nn.functional.one_hot(inputs[mask] + 5, 8).float()

    task = Task(lambda _: (x, y))
    split = {"length": 8, "pairs": 2, "batch": 1, "examples": 2, "vocab": 8}
    assert task.score(Predict(), split, "cpu")["all"] == {"correct": 4, "total": 4}
    y[0, 4] = 5
    assert task.score(Predict(), split, "cpu")["all"] == {"correct": 3, "total": 4}
    for bad in (-100, 2, 8):
        y[0, 4] = bad
        with pytest.raises(ValueError, match="designated"):
            task.score(Predict(), split, "cpu")
    y[0, 4], y[0, 2] = -100, 6
    with pytest.raises(ValueError, match="designated"):
        task.score(Predict(), split, "cpu")


def test_end_to_end(tmp_path, monkeypatch):
    from fsla_devtools.results import store_step
    from fsla_devtools.results.artifacts import describe
    from fsla_devtools.results.store import label_path

    from fsla_bench.train import checkpoint as ck
    from fsla_bench.train import evidence, host, score
    from fsla_bench.train.dataset import build
    from fsla_bench.train.identity import key

    spec, study, _ = small()
    run = next(iter(study["roster"].values()))["run"]
    stamp = tmp_path / "stamp"
    stamp.write_text("STABLE_GIT_COMMIT " + "a" * 40 + "\nSTABLE_GIT_DIFF_SHA256 \n")
    records, pins, remote = {}, {}, {}
    store = tmp_path / "records"

    def publish(path, descriptor):
        remote[descriptor["url"]] = path.read_bytes()
        return dict(descriptor, asset_id=123)

    import shutil

    def record(target, path):
        sample = tmp_path / (target + ".sample")
        host.publish(path, sample, target, stamp)
        receipt = store_step.store(sample, store, "unused", publisher=publish)
        shutil.rmtree(sample)
        shutil.rmtree(path)
        root = store / label_path(receipt["label"])
        uid = receipt["run"]
        pins[target] = {"run": uid, "record": root / (uid + ".json"), "output": root / uid / "output.json"}
        records[target] = evidence.read_record(target, **pins[target])

    ck.measure(spec, "fit", mqar, {"start": 0, "end": 4}, {}, tmp_path / "first")
    ck.measure(spec, "fit", mqar, {"start": 4, "end": 8}, {}, tmp_path / "last", tmp_path / "first")
    record("fit." + run, tmp_path / "last")
    ref = evidence.checkpoint(records["fit." + run], key(spec))
    weights = tmp_path / "download.pt"
    weights.write_bytes(remote[ref["artifact"]["url"]])
    assert not list(store.rglob("*.pt"))
    host.fetch({"status": "ok", "checkpoint": ref}, weights, tmp_path / "validate")
    env = tmp_path / "env"
    env.write_text("test worker")
    sources = [Path(score.__file__)]
    reloads = []
    reload_model = ck.reload_model

    def reload_once(*args):
        reloads.append(args[1]["artifact"])
        return reload_model(*args)

    monkeypatch.setattr(ck, "reload_model", reload_once)

    def action(kind, splits, **checkpoint):
        cases, outputs, datasets = {}, {}, []
        for name, split in splits.items():
            cases[name] = {"split": split, "window": study["window"]}
            outputs[name] = str(tmp_path / (kind + "." + name))
            dataset = tmp_path / f"data.{key(split)}.pt"
            build(split, dataset)
            datasets.append(str(dataset))
        return dict(kind=kind, cases=cases, outputs=outputs, datasets=datasets, **checkpoint)

    validation = action("validate", study["validation"], spec=spec)
    score.score(validation, tmp_path / "validate", env, sources)
    assert reloads == [ref["artifact"]]
    target = "validate." + run + ".standard"
    record(target, Path(validation["outputs"]["standard"]))
    val = study["validation"]["standard"]
    expected = ck.measure(spec, "validate", mqar, {"split": val, "window": study["window"]},
                          {}, tmp_path / "valid-standalone", tmp_path / "validate")
    assert records[target]["counts"] == expected["counts"]
    frozen = evidence.select(study, records)
    winner = frozen["configs"]["cpu-reference"]["winners"]["7"]
    assert winner == ref
    resolved = evidence.pinned_weights({"studies": {"smoke": study}}, pins)
    assert resolved["selected"] == {"smoke.cpu-reference.7": "fit." + run}
    assert resolved["assets"]["fit." + run] == winner["artifact"]
    host.fetch(
        {"status": "ok", "checkpoint": winner, "selection": key(frozen)}, weights, tmp_path / "evaluate"
    )
    extra = Split("test", 517, 5, 2, 24, 3, 32)
    expanded = matrix(additional_tests={"smoke": {"long": extra}})
    study = expanded["studies"]["smoke"]
    assert expanded["runs"][run] == spec
    assert evidence.select(study, records) == frozen
    grouped = action("evaluate", study["tests"], options={key(spec): spec})
    with pytest.raises(ValueError, match="wrong split"):
        score.score(dict(grouped, kind="validate", spec=spec), tmp_path / "validate", env, sources)
    with pytest.raises(ValueError, match="staged dataset set"):
        score.score(dict(grouped, datasets=grouped["datasets"][:-1]), tmp_path / "evaluate", env, sources)
    assert len(reloads) == 2
    score.score(grouped, tmp_path / "evaluate", env, sources)
    assert reloads == [ref["artifact"]] * 3
    attempts = set()
    for name, split in study["tests"].items():
        target = "evaluate.smoke.cpu-reference.7." + name
        record(target, Path(grouped["outputs"][name]))
        grouped_row = records[target]
        single = ck.measure(
            spec, "evaluate", mqar, {"split": split, "window": study["window"]},
            {}, tmp_path / "held", tmp_path / "evaluate",
        )
        assert grouped_row["counts"] == single["counts"]
        dataset = f"data.{key(split)}.pt"
        assert grouped_row["execution"]["datasets"] == {dataset: describe(tmp_path / dataset)}
        attempts.add(grouped_row["attempt"])
    assert len(attempts) == len(study["tests"])

    original_score = Task.score

    def nonfinite(self, model, split, device):
        if split == study["tests"]["standard"]:
            raise FloatingPointError("injected nonfinite score")
        return original_score(self, model, split, device)

    monkeypatch.setattr(Task, "score", nonfinite)
    score.score(grouped, tmp_path / "evaluate", env, sources)
    bad = host.read(grouped["outputs"]["standard"] + "/record.json")
    good = host.read(grouped["outputs"]["long"] + "/record.json")
    assert bad["status"] == "failed" and "counts" not in bad
    assert good["counts"] == records["evaluate.smoke.cpu-reference.7.long"]["counts"]
    assert bad["attempt"] != good["attempt"]

    # A declared filename does not legitimize another split's data.
    paths = [Path(p) for p in grouped["datasets"]]
    paths[0].write_bytes(paths[1].read_bytes())
    with pytest.raises(ValueError, match="dataset identity"):
        score.score(grouped, tmp_path / "evaluate", env, sources)
    assert frozen == evidence.select(study, records)
    weights.unlink()
    table = evidence.report(study, frozen, records, "smoke")
    assert len(table["groups"]) == 2
    assert all(g["scores"]["all"] is not None for g in table["groups"])
    assert table == evidence.report(study, frozen, records, "smoke")
    records["evaluate.smoke.cpu-reference.7.standard"]["checkpoint"]["artifact"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint"):
        evidence.report(study, frozen, records, "smoke")


def test_selection_requires_every_seed_and_every_rate():
    from fsla_bench.train import evidence
    from fsla_bench.train.identity import key

    matrix_ = matrix()
    study = matrix_["studies"]["reference"]
    records = {}

    from fsla_devtools.results import artifacts

    descriptor = {"sha256": "a" * 64, "url": artifacts.url("a" * 64), "bytes": 1234}
    for identity, slot in study["roster"].items():
        spec = matrix_["runs"][slot["run"]]
        fit = {
            "stage": "fit",
            "status": "ok",
            "step": spec["recipe"]["updates"],
            "epochs": [{"epoch": i+1, "valid/accuracy": 0.5} for i in range(spec["recipe"]["epochs"])],
            "attempt": "fit-" + identity,
            "spec": spec,
            "fit": identity,
            "inventory": {},
            "execution": {},
            "source": {},
            "artifact": descriptor,
        }
        records["fit." + slot["run"]] = fit
        ref = evidence.checkpoint(fit, identity)
        for condition, split in study["validation"].items():
            total = split["pairs"] * split["examples"]
            counts = {"correct": total // 2, "total": total}
            records["validate." + slot["run"] + "." + condition] = {
                "stage": "validate",
                "status": "ok",
                "fit": identity,
                "checkpoint": ref,
                "selection": None,
                "source": {},
                "attempt": "test-" + identity,
                "split": split,
                "window": 4096,
                "execution": {},
                "observation": key(["validate", descriptor, {}, split, 4096]),
                "counts": {
                    "length": split["length"],
                    "pairs": split["pairs"],
                    "all": counts,
                },
            }
    selected = evidence.select(study, records)["configs"]
    assert all(r["rate"] == min(study["rates"]) and len(r["winners"]) == 3 for r in selected.values())
    case = next(k for k in records if k.startswith("validate.fa4-"))
    previous = records.pop(case)
    assert evidence.select(study, records)["configs"]["fa4-w128"]["status"] == "incomplete"
    records[case] = {"status": "failed", "attempt": "second", "reason": "nonfinite gradient"}
    incomplete = evidence.select(study, records)
    table = evidence.report(study, incomplete, records, "reference")
    assert table["comparisons"] and all(pair["reason"] for pair in table["comparisons"])
    partial = incomplete["configs"]
    assert partial["fa4-w128"]["status"] == "incomplete" and partial["fsla-w128"]["status"] == "ok"
    assert any(x["reason"] == "nonfinite gradient" for x in partial["fa4-w128"]["attempts"])
    records[case] = previous
    previous["counts"]["all"]["total"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        evidence.select(study, records)


def test_learned_layer_replay(tmp_path, monkeypatch):
    import json

    from fsla_devtools.results import store_step

    from fsla_bench.train import checkpoint, host, learned
    from fsla_bench.train.identity import key

    spec, study, _ = small()
    split = study["tests"]["standard"]
    execution = {"code": "b" * 64, "candidate": None, "datasets": {"test": "a" * 64}}
    fit = tmp_path / "fit"
    ref = checkpoint.measure(spec, "fit", mqar, {"start": 0, "end": 8}, execution, fit)
    weights = fit / "weights.pt"
    model, device = checkpoint.reload_model(weights, ref, spec)
    capture = learned._capture

    def reordered(*args):
        hidden, expected, labels, plan, shape = capture(*args)
        expected[0, 0, 0] = torch.nextafter(expected[0, 0, 0], expected.new_tensor(torch.inf))
        return hidden, expected, labels, plan, shape

    with monkeypatch.context() as patch:
        patch.setattr(learned, "_capture", reordered)
        result = learned.observe(model, mqar, split, device, ref)
    assert result["validation"]["repeat"]["different"] > 0
    assert result["validation"]["status"] == "passed"
    record = dict(result, checkpoint=ref, split=split, execution=execution, stage="routing", status="ok",
                  fit=key(spec), attempt=ref["attempt"])
    assert result["workload"]["split"] == key(split)
    observation = tmp_path / "observation"
    observation.mkdir()
    (observation / "record.json").write_text(json.dumps(record))
    stamp = tmp_path / "stamp"
    stamp.write_text("STABLE_GIT_COMMIT " + "c" * 40 + "\nSTABLE_GIT_DIFF_SHA256 \n")
    sample = tmp_path / "sample"
    host.publish(observation, sample, "routing.smoke.cpu-reference.7.standard", stamp)
    assert not store_step.read(sample).get("artifacts")
    assert "operand" not in json.loads((sample / "result.json").read_bytes())
    imported = tmp_path / "import"
    inputs = {"stage": "replay_checkpoint", "weights": str(weights), "selected": str(sample / "result.json")}
    host.dispatch(inputs, imported)
    weights.unlink()
    weights = imported / "weights.pt"
    record = host.read(imported / "record.json")
    path = tmp_path / "input.pt"
    learned.reconstruct(path, weights, record, spec, mqar, execution)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert set(payload) == {"identity", "state", "hidden", "reference", "reference_sha256"}
    path.unlink()
    learned.reconstruct(path, weights, record, spec, mqar, execution)
    assert torch.load(path, map_location="cpu", weights_only=True)["identity"] == payload["identity"]
    with pytest.raises(ValueError, match="plan"):
        learned.prepare(path, dict(record, plan={}), spec["model"], "cpu")
    launch = learned.prepare(path, record, spec["model"], "cpu")
    validation = result["validation"]
    assert validation["errors"]["isolated"]["passed"]
    assert validation["repeat"]["elements"] == launch().numel()
    rows = validation["rows"]
    wide = payload["reference"]
    assert learned._check(launch(), rows, wide)["passed"]
    assert not learned._check(torch.zeros_like(launch()), rows, wide)["passed"]
    corrupt = copy.deepcopy(payload)
    corrupt["reference"].zero_()
    torch.save(corrupt, path)
    with pytest.raises(ValueError, match="reference bytes"):
        learned.prepare(path, record, spec["model"], "cpu")
    torch.save(payload, path)
    other = copy.deepcopy(spec["model"])
    other["blocks"][1]["implementation"] = "other"
    with pytest.raises(ValueError, match="artifact"):
        learned.prepare(path, record, other, "cpu")
    with pytest.raises(ValueError, match="datasets"):
        learned.reconstruct(path, weights, record, spec, mqar, dict(execution, datasets={}))
    with pytest.raises(ValueError, match="candidate"):
        learned.reconstruct(path, weights, record, spec, mqar, dict(execution, candidate={"digest": "wrong"}))
    with pytest.raises(ValueError, match="validated"):
        learned.reconstruct(path, weights, dict(record, validation={"status": "failed"}), spec, mqar, execution)
    with pytest.raises(ValueError, match="plan"):
        learned.reconstruct(path, weights, dict(record, plan={}), spec, mqar, execution)
    corrupt = copy.deepcopy(payload)
    corrupt["state"]["out.weight"].zero_()
    torch.save(corrupt, path)
    with pytest.raises(ValueError, match="parameter bytes"):
        learned.prepare(path, record, spec["model"], "cpu")
    payload["hidden"].zero_()
    torch.save(payload, path)
    with pytest.raises(ValueError, match="bytes"):
        learned.prepare(path, record, spec["model"], "cpu")


def test_fit_identity_is_independent_of_names_and_rejects_collisions():
    from fsla_bench.train.studies import register

    runs, names = {}, {}
    spec = small()[0]
    identity, label = register(runs, names, "first", spec)
    assert register(runs, names, "second", copy.deepcopy(spec)) == (identity, label)
    assert len(runs) == 1
    with pytest.raises(ValueError, match="collision"):
        register({label: {"train": "other"}}, {}, "first", spec)
    with pytest.raises(ValueError):
        Split("test", 1, 4, 2, 17, 2, 32)


def test_resumed_chunk_must_change_restored_mixer(tmp_path, monkeypatch):
    from fsla_bench.train.checkpoint import measure

    spec, _, _ = small()
    prior = tmp_path / "first"
    first = measure(spec, "fit", mqar, {"start": 0, "end": 4}, {}, prior)
    assert first["status"] == "ok"
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)
    final = tmp_path / "final"
    result = measure(spec, "fit", mqar, {"start": 4, "end": spec["recipe"]["updates"]}, {}, final, prior)
    assert result["status"] == "failed" and "unchanged" in result["reason"]
    assert not (final / "weights.pt").exists()


def test_learned_cost_matches_the_selected_layer_and_observed_plan():
    from fsla_bench.train.cost import joined
    from fsla_bench.train.identity import key

    spec, study, model = small()
    split, window = study["tests"]["standard"], study["window"]
    winner = {"fit": key(spec), "artifact": {"sha256": "a" * 64}, "inventory": model.inventory}
    route = {
        "status": "ok",
        "stage": "routing",
        "split": split,
        "window": window,
        "fit": winner["fit"],
        "attempt": "observation",
        "checkpoint": winner,
        "selection": "decision",
        "source": {"run": "observation"},
        "execution": {},
        "observation": key(["routing", winner["artifact"], {}, split, window]),
        "validation": {"status": "passed"},
        "workload": {"mixer": model.spec},
        "plan": model.spec,
    }
    built = {k: route[k] for k in ("selection", "source", "validation", "workload", "plan")}
    built.update(method=model.spec, checkpoint=winner["artifact"], boundary="isolated layer")
    timing = {"status": "ok", "built": built, "observation": route["attempt"]}
    records = {"routing.example": route, "learned_session.example": timing}
    assert joined(records, "example", winner, split, window, "decision")["timing"] == timing
    for field in ("plan", "method", "checkpoint", "workload"):
        records["learned_session.example"] = dict(timing, built=dict(built, **{field: {}}))
        with pytest.raises(ValueError, match="unmatched"):
            joined(records, "example", winner, split, window, "decision")


def test_learned_slot_support_pools_heads_and_keeps_terms_distinct():
    from fsla_bench.train.cost import _product_support

    mixer = {"heads": 2, "routing": {"widths": [4, 8], "read": [{}, {}]}}
    rows = [
        {
            "side": side, "term": term, "head": h, "level": "product", "samples": 12,
            "mean": m + h, "p50": m, "p90": m + 2, "p99": m + 3,
        }
        for side, term, m in (("write", None, 1), ("read", 0, 5), ("read", 1, 10))
        for h in range(2)
    ]
    route = {"workload": {"shape": [3, 4, 128], "mixer": mixer}, "support": {"products": rows}}
    assert _product_support(route) == {
        "write": {"samples": 24, "mean": 1.5},
        "read": {"0": {"samples": 24, "mean": 5.5}, "1": {"samples": 24, "mean": 10.5}},
    }
    for change in ({"samples": 11}, {"p90": 30}, {"head": 1}, {"term": 0}):
        bad = [dict(rows[0], **change), *rows[1:]]
        with pytest.raises(ValueError, match="support"):
            _product_support(dict(route, support={"products": bad}))


def test_learned_output_uses_the_fp64_screen_and_checks_all_rows_for_finiteness():
    from fsla_bench.train import learned

    wide = torch.ones((1, 2, 128), dtype=torch.float64)
    actual = torch.ones((1, 3, 128), dtype=torch.bfloat16)
    actual[0, 1, 0] += 0.015625
    assert learned._check(actual, [1, 2], wide)["passed"]
    actual[0, 1, 0] += 1
    assert not learned._check(actual, [1, 2], wide)["passed"]
    actual[0, 0, 0] = torch.nan
    with pytest.raises(FloatingPointError, match="nonfinite"):
        learned._check(actual, [1, 2], wide)
