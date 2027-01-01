"""Exercise fit, interruption and independent held-out scoring with real attention."""

import copy

import pytest
import torch

from fsla_bench.train import loop, mqar
from fsla_bench.train.model import Backbone
from fsla_bench.train.studies import matrix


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
    state = loop.fit(model, mqar, spec, device, 0, end)
    assert not torch.equal(model.mixer.qkv.weight, original.mixer.qkv.weight)
    assert state["history"][-1]["loss"] < state["history"][0]["loss"]
    first = loop.fit(original, mqar, spec, device, 0, 3)
    torch.save(first, tmp_path / "state")
    resumed = small()[-1]
    previous = torch.load(tmp_path / "state", weights_only=True)
    result = loop.fit(resumed, mqar, spec, device, 3, end, previous)
    assert result["history"] == state["history"]
    for x, y in zip(model.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(x, y)
    assert mqar.score(resumed, study["tests"]["standard"], study["window"], device)["all"]["total"] == 8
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
    spec["train"] = {"examples": 4, "batch": 2}
    spec["model"] = "scalar regression"
    spec["recipe"]["accumulation"] = 2
    spec["effective_batch"] = 4
    end = loop.fit(torch.nn.Linear(1, 1), Regression, spec, torch.device("cpu"), 0, 2)
    assert end["history"][-1]["labels"] == 4


@pytest.mark.parametrize("method", ["attention", "linear"])
def test_label_projection_and_causality(method):
    from fsla_bench.train.studies import model

    spec, _, _ = small()
    layer = Backbone(model(method, 16, 2, 8), 32)
    inputs, labels = mqar.data(spec["train"])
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


def test_sources_and_coverage():
    from fsla_bench.train.studies import graph

    x = torch.tensor([[1, 6, 1, 6, 1, 1]])
    y = torch.tensor([[-100, -100, -100, -100, 6, -100]])
    _, s, q = mqar.positions(x, y, 1)
    assert int(s) == 1 and int(q) == 4
    studies = graph()
    assert len(studies["runs"]) == 64
    pilot = studies["studies"]["pilot"]
    for condition in pilot["tests"].values():
        _, source, query = mqar.positions(*mqar.data(condition), condition["pairs"])
        assert ((source // 4096) != (query // 4096)).sum() > 10


def test_end_to_end(tmp_path):
    from fsla_devtools.results import store_step
    from fsla_devtools.results.store import label_path

    from fsla_bench.train import checkpoint as ck
    from fsla_bench.train import evidence, host
    from fsla_bench.train.identity import key

    spec, study, _ = small()
    run = next(iter(study["roster"].values()))["run"]
    stamp = tmp_path / "stamp"
    stamp.write_text("STABLE_GIT_COMMIT " + "a" * 40 + "\nSTABLE_GIT_DIFF_SHA256 \n")
    records = {}
    store = tmp_path / "records"
    import shutil

    def record(target, path):
        sample = tmp_path / (target + ".sample")
        host.publish(path, sample, target, stamp)
        receipt = store_step.store(sample, store, "unused")
        shutil.rmtree(sample)
        shutil.rmtree(path)
        root = store / label_path(receipt["label"])
        uid = receipt["run"]
        records[target] = evidence.read_record(target, uid, root / (uid + ".json"), root / uid / "output.json")

    ck.measure(spec, "fit", mqar, {"start": 0, "end": 4}, {}, tmp_path / "first")
    ck.measure(spec, "fit", mqar, {"start": 4, "end": 8}, {}, tmp_path / "last", tmp_path / "first")
    record("fit." + run, tmp_path / "last")
    ref = evidence.checkpoint(records["fit." + run], key(spec))
    host.fetch({"status": "ok", "checkpoint": ref}, tmp_path / "artifacts", tmp_path / "validate")
    ck.measure(
        spec,
        "validate",
        mqar,
        {"split": study["validation"]["standard"], "window": 8},
        {},
        tmp_path / "counts",
        tmp_path / "validate",
    )
    record("validate." + run + ".standard", tmp_path / "counts")
    frozen = evidence.select(study, records)
    winner = frozen["configs"]["attention"]["winners"]["7"]
    assert winner == ref
    host.fetch(
        {"status": "ok", "checkpoint": winner, "selection": key(frozen)}, tmp_path / "artifacts", tmp_path / "evaluate"
    )
    for name, length in (("standard", 16), ("long", 24)):
        split = dict(study["tests"]["standard"], length=length, seed=1000 + length)
        study["tests"][name] = split
        ck.measure(spec, "evaluate", mqar, {"split": split, "window": 8}, {}, tmp_path / "held", tmp_path / "evaluate")
        record("evaluate.smoke.attention.7." + name, tmp_path / "held")
    assert frozen == evidence.select(study, records)
    shutil.rmtree(tmp_path / "artifacts")
    table = evidence.report(study, frozen, records, "smoke")
    assert len(table["groups"]) == 2
    assert all(g["scores"]["all"] is not None for g in table["groups"])
    assert table == evidence.report(study, frozen, records, "smoke")
    records["evaluate.smoke.attention.7.standard"]["checkpoint"]["artifact"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint"):
        evidence.report(study, frozen, records, "smoke")


def test_selection_requires_every_seed_and_every_rate():
    from fsla_bench.train import evidence
    from fsla_bench.train.identity import key

    matrix_ = matrix()
    study = matrix_["studies"]["capacity"]
    records = {}
    split = study["validation"]["standard"]
    total = split["pairs"] * split["examples"]
    descriptor = {"sha256": "a" * 64, "locator": "sha256/" + "a" * 64, "bytes": 1234}
    for identity, slot in study["roster"].items():
        spec = matrix_["runs"][slot["run"]]
        fit = {
            "stage": "fit",
            "status": "ok",
            "step": spec["recipe"]["updates"],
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
        counts = {"correct": total // 2, "total": total}
        records["validate." + slot["run"] + ".standard"] = {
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
                "window": 4096,
                "all": counts,
                "same": counts,
                "cross": {"correct": 0, "total": 0},
            },
        }
    selected = evidence.select(study, records)["configs"]
    assert all(r["rate"] == min(study["rates"]) and len(r["winners"]) == 3 for r in selected.values())
    case = next(k for k in records if k.startswith("validate.attention-"))
    previous = records.pop(case)
    assert evidence.select(study, records)["configs"]["attention"]["status"] == "incomplete"
    records[case] = {"status": "failed", "attempt": "second", "reason": "nonfinite gradient"}
    incomplete = evidence.select(study, records)
    table = evidence.report(study, incomplete, records, "capacity")
    assert table["comparisons"] and all(pair["reason"] for pair in table["comparisons"])
    partial = incomplete["configs"]
    assert partial["attention"]["status"] == "incomplete" and partial["linear"]["status"] == "ok"
    assert any(x["reason"] == "nonfinite gradient" for x in partial["attention"]["attempts"])
    records[case] = previous
    previous["counts"]["cross"]["total"] = 1
    with pytest.raises(ValueError, match="joint"):
        evidence.select(study, records)


def test_learned_layer_replay(tmp_path):
    from fsla_bench.train import learned
    from fsla_bench.train.identity import key

    spec, study, model = small()
    split = study["tests"]["standard"]
    model.eval()
    ref = {"artifact": {"sha256": "a" * 64}, "execution": {"code": "b" * 64}}
    result = learned.observe(model, mqar, split, torch.device("cpu"), tmp_path, ref)
    record = dict(result, checkpoint=ref, split=split)
    assert result["validation"]["status"] == "passed"
    launch = learned.prepare(tmp_path / "input.pt", record, spec["model"], "cpu")
    assert learned.digest(launch()) == result["workload"]["output_digest"]
    assert result["workload"]["split"] == key(split)
    record["workload"]["input_digest"] = "c" * 64
    with pytest.raises(ValueError):
        learned.prepare(tmp_path / "input.pt", record, spec["model"], "cpu")


def test_fit_identity_is_independent_of_names_and_rejects_collisions():
    from fsla_bench.train.studies import Split, register

    runs, names = {}, {}
    spec = small()[0]
    identity, label = register(runs, names, "first", spec)
    assert register(runs, names, "second", copy.deepcopy(spec)) == (identity, label)
    assert len(runs) == 1
    with pytest.raises(ValueError, match="collision"):
        register({label: {"train": "other"}}, {}, "first", spec)
    with pytest.raises(ValueError):
        Split("test", 1, 4, 2, 17, 2, 32)
