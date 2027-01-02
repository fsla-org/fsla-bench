"""Resolve the pinned recipe without collecting device evidence."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from zoology.experiments.mqar_example_configs import original_mqar_configs as original

from fsla_bench.train import advance, checkpoint, evidence, loop, studies
from fsla_bench.train.dataset import generate
from fsla_bench.train.model import Backbone
from fsla_bench.train.mqar import Task

mqar = Task(generate)


def test_reference_resolves_zoology_declarations():
    configs = [x for x in original.configs if x.model.name == "attention"]
    pinned = configs[0]
    data = pinned.data
    resolved = studies.matrix()
    ref = resolved["studies"]["reference"]
    assert ref["rates"] == sorted({x.learning_rate for x in configs})[:2]
    assert ref["seeds"][0] == pinned.seed
    assert len(set(ref["seeds"])) == len(ref["seeds"])
    assert {resolved["runs"][x["run"]]["model"]["width"] for x in ref["roster"].values()} == {128}
    rng = np.random.RandomState(data.seed)
    spec = resolved["runs"][next(iter(ref["roster"].values()))["run"]]
    segments = spec["train"]["segments"]
    for actual, expected, batch, low in (
        (segments, data.train_configs, data.batch_size[0], 0),
        (list(ref["validation"].values()), data.test_configs, data.batch_size[1], 2**31),
        (list(ref["tests"].values()), data.test_configs, data.batch_size[1], 2**31),
    ):
        seeds = rng.randint(low, low + 2**31, size=len(expected))
        for a, b, seed in zip(actual, expected, seeds, strict=True):
            assert (a["batch"], a["seed"], a["vocab"], a["examples"], a["length"], a["pairs"]) == (
                batch, seed, b.vocab_size, b.num_examples, b.input_seq_len, b.num_kv_pairs
            )
            assert a["power_a"] == b.power_a and a["random_non_queries"] == b.random_non_queries
    recipe = spec["recipe"]
    assert recipe["optimizer"] == "AdamW" and recipe["weight_decay"] == pinned.weight_decay
    assert recipe["epochs"] == pinned.max_epochs
    assert recipe["steps_per_epoch"] == 707 and recipe["updates"] == 22624
    assert recipe["schedule"] == "CosineAnnealingLR" and recipe["eta_min"] == 0
    assert recipe["stop"] == {
        "metric": pinned.early_stopping_metric,
        "threshold": pinned.early_stopping_threshold,
        "validation": ref["validation"],
    }
    width = 128
    expected = next(c.model for c in configs if c.model.d_model == width)
    conv, mha = expected.sequence_mixer.kwargs["configs"]
    for method in ("fsla", "fa4"):
        key = f"{method}-w{width}"
        run = next(s["run"] for s in ref["roster"].values() if s["config"] == key)
        model = resolved["runs"][run]["model"]
        local, mixer = model["blocks"]
        assert (local["kernel"], local["l_max"]) == (conv["kwargs"]["kernel_size"], conv["kwargs"]["l_max"])
        assert mixer["heads"] == mha["kwargs"]["num_heads"] and mixer["dv"] * mixer["heads"] == width
        assert model["embed_dropout"] == expected.embed_dropout and model["resid_dropout"] == expected.resid_dropout
        assert model["drop_path"] == expected.drop_path
        if method == "fsla":
            assert mixer["routing"]["gain_bias_init"] is None


def test_shared_initialization_and_native_defaults():
    torch.manual_seed(123)
    spec = studies.model("cpu-reference", 128, 2, 64)
    layer = Backbone(spec, 8192)
    assert layer.lm_head.weight is layer.backbone.embeddings.word_embeddings.weight
    assert layer.lm_head.weight.std().item() == pytest.approx(0.02, abs=0.0001)
    first, second = layer.backbone.layers
    assert first.dropout1.p == 0.1 and second.dropout1.p == layer.backbone.drop_f.p == 0
    assert isinstance(second.state_mixer, torch.nn.Identity)
    assert first.sequence_mixer.mixer.projection.weight.std().item() == pytest.approx(0.02, abs=0.001)
    assert not first.sequence_mixer.mixer.projection.bias.any()


def test_new_condition_reuses_fit_selection_and_weights():
    split = studies.Split("test", 601, 7, 3, 96, 11, 65536)
    original_graph = studies.graph()
    expanded = studies.graph(additional_tests={"capacity": {"different-load": split}})
    assert original_graph["runs"] == expanded["runs"]
    assert original_graph["validations"] == expanded["validations"]
    prior = original_graph["studies"]["capacity"]
    current = expanded["studies"]["capacity"]
    assert evidence.select(prior, {}) == evidence.select(current, {})
    case = current["cases"]["alt-4-g1.123.different-load"]
    assert case["options"] == prior["cases"]["alt-4-g1.123.t8192-kv32"]["options"]
    assert case["split"]["length"] == 96 and case["split"]["pairs"] == 11
    for bad in (replace(split, vocab=8192), replace(split, split="train"), replace(split, seed=4000)):
        with pytest.raises(ValueError, match="incompatible"):
            studies.matrix(additional_tests={"capacity": {"invalid": bad}})
    with pytest.raises(ValueError):
        studies.matrix(additional_tests={"capacity": {"t8192-kv32": split}})
    with pytest.raises(ValueError):
        studies.matrix(additional_tests={"capacity": {"bad/name": split}})


def test_long_context_inherits_recipe(monkeypatch):
    monkeypatch.setattr(studies, "RATES", [0.002])
    resolved = studies.matrix()
    recipes = []
    for name in ("reference", "capacity"):
        study = resolved["studies"][name]
        assert study["rates"] == ([0.002] if name == "reference" else [0.001])
        run = next(iter(study["roster"].values()))["run"]
        recipe = deepcopy(resolved["runs"][run]["recipe"])
        for k in ("steps_per_epoch", "updates", "epochs", "lr"):
            del recipe[k]
        del recipe["stop"]["validation"]
        recipes.append(recipe)
    assert recipes[0] == recipes[1]


def test_epoch_tails_cosine_and_early_checkpoint(tmp_path, monkeypatch):
    resolved = studies.matrix()
    smoke = resolved["studies"]["smoke"]
    spec = resolved["runs"][next(iter(smoke["roster"].values()))["run"]]
    spec["train"]["segments"][0]["examples"] = 3
    spec["recipe"]["stop"] = {"metric": "valid/accuracy", "threshold": 0.99, "validation": smoke["validation"]}
    scores = iter((0.99, 1.0))

    def validation(model, splits, device):
        assert all(s["split"] == "validation" for s in splits.values())
        return next(scores)

    monkeypatch.setattr(mqar, "validation", validation)
    first = {"datasets": {"train0": "a", "valid": "v"}}
    second = {"datasets": {"train1": "b", "valid": "v"}}
    a = checkpoint.measure(spec, "fit", mqar, {"start": 0, "end": 2}, first, tmp_path / "first")
    assert "resume" in a and "artifact" not in a
    with pytest.raises(ValueError, match="dataset changed"):
        checkpoint.measure(
            spec, "fit", mqar, {"start": 2, "end": 4}, {"datasets": {"valid": "changed"}},
            tmp_path / "changed", tmp_path / "first",
        )
    b = checkpoint.measure(spec, "fit", mqar, {"start": 2, "end": 4}, second, tmp_path / "early", tmp_path / "first")
    assert b["execution"]["datasets"] == first["datasets"] | second["datasets"]
    assert b["step"] == 4 and "artifact" in b
    assert [s["examples"] for s in b["history"]] == [2, 1, 2, 1]
    assert b["history"][2]["lr"] == pytest.approx(0.01 * (1 + np.cos(np.pi / 4)) / 2)
    import json

    advance.advance(tmp_path / "early", tmp_path / "empty", tmp_path / "last")
    c = json.loads((tmp_path / "last/record.json").read_bytes())
    assert b == c
    c["source"] = {"run": c["attempt"]}
    ref = evidence.checkpoint(c, c["fit"])
    checkpoint.reload_model(tmp_path / "last/weights.pt", ref, spec)
    c["epochs"][-1]["valid/accuracy"] = 0.99
    with pytest.raises(ValueError, match="checkpoint"):
        evidence.checkpoint(c, c["fit"])


def test_batch_order_and_partial_validation(monkeypatch):
    resolved = studies.matrix()
    smoke = resolved["studies"]["smoke"]
    spec = resolved["runs"][next(iter(smoke["roster"].values()))["run"]]
    split = dict(smoke["validation"]["standard"], examples=3)
    model, device = checkpoint.construct(spec)
    counts = mqar.score(model, split, device)["all"]
    assert mqar.validation(model, {"standard": split}, device) == counts["correct"] / counts["total"]
    seen = []
    spec["train"]["segments"].append(dict(spec["train"]["segments"][0], length=24, examples=3))
    spec["recipe"].update(steps_per_epoch=4, updates=16)
    original_supervision = mqar.supervision

    def watch(x, y):
        seen.append(x.shape)
        return original_supervision(x, y)

    monkeypatch.setattr(mqar, "supervision", watch)
    loop.fit(model, mqar, spec, device, 0, 8)
    assert seen == [(2, 16), (2, 16), (2, 24), (1, 24)] * 2


@pytest.mark.parametrize("vocab", [32, 32768, 65536, 131072])
def test_staged_split_identity_and_parity(tmp_path, vocab):
    from dataclasses import asdict

    from fsla_bench.train.dataset import build
    from fsla_bench.train.identity import key
    from fsla_bench.train.mqar import staged

    split = asdict(studies.Split("test", 350, 5, 2, 24, 3, vocab))
    path = tmp_path / f"data.{key(split)}.pt"
    expected = generate(split)
    build(split, path)
    task = staged([path])
    actual = task.data(split)
    for got, source in zip(actual, expected, strict=True):
        assert torch.equal(got.long(), source)
    assert actual[0].dtype == (torch.uint16 if vocab <= 65536 else torch.int32)
    stored = torch.load(path, weights_only=True)
    assert stored["queries"].shape == (5, 3, 2)
    assert stored["queries"].dtype == actual[0].dtype
    assert actual is task.data(dict(split))
    assert (actual[1] == -100).any()
    torch.testing.assert_close(task.supervision(*actual), mqar.supervision(*expected))
    with pytest.raises(ValueError, match="missing"):
        task.data(dict(split, seed=351))
    with pytest.raises(ValueError, match="identity"):
        staged([path, path])
    again = tmp_path / "again.pt"
    build(split, again)
    assert again.read_bytes() == path.read_bytes()
    bad = stored["queries"].int()
    bad[0, 0, 0] = bad[0, 1, 0]
    torch.save(dict(stored, queries=bad.to(actual[0].dtype)), path)
    with pytest.raises(ValueError, match="invalid staged queries"):
        staged([path])
    with pytest.raises(ValueError, match="identity"):
        staged([again])


@pytest.mark.parametrize("stride", [0, 100_000])
def test_staged_multiepoch_resume_preserves_every_update(tmp_path, monkeypatch, stride):
    from fsla_bench.train import dataset
    from fsla_bench.train.identity import key
    from fsla_bench.train.mqar import staged

    m = studies.matrix()
    smoke = m["studies"]["smoke"]
    spec = m["runs"][next(iter(smoke["roster"].values()))["run"]]
    spec["recipe"]["stop"] = {"metric": "valid/accuracy", "threshold": 0.99, "validation": smoke["validation"]}
    from fsla_bench.train.identity import epoch_segments

    if stride:
        spec["train"]["epoch_seed_stride"] = stride
    draws = [epoch_segments(spec["train"], i)[0] for i in range(4)]
    assert len({x["seed"] for x in draws}) == (4 if stride else 1)
    fixed = [*smoke["validation"].values(), *smoke["tests"].values()]

    def inputs(splits):
        return [tmp_path / f"data.{k}.pt" for k in dict.fromkeys(map(key, splits))]

    paths = inputs(draws + fixed)
    for split in draws + fixed:
        path, = inputs([split])
        if not path.exists():
            dataset.build(split, path)
    monkeypatch.setattr(dataset, "generate", lambda _: pytest.fail("worker regenerated a split"))

    def run(start, end, previous=None):
        model, device = checkpoint.construct(spec)
        chunk = inputs(draws[start // 2:end // 2] + fixed)
        return loop.fit(model, staged(chunk), spec, device, start, end, previous)

    full = run(0, 8)
    part = run(0, 4)
    torch.save(part, tmp_path / "resume")
    resumed = run(4, 8, torch.load(tmp_path / "resume", weights_only=True))
    for field in ("fit", "history", "epochs", "scheduler"):
        assert full[field] == resumed[field]
    assert len(full["epochs"]) == 4
    for field in ("model", "masters", "optimizer", "rng"):
        torch.testing.assert_close(full[field], resumed[field], rtol=0, atol=0)
    model, device = checkpoint.construct(spec)
    loop.restore(model, resumed["model"])
    split = smoke["tests"]["standard"]
    assert staged(paths).score(model, split, device) == mqar.score(model, split, device)


def test_split_reuse_across_configurations():
    resolved = studies.graph()
    ref = resolved["studies"]["reference"]
    from fsla_bench.train.identity import key

    def inputs(slot):
        run = resolved["runs"][slot["run"]]
        return {key(x) for x in [*run["train"]["segments"], *run["recipe"]["stop"]["validation"].values()]}

    shared = inputs(next(iter(ref["roster"].values())))
    assert len(shared) == 12 and shared <= resolved["datasets"].keys()
    assert all(inputs(slot) == shared for slot in ref["roster"].values())
    assert shared.isdisjoint(key(x) for x in ref["tests"].values())


def test_capacity_draws_are_shared_across_fits_and_disjoint_across_epochs():
    g = studies.graph()
    cap = g["studies"]["capacity"]
    runs = [r["run"] for r in cap["roster"].values()]
    epochs = g["training_inputs"][runs[0]]
    assert all(g["training_inputs"][run] == epochs for run in runs)
    assert len(epochs) == 16 and len({k for epoch in epochs for k in epoch}) == 64
    for i, epoch in enumerate(epochs):
        splits = [g["datasets"][k] for k in epoch]
        assert [s["seed"] for s in splits] == [3000 + j + i * 100_000 for j in range(4)]
        assert [s["pairs"] for s in splits] == [32, 128, 512, 1024]
    collision = studies.Split("test", 103000, 8, 8, 8192, 32, 65536)
    with pytest.raises(ValueError, match="epoch seed"):
        studies.graph(additional_tests={"capacity": {"collision": collision}})


def test_paper_matrix_and_workload_controls():
    from itertools import product

    g = studies.graph()
    ref, capacity = (g["studies"][s] for s in ("reference", "capacity"))
    assert len(ref["roster"]) == 12 and len(capacity["roster"]) == 9
    assert len(ref["cases"]) == 42 and len(capacity["cases"]) == 171
    selected = {(slot["config"], slot["seed"]) for study in (ref, capacity) for slot in study["roster"].values()}
    assert len(selected) == 15
    conditions = {(s["length"], s["pairs"]) for s in capacity["tests"].values()}
    usual = set(product((4096, 8192, 16384, 32768), (32, 128, 512, 1024)))
    assert conditions == usual | {(32768, k) for k in (2048, 4096, 8192)}
    assert len({s["seed"] for s in capacity["tests"].values()}) == 19
    assert {(s["length"], s["pairs"]) for s in capacity["validation"].values()} == {
        (8192, k) for k in (32, 128, 512, 1024)
    }
    assert all(s["split"] == "test" for s in capacity["tests"].values())
    assert sum(c["split"]["pairs"] > 1024 for c in capacity["cases"].values()) == 27
    assert all(s["examples"] == 500 for s in (*capacity["tests"].values(), *capacity["validation"].values()))
    members = set()
    for slot in capacity["roster"].values():
        run = g["runs"][slot["run"]]
        assert run["recipe"]["steps_per_epoch"] == 1024 and run["recipe"]["epochs"] == 16
        assert run["recipe"]["lr"] == 0.001 and run["recipe"]["updates"] == 16384
        assert run["train"]["vocab"] == 65536
        assert [(s["length"], s["pairs"], s["examples"], s["batch"]) for s in run["train"]["segments"]] == [
            (8192, load, 2048, 8) for load in (32, 128, 512, 1024)
        ]
        mixer = run["model"]["blocks"][1]
        assert (run["model"]["width"], mixer["heads"], mixer["dv"]) == (128, 2, 64)
        if mixer["method"] == "fsla":
            route = mixer["routing"]
            members.add((tuple(route["widths"]), len(route["read"])))
    assert members == {((w,) * 4, 1) for w in (4, 8, 16)}
    assert {slot["config"] for slot in capacity["roster"].values()} == {
        "alt-4-g1", "alt-8-g1", "alt-16-g1",
    }
    adjusted = studies.graph(capacity_batch=16, capacity_examples=64)
    alt = adjusted["studies"]["capacity"]
    assert len(alt["roster"]) == 9 and len(alt["cases"]) == 171
    assert all(s["examples"] == 64 for s in (*alt["tests"].values(), *alt["validation"].values()))
    assert all(adjusted["runs"][s["run"]]["recipe"]["updates"] == 512 * 16 for s in alt["roster"].values())
    assert adjusted["studies"]["reference"] == ref
    assert evidence.accuracy({"correct": 0, "total": 0}) is None


def test_all_mqar_fsla_factors_alternate_entmax_two_and_softmax():
    g = studies.graph()
    sparse = {"type": "EntmaxActivation", "alpha": 2.0}
    dense = {"type": "SoftmaxActivation"}
    for name in ("reference", "capacity", "device"):
        seen = False
        for slot in g["studies"][name]["roster"].values():
            mixer = g["runs"][slot["run"]]["model"]["blocks"][1]
            if mixer["method"] != "fsla":
                assert "initialization" not in mixer
                continue
            seen = True
            route = mixer["routing"]
            assert route["write"]["levels"] == [sparse, dense, sparse, dense]
            assert all(term["levels"] == [dense, sparse, dense, sparse] for term in route["read"])
            if name == "reference":
                assert route["widths"] == [16] * 4 and len(route["read"]) == 1
                assert "initialization" not in mixer
            else:
                assert len(route["read"]) == 1 and "initialization" not in mixer
        assert seen


def test_qualification_runfiles_and_shared_parameter_export(tmp_path):
    from pathlib import Path

    from fsla_bench.train.mqar import staged

    resolved = studies.matrix()
    study = resolved["studies"]["device"]
    run = next(iter(study["roster"].values()))["run"]
    spec = resolved["runs"][run]
    task = staged(Path("train").glob("data.*.pt"))
    for split in (*spec["train"]["segments"], *study["tests"].values()):
        for got, expected in zip(task.data(split), generate(split), strict=True):
            assert torch.equal(got.long(), expected)
    smoke = resolved["studies"]["smoke"]
    model, _ = checkpoint.construct(resolved["runs"][next(iter(smoke["roster"].values()))["run"]])
    descriptor = checkpoint.save(tmp_path / "weights.pt", checkpoint.portable_state(model))
    state = checkpoint.load(tmp_path / "weights.pt", descriptor)
    assert state["lm_head.weight"] is state["backbone.embeddings.word_embeddings.weight"]


def test_score_groups_preserve_case_identity_and_selection_boundary():
    graph = studies.graph()
    validations = graph["validations"]
    studies_ = graph["studies"]
    groups = graph["score_groups"]
    validation_groups = groups["validate"]
    assert sorted(case for members in validation_groups.values() for case in members) == sorted(validations)
    for run, members in validation_groups.items():
        assert {validations[case]["run"] for case in members} == {run}
        assert {validations[case]["split"]["split"] for case in members} == {"validation"}

    cases = {f"{study}.{case}": fields for study, spec in studies_.items() for case, fields in spec["cases"].items()}
    eval_groups = groups["evaluate"]
    assert sorted(case for members in eval_groups.values() for case in members) == sorted(cases)
    for group, members in eval_groups.items():
        study = group.split(".")[0]
        assert all(case.startswith(study + ".") for case in members)
        assert len({(cases[case]["config"], cases[case]["seed"]) for case in members}) == 1
        assert {cases[case]["split"]["split"] for case in members} == {"test"}
        if study == "capacity":
            length = int(group.rsplit(".t", 1)[1])
            assert {cases[case]["split"]["length"] for case in members} == {length}
    scientific_runs = {slot["run"] for name in ("reference", "capacity") for slot in studies_[name]["roster"].values()}
    assert len(validation_groups.keys() & scientific_runs) == 21
    assert sum(group.startswith("reference.") for group in eval_groups) == 6
    assert sum(group.startswith("capacity.") for group in eval_groups) == 36
