"""Resolve the pinned recipe without collecting device evidence."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from zoology.experiments.mqar_example_configs import original_mqar_configs as original

from fsla_bench.train import checkpoint, evidence, loop, mqar, studies
from fsla_bench.train.model import Backbone


def test_reference_resolves_zoology_declarations():
    configs = [x for x in original.configs if x.model.name == "attention"]
    pinned = configs[0]
    data = pinned.data
    resolved = studies.matrix()
    ref = resolved["studies"]["reference"]
    assert ref["rates"] == sorted({x.learning_rate for x in configs})
    assert ref["seeds"][0] == pinned.seed
    assert len(set(ref["seeds"])) == len(ref["seeds"])
    assert {resolved["runs"][x["run"]]["model"]["width"] for x in ref["roster"].values()} == {
        x.model.d_model for x in configs
    }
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
    for width in (32, 64, 128):
        expected = next(c.model for c in configs if c.model.d_model == width)
        conv, mha = expected.sequence_mixer.kwargs["configs"]
        for method in ("fsla", "fa4", "fla"):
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
    split = studies.Split("test", 601, 7, 3, 96, 11, 32768)
    original_graph = studies.graph()
    expanded = studies.graph(additional_tests={"pilot": {"different-load": split}})
    assert original_graph["runs"] == expanded["runs"]
    assert original_graph["validations"] == expanded["validations"]
    prior = original_graph["studies"]["pilot"]
    current = expanded["studies"]["pilot"]
    assert evidence.select(prior, {}) == evidence.select(current, {})
    case = current["cases"]["fa4.123.different-load"]
    assert case["options"] == prior["cases"]["fa4.123.standard"]["options"]
    assert case["split"]["length"] == 96 and case["split"]["pairs"] == 11
    for bad in (replace(split, vocab=8192), replace(split, split="train"), replace(split, seed=302)):
        with pytest.raises(ValueError, match="incompatible"):
            studies.matrix(additional_tests={"pilot": {"invalid": bad}})
    with pytest.raises(ValueError):
        studies.matrix(additional_tests={"pilot": {"standard": split}})
    with pytest.raises(ValueError):
        studies.matrix(additional_tests={"pilot": {"bad/name": split}})


def test_long_context_inherits_recipe(monkeypatch):
    monkeypatch.setattr(studies, "RATES", [0.002])
    resolved = studies.matrix()
    recipes = []
    for name in ("reference", "pilot", "capacity"):
        study = resolved["studies"][name]
        assert study["rates"] == [0.002]
        run = next(iter(study["roster"].values()))["run"]
        recipe = deepcopy(resolved["runs"][run]["recipe"])
        for k in ("steps_per_epoch", "updates"):
            del recipe[k]
        del recipe["stop"]["validation"]
        recipes.append(recipe)
    assert recipes[0] == recipes[1] == recipes[2]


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
    a = checkpoint.measure(spec, "fit", mqar, {"start": 0, "end": 2}, {}, tmp_path / "first")
    assert "resume" in a and "artifact" not in a
    b = checkpoint.measure(spec, "fit", mqar, {"start": 2, "end": 4}, {}, tmp_path / "early", tmp_path / "first")
    assert b["step"] == 4 and "artifact" in b
    assert [s["examples"] for s in b["history"]] == [2, 1, 2, 1]
    assert b["history"][2]["lr"] == pytest.approx(0.01 * (1 + np.cos(np.pi / 4)) / 2)
    c = checkpoint.measure(spec, "fit", mqar, {"start": 4, "end": 8}, {}, tmp_path / "last", tmp_path / "early")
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
    counts = mqar.score(model, split, 4096, device)["all"]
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
