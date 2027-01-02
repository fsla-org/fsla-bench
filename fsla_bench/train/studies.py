"""Expand the learning studies on the same pinned host interpreter as the timing matrix."""

import math
import re
from dataclasses import asdict, dataclass, replace
from itertools import product

from fsla_bench.train.identity import canonical, epoch_segments, key


@dataclass(frozen=True)
class Split:
    split: str
    seed: int
    examples: int
    batch: int
    length: int
    pairs: int
    vocab: int
    generator: str = "zoology.multiquery_ar/v2"
    power_a: float = 0.01
    random_non_queries: bool = True
    passes: int = 1
    labels: str = "designated-query"

    def __post_init__(self):
        if (
            any(type(x) is not int for x in (self.seed, self.batch, self.examples, self.length, self.pairs, self.vocab))
            or self.split not in ("train", "validation", "test")
            or self.generator != "zoology.multiquery_ar/v2"
            or self.labels != "designated-query"
            or type(self.random_non_queries) is not bool
            or type(self.power_a) not in (int, float)
            or type(self.passes) is not int or self.passes != 1
            or self.length % 2
            or not 0 < self.pairs * 4 <= self.length < self.vocab
            or self.power_a <= 0
            or not 0 < self.batch <= self.examples
            or self.seed < 0
            or not math.isfinite(self.power_a)
        ):
            raise ValueError(f"invalid single-pass MQAR split {self}")


# Resolved by the pinned Zoology loader from DataConfig.seed=123. The graph interpreter
# is standard-library only. The recipe test regenerates these draws and the LR grid.
TRAIN = (
    (64, 4, 100000, 843828734),
    (128, 8, 20000, 914636141),
    (256, 16, 20000, 1228959102),
    (256, 32, 20000, 1840268610),
    (256, 64, 20000, 974319580),
)
EVAL = (
    (64, 4, 2967327842, 4212350166),
    (64, 8, 2367878886, 3912390369),
    (64, 16, 3088727057, 2941321312),
    (128, 32, 3090095699, 2489768049),
    (256, 64, 4256823402, 4213070462),
    (512, 128, 3964712059, 2748567599),
    (1024, 256, 3350193721, 3831615561),
)
RATES = [0.001, 0.0031622776601683794]


def routing(widths, terms, *, bias=False):
    def term(write):
        levels = [
            {"type": "SoftmaxActivation"}
            if i % 2 == int(write)
            else {"type": "EntmaxActivation", "alpha": 2.0}
            for i in range(len(widths))
        ]
        return {"type": "RoutingTerm", "levels": levels, "gain": True}

    return {
        "type": "Routing",
        "widths": list(widths),
        "write": term(True),
        "read": [term(False) for _ in range(terms)],
        "gain_bias_init": None,
        "bias": bias,
    }


def model(method, width, heads, dv, route=None, *, length=1024):
    if (
        any(type(v) is not int for v in (width, heads, dv))
        or min(width, heads, dv) < 1
        or method not in ("cpu-reference", "fa4", "fsla")
    ):
        raise ValueError("invalid projection geometry or method")
    mixer = {"method": method, "heads": heads, "dv": dv, "dtype": "bf16"}
    if method == "fsla":
        if not route or route["type"] != "Routing" or not route["read"] or not route["widths"]:
            raise ValueError("missing routing")
        mixer.update(routing=route, slots=math.prod(route["widths"]), implementation="fsla.FSLA")
    elif route is not None:
        raise ValueError("routing belongs to FSLA")
    else:
        mixer.update(
            dk=dv,
            bias=False,
            implementation={
                "cpu-reference": "cpu-causal-softmax",
                "fa4": "flash_attn.cute.interface.flash_attn_func",
            }[method],
            causal=True,
            dropout=0.0,
        )
    return {
        "width": width,
        "backbone": "zoology.LanguageModel",
        "initialization": "zoology-tied-normal-0.02",
        "blocks": [{"method": "base-conv", "kernel": 3, "l_max": length}, mixer],
        "embed_dropout": 0.1,
        "resid_dropout": 0.0,
        "drop_path": 0.0,
        "residual": "fp32",
        "loss": "fp32",
    }


def register(runs, names, config, fit):
    identity = key(fit)
    run = names.setdefault(identity, config + "-" + identity[:16])
    if run in runs and canonical(runs[run]) != canonical(fit):
        raise ValueError("fit label collision")
    runs[run] = fit
    return identity, run


CAPACITY_BATCH = 8
CAPACITY_EXAMPLES = 500
LOADS = (32, 128, 512, 1024)
LENGTHS = (4096, 8192, 16384, 32768)
HIGH_LOADS = (2048, 4096, 8192)


def matrix(*, additional_tests=None, capacity_batch=CAPACITY_BATCH, capacity_examples=CAPACITY_EXAMPLES):
    if capacity_batch not in (8, 16) or type(capacity_batch) is not int:
        raise ValueError("capacity batch must be 8 or 16")
    runs, names, studies = {}, {}, {}

    def study(name, models, data, validation, tests, seeds, rates, epochs, device, *, early=False, epoch_seed_stride=0):
        extra = (additional_tests or {}).get(name, {})
        if tests.keys() & extra.keys():
            raise ValueError("duplicate test condition")
        tests = tests | extra
        splits = [*data, *validation.values(), *tests.values()]
        if (
            not data or not validation or not tests
            or any(not isinstance(x, Split) for x in splits)
            or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", k)
                   for k in (*validation, *tests))
            or any(x.split != "train" for x in data)
            or any(x.split != "validation" for x in validation.values())
            or any(x.split != "test" for x in tests.values())
            or len({x.seed for x in splits}) != len(splits)
            or len({x.vocab for x in splits}) != 1
        ):
            raise ValueError("incompatible split, seed, condition name or vocabulary")
        train = {"vocab": data[0].vocab, "segments": [asdict(x) for x in data]}
        if epoch_seed_stride:
            train["epoch_seed_stride"] = epoch_seed_stride
            seen = {s.seed for s in splits}
            for epoch in range(1, epochs):
                for draw in epoch_segments(train, epoch):
                    if draw["seed"] in seen or not 0 <= draw["seed"] < 2**32:
                        raise ValueError("overlapping or invalid epoch seed")
                    seen.add(draw["seed"])
        steps = sum(math.ceil(x.examples / x.batch) for x in data)
        valid = {k: asdict(v) for k, v in validation.items()}
        roster = {}
        for config, spec in models.items():
            for seed, lr in product(seeds, rates):
                recipe = {
                    "seed": seed,
                    "lr": lr,
                    "epochs": epochs,
                    "steps_per_epoch": steps,
                    "updates": epochs * steps,
                    "optimizer": "AdamW",
                    "weight_decay": 0.1,
                    "schedule": "CosineAnnealingLR",
                    "eta_min": 0.0,
                    "precision": "fp32-master",
                    "stop": {"metric": "valid/accuracy", "threshold": 0.99, "validation": valid} if early else None,
                }
                fit = {
                    "schema": "fit/v2",
                    "model": spec,
                    "train": train,
                    "recipe": recipe,
                    "device": device,
                }
                identity, run = register(runs, names, config, fit)
                if identity in roster:
                    raise ValueError("duplicate study slot")
                roster[identity] = {"config": config, "run": run, "seed": seed, "lr": lr}
        studies[name] = {
            "schema": "study/v1",
            "comparisons": [
                [a, b]
                for a, b in product(sorted(models), repeat=2)
                if models[a]["width"] == models[b]["width"]
                and models[a]["blocks"][1]["method"] == "fsla"
                and (models[b]["blocks"][1]["method"] != "fsla" or a < b)
            ],
            "roster": roster,
            "seeds": seeds,
            "rates": rates,
            "window": 4096,
            "validation": valid,
            "tests": {k: asdict(v) for k, v in tests.items()},
            "selection": "mean-condition-seed-accuracy/lower-lr",
            "metric": "joint-query-counts/v1",
        }

    def fixture(name, models, data, rate, epochs, device):
        validation = {"standard": replace(data, split="validation", seed=data.seed + 1)}
        tests = {"standard": replace(data, split="test", seed=data.seed + 2)}
        study(name, models, [data], validation, tests, [7], [rate], epochs, device)

    def experiment(name, models, train, validation, tests, *, rates, epochs, epoch_seed_stride=0):
        study(
            name, models, train, validation, tests, [123, 124, 125], rates, epochs, "cuda",
            early=True, epoch_seed_stride=epoch_seed_stride,
        )

    smoke = Split("train", 101, 4, 2, 16, 2, 32)
    fixture("smoke", {"cpu-reference": model("cpu-reference", 16, 2, 8, length=16)}, smoke, 0.01, 4, "cpu")
    train = [Split("train", seed, count, 256, length, pairs, 8192) for length, pairs, count, seed in TRAIN]
    validation = {f"kv{k}": Split("validation", seed, 1000, 32, t, k, 8192) for t, k, seed, _ in EVAL}
    held = {f"kv{k}": Split("test", seed, 1000, 32, t, k, 8192) for t, k, _, seed in EVAL}
    reference = {
        f"{method}-w128": model(method, 128, 2, 64,
                                  routing([16] * 4, 1) if method == "fsla" else None)
        for method in ("fa4", "fsla")
    }
    experiment("reference", reference, train, validation, held, rates=RATES, epochs=32)
    variants = {
        f"alt-{w}-g1": model("fsla", 128, 2, 64, routing([w] * 4, 1), length=max(LENGTHS))
        for w in (4, 8, 16)
    }
    small = {"fa4": reference["fa4-w128"], "alt-16-g1": variants["alt-16-g1"]}
    fixture("device", small, Split("train", 201, 4, 1, 128, 8, 256), 0.003, 1, "cuda")
    long_train = [
        Split("train", 3000 + i, 2048, capacity_batch, 8192, load, 65536)
        for i, load in enumerate(LOADS)
    ]
    long_validation = {
        f"kv{load}": Split("validation", 4000 + i, capacity_examples, capacity_batch, 8192, load, 65536)
        for i, load in enumerate(LOADS)
    }
    long_tests = {
        f"t{length}-kv{load}": Split("test", 5000 + i, capacity_examples, capacity_batch, length, load, 65536)
        for i, (length, load) in enumerate(product(LENGTHS, LOADS))
    }
    for i, load in enumerate(HIGH_LOADS):
        long_tests[f"t32768-kv{load}"] = Split("test", 6000 + i, capacity_examples, capacity_batch, 32768, load, 65536)
    experiment(
        "capacity", variants, long_train, long_validation, long_tests,
        rates=[0.001], epochs=16, epoch_seed_stride=100_000,
    )
    if (additional_tests or {}).keys() - studies.keys():
        raise ValueError("unknown study")
    splits = []
    training_inputs = {}
    for name, run in runs.items():
        train = run["train"]
        epochs = run["recipe"]["epochs"] if "epoch_seed_stride" in train else 1
        draws = [epoch_segments(train, i) for i in range(epochs)]
        training_inputs[name] = [[key(x) for x in draw] for draw in draws]
        splits.extend(x for draw in draws for x in draw)
    for desc in studies.values():
        splits.extend((*desc["validation"].values(), *desc["tests"].values()))
    return {
        "runs": runs, "studies": studies, "training_inputs": training_inputs,
        "datasets": {key(split): split for split in splits},
    }


def graph(**options):
    """Materialize relations separately. One validation case can serve several studies."""
    import json

    result = json.loads(canonical(matrix(**options)))
    valid = {}
    evaluation_groups = {}
    for name, study in result["studies"].items():
        cases = {}
        for identity, slot in study["roster"].items():
            for condition, split in study["validation"].items():
                case = slot["run"] + "." + condition
                entry = {"run": slot["run"], "identity": identity, "split": split, "window": study["window"]}
                if valid.setdefault(case, entry) != entry:
                    raise ValueError("validation label collision")
        for config, seed in product(sorted({s["config"] for s in study["roster"].values()}), study["seeds"]):
            options = {
                k: result["runs"][s["run"]]
                for k, s in study["roster"].items()
                if s["config"] == config and s["seed"] == seed
            }
            for condition, split in study["tests"].items():
                slot = f"{config}.{seed}"
                case = f"{slot}.{condition}"
                group = f"{name}.{slot}"
                if name == "capacity":
                    group += f".t{split['length']}"
                evaluation_groups.setdefault(group, []).append(f"{name}.{case}")
                cases[case] = {
                    "config": config,
                    "seed": seed,
                    "options": options,
                    "split": split,
                    "window": study["window"],
                }
        study["cases"] = cases
    validation_groups = {}
    for case, entry in valid.items():
        validation_groups.setdefault(entry["run"], []).append(case)
    result["validations"] = valid
    result["score_groups"] = {"validate": validation_groups, "evaluate": evaluation_groups}
    return result
