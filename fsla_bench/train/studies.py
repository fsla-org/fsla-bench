"""Expand the learning studies on the same pinned host interpreter as the timing matrix."""

import math
from dataclasses import asdict, dataclass, replace
from itertools import product

from fsla_bench.train.identity import canonical, key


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
            self.split not in ("train", "validation", "test")
            or self.generator != "zoology.multiquery_ar/v2"
            or self.labels != "designated-query"
            or self.passes != 1
            or self.length % 2
            or not 0 < self.pairs * 4 <= self.length < self.vocab
            or self.power_a <= 0
            or not 0 < self.batch <= self.examples
            or self.examples % self.batch
            or self.seed < 0
            or not math.isfinite(self.power_a)
        ):
            raise ValueError(f"invalid single-pass MQAR split {self}")


@dataclass(frozen=True)
class Recipe:
    seed: int
    shuffle_seed: int
    lr: float
    updates: int
    accumulation: int = 1
    clip: float = 1.0
    optimizer: str = "AdamW"
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    schedule: str = "constant"
    precision: str = "fp32-master"
    scaler: bool = False

    def __post_init__(self):
        if (
            min(self.updates, self.accumulation, self.lr, self.clip, self.eps) <= 0
            or min(self.seed, self.shuffle_seed) < 0
            or not all(math.isfinite(x) for x in (self.lr, self.eps, self.clip, self.weight_decay))
            or len(self.betas) != 2
            or not all(0 <= b < 1 for b in self.betas)
            or self.weight_decay < 0
            or self.optimizer != "AdamW"
            or self.schedule != "constant"
            or self.scaler
            or self.precision != "fp32-master"
        ):
            raise ValueError("invalid update recipe")


def routing(widths, terms, dense, gain=4.0, bias=False):
    def term(write):
        levels = [
            {"type": "SoftmaxActivation"}
            if dense or i % 2 == int(write)
            else {"type": "EntmaxActivation", "alpha": 1.5}
            for i in range(len(widths))
        ]
        return {"type": "RoutingTerm", "levels": levels, "gain": True}

    return {
        "type": "Routing",
        "widths": list(widths),
        "write": term(True),
        "read": [term(False) for _ in range(terms)],
        "gain_bias_init": gain,
        "bias": bias,
    }


def model(method, width, heads, dv, route=None):
    if (
        any(type(v) is not int for v in (width, heads, dv))
        or min(width, heads, dv) < 1
        or method not in ("attention", "linear", "fsla")
    ):
        raise ValueError("invalid projection geometry or method")
    mixer = {"method": method, "heads": heads, "dv": dv, "dtype": "bf16"}
    if method == "fsla":
        if not route or route["type"] != "Routing" or not route["read"] or not route["widths"]:
            raise ValueError("missing routing")
        widths = route["widths"]
        if (
            any(type(w) is not int or w < 2 for w in widths)
            or type(route["bias"]) is not bool
            or any(
                t["type"] != "RoutingTerm" or len(t["levels"]) != len(widths) or type(t["gain"]) is not bool
                for t in [route["write"], *route["read"]]
            )
        ):
            raise ValueError("invalid routing dimensions or gain")
        for side, term in enumerate([route["write"], *route["read"]]):
            for op in term["levels"]:
                if (
                    op["type"] == "SoftmaxActivation"
                    or (side and op["type"] == "tied")
                    or (op["type"] == "EntmaxActivation" and 1 < op["alpha"] <= 2)
                ):
                    continue
                raise ValueError("invalid activation")
        mixer.update(routing=route, slots=math.prod(widths))
    elif route is not None:
        raise ValueError("routing belongs to FSLA")
    else:
        mixer.update(
            dk=dv,
            bias=False,
            implementation="torch-sdpa" if method == "attention" else "elu-prefix",
            causal=True,
            dropout=0.0,
        )
        if method == "linear":
            mixer.update(normalize=True, epsilon=1e-6, chunk=128)
    return {
        "width": width,
        "backbone": "zoology-prenorm/v1",
        "initialization": "torch-default-tied-embedding",
        "blocks": [{"method": "base-conv", "kernel": 3}, mixer],
        "dropout": 0.0,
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


def matrix():
    runs, names, studies = {}, {}, {}

    def study(name, models, data, seeds, rates, steps, window, device, extrapolate=False):
        valid = replace(data, split="validation", seed=data.seed + 1)
        tests = {"standard": replace(data, split="test", seed=data.seed + 2)}
        if extrapolate:
            tests["extrapolation"] = replace(tests["standard"], length=2 * data.length, seed=data.seed + 3)
        roster = {}
        for config, spec in models.items():
            for seed, lr in product(seeds, rates):
                recipe = Recipe(seed, seed + 1000, lr, steps)
                fit = {
                    "schema": "fit/v1",
                    "model": spec,
                    "train": asdict(data),
                    "recipe": asdict(recipe),
                    "effective_batch": data.batch * recipe.accumulation,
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
                if models[a]["blocks"][1]["method"] == "fsla" and (models[b]["blocks"][1]["method"] != "fsla" or a < b)
            ],
            "roster": roster,
            "seeds": seeds,
            "rates": rates,
            "window": window,
            "validation": {"standard": asdict(valid)},
            "tests": {k: asdict(v) for k, v in tests.items()},
            "selection": "mean-condition-seed-accuracy/lower-lr",
            "metric": "joint-query-counts/v1",
        }

    smoke = Split("train", 101, 4, 2, 16, 2, 32)
    study("smoke", {"attention": model("attention", 16, 2, 8)}, smoke, [7], [0.01], 8, 8, "cpu")
    controls = {m: model(m, 128, 4, 64) for m in ("attention", "linear")}
    variants = {
        f"{'dense' if dense else 'alt'}-{w}-g{g}": model("fsla", 128, 4, 64, routing([w] * 4, g, dense))
        for w, g, dense in product((8, 16), (1, 4), (True, False))
    }
    small = controls | {"alt-16-g4": variants["alt-16-g4"]}
    study("device", small, Split("train", 201, 4, 1, 128, 8, 256), [7], [0.003], 4, 4096, "cuda")
    pilot = Split("train", 301, 8, 1, 8192, 128, 32768)
    study("pilot", small, pilot, [7], [0.001], 8, 4096, "cuda", True)
    study("capacity", controls | variants, pilot, [7, 13, 29], [0.0003, 0.001], 8, 4096, "cuda", True)
    return {"runs": runs, "studies": studies}


def graph():
    """Materialize relations separately. One validation case can serve several studies."""
    import json

    result = json.loads(canonical(matrix()))
    valid = {}
    for _name, study in result["studies"].items():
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
                cases[f"{config}.{seed}.{condition}"] = {
                    "config": config,
                    "seed": seed,
                    "options": options,
                    "split": split,
                    "window": study["window"],
                }
        study["cases"] = cases
    result["validations"] = valid
    return result
