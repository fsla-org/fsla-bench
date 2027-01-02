"""One label per fit, held-out observation, selection and table. Pinned readers have no edges to producers."""
load("@bench_env//:flags.bzl", "VENV")
load("@bench_groups//:groups.bzl", "DRAW", "LEARNING", "PINS", "WEIGHTS")
load("@fsla_devtools//bazel:defs.bzl", "cell", "device_routing", "device_session", "store_samples", "timing_entry")
load("//bazel:defs.bzl", "descriptor", "device_step", "evidence", "host_step", "score_member", "timing_bundle", "training_data")

load("//measure:policy.bzl", "ACTIONS", "PROCESSES", "REPS", "ROUNDS", "TIMING_NEEDS")

_ROOT = ["//fsla_bench:__init__.py", "//fsla_bench/train:__init__.py", "//fsla_bench/train:identity.py"]
_HOST = dict(venv = VENV, worker = "fsla_bench.train.host", sources = _ROOT + ["//fsla_bench/train:host.py", "//fsla_bench/train:evidence.py"])
_RUNS = LEARNING["runs"]
_STUDIES = LEARNING["studies"]
_MANUAL = ["manual", "training"]

_DATA = {json.encode(split): "//train:data." + digest for digest, split in LEARNING["datasets"].items()}

def _datasets_impl(name, visibility):
    for digest, split in LEARNING["datasets"].items():
        training_data(
            name = name + "." + digest,
            spec = json.encode(split),
            sources = _ROOT + ["//fsla_bench/train:dataset.py"],
            tags = _MANUAL,
            venv = VENV,
            visibility = visibility,
        )
    study = _STUDIES["device"]
    spec = _RUNS[study["roster"].values()[0]["run"]]
    native.filegroup(
        name = name + ".qualification",
        srcs = [_DATA[json.encode(x)] for x in spec["train"]["segments"] + study["tests"].values()],
        tags = _MANUAL,
        visibility = visibility,
    )

datasets = macro(implementation = _datasets_impl)

def _inputs(request, spec):
    if request["stage"] == "score":
        splits = {json.encode(case["split"]): case["split"] for case in request["cases"].values()}
        return splits.values()
    if request["stage"] != "fit":
        return [request["split"]]
    stop = spec["recipe"]["stop"]
    epochs = LEARNING["training_inputs"][request["run"]]
    steps = spec["recipe"]["steps_per_epoch"]
    if len(epochs) > 1:
        epochs = epochs[request["start"] // steps:(request["end"] - 1) // steps + 1]
    draws = [LEARNING["datasets"][digest] for epoch in epochs for digest in epoch]
    return draws + (stop["validation"].values() if stop else [])

def _records(names):
    refs = {}
    for name in names:
        if name in PINS:
            pin = PINS[name]
            run = pin["run"]
            base = "@training_data//:records/fsla_bench/train/" + name + "/" + run
            refs[base + ".json"] = name + "|" + run + "|record"
            if not pin.get("error"):
                refs[base + "/output.json"] = name + "|" + run + "|output"
    return refs

_SCREEN = ["//fsla_bench/measure/tests:layer_reference.py", "//fsla_bench/measure:__init__.py", "//fsla_bench/measure/tests:__init__.py", "//fsla_bench/measure/tests:linear_reference.py"]

def _layer_files(spec):
    if spec["device"] == "cpu":
        return ["//fsla_bench/train:reference.py"]
    return [] if spec["model"]["blocks"][1]["method"] == "fsla" else ["//fsla_bench:layers.py"]

def _worker(name, request, spec, before, timeout_s = 360):
    native = spec["model"]["blocks"][1]["method"] == "fsla"
    modules = ["loop", "mqar", "model", "checkpoint"]
    worker = "checkpoint"
    if request["stage"] in ("routing", "replay"):
        modules.append("learned")
    if request["stage"] == "score":
        worker = "score"
        modules.append(worker)
    gpu = spec["device"] == "cuda"
    step = device_step if gpu else host_step
    step(
        name = name,
        venv = VENV,
        worker = "fsla_bench.train." + worker,
        spec = json.encode(request),
        before = before,
        sources = _ROOT + _layer_files(spec) + ["//fsla_bench/train:" + m + ".py" for m in modules] + (_SCREEN if request["stage"] in ("routing", "replay") else []),
        datasets = [_DATA[json.encode(x)] for x in _inputs(request, spec)],
        native = ["@candidate//:tree"] if native else [],
        tags = _MANUAL + (["gpu"] if gpu else []),
        **(device_routing(name, TIMING_NEEDS, timeout_s) if gpu else {})
    )

def _publish(name, source, visibility):
    evidence(
        name = name + ".sample",
        spec = json.encode(dict(stage = "sample", target = name)),
        before = source,
        tags = _MANUAL,
        **_HOST
    )
    store_samples(
        name = name,
        samples = [":" + name + ".sample"],
        release = name.startswith("fit."),
        venv = VENV,
        tags = ["training"],
        visibility = visibility,
    )

def _fit_impl(name, visibility, chunk_epochs, timeout_s):
    if chunk_epochs < 1 or timeout_s < 1:
        fail("training chunks need positive epoch counts and timeouts")
    for run, spec in _RUNS.items():
        target = name + "." + run
        before = None
        total = spec["recipe"]["updates"]
        stride = spec["recipe"]["steps_per_epoch"] * chunk_epochs if spec["recipe"]["stop"] else 4
        for start in range(0, total, stride):
            end = min(total, start + stride)
            label = target + ".step" + str(end)
            _worker(label, dict(stage = "fit", run = run, spec = spec, start = start, end = end), spec, before, timeout_s if spec["recipe"]["stop"] else 360)
            before = ":" + label
        _publish(target, before, visibility)

fit = macro(implementation = _fit_impl, attrs = {
    "chunk_epochs": attr.int(mandatory = True, configurable = False),
    "timeout_s": attr.int(mandatory = True, configurable = False),
})

def _weights(target):
    return "@bench_groups//:" + target if target in WEIGHTS["assets"] else None

def _winner(study, fields):
    key = study + "." + fields["config"] + "." + str(fields["seed"])
    return _weights(WEIGHTS["selected"].get(key))

def _score_group(label, before, request, spec, visibility):
    _worker(label + ".scores", dict(request, stage = "score"), spec, before)
    for case in request["cases"]:
        score_member(name = case, group = ":" + label + ".scores", tags = _MANUAL)
        _publish(case[:-len(".observation")], ":" + case, visibility)

def _score_cases(name, entries):
    return {
        name + "." + case + ".observation": dict(split = fields["split"], window = fields["window"])
        for case, fields in entries.items()
    }

def _validate_impl(name, visibility):
    for run, members in LEARNING["score_groups"]["validate"].items():
        label = name + "." + run
        entries = {case: LEARNING["validations"][case] for case in members}
        target = "fit." + run
        evidence(
            name = label + ".input",
            spec = json.encode(dict(stage = "validation_input", target = target, identity = entries.values()[0]["identity"])),
            records = _records([target]),
            weights = _weights(target),
            tags = _MANUAL,
            **_HOST
        )
        request = dict(kind = "validate", spec = _RUNS[run], cases = _score_cases(name, entries))
        _score_group(label, ":" + label + ".input", request, _RUNS[run], visibility)

validate = macro(implementation = _validate_impl)

def _offline_impl(name, visibility):
    for study, desc in _STUDIES.items():
        inputs = []
        for slot in desc["roster"].values():
            run = slot["run"]
            inputs.append("fit." + run)
            inputs += ["validate." + run + "." + c for c in desc["validation"]]
        report = name == "report"
        if report:
            inputs += [prefix + "." + study + "." + c for c in desc["cases"]
                       for prefix in ["evaluate", "routing", "learned_session", "learned_memory"]]
        # Selection has no test inputs, even in its request file.
        fields = {k: v for k, v in desc.items() if k != "cases" and (report or k not in ("tests", "comparisons"))}
        evidence(
            name = name + "." + study,
            selected = ":select." + study if report else None,
            spec = json.encode(dict(stage = name, study = fields, name = study)),
            records = _records(inputs),
            visibility = visibility,
            **(_HOST | {"sources": _HOST["sources"] + [
                "//fsla_bench/train:cost.py",
                "//fsla_bench/report:__init__.py",
                "//fsla_bench/report:forward.py",
                "//fsla_bench/measure:__init__.py",
                "//fsla_bench/measure:forward.py",
                "//fsla_bench/measure:groups.py",
            ]} if report else _HOST)
        )

offline = macro(implementation = _offline_impl)

def _evaluate_impl(name, visibility):
    cases = {study + "." + case: fields for study, desc in _STUDIES.items() for case, fields in desc["cases"].items()}
    inputs = {}
    for group, members in LEARNING["score_groups"]["evaluate"].items():
        study = group.split(".")[0]
        fields = cases[members[0]]
        source = name + "." + study + "." + fields["config"] + "." + str(fields["seed"]) + ".input"
        if source not in inputs:
            evidence(
                name = source,
                spec = json.encode(dict(stage = "test_input", config = fields["config"], seed = fields["seed"])),
                selected = ":select." + study,
                weights = _winner(study, fields),
                tags = _MANUAL,
                **_HOST
            )
            inputs[source] = True
        entries = {case: cases[case] for case in members}
        request = dict(kind = "evaluate", options = fields["options"], cases = _score_cases(name, entries))
        _score_group(name + "." + group, ":" + source, request, fields["options"].values()[0], visibility)

evaluate = macro(implementation = _evaluate_impl)

def _observe_impl(name, visibility):
    for study, desc in _STUDIES.items():
        for case, fields in desc["cases"].items():
            label = name + "." + study + "." + case
            evidence(
                name = label + ".input",
                spec = json.encode(dict(stage = "test_input", config = fields["config"], seed = fields["seed"])),
                selected = ":select." + study,
                weights = _winner(study, fields),
                tags = _MANUAL,
                **_HOST
            )
            spec = fields["options"].values()[0]
            _worker(label + ".observation", dict(fields, stage = name), spec, ":" + label + ".input")
            _publish(label, ":" + label + ".observation", visibility)

observe = macro(implementation = _observe_impl)

def _learned_impl(name, visibility):
    for study, desc in _STUDIES.items():
        for case, fields in desc["cases"].items():
            spec = fields["options"].values()[0]
            if spec["device"] != "cuda":
                continue
            key = study + "." + case
            target = "routing." + key
            label = name + "." + key
            is_native = spec["model"]["blocks"][1]["method"] == "fsla"
            evidence(
                name = label + ".reference",
                selected = ":select." + study,
                spec = json.encode(dict(fields, stage = "workload", target = target)),
                records = _records([target]),
                tags = _MANUAL,
                **_HOST
            )
            evidence(
                name = label + ".checkpoint",
                selected = ":" + label + ".reference",
                spec = json.encode(dict(stage = "replay_checkpoint")),
                weights = _winner(study, fields),
                tags = _MANUAL,
                **_HOST
            )
            _worker(label + ".operand", dict(fields, stage = "replay"), spec, ":" + label + ".checkpoint")
            modules = ["learned", "loop", "checkpoint", "model"]
            timing_bundle(
                name = label + ".bundle",
                layout = {":" + label + ".operand": "input.pt", ":" + label + ".reference": "observation.json"},
                data = _ROOT + _SCREEN + _layer_files(spec) + ["//fsla_bench/train:" + m + ".py" for m in modules] + (["@candidate//:tree"] if is_native else []),
                binds = ["fsla_bench.train.learned"],
                tags = _MANUAL,
            )
            pin = PINS.get(target, {}).get("run")
            descriptor(
                name = label + ".description",
                value = json.encode(dict(name = key, data = "fsla_bench.train.learned:cell",
                                         params = dict(case = target, seed = fields["split"]["seed"]), draw = DRAW)),
                tags = _MANUAL,
            )
            cell(name = label + ".cell", src = ":" + label + ".description", tags = _MANUAL)
            timing_entry(
                name = label,
                cells = [":" + label + ".cell"],
                bundle = ":" + label + ".bundle",
                executor = "fsla_bench.train.learned:timed",
                params = json.encode(dict(run = pin, native = "../" + Label("@candidate//:tree").repo_name + "/tree/_main" if is_native else None)),
                tags = _MANUAL,
                visibility = visibility,
            )

learned = macro(implementation = _learned_impl)

def _cost_impl(name, visibility):
    for study, desc in _STUDIES.items():
        for case, fields in desc["cases"].items():
            spec = fields["options"].values()[0]
            if spec["device"] == "cuda":
                key = study + "." + case
                device_session(
                    name = name + "." + key,
                    entries = [":learned." + key],
                    needs = TIMING_NEEDS,
                    timeout_s = 360,
                    memory = name == "learned_memory",
                    processes_per_member = PROCESSES,
                    rounds = ROUNDS,
                    reps = REPS,
                    actions = ACTIONS,
                    venv = VENV,
                    visibility = visibility,
                )

cost = macro(implementation = _cost_impl)
