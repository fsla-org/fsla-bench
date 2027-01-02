"""A sequential update or observation, a pinned host transformation, and a local digest import."""
load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "VENV_ATTR", "device_backend", "device_jit", "environment")
load("@rules_cc//cc:find_cc_toolchain.bzl", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

Product = provider(doc = "A verified input or measured product.", fields = {"directory": "the stage's directory"})
ScoreGroup = provider(doc = "Individually addressable score products.", fields = {"members": "observation name to directory"})
Selection = provider(doc = "A frozen decision derived on the host.", fields = {"file": "selection JSON"})

def _request(ctx, spec):
    f = ctx.actions.declare_file(ctx.label.name + ".request.json")
    ctx.actions.write(f, json.encode(spec))
    return f

def _data(ctx):
    env = environment(ctx)
    spec = _request(ctx, json.decode(ctx.attr.spec))
    out = ctx.actions.declare_file(ctx.label.name + ".pt")
    ctx.actions.run(
        executable = env.tool,
        inputs = [env.key, spec] + ctx.files.sources,
        arguments = ["-m", "fsla_bench.train.dataset", spec.path, out.path],
        outputs = [out],
        env = {"PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"},
        mnemonic = "GenerateSplit",
        progress_message = "Generating %{label}",
    )
    return [DefaultInfo(files = depset([out]))]

training_data = rule(implementation = _data, attrs = {
    "venv": VENV_ATTR,
    "sources": attr.label_list(allow_files = True),
    "spec": attr.string(mandatory = True),
})

def _continue(template_ctx, *, input_directories, output_directories, tools, additional_inputs, additional_params):
    """Only a resumable predecessor creates another action on the training platform."""
    prior = input_directories["before"].children
    if not any([f.basename == "resume.pt" for f in prior]):
        return
    directory = output_directories["chunk"]
    record = template_ctx.declare_file("record.json", directory = directory)
    payload = template_ctx.declare_file("payload.pt", directory = directory)
    template_ctx.run(
        executable = tools["worker"],
        inputs = depset(prior, transitive = [additional_inputs["inputs"]]),
        outputs = [record, payload],
        arguments = additional_params["args"].split("\n"),
        progress_message = "Resuming " + additional_params["label"],
    )

def _step(ctx):
    env = environment(ctx)
    spec = json.decode(ctx.attr.spec)
    before = ctx.attr.before[Product].directory if ctx.attr.before else None
    resume = before and spec["stage"] == "fit"
    replay = spec["stage"] == "replay"
    grouped = spec["stage"] == "score"
    members = {}
    out = None
    if grouped:
        members = {name: ctx.actions.declare_directory(name + ".product") for name in spec["cases"]}
        spec["outputs"] = {name: f.path for name, f in members.items()}
    elif replay:
        out = ctx.actions.declare_file(ctx.label.name + ".pt")
    else:
        out = ctx.actions.declare_directory(ctx.label.name + ".product")
    raw = ctx.actions.declare_directory(ctx.label.name + ".chunk") if resume else out
    sources = list(ctx.files.sources)
    paths = "."
    if ctx.files.native:
        first = ctx.files.native[0].path
        paths += ":" + first[:first.index("/tree/") + len("/tree/")] + "_main"
        manifest = [f for f in ctx.files.native if f.path.endswith("/tree/_main/measure/bundle.bundle.json")]
        if len(manifest) != 1:
            fail("expected one candidate measurement bundle manifest")
        sources += manifest
    jit = device_jit(ctx) if ctx.attr._gpu else None
    if jit:
        spec["jit"] = [jit.cc.path, jit.include.dirname]
    spec["datasets"] = [f.path for f in ctx.files.datasets]
    request = _request(ctx, spec)
    own = device_backend(ctx) if ctx.attr._gpu else None
    inputs = [env.key, request] + ctx.files.sources + ctx.files.native + ctx.files.datasets + (own.inputs if own else [])
    tools = jit.files if jit else []
    args = ["-m", ctx.attr.worker, request.path, raw.path if raw else "", before.path if before else "", env.key.path] + [f.path for f in sources]
    runtime = {"PYTHONPATH": paths, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"} | (own.env if own else {"CUDA_VISIBLE_DEVICES": ""})
    if resume:
        ctx.actions.map_directory(
            input_directories = {"before": before},
            output_directories = {"chunk": raw},
            tools = {"worker": env.tool},
            additional_inputs = {"inputs": depset(inputs, transitive = tools)},
            additional_params = {"args": "\n".join(args), "label": str(ctx.label)},
            env = runtime,
            exec_group = DEVICE if own else None,
            mnemonic = "ResumeTraining",
            implementation = _continue,
        )
        ctx.actions.run(
            executable = env.tool,
            inputs = [env.key, raw, before, ctx.file._advance],
            arguments = [ctx.file._advance.path, before.path, raw.path, out.path],
            outputs = [out],
            env = {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
            mnemonic = "AdvanceTraining",
            progress_message = "Resolving %{label}",
        )
    else:
        ctx.actions.run(
            executable = env.tool,
            inputs = depset(inputs + ([before] if before else []), transitive = tools),
            arguments = args,
            outputs = members.values() if grouped else [out],
            env = runtime,
            exec_group = DEVICE if own else None,
            mnemonic = "ScoreCheckpoint" if grouped else "ReconstructMixerInput" if replay else "TrainingStep",
            progress_message = "Running %{label}",
        )
    if grouped:
        return [DefaultInfo(files = depset(members.values())), ScoreGroup(members = members)]
    return [DefaultInfo(files = depset([out]))] + ([] if replay else [Product(directory = out)])

_STEP = {
    "datasets": attr.label_list(allow_files = True, mandatory = True),
    "_advance": attr.label(default = "//fsla_bench/train:advance.py", allow_single_file = True),
    "worker": attr.string(mandatory = True),
    "native": attr.label_list(allow_files = True),
    "sources": attr.label_list(allow_files = True),
    "before": attr.label(providers = [Product]),
    "spec": attr.string(mandatory = True),
    "venv": VENV_ATTR,
}

host_step = rule(implementation = _step, attrs = _STEP | {"_gpu": attr.bool(default = False)})
device_step = rule(
    implementation = _step,
    attrs = _STEP | {
        "_gpu": attr.bool(default = True),
        "python_headers": attr.label(providers = [CcInfo]),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
    },
    exec_groups = DEVICE_EXEC_GROUPS,
    toolchains = use_cc_toolchain(),
)


def _score_member(ctx):
    out = ctx.attr.group[ScoreGroup].members[ctx.label.name]
    return [DefaultInfo(files = depset([out])), Product(directory = out)]

score_member = rule(implementation = _score_member, attrs = {
    "group": attr.label(mandatory = True, providers = [ScoreGroup]),
})

def _host(ctx):
    env = environment(ctx)
    spec = json.decode(ctx.attr.spec)
    stage = spec["stage"]
    directory = stage in ("sample", "validation_input", "test_input", "replay_checkpoint")
    out = ctx.actions.declare_directory(ctx.label.name + ".product") if directory else ctx.actions.declare_file(ctx.label.name + ".json")
    files = ctx.files.sources + [env.key]
    if ctx.attr.before:
        source = ctx.attr.before[Product].directory
        files += [source, ctx.info_file]
        spec.update(source = source.path, stamp = ctx.info_file.path)
    if ctx.attr.selected:
        selection = ctx.attr.selected[Selection].file
        files.append(selection)
        spec["selected"] = selection.path
    pins = {}
    for target, pin in ctx.attr.records.items():
        name, run, kind = pin.split("|")
        f = target.files.to_list()[0]
        files.append(f)
        pins.setdefault(name, {"run": run, "output": None})[kind] = f.path
    spec["pins"] = pins
    if ctx.file.weights:
        files.append(ctx.file.weights)
        spec["weights"] = ctx.file.weights.path
    request = _request(ctx, spec)
    ctx.actions.run(
        executable = env.tool,
        inputs = files + [request],
        arguments = ["-m", ctx.attr.worker, request.path, out.path],
        outputs = [out],
        env = {"PYTHONPATH": ".", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""},
        mnemonic = "TrainingEvidence",
        progress_message = "Resolving %{label}",
    )
    providers = [DefaultInfo(files = depset([out]))]
    if directory:
        providers.append(Product(directory = out))
    if stage in ("select", "workload"):
        providers.append(Selection(file = out))
    return providers

_HOST = {
    "venv": VENV_ATTR,
    "worker": attr.string(mandatory = True),
    "spec": attr.string(mandatory = True),
    "before": attr.label(providers = [Product]),
    "weights": attr.label(allow_single_file = True),
    "selected": attr.label(providers = [Selection]),
    "records": attr.label_keyed_string_dict(allow_files = True),
    "sources": attr.label_list(allow_files = True),
}

evidence = rule(implementation = _host, attrs = _HOST)

def _descriptor(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    ctx.actions.write(out, ctx.attr.value)
    return [DefaultInfo(files = depset([out]))]

descriptor = rule(implementation = _descriptor, attrs = {"value": attr.string(mandatory = True)})
