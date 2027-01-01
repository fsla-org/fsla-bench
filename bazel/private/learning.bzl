"""A sequential update or observation, a pinned host transformation, and a local digest import."""
load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "STORE_ATTRS", "STORE_EXEC_GROUPS", "VENV_ATTR", "device_backend", "environment")

Product = provider(doc = "A verified input or measured product.", fields = {"directory": "the stage's directory"})
Selection = provider(doc = "A frozen decision derived on the host.", fields = {"file": "selection JSON"})

def _request(ctx, spec):
    f = ctx.actions.declare_file(ctx.label.name + ".request.json")
    ctx.actions.write(f, json.encode(spec))
    return f

def _step(ctx):
    env = environment(ctx)
    request = _request(ctx, json.decode(ctx.attr.spec))
    before = ctx.attr.before[Product].directory if ctx.attr.before else None
    out = ctx.actions.declare_directory(ctx.label.name + ".product")
    sources = ctx.files.sources + ctx.files.native
    paths = "."
    if ctx.files.native:
        first = ctx.files.native[0].path
        paths += ":" + first[:first.index("/tree/") + len("/tree/")] + "_main"
    own = device_backend(ctx) if ctx.attr._gpu else None
    inputs = [env.key, request] + sources + ([before] if before else [])
    args = ctx.actions.args()
    args.add_all(["-m", ctx.attr.worker, request.path, out.path, before.path if before else "", env.key.path])
    args.add_all(ctx.files.sources)
    if ctx.files.native:
        # Use the bundle's own stamp and digest instead of rehashing its full runfiles on each worker.
        manifest = [f for f in ctx.files.native if f.path.endswith("/tree/_main/measure/bundle.bundle.json")]
        if len(manifest) != 1:
            fail("expected one candidate measurement bundle manifest")
        args.add(manifest[0])
    ctx.actions.run(
        executable = env.tool,
        inputs = inputs + (own.inputs if own else []),
        arguments = [args],
        outputs = [out],
        env = {"PYTHONPATH": paths, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"} |
              (own.env if own else {"CUDA_VISIBLE_DEVICES": ""}),
        exec_group = DEVICE if own else None,
        mnemonic = "TrainingStep",
        progress_message = "Running %{label}",
    )
    return [DefaultInfo(files = depset([out])), Product(directory = out)]

_STEP = {
    "worker": attr.string(mandatory = True),
    "native": attr.label_list(allow_files = True),
    "sources": attr.label_list(allow_files = True),
    "before": attr.label(providers = [Product]),
    "spec": attr.string(mandatory = True),
    "venv": VENV_ATTR,
}

host_step = rule(implementation = _step, attrs = _STEP | {"_gpu": attr.bool(default = False)})
device_step = rule(implementation = _step, attrs = _STEP | {"_gpu": attr.bool(default = True)}, exec_groups = DEVICE_EXEC_GROUPS)

def _host(ctx):
    env = environment(ctx)
    spec = json.decode(ctx.attr.spec)
    stage = spec["stage"]
    directory = stage in ("sample", "validation_input", "test_input")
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
    local = stage in ("validation_input", "test_input", "workload_input")
    if local:
        spec["root"] = "/var/tmp/fsla-results/artifacts"
        files += ctx.files._results_store
    request = _request(ctx, spec)
    ctx.actions.run(
        executable = env.tool,
        inputs = files + [request],
        arguments = ["-m", ctx.attr.worker, request.path, out.path],
        outputs = [out],
        env = {"PYTHONPATH": ".", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""},
        exec_group = "store" if local else None,
        mnemonic = "ResultsStore" if local else "TrainingEvidence",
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
    "selected": attr.label(providers = [Selection]),
    "records": attr.label_keyed_string_dict(allow_files = True),
    "sources": attr.label_list(allow_files = True),
}

evidence = rule(implementation = _host, attrs = _HOST)
artifact_import = rule(implementation = _host, attrs = _HOST | STORE_ATTRS, exec_groups = STORE_EXEC_GROUPS)

def _descriptor(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    ctx.actions.write(out, ctx.attr.value)
    return [DefaultInfo(files = depset([out]))]

descriptor = rule(implementation = _descriptor, attrs = {"value": attr.string(mandatory = True)})
