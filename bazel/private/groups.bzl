"""THE GROUPS AS STARLARK: fsla-bench's module extension whose one repository (`@bench_groups//:groups.bzl`) holds every
group of `fsla_bench/measure/groups.py` -- which central cells launch together, the claim they hold, the arm sets timed
in one session -- checked against the central registry, for the sessions' macro (`measure/sessions.bzl`). The file is
run on rules_python's host CPython (a download by digest, standard library only, never the machine's `python3`) with
fsla-devtools' package on its path (the registry is standard library only); a group that breaks its claim, or names a
cell the registry lacks, fails the fetch.

    groups = use_extension("//bazel:private/groups.bzl", "groups")
    use_repo(groups, "bench_groups")
"""

_GROUPS_BZL = """\
\"\"\"GENERATED from fsla_bench/measure/groups.py (`described()`): every group by name, its fields; the gate's groups.\"\"\"

GROUPS = {groups}

GATE = {gate}

TRAINING = {training}

LEARNING = {learning}

PINS = {pins}

WEIGHTS = {weights}

DRAW = "{draw}"
"""

def _groups_impl(rctx):
    devtools = rctx.path(rctx.attr._devtools).dirname
    groups = rctx.path(rctx.attr._groups)
    #: re-read when the groups or the registry they are checked against move
    rctx.watch(groups)
    studies = rctx.path(rctx.attr._studies)
    rctx.watch(studies)
    rctx.watch(studies.dirname.get_child("identity.py"))
    pins = json.decode(rctx.read(rctx.attr._pins))
    if pins["schema"] != "training-pins/v1":
        fail("unknown training pins")
    rctx.watch_tree(devtools.get_child("fsla_devtools").get_child("cells"))
    # Resolve the selection from small pinned records. Weight bytes belong only to the
    # dependent download repositories and are never an input of selection or reporting.
    pinned = {}
    for target, pin in pins["records"].items():
        if target.startswith("fit.") or target.startswith("validate."):
            name = "@training_data//:records/fsla_bench/train/" + target + "/" + pin["run"]
            record = rctx.path(Label(name + ".json"))
            output = None if pin.get("error") else rctx.path(Label(name + "/output.json"))
            rctx.watch(record)
            if output:
                rctx.watch(output)
            pinned[target] = dict(run = pin["run"], record = str(record), output = str(output) if output else None)
    rctx.watch(studies.dirname.get_child("evidence.py"))
    rctx.watch_tree(devtools.get_child("fsla_devtools").get_child("results"))
    rctx.file("pins.json", json.encode(pinned))
    found = rctx.execute([str(rctx.path(rctx.attr._python)), "-B", "-S", "-c", "\n".join([
        "import importlib.util, json, sys",
        "sys.path.insert(0, sys.argv[1])",
        "spec = importlib.util.spec_from_file_location('groups', sys.argv[2])",
        "groups = sys.modules['groups'] = importlib.util.module_from_spec(spec)",
        "spec.loader.exec_module(groups)",
        "d = groups.described()",
        "sys.path.insert(0, sys.argv[3])",
        "from fsla_bench.train.studies import graph",
        "from fsla_devtools.cells import draw_digest",
        "from fsla_bench.train.evidence import pinned_weights",
        "learning = graph()",
        "with open('pins.json') as source: weights = pinned_weights(learning, json.load(source))",
        "print(json.dumps({'draw': draw_digest(), 'learning': repr(learning), 'assets': list(weights['assets']), 'weights': repr(weights), 'groups': repr(d['GROUPS']), 'gate': repr(d['GATE']), 'training': repr(d['TRAINING'])}))",
    ]), str(devtools), str(groups), str(studies.dirname.dirname.dirname)])
    if found.return_code != 0:
        fail("fsla_bench/measure/groups.py did not describe its groups:\n" + found.stderr)
    described = json.decode(found.stdout)
    rctx.file("groups.bzl", _GROUPS_BZL.format(groups = described["groups"], gate = described["gate"], training = described["training"],
                                                  learning = described["learning"], pins = repr(pins["records"]), weights = described["weights"], draw = described["draw"]))
    aliases = ['alias(name = "%s", actual = "@%s//:weights.pt", visibility = ["//visibility:public"])' %
               (target, _repo_name(target)) for target in described["assets"]]
    rctx.file("BUILD.bazel", 'exports_files(["groups.bzl"], visibility = ["//visibility:public"])\n' + "\n".join(aliases))

_groups_repo = repository_rule(
    implementation = _groups_impl,
    attrs = {
        "_devtools": attr.label(default = "@fsla_devtools//:pyproject.toml"),
        "_studies": attr.label(default = "//fsla_bench/train:studies.py"),
        "_pins": attr.label(default = "//train:pins.json"),
        "_groups": attr.label(default = "//fsla_bench/measure:groups.py"),
        "_python": attr.label(default = "@python_3_11_host//:python", allow_single_file = True),
    },
    doc = "fsla-bench's groups as Starlark, checked against the central registry.",
)

def _repo_name(target):
    return "checkpoint_" + target

def _weights_impl(rctx):
    row = json.decode(rctx.read(rctx.attr.result))
    artifact = row["artifact"]
    sha = artifact["sha256"]
    if row["stage"] != "fit" or row["status"] != "ok" or not artifact["url"].startswith("https://github.com/fsla-org/fsla-results/releases/download/"):
        fail("expected a published checkpoint")
    rctx.download(url = artifact["url"], sha256 = sha, output = "weights.pt")
    rctx.file("BUILD.bazel", 'exports_files(["weights.pt"], visibility = ["//visibility:public"])\n')
    return rctx.repo_metadata(reproducible = True)

_weights_repo = repository_rule(
    implementation = _weights_impl,
    attrs = {"result": attr.label(mandatory = True)},
)

def _groups_ext_impl(mctx):
    _groups_repo(name = "bench_groups")
    for target, pin in json.decode(mctx.read(Label("//train:pins.json")))["records"].items():
        if target.startswith("fit.") and not pin.get("error"):
            _weights_repo(
                name = _repo_name(target),
                result = Label("@training_data//:records/fsla_bench/train/" + target + "/" + pin["run"] + "/output.json"),
            )

groups = module_extension(
    implementation = _groups_ext_impl,
    doc = "fsla-bench's groups (`@bench_groups//:groups.bzl`).",
)
