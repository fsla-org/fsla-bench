"""fsla-bench's SYMBOLIC MACROS over fsla-devtools' rules, each handed this workspace's environment: a check over the tree
(`tree_test`), a test tier (`pytest_tier`), a package's part of the tree (`tree_part`), the bench's bundle
(`timing_bundle`) and the runs on its two environments (`bench_python`, `research_python`). Every test states its tier
tag (`tier`) and its `size`: both are mandatory typed attributes."""

load("@bench_env//:flags.bzl", "VENV")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _pytest_tier = "pytest_tier",
    _timing_bundle = "timing_bundle",
    _tool_run = "tool_run",
    _tree_test = "tree_test",
)
load("@research_env//:flags.bzl", RESEARCH_VENV = "VENV")

#: THE TIER TAGS (fsla-devtools' docs/guides/gate.md#the-tags): what a test is, which a run selects by
TIERS = ["unit", "integration", "oracle", "lint"]

#: the fsla bundle's tree the runs that import fsla read it from (`@candidate//:tree`): its root in the runfiles, never a checkout
_FSLA = {Label("@candidate//:tree"): "tree/_main"}

def _given(kwargs):
    """The attributes the caller gave: an inherited one left alone is None."""
    return {k: v for k, v in kwargs.items() if v != None}

def _tree_test_impl(name, visibility, tier, tags, **kwargs):
    _tree_test(name = name, visibility = visibility, venv = VENV, tags = [tier] + (tags or []), **_given(kwargs))

tree_test = macro(
    doc = "A check over the tree's tracked files, the bench environment's tools on PATH.",
    implementation = _tree_test_impl,
    inherit_attrs = "common",
    attrs = {
        "tier": attr.string(mandatory = True, values = TIERS, configurable = False, doc = "the test's tier tag"),
        "size": attr.string(mandatory = True, values = ["small", "medium", "large", "enormous"], configurable = False),
        "cmd": attr.string_list(mandatory = True, doc = "the check's command", configurable = False),
        "data": attr.label_list(allow_files = True, doc = "the files it reads", configurable = False),
        "repos": attr.label_keyed_string_dict(allow_files = True, doc = "another repository's files and the variable naming their root", configurable = False),
    },
)

def _pytest_tier_impl(name, visibility, tier, tags, candidate, data, **kwargs):
    _pytest_tier(
        name = name,
        visibility = visibility,
        venv = VENV,
        tags = [tier] + (tags or []),
        data = data or [Label("//:tree")],
        pythonpath = _FSLA if candidate else {},
        **_given(kwargs)
    )

pytest_tier = macro(
    doc = "A test file of the bench's on the bench environment, over `data` (the whole tree where none is given), the " +
          "candidate fsla bundle's tree after its own on the import path where the file imports fsla (`candidate`); " +
          "`needs` makes it a device test, routed by them.",
    implementation = _pytest_tier_impl,
    inherit_attrs = "common",
    attrs = {
        "tier": attr.string(mandatory = True, values = TIERS, configurable = False, doc = "the test's tier tag"),
        "size": attr.string(mandatory = True, values = ["small", "medium", "large", "enormous"], configurable = False),
        "candidate": attr.bool(default = True, configurable = False, doc = "the file imports fsla"),
        "data": attr.label_list(allow_files = True, doc = "what it reads", configurable = False),
        "tests": attr.string_list(doc = "pytest's paths", configurable = False),
        "marks": attr.string(doc = "pytest's marker expression", configurable = False),
        "cmd": attr.string_list(doc = "a command in place of pytest", configurable = False),
        "needs": attr.string_list(doc = "what the test needs of its platform: a device test", configurable = False),
    },
)

def _tree_part_impl(name, visibility, srcs):
    native.filegroup(name = name, srcs = srcs, visibility = visibility)
    native.filegroup(name = name + "_python", srcs = [f for f in srcs if f.name.endswith(".py")], visibility = visibility)

tree_part = macro(
    doc = "This package's part of the tree, its tracked files `srcs` (the tree repository's `TRACKED` of the package): " +
          "`<name>` (every tracked file) and `<name>_python`.",
    implementation = _tree_part_impl,
    attrs = {"srcs": attr.label_list(allow_files = True, configurable = False)},
)

def _timing_bundle_impl(name, visibility, **kwargs):
    _timing_bundle(name = name, visibility = visibility, venv = VENV, python = Label("@bench_env//:python"), **_given(kwargs))

timing_bundle = macro(
    doc = "A bundle of this tree, on the bench environment.",
    implementation = _timing_bundle_impl,
    inherit_attrs = _timing_bundle,
    attrs = {"venv": None, "python": None},
)

def _bench_python_impl(name, visibility, fsla, **kwargs):
    _tool_run(name = name, visibility = visibility, venv = VENV, path = True, pythonpath = _FSLA if fsla else {}, **_given(kwargs))

bench_python = macro(
    doc = "A run on the bench environment (the fork's stack), the checkout importable, and the candidate fsla bundle's " +
          "tree after it where the run imports fsla.",
    implementation = _bench_python_impl,
    inherit_attrs = _tool_run,
    attrs = {
        "fsla": attr.bool(default = False, configurable = False, doc = "the run imports fsla"),
        "venv": None,
        "path": None,
        "pythonpath": None,
    },
)

def _research_python_impl(name, visibility, fsla, **kwargs):
    _tool_run(name = name, visibility = visibility, venv = RESEARCH_VENV, path = True, pythonpath = _FSLA if fsla else {},
              **_given(kwargs))

research_python = macro(
    doc = "A run on the research environment (the baselines' stack), the checkout importable.",
    implementation = _research_python_impl,
    inherit_attrs = _tool_run,
    attrs = {
        "fsla": attr.bool(default = False, configurable = False, doc = "the run imports fsla"),
        "venv": None,
        "path": None,
        "pythonpath": None,
    },
)
