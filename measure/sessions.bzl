"""THE BENCH'S MEASUREMENTS, declared from its groups (`@bench_groups//:groups.bzl`, `fsla_bench/measure/groups.py`) over
the fsla bundles (`@candidate`, `@baseline`: fsla-devtools' `bundle` tag) and the bench's own attention reference.

Each session and memory pass is a DEVICE SESSION (fsla-devtools' `device_session`): `bazel build` of it
measures it on the platform its needs (`TIMING_NEEDS`) route it to, its worker holding what they name, and its store step
stores it at its own label.

Cross-commit sessions include the candidate, the available baseline entries and the requested references.
Paper and pilot targets omit the baseline. Each worker owns one entry on one cell through its final round.
The second pass reverses the seeded order. Report the median of worker medians and flag comparisons
within process spread. Diagnostic sessions add kernel traces. A separate memory pass uses the same roster.

For each diff surface both bundles export and this bench holds a rule for (`RULES`), one verdict across the two
commits (`diff.<surface>`), its gate and its store; they are manual, run on purpose (`bazel test --gpu_work //measure:diffs`),
since a verdict produces both commits' sides. A verdict over a side on the device is a DEVICE ACTION (`DEVICE_SIDE_NEEDS`),
built on the platform those needs route it to.
"""

load("@bench_groups//:groups.bzl", "GATE", "GROUPS", "TRAINING")
load("@baseline//:exports.bzl", BASELINE = "ENTRIES")
load("@candidate//:exports.bzl", CANDIDATE = "ENTRIES")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@bench_env//:flags.bzl", "VENV")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _device_session = "device_session",
    _diff_test = "diff_test",
    _diff_verdict = "diff_verdict",
    _results_store = "results_store",
    _timing_entry = "timing_entry",
)
load("//bazel:defs.bzl", "session_labels_file")

#: WHAT A SESSION NEEDS of its platform (Blake, 2026-11-29: measurements declare their needs like tests): a timing
#: session and a memory pass the card they measure, the B200 (a measurement of one card names its model, which names
#: its architecture), and the device to themselves. None needs a clock lock (each runs at the card's own clocks, which
#: it records), and none reads the counters
TIMING_NEEDS = ["card_b200", "gpu_exclusive"]

#: THE INTERPRETER'S HEADERS a group whose entries JIT (Triton compiles its driver's C when a kernel first runs) names: the
#: session's actions are handed the graph's compiler and them (fsla-devtools' `device_session(python_headers)`)
PYTHON_HEADERS = "@python_3_11_x86_64-unknown-linux-gnu//:python_headers"

#: Two independent passes in opposite configuration orders. Each worker runs its own sampling budget.
PROCESSES = 2
ROUNDS = 8
REPS = 11
PILOT_REPS = 3
ACTIONS = 1

#: WHAT A VERDICT OVER A SIDE ON THE DEVICE NEEDS of its platform (fsla-devtools' `diff_verdict(needs)`: a device action,
#: routed as a device test is): the architecture fsla builds its kernels for, Blackwell's alone (a correctness test
#: names the architecture, not a card)
DEVICE_SIDE_NEEDS = ["sm_100a"]

#: the fsla bundles a session holds, by their repositories
BUNDLES = {"@candidate": CANDIDATE, "@baseline": BASELINE}

#: THE RULES A SURFACE IS COMPARED UNDER ACROSS COMMITS. The oracle is BIT-IDENTICAL: both commits run fp64 on identical
#: inputs, so a rewrite that only nearly reproduces the old one has changed the definition. The producer is
#: SUPPORT-EQUAL: its declared purpose was to replace a bisection with a closed form, so agreement to 1e-13 is the result
#: and the support set is the claim with teeth. The carry kernel's is per slot at twice the reassociation its commit
#: measured, which no commit states yet: it has no rule here until one does.
RULES = {
    "oracle": ("bit-identical", {}),
    "producer": ("support-equal", {"rtol": 0.0, "atol": 1e-13}),
}

def _qkv(group):
    return [c for c in group["cells"] if CELLS[c]["kind"] == "qkv"]

def _flash_arms(group):
    """The attention reference entries requested by the group."""
    return dict(([("flash", {})] if "flash" in group["arms"] else []) + [(arm, params) for arm, params in group["flash_arms"]])

def _linear_arms(group):
    """The dense linear-attention reference's arms a group times (`linear@<subject>_...`), with parameters."""
    return dict([(arm, params) for arm, params in group["linear_arms"]])

def _entry(arm, cell):
    """A reference entry is identified by its arm and cell."""
    return "%s.%s" % (arm.replace("@", "."), cell)

def _timed(entries, arm):
    """The entries of `arm` in a bundle's exports, by the cell each times."""
    # A baseline can export the same text at a different boundary. Require an explicit match.
    scope = arm.split("_")[0]
    return {
        e["cells"][0]: name
        for name, e in entries.items()
        if e["kind"] == "timed" and e["params"].get("arm") == arm and e["params"].get("scope") == scope
    }

def _fsla_members(group, bundle, entries, arm, expected):
    """A bundle's members of an FSLA arm on the group's cells. The CANDIDATE must export the arm on every cell of the group
    that the arm takes (`expected`): a missing arm or cell fails the analysis. A BASELINE is an older commit and may lack
    either: it contributes the entries it exports, which is a gap in its coverage and no member the run refused."""
    have = _timed(entries, arm)
    if bundle == "@candidate":
        missing = [c for c in expected if c not in have]
        if missing:
            fail("group %s times %s on cells the candidate exports no entry of it for: %s" % (group["name"], arm, missing))
    return ["%s//:%s" % (bundle, name) for name in sorted([n for c, n in have.items() if c in group["cells"]])]

def _members(group):
    flash, linear, members = _flash_arms(group), _linear_arms(group), []
    for arm in group["arms"]:
        if arm in flash or arm in linear:
            members += [":" + _entry(arm, cell) for cell in _qkv(group)]
            continue
        expected = [c for c in group["cells"] if CELLS[c]["kind"] != "qkv"]
        if not expected:
            fail("group %s requests %s without FSLA cells" % (group["name"], arm))
        for bundle, entries in BUNDLES.items():
            members += _fsla_members(group, bundle, entries, arm, expected)
    return members

_SINGLE = ("training_session", "training_memory", "candidate_session", "candidate_memory", "reference_session", "reference_memory")

def _plan():
    """One roster per group, shared by its timing and memory targets. The gate reads program manifests only."""
    programs = {kind: {} for kind in ("session", "memory", "paper_session", "paper_memory", "pilot_session") + _SINGLE}
    origins = {}
    for name, group in sorted(GROUPS.items()):
        members = _members(group)
        if not members:
            fail("empty timing group %s" % name)
        programs["session"][name] = members
        if group["trace"]:
            continue
        programs["memory"][name] = members
        if group["paper"]:
            paper = [entry for entry in members if not entry.startswith("@baseline//")]
            programs["paper_session"][name] = paper
            programs["paper_memory"][name] = paper
            # A configuration shared by several comparisons has one timing and one memory label.
            for entry in paper:
                role = "candidate" if entry.startswith("@candidate//") else "reference"
                key = entry.split(":")[1]
                for mode in ("session", "memory"):
                    kind = role + "_" + mode
                    programs[kind][key] = [entry]
                    origins[(kind, key)] = group
            if group["pilot"]:
                programs["pilot_session"][name] = paper
    for key, spec in TRAINING.items():
        owner = spec["owner"]
        if spec["method"] == "fsla":
            entry = CANDIDATE.get(owner.split(":")[1])
            if not entry or entry["params"] != spec["params"] or entry["cells"] != [spec["cell"]]:
                fail("candidate lacks training entry %s" % owner)
        for kind in ("training_session", "training_memory"):
            programs[kind][key] = [owner.replace("//measure:", ":")]
            origins[(kind, key)] = {"cells": [spec["cell"]], "jit": spec["method"] != "fsla", "trace": []}
    return programs, origins

_PROGRAMS, _ORIGINS = _plan()

def _training_impl(name, visibility):
    for key, spec in TRAINING.items():
        if spec["method"] != "fsla":
            _timing_entry(
                name = name + "." + key,
                bundle = Label("//measure:bundle"),
                cells = ["@fsla_cells//:" + spec["cell"]],
                executor = spec["executor"],
                params = json.encode(spec["params"]),
                visibility = visibility,
            )

training = macro(
    doc = "Native stateless training entries with independent phase and geometry labels.",
    implementation = _training_impl,
)

def _flash_impl(name, visibility):
    declared = {}
    for group in GROUPS.values():
        for arm, params in _flash_arms(group).items():
            if not arm.startswith(name):
                fail("the attention reference's arm %s is not named from %s" % (arm, name))
            for cell in _qkv(group):
                declared[_entry(arm, cell)] = (params, cell)
    for entry, (params, cell) in sorted(declared.items()):
        _timing_entry(
            name = entry,
            bundle = Label("//measure:bundle"),
            cells = ["@fsla_cells//:" + cell],
            executor = "fsla_bench.measure.attention:flash",
            params = json.encode(params),
            visibility = visibility,
        )

flash = macro(
    doc = "The attention reference on every QKV cell a group names it on, an entry an arm and a cell: `<name>.<cell>`, an " +
          "arm's parameters after a `.` (`<name>.T=4096.<cell>`).",
    implementation = _flash_impl,
)

def _linear_impl(name, visibility):
    declared = {}
    for group in GROUPS.values():
        for arm, params in _linear_arms(group).items():
            if not arm.startswith(name):
                fail("the linear-attention reference's arm %s is not named from %s" % (arm, name))
            for cell in _qkv(group):
                declared[_entry(arm, cell)] = (params, cell)
    for entry, (params, cell) in sorted(declared.items()):
        _timing_entry(
            name = entry,
            bundle = Label("//measure:bundle"),
            cells = ["@fsla_cells//:" + cell],
            executor = "fsla_bench.measure.linear:fla_linear",
            params = json.encode(params),
            visibility = visibility,
        )

linear = macro(
    doc = "The scoped FLA reference on each requested QKV cell.",
    implementation = _linear_impl,
)

def _timing_timeout(group, members, paper):
    """Cover process startup, adaptive budgets and the minimum rounds on long prompts."""
    tokens = max([CELLS[c]["tokens"] for c in group["cells"]] + [0])
    floor = 1800
    if paper:
        floor = 1200 if tokens >= 1048576 else 600 if tokens >= 524288 else 360
    return max(floor, 60 + PROCESSES * len(members) * 35)

def _sessions_impl(name, visibility, workspace):
    for group, members in _PROGRAMS[name].items():
        spec = _ORIGINS[(name, group)] if name in _SINGLE else GROUPS[group]
        _device_session(
            name = name + "." + group,
            entries = members,
            needs = TIMING_NEEDS,
            timeout_s = _timing_timeout(spec, members, name == "paper_session" or name in _SINGLE),
            processes_per_member = PROCESSES,
            rounds = ROUNDS,
            reps = PILOT_REPS if name == "pilot_session" else REPS,
            actions = ACTIONS,
            workspace = workspace,
            venv = VENV,
            trace = list(spec["trace"]),
            python_headers = PYTHON_HEADERS if spec["jit"] else None,
            visibility = visibility,
        )

sessions = macro(
    doc = "One session per group, stored at `<name>.<group>`.",
    implementation = _sessions_impl,
    attrs = {"workspace": attr.string(mandatory = True, configurable = False, doc = "the repository's module name")},
)

def _memory_impl(name, visibility, workspace):
    for group, members in _PROGRAMS[name].items():
        spec = _ORIGINS[(name, group)] if name in _SINGLE else GROUPS[group]
        _device_session(
            name = name + "." + group,
            entries = members,
            memory = True,
            timeout_s = 300 if name == "paper_memory" or name in _SINGLE else 1800,
            python_headers = PYTHON_HEADERS if spec["jit"] else None,
            needs = TIMING_NEEDS,
            workspace = workspace,
            venv = VENV,
            visibility = visibility,
        )

memory = macro(
    doc = "Each group's memory pass, `<name>.<group>`, stored at its own label.",
    implementation = _memory_impl,
    attrs = {"workspace": attr.string(mandatory = True, configurable = False, doc = "the repository's module name")},
)

def _gate_sessions_impl(name, visibility):
    programs = [":session.%s.program" % group for group in GATE]
    for kind in ("paper_session", "paper_memory", "pilot_session") + _SINGLE:
        programs.extend([":%s.%s.program" % (kind, group) for group in _PROGRAMS[kind]])
    native.filegroup(name = name, srcs = programs, visibility = visibility)

gate_sessions = macro(
    doc = "The gate groups' session programs, every bundle built.",
    implementation = _gate_sessions_impl,
)

def _labels_impl(name, visibility, prefix):
    session_labels_file(
        name = name,
        labels = ["%s:%s.%s" % (prefix, kind, group) for kind, groups in _PROGRAMS.items() for group in groups],
        visibility = visibility,
    )

labels = macro(
    doc = "THE STORED LABELS, every session's and memory pass's (`@<workspace>//<package>:<name>`), which a test holds to " +
          "the store's form.",
    implementation = _labels_impl,
    attrs = {"prefix": attr.string(mandatory = True, configurable = False, doc = "`@<module>//<package>`")},
)

def _surfaces():
    """Each surface both bundles export a side of and this bench holds a rule for: `(surface, side, strategy, params)`."""
    found = []
    for name, side in sorted(CANDIDATE.items()):
        surface = name.removeprefix("side_")
        if side["kind"] != "side" or surface not in RULES or name not in BASELINE:
            continue
        strategy, params = RULES[surface]
        found.append((surface, name, side, strategy, params))
    return found

def _diff_impl(name, visibility):
    for surface, side_name, side, strategy, params in _surfaces():
        _diff_verdict(
            name = "%s.%s" % (name, surface),
            left = "@candidate//:" + side_name,
            minimum = len(side["cells"]),
            needs = DEVICE_SIDE_NEEDS if side["device"] else [],
            params = json.encode(params),
            right = "@baseline//:" + side_name,
            strategy = strategy,
            tags = ["manual"],
            venv = VENV,
            visibility = visibility,
        )
        _diff_test(
            name = "%s.%s.test" % (name, surface),
            size = "large",
            #: out of wildcards because its verdict builds both commits' sides (`cross-commit`), run on purpose
            tags = ["oracle", "manual", "cross-commit"],
            verdict = ":%s.%s" % (name, surface),
            venv = VENV,
            visibility = visibility,
        )

diff = macro(
    doc = "Each surface both bundles export a side of, compared under `RULES`: its verdict `<name>.<surface>` and its gate " +
          "`<name>.<surface>.test`.",
    implementation = _diff_impl,
)

def _store_diff_impl(name, visibility, workspace):
    for surface, _side_name, _side, _strategy, _params in _surfaces():
        _results_store(
            name = "%s.%s" % (name, surface),
            src = ":diff." + surface,
            tags = ["manual"],
            workspace = workspace,
            venv = VENV,
            python = Label("@bench_env//:python"),
            visibility = visibility,
        )

store_diff = macro(
    doc = "The store of each surface's verdict, `<name>.<surface>`, at its own label.",
    implementation = _store_diff_impl,
    attrs = {"workspace": attr.string(mandatory = True, configurable = False, doc = "the repository's module name")},
)

def _diffs_impl(name, visibility):
    native.test_suite(
        name = name,
        tags = ["manual"],
        tests = [":diff.%s.test" % surface for surface, _side_name, _side, _strategy, _params in _surfaces()],
        visibility = visibility,
    )

diffs = macro(
    doc = "Every cross-commit verdict's gate, `bazel test --gpu_work //measure:diffs`.",
    implementation = _diffs_impl,
)
