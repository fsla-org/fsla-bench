"""THE BENCH'S MEASUREMENTS, declared from its groups (`@bench_groups//:groups.bzl`, `fsla_bench/measure/groups.py`) over
the fsla bundles (`@candidate`, `@baseline`: fsla-devtools' `bundle` tag) and the bench's own attention reference.

Each session and memory pass is a DEVICE SESSION (fsla-devtools' `device_session`): `bazel build` of it
measures it on the platform its needs (`TIMING_NEEDS`) route it to, its worker holding what they name, and its store step
stores it at its own label.

For each group and each arm set it times together, ONE SESSION (`session.<group>.<arms>`) over every bundle's entry of
those arms on the group's cells and the attention reference's, each entry's calls spread over `PROCESSES` processes of its
bundle and pooled, so every pair the session compares carries its members' spread across processes and the verdict
refuses a difference under it, and tracing nothing (`trace = []`: the GPU time of each graph replay alone) unless its group is a DIAGNOSTIC form (`diag-<group>`, `trace = ["cuda"]`: the per-kernel breakdown, stored at its own labels); one
MEMORY pass a group (`memory.<group>`). An FSLA arm is a label: an arm the candidate does not export, or lacks an
entry of on a cell the arm takes, fails this package's analysis; a baseline contributes the entries it exports, since a commit may
predate an arm or a cell (a gap in its coverage, apart from a member that is run and refused). For each diff surface both bundles export and this bench holds a rule for (`RULES`), one verdict across the two
commits (`diff.<surface>`), its gate and its store; they are manual, run on purpose (`bazel test --gpu_work //measure:diffs`),
since a verdict produces both commits' sides. A verdict over a side on the device is a DEVICE ACTION (`DEVICE_SIDE_NEEDS`),
built on the platform those needs route it to. Which bundle is the reference for a ratio is chosen when the records are
read (`python -m fsla_devtools.results verdict --reference @baseline`).
"""

load("@bench_groups//:groups.bzl", "GATE", "GROUPS")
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

#: THE PROCESSES A COMPARISON SPREADS EACH ENTRY'S CALLS OVER (Blake, 2026-11-30: the bench's 2 and more): each bundle's
#: entries run in this many processes of it, their calls pooled, and a cross-bundle difference no larger than the
#: members' spread across those processes is refused by the verdict (fsla-devtools' `processes_per_bundle`)
PROCESSES = 2

#: THE ROUNDS OF A SESSION and the ACTIONS they run in (fsla-devtools' `device_session`: one action times `ROUNDS` rounds x
#: `REPS` reps of every member interleaved on one box, its setup paid once; Blake, 2026-12-03: one action): the verdict's
#: per-round ratios are over the rounds. `ACTIONS = k` would split them over k independent actions, k setups
ROUNDS = 8
REPS = 11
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
    """The attention reference's arms a group times: `flash`, and the group's own (`flash@T=...`), with parameters."""
    return dict([("flash", {})] + [(arm, params) for arm, params in group["flash_arms"]])

def _linear_arms(group):
    """The dense linear-attention reference's arms a group times (`linear@dk=...`), with parameters."""
    return dict([(arm, params) for arm, params in group["linear_arms"]])

def _entry(arm, cell):
    """A reference entry's name, `flash.<cell>` or `flash.T=....<cell>` (an arm's parameters after a `.`)."""
    return "%s.%s" % (arm.replace("@", "."), cell)

def _fact(cell):
    """The facts of a cell an FSLA arm takes it by (the subject roster's: its kind, whether it decodes, whether it continues)."""
    facts = CELLS[cell]
    return (facts["kind"], facts["decode_steps"] > 0, facts["context"] > 0)

def _timed(entries, arm):
    """The entries of `arm` in a bundle's exports, by the cell each times."""
    return {e["cells"][0]: name for name, e in entries.items() if e["kind"] == "timed" and e["params"].get("arm") == arm}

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

def _members(group, arms):
    flash, linear, members = _flash_arms(group), _linear_arms(group), []
    for arm in arms:
        if arm in flash or arm in linear:
            members += [":" + _entry(arm, cell) for cell in _qkv(group)]
            continue
        taken = [_fact(c) for c in _timed(CANDIDATE, arm)]
        if not taken:
            fail("group %s times %s, which the candidate exports no entry of" % (group["name"], arm))
        if group["forward"] or arm == "layer_decode_populated":
            # All layer cells are requested independently of which classes the candidate happens to export.
            expected = [c for c in group["cells"] if CELLS[c]["kind"] == "layer"]
        else:
            expected = [c for c in group["cells"] if CELLS[c]["kind"] != "qkv" and _fact(c) in taken]
        for bundle, entries in BUNDLES.items():
            members += _fsla_members(group, bundle, entries, arm, expected)
    return members

def _plan():
    """Every session and memory pass, in order, each `(name, members, is_memory, trace, jit)`, and the gate groups' session programs."""
    planned, gate = [], []
    for name, group in sorted(GROUPS.items()):
        everyone = []
        for arms in group["together"]:
            members = _members(group, arms)
            if not members:
                continue
            target = "session.%s.%s" % (name, "+".join(arms))
            planned.append((target, members, False, group["trace"], group["jit"]))
            everyone += [m for m in members if m not in everyone]
            if name in GATE:
                #: the session's action programs, every bundle built (its measurement is the device actions', never the gate's)
                gate += [":%s%s.program" % (target, ".action%d" % i if ACTIONS > 1 else "") for i in range(ACTIONS)]
        if everyone and not group["trace"]:
            planned.append(("memory." + name, everyone, True, [], group["jit"]))
    return planned, gate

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
    doc = "The dense linear-attention reference (flash-linear-attention's chunked kernel) on every QKV cell a group names it " +
          "on, an entry an arm and a cell: `<name>.<arm's parameters>.<cell>` (`<name>.dk=65536.<cell>`).",
    implementation = _linear_impl,
)

def _sessions_impl(name, visibility, workspace):
    for target, members, memory, trace, jit in _plan()[0]:
        if memory:
            continue
        _device_session(
            name = target,
            entries = members,
            needs = TIMING_NEEDS,
            processes_per_bundle = PROCESSES,
            rounds = ROUNDS,
            reps = REPS,
            actions = ACTIONS,
            workspace = workspace,
            venv = VENV,
            trace = list(trace),
            python_headers = PYTHON_HEADERS if jit else None,
            visibility = visibility,
        )

sessions = macro(
    doc = "Each group's sessions, `<name>.<group>.<arms>`, stored at their own labels.",
    implementation = _sessions_impl,
    attrs = {"workspace": attr.string(mandatory = True, configurable = False, doc = "the repository's module name")},
)

def _memory_impl(name, visibility, workspace):
    for target, members, memory, _trace, jit in _plan()[0]:
        if memory:
            _device_session(
                name = target,
                entries = members,
                memory = True,
                python_headers = PYTHON_HEADERS if jit else None,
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
    native.filegroup(name = name, srcs = _plan()[1], visibility = visibility)

gate_sessions = macro(
    doc = "The gate groups' session programs, every bundle built.",
    implementation = _gate_sessions_impl,
)

def _labels_impl(name, visibility, prefix):
    session_labels_file(
        name = name,
        labels = ["%s:%s" % (prefix, target) for target, _members, _memory, _trace, _jit in _plan()[0]],
        visibility = visibility,
    )

labels = macro(
    doc = "THE STORED LABELS, every session's and memory pass's (`@<workspace>//<package>:<name>`), which a test holds to " +
          "the store's form: a group's arm with parameters is part of its session's name.",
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
