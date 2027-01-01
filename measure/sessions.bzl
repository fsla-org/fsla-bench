"""Sessions for one FSLA candidate and the selected reference methods.

Each member has independent workers. Diagnostic sessions add kernel traces.
A separate memory pass uses the same roster.
"""

load("@bench_groups//:groups.bzl", "GATE", "GROUPS", "TRAINING")
load("@candidate//:exports.bzl", CANDIDATE = "ENTRIES")
load("@fsla_cells//:cells.bzl", "CELLS")
load("@bench_env//:flags.bzl", "VENV")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _device_session = "device_session",
    _timing_entry = "timing_entry",
)
load("//bazel:defs.bzl", "session_labels_file")

load(":policy.bzl", "ACTIONS", "PROCESSES", "PYTHON_HEADERS", "REPS", "ROUNDS", "TIMING_NEEDS")

PILOT_REPS = 3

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
    scope = arm.split("_")[0]
    return {
        e["cells"][0]: name
        for name, e in entries.items()
        if e["kind"] == "timed" and e["params"].get("arm") == arm and e["params"].get("scope") == scope
    }

def _members(group):
    flash, linear, members = _flash_arms(group), _linear_arms(group), []
    for arm in group["arms"]:
        if arm in flash or arm in linear:
            members += [":" + _entry(arm, cell) for cell in _qkv(group)]
            continue
        expected = [c for c in group["cells"] if CELLS[c]["kind"] != "qkv"]
        if not expected:
            fail("group %s requests %s without FSLA cells" % (group["name"], arm))
        have = _timed(CANDIDATE, arm)
        missing = [c for c in expected if c not in have]
        if missing:
            fail("group %s times %s on cells the candidate exports no entry of it for: %s" % (group["name"], arm, missing))
        members += ["@candidate//:" + name for name in sorted([have[c] for c in expected])]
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
            programs["paper_session"][name] = members
            programs["paper_memory"][name] = members
            # A configuration shared by several comparisons has one timing and one memory label.
            for entry in members:
                role = "candidate" if entry.startswith("@candidate//") else "reference"
                key = entry.split(":")[1]
                for mode in ("session", "memory"):
                    kind = role + "_" + mode
                    programs[kind][key] = [entry]
                    origins[(kind, key)] = group
            if group["pilot"]:
                programs["pilot_session"][name] = members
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
    doc = "The gate groups' session programs, including the candidate entries.",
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
