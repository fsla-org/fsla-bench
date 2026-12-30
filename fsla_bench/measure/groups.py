"""Timing groups. One group selects one session and its separate memory pass.

A forward comparison selects the same boundary for FSLA and its reference. Controls isolate
a kernel, state source, projection or implementation. Diagnostic copies add a separate trace.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    name: str
    holds: str
    equal: tuple[str, ...]
    cells: tuple[str, ...]
    arms: tuple[str, ...]
    states: int | None = None
    #: the attention reference's arms this group registers itself: (arm, its parameters)
    flash_arms: tuple[tuple[str, dict], ...] = ()
    #: the heads a call draws, every cell of the group alike (FSLA's write heads, attention's heads)
    heads: int = 1
    #: the dense linear-attention reference's arms this group registers: (arm, its parameters)
    linear_arms: tuple[tuple[str, dict], ...] = ()
    #: what its sessions' timed calls trace: nothing (the replay's GPU time alone), which is every standard group's, or
    #: `cuda` (its per-kernel breakdown too), which only a diagnostic group's is (`diagnostic`)
    trace: tuple[str, ...] = ()
    #: whether a diagnostic form of this group exists: the same members, traced, stored at its own labels
    breakdown: bool = False
    #: whether its entries JIT-compile: its sessions are handed the graph's compiler and the interpreter's headers
    jit: bool = False
    #: THE GEOMETRY OF ITS FSLA LAYER CELLS as the group states it: each `(hidden width, write heads, read terms)` its layer
    #: cells may carry. `check` reads the registry's own fields and refuses a cell, or a baseline arm, that differs
    layers: tuple[tuple[int, int, int], ...] = ()
    forward: bool = False  # matched paper comparison, also included in the forward report


def attention(tokens: int, states: int, dv: int, fsla_cells: tuple[str, ...], heads: int = 1) -> Group:
    fair = "N = L, capacity-fair" if states == tokens else f"N {'>' if states > tokens else '<'} L, not capacity-fair"
    suffix = "" if heads == 1 else f"-h{heads}"
    return Group(f"prefill-stateless-op-synthetic-t{tokens}-n{states}-dv{dv}{suffix}",
                 f"{tokens} tokens and value width {dv}, bf16, attention {'one head' if heads == 1 else f'{heads} heads'}"
                 f" of width {dv}; FSLA's state N = {states} a head ({fair})",
                 ("tokens", "dv"), (*fsla_cells, f"qkv-L{tokens}-dv{dv}{suffix}"),
                 ("op_prefill_synthetic_stateless", "flash"), states, heads=heads)


def incremental(chunk: int, dv: int, contexts: tuple[int, ...], hidden: int = 0, heads: int = 1) -> Group:
    level = f"projected-h{hidden}-q{heads}" if hidden else "op"
    arms = tuple((f"flash@{level}_p{t}_fa2",
                  {"context": t, **({"hidden": hidden, "heads": heads} if hidden else {})}) for t in contexts)
    what = (f"with its QKV projection from hidden {hidden} for {heads} heads in one GEMM" if hidden
            else "attention alone, one head")
    return Group(f"prefill-continued-{level}-c{chunk}-dv{dv}-fa2",
                 f"{chunk} new tokens after T = {', '.join(map(str, contexts))} absorbed, value width {dv}, bf16: "
                 f"FlashAttention over the T + c cache, bottom-right causal, {what}",
                 ("tokens", "dv"), (f"qkv-L{chunk}-dv{dv}",), tuple(a for a, _ in arms), None, arms)


def flash_controls(tokens: int, dv: int, hidden: int):
    """Compare torch backends at one boundary and head configuration per group."""
    for scope in ("op", "projected"):
        for heads, kv_heads in ((1, 1), (4, 4), (16, 16), (16, 4), (64, 64), (64, 4)):
            width = hidden if scope == "projected" else 0
            base = {"hidden": width, "kv_heads": kv_heads}
            prefix = f"{scope}_prefill_stateless_h{width}_kv{kv_heads}"
            arms = ((f"flash@{prefix}_fa2", base), (f"flash@{prefix}_fa4", {**base, "impl": "FA4"}))
            suffix = f"-h{heads}" if heads != 1 else ""
            yield Group(f"prefill-stateless-{scope}-h{hidden}-t{tokens}-q{heads}-kv{kv_heads}-dispatch",
                        "FA2 and FA4 with the same geometry via torch", (), (f"qkv-L{tokens}-dv{dv}{suffix}",),
                        tuple(dict(arms)), flash_arms=arms, heads=heads, breakdown=True)


HIDDENS = (1024, 2048, 4096, 8192)
#: the hidden width the groups' standard names and the hidden-free arms (the decode step, attention alone) belong to
CENTRE_HIDDEN = 2048


SWEEP_CELLS = (
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T65536-w1024-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T65536-w4096-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T65536-w8192-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-256x256-T65536-w2048-q4-h4-g4-s7401", "layer-alt-entmax1.5-32x64x32-T65536-w2048-q4-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-h4-g4-s7401",
    "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q16-h4-g4-s7401",
    "layer-dense-softmax-16x16x16x16-T65536-w2048-q4-h4-g4-s7401",
)

# The centre draw is fixed across length, batch, width, grid, state size, gain and read terms.
CENTRE = "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q4-h4-g4-s7401"
CENTRE_DENSE = "layer-dense-softmax-16x16x16x16-T65536-w2048-q4-h4-g4-s7401"
STATE_CELLS = (CENTRE, CENTRE_DENSE,
               "layer-alt-entmax1.5-16x16-T65536-w2048-q4-h4-g4-s7401",
               "layer-dense-softmax-16x16-T65536-w2048-q4-h4-g4-s7401",
               "layer-alt-entmax1.5-16x16x16-T65536-w2048-q4-h4-g4-s7401",
               "layer-dense-softmax-16x16x16-T65536-w2048-q4-h4-g4-s7401",
               "layer-alt-entmax1.5-32x32x32x32-T65536-w2048-q4-h4-g4-s7401",
               "layer-dense-softmax-32x32x32x32-T65536-w2048-q4-h4-g4-s7401")
LENGTHS = (4096, 8192, 16384, 32768, 131072, 262144, 524288, 1048576)
READ_CELLS = {2: "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q2-h4-g4-s7401",
              8: "layer-alt-entmax1.5-16x16x16x16-T65536-w2048-q8-h4-g4-s7401"}
BATCH_CELLS = {4: ("layer-alt-entmax1.5-16x16x16x16-T65536-w2048-b4-q4-h4-g4-s7401", "qkv-L65536-dv64-h16-b4"),
               16: ("layer-alt-entmax1.5-16x16x16x16-T65536-w2048-b16-q4-h4-g4-s7401", "qkv-L65536-dv64-h16-b16")}
GAIN_CELLS = tuple(CENTRE.replace("-g4-", suffix) for suffix in ("-", "-g4-", "-g8-", "-g16-"))
GAIN_EQUAL = ("seed", "routing", "tokens", "B", "dv", "dtype")


def length_cell(tokens: int) -> str:
    return f"layer-alt-entmax1.5-16x16x16x16-T{tokens}-w2048-q4-h4-g4-s7401"


PREFIXES = (4096, 16384, 65536, 262144, 1048576)
SCOPES = ("op", "projected", "layer")


def _flash_groups(mode, cells, hidden, tokens, *, terms=4, prefixes=(0,), suffix="", qkv=None, breakdown=False, scopes=SCOPES):
    """One native FA4 member per prefix. The QKV cell identifies the new tokens and query heads."""
    operation = "decode" if mode == "populated" else "prefill"
    qkv = qkv or f"qkv-L{tokens}-dv64-h{4 * terms}"
    for scope in scopes:
        subject = f"{scope}_{operation}_{mode}"
        width = 0 if scope == "op" else hidden
        arms = tuple((f"flash@{subject}_h{width}_p{prefix}",
                      {"impl": "FA4", "native": 1, "scope": scope, "context": prefix, "kv_heads": 4,
                       "hidden": width, "retain": int(mode != "stateless")}) for prefix in prefixes)
        yield Group(f"{operation}-{mode}-{scope}-h{hidden}{suffix}", f"{subject} beside native causal FA4",
                    () if operation == "decode" else ("tokens", "dv"), (*cells, qkv), (subject, *dict(arms)),
                    flash_arms=arms, layers=((hidden, 4, terms),), heads=4, jit=True, forward=True, breakdown=breakdown)


def _linear_arm(scope, hidden, slots, segment=0):
    return (f"linear@{scope}_prefill_stateless_h{hidden}_n{slots}_s{segment}",
            {"dk": slots, "hidden": hidden, "scope": scope, "segment": segment, "retain": 0})


def _linear_groups(cells, hidden, slots, *, terms=(4,), scopes=SCOPES):
    """Match slots per write head and register each segment length as a distinct experiment."""
    splits = {65536: (1024, 8192), 1048576: (1024, 512)}
    for scope in scopes:
        for segment in ((0,) if scope == "op" else (0, *splits.get(slots, ()))):
            arm = _linear_arm(scope, hidden, slots, segment)
            suffix = f"-s{segment}" if segment else ""
            yield Group(f"prefill-stateless-{scope}-h{hidden}-t65536-n{slots}-fla{suffix}",
                        f"Normalized FLA at dk={slots}, the FSLA slot count", ("tokens", "dv"),
                        (*cells, "qkv-L65536-dv64-h4"), (f"{scope}_prefill_stateless", arm[0]),
                        slots, heads=4, linear_arms=(arm,), layers=tuple((hidden, 4, g) for g in terms),
                        jit=True, forward=True)


def _control_groups(operation, mode, cells, hidden, *, heads=4, terms=4, suffix="", equal=()):
    """Use the same layer input at all three boundaries without a cross-system reference."""
    for scope in SCOPES:
        subject = f"{scope}_{operation}_{mode}"
        yield Group(f"{operation}-{mode}-{scope}-h{hidden}{suffix}", f"FSLA {subject} control",
                    equal, cells, (subject,), heads=heads, layers=((hidden, heads, terms),), breakdown=True)


def forward_groups():
    for hidden in HIDDENS:
        cells = tuple(f"layer-alt-entmax1.5-16x16x16x16-T{p}-w{hidden}-q4-h4-g4-dec1-s7430" for p in PREFIXES)
        dense = tuple(c.replace("alt-entmax1.5", "dense-softmax") for c in cells) if hidden == CENTRE_HIDDEN else ()
        # A single input offset suffices for a zero-state control. No history is constructed.
        yield from _control_groups("decode", "empty", cells[:1] + dense[:1], hidden)
        yield from _flash_groups("populated", cells + dense, hidden, 1, prefixes=PREFIXES, breakdown=True)
        if hidden == CENTRE_HIDDEN:
            yield from _flash_groups("populated", cells[:1], hidden, 1, prefixes=PREFIXES[:1], suffix="-pilot")
        for chunk in (128, 256, 1024, 4096):
            sources = tuple(f"layer-alt-entmax1.5-16x16x16x16-T{chunk}-w{hidden}-q4-h4-g4-ctx{p}-s7431"
                            for p in PREFIXES)
            yield from _flash_groups("continued", sources, hidden, chunk, prefixes=PREFIXES, suffix=f"-c{chunk}",
                                     breakdown=True)

    for tokens in sorted((*LENGTHS, 65536)):
        cells = (CENTRE, CENTRE_DENSE) if tokens == 65536 else (length_cell(tokens),)
        for mode in ("stateless", "retaining"):
            yield from _flash_groups(mode, cells, CENTRE_HIDDEN, tokens, suffix=f"-t{tokens}", breakdown=True)

    for tokens in LENGTHS:
        cell = f"layer-alt-entmax1.5-16x16x16x16-T{tokens}-w2048-h4-g4-s7401"
        yield from _flash_groups("stateless", (cell,), CENTRE_HIDDEN, tokens, terms=1,
                                 suffix=f"-t{tokens}-terms1", scopes=("layer",))

    # Preserve the individual geometry, batch, read-term and gain experiments as single-scope groups.
    for i, cell in enumerate(SWEEP_CELLS[1:-1], 1):
        width = {1: 1024, 2: 4096, 3: 8192}.get(i, CENTRE_HIDDEN)
        terms = {6: 1, 7: 16}.get(i, 4)
        axis = {4: "-d2", 5: "-d3", 6: "-terms1", 7: "-terms16"}.get(i, "")
        for mode in ("stateless", "retaining"):
            yield from _flash_groups(mode, (cell,), width, 65536, terms=terms, suffix=f"-t65536{axis}", breakdown=True)
        if width != CENTRE_HIDDEN:
            yield from _linear_groups((cell,), width, 65536, scopes=("projected",))
    for mode in ("stateless", "retaining"):
        for terms, cell in READ_CELLS.items():
            yield from _flash_groups(mode, (cell,), CENTRE_HIDDEN, 65536, terms=terms, suffix=f"-t65536-terms{terms}")
        for batch, (cell, qkv) in BATCH_CELLS.items():
            yield from _flash_groups(mode, (cell,), CENTRE_HIDDEN, 65536, suffix=f"-t65536-b{batch}", qkv=qkv)
        yield from _control_groups("prefill", mode, GAIN_CELLS, CENTRE_HIDDEN, suffix="-t65536-gain", equal=GAIN_EQUAL)
    for i, slots in enumerate((65536, 256, 4096, 1048576)):
        cells = STATE_CELLS[2 * i:2 * i + 2]
        if slots == 65536:
            yield from _linear_groups(SWEEP_CELLS[:1] + SWEEP_CELLS[4:], CENTRE_HIDDEN, slots,
                                      terms=(1, 4, 16), scopes=("projected",))
            yield from _linear_groups(cells, CENTRE_HIDDEN, slots, scopes=("op", "layer"))
        else:
            yield from _linear_groups(cells, CENTRE_HIDDEN, slots)
            yield from _control_groups("prefill", "retaining", cells, CENTRE_HIDDEN, suffix=f"-t65536-n{slots}")


def controls():
    for scope in ("op", "layer"):
        arms = tuple(_linear_arm(scope, 256, 2 ** n) for n in range(16, 5, -1))
        yield Group(f"prefill-stateless-{scope}-h256-t65536-fla-features", "Normalized FLA feature-width sweep",
                    (), ("qkv-L65536-dv64",), tuple(dict(arms)), linear_arms=arms, jit=True, breakdown=True)
    for hidden, heads, gain in ((256, 4, 1), (256, 4, 4), (4096, 64, 4)):
        suffix = "" if gain == 1 else f"-g{gain}"
        cell = f"layer-alt-entmax1.5-256x256-T65536-w{hidden}-h{heads}{suffix}-dec1-s12"
        yield from _control_groups("decode", "empty", (cell,), hidden, heads=heads, terms=1, suffix=f"-gain{gain}")
    cells = tuple(f"layer-alt-entmax1.5-256x256-T65536-w256-h4{g}-s11" for g in ("", "-g4", "-g16"))
    yield from _control_groups("prefill", "stateless", cells, 256, terms=1, suffix="-t65536-gain", equal=GAIN_EQUAL)
    for arm in ("kernel_carry_plan", "kernel_carry"):
        yield Group(arm.replace("_", "-"), arm, (), ("carry-alt-k4-256x256-T65536-s6276",), (arm,))


def producer(cell: str, hidden: int, heads: int, terms: int = 1) -> Group:
    return Group(f"kernel-produce-prefill-{cell.removeprefix('layer-')}", f"Producer on {cell}", (), (cell,),
                 ("kernel_produce_prefill",), layers=((hidden, heads, terms),))


def steps(name: str, cells: tuple[str, ...]):
    for subject in ("kernel_decode", "op_decode_synthetic"):
        yield Group(f"decode-synthetic-{subject.split('_')[0]}-{name}", "Decode using the cell's state and operands",
                    (), cells, (subject,), breakdown=True)


def _standard(groups):
    result = {}
    for group in groups:
        if group.name in result:
            raise ValueError(f"duplicate timing group {group.name}")
        result[group.name] = group
    return result


STANDARD = _standard((
    *forward_groups(),
    *controls(),
    attention(64, 256, 64, ("carry-alt-k4-16x16-T64-s45259",)),
    attention(128, 4096, 64, ("carry-dense-64x64-T128-carried-s24883",)),
    attention(256, 4096, 64, ("carry-dense-64x64-T256-sup0.25-carried-s48269", "carry-dense-64x64-T256-sup0.25-s59002",
                              "carry-dense-16x16x16-T256-s59466", "carry-alt-k4-16x16x16-T256-s18771")),
    attention(256, 65536, 64, ("carry-dense-16x16x16x16-T256-s54980", "carry-alt-k2-16x16x16x16-T256-s58751")),
    attention(1024, 65536, 32, ("carry-alt-k4-256x256-T1024-dv32-s29602",)),
    attention(1024, 256, 64, ("carry-dense-16x16-T1024-s3777", "carry-alt-k4-16x16-T1024-s59245")),
    attention(1024, 65536, 64, ("carry-dense-256x256-T1024-s37409", "carry-alt-k4-256x256-T1024-s26361",
                                "carry-alt-k16-256x256-T1024-s16783",
                                "carry-cohort-k4-c64-256x256-T1024-s26362", "carry-cohort-k16-c64-256x256-T1024-s61237",
                                "carry-dense-256x256-T1024-sup0.5-s32062")),
    attention(1024, 65536, 128, ("carry-alt-k4-256x256-T1024-dv128-s52396",)),
    attention(1792, 65536, 64, ("carry-alt-k4-256x256-T1792-s5695",)),
    attention(4096, 65536, 64, ("carry-alt-k4-256x256-T4096-s39032",)),
    attention(16384, 16384, 64, ("carry-dense-128x128-T16384-s59332", "carry-alt-k4-128x128-T16384-s11131")),
    attention(16384, 65536, 64, ("carry-dense-256x256-T16384-s20281", "carry-alt-k16-256x256-T16384-s9466",
                                 "carry-alt-k4-256x256-T16384-s39770", "carry-cohort-k16-c64-256x256-T16384-s35771")),
    attention(65536, 65536, 64, ("carry-dense-256x256-T65536-s36208", "carry-alt-k4-256x256-T65536-s6276")),
    attention(65536, 65536, 64, ("carry-dense-256x256-T65536-h4-s41917", "carry-alt-k4-256x256-T65536-h4-s28843"), heads=4),
    producer("layer-alt-entmax1.5-64x64-T2048-w512-b2-s0", 512, 8),
    producer("layer-dense-softmax-64x64-T512-w512-b2-s2", 512, 8),
    producer("layer-dense-softmax-64x64-T4096-w512-b2-s6", 512, 8),
    producer("layer-alt-entmax1.5-8x8x8x8-T512-w512-b2-g8-s3", 512, 8),
    *steps("small", ("decode-dense-16x16-s7101", "decode-alt-k4-64x64-s7102", "decode-alt-k4-64x64-q2-s7102",
                    "decode-alt-k4-64x64-q4-s7102", "decode-alt-k4-64x64-dv32-s7102",
                    "decode-alt-k4-64x64-q2-dv32-s7102", "decode-alt-k4-64x64-q4-dv32-s7102",
                    "decode-alt-k4-16x16x16-s7103", "decode-alt-k4-16x16x16-q4-s7103", "decode-alt-k4-16x16x16x16-s7104",
                    "decode-alt-k4-16x16x16x16-q4-s7104")),
    *steps("design", ("decode-alt-k4-256x256-carried-s7105", "decode-alt-k4-256x256-carried-h4-s7106",
                     "decode-alt-k4-256x256-q4-carried-h4-s7106", "decode-dense-256x256-carried-h4-s7107")),
    *steps("carried", ("decode-alt-k2-16x16x16x16-q4-carried-h4-s7433", "decode-dense-16x16x16x16-q4-carried-h4-s7433")),
    *(incremental(c, 64, (0, 4096, 16384, 65536, 262144, 1048576)) for c in (1024, 4096, 16384)),
    *(incremental(c, 64, (0, 4096, 16384, 65536, 262144), hidden=2048, heads=16) for c in (1024, 4096)),
    *flash_controls(65536, 64, 256),
))


# Gain sweeps are candidate-only controls. The pilot covers per-sequence prompt length,
# independently of batch size or the length of a populated prefix.
PAPER = {name: g for name, g in STANDARD.items() if g.forward or g.cells == GAIN_CELLS}
_LONG_PROMPTS = {length_cell(tokens) for tokens in LENGTHS if tokens >= 524288}
PILOT = {name: g for name, g in PAPER.items() if g.cells[0] in _LONG_PROMPTS}


def diagnostic(group: Group) -> Group:
    """THE BREAKDOWN FORM of a standard group: the same cells, arms and sessions, each timed call followed by a replay under
    activity tracing outside the timed window (`trace`), so a member's kernel spans are read beside its time. Its sessions
    store at their own labels (`diag-<group>`), never a standard session's, and no memory pass repeats the group's."""
    return dataclasses.replace(group, name=f"diag-{group.name}", holds=f"the breakdown of {group.name}: {group.holds}",
                               trace=("cuda",), breakdown=False)


#: every group with a breakdown claim has its diagnostic form beside it; a standard group traces nothing
DIAGNOSTICS = {d.name: d for d in (diagnostic(g) for g in STANDARD.values() if g.breakdown)}
GROUPS = {**STANDARD, **DIAGNOSTICS}
GATE = ("decode-empty-layer-h2048", "decode-populated-layer-h2048-pilot", "prefill-stateless-op-h2048-t65536-n256-fla")


def check(group: Group, registry) -> None:
    """Refuses a group whose cells the registry lacks or whose cells break its claim, read off the cells' own fields
    (`fsla_devtools.cells.form.Cell`): an `equal` field with two values, an FSLA cell whose state count is not the
    group's N, a cell drawing other than the group's heads, an attention cell that is not bf16; a layer cell whose hidden
    width, write heads and read terms are not one of the group's stated `layers` (a group with layer cells states them), an arm
    whose hidden width no stated layer has, and attention cells whose query heads are not a stated layer's write heads times
    its read terms where the group times FA4; a dense linear arm of a group that states N whose feature dimension is not N."""
    from fsla_devtools.cells import build

    missing = sorted(set(group.cells) - set(registry.cells))
    if missing:
        raise KeyError(f"group {group.name} names cells the central registry does not hold: {missing}")
    cells = {c: build(registry.cell(c)) for c in group.cells}
    for field in group.equal:
        values = {c: getattr(cell, field) for c, cell in cells.items()}
        if len(set(values.values())) != 1:
            raise ValueError(f"group {group.name} holds {field} equal, but its cells carry {values}")
    _check_layers(group, cells)
    if group.forward:
        scope, operation, state = group.arms[0].split("_")
        if scope not in SCOPES or not group.name.removeprefix("diag-").startswith(f"{operation}-{state}-{scope}-"):
            raise ValueError(f"wrong subject for {group.name}")
        for arm, params in (*group.flash_arms, *group.linear_arms):
            if params["scope"] != scope or bool(params["retain"]) != (state != "stateless"):
                raise ValueError(f"{arm} scope or retention differs from {group.arms[0]}")
    if group.states is None:
        return
    for c, cell in cells.items():
        if cell.kind in ("carry", "layer") and group.states != cell.routing.N:
            raise ValueError(f"group {group.name} claims N = {group.states}, but {c} has {cell.routing.N} states")
        if group.heads != cell.H:
            raise ValueError(f"group {group.name} claims {group.heads} head(s) a call, but {c} draws {cell.H}")
        if cell.kind == "qkv" and cell.dtype != "bf16":
            raise ValueError(f"group {group.name} claims bf16 attention, but {c} is {cell.dtype}")
    for arm, params in group.linear_arms:
        if params["dk"] != group.states:
            raise ValueError(f"group {group.name} claims N = {group.states} slots, but {arm} has a feature dimension of "
                             f"{params['dk']}: FLA's dk is FSLA's slot count")


def _check_layers(group: Group, cells: dict) -> None:
    """The group's stated geometry against the registry's fields, never the cells' names or seeds."""
    stated = set(group.layers)
    found = {c: (cell.hidden_size, cell.H, cell.group) for c, cell in cells.items() if cell.kind == "layer"}
    if found and not stated:
        raise ValueError(f"group {group.name} holds layer cells and states no (hidden, heads, terms) for them")
    for c, got in found.items():
        if got not in stated:
            raise ValueError(f"group {group.name} states layers {sorted(stated)}, but {c} is (hidden, write heads, read "
                             f"terms) = {got}")
    if not found:
        return
    hiddens = {hidden for hidden, _, _ in stated}
    arms = (*group.flash_arms, *group.linear_arms)
    for arm, params in arms:
        if params.get("hidden") and params["hidden"] not in hiddens:
            raise ValueError(f"group {group.name} stands {arm} beside layer cells of hidden {sorted(hiddens)}")
    if group.flash_arms:
        queries = {heads * terms for _, heads, terms in stated}
        for c, cell in cells.items():
            if cell.kind == "qkv" and cell.H not in queries:
                raise ValueError(f"group {group.name} stands FA4 beside layer cells of {sorted(queries)} query heads, but "
                                 f"{c} has {cell.H}")
        for arm, params in group.flash_arms:
            if params.get("kv_heads") not in {heads for _, heads, _ in stated}:
                raise ValueError(f"group {group.name} has mismatched KV heads for {arm}")
            if params.get("heads") and params["heads"] not in queries:
                raise ValueError(f"group {group.name} stands {arm} beside layer cells of {sorted(queries)} query heads")


def check_labels(groups) -> None:
    """Refuses an arm label two groups, or one group's arms, give different parameters: a label names one arm, and a session's
    entries are declared by it."""
    seen: dict[str, tuple[dict, str]] = {}
    for group in groups:
        for arm, params in (*group.flash_arms, *group.linear_arms):
            if arm in seen and seen[arm][0] != params:
                raise ValueError(f"the arm {arm} is {seen[arm][0]} in group {seen[arm][1]} and {params} in group {group.name}")
            seen.setdefault(arm, (params, group.name))


def described() -> dict:
    """Every group, checked against the central registry, as plain data: what the sessions' macro reads (`GROUPS`, by
    name, each its fields; `GATE`)."""
    from fsla_devtools.cells import central

    check_labels(GROUPS.values())
    for group in GROUPS.values():
        check(group, central())
    return {"GROUPS": {name: dict(dataclasses.asdict(group), paper=name in PAPER, pilot=name in PILOT)
                       for name, group in GROUPS.items()}, "GATE": list(GATE), "TRAINING": training_matrix()[0]}


TRAINING_PHASES = ("step", "forward", "backward")


def training_matrix():
    """One entry per method, geometry and phase. Comparisons may reuse either endpoint."""
    from fsla_devtools.cells import cell

    members, pairs = {}, []

    def add(method, name, phase, dk=None):
        c = cell(name)
        if (c.B, c.dv, c.dtype) != (1, 64, "bf16"):
            raise ValueError(f"unexpected training cell {name}")
        key = f"{method}.{phase}." + (f"dk{dk}." if dk is not None else "") + name
        subject = f"layer_training_{phase}_stateless"
        if method == "fsla":
            if (c.hidden_size, c.H, c.gain, c.seed) != (CENTRE_HIDDEN, 4, 4, 7401):
                raise ValueError(f"unexpected training layer {name}")
            owner = f"@candidate//:{subject}_{name}"
            executor = "measure.provider:timed"
            params = {"arm": subject, "scope": "layer"}
        else:
            if not c.causal or c.seed != 0:
                raise ValueError(f"unexpected training reference {name}")
            owner = f"//measure:training.{key}"
            executor = "fsla_bench.measure.training:timed"
            params = {"method": method, "phase": phase, "hidden": CENTRE_HIDDEN, "kv_heads": 4}
            if dk is not None:
                params["dk"] = dk
        members[key] = {
            "method": method,
            "phase": phase,
            "cell": name,
            "owner": owner,
            "params": params,
            "executor": executor,
            "subject": subject,
            "tokens": c.tokens,
            "timing": "//measure:training_session." + key,
            "memory": "//measure:training_memory." + key,
        }
        return key

    for phase in TRAINING_PHASES:
        for terms in (4, 1):
            for tokens in sorted((*LENGTHS, 65536)):
                layer = length_cell(tokens)
                if terms == 1:
                    layer = layer.replace("-q4-", "-")
                if cell(layer).group != terms or cell(layer).routing.N != 16**4:
                    raise ValueError(layer)
                left = add("fsla", layer, phase)
                right = add("fa4", f"qkv-L{tokens}-dv64-h{terms * 4}", phase)
                pairs.append({
                    "sweep": "length",
                    "phase": phase,
                    "terms": terms,
                    "tokens": tokens,
                    "slots": 16**4,
                    "candidate": left,
                    "reference": right,
                })
        for layer in STATE_CELLS:
            c = cell(layer)
            if c.group != 4 or c.tokens != 65536:
                raise ValueError(layer)
            left = add("fsla", layer, phase)
            right = add("fla", "qkv-L65536-dv64-h4", phase, c.routing.N)
            pairs.append({
                "sweep": "state",
                "phase": phase,
                "terms": 4,
                "slots": c.routing.N,
                "tokens": c.tokens,
                "candidate": left,
                "reference": right,
            })
    return members, pairs
