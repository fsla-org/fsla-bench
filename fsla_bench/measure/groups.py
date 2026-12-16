"""THE GROUPS: which central cells launch together, the claim they hold, and which arms are timed in one session.

A GROUP is a selection of central cells (`fsla_devtools.cells`) and its relation: `holds`, the claim in words; `equal`,
the parameters every cell of the group carries with one value; and `together`, the arm sets each timed in one session
over the group's cells, in every checkout a run measures. `check` holds a group to its claim against the central
registry. Bazel reads this file: the bench's `groups` extension (`bazel/private/groups.bzl`) runs `described()` and writes the
groups as Starlark (`@bench_groups//:groups.bzl`), which the sessions' macro (`measure/sessions.bzl`) declares targets
over -- a group that breaks its claim fails the fetch.

    attention(tokens, states, dv, cells, heads) FSLA's carry cells of one length, state count N and value width beside
                                                the attention cell of that length and width; each arm of
                                                `ATTENTION_ARMS` timed beside `flash` in its own session; `heads` the
                                                heads every cell draws a call
    layer(cell)                                 a layer cell (its input, and the routing and gain its layer is built
                                                with); its producer timed alone
    carry(cell)                                 a carry cell: its carry (the op's call: the planning launch and the
                                                carry) and its planning launch, each timed alone
    steps(cells)                                THE DECODE STEP: decode cells (one step's routing at a stated density,
                                                its read heads, its value width and the state it steps from), the
                                                step timed on each, one session
    layer_prefill(cell, ...)                    THE LAYER-LEVEL PREFILL: FSLA's stateless prefill beside
                                                FlashAttention with its QKV projection, one session; each of the op's
                                                stages (`LAYER_STAGES`) in its own
    incremental(chunk, dv, contexts, ...)       THE INCREMENTAL CELL (ruled 2026-10-18): c = `chunk` new tokens after
                                                each context T, FlashAttention over the T + c KV cache (with `hidden`,
                                                its QKV projection for `heads` heads too), every context in one session
    implementations(tokens, dv, hidden)         FLASHATTENTION'S IMPLEMENTATIONS on the attention cell of that length and
                                                width, one head: torch's own FA2 and the CuTe DSL FA4 (`impl`), each
                                                alone and with its QKV projection from `hidden`, one session
    filled(tokens, dv, hidden, kv_heads, heads) FLASHATTENTION WHERE THE CARD IS FULL AND UNDER GROUPED QUERIES: FA2 and FA4,
                                                op and layer level, on the attention cells of `heads` query heads
                                                (multi-head, and `kv_heads` shared by each query head's group), one
                                                session, with the kernels' breakdown
    dense_linear(tokens, dv, dks, hidden)       STANDARD LINEAR ATTENTION AT FSLA'S STATE SIZE: FLA's `chunk_linear_attn`
                                                at each feature dimension `dk` of `dks` on the attention cell of that
                                                length and width, at the op level and at the layer level (the hidden
                                                state's projections, the feature map, the normalized op and the output
                                                projection, from `hidden`), a session each level, with the kernels' breakdown

`GATE` names the groups whose session programs the bench's own gate builds (`//measure:sessions`).
The capacity-fair comparison is at N = L; a group's claim says
whether its FSLA cells' state count equals their tokens.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    name: str
    holds: str
    equal: tuple[str, ...]
    cells: tuple[str, ...]
    together: tuple[tuple[str, ...], ...]
    states: int | None = None
    #: the attention reference's arms this group registers itself: (arm, its parameters)
    flash_arms: tuple[tuple[str, dict], ...] = ()
    #: the heads a call draws, every cell of the group alike (FSLA's write heads, attention's heads)
    heads: int = 1
    #: the dense linear-attention reference's arms this group registers: (arm, its parameters)
    linear_arms: tuple[tuple[str, dict], ...] = ()
    #: what its sessions' timed calls trace: nothing (the replay's GPU time alone) or `cuda` (its per-kernel breakdown too)
    trace: tuple[str, ...] = ()
    #: whether its entries JIT-compile (Triton): its sessions are handed the graph's compiler and the interpreter's headers
    jit: bool = False


#: FSLA's arms an attention group times, EACH IN ITS OWN SESSION beside `flash`: a session holds every member set up at
#: once, so one FSLA arm a session bounds the device memory a group needs
ATTENTION_ARMS = ("prefill",)


def attention(tokens: int, states: int, dv: int, fsla_cells: tuple[str, ...], heads: int = 1) -> Group:
    fair = "N = L, capacity-fair" if states == tokens else f"N {'>' if states > tokens else '<'} L, not capacity-fair"
    suffix = "" if heads == 1 else f"-h{heads}"
    return Group(f"L{tokens}-N{states}-dv{dv}{suffix}",
                 f"{tokens} tokens and value width {dv}, bf16, attention {'one head' if heads == 1 else f'{heads} heads'}"
                 f" of width {dv}; FSLA's state N = {states} a head ({fair})",
                 ("tokens", "dv"), (*fsla_cells, f"qkv-L{tokens}-dv{dv}{suffix}"),
                 tuple((arm, "flash") for arm in ATTENTION_ARMS), states, heads=heads)


def incremental(chunk: int, dv: int, contexts: tuple[int, ...], hidden: int = 0, heads: int = 1) -> Group:
    level = f"-h{hidden}x{heads}" if hidden else ""
    arms = tuple((f"flash@T={t}" + (f",h={hidden}x{heads}" if hidden else ""),
                  {"context": t, **({"hidden": hidden, "heads": heads} if hidden else {})}) for t in contexts)
    what = (f"with its QKV projection from hidden {hidden} for {heads} heads in one GEMM" if hidden
            else "attention alone, one head")
    return Group(f"inc-c{chunk}-dv{dv}{level}",
                 f"{chunk} new tokens after T = {', '.join(map(str, contexts))} absorbed, value width {dv}, bf16: "
                 f"FlashAttention over the T + c cache, bottom-right causal, {what}",
                 ("tokens", "dv"), (f"qkv-L{chunk}-dv{dv}",), (tuple(a for a, _ in arms),), None, arms)


def implementations(tokens: int, dv: int, hidden: int) -> Group:
    """FLASHATTENTION'S IMPLEMENTATIONS SIDE BY SIDE on the attention cell of `tokens` and value width `dv`, one head,
    causal: torch's own FA2 (`flash`) and FA4 (`impl` FA4, Blackwell's), each at the op level (attention alone) and at
    the layer level (with its QKV projection from hidden `hidden`, the output projection outside), one session."""
    layer = {"hidden": hidden, "heads": 1}
    arms = (("flash@FA4", {"impl": "FA4"}), (f"flash@h={hidden}x1", layer),
            (f"flash@FA4,h={hidden}x1", {"impl": "FA4", **layer}))
    return Group(f"fa-impls-L{tokens}-dv{dv}",
                 f"{tokens} tokens and value width {dv}, bf16, attention one head, causal: torch's FA2 and FA4, each "
                 f"alone and with its QKV projection from hidden {hidden}, the output projection outside both",
                 ("tokens", "dv"), (f"qkv-L{tokens}-dv{dv}",), (("flash", *(arm for arm, _ in arms)),), None, arms)


def filled(tokens: int, dv: int, hidden: int, kv_heads: int, heads: tuple[int, ...]) -> Group:
    """FLASHATTENTION WHERE THE CARD IS FULL, multi-head and grouped-query, on the attention cells of `tokens`, value
    width `dv` and each of `heads` query heads, causal: torch's FA2 (`flash`) and FA4 (`impl` FA4), each at the op level
    and the layer level (its QKV projection from hidden `hidden`), each with the cell's own heads' keys and values
    (G = 1) and with `kv_heads` of them shared by each group of the cell's G = heads / kv_heads query heads. Every arm runs
    on every cell, so the arm `kv_heads` on the cell of `kv_heads` heads is the multi-head arm again (a repeat of it)."""
    arms = []
    for impl in (None, "FA4"):
        for projected in (False, True):
            for shared in (False, True):
                words = [impl] if impl else []
                words += [f"h={hidden}"] if projected else []
                words += [f"kv={kv_heads}"] if shared else []
                if words:
                    arms.append(("flash@" + ",".join(words),
                                 {**({"impl": impl} if impl else {}), **({"hidden": hidden} if projected else {}),
                                  **({"kv_heads": kv_heads} if shared else {})}))
    arms = tuple(arms)
    return Group(f"fa-fill-L{tokens}-dv{dv}-kv{kv_heads}",
                 f"{tokens} tokens and value width {dv}, bf16, causal, attention on cells of {', '.join(map(str, heads))} "
                 f"query heads: torch's FA2 and FA4, each alone and with its QKV projection from hidden {hidden}, each "
                 f"with the cell's heads' keys and values and with {kv_heads} shared by each group of query heads "
                 f"(G = {', '.join(str(n // kv_heads) for n in heads)}), the output projection outside",
                 ("tokens", "dv"), tuple(f"qkv-L{tokens}-dv{dv}" + (f"-h{n}" if n != 1 else "") for n in heads),
                 ((("flash", *(arm for arm, _ in arms))),), None, arms, trace=("cuda",))


def dense_linear(tokens: int, dv: int, dks: tuple[int, ...], hidden: int) -> Group:
    """STANDARD LINEAR ATTENTION AT FSLA'S STATE SIZE on the attention cell of `tokens` and `dv`, one head: FLA's
    `chunk_linear_attn` with queries and keys of each feature dimension of `dks` (a state of `dk` x `dv`), bf16, at the
    op level (unnormalized, on queries and keys drawn at build) and at the layer level (from a hidden state of width
    `hidden`: the q, k and v projections, `elu + 1`, the normalized op, the output projection), a session for each level; a
    width FLA or the card refuses is that member's outcome."""
    #: the layer arms leave `dk=` out of their names: a session's target is named by its arms, and a file name holds 255 bytes
    ops = tuple((f"linear@dk={dk}", {"dk": dk}) for dk in dks)
    layers = tuple((f"linear@{dk},h={hidden}", {"dk": dk, "hidden": hidden}) for dk in dks)
    arms, together = ops + layers, (tuple(arm for arm, _ in ops), tuple(arm for arm, _ in layers))
    return Group(f"fla-L{tokens}-dv{dv}",
                 f"{tokens} tokens and value width {dv}, bf16, one head: flash-linear-attention's chunked linear attention "
                 f"with queries and keys of feature dimension {', '.join(map(str, dks))} (a state of dk x {dv}), at the op "
                 f"level and at the layer level from hidden {hidden}",
                 ("tokens", "dv"), (f"qkv-L{tokens}-dv{dv}",), together, None, (), linear_arms=arms,
                 trace=("cuda",), jit=True)


def decode(cell: str, tokens: int, dv: int, hidden: int, heads: int) -> Group:
    """THE DECODED TOKEN AT THE LAYER LEVEL: the layer cell's one step after its context (fsla's `layer_decode`, the
    producer and the decode step) beside FlashAttention's decode of one token with its QKV projection over the
    cache of the cell's tokens (the entry's `decode`), the output projection outside both, one session."""
    flash = f"flash@decode,h={hidden}x{heads}"
    suffix = "" if heads == 1 else f"-h{heads}"
    return Group(f"decode-{cell.removeprefix('layer-')}",
                 f"the layer cell {cell}'s decoded token after {tokens - 1} tokens beside FlashAttention's decode of one "
                 f"token over a {tokens}-key cache with its QKV projection from hidden {hidden} for {heads} heads, the "
                 f"output projection outside both",
                 ("tokens", "dv"), (cell, f"qkv-L{tokens}-dv{dv}{suffix}"), (("layer_decode", flash),), None,
                 ((flash, {"decode": 1, "hidden": hidden, "heads": heads}),))


def layer(cell: str) -> Group:
    return Group(cell, f"the layer cell {cell}: its producer", (), (cell,), (("produce",),))


def carry(cell: str) -> Group:
    return Group(cell, f"the carry cell {cell}: its carry (the op's call: the planning launch and the carry) and its "
                 f"planning launch, each alone", (), (cell,), (("carry",), ("carry_plan",)))


def steps(name: str, cells: tuple[str, ...]) -> Group:
    """THE DECODE STEP on decode cells (fsla's `decode_step`): one step each, from the state each cell states."""
    return Group(f"decode-step-{name}", f"the decode step on the decode cells {', '.join(cells)}, each one step", (),
                 cells, (("decode_step",),))


#: the op's stages a layer-prefill group times on the layer's own bundle, EACH IN ITS OWN SESSION (one FSLA arm a session
#: bounds the device memory, as `ATTENTION_ARMS`): they split the layer's time by launch
LAYER_STAGES = ("layer_op",)


def layer_prefill(cell: str, tokens: int, dv: int, hidden: int, heads: int) -> Group:
    flash = f"flash@T=0,h={hidden}x{heads}"
    suffix = "" if heads == 1 else f"-h{heads}"
    return Group(f"layer-prefill-{cell.removeprefix('layer-')}",
                 f"the layer cell {cell}: its stateless prefill beside FlashAttention with its QKV projection from "
                 f"hidden {hidden} for {heads} heads, the output projection outside both; each of the op's stages "
                 f"alone on the layer's own bundle",
                 ("tokens", "dv"), (cell, f"qkv-L{tokens}-dv{dv}{suffix}"),
                 (("layer_prefill", flash), *((stage,) for stage in LAYER_STAGES)), None,
                 ((flash, {"hidden": hidden, "heads": heads}),))


GROUPS = {g.name: g for g in (
    attention(16, 256, 64, ("carry-dead-16x16-T16-carried-s12256", "carry-deposit-16x16-T16-s5783")),
    attention(32, 256, 64, ("carry-dense-16x16-T32-s38382",)),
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
    carry("carry-alt-k4-256x256-T65536-s6276"),
    layer("layer-alt-entmax1.5-64x64-T2048-s0"),
    layer("layer-dense-softmax-64x64-T512-s2"),
    layer("layer-dense-softmax-64x64-T4096-s6"),
    layer("layer-alt-entmax1.5-8x8x8x8-T512-g8-s3"),
    layer("layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32-s4"),
    layer("layer-dense-softmax-256-T128-h2-dec8-fp32-s10"),
    steps("small", ("decode-dense-16x16-s7101", "decode-alt-k4-64x64-s7102", "decode-alt-k4-64x64-q2-s7102",
                    "decode-alt-k4-64x64-q4-s7102", "decode-alt-k4-64x64-dv32-s7102",
                    "decode-alt-k4-64x64-q2-dv32-s7102", "decode-alt-k4-64x64-q4-dv32-s7102",
                    "decode-alt-k4-16x16x16-s7103", "decode-alt-k4-16x16x16-q4-s7103", "decode-alt-k4-16x16x16x16-s7104",
                    "decode-alt-k4-16x16x16x16-q4-s7104")),
    steps("design", ("decode-alt-k4-256x256-carried-s7105", "decode-alt-k4-256x256-carried-h4-s7106",
                     "decode-alt-k4-256x256-q4-carried-h4-s7106", "decode-dense-256x256-carried-h4-s7107")),
    *(layer_prefill(c, 65536, 64, 256, 4) for c in ("layer-alt-entmax1.5-256x256-T65536-h4-s11",
                                                   "layer-alt-entmax1.5-256x256-T65536-h4-g4-s11",
                                                   "layer-alt-entmax1.5-256x256-T65536-h4-g16-s11")),
    decode("layer-alt-entmax1.5-256x256-T65536-h4-dec1-s12", 65536, 64, 256, 4),
    decode("layer-alt-entmax1.5-256x256-T65536-h4-g4-dec1-s12", 65536, 64, 256, 4),
    decode("layer-alt-entmax1.5-256x256-T65536-h64-g4-dec1-s12", 65536, 64, 4096, 64),
    *(incremental(c, 64, (0, 4096, 16384, 65536, 262144, 1048576)) for c in (1024, 4096, 16384)),
    *(incremental(c, 64, (0, 4096, 16384, 65536, 262144), hidden=2048, heads=16) for c in (1024, 4096)),
    implementations(65536, 64, 256),
    filled(65536, 64, 256, 4, (4, 16, 64)),
    dense_linear(65536, 64, tuple(2 ** n for n in range(16, 5, -1)), 256),
)}
GATE = ("L65536-N65536-dv64", "L1024-N65536-dv64")


def check(group: Group, registry) -> None:
    """Refuses a group whose cells the registry lacks or whose cells break its claim, read off the cells' own fields
    (`fsla_devtools.cells.form.Cell`): an `equal` field with two values, an FSLA cell whose state count is not the
    group's N, a cell drawing other than the group's heads, an attention cell that is not bf16."""
    from fsla_devtools.cells import build

    missing = sorted(set(group.cells) - set(registry.cells))
    if missing:
        raise KeyError(f"group {group.name} names cells the central registry does not hold: {missing}")
    cells = {c: build(registry.cell(c)) for c in group.cells}
    for field in group.equal:
        values = {c: getattr(cell, field) for c, cell in cells.items()}
        if len(set(values.values())) != 1:
            raise ValueError(f"group {group.name} holds {field} equal, but its cells carry {values}")
    if group.states is None:
        return
    for c, cell in cells.items():
        if cell.kind == "carry" and group.states != cell.routing.N:
            raise ValueError(f"group {group.name} claims N = {group.states}, but {c} has {cell.routing.N} states")
        if group.heads != cell.H:
            raise ValueError(f"group {group.name} claims {group.heads} head(s) a call, but {c} draws {cell.H}")
        if cell.kind == "qkv" and cell.dtype != "bf16":
            raise ValueError(f"group {group.name} claims bf16 attention, but {c} is {cell.dtype}")


def described() -> dict:
    """Every group, checked against the central registry, as plain data: what the sessions' macro reads (`GROUPS`, by
    name, each its fields; `GATE`)."""
    import dataclasses

    from fsla_devtools.cells import central

    for group in GROUPS.values():
        check(group, central())
    return {"GROUPS": {name: dataclasses.asdict(group) for name, group in GROUPS.items()}, "GATE": list(GATE)}
