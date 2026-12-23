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

    sweep(tokens, dv, hiddens, kv_heads, groups, dks, cells, centre)
                                                THE MATCHED SWEEP: FSLA's layer cells (write heads, read terms, depth,
                                                hidden and routing) beside FA4 under grouped queries (`kv_heads` shared
                                                by each of `groups` sizes) and FLA's dense linear attention, each at the
                                                layer level at every hidden size of `hiddens`; the dense cell of a pair
                                                takes its alternating partner's seed, so the pair draws the same inputs
                                                and parameters and differs in routing alone

                                                Two prefill scopes of FSLA's layer, each its own member:
                                                `layer_prefill_stateful`, from a fresh zero state that the call leaves
                                                holding the final state as a decode reads it (the plane zeroed between
                                                calls outside the timer, its bytes recorded), beside FA4 in the
                                                session; and the stateless `layer_prefill` in a session of its own.
                                                FA4's cache is the K and V its projection writes, which its
                                                with-projections scope times.

    matched(name, what, tokens, dv, hidden, kv_heads, cells, qkvs, fa4, dks)
                                                ONE AXIS OF THE MATCHED SWEEP at the layer level: FSLA's layer prefill on
                                                `cells`, and on `qkvs` (the attention cells of the cells' query heads)
                                                FA4 under `kv_heads` shared key and value heads, alone and with its
                                                projections from `hidden` (with `fa4`), and FLA's dense linear
                                                attention at each feature dimension of `dks` from `hidden`

    prefix_decode(prefixes, dv, hidden, kv_heads, heads)
                                                DECODE AGAINST A POPULATED PREFIX: FSLA's decoded token from the state
                                                its prefill of each prefix leaves (`layer_decode_populated`, the layer;
                                                `decode_step` on the decode cells, the op) and from an empty state
                                                (`layer_decode`), beside FA4's own decode path over the prefix's KV
                                                cache (`native`), alone and with the token's QKV projection
    prefix_prefill(chunk, prefixes, dv, hidden, kv_heads, heads)
                                                CONTINUED PREFILL: `chunk` new tokens appended to each prefix, FSLA's
                                                layer prefill from the state its prefill of the prefix leaves
                                                (`layer_prefill_continued`) beside FA4 over the new tokens with the
                                                prefix's KV cache, with its QKV projection and alone

A group with a breakdown claim (`breakdown`) has a DIAGNOSTIC form beside it (`diagnostic`: `diag-<group>`, the same
members, `trace = ("cuda",)`); a standard group traces nothing.

`GATE` names the groups whose session programs the bench's own gate builds (`//measure:sessions`).
The capacity-fair comparison is at N = L; a group's claim says
whether its FSLA cells' state count equals their tokens.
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
    together: tuple[tuple[str, ...], ...]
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
    #: whether its entries JIT-compile (Triton): its sessions are handed the graph's compiler and the interpreter's headers
    jit: bool = False
    #: THE GEOMETRY OF ITS FSLA LAYER CELLS as the group states it: each `(hidden width, write heads, read terms)` its layer
    #: cells may carry. `check` reads the registry's own fields and refuses a cell, or a baseline arm, that differs
    layers: tuple[tuple[int, int, int], ...] = ()


#: FSLA's arms an attention group times, EACH IN ITS OWN SESSION beside `flash`: a session holds every member set up at
#: once, so one FSLA arm a session bounds the device memory a group needs
ATTENTION_ARMS = ("prefill",)


def terms_word(terms: int) -> str:
    """A layer's or a decode cell's read terms as its name spells them: `-q<terms>`, nothing at one."""
    return "" if terms == 1 else f"-q{terms}"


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
                 ((("flash", *(arm for arm, _ in arms))),), None, arms, breakdown=True)


def dense_linear(tokens: int, dv: int, dks: tuple[int, ...], hidden: int) -> Group:
    """STANDARD LINEAR ATTENTION AT FSLA'S STATE SIZE on the attention cell of `tokens` and `dv`, one head: FLA's
    `chunk_linear_attn` with queries and keys of each feature dimension of `dks` (a state of `dk` x `dv`), bf16, at the
    op level (unnormalized, on queries and keys drawn at build) and at the layer level (from a hidden state of width
    `hidden`: the q, k and v projections, `elu + 1`, the normalized op, the output projection), a session for each level; a
    width FLA or the card refuses is that member's outcome."""
    #: the op arms keep the unnormalized form (`norm` 0) and the layer arms the output projection (`out` 1), so the records
    #: stored in those forms stay at their labels; the layer arms leave `dk=` out of their names: a session's target is named
    #: by its arms, and a file name holds 255 bytes
    ops = tuple((f"linear@dk={dk}", {"dk": dk, "norm": 0}) for dk in dks)
    layers = tuple((f"linear@{dk},h={hidden}", {"dk": dk, "hidden": hidden, "out": 1}) for dk in dks)
    arms, together = ops + layers, (tuple(arm for arm, _ in ops), tuple(arm for arm, _ in layers))
    return Group(f"fla-L{tokens}-dv{dv}",
                 f"{tokens} tokens and value width {dv}, bf16, one head: flash-linear-attention's chunked linear attention "
                 f"with queries and keys of feature dimension {', '.join(map(str, dks))} (a state of dk x {dv}), at the op "
                 f"level and at the layer level from hidden {hidden}, the output projection inside",
                 ("tokens", "dv"), (f"qkv-L{tokens}-dv{dv}",), together, None, (), linear_arms=arms,
                 breakdown=True, jit=True)


#: the read terms of the matched sweep's centre cells (the hidden sweep's and every axis through the centre)
CENTRE_TERMS = 4


def sweep(tokens: int, dv: int, hiddens: tuple[int, ...], kv_heads: int, groups: tuple[int, ...], dks: tuple[int, ...],
          cells: tuple[str, ...], centre: int) -> Group:
    """THE MATCHED SWEEP, the layer level only (attention alone is `filled`'s): FA4 with its QKV projection from each hidden
    size of `hiddens`, `kv_heads` key and value heads shared by each of `groups` query heads a group (the cells of
    `kv_heads * g` query heads), beside FLA's dense linear attention at each feature dimension of `dks` and each hidden
    size, and FSLA's layer prefill on each of `cells` (their routing, depth, read terms and hidden their own). An arm runs on
    every attention cell, so a hidden other than the `centre` runs on the cells of every group too, and FLA draws the
    cell's heads; one session holds FSLA and FA4, and one session an FLA hidden size, since a session's name holds
    its arms."""
    flash = tuple((f"flash@FA4,h={h},kv={kv_heads}", {"impl": "FA4", "hidden": h, "kv_heads": kv_heads}) for h in hiddens)
    linear = tuple(tuple((f"linear@{dk},h={h}", {"dk": dk, "hidden": h}) for dk in dks) for h in hiddens)
    heads = tuple(kv_heads * g for g in groups)
    return Group(f"sweep-L{tokens}-dv{dv}",
                 f"{tokens} tokens and value width {dv}, bf16, causal, the layer level at hidden "
                 f"{', '.join(map(str, hiddens))}: "
                 f"FSLA's layer prefill with its final state stored on {len(cells)} layer cells (and the "
                 f"stateless prefill alone), FA4 with {kv_heads} shared key and value heads on the "
                 f"cells of {', '.join(map(str, heads))} query heads (G = {', '.join(map(str, groups))}; the centre hidden "
                 f"{centre} is the sweep over G), and FLA's dense linear attention at feature dimension "
                 f"{', '.join(map(str, dks))}, the output projection outside FA4",
                 ("tokens", "dv"), (*cells, *(f"qkv-L{tokens}-dv{dv}-h{n}" for n in heads)),
                 (("layer_prefill_stateful", *(arm for arm, _ in flash)), ("layer_prefill",),
                  *(tuple(arm for arm, _ in arms) for arms in linear)),
                 None, flash, linear_arms=tuple(a for arms in linear for a in arms), breakdown=True, jit=True,
                 layers=tuple(sorted({(h, kv_heads, CENTRE_TERMS) for h in hiddens}
                                     | {(centre, kv_heads, g) for g in groups})))


def paired(tokens: int, dv: int, hidden: int, slots: int, heads: int, cells: tuple[str, ...], qkv: str,
           terms: tuple[int, ...] = (CENTRE_TERMS,)) -> Group:
    """FLA PAIRED WITH FSLA IN ONE SESSION (the comparison's ratio comes only from one interleaved session): four-head
    normalized dense linear attention (`linear.py`, from `hidden`, the output projection outside) beside FSLA's stateless
    layer prefill on `cells` at the same hidden width, dtype, tokens and value width, FSLA's `heads` write heads and the `qkv`
    cell's the same. THE MATCH (Blake, 2026-12-21): FLA's key and query width `dk` equals FSLA's slot count `slots`, so both
    states are `slots` x `dv` a head; a state size FLA cannot run at is its recorded refusal. The dense and the sparse
    routing of one state size share the session, FLA's one entry beside both."""
    arm = (f"linear@{slots},h={hidden}", {"dk": slots, "hidden": hidden})
    return Group(f"pair-L{tokens}-dv{dv}-N{slots}-hid{hidden}",
                 f"{tokens} tokens and value width {dv}, bf16, {heads} heads, hidden {hidden}: FSLA's stateless layer "
                 f"prefill on {len(cells)} layer cell{'s' if len(cells) > 1 else ''} of {slots} slots a head beside "
                 f"flash-linear-attention's normalized chunked linear attention at feature dimension dk = {slots} (FLA's "
                 f"dk is FSLA's slot count: both states are {slots} x {dv}), the output projection outside both",
                 ("tokens", "dv"), (*cells, qkv), (("layer_prefill", arm[0]),), slots, heads=heads, linear_arms=(arm,),
                 jit=True, layers=tuple((hidden, heads, t) for t in terms))


def paired_groups() -> tuple[Group, ...]:
    """THE PAIRED SESSIONS, a group for each state size of the states axis at the centre's hidden width, and for each hidden
    width of the sweep at its 65,536 slots: FLA's dk is the cells' slot count."""
    dv, tokens, qkv = 64, 65536, "qkv-L65536-dv64-h4"
    states = {256: STATE_CELLS[2:4], 4096: STATE_CELLS[4:6], 1048576: STATE_CELLS[6:8]}
    at = {1024: (SWEEP_CELLS[1],), 2048: (*SWEEP_CELLS[:1], *SWEEP_CELLS[4:]), 4096: (SWEEP_CELLS[2],),
          8192: (SWEEP_CELLS[3],)}
    return (*(paired(tokens, dv, CENTRE_HIDDEN, slots, 4, cells, qkv) for slots, cells in states.items()),
            *(paired(tokens, dv, hidden, 65536, 4, cells, qkv, terms=(1, 4, 16) if hidden == CENTRE_HIDDEN else (4,))
              for hidden, cells in at.items()))


def matched(name: str, what: str, tokens: int, dv: int, hidden: int, kv_heads: int, cells: tuple[str, ...],
            qkvs: tuple[str, ...], fa4: bool = True, dks: tuple[int, ...] = (),
            terms: tuple[int, ...] = (CENTRE_TERMS,)) -> Group:
    """ONE AXIS OF THE MATCHED SWEEP at the layer level, at the hidden size `hidden`: FSLA's layer prefill on each of `cells`
    (the routing, depth, read terms, gain, batch and length their own), and on each attention cell of `qkvs` (the cells'
    query heads), with `fa4`, FA4 with `kv_heads` shared key and value heads, alone and with its QKV projection from
    `hidden`, and FLA's dense linear attention at each feature dimension of `dks` from `hidden` (its input projections and
    normalized op; the output projection outside, as FSLA's and FA4's). One session holds FSLA and FA4 (one FSLA arm a
    session bounds the device memory) and one FLA, since a session's name holds its arms. `kv_heads` is FSLA's write heads
    too, and `terms` the read terms its cells carry (FA4's query heads are their product)."""
    flash = ((f"flash@FA4,kv={kv_heads}", {"impl": "FA4", "kv_heads": kv_heads}),
             (f"flash@FA4,h={hidden},kv={kv_heads}", {"impl": "FA4", "hidden": hidden, "kv_heads": kv_heads})) if fa4 else ()
    linear = tuple((f"linear@{dk},h={hidden}", {"dk": dk, "hidden": hidden}) for dk in dks)
    together = (("layer_prefill_stateful", *(arm for arm, _ in flash)), ("layer_prefill",),
                *((tuple(arm for arm, _ in linear),) if linear else ()))
    parts = [f"FSLA's layer prefill with its final state stored on {len(cells)} layer cell{'s' if len(cells) > 1 else ''}, "
             f"and the stateless prefill alone"]
    if flash:
        parts.append(f"FA4 with {kv_heads} shared key and value heads, alone and with its QKV projection from hidden {hidden}")
    if linear:
        parts.append(f"FLA's dense linear attention at feature dimension {', '.join(map(str, dks))} from hidden {hidden}")
    outside = "; the output projection outside the baselines" if flash or linear else ""
    return Group(name, f"{tokens} tokens and value width {dv}, bf16, causal, {what}: {'; '.join(parts)}{outside}",
                 ("tokens", "dv"), (*cells, *qkvs), together, None, flash, linear_arms=linear, breakdown=True,
                 jit=bool(linear), layers=tuple((hidden, kv_heads, t) for t in terms))


def prefix_arms(prefixes: tuple[int, ...], hidden: int, kv_heads: int, heads: int, native: bool) -> tuple:
    """FA4's arms over the prefixes' KV caches, each a prefix `T`: the new tokens' attention alone (the cell's heads) and with
    their QKV projection from `hidden` for `heads` query heads; `native` the decode path (`flash_attn.cute`'s own interface,
    its automatic key splits). The labels stay short: a session's name holds its arms."""
    word = "FA4n" if native else "FA4"
    base = {"impl": "FA4", "kv_heads": kv_heads, **({"native": 1} if native else {})}
    ops = tuple((f"flash@{word},T={t}", {**base, "context": t}) for t in prefixes)
    layers = tuple((f"flash@{word},T={t},h={hidden}", {**base, "context": t, "hidden": hidden, "heads": heads})
                   for t in prefixes)
    return ops, layers


#: THE HIDDEN WIDTHS the decode and continued-prefill groups fan out over (the prefill sweep's: its centre and the widths
#: either side), and the layer cells' seeds at each (fsla-devtools' `layer.json`)
HIDDENS = (1024, 2048, 4096, 8192)
DECODE_SEEDS = {1024: "s7434", 2048: "s7430", 4096: "s7435", 8192: "s7436"}
PREFILL_SEEDS = {1024: "s7437", 2048: "s7431", 4096: "s7438", 8192: "s7439"}
#: the hidden width the groups' standard names and the hidden-free arms (the decode step, attention alone) belong to
CENTRE_HIDDEN = 2048


#: The producer name and shape identify an entry across the first comparison and its repeat.
PRODUCER_CODES = {"eager": "e", "packed": "p", "compiled": "c", "compiled_packed": "cp"}


def decode_producers(name: str, hidden: int, prefixes: tuple[int, ...], modes: tuple[str, ...], *,
                     breakdown: bool = False) -> Group:
    """One native FA4 token including its combined projection and new KV writes, interleaved by producer."""
    arms = tuple((f"flash@{PRODUCER_CODES[mode]}{hidden}t{prefix}",
                  {"impl": "FA4", "native": 1, "heads": 16, "kv_heads": 4, "context": prefix,
                   "hidden": hidden, "producer": mode})
                 for prefix in prefixes for mode in modes)
    return Group(name, f"FA4 decode from hidden width {hidden}, one token after each prefix in {prefixes}, "
                 "16 query heads over four KV heads, BF16, width 64, including projection and cache writes",
                 (), ("qkv-L1-dv64-h16",), (tuple(a for a, _ in arms),), flash_arms=arms, heads=16,
                 breakdown=breakdown, jit=any(m.startswith("compiled") for m in modes))


def decode_precision(hidden: int, prefixes: tuple[int, ...]) -> Group:
    """Packed eager and compiled on the same stored draws, measured against the unrounded FP64 step."""
    base = decode_producers(f"fa4-fp64-{hidden}", hidden, prefixes, ("packed", "compiled_packed"))
    arms = tuple((name.replace("@", "@d"), {**params, "fp64": 1, "isolate": int(params["producer"] == "compiled_packed")})
                 for name, params in base.flash_arms)
    return dataclasses.replace(base, flash_arms=arms, together=(tuple(a for a, _ in arms),))


def fixed_decode(hidden: int, prefixes: tuple[int, ...]) -> Group:
    """Repeat the same packed pair in reverse setup order, with fixed shapes on the compiled arm."""
    base = decode_precision(hidden, prefixes)
    arms = tuple((name.replace("@dcp", "@sp"), {**params, "static": 1})
                 if params["producer"] == "compiled_packed" else (name, params)
                 for name, params in base.flash_arms)
    order = tuple(name for name, _ in arms)
    return dataclasses.replace(base, name=f"fa4-fixed-{hidden}", holds=f"{base.holds}, fixed-shape compilation",
                               flash_arms=arms, together=(order, order[::-1]))


def decode_isolation() -> Group:
    """Repeat the short-prefix cases with query-only and cache-only substitutions before timing."""
    arms = []
    for hidden, prefixes in ((4096, (4096, 16384)), (8192, (4096,))):
        pair = decode_producers("isolation", hidden, prefixes, ("eager", "compiled_packed"))
        for name, params in pair.flash_arms:
            if params["producer"] == "compiled_packed":
                name, params = name.replace("@cp", "@iso"), {**params, "isolate": 1}
            arms.append((name, params))
    return Group("fa4-isolate", "diagnostic attribution of projected FA4 output differences at short prefixes",
                 (), ("qkv-L1-dv64-h16",), (tuple(a for a, _ in arms),), flash_arms=tuple(arms),
                 heads=16, jit=True, breakdown=True)


def decode_specialization(*, static: bool) -> Group:
    """Keep the isolation cells and change only compile specialization or the order of the shape pairs."""
    base = decode_isolation()
    if static:
        arms = tuple((name.replace("@iso", "@fix"), {**p, "static": 1}) if p.get("isolate") else (name, p)
                     for name, p in base.flash_arms)
    else:
        arms = tuple(sorted(base.flash_arms, key=lambda a: -a[1]["hidden"]))
    return dataclasses.replace(base, name="fa4-static" if static else "fa4-wide-first",
                               flash_arms=arms, together=(tuple(a for a, _ in arms),))


def prefix_decode(prefixes: tuple[int, ...], dv: int, hidden: int, kv_heads: int, heads: int) -> Group:
    """DECODE AGAINST A POPULATED PREFIX at each prefix of `prefixes`, at the hidden width `hidden`: one new token, `heads`
    query heads of `kv_heads` shared key and value heads, value width `dv`, bf16. FSLA's layer cells (the centre's four write
    heads of four read terms at depth four, that hidden: each hidden its own cells and seed) prefill the prefix, then decode a
    token from the state it leaves, restored between calls (`layer_decode_populated`; its state's bytes beside the time)
    and, in a session of its own, from the empty state (`layer_decode`). FA4's decode is its own path (`native`) over the
    cache of the prefix, its new token's key and value written into the cache and its cache's bytes recorded, with the
    token's QKV projection from `hidden` (against the layer). The centre hidden's group also holds what no hidden changes,
    the op level: the decode step on the decode cells' carried state beside FA4's attention alone. FSLA's state is the
    routing's size at every prefix."""
    ops, layers = prefix_arms(prefixes, hidden, kv_heads, heads, native=True)
    centre = hidden == CENTRE_HIDDEN
    terms, shape = heads // kv_heads, f"{terms_word(heads // kv_heads)}-h{kv_heads}"
    cells = tuple(f"layer-alt-entmax1.5-16x16x16x16-T{t}{shape}-g4-dec1-{DECODE_SEEDS[hidden]}" for t in prefixes)
    where = "" if centre else f" at hidden {hidden}"
    return Group("decode-prefix-L4096-L1048576-dv64" + ("" if centre else f"-hid{hidden}"),
                 f"decode of one token against a populated prefix of {', '.join(map(str, prefixes))} tokens, value width "
                 f"{dv}, bf16, {heads} query heads over {kv_heads} shared key and value heads{where}: FSLA's layer from the "
                 f"state its prefill leaves and from an empty one, "
                 + ("its decode step at the centre's format, FA4's own decode path alone and with the token's QKV "
                    "projection" if centre else "FA4's own decode path with the token's QKV projection")
                 + f" from hidden {hidden}",
                 (), (*cells, *((f"decode-alt-k2-16x16x16x16{shape.replace('-h', '-carried-h')}-s7433",
                                 f"decode-dense-16x16x16x16{shape.replace('-h', '-carried-h')}-s7433") if centre else ()),
                      f"qkv-L1-dv{dv}-h{heads}"),
                 (("layer_decode_populated", *(a for a, _ in layers)), *((("decode_step", *(a for a, _ in ops)),) if centre
                                                                        else ()),
                  ("layer_decode",)), None, (*(ops if centre else ()), *layers), heads=1, breakdown=True,
                 layers=((hidden, kv_heads, terms),))


def paired_decode(prefixes: tuple[int, ...], hidden: int, *, fixed: bool = False) -> Group:
    """The complete layer comparison from a populated state, distinct from the original eager sessions."""
    if fixed:
        sweep = fixed_decode(hidden, prefixes)
        arms = tuple((a, p) for a, p in sweep.flash_arms if p["producer"] == "compiled_packed")
        reference = dataclasses.replace(sweep, name=f"decode-paired-fixed-{hidden}", flash_arms=arms,
                                        together=(tuple(a for a, _ in arms),))
    else:
        reference = decode_producers(f"decode-paired-{hidden}", hidden, prefixes, ("packed",))
    layer = prefix_decode(prefixes, 64, hidden, 4, 16)
    cells = tuple(cell for cell in layer.cells if cell.startswith("layer-"))
    return dataclasses.replace(reference, holds=f"FSLA populated layer decode beside {reference.holds}",
                               cells=(*cells, *reference.cells), layers=layer.layers,
                               together=(("layer_decode_populated", *reference.together[0]),))


def prefix_prefill(chunk: int, prefixes: tuple[int, ...], dv: int, hidden: int, kv_heads: int, heads: int) -> Group:
    """CONTINUED PREFILL: `chunk` new tokens appended to each prefix of `prefixes`, at the hidden width `hidden`. FSLA's
    layer cells (each hidden its own cells and seed) prefill the prefix untimed, and the call is the layer's prefill of the
    chunk from the state it left (`layer_prefill_continued`, restored between calls); FA4 attends the chunk's queries over
    the prefix's KV cache and the chunk (causal with the prefix as context), with the chunk's QKV projection from `hidden`
    (beside FSLA's layer); the centre hidden's group also holds FA4 alone, which no hidden changes. FSLA's attention-only
    continuation has no entry."""
    ops, layers = prefix_arms(prefixes, hidden, kv_heads, heads, native=False)
    centre = hidden == CENTRE_HIDDEN
    terms, shape = heads // kv_heads, f"{terms_word(heads // kv_heads)}-h{kv_heads}"
    cells = tuple(f"layer-alt-entmax1.5-16x16x16x16-T{chunk}{shape}-g4-ctx{t}-{PREFILL_SEEDS[hidden]}" for t in prefixes)
    where = "" if centre else f" at hidden {hidden}"
    return Group(f"prefill-prefix-c{chunk}-dv{dv}" + ("" if centre else f"-hid{hidden}"),
                 f"{chunk} new tokens appended to a populated prefix of {', '.join(map(str, prefixes))} tokens, value width "
                 f"{dv}, bf16, {heads} query heads over {kv_heads} shared key and value heads{where}: FSLA's layer prefill "
                 f"from the state its prefill of the prefix leaves beside FA4 with the prefix's KV cache, with the chunk's "
                 f"QKV projection from hidden {hidden}" + (" and alone" if centre else ""),
                 ("tokens", "dv"), (*cells, f"qkv-L{chunk}-dv{dv}-h{heads}"),
                 (("layer_prefill_continued", *(a for a, _ in layers)), *((tuple(a for a, _ in ops),) if centre else ())),
                 None, (*(ops if centre else ()), *layers), breakdown=True, layers=((hidden, kv_heads, terms),))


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
                 ((flash, {"decode": 1, "hidden": hidden, "heads": heads}),), layers=((hidden, heads, 1),))


def layer(cell: str, hidden: int, heads: int, terms: int = 1) -> Group:
    return Group(cell, f"the layer cell {cell}: its producer", (), (cell,), (("produce",),), layers=((hidden, heads, terms),))


def carry(cell: str) -> Group:
    """THE CARRY CELL'S THREE SCOPES, each in a session of its own: `carry_op`, the op's call (clearing the output planes, the
    planning launch and the dependent carry), `carry`, the carry kernel alone over a fixed plan, and `carry_plan`, the planning
    launch alone."""
    return Group(cell, f"the carry cell {cell}: the op's call (the planning launch and the carry), the carry kernel alone "
                 f"over a fixed plan, and the planning launch alone, each in a session of its own", (), (cell,),
                 (("carry_op",), ("carry",), ("carry_plan",)))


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
                 ((flash, {"hidden": hidden, "heads": heads}),), layers=((hidden, heads, 1),))


#: THE MATCHED SWEEP'S FSLA CELLS (fsla-devtools' `layer.json`): four write heads of four read terms at depth four and hidden
#: 2,048 (s7401), the hidden 1,024, 4,096 and 8,192 (s7402-s7404), the depths 256 x 256 and 32 x 64 x 32 (s7405, s7406),
#: 1 and 16 read terms (s7407, s7408) and a dense routing (the centre's seed s7401: the pair draws the same inputs and
#: parameters and differs in routing alone), each of 65,536 tokens a head
SWEEP_CELLS = (
    "layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7401", "layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7402",
    "layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7403", "layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7404",
    "layer-alt-entmax1.5-256x256-T65536-q4-h4-g4-s7405", "layer-alt-entmax1.5-32x64x32-T65536-q4-h4-g4-s7406",
    "layer-alt-entmax1.5-16x16x16x16-T65536-h4-g4-s7407", "layer-alt-entmax1.5-16x16x16x16-T65536-q16-h4-g4-s7408",
    "layer-dense-softmax-16x16x16x16-T65536-q4-h4-g4-s7401",
)

#: THE MATCHED SWEEP'S OTHER AXES (fsla-devtools' `layer.json`), each through the centre (s7401), 4 write heads, hidden 2,048:
#: the state a head holds by depth (16 x 16, 16 x 16 x 16, 32 x 32 x 32 x 32; alternating then dense, a dense cell of its
#: alternating partner's seed: s7410, s7412, s7414, and the centre's s7401), the
#: prefill length (4,096 to 262,144 and the extensions 524,288 and 1,048,576; s7416-s7423), 2 and 8 read terms (s7424,
#: s7425), batch 4 and 16 (s7426, s7427) and logit gain 1 and 16 (s7428, s7429)
CENTRE = "layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7401"
CENTRE_DENSE = "layer-dense-softmax-16x16x16x16-T65536-q4-h4-g4-s7401"
STATE_CELLS = (CENTRE, CENTRE_DENSE,
               "layer-alt-entmax1.5-16x16-T65536-q4-h4-g4-s7410", "layer-dense-softmax-16x16-T65536-q4-h4-g4-s7410",
               "layer-alt-entmax1.5-16x16x16-T65536-q4-h4-g4-s7412", "layer-dense-softmax-16x16x16-T65536-q4-h4-g4-s7412",
               "layer-alt-entmax1.5-32x32x32x32-T65536-q4-h4-g4-s7414",
               "layer-dense-softmax-32x32x32x32-T65536-q4-h4-g4-s7414")
LENGTH_CELLS = {4096: "s7416", 8192: "s7417", 16384: "s7418", 32768: "s7419", 131072: "s7420", 262144: "s7421",
                524288: "s7422", 1048576: "s7423"}
READ_CELLS = {2: "layer-alt-entmax1.5-16x16x16x16-T65536-q2-h4-g4-s7424",
              8: "layer-alt-entmax1.5-16x16x16x16-T65536-q8-h4-g4-s7425"}
BATCH_CELLS = {4: ("layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7426", "qkv-L65536-dv64-h16-s7426"),
               16: ("layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g4-s7427", "qkv-L65536-dv64-h16-s7427")}
GAIN_CELLS = ("layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-s7428", CENTRE,
              "layer-alt-entmax1.5-16x16x16x16-T65536-q4-h4-g16-s7429")


def length_cell(tokens: int) -> str:
    return f"layer-alt-entmax1.5-16x16x16x16-T{tokens}-q4-h4-g4-{LENGTH_CELLS[tokens]}"


def sweep_axes() -> tuple[Group, ...]:
    """The matched sweep's axes past the hidden size, one group each: the state size (FSLA at each depth, alternating and
    dense, and FLA at the equal feature dimension, one FLA session), the prefill length (a group a length: FSLA at the
    centre's state and FA4 with four shared heads of the 16 query heads), the read terms 2 and 8 (FA4 with 8 and 32 query
    heads), the batch, and the logit gain (FSLA alone)."""
    dv, hidden = 64, 2048
    dks = (256, 4096, 65536, 1048576)
    states = matched("sweep-states-L65536-dv64", "the state size a head by depth, the centre's 16 x 16 x 16 x 16 and "
                     "32 x 32 x 32 x 32 beside it, FLA's feature dimension the state a head holds", 65536, dv, hidden, 4,
                     STATE_CELLS, ("qkv-L65536-dv64-h4",), fa4=False, dks=dks)
    lengths = tuple(matched(f"sweep-L{t}-dv64", f"the prefill length {t}", t, dv, hidden, 4, (length_cell(t),),
                            (f"qkv-L{t}-dv64-h16",)) for t in LENGTH_CELLS)
    reads = matched("sweep-reads-L65536-dv64", "the read terms 2 and 8 (G, the query heads a shared key and value head)",
                    65536, dv, hidden, 4, tuple(READ_CELLS.values()), tuple(f"qkv-L65536-dv64-h{4 * g}" for g in READ_CELLS),
                    terms=tuple(READ_CELLS))
    batches = tuple(matched(f"sweep-b{b}-L65536-dv64", f"batch {b}", 65536, dv, hidden, 4, (cell,), (qkv,))
                    for b, (cell, qkv) in BATCH_CELLS.items())
    gains = matched("sweep-gain-L65536-dv64", "the logit gain 1, 4 and 16, FSLA alone", 65536, dv, hidden, 4, GAIN_CELLS, (),
                    fa4=False)
    return states, *lengths, reads, *batches, gains


#: THE DECODE PREFIXES of the paper's sweep: the tokens a state or a KV cache holds when a new token or a chunk arrives
PREFIXES = (4096, 16384, 65536, 262144, 1048576)

STANDARD = {g.name: g for g in (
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
    layer("layer-alt-entmax1.5-64x64-T2048-s0", 512, 8),
    layer("layer-dense-softmax-64x64-T512-s2", 512, 8),
    layer("layer-dense-softmax-64x64-T4096-s6", 512, 8),
    layer("layer-alt-entmax1.5-8x8x8x8-T512-g8-s3", 512, 8),
    layer("layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32-s4", 128, 2),
    layer("layer-dense-softmax-256-T128-h2-dec8-fp32-s10", 128, 2),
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
    sweep(65536, 64, (1024, 2048, 4096, 8192), 4, (1, 4, 16), (65536, 4096, 256, 64), SWEEP_CELLS, 2048),
    *sweep_axes(),
    *paired_groups(),
    decode_producers("fa4-producers", CENTRE_HIDDEN, (PREFIXES[0],), tuple(PRODUCER_CODES), breakdown=True),
    decode_producers("fa4-repeat", CENTRE_HIDDEN, (PREFIXES[0],), tuple(reversed(PRODUCER_CODES))),
    *(decode_producers(f"fa4-pairs-{h}", h, PREFIXES, ("eager", "compiled_packed")) for h in HIDDENS),
    decode_isolation(),
    decode_specialization(static=False),
    decode_specialization(static=True),
    *(decode_precision(h, PREFIXES) for h in HIDDENS),
    *(decode_producers(f"fa4-writes-{h}", h, PREFIXES, ("eager", "packed")) for h in HIDDENS),
    *(fixed_decode(h, PREFIXES) for h in HIDDENS),
    *(paired_decode(PREFIXES, h, fixed=True) for h in HIDDENS),
    *(paired_decode(PREFIXES, h) for h in HIDDENS),
    *(prefix_decode(PREFIXES, 64, h, 4, 16) for h in HIDDENS),
    *(prefix_prefill(c, PREFIXES, 64, h, 4, 16) for c in (1024, 4096) for h in HIDDENS),
)}


def diagnostic(group: Group) -> Group:
    """THE BREAKDOWN FORM of a standard group: the same cells, arms and sessions, each timed call followed by a replay under
    activity tracing outside the timed window (`trace`), so a member's kernel spans are read beside its time. Its sessions
    store at their own labels (`diag-<group>`), never a standard session's, and no memory pass repeats the group's."""
    return dataclasses.replace(group, name=f"diag-{group.name}", holds=f"the breakdown of {group.name}: {group.holds}",
                               trace=("cuda",), breakdown=False)


#: every group with a breakdown claim has its diagnostic form beside it; a standard group traces nothing
DIAGNOSTICS = {d.name: d for d in (diagnostic(g) for g in STANDARD.values() if g.breakdown)}
GROUPS = {**STANDARD, **DIAGNOSTICS}
GATE = ("L65536-N65536-dv64", "L1024-N65536-dv64")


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
    return {"GROUPS": {name: dataclasses.asdict(group) for name, group in GROUPS.items()}, "GATE": list(GATE)}
