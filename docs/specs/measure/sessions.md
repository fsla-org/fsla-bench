---
id: measure/sessions
spec: Two fsla bundles and the attention reference are timed in one interleaved session at the card's own clocks, each entry in two processes of its bundle, and every result is stored.
applies-to:
  - "fsla_bench/measure/**"
  - "measure/**"
guide: docs/guides/local-runs.md
---
## What

The local measurement tier of fsla-bench. Its targets are `measure/` at the repository's root, over fsla-devtools'
measurement rules (`bazel/defs.bzl`): every session is fsla-devtools' session program (`fsla_devtools.timing`), and
every input is a central cell (`fsla_devtools.cells`). This package holds the groups (`groups.py`) and the attention
reference (`attention.py`); it defines no measurement of fsla's.

    bazel build --gpu_work //measure:session.<group>.<arms> --repo_env=FSLA_CANDIDATE=<fsla checkout> # one session, stored
    bazel build --gpu_work //measure:memory.<group> --repo_env=FSLA_CANDIDATE=<fsla checkout>         # each member alone
    bazel test --gpu_work //measure:diffs --repo_env=FSLA_CANDIDATE=<fsla checkout>                   # the verdicts across commits
    bazel query //measure:all --repo_env=FSLA_CANDIDATE=<fsla checkout>                    # every target

### The bundles

A timing compares only inside the session that interleaved it, so the two commits are entries of ONE run.
`MODULE.bazel` names two BUNDLES (fsla-devtools' `bundle` tag): `candidate`, the fsla checkout a run names
(`--repo_env=FSLA_CANDIDATE=PATH`: a module names no machine path), built in place with the machine's fsla-devtools, and
`baseline`, a commit of fsla, checked out under the machine's store and built by its own pins, which a run names when it
runs it: `--repo_env=FSLA_BASELINE=<fsla checkout or full commit sha>`, and, naming none, the head of `master` of fsla's
remote as it is when the command runs. No commit is pinned in `MODULE.bazel`, so there is none to move at a release. Each fetch builds what the commit's `//measure:all` holds of timing entries and its diff sides,
and copies it into the repository: `@baseline//:produce_<cell>` is fsla's entry of that commit, its bundle (its
Python, its library, its build record) the commit's own. A record names each member by that label, its bundle's digest
and its stamped commit. A commit older than fsla-devtools' `timing_entry` rule is no bundle. A session's baseline is one commit, so a run's
targets must be built with the same `FSLA_BASELINE` (or the same master head): another is a rebuild.

`linear.py` holds the dense linear-attention reference: `fla_linear`, flash-linear-attention's chunked linear attention (`chunk_linear_attn`, bf16) with
queries and keys of feature dimension `dk`, a timing entry on every QKV cell a group names it on
(`linear.dk=<dk>.<cell>`, and with the layer's width `linear.<dk>,h=<hidden>.<cell>`, each level in its own session): the dense state a sparse FSLA state stands against, whose refusal or out-of-memory is that member's
recorded outcome. Its `level` is `op` without `hidden`: the chunked op alone, normalized (`normalize=True`) as FSLA's and FA4's attention-only outputs are, on queries and keys drawn at build and the cell's values; the parameter `norm` = 0 leaves it unnormalized: the `fla-L65536-dv64` group's op arms carry it, so the records stored in that form stay at their labels.
With `hidden` it is `layer`, timed in the one call: a hidden state of `[batch, tokens, hidden]` projected by bf16 GEMMs to the queries and keys
(width `dk`) and the values (the cell's value width) of each head, `elu + 1` on the queries and keys, and the op normalized (`normalize=True`): the scope of FSLA's and FA4's layer entries, the output projection outside. The parameter `out` = 1 adds the output projection back to `hidden` (the weights drawn once at build): the `fla-L65536-dv64` group's layer arms carry it, so the records stored at the projected scope stay at it. A reading pairs the entry with FSLA's entries of its own level. `attention.py`'s entry takes grouped-query attention as the parameter `kv_heads` (the cell's heads are the query
heads, shared by groups over `kv_heads` key and value heads, never repeated).

`attention.py` is fsla-bench's own entry: `flash`, causal attention through torch's forced flash backend, a timing entry
on every QKV cell a group names (`flash.<cell>`, and each of a group's own arms, `flash.T=4096.<cell>`), in the bench's
bundle (`//measure:bundle`). Its parameter `impl` names the flash implementation torch dispatches the call to -- torch's
own FA2 when absent, `FA4` the CuTe DSL FlashAttention the lock holds (`flash-attn-4`), which torch registers -- and each
entry makes its implementation the process's through the `Timed`'s `reset`, which devtools runs before every call that follows a call (never
before an entry's first, a warm-up call whose time is discarded), so entries of two implementations share their bundle's processes and
interleave in one session. It is timed as every entry is, by devtools' stopwatch, a CUDA graph replay of its `launch`, in a device session (below). Its
`level` is `op` for attention alone and `layer` with the QKV projection (`hidden`), so a reading pairs it with FSLA's entries of its own level.
A projected entry draws none of the cell's queries, keys or values (its projection replaces the query and overwrites the cache's tail): it holds its cache, hidden state and weights.

The native FA4 single-token comparison (`fa4-producers`, repeated in reverse declaration order in `fa4-repeat`)
times one combined QKV projection, the new token's cache writes and causal attention with automatic splits.
The separate and packed KV layouts each run eager and compiled. Only the producer sees `torch.compile` with
`fullgraph=True` and `max-autotune-no-cudagraphs`. Its arguments include only the destination slot views of the cache.
The entry verifies the unchanged prefix, query layout, updated keys and values and attention output before capture.
The stopwatch captures the full call after warmup. `diag-fa4-producers` traces separate replays to identify kernels.

The `fa4-pairs-<hidden>` groups compare eager with compiled packed, and `fa4-writes-<hidden>` compare
the same two layouts with eager arithmetic. Both check every output against eager with PyTorch's default
tolerances. The separate `fa4-isolate` diagnostic records the same pass or failure and measures the effect
of changing only the query and only the KV slot before timing. Its timings are diagnostic only.

The fa4-fp64 groups compare the packed producers to a double-precision calculation on identical stored
inputs. Before capture, project directly from the BF16 operands in FP64, append the unrounded K and V to
the promoted prefix, then compute scaled dot products, softmax and the weighted sum in FP64. Record
squared error, reference energy, peak absolute error and counts of closer and farther elements versus
eager for each of Q, K, V and the output. BF16 rounding is used only for the separate mismatch count.
The fa4-wide-first and fa4-static controls respectively reorder the isolation session's shape pairs
and request fixed shapes from the compiler. Each has a separate CUDA diagnostic group.

Each `fa4-fixed-<hidden>` group compares the same packed eager control with the compiled packed
producer using `dynamic=False`. Two sessions declare the same ten arms in opposite orders.
Both check the FP64 errors before capture. The compiled arm records any direct difference from eager
using the same query and cache isolation checks as the FP64 sweep. The `decode-paired-fixed-<hidden>`
groups pair those exact compiled entries with `layer_decode_populated`.

Each `decode-paired-<hidden>` group uses the eager packed entries from `fa4-writes-<hidden>` alongside
`layer_decode_populated`, including the FSLA producer and decode step from populated state. Compare
only complete, successful entries in one session. The original `decode-prefix` groups retain their eager arms.

### Groups and sessions (`groups.py`, `measure/sessions.bzl`)

A GROUP is a selection of central cells and its relation, as code: what it holds (`L1024-N65536-dv64`: 1024 tokens,
value width 64, FSLA's state N = 65536, attention one bf16 head), the parameters its cells share, and the arm sets it
times together. `check` refuses a group whose cells break its claim, read off the registry's fields: a group with layer cells states the `(hidden, write heads,
read terms)` they carry (`layers`) and is refused a cell, or an arm's hidden width or attention cell's query heads, that differs (a prefix group's cells are named from
its heads and terms, so other heads name cells the registry lacks), a group that states N a feature dimension other than N, and an arm label
two groups give other parameters (`check_labels`). Bazel reads the groups through the bench's
`groups` extension (`bazel/private/groups.bzl`, `described()`), so a broken group fails the fetch. `GATE` names the groups whose
sessions' programs `//measure:sessions` builds.

The matched sweep's groups time FSLA's layer prefill in two scopes, each its own member. `layer_prefill_stateful` is the
sweep's FSLA prefill member: a fresh zero state in, the final state stored in its plane as a decode reads it, the plane
restored between calls outside the timer and its bytes recorded beside the time, in the session beside FA4. `layer_prefill`,
with no state in and none stored, is in a session of its own (one FSLA arm a session bounds the device memory). FA4's
cache is the K and V its projection writes, which its with-projections scope already times. A dense cell of a pair takes
its alternating partner's seed, so the pair draws the same inputs and parameters and differs in routing alone.

FLA STANDS BESIDE FSLA IN ONE SESSION (the paired sessions, `pair-L65536-dv64-N<slots>-hid<hidden>`: a ratio comes only from one
interleaved session, and the absolute FLA sessions above stay for the absolute numbers): four-head normalized dense linear attention (`linear.py`,
from `hidden`, the output projection outside) beside FSLA's stateless `layer_prefill` on the layer cells of that slot count and hidden
width, at the same dtype, tokens and value width. THE MATCH (Blake, 2026-12-21: "fsla slots == d_kq"): FLA's key and query width `dk`
equals FSLA's slot count, so both states are `slots` x `d_v` a head. A group is one for each state size of the states axis at the centre's hidden
(256, 4,096 and 1,048,576 slots) and one for each of the sweep's hidden widths at its 65,536 slots (1,024 to 8,192); a state size FLA cannot run at is
that member's recorded refusal, and the session goes on. A pair is read only where both sides measured a member (`fsla_bench.results.comparable`: a
session whose FSLA side all failed is no comparison, and its other members stand as rows of their own).

For each group and arm set, one SESSION (`session.<group>.<arms>`): every bundle's entry of those arms on the group's
cells and the attention reference's, each timed call's SM clock read by the session program itself. An FSLA arm is a LABEL: a group
that names an arm the candidate exports no entry of, or one the arm takes (its kind of cell, decoding or continuing) that the candidate lacks an entry for,
fails the analysis; a baseline contributes the entries it exports, since a commit may predate an arm or a cell: that is a gap in its
coverage, apart from a member that is run and refused. The session is fsla-devtools' interleaved session (docs/specs/measurement/timing.md there: its
barrier, warm-up, random order and resets), its worker holding the card to itself; an entry that cannot run on a cell
(a binary without the arm, a setup that does not fit) is that member's failure and the session goes on. The bench
compares two bundles, and a process of a bundle can run its entries apart from another process of the same bundle,
which a comparison would read as a difference between the two codes: so EVERY SESSION RUNS EACH ENTRY IN TWO PROCESSES
of its bundle (`processes_per_bundle = PROCESSES`, 2: Blake, 2026-11-30), the record holds each member's spread across
them, and the verdict refuses a difference between two bundles' members no larger than that spread (`within_spread`).
EVERY SESSION IS ONE ACTION OF `ROUNDS` x `reps` (Blake, 2026-12-03: the primitive stays one action of rounds x reps, and the number of
setups is not tied to the statistics): fsla-devtools' `device_session(rounds = 8, reps, actions = 1)` sets each entry up and warms it once,
then times at least 8 rounds of `reps` reps interleaved on one box, and on until every member settles (devtools' `stdrel` stopping, at most 15 s timed a member), one ratio a round; the verdict's median ratio and its spread across
rounds are over those, and a round's ratio between two members is a same-box ratio. `actions = k` would split the rounds over k
independent actions (k setups, assembled by `fsla_devtools.timing.rounds`, one box by affinity); the bench states `actions = 1`
(Blake, 2026-12-03), so a session pays one setup.
One MEMORY pass a group (`memory.<group>`) takes each member alone. No session locks the clock: each runs at the
card's own clocks, which it records. Every timed call is one replay of the entry's call captured into a CUDA graph, and the headline is its
GPU time (devtools' `gpu_ms`: the replay's span between two CUDA events). A STANDARD comparison session TRACES NOTHING (`trace = []`), whatever its group claims: a tracer
slows the host's launches, and the timed replay is the headline. The per-kernel breakdown is a DIAGNOSTIC FORM run on purpose: a
group with a breakdown claim (the attention reference where the card is full, the dense linear-attention reference, the matched
sweep and its axes, decode against a populated prefix and continued prefill) has a diagnostic group beside it, `diag-<group>`
(`groups.diagnostic`), with the same cells, arms and sessions and `trace = ["cuda"]`, which adds each member's per-kernel
breakdown from separately traced replays outside the timed ones. Its sessions (`session.diag-<group>.<arms>`) store at their own
labels, never a standard session's, and it has no memory pass of its own. `//tests/measure:test_sessions` holds every standard
session to `trace = []`. DECODE AND CONTINUED PREFILL FAN OUT OVER THE HIDDEN WIDTH (1,024, 2,048, 4,096 and 8,192, the prefill
sweep's): a group each, on the layer cells of its hidden (each its own seed), FA4's projected arms at that hidden; the centre's group
(2,048) keeps the standard names and also holds what no hidden changes, the decode step and FA4's attention alone; the others
are `decode-prefix-L4096-L1048576-dv64-hid<hidden>` and `prefill-prefix-c<chunk>-dv64-hid<hidden>`. A group whose entries JIT-compile (`jit`: the compiled FA4 producer and the dense linear-attention reference, whose Triton kernels build
their driver's C when first run) names the pinned interpreter's headers (`python_headers`) on its sessions, which hands
their actions the graph's compiler and them, never the box's.

Each of them is a DEVICE SESSION (fsla-devtools' `device_session`, docs/specs/measurement/timing.md there): its needs are
`TIMING_NEEDS` (`measure/sessions.bzl`: `card_b200` and `gpu_exclusive`, the measurements' rule -- the card it measures by
its model, no clock lock and no counters), so `bazel build` measures it as an action on the first platform that serves
them (a rented B200 through the router, never this machine's card), its worker holding the card to itself, and its store step stores the sample at the
session's own label, once. A machine that serves no such platform, or mounts no store,
refuses it by name.

### The diffs

For each diff surface both bundles export (`side_oracle`, `side_producer`, ...) and this bench holds a rule for
(`RULES` in `measure/sessions.bzl`: the oracle bit-identical, the producer support-equal; the carry kernel's has none
until a commit states its reassociation), one verdict across the two commits (`diff.<surface>`), its gate
(`diff.<surface>.test`, tagged `oracle`, `manual` and `cross-commit`) and its store (`store_diff.<surface>`). They are manual -- a verdict produces both commits'
sides, the fp64 oracle's included -- and `//measure:diffs` runs every gate. A verdict over a side on the device declares
its `needs` (`DEVICE_SIDE_NEEDS`: `sm_100a`, the architecture fsla builds for) and is a device action, built where a platform serves them and refused by name
where none does; the oracle's and the producer's sides are on the host.

### Records

Each target that stores keeps its samples at its own label (`records/fsla_bench/measure/<target>/<run>.json` in the data
repository): a session at `@fsla_bench//measure:session.<group>.<arms>`, a memory pass at `memory.<group>` (each stored by its store step), a cross-commit verdict at `store_diff.<surface>`, through
`fsla_devtools.results`. A
session's samples are raw and ordered (round, rep, position); which bundle is the reference for a ratio is chosen when
the records are read (`bazel run //:checks.results -- verdict --reference @baseline`), within a session.

### Tests

The groups are checked against the central cells at every fetch of `@bench_groups`; fsla-devtools' own tests check the
session program, the bundle export and the diff (`test_session`, `test_export`, `test_diff`), and the bench's own
`//fsla_bench/measure/tests:test_attention` holds the attention reference's implementations and its `Timed` to devtools' form, and
`//tests/measure:test_sessions` (`tests.measure.test_sessions`) holds every session the gate builds at two processes a bundle, and every
session's and memory pass's stored label to the store's form (`//measure:session_labels`).

## Why

Blake (2026-11-27): "Ok, we can retain clock locking for targeting isolation or stuff like that I guess? Not to make claims about real world performance".

Blake (2026-11-30): "so its not really a null gate, its a count of processes per bundle we distribute and average over. isnt that a better way? and you can just configure num_process 2,3, etc, default 1".

Blake (2026-11-29): comparisons against other systems live in fsla-bench, never in fsla: the bench measures fsla against baselines on the same cells, so fsla takes no dependency on another attention library.
