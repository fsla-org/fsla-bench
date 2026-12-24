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

`linear.py` keeps the original dense linear-attention controls. Without an explicit `scope`, the entry is `fla_linear`, flash-linear-attention's chunked linear attention (`chunk_linear_attn`, bf16) with
queries and keys of feature dimension `dk`, a timing entry on every QKV cell a group names it on
(`linear.dk=<dk>.<cell>`, and with the layer's width `linear.<dk>,h=<hidden>.<cell>`, each level in its own session): the dense state a sparse FSLA state stands against, whose refusal or out-of-memory is that member's
recorded outcome. Its `level` is `op` without `hidden`: the chunked op alone, normalized (`normalize=True`) as FSLA's and FA4's attention-only outputs are, on queries and keys drawn at build and the cell's values; the parameter `norm` = 0 leaves it unnormalized: the `fla-L65536-dv64` group's op arms carry it, so the records stored in that form stay at their labels.
With `hidden` it is `layer`, timed in the one call: a hidden state of `[batch, tokens, hidden]` projected by bf16 GEMMs to the queries and keys
(width `dk`) and the values (the cell's value width) of each head, `elu + 1` on the queries and keys, and the op normalized (`normalize=True`): the scope of FSLA's and FA4's layer entries, the output projection outside. The parameter `out` = 1 adds the output projection back to `hidden` (the weights drawn once at build): the `fla-L65536-dv64` group's layer arms carry it, so the records stored at the projected scope stay at it. A reading pairs the entry with FSLA's entries of its own level. `attention.py`'s entry takes grouped-query attention as the parameter `kv_heads` (the cell's heads are the query
heads, shared by groups over `kv_heads` key and value heads, never repeated). Bare grouped attention keeps only the
selected key and value heads in compact storage. A continuation copies those heads directly into the cache tail and
releases the source tensors before the first launch.

**Normalized FLA prefill.** An explicit `scope` selects the normalized BF16 entry. Its QKV cell gives the batch,
tokens, heads, value width and seed. Set `hidden` to the layer width and `dk` to the feature width per head.
Each scope uses the same BF16 hidden input and projection weights, drawn from seed + 1. The `op` times one
call on ready ELU + 1 features and values. The `projected` call includes input projection and feature formation.
The `full` call uses the pinned LinearAttention layer with identity output normalization and its own output map.
Calls of up to 64 tokens use fused recurrent attention, including short tails. Longer calls use chunk attention.

The default `segment=0` means one whole call. A separate `segment=1024` entry may split hidden inputs before
projection at projected and full scope. It times the complete sequence, all state handoffs and output assembly.
The layer uses a fresh Cache for each sequence. Its segment calls consume both the numerator and running key
sum. With `retain=1` the final pair is copied to compact, stable input storage inside the graph. Independent
samples zero those tensors before replay. Stateless calls keep no continuation. Record actual segment lengths,
backend per segment, logical and backing bytes of the retained state, and any oversized intermediate storage.

At batch 1, four heads, 65,536 tokens, value width 64 and hidden width 2,048, the preflight estimates below
cover only Q and K in BF16. Include weights, workspaces, intermediate storage and the other resident members
when reviewing actual feasibility. The host checks the largest per-call operand and chunk-state extents against
the signed 32-bit offset range before allocation. An unresolved index range is a refusal, separate from OOM or
a demonstrated device fault. The session and isolated memory pass report actual outcomes separately.

| Feature width | Whole Q + K | Q + K for 1,024 | Whole call | Fixed fallback |
| ---: | ---: | ---: | --- | --- |
| 256 | 256 MiB | 4 MiB | Within bounds | Unneeded |
| 4,096 | 4 GiB | 64 MiB | Within bounds | Unneeded |
| 65,536 | 64 GiB | 1 GiB | Indexing risk | Within bounds |
| 1,048,576 | 1 TiB | 16 GiB | Exceeds B200 memory | Indexing risk |

The device test `test_linear_device` compares graph replay to an independent streaming FP64 recurrence.
It writes a JSON report per case to Bazel's test outputs. The provisional screen requires finite values and
relative L2 error at most 1% per output or state component, with exact agreement for zero reference norm.
The 64-segment checks use a constant 1.125 key and a seeded projection. Each checks late outputs and a
subsequent token. Inspect both `long-controlled.json` and `long-seeded.json` before using segmented results.
A numerical failure in either diagnostic disqualifies the fallback even when the test successfully recorded it.
Passing the small-width screen still requires evidence for the actual dispatch and size-dependent risks.

`attention.py` is fsla-bench's own entry: `flash`, causal attention through torch's forced flash backend, a timing entry
on every QKV cell a group names (`flash.<cell>`, and each of a group's own arms, `flash.T=4096.<cell>`), in the bench's
bundle (`//measure:bundle`). Its parameter `impl` names the flash implementation torch dispatches the call to -- torch's
own FA2 when absent, `FA4` the CuTe DSL FlashAttention the lock holds (`flash-attn-4`), which torch registers -- and each
entry makes its implementation the process's through the `Timed`'s `reset`, which devtools runs before every call that follows a call (never
before an entry's first, a warm-up call whose time is discarded), so entries of two implementations share their bundle's processes and
interleave in one session. It is timed as every entry is, by devtools' stopwatch, a CUDA graph replay of its `launch`, in a device session (below). Its
`level` is `op` for attention alone and `layer` with the QKV projection (`hidden`), so a reading pairs it with FSLA's entries of its own level.
A projected entry draws none of the cell's queries, keys or values (its projection replaces the query and overwrites the cache's tail): it holds its cache, hidden state and weights.

The `decode-paired-fixed-<hidden>` groups compare `layer_decode_populated` with native FA4 on one
new token. Each `flash@sp<hidden>t<prefix>` entry projects QKV together and writes the new K and V
into a single prebound slot of a packed cache. Only this producer is compiled, with `fullgraph=True`,
`dynamic=False` and `max-autotune-no-cudagraphs`. The stopwatch captures it and causal FA4 with
automatic splits in one graph after warmup. Output projection is outside the timed call.

Before capture the entry checks the populated prefix, query layout and new KV slot against the same
producer run eagerly. It records direct output agreement and FP64 errors for Q, K, V and attention.
When BF16 query rounding affects the output, the entry checks each query with both cache updates.
The FP64 reference projects from the promoted operands and includes the unrounded new K and V in attention.

### Forward comparisons

Each paper group declares its timed boundary. `pilot-{op,projected,full}-2048` appends one token to
4,096 positions. The other groups cover decode prefixes, continued prompts, fresh and retaining prompts,
state widths and layer geometry. The original `decode-paired-fixed` groups supply projected decode.
At hidden width 2,048 the three decode scopes also pair dense and alternating FSLA with the same seed
and FA4 reference at each prefix from 4K to 1M. Each routing ratio comes from that three-way session.
Every FSLA layer cell requested by these groups must exist in the candidate exports. The older revision can
contribute a subset. The manifest enumerates registered cells only. Do not infer support for a missing cell.

An explicit FA4 `scope` uses the native causal call with automatic splits. `op` starts from ready Q, K and V.
For a retaining call the new K and V enter the cache inside timing. The existing attention-only control
continues to start with that write complete. `projected` includes the QKV projection and `full` also restores
token-major head order and applies one bias-free output map. A stateless call consumes the projection directly.
A caller split, when supplied, cuts hidden inputs before projection and charges every chunk's cache update,
attention over its visible prefix and output assembly. A sample overwrites the entire tail before reading it.
The independent FP64 test uses explicit GQA head groups and causal slices. The device target
`test_forward_attention_kernel` checks graph replay, cache and output with a provisional 1% relative L2
screen per component and exact zero for zero norm. A host substitute exercises the same boundaries.

Read a stored session with the checkout and its matching fsla-devtools on the Python path.

```sh
python -m fsla_bench.measure.forward --manifest
python -m fsla_bench.measure.forward "$record" --memory "$memory_record" --evidence "$evidence" --results "$results_checkout"
```

The session and optional memory arguments name the store's run JSON files. Their output paths resolve beside
those records. Match exactly one owner and cell per side from the same run. Check the actual workload, backend,
unlocked B200, untraced protocol and state policy. Each member needs an independent passing validation.
Keep the raw records immutable. Only pairs with accepted calls in both processes on both sides, matching
rounds, a resolved timer and a difference outside process spread receive a ratio. Divide FSLA by the reference
within each round and report the median and IQR of those ratios. A routing comparison divides alternating by
dense FSLA directly. A failed FLA member leaves that comparison intact.

Build `//fsla_bench/measure/tests:store_fa4_numerics` and `//fsla_bench/measure/tests:store_fla_numerics`
with `bazel build --gpu_work` from a committed checkout. Each report records the timing bundle, GPU, raw
FP64 errors, exact checks, decision rule and verdict. The FLA report includes both long diagnostics.
A successful instrument can record a numerical failure.

The evidence file selects immutable reports. Set `results_commit` to the full fsla-results commit and
`records` to a list of selections. Each selection names its `family` (`fsla`, `fa4` or `fla`), timing
`owner`, store `run`, report `case` and `coverage`. Use `exact` for the measured configuration.
For reviewed `representative` coverage supply the applicability `reason` and the `size_checks`.
The reader uses Git objects from the results checkout at that commit. It checks the label, run,
provenance, bundle digest, environment and measured boundary. Segmented FLA always includes both
long diagnostics from the same report. Only a production forward case can validate a layer timing.
Without applicable evidence a result remains diagnostic.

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
One MEMORY pass per group (`memory.<group>`) starts a fresh worker per member and cell. The
`cuda_allocator_v2` record includes construction, eager samples after reset, graph capture and residency,
replay samples and teardown. An eager result can survive a graph failure. Compare the allocated and reserved
peaks separately. The inventory counts shared tensor backing once, including packed KV. A retained cache
or FLA recurrence belongs to state. A preallocated cache used only between segments belongs to workspace.
The forward report requires the same group, member, cell, bundle digest, GPU model, driver, compute capability
and realized workload including strategy and storage layout. Numerical diagnostics and fallback explanations
can differ. A matching memory record never makes an ineligible time eligible.

Each session runs at the
card's own clocks, which it records. Every timed call is one replay of the entry's call captured into a CUDA graph, and the headline is its
GPU time (devtools' `gpu_ms`: the replay's span between two CUDA events). A STANDARD comparison session TRACES NOTHING (`trace = []`), whatever its group claims: a tracer
slows the host's launches, and the timed replay is the headline. The per-kernel breakdown is a DIAGNOSTIC FORM run on purpose: a
group with a breakdown claim (the attention reference where the card is full, the dense linear-attention reference, the matched
sweep and its axes, decode against a populated prefix and continued prefill) has a diagnostic group beside it, `diag-<group>`
(`groups.diagnostic`), with the same cells, arms and sessions and `trace = ["cuda"]`, which adds each member's per-kernel
breakdown from separately traced replays outside the timed ones. Its sessions (`session.diag-<group>.<arms>`) store at their own
labels, never a standard session's, and it has no memory pass of its own. `//tests/measure:test_sessions` holds every standard
session to `trace = []`. The decode and continued prefill groups cover hidden widths 1,024, 2,048, 4,096 and 8,192.
The `decode-prefix` groups time the empty-state layer. At width 2,048 they also compare the carried
decode step with attention alone. The `prefill-prefix` groups time continued prefill.
A group whose entries JIT-compile (`jit`: the compiled FA4 producer and the dense linear-attention reference, whose Triton kernels build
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
