---
id: measure/sessions
spec: Sessions run each configuration in two fresh sequential processes at the card’s own clocks and store results at distinct collection labels.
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

    bazel build --gpu_work //measure:session.<group> --repo_env=FSLA_CANDIDATE=<fsla checkout> # one session, stored
    bazel build --gpu_work //measure:memory.<group> --repo_env=FSLA_CANDIDATE=<fsla checkout>         # each member alone
    bazel test --gpu_work //measure:diffs --repo_env=FSLA_CANDIDATE=<fsla checkout>                   # the verdicts across commits
    bazel query //measure:all --repo_env=FSLA_CANDIDATE=<fsla checkout>                    # every target

### The bundles

A cross-commit comparison uses independently timed configurations. A group schedules
configurations together for convenience. The reader can also join independent records.
`MODULE.bazel` names two BUNDLES (fsla-devtools' `bundle` tag): `candidate`, the fsla checkout a run names
(`--repo_env=FSLA_CANDIDATE=PATH`: a module names no machine path), built in place with the machine's fsla-devtools, and
`baseline`, a commit of fsla, checked out under the machine's store and built by its own pins, which a run names when it
runs it: `--repo_env=FSLA_BASELINE=<fsla checkout or full commit sha>`, and, naming none, the head of `master` of fsla's
remote as it is when the command runs. No commit is pinned in `MODULE.bazel`, so there is none to move at a release. Each fetch builds what the commit's `//measure:all` holds of timing entries and its diff sides,
and copies it into the repository: `@baseline//:kernel_produce_prefill_<cell>` is fsla's entry of that commit, its bundle (its
Python, its library, its build record) the commit's own. A record names each member by that label, its bundle's digest
and its stamped commit. A commit older than fsla-devtools' `timing_entry` rule is no bundle. A cross-commit session's baseline is one commit, so its
targets must be built with the same `FSLA_BASELINE` (or the same master head): another is a rebuild.

### Collection targets

Select the collection before running the group. Each target uses the registered group geometry, reference
parameters and entry boundaries. For an approved device run, use the commands above with the target
prefix from this table. The target prefix is part of the stored session name and label.

| Timing target | Memory target | Members | Minimum sampling per worker |
| --- | --- | --- | --- |
| `candidate_session.<entry>` | `candidate_memory.<entry>` | One registered FSLA configuration | 8 rounds × 11 attempts |
| `reference_session.<entry>` | `reference_memory.<entry>` | One registered attention reference | 8 rounds × 11 attempts |
| `session.<group>` | `memory.<group>` | Engineering comparison with candidate, available baseline entries and requested references | 8 rounds × 11 attempts |
| `paper_session.<group>` | `paper_memory.<group>` | Candidate and requested references or controls | 8 rounds × 11 attempts |
| `pilot_session.<group>` | No separate memory target | Same members as the corresponding paper session | 8 rounds × 3 attempts |

The single-member collections use one label per distinct entry across the paper groups. A
configuration shared by several sweeps can supply all its comparisons. A reference collection
issues zero FSLA device calls. Neither single-member collection schedules an older FSLA
baseline. Loading the shared Bazel package still resolves the bundle declarations on the host.
An all-failed session can end before storing any result. Record the gap explicitly and keep
successful peer measurements.

The `PAPER` groups are the matched forward comparisons and the gain controls defined by the group
registry. The primary alternating layer uses entmax 2 (sparsemax) on each sparse factor and softmax
on each dense factor. It and the dense softmax control use native gain 1 in prefill, decode and
all three training phases. The gain sweep times five candidate entries independently. For controlled parameter sweeps,
keep random draws fixed wherever geometry permits. All five logit gains (0.25, 0.5, 1, 2 and 4) use
the same initial weights and inputs from seed 7401 in the 2,048-wide sweep. Only the routing
projection is scaled. The paper manifest compares each gain to gain 1, including a self-comparison. Report support, mask density,
execution plans and latencies separately from the centre's FA4 comparison. The `PILOT`
subset covers the 524,288- and 1,048,576-token prompt lengths at op, projected and layer scope,
both stateless and retaining. Prefix length and total tokens across a batch do not qualify a group.
The short-repetition pilot has its own records. A group name ending in `-pilot` selects the
single-prefix decode group and says nothing about repetitions.

Paper and pilot programs omit baseline entries. Record only the owners that the program actually
declares. Their entry descriptions, bundle digests and environments are in the stored semantics,
and each measured owner has its own checkout stamp. No baseline revision is required for these
observations. Loading the shared build package still resolves the baseline exports for regression
targets and can build that bundle on the host. This costs no baseline device calls in paper or pilot
collection. Keep the full runs and reduced pilots separate.

The single-term stateless layer sweep uses one read per writer and four FA4 query and KV heads.
It doubles prompt length from 4,096 through 1,048,576, sharing its 65,536-token entry with the
read-term sweep. The reference checks use `store_reference_one_term_lengths` for the other lengths,
`store_reference_extremes` for the centre term controls and `store_reference_variations` for
the supplemental grids, batches, read-term counts and populated prefixes. All three targets
are in `//fsla_bench/measure/tests`.

### Synthetic inputs

The `operand-streams/v1` draw protocol assigns each logical operand a local generator.
The FSLA root seed is 7401 for prompt, shape, state size and gain sweeps, 7430 for decode
and 7431 for continuation. Reference cells use root zero. Prefix data, incoming tokens,
query, key, value and output maps have separate streams. FA4 packs the three maps after
drawing them. The number of query heads therefore has no effect on its KV weights.
Prompt length and batch size leave weights fixed. Shared seeds give reproducible draws
for identical shapes on the same device and software stack. A tensor with a different
shape need not contain the smaller draw as a prefix. A shared root across different
methods would also be insufficient to establish identical operands.

### Reference implementations

**Normalized FLA prefill.** An explicit `scope` selects the normalized BF16 entry. Its QKV cell gives the batch,
tokens, heads, value width and seed. Set `hidden` to the layer width and `dk` to the feature width per head.
Each scope uses the same BF16 hidden input and projection weights, drawn from independent operand streams. The `op` times one
call on ready ELU + 1 features and values. The `projected` call includes input projection and feature formation.
The `layer` call uses the pinned LinearAttention layer with identity output normalization and its own output map.
Calls of up to 64 tokens use fused recurrent attention, including short tails. Longer calls use chunk attention.

The default `segment=0` means one whole call. An explicit positive segment length smaller than the prompt may split hidden inputs before
projection at projected and layer scope. It times the complete sequence, all state handoffs and output assembly.
The layer uses a fresh Cache for each sequence. Its segment calls consume both the numerator and running key
sum. With `retain=1` the final pair is copied to compact, stable input storage inside the graph. Independent
samples zero those tensors before replay. Stateless calls keep no continuation. Record actual segment lengths,
backend per segment, logical and backing bytes of the retained state, and any oversized intermediate storage.

At batch 1, four heads, 65,536 tokens, value width 64 and hidden width 2,048, the preflight estimates below
cover only Q and K in BF16. Include weights, workspaces, intermediate storage and graph allocations
when reviewing actual feasibility. The host checks the largest per-call operand and chunk-state extents against
the signed 32-bit offset range before allocation. An unresolved index range is a refusal, separate from OOM or
a demonstrated device fault. The session and isolated memory pass report actual outcomes separately.

| Feature width | Whole Q + K | Q + K for 1,024 | Whole call | 1,024-token segments |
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
Report both narrow stress results.
Validate each measured split on its actual width, lengths and input draw. The stress cases cannot
qualify or disqualify that different workload. The 8,192-token and 512-token split candidates at
65,536 and 1,048,576 features reach the conservative extent bound. Check memory and indexing
before use. Record contention, index risk, capacity lower bounds, unsupported calls, actual allocation
failures and numerical failures separately. Only a successful whole call represents native FLA.
Passing the small-width screen still requires evidence for the actual dispatch and size-dependent risks.

**FlashAttention.** The diagnostic controls include torch-dispatched FA2 and FA4.
The native FA4 comparisons use the pinned CuTe interface, including automatic KV splits at decode.
Torch-dispatched controls restore their selected implementation through a reset callback.
The `decode-populated-projected-h<hidden>` groups compare `projected_decode_populated` against FA4.
For one token, both projected and layer calls use a single packed KV write and a compiled QKV producer
with `fullgraph=True`, `dynamic=False` and `max-autotune-no-cudagraphs`. Only the layer includes the output map.

Native BF16 FA4 calls CuTe directly. Torch-dispatched controls select and verify the active implementation.
A separate validation action checks the populated prefix, query layout and new KV slot against the same
producer run eagerly. It records direct output agreement and FP64 errors for Q, K, V and attention.
When BF16 query rounding affects the output, the entry checks each query with both cache updates.
The FP64 reference projects from the promoted operands and includes the unrounded new K and V in attention.

### Forward comparisons

One subject name states what each member does. The implementation is recorded separately.

| Workload | Public op | Projected | Layer |
| --- | --- | --- | --- |
| Stateless prompt | `op_prefill_stateless` | `projected_prefill_stateless` | `layer_prefill_stateless` |
| Retain from zero | `op_prefill_retaining` | `projected_prefill_retaining` | `layer_prefill_retaining` |
| Continue a prefix | `op_prefill_continued` | `projected_prefill_continued` | `layer_prefill_continued` |
| Decode from zero | `op_decode_empty` | `projected_decode_empty` | `layer_decode_empty` |
| Decode after prefill | `op_decode_populated` | `projected_decode_populated` | `layer_decode_populated` |

The group name orders these fields as operation, state, scope, then geometry. Each group has a
`session.<group>` target and a `memory.<group>` target with the same members. The report pairs only
the groups declared for forward comparisons. Use the layer boundary for end-to-end claims.

| Example group | What it measures |
| --- | --- |
| `decode-empty-layer-h2048` | FSLA from zero, alternating and dense routing |
| `decode-empty-projected-h256-gain1` | A four-head FSLA development control before output projection |
| `decode-populated-layer-h2048-pilot` | One token after 4,096 positions, FSLA and FA4 |
| `decode-populated-projected-h2048` | Five prefixes from 4K to 1M, alternating and dense FSLA with FA4 |
| `prefill-continued-op-h2048-c1024` | The public op on 1,024 new tokens after a prefix |
| `prefill-retaining-layer-h2048-t65536` | Full layer on 65,536 prompt tokens with state retained |
| `prefill-stateless-layer-h2048-t65536-n256-fla` | Stateless FSLA and FLA with 256 state slots per head |

Continued prefill adds 128, 256, 1,024 or 4,096 tokens to prefixes of 4,096, 16,384, 65,536,
262,144 or 1,048,576 tokens. The `c` suffix names the number of new tokens. Each group pairs
FSLA with native FA4 at the same prefix length and includes the state or cache update.

FSLA populates state by production prefill outside timing. FA4 starts from a drawn populated KV cache. Missing prefill is a setup failure.
Empty decode draws the token at one fixed offset with no prefix computation. Its groups have no FA peer.
Synthetic controls preserve their declared state source. Dense and alternating comparisons share a
seed, geometry and state source. The pilot selects one prefix for validation.

An explicit FA4 `scope` uses the native causal call with automatic splits. `op` starts from ready Q, K and V.
For a retaining call the new K and V enter the cache inside timing. `projected` includes the QKV projection and `layer` also restores
token-major head order and applies one bias-free output map. A stateless call consumes the projection directly.
A caller split, when supplied, cuts hidden inputs before projection and charges every chunk's cache update,
attention over its visible prefix and output assembly. A sample overwrites the entire tail before reading it.
The independent FP64 test uses explicit GQA head groups and causal slices. The device target
`test_forward_attention_kernel` checks graph replay, cache and output with a provisional 1% relative L2
screen per component and exact zero for zero norm. Ready Q, K and V must remain unchanged.
An op that appends ready K and V must copy them exactly. A host substitute exercises the same boundaries.

Read a stored session with the checkout and its matching fsla-devtools on the Python path.

```sh
python -m fsla_bench.measure.forward --manifest
python -m fsla_bench.measure.forward "$record" --memory "$memory_record" --evidence "$evidence" --results "$results_checkout"
```

The session and optional memory arguments name the store's run JSON files. Their output paths resolve beside
those records. Match exactly one owner and cell per side. For cross-run joins use the
[selection reader](../../guides/local-runs.md#selection). Check the actual workload, backend,
unlocked B200, untraced protocol and state policy. Each member needs an independent passing validation.
Recompute settling from the accepted calls and their round history. Check the sampling policy,
process assignment and unique round and repetition coordinates before pooling. Timing and memory
records must agree with their stored keys, labels, member declarations, bundle stamps and machines.
Keep the raw records immutable. Each worker must have sufficient coverage on its own.
For `independent/v1`, take the median of the worker medians for each configuration.
Divide FSLA by the reference for a latency ratio and the reference by FSLA for speedup.
Flag overlap, differences within process spread and sampling limits. Preserve descriptive
ratios with uncertainty. A routing comparison divides alternating by
dense FSLA directly. A failed FLA member leaves that comparison intact.

Build `//fsla_bench/measure/tests:store_fa4_numerics` and `//fsla_bench/measure/tests:store_fla_numerics`
with `bazel build --gpu_work` from a committed checkout. Each report records the timing bundle, GPU, raw
FP64 errors, exact checks, decision rule and verdict. The FLA report includes both long diagnostics.
A complete report requires passing outcomes for all selected tests and exactly the declared case
identities. A successful instrument can record a numerical failure. The FLA suite checks both a
recurrent tail and a split consisting entirely of full chunks. A timing needs its own backend.

The evidence file selects immutable reports. Set `results_commit` to the full fsla-results commit and
`records` to a list of selections. Each selection names its `family` (`fsla`, `fa4` or `fla`), timing
`owner`, store `run`, report `case` and `coverage`. Use `exact` for the measured configuration.
For reviewed `representative` coverage supply the applicability `reason` and the `size_checks`.
The reader uses Git objects from the results checkout at that commit. It checks the label, run,
provenance, bundle digest, environment and measured boundary. Each cited size check resolves to a pinned record. Record whether its workload and traversal match
and separately how many outputs it checks. FSLA checks stored operands. Projected and layer
references reproject in FP64. Keep encoding fidelity and stress outcomes separate. Record each
worker build and check agreement before pooling for a comparison. Only a production forward case can validate a layer timing.
Controlled FSLA inputs establish representative coverage only. Representative FA4 evidence must
exercise the same operation, causal mode, prefix source, projection and cache policy.
Without applicable evidence a result remains diagnostic.

### Sampled reference checks at benchmark sizes

Use `bazel build --gpu_work //fsla_bench/measure/tests:store_reference_sizes` on a B200 for the 65,536-token
layer checks. These use the registered stateless and retaining FA4 entries and single-call FLA at feature
width 256. The separate `//fsla_bench/measure/tests:store_reference_extremes` target checks single-call
FLA at width 4,096, stateless FA4 at one and sixteen query heads per KV head (op and layer), and projected
and layer FA4 decode after a populated 1,048,576-token prefix. It also checks full-layer FA4 on a
1,048,576-token prompt, both returning outputs alone and retaining the cache.

The instrument replays each full workload in a CUDA graph. It checks the output at zero-based rows
0, 63, 64, 1,023, 1,024, the midpoint and the last token, or the sole appended row for decode.
The FA4 oracle uses explicit causal slices and checks the retained cache. The FLA reference projects
in FP64 and sums each sampled query's causal scores times values in blocks of up to 1,024 keys, one head and up to 2,048 features at a time. It divides
once by the accumulated score plus epsilon and applies the output projection. The same 1% relative L2
screen applies per component, with exact zero for zero norm. FLA also checks the final row separately.

Read the stored `reference-size-checks/v1` report by group. Check the device, bundle digest, environment,
owner, workload and each case's status and errors. Cite the results commit, store, run and group in
the representative evidence's `size_checks` with the transfer rationale. These observations supplement
the complete numerical reports. They only cover the sampled rows and cannot qualify a different dispatch.

### Groups and sessions (`groups.py`, `measure/sessions.bzl`)

The manifest validates the central cell geometry and reference parameters before declaring sessions.
FA4 groups exercise sequence length, batch, hidden width, topology and read terms. Separate FSLA
controls isolate gain. FLA comparisons use the same number of write heads and the same state width
per head. A whole call and a segmented experiment have distinct labels. The single-head FLA feature sweep
uses the same normalized implementation and explicit scope. Reference-only implementation and fill
diagnostics stay outside the forward report. The discovery filter `fsla_bench.results.comparable`
retains a record with any successful measurement. Only a validated pair of selected members
can establish a ratio. A peer failure does not invalidate the successful members.

Each engineering session includes all matching baseline entries. Missing candidate entries fail
analysis. A baseline that predates an arm or cell contributes only the entries it exports for the
requested subject and scope. Record a missing baseline entry separately from a member that failed
during execution. In either collection, a runtime failure drops that member while the others continue.
Every entry and cell runs twice, one fresh process per pass. The second pass reverses
the first pass's seeded order. A process exits before the next worker starts. The first
and second process may need different numbers of rounds.

Each worker warms up independently and records at least eight rounds. After ten accepted
calls and either 500 ms of GPU time or 1,100 calls, the worker can stop on low relative
standard deviation (0.5%) or a stable noise estimate. The 15-second budget belongs to one
worker and is checked only after the minimum rounds. A timeout with sufficient coverage
remains flagged. Missing minimum coverage in either worker prevents a comparison. The
device action timeout reserves 60 seconds plus 35 seconds per worker. Paper timing floors
are 360 seconds, 600 seconds for prompts of at least 524,288 tokens and 1,200 seconds
from 1,048,576 tokens. The populated decode groups with 15 members reserve 1,110 seconds
for 30 workers. Engineering and pilot actions have a 1,800-second floor.

The pinned devtools timer and allocator protocols determine which results are comparable.
Timer v4 and allocator v3 use one non-default CUDA stream per worker for fixture setup, retained
forward graphs, warmup, reset, explicit graph capture, upload, replay and checks. The timestamps
still bracket only the measured launch. Compare results using the same stream policy.

A memory pass starts a fresh worker for each member, with five calls per measurement phase. The
allocator record includes construction, eager samples after reset, graph capture and residency,
replay samples and teardown. An eager result can survive a graph failure. Compare the allocated and reserved
peaks separately. The inventory counts shared tensor backing once, including packed KV. A retained cache
or FLA recurrence belongs to state. A preallocated cache used only between segments belongs to workspace.
The forward report requires the same member, cell, bundle digest, GPU model, driver, compute capability
and realized workload including strategy and storage layout. Numerical diagnostics
can differ. A matching memory record never makes an ineligible time eligible.

Each session records the unlocked SM clock. A timed call is one replay of the entry's captured CUDA graph.
Its GPU time (`gpu_ms`) spans two in-graph device timestamps. The stopwatch flushes L2 and holds the
stream until the host queues the replay. A blocker timeout rejects the sample. Standard comparison,
paper and pilot sessions use `trace = []`. The per-kernel breakdown runs separately. A
group with a breakdown claim (the attention reference where the card is full, the dense linear-attention reference, the matched
sweep and its axes, decode against a populated prefix and continued prefill) has a diagnostic group beside it, `diag-<group>`
(`groups.diagnostic`), with the same cells, arms and sessions and `trace = ["cuda"]`, which adds each member's per-kernel
breakdown from separately traced replays outside the timed ones. Its sessions (`session.diag-<group>`) store at their own
labels, never a standard session's, and it has no memory pass of its own. `//tests/measure:test_sessions` holds every standard
session to `trace = []`. The decode and continued prefill groups cover hidden widths 1,024, 2,048, 4,096 and 8,192.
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
repository). The collection targets above store their own timing and memory passes, and cross-commit
verdicts use `store_diff.<surface>`. The store writes through `fsla_devtools.results`. Read the raw
samples by worker index and then by round and repetition. Use the reported medians for
independent comparisons. Both timing envelopes and outputs must declare `independent/v1`.

For separately selected members, bind each source by its actual owner, cell, executor,
parameters, draw code, measured implementation revision, bundle digest, dependency environment
and passing numerical evidence. Require the same draw implementation, sampling protocol,
GPU model, compute capability and driver across runs. Keep both physical GPU identities
and measured clocks. Treat mismatches as diagnostics without a speedup. A changed candidate
alone does not invalidate a measured reference from an earlier group. Its own timing, memory
and validation must still describe the same implementation and workload. Choose all records
explicitly. A missing or malformed selected artifact fails the export.

### Stateless layer training

The training matrix is independent of the forward table. Each member owns one
`training_session` and one `training_memory` target. Both select a single entry and cell.
A reference program has no FSLA launch. A candidate program uses the selected FSLA bundle
alone. Two fresh sequential workers time the entry at unlocked clocks. The allocator pass
uses five eager and five replay samples. A shared configuration has one record per mode.

All calls are causal BF16 with batch one, hidden size 2,048, value width 64, input and
output projections, no dropout, no optimizer and no gradient accumulation. The phases are
measured separately. Step runs a fresh forward and one pullback, returning output and
all gradients. Forward builds a gradient-enabled graph and returns the output. Backward
reuses an eager graph with its saves already live at baseline. The latter two phases
explain the work. Neither their times nor their peaks are additive.

The length sweeps double from 4,096 to 1,048,576 tokens. FSLA uses four writers, 16⁴
slots each, alternating sparsemax and softmax routing at native gain 1. Compare one term
with four query heads and four terms with sixteen. FA4 always has four KV heads and
uses one packed projection, native CuTe attention and a trainable output map. The output
map takes 256 FSLA channels and 256 or 1,024 FA4 channels respectively. At 65,536 tokens
compare four-term alternating and dense FSLA against normalized FLA for 16², 16³, 16⁴
and 32⁴ slots per writer. FLA has four heads, one feature per slot, ELU+1, identity
output normalization and four trainable projections. Its native whole layer materializes
Q and K together. Their BF16 storage alone is 1 TiB at the largest width. Refuse if a
proven simultaneous lower bound exceeds device capacity. There is no automatic split
or element-count cutoff. Segmented FLA is outside this native matrix.

The reference root seed is zero and the FSLA root seed is 7,401. Named streams separate
hidden states, projection weights and the BF16 output cotangent at every token. FSLA
initializes its biases to zero. The reference projections have no bias. Workloads match
in geometry where stated, with different draws and parameterizations.

The training evidence records the phase, actual executable, gradient targets, plan and
bundle. The reference checks compare each named tensor with its own FP64 projection and
causal equations. The small suite uses all 129 outputs. Long checks first exercise the
full draw, then restrict the output cotangent to positions 0, 63, 64, the midpoint and
the last token. They include all causal keys and values for those outputs and differentiate
through every contributing input and projection. They use block recomputation to bound
intermediate storage. This restricted check does not verify the full long-context derivative.
The provisional screen is relative L2 at most 0.04 per tensor, with exact zero for a zero
reference norm. Record native FA4 reduction variation separately. Check both eager and
captured arithmetic against FP64. The deterministic control is a separate test. Timing keeps
the default native reductions. FSLA uses its own stored-operand oracle on a compact sequence
and checks full-size replay. Distinguish representative evidence from a full numerical check.

The training export requires one explicitly selected timing run and matching numerical
evidence per side for a speedup. Check the revision, dependency environment, actual entry,
draw, device and driver, protocol, two worker histories and phase. A new candidate revision
alone leaves an independently validated reference reusable. Keep memory separate with its
own run ID, absolute and incremental peaks, capture residency and eager observations if
capture fails. Preserve member errors, missing records and rejected comparisons without
a speedup. If no worker reaches setup, the runner can refuse a singleton before storing
a timing record. Supply that refusal as the member's reason.

### Tests

The groups are checked against the central cells at every fetch of `@bench_groups`; fsla-devtools' own tests check the
session program, the bundle export and the diff (`test_session`, `test_export`, `test_diff`), and the bench's own
`//fsla_bench/measure/tests:test_attention` holds the attention reference's implementations and its `Timed` to devtools' form, and
`//tests/measure:test_sessions` (`tests.measure.test_sessions`) holds every session the gate builds at two processes per configuration, and every
session's and memory pass's stored label to the store's form (`//measure:session_labels`). The host test
reads every paper and pilot program manifest and checks the roster, label, sampling parameters,
trace setting and matching memory membership without running device work.

## Why

Blake (2026-11-27): "Ok, we can retain clock locking for targeting isolation or stuff like that I guess? Not to make claims about real world performance".

Blake (2026-11-29): comparisons against other systems live in fsla-bench, never in fsla: the bench measures fsla against baselines on the same cells, so fsla takes no dependency on another attention library.
