# Local runs

Everything runs through Bazel (`bazel run`, its arguments after `--`, in this checkout), on one of the workspace's two
environments. Each is composed in the graph (`MODULE.bazel`, fsla-devtools' `python` tag) from its lock's wheels --
one repository a wheel, fetched against the lock's hashes and held once in the shared repository cache -- and the
packages no index serves, pinned by their public commits' archives:

| Environment | Its stack | Its interpreter |
|---|---|---|
| `bench_env` | torch 2.14 (CUDA 13.0, fsla's), FA4 (`flash-attn-4`, the CuTe DSL FlashAttention torch registers as its flash implementation `FA4`), the fla fork's fsla branch, zoology, chromatic-recall, fsla_devtools (`requirements.lock`) | `bazel run //:bench_python -- <args>` |
| `research_env` | the baselines' stack: torch 2.6 (CUDA 12.4), flash-attn's release wheel, upstream fla 0.4.2, zoology, chromatic-recall (`research.lock`) | `bazel run //:research_python -- <args>` |

fsla is never installed: a run that imports it (the arms registry does, so the cells' chunks, the manifests' tool, the
smoke and the model tests) reads it from the candidate bundle's tree (`@candidate//:tree`, the fsla checkout a command
names with `--repo_env=FSLA_CANDIDATE=PATH`, built by its own pins), never a checkout on a path. The MQAR smoke builds
every arm on a device and runs one forward pass; it is a device test like any other, routed by its needs (`sm_100a`):

```bash
bazel test --gpu_work //fsla_bench/mqar/tests:test_mqar_smoke --repo_env=FSLA_CANDIDATE=<fsla checkout>
```

The measurement suite is Bazel targets (`measure/`, over fsla-devtools' measurement rules): two fsla BUNDLES -- the
`candidate`, the fsla checkout a run names, and the `baseline`, the fsla commit or checkout it names the same way (`--repo_env=FSLA_BASELINE=<fsla checkout or full commit sha>`), else the head of fsla's `master` -- each built in its own
workspace by its own pins through the front door, on this machine's config as it is: so the baseline is a commit
whose own pinned fsla-devtools reads the router's config (fsla-devtools' docs/specs/router/router.md), kept by content in the machine's bundle cache and read here through
this checkout's pointer (fsla-devtools' `bundle` tag, its docs/specs/measurement/bundles.md), each on an environment composed here from
the lock and packages its bundle ships (`candidate_env`, `baseline_env`), their timing entries beside fsla-bench's
attention reference in one interleaved session per group of central cells and arm set, each entry's calls spread over
two processes of its bundle and pooled (the verdict refusing a difference under their spread), a memory pass a group, and the diffs of the surfaces both commits export; every result stored. Each session is a
device session, measured as an action on a platform its needs (`card_b200`, `gpu_exclusive`) route it to, its worker
holding the card, and stored by its store step, the one action that writes into the store; a diff over a side on the device is a device action too (`needs`), its verdict a build output
on the platform its needs route it to. See [the measurement suite](../specs/measure/sessions.md). A command naming the candidate builds its bundle first;
the baseline's is built on its first miss (a master head the machine has none of); the gate reads the bundles the checkout's pointers name:

```bash
bazel build --gpu_work //measure:session.layer-alt-entmax1.5-64x64-T2048-w512-b2-s0.produce --repo_env=FSLA_CANDIDATE=<fsla checkout>
bazel --bundle candidate <fsla checkout>      # the candidate's bundle alone, and this checkout pointed at it
bazel --bundle baseline [<checkout or sha>]   # the baseline's, master's head when none is named
```

The bundles' wheels are this workspace's: their hubs (`candidate_pypi`, `baseline_pypi`) read the locks the bundles
ship, so a bundle whose lock moved is a lock update here (`bazel mod deps --lockfile_mode=update`).

Every measurement is made on a rented card through the router, and no session runs on this machine's card.

## Export forward comparisons on the CPU

The selection and the resulting table belong with the document that uses them. From a pinned
fsla-bench checkout, give [the forward reader](../specs/measure/sessions.md#forward-comparisons)
a Git clone of fsla-results containing the selected objects. It reads the named commit even when
the checkout has moved. Set the bundle variables as above for the Bazel workspace. Output
files are ordinary JSON.

```bash
bazel run --nogpu_work //fsla_bench/report:forward \
  --repo_env=FSLA_CANDIDATE="${FSLA_CANDIDATE:?}" --repo_env=FSLA_BASELINE="${FSLA_BASELINE:?}" -- \
  --selection /path/to/selection.json --results /path/to/fsla-results --out /path/to/table.json
```

For a reader without the build environment, put this checkout and the fsla-devtools checkout
pinned in `MODULE.bazel` on the Python path. The same command-line arguments work with
`python3 -m fsla_bench.report.forward` using Python 3.10 or newer. No worker, PyTorch or GPU is
needed for this direct read. Run `python3 -m fsla_bench.measure.forward --manifest` to list the
registered pairs.

### Selection

A `forward-selection/v1` JSON object has a `schema` field with that value, `results_commit`,
`candidate`, `baseline` and `bench` (the four full commits), and a nonempty `rows` array.
The bench revision identifies the measured reference and its validation. Pin the exporter
checkout independently when recording the command.

The default collection is `regression`. For a baseline-free roster use
`python3 -m fsla_bench.measure.forward --manifest --collection paper` or select `pilot` for
the reduced long-prompt experiment. Set the matching top-level `collection` in the selection
and omit `baseline` throughout, including from row revisions. The report binds all declared
owners to their respective revisions, including failed peers, and rejects an incomplete roster.
The timing target identifies the protocol. Both prospective collections use `paper_memory`
for an explicitly selected matching memory pass. Keep the collections separate until short,
central and long controls establish comparable medians, order effects and process spread.
Gain sweeps are candidate-only controls outside the pair manifest.

* Give each point a distinct `key`. Copy `group`, `left` and `right` from one manifest entry.
  The last two are member owner labels. Optional `section` and `column` fields travel with the row.
* Select the timing `run`, optional `memory_run` and a `records` array of evidence selectors as
  described in the [session specification](../specs/measure/sessions.md#forward-comparisons).
  Include one selector per validated owner. The results commit applies to every input.
* A measured point can select a different set of code revisions by including a `revisions`
  object containing full lowercase commit hashes for exactly the code roles above.
  That set applies to the entire comparison, including both members, the memory run and the
  numerical evidence. The table includes the object only on rows where the selection supplied
  it. All other rows use the top-level pins. Choose the run explicitly in either case.
* For an unmeasured point, replace the run and evidence fields with a nonempty `reason`.
  A roster consisting entirely of such gaps may use null pins and omit `--results`.
  Repeated keys, repeated pairs, unknown requests, mismatched revisions and conflicting joins
  fail the export. A missing or malformed selected record is an error. The reader never picks a
  replacement run.

### Table

The `forward-table/v1` object carries the selection pins, the SHA-256 of the exact selection
bytes in `selection_sha256` and one row per key in sorted order. Each measured row keeps the
request, member and run IDs, bundle digests and environment hashes, validation bindings,
actual execution plans, support observations, clock, timing protocol and paired decision.
Read `gpu_ms` and `gpu_iqr_ms` on a side with status `ok`. The `calls` array gives accepted counts
by process and `throttled` counts discarded calls. The `product_support` means pool each
per-head product by its number of samples, separately for writes and for each read term.
They describe active slots. They cannot identify visited tiles. A failed peer leaves its partner's observations visible. A null `ratio` means the
pair cannot support a ratio. Leave a gap there. For resolved pairs `ratio` is the median of
the within-round ratios, left over right. A value below one means lower observed latency
on the left. For speedup, reverse each round before taking the median.

The `paper-forward/v1` policy keeps the recorded exit, per-member `settled`, `prior_status`
and stopping target. An otherwise valid timeout with at least eight observed rounds,
both processes, ten accepted calls and either 500 ms of GPU time or 1,100 calls can supply
a latency even when adaptive sampling missed its target. Label such members and their
comparisons “sampling limit reached” wherever shown. The 0.5% relative SD target and
stability check still determine convergence. The engineering verdict is independent.

Read `ratio_range` as the observed round range. `order_strata` splits matched repetitions
by relative launch order. If `direction_sensitive` is true, report the median descriptively
and avoid naming a winner. Each member's `order` follows `order_fields`, with the preceding
accepted member ID across all arms. Differences after FSLA or FA4 are associations.
A missing validation, invalid sample, failed warmup or blocker cannot supply a latency.

`peak_allocated_bytes` is the maximum warmed eager PyTorch allocation from the separately selected
memory run. Capture and replay diagnostics remain under `memory`. A failed timed call can still
supply its execution plan. When the independent memory pass matches that plan and succeeds,
read the peak and `state_bytes` even if the timing failed. A setup refusal without a plan
cannot establish this match. Read `reason` for a summary and `error` for the timing failure.
A successful timing also supplies `state_bytes` without a memory run. The count uses physical
retained storage in the inventory, excluding reset snapshots.
