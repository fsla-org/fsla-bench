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
attention reference in a session per group. Each entry and cell receives two sequential
workers. Each memory pass remains a separate measurement. Each session is a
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
registered pairs. Use `--members reference` or `--members candidate` to list one timing
and memory target per distinct configuration, or `--members all` for both lists. Each
entry includes the groups that can reuse it. The reference list schedules no FSLA device
calls. These commands only list labels.

### Selection

A `forward-selection/v2` JSON object has a `schema` field with that value, `results_commit`,
`candidate`, `baseline` and `bench` (the four full commits), and a nonempty `rows` array.
The bench revision identifies the measured reference and its validation. Pin the exporter
checkout independently when recording the command.

The default collection is `regression`. For a baseline-free roster use
`python3 -m fsla_bench.measure.forward --manifest --collection paper` or select `pilot` for
the reduced long-prompt experiment. Set the matching top-level `collection` in the selection
and omit `baseline` throughout, including from row revisions. The report checks each
declared roster and binds selected members to their respective revisions.
The timing records must declare `independent/v1` in both the output and the stored semantics.
Both collections use `paper_memory` for an explicitly selected matching memory pass.
The paper manifest includes candidate-only gain sweeps. Each sweep compares gains 1, 4, 8
and 16 to gain 4. Select a single validation owner for the gain 4 self-comparison.

* Give each point a distinct `key`. Copy `group`, `left` and `right` from one manifest entry.
  The last two are member owner labels. Optional `section` and `column` fields travel with the row.
* Supply `sources` for independent collection and a `records` array of evidence selectors as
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

Each of `sources.left` and `sources.right` names a timing `run` and optionally a
`memory_run`. By default the exporter reads the single-member targets listed above.
To reuse a member collected in a group, also specify that side's exact `target` and, if
needed, `memory_target`. The following fragment selects an independently collected
candidate and an earlier reference that shared a session with a different candidate.

```json
{
  "sources": {
    "left": {"run": "20261230T120000Z-candidate", "memory_run": "20261230T121000Z-memory"},
    "right": {"run": "20261229T120000Z-reference", "target": "//measure:paper_session.prefill-stateless-layer-h2048-t65536"}
  }
}
```

Replace a missing side with `{"reason": "candidate unavailable"}` and omit its evidence.
The other member keeps its observations. The compact row form with `run` and optional
`memory_run` still selects both sides from the original group. In that form all
declared owners must match their pins.

### Table

The `forward-table/v2` object carries the selection pins, the SHA-256 of the exact selection
bytes in `selection_sha256` and one row per key in sorted order. Each measured row keeps the
request, member and run IDs, bundle digests and environment hashes, validation bindings,
actual execution plans, support observations and clocks. Rows selected by `sources` keep
each side's run IDs, targets, device, clock and sampling metadata in that member's
`source`. Shared row IDs are null. Use `forward-selection/v2` for
independent records. Require `paper-forward/v2` in the table. A configuration's `gpu_ms`
is the median of its two worker medians. Read each worker's calls, rounds, GPU time and
exit separately. The reported `ratio` divides left time by right time. The `speedup`
divides right time by left time. Never pair independent rounds. If either worker lacks
coverage or validation fails, retain the observations and leave the comparison blank.
Treat overlap, differences within process spread and sampling limits as uncertain.

FSLA uses production-prefilled state and FA4 uses drawn KV. Match prefix lengths, populated storage
and timed updates. Record both sources.

A worker needs at least eight rounds with accepted calls, ten accepted calls and either
500 ms of accepted GPU time or 1,100 calls. A worker that meets these minimums but times
out before convergence sets `sampling_limited`. Label the affected latency and comparison
“sampling limit reached”. Read `settled`, `low_variation` and `stable_only` per worker.
Keep diagnostic timings separate from comparison eligibility. Missing or failed validation precludes a
speedup. A stable noise estimate can exceed the low-variation threshold. Report both facts.

`peak_allocated_bytes` is the maximum warmed eager PyTorch allocation from the separately selected
memory run. Capture and replay diagnostics remain under `memory`. A failed timed call can still
supply its execution plan. When the independent memory pass matches that plan and succeeds,
read the peak and `state_bytes` even if the timing failed. For a setup refusal, check the separate memory run against the registered request. Read `reason` for a summary and `error` for the timing failure.
A successful timing also supplies `state_bytes` without a memory run. The count uses physical
retained storage in the inventory, excluding reset snapshots.

## Training measurements

List the exact labels and 78 comparisons with the [training matrix](../specs/measure/sessions.md#stateless-layer-training).

```bash
bazel run //fsla_bench/report:training -- --out /tmp/training-manifest.json
```

Select keys beginning with `fa4.` or `fla.` for a reference collection and `fsla.` for
a candidate collection. Run each distinct timing and memory label once. Build the
validation label in the repository it names. Pin the resulting records to a results
commit containing all selected runs.

```bash
bazel test --gpu_work //fsla_bench/measure/tests:test_training_device
bazel build --gpu_work //measure:training_session.fa4.step.qkv-L4096-dv64-h16
bazel build --gpu_work //measure:training_memory.fa4.step.qkv-L4096-dv64-h16
bazel build --gpu_work //fsla_bench/measure/tests:store_training.fa4.step.qkv-L4096-dv64-h16
```

Use a JSON selection with schema `training-selection/v1`, full commit IDs in
`results_commit`, `candidate` and `bench`, and a `members` object keyed by manifest ID.
Each member can supply individual `timing`, `memory` and `validation` run IDs and a
`reason` for missing observations. Unselected members appear as unmeasured. Export a
`training-table/v1` report with the following command.

```bash
bazel run //fsla_bench/report:training -- --selection /tmp/training-selection.json \
    --results /path/to/fsla-results --out /tmp/training-table.json
```

Read the step rows first. Each speedup is reference latency divided by candidate latency.
Use the worker spread and uncertainty flags when interpreting small changes. Keep the
reported allocation peaks separate from the layer's planning estimates.
