# Local runs

The bench interpreter runs through `bazel run //:bench_python -- <args>`. Devtools composes it from the
pinned CPython interpreter, wheels in requirements.lock and source archives in MODULE.bazel.
It includes the FLA fork, Zoology, FA4 and FSLA's PyTorch build. A measured FSLA commit brings
its own dependency lock.

For the two-layer CPU smoke path and checkpoint replay, see the [training guide](../specs/train/studies.md).
FSLA training reads the candidate bundle. Native FA4 and FLA use the pinned bench environment.

Prepare the FSLA checkout once with its own dependency lock. The candidate pointer belongs to
this Bench checkout. Ordinary host commands reuse that pointer. Refresh it after changing FSLA.
Passing `--repo_env=FSLA_CANDIDATE=PATH` explicitly rebuilds the candidate before the command.
The [measurement suite](../specs/measure/sessions.md) measures each entry in two sequential
workers and measures memory in a separate pass.

```bash
bazel --bundle candidate "$FSLA_CANDIDATE"
bazel test //tests/measure:test_sessions
```

Every measurement is made on a rented card through the router, and no session runs on this machine's card.

## Export forward comparisons on the CPU

The selection and the resulting table belong with the document that uses them. From a pinned
fsla-bench checkout, give [the forward reader](../specs/measure/sessions.md#forward-comparisons)
a Git clone of fsla-results containing the selected objects. It reads the named commit even when
the checkout has moved. Prepare the candidate as above. Output
files are ordinary JSON.

```bash
bazel run --nogpu_work //fsla_bench/report:forward -- \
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
`candidate` and `bench` (the three full commits), and a nonempty `rows` array.
The bench revision identifies the measured reference and its validation. Pin the exporter
checkout independently when recording the command.

The default collection is `standard`. Use `--collection paper` for publication groups or
`--collection pilot` for the shorter long-prompt experiment. Set the matching top-level
`collection` in the selection. Each selected member must match the declared revision.
The timing records must declare `independent/v1` in both the output and the stored semantics.
Paper and pilot use `paper_memory` for an explicitly selected matching memory pass.
The paper manifest includes candidate-only gain sweeps. Each sweep compares gains 0.25, 0.5, 1, 2
and 4 to gain 2. Select a single validation owner for the gain 2 self-comparison.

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

Read `application_peak_allocated_bytes` for the application estimate. The exporter subtracts
`benchmark_only_bytes` from the raw eager peak. A populated FSLA state has a separate reset
snapshot that stays live across the calls. The state itself, KV cache, parameters, inputs,
outputs and workspace remain in the peak. A fresh call without a snapshot has equal peaks.
`memory_accounting` is `ok`, `unknown`, `inconsistent` or `unavailable`. Only `ok` supplies
an adjusted peak. Unknown accounting includes learned records without a storage inventory.
Training memory retains its raw `peak_bytes` and uses the same application field.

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
`reason` for missing observations. Unselected members appear as unmeasured.

By default the three observations must share one source revision and environment.
A reference timing repeated after a reviewed timer-only change can supply a
`timing_harness` object with the new `bench` commit and the SHA-256 hashes of
the original and new environment strings in `evidence_sha256` and `timing_sha256`.
Review the source diff before pinning those hashes. All three runs are required.
Only the timing worker, session and stopwatch files may differ. The exporter checks
the implementation digest, other dependencies, draw, device, workload, numerical
evidence and sampling protocol as usual. It retains each observation's own revision.

Export a
`training-table/v1` report with the following command.

```bash
bazel run //fsla_bench/report:training -- --selection /tmp/training-selection.json \
    --results /path/to/fsla-results --out /tmp/training-table.json
```

Read the step rows first. Each speedup is reference latency divided by candidate latency.
Use the worker spread and uncertainty flags when interpreting small changes. Keep the
reported allocation peaks separate from the layer's planning estimates.
