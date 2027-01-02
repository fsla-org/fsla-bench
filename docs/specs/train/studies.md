---
id: train/studies
spec: One fit serves independent validation, held-out scoring and learned layer timing.
applies-to:
  - "train/**"
  - "fsla_bench/train/**"
  - "bazel/private/learning.bzl"
---
## What

Start with the CPU smoke fixture. It trains a two-block causal model, resumes an interrupted
fit, publishes to a temporary store, deletes the build products, imports by digest, selects a
checkpoint and scores two held-out lengths. It reproduces the report after removing the weights.

```bash
bazel test --nogpu_work //fsla_bench/train/tests:test_learning
bazel build --nogpu_work //train:fit.cpu-reference-fd941f68b043e037.step8
bazel build --nogpu_work //train:report.smoke
```

The second command exercises the private chunk chain without storing. The third reads only pinned
observations and reports missing evidence until runs have been pinned. The study definitions live
in `fsla_bench/train/studies.py`. The shared groups extension expands them on the pinned host Python.
List exact labels with `bazel query '//train:all'`. Only a concrete measurement label stores evidence.
A GPU run requires explicit device enablement and a candidate checkout for FSLA.

## Reference MQAR

The reference study follows the [original Zoology sweep](https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/experiments/mqar_example_configs/original_mqar_configs.py)
as resolved by the pinned Zoology fork. Use its width-128 setting with two heads and
64 value channels per head. Compare native FA4 and FSLA with four
levels of width 16 and one read term per head. All MQAR FSLA models alternate entmax with
alpha 2.0 and softmax. Writers use entmax at levels 1 and 3, readers at 2 and 4.
All other levels use softmax. Reference FSLA initializes read and write projections independently using the native defaults.
Synthetic timing gain settings have no effect on these fits. The device fixture
exercises the capacity model's native one-term projections.

Train on the following segments in order. Never shuffle, pack lengths together or drop a
partial batch. Both inputs and query targets come from the pinned single-pass generator
with random filler, power 0.01 and vocabulary 8,192.

| Tokens | Pairs | Training examples |
| ---: | ---: | ---: |
| 64 | 4 | 100,000 |
| 128 | 8 | 20,000 |
| 256 | 16 | 20,000 |
| 256 | 32 | 20,000 |
| 256 | 64 | 20,000 |

Batch 256 gives 707 updates per epoch. Train for at most 32 epochs. AdamW uses weight
decay 0.1, PyTorch's default betas and epsilon, and no clipping. Sweep initial rates
0.001 and 0.0031622776601683794, the two lowest Zoology rates. After each epoch evaluate
on validation and stop at the first mean per-example accuracy strictly above 0.99.
Otherwise advance CosineAnnealingLR once per epoch with a 32-epoch horizon and zero
minimum. The stopping checkpoint is final. The final receipt records the actual step,
learning rates and validation history. The 12 fits yield six selected checkpoints and
42 held-out cases.

Validation and held-out scoring each use 1,000 examples in batches of 32 for every
(tokens, pairs) condition below. Each segment ends with eight examples.

| Tokens | Pairs |
| ---: | ---: |
| 64 | 4, 8, 16 |
| 128 | 32 |
| 256 | 64 |
| 512 | 128 |
| 1,024 | 256 |

### Differences from Zoology

- Data seed 123 drives the same ordered segment seed draws. The pinned fork uses
  local deterministic generation including filler. Exact examples can differ from
  upstream. The upstream test segments serve as validation because the trainer
  evaluates them for stopping. A second independent draw supplies held-out scores.
  Only validation ranks rates. The model seed grid expands 123 with 124 and 125.
- The shared Zoology LanguageModel initializes the width-three BaseConv, two
  pre-normalized blocks, zero positional embeddings, identity state mixers and
  tied token embedding and readout (normal standard deviation 0.02). Embedding dropout
  is 0.1, residual dropout and stochastic depth are zero. The second mixer is installed
  after backbone initialization to preserve its native weights. The comparison uses
  native bias and dropout settings. In particular FA4 does not reproduce the original
  MHA's attention dropout of 0.1 or its projection biases.
- Native mixers use BF16 with FP32 master parameters, residuals and loss.
  Project only labeled positions at the tied vocabulary head. This yields the same
  cross-entropy and gradients as ignoring all other positions. The study stores
  checkpoints and counts locally through the declared graph instead of logging
  individual predictions to a training service.

## Layer ownership

The CPU fixture runs a small causal softmax reference. Only the smoke study selects it.
On device, the same trainable modules run inside the MQAR backbone and at the synthetic
layer boundaries. FSLA uses the candidate's `fsla.FSLA` and its `Routing.from_dict()`.
The stored declaration must equal `Routing.to_dict()` including all resolved gains.
The standard-library graph generator declares the values. The candidate owns their validation.

`fsla_bench/layers.py` supplies packed causal FA4 through CuTe. Each workload supplies the initial weights. A fit owns its optimizer, a
synthetic run supplies named random draws and a learned run loads the selected weights.
Learned timing reuses the full layer on the captured BF16 hidden states. It excludes
the surrounding residual path, token readout and optimizer. FA4 uses the
synthetic FP64 equations on labeled rows. Record the implementation, plan, checkpoint
digest and producing code in the routing observation and check them before reporting costs.

## Collection

1. Build the chosen fit labels, for example `//train:fit.cpu-reference-fd941f68b043e037`. The final step
   exports portable weights. Earlier outputs include private optimizer, FP32 master, update
   cursor, RNG and cosine scheduler state. All chunks stop at update boundaries. A resumed chunk must change at least
   one mixer parameter from the restored checkpoint. A cache hit has the same attempt ID.
2. Pin the results archive in MODULE.bazel with the training_data tag. In train/pins.json add each
   selected label without the package prefix under records with a run field naming the exact receipt
   run. An envelope with no output also takes an error flag set to true. A successful fit
   points to the public GitHub Release asset in fsla-org/fsla-results. Its output pins the
   URL, byte count and SHA-256. The record includes the GitHub asset ID. Bazel downloads
   the needed weights by digest. A missing or mismatched file blocks that input.
3. Build the corresponding validate targets. Pin those receipts and build `//train:select.smoke`.
   The selector compares query accuracy averaged equally across validation conditions and seeds.
   A tie goes to the lower rate. A missing or failed attempt leaves its configuration incomplete.
4. With that validation set frozen, build the evaluate and routing labels for each selected
   configuration, seed and test condition. Every test length uses the identical checkpoint.
   The standard generator labels only designated queries. The source is the corresponding value
   in the key/value prefix. Compare the prediction at each designated label directly
   with its target. Verify the input and target ranges, shape, query placement and
   exact count per example. Report overall correct and total counts under `counts.all`
   and the mean and population standard deviation across seeds under `scores.all`.
   The observation window identifies the native plan. It does not partition accuracy.
5. Pin the held-out observations. For a device case, learned_session and learned_memory take the
   same routing observation. The isolated layer includes output projection. The observation
   pins the exact hidden input, mixer parameters, designated rows and execution plan.
   Screen the backbone and isolated layer independently on labeled rows against the same FP64
   equations. Require finite output everywhere. Record both output hashes, the number of differing
   elements and the maximum difference because parallel reductions can vary in order.
   Reconstruction verifies those operands and repeats the numerical screen. The timing and memory
   workers validate the isolated layer against the reconstructed FP64 values during setup. The reference
   lives only in the disposable Bazel operand and setup, outside the measured call.
   Structural support in FP64 and encoded routing support are separate diagnostics. Neither counts
   GPU instructions. These labels measure the actual small model.
6. Pin cost sessions and rebuild the report. Report outputs preserve each seed, query counts, mean
   and population standard deviation. An empty slice has no accuracy. A cost comparison requires
   matching workload, validation, machine and implementation evidence. No quality threshold or
   speedup claim follows automatically from a fit.

## Publishing and retrieving weights

The final fit label is a publication request. Name it directly with the full Bazel label.
Use a private step suffix for a trial. The sandbox checks the sample, and the host
publishes the weights using the authenticated GitHub CLI. The first upload creates
the checkpoints-v1 release. Asset names use the digest plus .pt. The host downloads
and verifies the uploaded asset before storing and landing the record. A retry reuses
a matching asset. A conflict or failed verification stops publication. Rotate to a new
release before reaching 1,000 assets. Each file must be smaller than 2 GiB.

Readers need no GitHub credentials for public checkpoints. The graph resolves the
pinned fit for validation and uses the report's validation-only selector to declare
the winning checkpoint dependency for each test seed. Each weight download has its
own Bazel repository so reports can read the metadata independently. The local
repository cache and output base can be discarded. Rebuild against the pinned
results snapshot to retrieve the weights again.

## Replaying a learned workload

The permanent result contains the checkpoint reference, selected split, tensor digests,
plan, routing support and numerical validation. Only completed fits publish tensor files.
A report can be rebuilt from the records alone.

For FSLA, `support.structural_fp64` and `support.encoded` retain per-level
factor counts. The candidate bundle supplies the synthetic counter in
`measure.forward_facts.Support`. For each token and head it multiplies counts of
nonzero stored U8 digits across levels, separately for the write and each read
term. This includes empty rows and excludes padding. It merges integer histograms
across segments and batches. Each `support.products` row contains the head, side,
read term (null for writes), level `product`, sample count, mean and nearest-rank
p50, p90 and p99. These are slot counts. They do not measure executed instructions.

The CPU report validates sample coverage and quantiles, then computes
`routing.product_support` with the synthetic report's sample-weighted head
pooling. Each read term remains separate. Quantiles remain per head.

Timing and memory share a single cacheable Bazel operand action for the case. After
the host verifies selection and validation, it imports the selected weights by digest.
A cache miss runs the backbone in evaluation mode on the first held-out batch. The
action checks the staged data and FSLA candidate against the original observation,
then verifies the hidden input, mixer state, labeled rows and plan. It recomputes the
FP64 oracle and checks both layer calls independently. It caches the hidden input,
mixer state, identity and FP64 values with a checksum for that cache entry. The
action never refits the model or publishes new evidence. Each measurement worker
checks the cached bytes and plan, then screens one untimed call against the cached
FP64 values. Floating-point output digests are diagnostic only.

A cache miss requires an accelerator action with a 360-second timeout. Schedule a
case's timing and memory together to maximize reuse. The cached operands are subject
to normal build cache eviction. The stored checkpoint and split declaration must still
be available for a later rebuild.

## Named evaluation conditions and extensions

Declare each test in the study's test mapping using a distinct name and a Split with
role test, an independent seed, example count, batch, length, number of pairs and the
training vocabulary. Names accept letters, digits, hyphens and underscores. Invalid
geometry, seed overlap and vocabulary changes are rejected. Additional test conditions
share the same validation decision and checkpoint. The graph creates evaluate, routing,
learned_session and learned_memory labels for every device configuration, seed and
condition. The report reads each condition separately.

## Capacity MQAR

Hold width at 128 with two heads, 64 value channels and a vocabulary of 65,536. The
three alternating FSLA
models have four levels of width 4, 8 or 16 and one read term per head.

Read and write projections, including the gain projections, use the independent
native initialization. Both gain biases start at zero. Sparsemax and softmax
alternate from the first update.

| Split | Lengths | Pairs at each length | Examples per condition |
| --- | --- | --- | ---: |
| Train | 8,192 | 32, 128, 512, 1,024 | 2,048 |
| Validation | 8,192 | 32, 128, 512, 1,024 | 500 |
| Held out | 4,096, 8,192, 16,384, 32,768 | 32, 128, 512, 1,024 | 500 |
| Held out, high load | 32,768 | 2,048, 4,096, 8,192 | 500 |

Report the three high-load conditions separately as generalization beyond the
training loads. Their independent test draws use seeds 6000, 6001 and 6002.
They never enter validation, stopping or checkpoint selection.

Each epoch supplies 8,192 fresh sequences in the same order of loads. All three
widths and all model seeds share each draw. For zero-based epoch e the generator
adds e times `train.epoch_seed_stride` to each segment seed. Capacity uses stride
100,000 with seeds 3000 through 3003 at epoch zero. This yields 64 independent
training splits over 16 epochs. Model RNG never supplies a data seed. The stride is
part of the fit identity. The reference uses its fixed Zoology segments every epoch.
Validation and test draws stay fixed for both studies.

Use the reference optimizer and stopping rule with one initial rate of
0.001 and a 16-epoch cosine horizon. Seeds 123, 124 and 125 give nine fits. Validation
checks every seed at that rate. All 19 held-out conditions reuse each of the nine
checkpoints, yielding 144 cases at the training loads and 27 high-load cases.


Set CAPACITY_BATCH to 8 or 16 in the study declarations. The default of 8 gives 1,024
updates per epoch. A batch of 16 gives 512. CAPACITY_EXAMPLES controls the validation
and held-out counts per condition. Changing validation changes the stopping inputs and
therefore the fit identity. Adding an independent test leaves the fit and selection intact.
The eight-update CPU smoke fixture and four-update accelerator fixture use separate
budgets and omit early stopping. Neither is scientific evidence.

## Staging, timeouts and first runs

Each declared split has one content-addressed host generation target. The generator
draws the entire segment in its original order. Each stored example contains the token sequence and
one position and target per designated query. All three use unsigned 16-bit integers
through vocabulary size 65,536 and signed 32-bit integers above it. Positions fit
because sequence length is strictly less than vocabulary size. The worker verifies
ordered unique query positions and valid targets, restores ignored labels once and
memory maps the token plane. Only batches move to the accelerator. Bazel stages just the distinct draws required by a
chunk and its validation inputs. At resume the worker restores the absolute update
and model RNG, checks any repeated file against its saved digest and extends the
dataset inventory with the newly staged draws. No fit consumes its held-out cases.

The largest staged split occupies 49.15 MB before file headers. At the default
settings, training and validation together need about 66 MB per reference action
and 332 MB per two-epoch capacity action on a cold worker. All scientific data
occupies about 2.86 GB. These payload sizes exclude interpreter inputs, checkpoint
transfers, container metadata and cache replication.

A resumed action also reads its previous optimizer checkpoint. The snapshot shares
storage between each FP32 parameter and its identical master, retaining independent
FP32 masters for lower-precision parameters. This saves 32 MiB for the capacity
embedding alone. Restore checks the parameter and master values before continuing.
The host resolves each output to a continuation or final weights. Allow for transfer
of both checkpoints when the host cache is cold.

The 12 reference and nine capacity fits select 15 checkpoints across the two studies.
At two epochs per chunk, the schedules require at most 192 reference and 72
capacity chunks. Count the 120 validation observations separately. Each of the 213
held-out cases has a score. Routing, learned timing and memory are separate targets.
The paper requests those three diagnostics only at 8,192 tokens and 1,024 pairs
for 16⁴ capacity, once for each seed.
The CPU and device fixtures are excluded. Each reference fit can retain up to 15
intermediate optimizer checkpoints and each capacity fit up to seven. Account for
cache eviction and measure checkpoint size and chunk time before pricing a campaign.

Use the fit macro's chunk_epochs setting to choose how many epochs to attempt under
the 360-second timeout. The default is two. Time the first chunk of each method on
the intended device before expanding collection. Shorten the chunks if necessary.
The grouping is outside the scientific identity. Changing the action graph may cause
a cache miss. An interruption can lose the unfinished chunk. Validation, stopping and
scheduler steps still happen every epoch. Only a predecessor with resume state causes
Bazel to emit a continuation training action. Later host steps carry a completed result
through without scheduling another accelerator action.

For a first run use a private prefix of a real fit. The following targets select seed
123 and initial rate 0.001 with the default batch and chunk sizes.

| Study | Method | First prefix |
| --- | --- | --- |
| Reference | FA4 | `//train:fit.fa4-w128-52fba04b9ab8d9b1.step1414` |
| Reference | FSLA 16⁴ G1 | `//train:fit.fsla-w128-53f654801cc9e3bc.step1414` |
| Capacity | FSLA 4⁴ G1 | `//train:fit.alt-4-g1-39419fcae4de9a61.step2048` |
| Capacity | FSLA 8⁴ G1 | `//train:fit.alt-8-g1-b0ea045b678ae843.step2048` |
| Capacity | FSLA 16⁴ G1 | `//train:fit.alt-16-g1-be5db3cf1f171d58.step2048` |

Build the next prefix of the same fit to continue. For example,
`//train:fit.alt-16-g1-be5db3cf1f171d58.step4096` depends on the completed step 2,048
prefix. The full fit label without the step suffix stores the final result. For this
fit the 1,024-pair validation label is `//train:validate.alt-16-g1-be5db3cf1f171d58.kv1024`.
After selection the 32,768-token held-out labels end in
`capacity.alt-16-g1.123.t32768-kv1024`.

## Grouped checkpoint scoring

Validation loads each final checkpoint once and scores all its validation conditions in
one action. Held-out scoring uses one action per selected reference checkpoint and one
per selected capacity checkpoint and token length. Selection takes only pinned fit
and validation records. The held-out actions depend on that selection.

Every condition keeps its public label, declared split, dataset digest, counts and
independent stored sample ID. The shared worker reads one split at a time and uses
the same query scoring code. A nonfinite or unsupported score is recorded for that
condition and scoring continues. An invalid input, broken runtime or timeout fails the
action, so no outputs from that attempt are published. Existing pinned scores continue
to work with the report.

The 120 scientific validation scores use 21 accelerator actions. The 213 held-out
scores use 42. These actions retain the 360-second timeout. Under the paper workload,
a group holds at most seven splits. The largest capacity group stages about 438 MiB
of split data plus the checkpoint and common worker inputs. Check cold transfer and
execution time on the intended provider before starting a sweep. Grouping applies to
accuracy only. Routing diagnostics, learned timing and peak memory remain separate.

## Why

The training seed, model, training data and update recipe identify a fit. Selecting a learning
rate requires complete validation evidence. A new test length, cost observation or comparison
reads the chosen weights without changing the fit. Keeping test data outside the selection
allows the same decision to be checked on new workloads.
