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
as resolved by the pinned Zoology fork. The attention factory sets the backbone widths to
32, 64 and 128 with two heads. Compare FSLA, FA4 and FLA within each width. FSLA uses
four levels of width 16 and four alternating read terms. Route gains use the native
initialization. Synthetic timing gain settings have no effect on these fits.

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
0.001, 0.0031622776601683794, 0.01 and 0.03162277660168379. After each epoch evaluate
on validation and stop at the first mean per-example accuracy strictly above 0.99.
Otherwise advance CosineAnnealingLR once per epoch with a 32-epoch horizon and zero
minimum. The stopping checkpoint is final. The remaining graph steps pass it through
without updates. One private action covers one epoch, so an interrupted fit can reuse
completed epochs. The final receipt records the actual step, learning rates and validation history.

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

`fsla_bench/layers.py` supplies packed causal FA4 through CuTe and normalized FLA
through `LinearAttention` with ELU+1 features, identity output normalization and four
projections. Each workload supplies the initial weights. A fit owns its optimizer, a
synthetic run supplies named random draws and a learned run loads the selected weights.
Learned timing reuses the full layer on the captured BF16 hidden states. It excludes
the surrounding residual path, token readout and optimizer. FA4 and FLA share the
synthetic FP64 equations on labeled rows. Record the implementation, plan, checkpoint
digest and producing code with the operand and check them before reporting costs.

## Collection

1. Build the chosen fit labels, for example `//train:fit.cpu-reference-fd941f68b043e037`. The final step
   exports portable weights. Earlier outputs include private optimizer, FP32 master, sampler and
   RNG and cosine scheduler state. All chunks stop at update boundaries. A resumed chunk must change at least
   one mixer parameter from the restored checkpoint. A cache hit has the same attempt ID.
2. Pin the results archive in MODULE.bazel with the training_data tag. In train/pins.json add each
   selected label without the package prefix under records with a run field naming the exact receipt
   run. An envelope with no output also takes an error flag set to true. The checkout's sibling
   directory with suffix .artifacts holds the blobs under sha256 followed by the digest. On a new
   host provision those same verified blobs at that store. A missing blob fails the import.
3. Build the corresponding validate targets. Pin those receipts and build `//train:select.smoke`.
   The selector compares query accuracy averaged equally across validation conditions and seeds.
   A tie goes to the lower rate. A missing or failed attempt leaves its configuration incomplete.
4. With that validation set frozen, build the evaluate and routing labels for each selected
   configuration, seed and test condition. Every test length uses the identical checkpoint.
   The standard generator labels only designated queries. The source is the corresponding value
   in the key/value prefix. Joint counts separate same-window from cross-window queries.
5. Pin the held-out observations. For a device case, learned_session and learned_memory take the
   same routing observation. The isolated layer includes output projection. Its input and expected
   output are the tensors seen inside the original model. The numerical screen covers labeled rows.
   Structural support in FP64 and encoded routing support are separate diagnostics. Neither counts
   GPU instructions. These labels measure the actual small model.
6. Pin cost sessions and rebuild the report. Report outputs preserve each seed, query counts, mean
   and population standard deviation. An empty slice has no accuracy. A cost comparison requires
   matching workload, validation, machine and implementation evidence. No quality threshold or
   speedup claim follows automatically from a fit.

## Named evaluation conditions and extensions

Declare each test in the study's test mapping using a distinct name and a Split with
role test, an independent seed, example count, batch, length, number of pairs and the
training vocabulary. Names accept letters, digits, hyphens and underscores. Invalid
geometry, seed overlap and vocabulary changes are rejected. Additional test conditions
share the same validation decision and checkpoint. The graph creates evaluate, routing,
learned_session and learned_memory labels for every device configuration, seed and
condition. The report reads each condition separately.

For example, the reference width-128 FSLA run at seed 123 and rate 0.001 has first
epoch target `//train:fit.fsla-w128-861d627648980e2a.step707`. Its validation label for
128 pairs is `//train:validate.fsla-w128-861d627648980e2a.kv128`. Following selection,
the corresponding held-out labels end in `reference.fsla-w128.123.kv128`.

The eight-update CPU smoke fixture and four-update accelerator fixture explicitly use
small budgets and omit early stopping. Neither is reference evidence. The pilot and
capacity studies use the reference optimizer, rates, epoch limit, stopping and seed grid
with eight examples per segment, batch one, vocabulary 32,768 and 128 pairs. The train
and validation lengths are 8,192. Two independent held-out conditions use 8,192 and
16,384. Capacity adds routing variants. The three pilot configurations reuse their
fits in capacity. Report these workload extensions separately from reference MQAR.

## Why

The training seed, model, training data and update recipe identify a fit. Selecting a learning
rate requires complete validation evidence. A new test length, cost observation or comparison
reads the chosen weights without changing the fit. Keeping test data outside the selection
allows the same decision to be checked on new workloads.
