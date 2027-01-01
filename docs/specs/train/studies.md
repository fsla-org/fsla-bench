---
id: train/studies
spec: One fixed-budget fit serves independent validation, held-out scoring and learned layer timing.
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
bazel build --nogpu_work //train:fit.cpu-reference-93378f1f5a003555.step8
bazel build --nogpu_work //train:report.smoke
```

The second command exercises the private chunk chain without storing. The third reads only pinned
observations and reports missing evidence until runs have been pinned. The study definitions live
in `fsla_bench/train/studies.py`. The shared groups extension expands them on the pinned host Python.
List exact labels with `bazel query '//train:all'`. Only a concrete measurement label stores evidence.
A GPU run requires explicit device enablement and a candidate checkout for FSLA.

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

1. Build the chosen fit labels, for example `//train:fit.cpu-reference-93378f1f5a003555`. The final step
   exports portable weights. Earlier outputs include private optimizer, FP32 master, sampler and
   RNG state. All chunks stop at update boundaries. A resumed chunk must change at least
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

## Scope

The device smoke study runs four updates. The pilot trains with 128 associations at 8,192 tokens
and tests at both 8,192 and 16,384, using a 4,096-token window. The capacity study varies routing
at fixed model width, with two rates and three seeds. Its short budget is for infrastructure
qualification. Report training quality only after choosing and documenting a sufficient budget.

## Why

The training seed, model, training data and update recipe identify a fit. Selecting a learning
rate requires complete validation evidence. A new test length, cost observation or comparison
reads the chosen weights without changing the fit. Keeping test data outside the selection
allows the same decision to be checked on new workloads.
