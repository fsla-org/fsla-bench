---
id: platform/dependencies
spec: fsla-bench is a library consumer: its native layer comes from a declared candidate bundle.
applies-to:
  - "MODULE.bazel"
  - "fsla_bench/train/model.py"
  - "fsla_bench/layers.py"
  - "fsla_bench/results.py"
---
## What

FSLA's benchmarks run as Bazel targets. The training graph fits a model once and uses its retained
checkpoint for validation, held-out evaluation and independent layer timing. The measurement suite
also compares synthetic workloads across builds. Each observation has an explicit record in the
fsla-devtools store.

Standalone FSLA owns its layer and routing serialization. The FLA adapter and the training
workers consume that interface. The device controls use FA4 CuTe and normalized FLA from
the bench environment. The softmax reference runs only on the CPU smoke fixture.
Zoology supplies the fixed generator, the causal local convolution
and the pre-normalized transformer blocks. The trainer owns the BF16 boundary and optimizer.
Benchmark code, the synthetic measurement suite and the learned workload reader share the
pinned environment, device routing and results store supplied by fsla-devtools.

## Why

The model controls need the same data and backbone code. Resolving both through the bench environment
keeps their training dependencies independent of the FSLA candidate. For synthetic comparisons,
the candidate and baseline each retain the lock of the revision being measured.
