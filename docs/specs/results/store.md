---
id: results/store
spec: Every result is stored through `fsla_devtools.results` at the label of the target that produced it, and nothing is written on a box.
applies-to:
  - "fsla_bench/results.py"
  - "measure/**"
  - "train/**"
guide: docs/guides/local-runs.md
---
## What

Each session or training observation reaches the local store through an explicit target.
The measurement suite stores one session at its label. The [training graph](../train/studies.md)
stores each fit, validation, test and learned workload independently. A receipt identifies an
immutable attempt. The local artifact store holds weights and operands outside the Git checkout.
An offline reader resolves only the requested runs at the pinned results revision.

## Why

An exact run ID preserves the outcome of an attempted measurement, including a failure. Keeping
large blobs separate makes it possible to rebuild a table with just the small records. Replaying
the model additionally requires the bytes identified by the checkpoint digest.
