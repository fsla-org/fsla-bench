# fsla-bench

FSLA's benchmarks run as Bazel targets. The training graph fits a model once and uses its retained
checkpoint for validation, held-out evaluation and independent layer timing. The measurement suite
also compares synthetic workloads across builds. Each observation has an explicit record in the
fsla-devtools store.

[Run a training experiment](docs/specs/train/studies.md)

The documents are in [docs/](docs/README.md): guides (how to do a thing), specs (what something is, and why) and rules (what every
change must do).

## Layout

```
fsla_bench/
  train/                MQAR studies, optimizer, checkpoints and held-out observations
  measure/              the measurement suite's groups and attention reference (docs/specs/measure/sessions.md)
train/                  independent fits, evaluations and offline reports
measure/                the measurement suite's targets: timing sessions and memory passes over FSLA and references
tests/measure/          the tests that cross packages (the comparison sessions over `measure/`); a package's own tests are its `tests/` subfolder's
```

## Publishing

This repository is developed in public, with its whole history. The
commit and push hooks run fsla-devtools' tripwire over what a change adds, under `.github/declarations.json`.
