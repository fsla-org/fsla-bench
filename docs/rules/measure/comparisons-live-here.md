---
id: measure/comparisons-live-here
rule: A comparison against another system (FlashAttention, SDPA) is an entry of this repository's measurement suite, on the same cells as fsla's.
applies-to:
  - "measure/**"
  - "fsla_bench/measure/**"
enforced-by: review: whether a baseline sits outside this repository is not visible in this repository's tree
---
fsla's own repository holds the kernel's own rows; the bench measures fsla against the baselines on the same central cells,
so fsla takes no dependency on another attention library. The attention reference is `fsla_bench/measure/attention.py`.

## Naming and pairing

Use `<scope>_<operation>_<state>` for a forward subject in every implementation. Use
`<operation>-<state>-<scope>-<geometry>` for its group. The scopes are `op` for ready operands,
`projected` for input projections through attention and `layer` for public forward through output projection.
Use `kernel_` for an isolated kernel and `prepared_` for an internal sequence. Record the implementation
separately. Pair like workloads only. Empty or synthetic state is a control and cannot stand in for a
populated prefix. Collect independent configurations and keep each timing and memory
source explicit. A group can schedule several configurations together. Their comparison
does not require a shared run. Diagnostics add a trace to a separate session.

## Good

```
`flash.<cell>`, an entry of the bench's own bundle, timed separately and joined by workload
```

## Bad

```
a FlashAttention row stored by fsla's own lab
```
