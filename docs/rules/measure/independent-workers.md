---
id: measure/independent-workers
rule: Each entry and cell runs in two fresh sequential workers. Report worker spread and flag uncertain direction.
applies-to:
  - "measure/**"
  - "fsla_bench/measure/**"
enforced-by: //tests/measure:test_sessions
guide: docs/guides/testing.md
---
Use `processes_per_member = 2`. Each process runs its own warmup, accepted-call minimum,
noise history and time budget. Reverse the roster for the second pass. A measurement needs
both worker medians. Different call counts must not change the weight of a worker.

## Good

Two successful workers with 88 and 132 accepted calls contribute one median each.

## Bad

A configuration uses a single pooled median across all 220 calls.
