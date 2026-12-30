---
id: measure/card-clocks
rule: A comparison session runs at the card's own clocks and records them; a locked clock is for isolation work, never for a claim about real-world performance.
applies-to:
  - "measure/**"
  - "fsla_bench/measure/**"
enforced-by: review: whether a session claims a real-world number from a locked clock is a reading, not a pattern
---
Compare independent samples with each member's actual clocks recorded. Sessions can differ.
Require the same device model, compute capability and driver across runs. Keep both GPU
identities and run IDs. A locked measurement is only for attribution or isolation.

## Good

```
a session whose needs are `card_b200` and `gpu_exclusive`, no clock lock, the clocks it ran at in its record
```

## Bad

```
a session that locks the clock and reports its time as how the kernel performs
```
