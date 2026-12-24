---
id: arms/fsla-arms
spec: A wiring is one routing level per entry and a cell is a wiring at a state count, built one way and read back off the layer.
applies-to:
  - "fsla_bench/models/fsla.py"
---
## What

A **wiring** is one routing level per entry, outermost first, each a write activation and a read entry of fsla's own
objects (`fsla.softmax()`, `fsla.entmax(alpha)`, or `fsla.tied()` where the read is the write side's routing on that
level). A **cell** is a wiring at a state count N per head: every level's width (the uniform factorization b**D = N
unless widths are given) and the route projection's `bias`, declared as one `fsla.Routing` with one write term and one read term (`fsla.RoutingTerm`, each with fsla's default
gain: on, since every wiring's activations are scale-free), the routing fsla's v1 layer takes (`fsla.FSLA(routing, hidden_size=, num_heads=, d_v=, layer_idx=)`). The canonical MQAR
slate is `fsla-arm1-densread-sparsewrite`, `fsla-arm3-levelsplit` and the one-level control `fsla-d1-dense`; the
variants are `fsla-arm3-levelsplit-a2w`, `fsla-d1-dense-tied` and `fsla-hybrid-tiedtop`.

Use `mixer_config` for Zoology and `layer` for a bare FLA layer. Both pass the routing as JSON in
FSLA's constructor arguments, decoded by `fla.layers.fsla.decode`. A cell that FSLA refuses gets an
`ok: false` row with FSLA's own error.

The benchmark reads the head count, routing topology and logical value width from the built FLA layer.
For each slot in each write head, `state_floats` counts `d_v` content floats and one mass float.
The Zoology mixer reports their sum through `state_size()` for any sequence length.
This logical capacity excludes storage padding.

## Why

Matching cells by logical content gives each model the same capacity even when their storage layouts differ.
