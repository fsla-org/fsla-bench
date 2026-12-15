---
id: mqar/grids
spec: An experiment is a spec whose cells are a checked-in manifest, each cell a chain of chunk actions routed by the GPU its spec needs.
applies-to:
  - "fsla_bench/mqar/**"
  - "mqar/**"
---
## What

An experiment is a spec, `fsla_bench/mqar/experiments/<config>.yaml`, its single source of truth: the grid, the
hyperparameters, its tiers and its `graph:` block. Bazel declares a target a cell before it analyses anything, and a
spec's expansion builds zoology's configs over fsla's arms, which no repository rule can run, so each spec's cells are a
checked-in MANIFEST, `<config>.cells.json`, a build output of the spec's expansion (`//mqar:manifest.<config>`) that its committed file is held to (`//mqar:manifest.<config>.committed`, a gate test):

```bash
bazel run //mqar:manifest.canonical.committed_update --repo_env=FSLA_CANDIDATE=<fsla checkout>   # after a spec changes
bazel run //:mqar_cells -- write <config> --repo_env=FSLA_CANDIDATE=<fsla checkout>   # a new spec's first manifest
bazel run //:mqar_cells -- write seed_confirm --base canonical --seeds 2024,777       # the stored winners, at more seeds
```

A manifest names each cell (its run_id, the first tier holding it), its epochs E and its CHUNKS: a cell trains as a
chain of K actions, chunk k training its epochs from the state chunk k-1 wrote (the model, AdamW's and the schedule's
state, every RNG's) -- bit for bit the weights one run of E epochs trains (`fsla_bench/mqar/tests/test_chunk.py`) -- so a lost box
costs a chunk, not a cell. A chunk holds as many epochs as fill the spec's `graph.chunk_minutes` (45 by default: the
training chain's rule, 30 to 60 minutes so a restart costs 1-2 %) at the epoch's expected seconds (`graph.epoch_seconds`,
else the step model's: 11.5 ms a step at L = 128, linear in L), unless `train.chunk_epochs` says;
and its timeout is twice that length, which the action states for the router. A tier the code cannot expand is
`refused` in the manifest, with the error, and declares no cell. A spec's `graph.archs` are the GPUs its cells run on
(`sm_100a`, the architecture fsla builds for, by default; the first names the unsuffixed targets, each other `<config>.<arch>`; `cpu` is Bazel's host
platform), and `graph.exclusive` gives its chunks the card to themselves.

For each grid (`mqar/grids.bzl`), every target manual:

| target | what it is |
|---|---|
| `//mqar:grid.<config>-<run_id>.c<k>` | chunk k, a device action (fsla-devtools' `device_routing`): its needs `[arch]` (and `gpu_exclusive` where the spec asks), its stated timeout, routed by Bazel to the first platform that serves them |
| `//mqar:grid.<config>-<run_id>` | the cell's row, from its last chunk, on the host platform |
| `//mqar:grid.<config>`, `//mqar:grid.<config>.<tier>` | `bazel build` trains what is not cached and stores every row through the store step (`results_store`, fsla-devtools' docs/specs/results/store.md) |
| `//mqar:grid.<config>.best` | each cell's last state, its `best.pt` the best-by-validation model |

```bash
bazel build --gpu_work //mqar:grid.canonical --repo_env=FSLA_CANDIDATE=<fsla checkout>             # the grid: train what is missing, store
bazel build --gpu_work //mqar:grid.graph_grid.decoupling --repo_env=FSLA_CANDIDATE=<fsla checkout> # one tier
bazel build //mqar:grid.chain_smoke --repo_env=FSLA_CANDIDATE=<fsla checkout>           # the graph's path end to end, on the CPU
bazel build --gpu_work //mqar:grid.canonical.best --repo_env=FSLA_CANDIDATE=<fsla checkout>        # the best checkpoints
bazel run //:bench_python -- -m fsla_bench.mqar.analysis.graph --config graph_grid
```

A cell is done when its row's action is cached for its inputs -- the spec, the bench's package, the candidate's tree,
the platform -- so a new fsla commit trains the grid again and an unchanged one trains nothing. A cell fsla refuses (a
pass it lacks, an arm it no longer spells) is an `ok: false` row, cached and stored like any; a fault (the device lost,
out of memory, the chunk's own timeout) fails its action, so the same command trains it again. A chunk's card is held by its platform, and its architecture is `sm_100a`, fsla's alone; fsla has no Blackwell kernel yet, so a cell's chunk fails when it loads the op, as `test_mqar_grid_kernel` does. Which provider
serves a platform is the machine config's (fsla-devtools' router); with none up, a GPU grid is refused by name.

| Spec | Measures |
|---|---|
| `canonical`, `law_grid`, `graph_grid`, `presence_grid`, `cue_consistency`, `ood_recall`, `separation`, `dmodel64`, `router_bias` | recall accuracy at matched realized state: FSLA's wirings against zoology's baselines across N, L, learning rates and seeds |
| `chain_smoke` | the graph's chain, the row and the store on the CPU: plumbing, never a result |

## Why

No why is stated beyond the what.
