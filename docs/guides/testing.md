# Tests and the gate

Tests run per package, each test FILE a target of its package's `tests/` subfolder (`fsla_bench/<package>/tests/BUILD.bazel`: `bazel test //fsla_bench/mqar/tests:test_chunk`) over the files it
reads, on the candidate fsla bundle's tree where it imports fsla (a file that does not, `test_mqar_determinism`, `test_attention` and `test_groups`, builds no bundle; the measurement tests, `test_attention` and `test_groups`,
name the modules they import and the others the package); the tests that cross packages (`test_sessions`, over `//measure`: it builds the gate groups' session programs, so both fsla
bundles) are the top-level `tests/`'s. A run
selects an area by its package and a device test by its tag (fsla-devtools' docs/guides/gate.md#the-tags: `gpu`, which its `needs` give it, as a cell's chunk
is routed); no target groups tests (`//:checks.aggregates`):

```bash
bazel test //fsla_bench/models/tests/... --repo_env=FSLA_CANDIDATE=<fsla checkout>                         # the model wrappers, with no device visible
bazel test //fsla_bench/mqar/tests/... --test_tag_filters=-gpu,-lint --repo_env=FSLA_CANDIDATE=<fsla checkout>   # the MQAR grid, chain and analysis, no device visible
bazel test --gpu_work //... --build_tests_only --test_tag_filters=gpu --repo_env=FSLA_CANDIDATE=<fsla checkout>   # training on the CUDA op and the smoke: need sm_100a
bazel test //... --build_tests_only --test_tag_filters=commit   # what the commit hook runs
```

`//fsla_bench/mqar/tests:test_mqar_grid_kernel` and `:test_mqar_smoke` (every wiring's mixer built on the device, one forward pass each) declare sm_100a, the architecture
fsla builds its kernels for, so each runs on the first platform that has it (a rented B200, held by its platform) and a machine that serves none refuses it by name;
`--test_filter` selects tests within a file.

The commit hook (`.githooks/pre-commit`, fsla-devtools' `bazel/bazel --pre-commit`) runs the content tripwire over the staged diff and then the
checks tagged `commit` -- the Bazel release, the stub, the declarations, the rules, the Starlark layout and the aggregates -- and refuses the commit
where either fails, naming each failing check and the command that reruns it.

The gate is `bazel test --config=gate //...` (the config fsla-devtools ships in `bazel/gate.bazelrc`, which its front door reads; this
repository's own need, the candidate, is named on the command: `--repo_env=FSLA_CANDIDATE=<fsla checkout>`), the whole graph less what needs a device, which
holds: ruff with fsla's rule set and its E30x spacing family over `fsla_bench` and `tests`,
the records' readers on a temporary store and the manifests' chunk plan (`fsla_bench.tests.test_records`), every manifest
held to its spec (`//mqar:manifest.<config>.committed`, the manifest a build output of the spec's expansion, with `//:mqar_cells_test` for the missing and stray ones), every comparison session the gate builds at two fresh processes per configuration and every
session's and memory pass's label one the store takes (`//tests/measure:test_sessions`, `tests.measure.test_sessions` over `//measure:sessions`'s
manifests and `//measure:session_labels`), the declaration check, and the doc
references (`//:checks.docrefs`,
fsla-devtools' `fsla_devtools.docrefs`: every citation these docs make of the tree pinned in the lock beside each doc (`<doc>.refs`) and
read against its target), on the bench environment, and the hermetic check (`//:checks.hermetic`, fsla-devtools'
`hermetic_test`: no machine path or machine tool in any action of the gate's checks, the runs, the CPU test tiers, the bench's bundle or the
gate's sessions, beyond fsla-devtools' allowlist, and every action on the router's workers, as `.bazelrc` says), and the
Starlark layout lint (`//:checks.starlark_layout`). CI runs this gate on each push to master (`.github/workflows/gate.yml`,
with the head of fsla's master as the candidate: the module pins no fsla). The push hook (`.githooks/pre-push`) runs the content tripwire alone; the commit hook (above) runs it and the `commit` checks.

Bazel is the pinned bazelisk (`python3 bazel/bazel --bootstrap`, fsla-devtools' bootstrap, links it), and it runs through this
checkout's front door (`bazel/bazel`, fsla-devtools' stub byte for byte, which `//:checks.stub` holds), which runs fsla-devtools' from the commit `MODULE.bazel` pins
(checked out once under the build cache; the dev config's `workspace.devtools` the explicit override).
