# Tests and the gate

Each package places one test target per test file under its tests directory. Run the
[training checks](../specs/train/studies.md) without a GPU using

```bash
bazel test --nogpu_work //fsla_bench/train/tests:test_learning
bazel test --config=gate //... --repo_env=FSLA_CANDIDATE=<fsla-checkout>
```

The second command runs the repository gate. Device tests declare their requirements and
use the gpu tag. The gate excludes those tests.

The commit hook (`.githooks/pre-commit`, fsla-devtools' `bazel/bazel --pre-commit`) runs the content tripwire over the staged diff and then the
checks tagged `commit` -- the Bazel release, the stub, the declarations, the rules, the Starlark layout and the aggregates -- and refuses the commit
where either fails, naming each failing check and the command that reruns it.

The gate is `bazel test --config=gate //...` (the config fsla-devtools ships in `bazel/gate.bazelrc`, which its front door reads; this
repository's own need, the candidate, is named on the command: `--repo_env=FSLA_CANDIDATE=<fsla checkout>`), the whole graph less what needs a device, which
holds: ruff with fsla's rule set and its E30x spacing family over `fsla_bench` and `tests`,
the training and measurement readers, every comparison session the gate builds at two fresh processes per configuration and every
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
