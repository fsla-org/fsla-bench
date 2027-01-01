"""fsla-bench's macros: fsla-devtools' generic rules handed this workspace's environment (`bench_env`) -- a check over the
tracked tree (`tree_test`), the test tiers (`pytest_tier`), the bench's bundle
(`timing_bundle`) and the bench interpreter (`bench_python`) -- symbolic macros of
`private/macros.bzl`, and fsla-devtools' `tree_part` (a package's part of the tree) re-exported. This file defines nothing (fsla-devtools' layout lint)."""

load(
    ":private/macros.bzl",
    _bench_python = "bench_python",
    _pytest_tier = "pytest_tier",
    _timing_bundle = "timing_bundle",
    _tree_test = "tree_test",
)
load("@fsla_devtools//bazel:defs.bzl", _tree_part = "tree_part")
load(":private/learning.bzl", _artifact_import = "artifact_import", _descriptor = "descriptor", _device_step = "device_step", _evidence = "evidence", _host_step = "host_step", _training_data = "training_data")
load(":private/labels.bzl", _session_labels_file = "session_labels_file")

bench_python = _bench_python
pytest_tier = _pytest_tier
timing_bundle = _timing_bundle
tree_test = _tree_test
session_labels_file = _session_labels_file
tree_part = _tree_part

artifact_import = _artifact_import
device_step = _device_step
evidence = _evidence
host_step = _host_step
descriptor = _descriptor
training_data = _training_data
