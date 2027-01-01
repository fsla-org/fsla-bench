---
id: structure/ownership
rule: fsla-bench owns benchmarks against baselines; a job that reads or judges compiled code or a profile is warpline's, and one the graph's machinery does for every repository is fsla-devtools'.
applies-to:
  - "bazel/**"
  - "fsla_bench/**"
  - "measure/**"
  - "train/**"
enforced-by: //:checks.stray_files (every tracked file belongs to a target or to a listed exemption with its reason); review: the rest
---
The ownership rule is stated once, in fsla-devtools' page docs/rules/structure/ownership.md: who owns what, and the four consequences (a job in the wrong repository moves to its owner; a wrapper goes and its policy moves to the owner; nothing hand-kept that can be derived; one path). In this repository, before adding a file:

- the bench holds benchmarks against baselines, and nothing generic;
- what reads or judges compiled code or a profile is warpline's, and what the graph does for every repository is fsla-devtools';
- does this already exist in warpline or fsla-devtools? If it does, use it; if its owner lacks it, build it there.

## Good

A benchmark compares two builds' timings against a baseline through the graph's session rules.

## Bad

A script here that runs a profiler or disassembler on a kernel, or a wrapper around a graph command that adds a policy of its own.
