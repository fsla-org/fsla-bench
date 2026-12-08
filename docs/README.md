# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- [`rules/`](rules/) -- what every change in a rule's paths must do: one file a rule, by area, its front matter naming the
  paths it applies to and what enforces it.
- [`specs/`](specs/) -- what something is, by topic, and the owner's why: the FSLA arms ([arms](specs/arms/)), the MQAR grids
  ([mqar](specs/mqar/)), the measurement suite ([measure](specs/measure/)), the stored results ([results](specs/results/)) and
  what the bench depends on ([platform](specs/platform/)).
- [`guides/`](guides/) -- how to do a thing properly: [local runs](guides/local-runs.md) and [the tests and the
  gate](guides/testing.md).

The rules hook shows an agent every rule and spec of a file a tool call uses as a parameter, on any tool call, whole and once a file a session, in slices the harness delivers whole; `python -m fsla_devtools.rules for PATH`
lists them. Each repository's docs hold its current state only: what was removed, and why, is in commit messages, and what
is planned is outside the repository.
