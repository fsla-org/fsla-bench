"""The bench's comparison sessions as the gate builds them (`//measure:sessions`, the gate groups' session programs): every
session's manifest spreads each entry's calls over two processes of its bundle (`processes_per_bundle`, Blake
2026-11-30), so the verdict reads each pair beside its members' spread across processes, and each is stored at a label
the store takes (a session and its memory pass share one group name).
`python -m unittest tests.measure.test_sessions` with `SESSIONS` and `LABELS` the runfiles root holding the manifests and
the labels' list (`//measure:session_labels`)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import unittest
from pathlib import Path

from fsla_devtools.results.store import label_path


class Sessions(unittest.TestCase):
    def test_the_baseline_is_named_per_run_and_no_commit_is_pinned_for_it(self):
        """(Blake 2026-12-03) no reference fsla commit is pinned to move; a run names its baseline
        (`FSLA_BASELINE`: a checkout or a full sha), and none is the head of fsla's master."""
        module = (Path(__file__).resolve().parents[2] / "MODULE.bazel").read_text()
        bundles = dict(re.findall(r'environment\.bundle\(\s*name = "(\w+)",(.*?)\n\)', module, re.S))
        self.assertEqual(sorted(bundles), ["baseline", "candidate"])
        self.assertIn('worktree_env = "FSLA_BASELINE"', bundles["baseline"])
        self.assertIn('ref = "master"', bundles["baseline"])
        self.assertNotIn("commit =", bundles["baseline"])

    def test_every_comparison_session_spreads_its_entries_over_two_processes_of_each_bundle(self):
        manifests = sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session.*.session.json"))
        self.assertTrue(manifests, "the gate builds no session program")
        for path in manifests:
            manifest = json.loads(path.read_text())
            self.assertEqual((manifest["mode"], manifest["processes_per_bundle"]), ("session", 2), path.name)
            named = path.name.removesuffix(".program.session.json")
            self.assertEqual(label_path(manifest["label"]).name, named)

    def test_every_session_is_one_action_of_eight_rounds(self):
        """A session is one action (`actions = 1`: one setup) declaring 8 rounds x 11 reps (Blake, 2026-12-03); the
        session program runs at least those rounds, then on until every member settles."""
        for path in sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session.*.session.json")):
            manifest = json.loads(path.read_text())
            self.assertNotRegex(path.name, r"\.action\d+\.", "a session is not split over actions")
            self.assertEqual((manifest["rounds"], manifest["reps"], manifest["first_round"]), (8, 11, 0), path.name)

    def test_a_comparison_session_traces_nothing(self):
        """The headline is the replay's GPU time, which no tracer touches; a kernel breakdown is a diagnostic session of its
        own (`diag-<group>`). Every standard session holds `trace = []`: the gate's program manifests are read, and every
        other standard group is held to it by its declaration."""
        source = Path(__file__).resolve().parents[2] / "fsla_bench/measure/groups.py"
        spec = importlib.util.spec_from_file_location("groups", source)
        groups = importlib.util.module_from_spec(spec)
        sys.modules["groups"] = groups
        spec.loader.exec_module(groups)
        for path in sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session.*.session.json")):
            self.assertEqual(json.loads(path.read_text())["trace"], [], path.name)
        for name, group in groups.STANDARD.items():
            self.assertEqual(group.trace, (), name)
        for name, group in groups.DIAGNOSTICS.items():
            self.assertEqual((name.startswith("diag-"), group.trace), (True, ("cuda",)), name)
        labels = json.loads((Path(os.environ["LABELS"]) / "_main" / "measure" / "session_labels.json").read_text())
        diagnostic = [label for label in labels if ":session.diag-" in label or ":memory.diag-" in label]
        self.assertTrue(diagnostic, "the breakdown has no diagnostic session")
        self.assertFalse([label for label in diagnostic if ":memory." in label], "a diagnostic group repeats no memory pass")

    def test_every_session_and_memory_pass_is_stored_at_a_label_the_store_takes(self):
        labels = json.loads((Path(os.environ["LABELS"]) / "_main" / "measure" / "session_labels.json").read_text())
        targets = {label.rpartition(":")[2] for label in labels}
        sessions = {name.removeprefix("session.") for name in targets
                    if name.startswith("session.") and not name.startswith("session.diag-")}
        self.assertTrue(sessions)
        self.assertEqual(sessions, {name.removeprefix("memory.") for name in targets if name.startswith("memory.")})
        for label in labels:
            label_path(label)


if __name__ == "__main__":
    unittest.main()
