"""The bench's comparison sessions as the gate builds them (`//measure:sessions`, the gate groups' session programs): every
configuration has two independent workers. Each group has distinct timing and memory labels.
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
from fsla_devtools.timing import session, stopwatch


class Sessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[2] / "fsla_bench/measure/groups.py"
        spec = importlib.util.spec_from_file_location("groups", source)
        groups = importlib.util.module_from_spec(spec)
        sys.modules["groups"] = groups
        spec.loader.exec_module(groups)
        cls.groups = groups
        cls.labels = json.loads((Path(os.environ["LABELS"]) / "_main" / "measure" / "session_labels.json").read_text())

    def test_shared_sampling_protocol(self):
        self.assertEqual(stopwatch.protocol(), {
            "version": 3, "instrument": "cuda_graph_stamps+l2_flush+blocking", "cache": "flushed",
        })
        self.assertEqual((session.MIN_CALLS, session.MIN_TIME_S, session.CALLS_INSTEAD_OF_TIME), (10, 0.5, 1100))
        self.assertEqual((session.MAX_NOISE, session.TIMEOUT_S), (0.005, 15.0))

    def test_paper_and_pilot_programs(self):
        """The on-disk manifests are the inputs to timing, memory and store provenance."""
        groups = self.groups
        paths = Path(os.environ["SESSIONS"]).glob("*/measure/*.program.session.json")
        programs = {p.name.removesuffix(".program.session.json"): json.loads(p.read_text()) for p in paths}
        families = {"paper_session": groups.PAPER, "paper_memory": groups.PAPER, "pilot_session": groups.PILOT}
        expected = {f"{kind}.{name}" for kind, roster in families.items() for name in roster}
        singles = {name for name in programs if name.startswith(("candidate_", "reference_"))}
        training = {name for name in programs if name.startswith("training_")}
        self.assertEqual(set(programs) - singles - training, expected | {"session." + name for name in groups.GATE})
        targets = {label.rpartition(":")[2] for label in self.labels}
        self.assertEqual({t for t in targets if t.startswith(("paper_", "pilot_"))}, expected)
        for target in sorted(expected):
            kind, name = target.split(".", 1)
            group = groups.STANDARD[name]
            manifest = programs[target]
            with self.subTest(target=target):
                self.assertEqual(manifest["label"], "@fsla_bench//measure:" + target)
                self.assertEqual(manifest["session"], "//measure:" + target)
                self.assertEqual(manifest["entries"], programs["paper_session." + name]["entries"])
                candidates = [c for c in group.cells if not c.startswith("qkv-")]
                entries = {f"candidate/{group.arms[0]}_{c}.entry.json" for c in candidates}
                for arm, _ in (*group.flash_arms, *group.linear_arms):
                    entries.add(f"_main/measure/{arm.replace('@', '.')}.{group.cells[-1]}.entry.json")
                self.assertCountEqual([path.rsplit("+", 1)[-1] for path in manifest["entries"]], entries)
                if kind == "paper_memory":
                    self.assertEqual((manifest["mode"], manifest["calls"]), ("memory", 5))
                else:
                    self.assertEqual(manifest["mode"], "session")
                    self.assertEqual(manifest["processes_per_member"], 2)
                    self.assertEqual((manifest["rounds"], manifest["reps"]), (8, 3 if kind == "pilot_session" else 11))
                    self.assertEqual((manifest["first_round"], manifest["warmup"], manifest["stopping"]), (0, 10, "stdrel"))
                    self.assertEqual((manifest["clock"], manifest["trace"]), (None, []))

        # Every distinct owner has exactly one timing and one memory program, even at shared centres.
        expected_singles = {}
        for name in groups.PAPER:
            for entry in programs["paper_session." + name]["entries"]:
                role = "candidate" if entry.rsplit("+", 1)[-1].startswith("candidate/") else "reference"
                key = entry.rsplit("/", 1)[-1].removesuffix(".entry.json")
                for mode in ("session", "memory"):
                    target = f"{role}_{mode}.{key}"
                    expected_singles[target] = entry
        self.assertEqual(singles, set(expected_singles))
        self.assertEqual({t for t in targets if t.startswith(("candidate_", "reference_"))}, singles)
        for target, entry in expected_singles.items():
            manifest = programs[target]
            with self.subTest(target=target):
                self.assertEqual(manifest["entries"], [entry])
                self.assertEqual(manifest["session"], "//measure:" + target)
                self.assertEqual(manifest["label"], "@fsla_bench//measure:" + target)
                self.assertNotIn("baseline/", entry)
                if "_memory." in target:
                    self.assertEqual((manifest["mode"], manifest["calls"]), ("memory", 5))
                else:
                    self.assertEqual((manifest["mode"], manifest["processes_per_member"]), ("session", 2))
                    self.assertEqual((manifest["rounds"], manifest["reps"]), (8, 11))
                    self.assertEqual((manifest["clock"], manifest["trace"]), (None, []))

    def test_training_members_and_phases(self):
        from collections import Counter
        members, pairs = self.groups.training_matrix()
        self.assertEqual(Counter(m["method"] for m in members.values()), {"fsla": 75, "fa4": 54, "fla": 12})
        self.assertEqual(len(pairs), 78)
        self.assertEqual(set(members), {p[k] for p in pairs for k in ("candidate", "reference")})
        paths = Path(os.environ["SESSIONS"]).glob("*/measure/training_*.program.session.json")
        programs = {p.name.removesuffix(".program.session.json"): json.loads(p.read_text()) for p in paths}
        self.assertEqual(len(programs), 282)
        for m in members.values():
            prefix = "candidate/" if m["method"] == "fsla" else "_main/measure/"
            expected = prefix + m["owner"].split(":")[1] + ".entry.json"
            for measurement in ("timing", "memory"):
                program = programs[m[measurement].split(":")[1]]
                self.assertEqual(program["label"], "@fsla_bench" + m[measurement])
                self.assertEqual([s.rsplit("+", 1)[-1] for s in program["entries"]], [expected])
                if measurement == "memory":
                    self.assertEqual((program["mode"], program["calls"]), ("memory", 5))
                else:
                    self.assertEqual((program["processes_per_member"], program["rounds"], program["reps"]), (2, 8, 11))
                    self.assertEqual((program["clock"], program["trace"]), (None, []))

    def test_collection_eligibility(self):
        groups = self.groups
        self.assertEqual(set(groups.PAPER), {name for name, group in groups.STANDARD.items()
                                            if group.forward or group.cells == groups.GAIN_CELLS})
        self.assertEqual(set(groups.PILOT), {f"prefill-{mode}-{scope}-h2048-t{tokens}"
                                            for mode in ("stateless", "retaining")
                                            for scope in groups.SCOPES for tokens in (524288, 1048576)})
        gain = groups.PAPER["prefill-stateless-layer-h2048-t65536-gain"]
        self.assertEqual(gain.cells, groups.GAIN_CELLS)
        self.assertEqual(len(gain.cells), 4)
        self.assertEqual(gain.arms, ("layer_prefill_stateless",))

    def test_the_baseline_is_named_per_run_and_no_commit_is_pinned_for_it(self):
        """(Blake 2026-12-03) no reference fsla commit is pinned to move; a run names its baseline
        (`FSLA_BASELINE`: a checkout or a full sha), and none is the head of fsla's master."""
        module = (Path(__file__).resolve().parents[2] / "MODULE.bazel").read_text()
        bundles = dict(re.findall(r'environment\.bundle\(\s*name = "(\w+)",(.*?)\n\)', module, re.S))
        self.assertEqual(sorted(bundles), ["baseline", "candidate"])
        self.assertIn('worktree_env = "FSLA_BASELINE"', bundles["baseline"])
        self.assertIn('ref = "master"', bundles["baseline"])
        self.assertNotIn("commit =", bundles["baseline"])

    def test_every_comparison_uses_two_processes_per_member(self):
        manifests = sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session.*.session.json"))
        self.assertTrue(manifests, "the gate builds no session program")
        for path in manifests:
            manifest = json.loads(path.read_text())
            self.assertEqual((manifest["mode"], manifest["processes_per_member"]), ("session", 2), path.name)
            named = path.name.removesuffix(".program.session.json")
            self.assertEqual(label_path(manifest["label"]).name, named)

    def test_every_session_is_one_action_of_eight_rounds(self):
        """Each worker runs at least eight rounds of eleven attempts in the group's single action."""
        for path in sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session.*.session.json")):
            manifest = json.loads(path.read_text())
            self.assertNotRegex(path.name, r"\.action\d+\.", "a session is not split over actions")
            self.assertEqual((manifest["rounds"], manifest["reps"], manifest["first_round"]), (8, 11, 0), path.name)

    def test_a_comparison_session_traces_nothing(self):
        """The headline is the replay's GPU time, which no tracer touches; a kernel breakdown is a diagnostic session of its
        own (`diag-<group>`). Every standard session holds `trace = []`: the gate's program manifests are read, and every
        other standard group is held to it by its declaration."""
        groups = self.groups
        for path in sorted(Path(os.environ["SESSIONS"]).glob("*/measure/session.*.session.json")):
            self.assertEqual(json.loads(path.read_text())["trace"], [], path.name)
        for name, group in groups.STANDARD.items():
            self.assertEqual(group.trace, (), name)
        for name, group in groups.DIAGNOSTICS.items():
            self.assertEqual((name.startswith("diag-"), group.trace), (True, ("cuda",)), name)
        labels = self.labels
        diagnostic = [label for label in labels if ":session.diag-" in label or ":memory.diag-" in label]
        self.assertTrue(diagnostic, "the breakdown has no diagnostic session")
        self.assertFalse([label for label in diagnostic if ":memory." in label], "a diagnostic group repeats no memory pass")

    def test_every_session_and_memory_pass_is_stored_at_a_label_the_store_takes(self):
        labels = self.labels
        targets = {label.rpartition(":")[2] for label in labels}
        sessions = {name.removeprefix("session.") for name in targets
                    if name.startswith("session.") and not name.startswith("session.diag-")}
        self.assertTrue(sessions)
        self.assertEqual(sessions, {name.removeprefix("memory.") for name in targets if name.startswith("memory.")})
        for label in labels:
            label_path(label)


if __name__ == "__main__":
    unittest.main()
