#!/usr/bin/env python3
"""The subtree-consolidation gate as unittests (2026-12-03).

Legs 1-5 of the pre-registered gate (store/subtree-consolidate-
parameters.json) against the real repo corpus and a copied DAG;
leg 6 (no regression) is measured by the gate run against the
branch-point baseline the module carries, as in Increment 5.
Run: python3 store/tests/test_subtree_consolidate.py
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent.parent
REPO = STORE_DIR.parent
sys.path.insert(0, str(STORE_DIR))

import distill  # noqa: E402
import subtree_consolidate as sc  # noqa: E402

EXPECTED_CORPUS = ["mode63/mlp_tuned.omni", "programs/agent.omni",
                   "programs/agent2.omni", "programs/mlp.omni",
                   "programs/pid_sim.omni"]
EXPECTED_SAVINGS = {"mode63/mlp_tuned.omni": 53,
                    "programs/agent.omni": 203,
                    "programs/agent2.omni": 203,
                    "programs/mlp.omni": 53,
                    "programs/pid_sim.omni": 70}
EXPECTED_GOLDENS = {"mode63/mlp_tuned.omni": 5,
                    "programs/agent.omni": 6,
                    "programs/agent2.omni": 7,
                    "programs/mlp.omni": 5,
                    "programs/pid_sim.omni": 5}
EXPECTED_SCHEDULED = ["programs/agent2.omni", "programs/mlp.omni",
                      "programs/pid_sim.omni", "programs/agent.omni",
                      "mode63/mlp_tuned.omni"]
EXPECTED_CONTROL = ["programs/agent.omni", "programs/agent2.omni",
                    "programs/mlp.omni", "programs/pid_sim.omni",
                    "mode63/mlp_tuned.omni"]


class TestCorpusDerivation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.defs = sc.std_definitions(distill.Omnic())

    def test_subtrees_derived_by_rule(self):
        self.assertEqual(set(self.scan["subtrees"]),
                         {"neuron", "pid_output", "spread_of"})
        self.assertEqual(
            set(self.scan["subtrees"]["neuron"]["carriers"]),
            {"programs/mlp.omni", "programs/agent.omni",
             "programs/agent2.omni", "mode63/mlp_tuned.omni"})
        self.assertEqual(
            set(self.scan["subtrees"]["pid_output"]["carriers"]),
            {"programs/agent.omni", "programs/agent2.omni",
             "programs/pid_sim.omni"})
        self.assertEqual(
            set(self.scan["subtrees"]["spread_of"]["carriers"]),
            {"programs/agent.omni", "programs/agent2.omni"})
        self.assertEqual(self.scan["corpus"], EXPECTED_CORPUS)

    def test_block_measurements(self):
        n = self.scan["subtrees"]["neuron"]
        self.assertEqual(set(n["block_tokens_by_carrier"].values()),
                         {56})
        self.assertEqual(n["step_budget_by_carrier"], {
            "programs/mlp.omni": 24000,
            "mode63/mlp_tuned.omni": 24000,
            "programs/agent.omni": 100000,
            "programs/agent2.omni": 100000})
        self.assertEqual(
            set(self.scan["subtrees"]["pid_output"]
                ["block_tokens_by_carrier"].values()), {70})
        self.assertEqual(
            set(self.scan["subtrees"]["spread_of"]
                ["block_tokens_by_carrier"].values()), {83})

    def test_std_include_derivation(self):
        # neuron / spread_of call only builtins (imax/imin, defined
        # nowhere in std); pid_output calls std_clamp (std/math).
        self.assertEqual(
            sc.subtree_std_includes(self.scan, "neuron", self.defs),
            [])
        self.assertEqual(
            sc.subtree_std_includes(self.scan, "spread_of",
                                    self.defs), [])
        self.assertEqual(
            sc.subtree_std_includes(self.scan, "pid_output",
                                    self.defs), ["math.omni"])

    def test_documented_goldens(self):
        for rel, want in EXPECTED_GOLDENS.items():
            got = sc.documented_goldens(
                self.scan["artifacts"][rel]["text"])
            self.assertEqual(len(got), want, rel)


class TestSavingsAndScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.defs = sc.std_definitions(distill.Omnic())

    def test_leg1_savings_heterogeneity(self):
        rows = sc.savings_table(self.scan, self.defs)
        got = {r["member"]: r["saving"] for r in rows}
        self.assertEqual(got, EXPECTED_SAVINGS)
        self.assertGreaterEqual(len(set(got.values())), 2)

    def test_scores_tier2_and_orders(self):
        entries = sc.score_members(self.scan)
        for e in entries:
            self.assertEqual(e["origin"],
                             "computed-at-schedule-time")
            self.assertFalse(e["recorded_trace"]["found"])
            # independent recomputation of the frozen definition
            rest = [r for r in self.scan["corpus"]
                    if r != e["member"]]
            model = {n for n, s in self.scan["subtrees"].items()
                     if sum(1 for r in rest
                            if r in s["carriers"]) >= 2}
            pred = sum(b["block_tokens"] for n, b in
                       sc.member_blocks(self.scan,
                                        e["member"]).items()
                       if n in model)
            self.assertEqual(e["predicted_mass"], pred)
            self.assertAlmostEqual(
                e["score"], 1.0 - pred / e["total_tokens"])
        insertion, _ = sc.insertion_order(self.scan)
        self.assertEqual(insertion, EXPECTED_CONTROL)
        orders = sc.build_orders(entries, insertion)
        self.assertEqual(orders["scheduled"], EXPECTED_SCHEDULED)
        self.assertEqual(orders["control"], EXPECTED_CONTROL)


class TestCandidateConstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.defs = sc.std_definitions(distill.Omnic())

    def test_full_prefix_candidate(self):
        cand = sc.build_candidate(self.scan, EXPECTED_SCHEDULED,
                                  self.defs)
        self.assertEqual(cand["extractable"],
                         ["neuron", "pid_output", "spread_of"])
        # scheduled order: agent2 is the earliest carrier of all
        # three subtrees, so it donates every abstraction's attrs
        self.assertEqual(
            {n: a["donor"] for n, a in cand["abstractions"].items()},
            {"neuron": "programs/agent2.omni",
             "pid_output": "programs/agent2.omni",
             "spread_of": "programs/agent2.omni"})
        self.assertEqual(cand["abstractions"]["neuron"]["tokens"],
                         56)
        self.assertEqual(
            cand["abstractions"]["pid_output"]["tokens"], 73)
        self.assertEqual(
            cand["abstractions"]["spread_of"]["tokens"], 83)
        agent = cand["rewritten"]["programs/agent.omni"]
        self.assertEqual(agent["carried"],
                         ["neuron", "pid_output", "spread_of"])
        self.assertEqual(agent["dropped_std_includes"],
                         ["math.omni"])
        self.assertNotIn('include "std/math.omni";',
                         agent["text"])
        for n in ("neuron", "pid_output", "spread_of"):
            self.assertIn(f'include "{n}.omni";', agent["text"])
        self.assertEqual(agent["tokens"], 338)

    def test_control_donors(self):
        cand = sc.build_candidate(self.scan, EXPECTED_CONTROL,
                                  self.defs)
        self.assertEqual(
            {n: a["donor"] for n, a in cand["abstractions"].items()},
            {"neuron": "programs/agent.omni",
             "pid_output": "programs/agent.omni",
             "spread_of": "programs/agent.omni"})


class TestPipeline(unittest.TestCase):
    """Legs 1-4 over two full pipelines sharing one work root
    (Increment 5's determinism discipline)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="subtree-test-",
                                   dir=REPO)
        cls.work = Path(cls.tmp) / "work"
        cls.pipe_a = sc.run_pipeline(cls.work)
        for p in cls.work.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        cls.pipe_b = sc.run_pipeline(cls.work)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_baseline_soundness(self):
        for rel, b in self.pipe_a["baseline_soundness"].items():
            self.assertTrue(b["pass"], rel)
            self.assertEqual(len(b["cases"]),
                             EXPECTED_GOLDENS[rel], rel)
            want_agree = EXPECTED_GOLDENS[rel] \
                if rel != "mode63/mlp_tuned.omni" else 1
            self.assertEqual(b["documented_agree"], want_agree,
                             rel)
        # Amendment 1's finding, pinned: mlp_tuned's documented
        # examples are the predecessor theta's outputs; its own
        # code measures as below (documented case order).
        cases = self.pipe_a["baseline_soundness"][
            "mode63/mlp_tuned.omni"]["cases"]
        self.assertEqual([c["measured"] for c in cases],
                         [459, 49, 49, 49, 451])
        self.assertEqual([c["documented"] for c in cases],
                         [469, 45, 47, 49, 461])

    def test_every_step_sound(self):
        for label in ("scheduled", "control"):
            for s in self.pipe_a["trajectories"][label]:
                self.assertTrue(s["soundness_all_pass"],
                                f"{label} k={s['k']}")

    def test_leg2_adoption_points(self):
        s = sc.adoption_point(self.pipe_a["trajectories"]
                              ["scheduled"])
        c = sc.adoption_point(self.pipe_a["trajectories"]
                              ["control"])
        self.assertIsNotNone(c)
        self.assertTrue(s is None or s <= c,
                        f"scheduled {s} vs control {c}")

    def test_leg3_full_corpus_fidelity(self):
        fs = self.pipe_a["trajectories"]["scheduled"][-1]
        fc = self.pipe_a["trajectories"]["control"][-1]
        self.assertEqual(fs["delta_mdl_nats"],
                         fc["delta_mdl_nats"])
        self.assertEqual(fs["verdict"], fc["verdict"])
        self.assertEqual(fs["verdict"], 1)

    def test_leg4_determinism(self):
        self.assertEqual(sc.canonical_core(self.pipe_a),
                         sc.canonical_core(self.pipe_b))
        ha = [s["record_sha256"] for lab in ("scheduled", "control")
              for s in self.pipe_a["trajectories"][lab]]
        hb = [s["record_sha256"] for lab in ("scheduled", "control")
              for s in self.pipe_b["trajectories"][lab]]
        self.assertEqual(ha, hb)

    def test_trajectories_actually_differ(self):
        # the point of the corpus: order moves the trajectory
        s = [x["delta_mdl_nats"] for x in
             self.pipe_a["trajectories"]["scheduled"]]
        c = [x["delta_mdl_nats"] for x in
             self.pipe_a["trajectories"]["control"]]
        self.assertNotEqual(s, c)


class TestRegistrationCopiedDag(unittest.TestCase):
    def test_leg5_mechanics_on_a_copy(self):
        tmp = Path(tempfile.mkdtemp(prefix="subtree-dag-",
                                    dir=REPO))
        try:
            dag_copy = tmp / "provenance.json"
            shutil.copy(sc.DAG_FILE, dag_copy)
            before = len(json.loads(dag_copy.read_text())
                         ["artifacts"])
            schedule = tmp / "schedule.json"
            schedule.write_text(json.dumps(
                {"insertion_order": EXPECTED_CONTROL}) + "\n")
            step_files = {}
            trajectories = {"scheduled": [], "control": []}
            for label in ("scheduled", "control"):
                for k in range(1, 6):
                    f = tmp / f"{label}-k{k}.json"
                    f.write_text(json.dumps(
                        {"k": k, "prefix": [], "delta_mdl_nats": 0.0,
                         "soundness_all_pass": True,
                         "verdict": -1}) + "\n")
                    step_files[(label, k)] = f
                    trajectories[label].append(
                        {"k": k, "prefix": [],
                         "delta_mdl_nats": 0.0,
                         "soundness_all_pass": True,
                         "verdict": -1})
            added = sc.register_nodes(
                {"insertion_order": EXPECTED_CONTROL},
                trajectories, schedule, step_files,
                dag_path=dag_copy)
            self.assertEqual(len(added), 12)  # params+schedule+10
            dag = json.loads(dag_copy.read_text())
            self.assertEqual(len(dag["artifacts"]), before + 12)
            ids = [a["id"] for a in dag["artifacts"]]
            self.assertEqual(len(ids), len(set(ids)))
            for a in dag["artifacts"]:
                if a["id"] in added:
                    art = Path(a["artifact"]["file"])
                    if not art.is_absolute():
                        art = REPO / art
                    self.assertEqual(
                        a["sha256"],
                        sc.sha256(art.read_bytes()), a["id"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
