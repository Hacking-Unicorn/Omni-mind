#!/usr/bin/env python3
"""The mass-consolidation gate as unittests (2026-12-03).

Legs 1-5 of the pre-registered gate (store/mass-consolidate-
parameters.json) against the real repo corpus and a copied DAG;
leg 6's mechanics (registration) are exercised on the copy;
leg 7 (no regression) is measured by the gate run against the
recorded baseline the module carries. The one variable under
test is the ordering key: per-instance distill savings,
descending.
Run: python3 store/tests/test_mass_consolidate.py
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
import mass_consolidate as mc  # noqa: E402
import subtree_consolidate as sc  # noqa: E402

EXPECTED_SAVINGS = {"mode63/mlp_tuned.omni": 53,
                    "programs/agent.omni": 203,
                    "programs/agent2.omni": 203,
                    "programs/mlp.omni": 53,
                    "programs/pid_sim.omni": 70,
                    "programs/mlp11.omni": 124,
                    "programs/mlp11t.omni": 71,
                    "programs/mlp11x2.omni": 53,
                    "programs/mlp2l.omni": 53,
                    "programs/mlp5.omni": 53,
                    "programs/mlp7.omni": 53}
EXPECTED_MASS = ["programs/agent.omni", "programs/agent2.omni",
                 "programs/mlp11.omni", "programs/mlp11t.omni",
                 "programs/pid_sim.omni", "programs/mlp.omni",
                 "mode63/mlp_tuned.omni", "programs/mlp2l.omni",
                 "programs/mlp5.omni", "programs/mlp7.omni",
                 "programs/mlp11x2.omni"]
EXPECTED_SCHEDULED = ["programs/mlp11t.omni", "programs/mlp11x2.omni",
                      "programs/mlp11.omni", "programs/mlp7.omni",
                      "programs/mlp2l.omni", "programs/mlp5.omni",
                      "programs/agent2.omni", "programs/mlp.omni",
                      "programs/pid_sim.omni", "programs/agent.omni",
                      "mode63/mlp_tuned.omni"]
EXPECTED_CONTROL = ["programs/agent.omni", "programs/agent2.omni",
                    "programs/mlp.omni", "programs/pid_sim.omni",
                    "mode63/mlp_tuned.omni", "programs/mlp2l.omni",
                    "programs/mlp5.omni", "programs/mlp7.omni",
                    "programs/mlp11.omni", "programs/mlp11t.omni",
                    "programs/mlp11x2.omni"]
FROZEN_SCHEDULED = [0.0, 0.0, 1308.6618768971766, 1896.4506860120102,
                    2484.239495126844, 3072.0283042416777,
                    3659.817113356511, 4247.6059224713445,
                    4990.659700031606, 7208.730677823431,
                    7796.519486938265]
FROZEN_CONTROL = [0.0, 2151.52884845807, 2739.317657572904,
                  3515.6424998000425, 4103.431308914876,
                  4691.22011802971, 5279.008927144543,
                  5866.7977362593765, 6454.586545374211,
                  7208.730677823431, 7796.519486938265]
FROZEN_FINAL = 7796.519486938265


class TestFrozenSavingsAndOrders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.defs = sc.std_definitions(distill.Omnic())
        cls.savings, cls.entries, cls.insertion, _g, cls.orders = \
            mc.build_all_orders(cls.scan, cls.defs)

    def test_leg1_savings_reproduce_frozen_table(self):
        got = {r["member"]: r["saving"] for r in self.savings}
        self.assertEqual(got, EXPECTED_SAVINGS)
        self.assertEqual(got, mc.FROZEN_SAVINGS)

    def test_mass_order_is_savings_descending(self):
        self.assertEqual(self.orders["mass"], EXPECTED_MASS)
        sav = {r["member"]: r["saving"] for r in self.savings}
        keys = [sav[m] for m in self.orders["mass"]]
        self.assertEqual(keys, sorted(keys, reverse=True))

    def test_prior_orders_reproduce(self):
        self.assertEqual(self.orders["scheduled"],
                         EXPECTED_SCHEDULED)
        self.assertEqual(self.orders["control"], EXPECTED_CONTROL)
        self.assertEqual(self.insertion, EXPECTED_CONTROL)


class TestPipeline(unittest.TestCase):
    """Legs 2-5 over two full pipelines sharing one work root
    (Increment 5's determinism discipline)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mass-test-", dir=REPO)
        cls.work = Path(cls.tmp) / "work"
        cls.pipe_a = mc.run_pipeline(cls.work)
        for p in cls.work.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        cls.pipe_b = mc.run_pipeline(cls.work)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def deltas(self, pipe, label):
        return [s["delta_mdl_nats"] for s in pipe["trajectories"]
                [label]]

    def test_every_step_sound(self):
        for label in mc.LABELS:
            for s in self.pipe_a["trajectories"][label]:
                self.assertTrue(s["soundness_all_pass"],
                                f"{label} k={s['k']}")

    def test_leg2_prior_trajectories_reproduce_frozen(self):
        self.assertEqual(self.deltas(self.pipe_a, "scheduled"),
                         FROZEN_SCHEDULED)
        self.assertEqual(self.deltas(self.pipe_a, "control"),
                         FROZEN_CONTROL)

    def test_leg3_adoption_point_and_k2(self):
        adopt = {lab: mc.adoption_point(self.pipe_a["trajectories"]
                                        [lab])
                 for lab in mc.LABELS}
        self.assertEqual(adopt["mass"], 2)
        self.assertLessEqual(adopt["mass"], adopt["scheduled"])
        self.assertLessEqual(adopt["mass"], adopt["control"])
        k2 = {lab: self.deltas(self.pipe_a, lab)[1]
              for lab in mc.LABELS}
        self.assertGreaterEqual(k2["mass"], k2["scheduled"])
        self.assertGreaterEqual(k2["mass"], k2["control"])

    def test_leg4_full_corpus_fidelity(self):
        finals = {lab: self.pipe_a["trajectories"][lab][-1]
                  for lab in mc.LABELS}
        self.assertEqual(
            len({f["delta_mdl_nats"] for f in finals.values()}), 1)
        for f in finals.values():
            self.assertEqual(f["delta_mdl_nats"], FROZEN_FINAL)
            self.assertEqual(f["verdict"], 1)

    def test_leg5_determinism(self):
        self.assertEqual(mc.canonical_core(self.pipe_a),
                         mc.canonical_core(self.pipe_b))
        ha = [s["record_sha256"] for lab in mc.LABELS
              for s in self.pipe_a["trajectories"][lab]]
        hb = [s["record_sha256"] for lab in mc.LABELS
              for s in self.pipe_b["trajectories"][lab]]
        self.assertEqual(ha, hb)

    def test_mass_trajectory_shape(self):
        # mass front-loads the agents: its k=2 set is the
        # control's k=2 set, so the k=2 values coincide; the
        # orders separate from k=3 (pid_sim before mlp).
        m = self.deltas(self.pipe_a, "mass")
        c = self.deltas(self.pipe_a, "control")
        s = self.deltas(self.pipe_a, "scheduled")
        self.assertEqual(m[1], c[1])
        self.assertGreater(m[1], s[1])
        self.assertNotEqual(m, c)
        self.assertNotEqual(m, s)


class TestRegistrationCopiedDag(unittest.TestCase):
    def test_leg6_mechanics_on_a_copy(self):
        tmp = Path(tempfile.mkdtemp(prefix="mass-dag-", dir=REPO))
        try:
            dag_copy = tmp / "provenance.json"
            shutil.copy(mc.DAG_FILE, dag_copy)
            # State-independence: the real DAG may already carry
            # this increment's nodes (registration is idempotent
            # — the official gate run landed them). Strip this
            # increment's nodes from the copy so the mechanics
            # are exercised against a pre-registration state in
            # any environment.
            dag0 = json.loads(dag_copy.read_text())
            mine = {mc.PARAMS_ID, mc.SCHEDULE_ID, mc.RUN_ID} | \
                {mc.step_node_id(lab, k) for lab in mc.LABELS
                 for k in range(1, 6)}
            dag0["artifacts"] = [a for a in dag0["artifacts"]
                                 if a["id"] not in mine]
            dag_copy.write_text(json.dumps(dag0, indent=1) + "\n")
            before = len(dag0["artifacts"])
            schedule = tmp / "schedule.json"
            schedule.write_text(json.dumps(
                {"orders": {"mass": EXPECTED_MASS}}) + "\n")
            step_files = {}
            trajectories = {lab: [] for lab in mc.LABELS}
            for label in mc.LABELS:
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
            added = mc.register_nodes(
                {"orders": {"mass": EXPECTED_MASS}},
                trajectories, schedule, step_files,
                dag_path=dag_copy)
            # params + schedule + 15 steps
            self.assertEqual(len(added), 17)
            dag = json.loads(dag_copy.read_text())
            self.assertEqual(len(dag["artifacts"]), before + 17)
            ids = [a["id"] for a in dag["artifacts"]]
            self.assertEqual(len(ids), len(set(ids)))
            for a in dag["artifacts"]:
                if a["id"] in added:
                    art = Path(a["artifact"]["file"])
                    if not art.is_absolute():
                        art = REPO / art
                    self.assertEqual(
                        a["sha256"],
                        mc.sha256(art.read_bytes()), a["id"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestNeverForgetCoverage(unittest.TestCase):
    """BL-30 N-2, the mass half: the corpus is the subtree
    run's (its scan includes store/memories), so a stored
    memory can be a member under any of the three orders. A
    member that is a marked memory is dropped from all three
    and the exemption is recorded; unmarked, it is scheduled
    exactly as before. The member is injected by cloning a
    real artifact's scan entry onto a memory path — the live
    corpus carries no memory members today."""

    FAKE = "store/memories/mem_1.omni"
    DONOR = "programs/mlp.omni"

    def run_with(self, store_dir):
        fake = sc.scan_corpus()
        art = dict(fake["artifacts"][self.DONOR])
        art["path"] = self.FAKE
        fake["artifacts"][self.FAKE] = art
        fake["corpus"] = sorted(fake["corpus"] + [self.FAKE])
        sub = fake["subtrees"]["neuron"]
        sub["carriers"] = sorted(sub["carriers"] + [self.FAKE])
        for key in ("block_tokens_by_carrier",
                    "step_budget_by_carrier"):
            sub[key][self.FAKE] = sub[key][self.DONOR]
        saved = (sc.scan_corpus, sc.STORE_DIR, mc.STORE_DIR)
        sc.scan_corpus = lambda *a, **k: fake
        sc.STORE_DIR = store_dir
        mc.STORE_DIR = store_dir
        try:
            work = Path(tempfile.mkdtemp(prefix="mass-nf-"))
            return mc.run_pipeline(work)
        finally:
            sc.scan_corpus, sc.STORE_DIR, mc.STORE_DIR = saved

    def test_marked_member_is_exempt_from_all_orders(self):
        import importance
        import surprise
        root = Path(tempfile.mkdtemp(prefix="mass-nf-mark-",
                                     dir=REPO))
        try:
            copy = surprise.copy_store(root)
            _rec, rc = importance.mark_memory(
                copy, "mem_1", today="2026-12-03")
            self.assertEqual(rc, 0)
            pipe = self.run_with(copy)
            self.assertEqual(pipe["never_forget_exempt"],
                             [self.FAKE])
            for label in ("mass", "scheduled", "control"):
                self.assertNotIn(self.FAKE,
                                 pipe["orders"][label])
                for step in pipe["trajectories"][label]:
                    self.assertNotIn(self.FAKE, step["prefix"])
            # Measurement is not selection.
            self.assertIn(
                self.FAKE,
                [r["member"] for r in pipe["savings"]])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_unmarked_member_is_scheduled(self):
        pipe = self.run_with(mc.STORE_DIR)
        self.assertNotIn("never_forget_exempt", pipe)
        for label in ("mass", "scheduled", "control"):
            self.assertIn(self.FAKE, pipe["orders"][label])


if __name__ == "__main__":
    unittest.main(verbosity=2)
