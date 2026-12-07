#!/usr/bin/env python3
"""Pre-registered gate tests for store/consolidate.py
(Increment 5: consolidation scheduling — the dream cycle,
disciplined).

Gate legs (registered BEFORE the first run; a failure on any leg
rejects the increment; no scoring-formula change after seeing
results without logging the change and re-registering):

  1. determinism — two full pipeline runs (over two independent
     scratch copies of the store, sharing one fixed work root)
     produce byte-identical canonical cores AND byte-identical
     raw replay records.
  2. order validity — the scheduled order is monotone
     non-increasing in the recorded scheduling scores, and the
     recorded scores match an independent re-derivation from the
     real store (verified from the traces, not the scheduler's
     say-so).
  3. full-corpus fidelity — the scheduled full replay (k = 8)
     reproduces the recorded ADOPT outcome exactly: delta-MDL
     equal to store/distill-run-2026-12-03-grown.json's
     (55.451774444794864 nats), soundness 100%, regression
     all-pass, verdict +1.
  4. prefix efficacy — at prefix k = 7, the scheduled order's
     delta-MDL >= the control (insertion) order's; the control's
     fresh value also matches the historical rehearsal
     (-33.27 nats, formation report SS4) to the cent.
  5. provenance — registering the schedule and every replay step
     into a COPY of the real DAG puts every expected node in it,
     and the copied DAG verifies via provenance.py itself.
  6. no regression — shell-level (consolidate.regression, run by
     the gate run): the three prior suites match their recorded
     baselines exactly (including Increment 2's known
     state-sensitive test_affect provenance failure, 5/6),
     conflicts 0/64, fact_conflicts record-identical,
     golden_walk all-pass. The in-process part here pins the
     baselines the shell leg compares against.

Score-origin pins (facts about this corpus, asserted so a silent
change trips loudly): no recorded per-memory surprise/salience
trace exists (tier 1 searched, found nothing, for every memory);
every score's origin is 'computed-at-schedule-time'; mem_1 scores
exactly 1.0 (it alone defines the family's upper value range) and
mem_3 scores 3/89 (its value sits 3 below the remaining range).
"""

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
REPO = STORE.parent
sys.path.insert(0, str(STORE))

import consolidate  # noqa: E402
import provenance  # noqa: E402
import surprise  # noqa: E402


def _wipe(path):
    for p in Path(path).iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


class PipelineFixture(unittest.TestCase):
    """Two full pipeline runs over two scratch copies of the
    store, sharing one fixed work root (so the raw distill
    records' embedded paths are identical across runs)."""

    @classmethod
    def setUpClass(cls):
        cls._tds = []
        stores = []
        for _ in range(2):
            td = tempfile.TemporaryDirectory(
                prefix="consolidation-test-", dir=REPO)
            cls._tds.append(td)
            stores.append(surprise.copy_store(Path(td.name)))
        tdw = tempfile.TemporaryDirectory(
            prefix="consolidation-work-", dir=REPO)
        cls._tds.append(tdw)
        cls.work_root = Path(tdw.name) / "work"
        cls.work_root.mkdir()
        cls.pipe_a = consolidate.run_pipeline(stores[0],
                                              cls.work_root)
        _wipe(cls.work_root)
        cls.pipe_b = consolidate.run_pipeline(stores[1],
                                              cls.work_root)
        cls.scratch_a = stores[0]

    @classmethod
    def tearDownClass(cls):
        for td in cls._tds:
            td.cleanup()


class TestScoreOrigins(PipelineFixture):
    def test_no_recorded_traces_anywhere(self):
        for e in self.pipe_a["scores"]:
            self.assertEqual(e["origin"],
                             "computed-at-schedule-time",
                             e["memory"])
            self.assertFalse(e["recorded_trace"]["found"],
                             e["memory"])
            self.assertTrue(e["recorded_trace"]["searched"])

    def test_components_recorded(self):
        for e in self.pipe_a["scores"]:
            self.assertEqual(
                set(e["components"]),
                {"shape_error", "value_error", "behavior_error"})
            self.assertEqual(
                e["score"], max(e["components"].values()))

    def test_measured_landscape(self):
        by_id = {e["memory"]: e for e in self.pipe_a["scores"]}
        self.assertEqual(by_id["mem_1"]["score"], 1.0)
        self.assertAlmostEqual(by_id["mem_3"]["score"], 3 / 89,
                               places=15)
        for mid in ("mem_0", "mem_4", "mem_5", "mem_6", "mem_7",
                    "mem_8"):
            self.assertEqual(by_id[mid]["score"], 0.0, mid)
        self.assertEqual(self.pipe_a["scheduled_order"][:2],
                         ["mem_1", "mem_3"])
        self.assertEqual(self.pipe_a["control_order"],
                         ["mem_0", "mem_1", "mem_3", "mem_4",
                          "mem_5", "mem_6", "mem_7", "mem_8"])


class TestDeterminism(PipelineFixture):
    def test_cores_byte_identical(self):
        self.assertEqual(consolidate.canonical_core(self.pipe_a),
                         consolidate.canonical_core(self.pipe_b))

    def test_raw_records_byte_identical(self):
        def hashes(pipe):
            return [s["record_sha256"]
                    for lab in ("scheduled", "control")
                    for s in pipe["trajectories"][lab]]
        self.assertEqual(hashes(self.pipe_a), hashes(self.pipe_b))


class TestOrderValidity(PipelineFixture):
    def test_monotone_in_recorded_scores(self):
        by_id = {e["memory"]: e["score"]
                 for e in self.pipe_a["scores"]}
        seq = [by_id[m] for m in self.pipe_a["scheduled_order"]]
        self.assertEqual(seq, sorted(seq, reverse=True))

    def test_scores_match_independent_rederivation(self):
        import distill
        fresh = {e["memory"]: e["score"] for e in
                 consolidate.score_memories(STORE,
                                            distill.Omnic())}
        recorded = {e["memory"]: e["score"]
                    for e in self.pipe_a["scores"]}
        self.assertEqual(recorded, fresh)


class TestFidelity(PipelineFixture):
    def test_full_replay_reproduces_adopt(self):
        adopt = json.loads((STORE / consolidate.ADOPT_RECORD)
                           .read_text())
        full = self.pipe_a["trajectories"]["scheduled"][-1]
        self.assertEqual(full["k"], 8)
        self.assertEqual(full["delta_mdl_nats"],
                         adopt["mdl"]["delta_mdl_nats"])
        self.assertTrue(full["soundness_all_pass"])
        self.assertTrue(full["regression_all_pass"])
        self.assertEqual(full["verdict"], 1)

    def test_every_step_sound(self):
        for lab in ("scheduled", "control"):
            for s in self.pipe_a["trajectories"][lab]:
                self.assertTrue(s["soundness_all_pass"], (lab, s))
                self.assertTrue(s["regression_all_pass"], (lab, s))


class TestPrefixEfficacy(PipelineFixture):
    def test_k7_scheduled_at_least_control(self):
        s7 = next(s for s in self.pipe_a["trajectories"]
                  ["scheduled"] if s["k"] == 7)
        c7 = next(s for s in self.pipe_a["trajectories"]
                  ["control"] if s["k"] == 7)
        self.assertGreaterEqual(s7["delta_mdl_nats"],
                                c7["delta_mdl_nats"])
        # The historical rehearsal, fresh: -33.27 nats to the
        # cent, and exactly -3 tokens x 16 x ln 2.
        self.assertAlmostEqual(c7["delta_mdl_nats"],
                               -3 * 16 * math.log(2), places=9)
        self.assertAlmostEqual(
            c7["delta_mdl_nats"],
            consolidate.HISTORICAL_CONTROL_K7_NATS, delta=0.005)
        # Corpus property, pinned as a tripwire: every instance
        # saves identically (8 tokens), so on THIS corpus the
        # delta-MDL trajectory is a function of prefix size only
        # and the two orders' trajectories coincide exactly. The
        # schedule is measured regardless; the benefit is not
        # claimed (see the increment's results report).
        self.assertEqual(s7["delta_mdl_nats"],
                         c7["delta_mdl_nats"])


class TestProvenance(PipelineFixture):
    def test_registration_into_copied_dag(self):
        with tempfile.TemporaryDirectory(
                prefix="consolidation-prov-", dir=REPO) as td:
            root = Path(td)
            dag_copy = root / "provenance.json"
            dag_copy.write_text((STORE / "provenance.json")
                                .read_text())
            rec_dir = root / "records"
            rec_dir.mkdir()
            schedule_record = {
                "insertion_order": self.pipe_a["insertion_order"],
                "scheduled_order": self.pipe_a["scheduled_order"],
                "control_order": self.pipe_a["control_order"],
                "scores": self.pipe_a["scores"]}
            schedule_path = rec_dir / \
                f"{consolidate.SCHEDULE_ID}.json"
            schedule_path.write_text(
                json.dumps(schedule_record, indent=1) + "\n")
            step_files = {}
            for lab in ("scheduled", "control"):
                for s in self.pipe_a["trajectories"][lab]:
                    step_files[(lab, s["k"])] = \
                        self.work_root / f"{lab}-k{s['k']}.json"
            consolidate.register_nodes(
                schedule_record, self.pipe_a["trajectories"],
                schedule_path, step_files, dag_path=dag_copy,
                params_path=consolidate.PARAMS_FILE)
            dag = json.loads(dag_copy.read_text())
            have = {a["id"] for a in dag["artifacts"]}
            expected = [consolidate.PARAMS_ID,
                        consolidate.SCHEDULE_ID] + \
                [consolidate.step_node_id(lab, s["k"])
                 for lab in ("scheduled", "control")
                 for s in self.pipe_a["trajectories"][lab]]
            for node_id in expected:
                self.assertIn(node_id, have)
            run_path = rec_dir / f"{consolidate.RUN_ID}.json"
            run_path.write_text(json.dumps(
                {"trajectories": self.pipe_a["trajectories"],
                 "verdict": "GATE PASSED (suite)"}, indent=1) + "\n")
            consolidate.register_run_record(
                run_path,
                {"trajectories": self.pipe_a["trajectories"],
                 "verdict": "GATE PASSED (suite)"},
                dag_path=dag_copy)
            dag = json.loads(dag_copy.read_text())
            self.assertIn(consolidate.RUN_ID,
                          {a["id"] for a in dag["artifacts"]})
            old = provenance.DAG_FILE
            provenance.DAG_FILE = dag_copy
            try:
                self.assertEqual(provenance.cmd_verify(), 0)
            finally:
                provenance.DAG_FILE = old


class TestRegressionBaselines(unittest.TestCase):
    """Leg 6's in-process part: the baselines the shell leg
    compares against are the store's recorded current state."""

    def test_baselines_are_the_recorded_state(self):
        self.assertEqual(consolidate.BASELINE["test_affect"]
                         ["ran"], 6)
        self.assertEqual(
            consolidate.BASELINE["test_affect"]["failures"],
            ["test_every_projection_in_dag_and_dag_verifies"])
        self.assertEqual(consolidate.BASELINE["test_surprise"],
                         {"ran": 10, "failures": []})
        self.assertEqual(consolidate.BASELINE["test_trust"],
                         {"ran": 16, "failures": []})


class TestGateRunOutRefusal(unittest.TestCase):
    """BL-30 N-3: the gate-run --out of the consolidate drivers
    (and filing/surprise, guarded identically) named its record
    target with no refusal — the BL-29 F-1 class in the sibling
    tools. The shared distill.out_refusal now guards the
    dispatch in main() before the gate runs. Run against a
    copied store: the attack refuses with exit 2 and the copy's
    memories stay byte-identical."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="consol-n3-"))
        self.copy = self.td / "store"
        shutil.copytree(
            STORE, self.copy,
            ignore=shutil.ignore_patterns("__pycache__"))
        self.mem0 = self.copy / "memories" / "mem_0.omni"
        self.before = hashlib.sha256(
            self.mem0.read_bytes()).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_gate_run_out_at_memory_refused(self):
        r = subprocess.run(
            [sys.executable, str(self.copy / "consolidate.py"),
             "gate-run", "--out", str(self.mem0)],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(
            hashlib.sha256(self.mem0.read_bytes()).hexdigest(),
            self.before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
