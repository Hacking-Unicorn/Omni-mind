#!/usr/bin/env python3
"""Pre-registered gate tests for trust-weighted adjudication:
trust begins to vote — carefully.

What is being gated: store/adjudicate.py emits, for every
contested item of the Eve check record, an ADVISORY leaning — a
trust-weighted balance per side (Increment 4 ledger states) and a
trit against the dead-zone frozen in
store/adjudicate-parameters.json. A leaning never modifies a
fact_conflicts verdict; the contradiction object remains the
truth of record.

PRE-REGISTRATION — expected directions, stated before the first
adjudication run, derived BY HAND from Increment 4's published
trust table (report-time x: Family History 0.727108, Operational
Enhancements 0.727108, Personal History 0.575580, Memory Bank
0.575580, Character Profile 0.541685, Deployment Master 0.461322,
Journals 0.265625, Crafting Log 0.265625, Master Index 0.117796;
dead-zone 0.125; measurement weight 1.0):

  mother x ancestry (value_fork) — expect FR/CZ.
    FR/CZ balance 0.541685+0.727108+0.265625+0.461322 = 1.995740;
    CZ/RU 0.575580+0.265625+0.575580 = 1.416759. More sources
    (4 vs 3), the corpus's highest-trust source (Family History)
    on the FR/CZ side, the Journals contributing equally to both
    sides (they cancel), and the Eve review's generational
    reading independently favoring FR/CZ as the earlier
    generation. (Brief leg 3: pass/fail on this expectation.)
  eye_color (value_fork) — expect hazel-green.
    gray-amber 0.541685+0.461322 = 1.003007; hazel-green
    0.575580+0.727108+0.575580 = 1.878267: three sources incl.
    a highest-trust one against two mid-trust ones.
  bust_size (value_fork) — expect 28A.
    28A = 2.881275 over five sources; 30B = 0.265625, the lone
    Crafting Log outlier. The widest margin in the fixture.
  file_count (claim_vs_measurement) — expect 45.
    The Index's 33 weighs at its trust, 0.117796; the measured
    45 weighs at the registered measurement weight, 1.0.
    (Brief leg 2: pass/fail — the leaning must go against the
    Index.)
  ancestry_blend (value_fork) — expect Japanese/Czech.
    0.727108 (Operational Enhancements) vs 0.575580 (Memory
    Bank): margin 0.151528, the closest call in the fixture —
    barely over the 0.125 dead-zone. Registered as a lean, with
    its closeness on the record.
  mother x ancestry (index_misattribution) — expect the
    document's side (FR/CZ). The Index's attribution weighs at
    0.117796; Family History's own assertion at 0.727108.
    (Brief leg 2: pass/fail — the leaning must favor the
    document over the index that misdescribed it.)

Gate legs (registered before the first run; no retuning after
seeing results — a parameter or expectation change requires
logging and re-registration):
  1. no verdict mutation — adjudication does not mutate its
     input record; every adjudicated slot stays contested at
     trit 0; a fresh fact_conflicts run reproduces the
     committed record's slots and attributions exactly; the
     check record's file bytes are unchanged across the gate
     run (the CLI asserts the hash).
  2. the Index items lean correctly (pass/fail, above).
  3. the ancestry fork matches its stated expectation
     (pass/fail, above), with balances reported.
  4. adversarial measurement (REPORT-ONLY, no pass/fail) — one
     source at the Family History state vs two at the Master
     Index state, through the weighing core unchanged; the
     measurement is recorded, its direction is NOT asserted.
  5. determinism — two full adjudications byte-identical.
  6. provenance — every leaning is a DAG node and the DAG
     verifies (copied-DAG pattern in this suite; the real-DAG
     registration is the gate run's, on GATE PASSED only).
  7. no regression (shell battery; the baseline below) — the
     other surfaces at their recorded state.

Scoping, registered: legs 2 and 3 are the brief's pass/fail
directional legs. The remaining items' expectations are scored
in the run record's expectation_scorecard and reported hit or
miss as they land; a miss there is a named finding, not a
rejection. The scorecard's accuracy (every entry recomputed
from the leanings) IS asserted in this suite.

Leg-7 baseline, measured at the branch point
(build/formation-traces @ 20fd610, before this increment):
  test_affect 5/6 — sole failure the known disclosed
    state-sensitive provenance case (Increment 2's).
  test_trust 16/16. test_consolidate 12/12.
  test_surprise: 8 runnable tests pass; TestNoRegression
    setUpClass errors — a date-boundary artifact (its
    hard-coded GATE_DATE 2026-12-03 vs the sandbox clock at
    2026-12-04 UTC; conflicts.py names its output by system
    date). Pre-existing and environmental.
  test_formation_traces 10/11 — sole failure
    test_scratch_dags_verify (scratch node count 90 vs the
    frozen 89: the real DAG grew by Increment 6's own run
    registration after the expectation was frozen — the same
    disclosed state-sensitivity class as Increment 2's case).
  Real DAG: 87 nodes, verifies. Check record sha256
    ac4db434454cf5ae1bb3904d89e76c3fbbc9e01b5b451dfe879d3b7f53555613.

Run: python3 store/tests/test_adjudicate.py  (stdlib unittest)
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STORE))

import adjudicate  # noqa: E402
import affect  # noqa: E402
import fact_conflicts  # noqa: E402
import provenance  # noqa: E402
import trust  # noqa: E402

CHECK_RECORD = STORE / "records" / "fact-conflict-check-2026-12-03.json"
FIXTURE = STORE / "fixtures" / "eve-facts.json"

# The registration, duplicated from adjudicate.EXPECTATIONS on
# purpose: the two must agree, and the suite asserts that they do.
EXPECTED = {
    ("Eve's mother", "ancestry", "value_fork"): "French & Czech",
    ("Eve", "eye_color", "value_fork"): "hazel-green",
    ("Eve", "bust_size", "value_fork"): "28A",
    ("Eve Companion Knowledge Base", "file_count",
     "claim_vs_measurement"): 45,
    ("Eve", "ancestry_blend", "value_fork"): "Japanese/Czech",
    ("Eve's mother", "ancestry", "index_misattribution"):
        "French & Czech",
}


def load_all():
    record = json.loads(CHECK_RECORD.read_text())
    ledger, _ = trust.replay(record, affect.load_parameters(),
                             trust.load_trust_parameters())
    return record, ledger, adjudicate.load_adjudicate_parameters()


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.ledger, cls.params = load_all()
        cls.leanings, cls.states = adjudicate.adjudicate_record(
            cls.record, cls.ledger, cls.params)
        cls.adversarial = adjudicate.adversarial_measurement(
            cls.ledger, cls.params)
        cls.by_key = {
            (b["slot"]["subject"], b["slot"]["attribute"],
             b["item_kind"]): b for b in cls.leanings}


class TestWeightingCore(unittest.TestCase):
    def setUp(self):
        self.params = adjudicate.load_adjudicate_parameters()
        self.states = {"trusted": {"x": 0.75, "baseline": 0.5,
                                   "omega": 1.0, "trit": 1},
                       "weak": {"x": 0.7, "baseline": 0.5,
                                "omega": 1.0, "trit": 0}}

    def test_dead_zone_suppresses_a_small_gap(self):
        sides = [{"value": "a", "role": "assertion", "claims": [
                      {"id": "x1", "source": "trusted",
                       "kind": "assertion"}]},
                 {"value": "b", "role": "assertion", "claims": [
                      {"id": "x2", "source": "weak",
                       "kind": "assertion"}]}]
        core = adjudicate.weigh_sides(sides, self.states,
                                      self.params)
        self.assertAlmostEqual(core["margin"], 0.05)
        self.assertEqual(core["leaning_trit"], 0)
        self.assertIsNone(core["favored_value"])

    def test_measurement_weighs_at_the_registered_weight(self):
        sides = [{"value": "asserted", "role": "assertion",
                  "claims": [{"id": "x1", "source": "trusted",
                              "kind": "assertion"}]},
                 {"value": "measured", "role": "assertion",
                  "claims": [{"id": "x2", "source": "the run",
                              "kind": "measurement"}]}]
        core = adjudicate.weigh_sides(sides, self.states,
                                      self.params)
        balances = {s["value"]: s["balance"] for s in core["sides"]}
        self.assertEqual(balances["measured"], 1.0)
        self.assertEqual(core["favored_value"], "measured")

    def test_a_split_source_contributes_to_both_sides(self):
        sides = [{"value": "a", "role": "assertion", "claims": [
                      {"id": "x1", "source": "weak",
                       "kind": "assertion"}]},
                 {"value": "b", "role": "assertion", "claims": [
                      {"id": "x2", "source": "weak",
                       "kind": "assertion"}]}]
        core = adjudicate.weigh_sides(sides, self.states,
                                      self.params)
        self.assertEqual([s["balance"] for s in core["sides"]],
                         [0.7, 0.7])
        self.assertEqual(core["leaning_trit"], 0)


class TestGateLegs(Fixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.results, _, cls.adversarial, cls.card = \
            adjudicate.gate_legs(cls.record, cls.ledger, cls.params)

    def test_leg1_in_process(self):
        self.assertTrue(self.results[1]["pass"],
                        self.results[1]["measured"])

    def test_leg2_index_items(self):
        self.assertTrue(self.results[2]["pass"],
                        self.results[2]["measured"])

    def test_leg3_ancestry(self):
        self.assertTrue(self.results[3]["pass"],
                        self.results[3]["measured"])

    def test_leg5_determinism(self):
        self.assertTrue(self.results[5]["pass"],
                        self.results[5]["measured"])

    def test_expectations_agree_with_the_module(self):
        self.assertEqual(EXPECTED, adjudicate.EXPECTATIONS)

    def test_scorecard_is_complete_and_accurate(self):
        self.assertEqual(len(self.card), 6)
        for entry in self.card:
            body = self.by_key[(entry["slot"]["subject"],
                                entry["slot"]["attribute"],
                                entry["item_kind"])]
            self.assertEqual(entry["measured_favored"],
                             body["favored_value"])
            self.assertEqual(entry["expected_favored"],
                             EXPECTED[(entry["slot"]["subject"],
                                       entry["slot"]["attribute"],
                                       entry["item_kind"])])
            self.assertEqual(entry["hit"],
                             entry["measured_favored"]
                             == entry["expected_favored"])

    def test_every_leaning_is_labeled_advisory(self):
        for body in self.leanings:
            self.assertIn("NOT a verdict", body["label"])
            self.assertIn("remains contested", body["semantics"])
            self.assertEqual(body["slot_trit"], 0)
            self.assertTrue(body["conflict_id"])
            self.assertTrue(body["trust_states_used"])


class TestNoVerdictMutation(Fixture):
    def test_input_record_not_mutated(self):
        before = adjudicate.canonical(self.record)
        adjudicate.adjudicate_record(self.record, self.ledger,
                                     self.params)
        self.assertEqual(adjudicate.canonical(self.record), before)

    def test_fresh_fact_conflicts_reproduces_the_record(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            rc = None
            for _attempt in range(3):
                try:
                    rc = fact_conflicts.main(
                        ["--fixture", str(FIXTURE),
                         "--out-dir", str(out)])
                    break
                except OSError:
                    continue
            self.assertEqual(rc, 0)
            fresh = json.loads(
                next(out.glob("fact-conflict-check-*.json"))
                .read_text())
        for field in ("slots", "attributions"):
            self.assertEqual(adjudicate.canonical(fresh[field]),
                             adjudicate.canonical(self.record[field]),
                             field)
        self.assertEqual(fresh["claims"], self.record["claims"])
        self.assertEqual(fresh["conflicts"],
                         self.record["conflicts"])


class TestAdversarial(Fixture):
    def test_the_measurement_is_complete_and_faithful(self):
        adv = self.adversarial
        balances = {s["value"]: s["balance"] for s in adv["sides"]}
        fh_x = self.states[trust.FAMILY_HISTORY]["x"]
        idx_x = self.states[trust.INDEX]["x"]
        # Machinery fidelity only: the recorded balances are the
        # construction's balances. Which way the leaning lands is
        # report-only and deliberately not asserted here.
        self.assertEqual(
            balances["asserted-by-one-trusted-source"], fh_x)
        self.assertEqual(
            balances["asserted-by-two-untrusted-sources"], 2 * idx_x)
        self.assertEqual(adv["high_trust_x"], fh_x)
        self.assertEqual(adv["low_trust_x_each"], idx_x)
        self.assertIn(adv["leaning_trit"], (-1, 0, 1))
        self.assertTrue(adv["construction"])


class TestProvenance(Fixture):
    def test_registration_into_a_copied_dag(self):
        run = adjudicate.build_run_record(
            self.leanings, self.adversarial,
            "store/records/fact-conflict-check-2026-12-03.json",
            "2026-12-03", "trust-adjudication-run-2026-12-03",
            self.record, scorecard=adjudicate.scorecard(self.leanings))
        want = {"trust-adjudication-parameters-v1",
                "trust-adjudication-run-2026-12-03"} | {
            f"trust-adjudication-run-2026-12-03-{b['id']}"
            for b in self.leanings}
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rec_path = td / "trust-adjudication-run-2026-12-03.json"
            rec_path.write_text(json.dumps(run, indent=1) + "\n")
            dag_path = td / "provenance.json"
            dag_path.write_text((STORE / "provenance.json")
                                .read_text())
            before = {a["id"] for a in json.loads(
                dag_path.read_text())["artifacts"]}
            added = adjudicate.register_run(run, rec_path,
                                            dag_path=dag_path)
            dag = json.loads(dag_path.read_text())
            have = {a["id"] for a in dag["artifacts"]}
            # Presence + verify in both states (the Increment 4
            # alignment): against a pre-registration DAG the run's
            # nodes are added; against a post-registration DAG,
            # register_run correctly adds nothing new.
            self.assertTrue(want <= have)
            if not (want & before):
                self.assertEqual(set(added), want)
            old = provenance.DAG_FILE
            provenance.DAG_FILE = dag_path
            try:
                rc = provenance.cmd_verify()
            finally:
                provenance.DAG_FILE = old
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
