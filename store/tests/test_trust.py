#!/usr/bin/env python3
"""Pre-registered gate tests for store/trust.py (Increment 4:
source-trust dynamics).

Gate legs (registered BEFORE the first run; a failure on any leg
rejects the increment; no parameter is retuned after seeing
results without logging the change and re-registering):

  1. ordering (Eve replay) — after replaying the committed Eve
     check record, the Master Index's trust sits materially below
     the Family History document's: trit(Index) = -1,
     trit(Family History) = +1, and x(Family History) - x(Index)
     >= 0.25. (The Index carries a contradiction_loss on the file
     count plus a misattribution; Family History asserted the
     consensus side on both its slots and was misdescribed.)
  2. asymmetry — mirror impulses (+/-0.25) on fresh sources: the
     first-step baseline displacement under damage is at least
     NEGATIVITY_ASYMMETRY_RATIO x the displacement under repair
     (Increment 2's method: the drift law measured where it
     applies; expected exactly 3.0 in dyadic arithmetic).
  3. scar — an identical corroboration event restores strictly
     less trust (delta-x over the repair step) on a twice-damaged
     source than on a never-damaged one; the twice-damaged
     source's Omega at repair time is exactly 2.0 and its
     effective repair impulse is exactly half the fresh source's.
  4. self-contradiction — the Journals (both sides of the mother
     slot) land strictly between a clean source and the Index:
     x(Family History) > x(Journals) > x(Index), with
     x(Journals) - x(Index) >= 0.05; Omegas are exactly
     1.0 / 1.5 / 2.0 for Family History / Journals / Index;
     trit(Family History) = +1.
  5. determinism — the Eve replay is byte-identical across two
     runs (events, transition canonicals, final source table).
  6. provenance — registering a replay into a COPY of the real
     DAG adds the parameters node, the run node, and one node
     per transition; every transition id is present and the
     copied DAG verifies via provenance.py itself.
  7. no regression (in-process part) — fact_conflicts still
     judges the Eve fixture exactly as recorded, and the real
     provenance DAG still verifies. The shell-level parts
     (the full store test surface against its captured baseline,
     including Increment 2's known state-sensitive 5/6) are
     exercised outside this suite and reported in the
     increment's results file.

Run: python3 store/tests/test_trust.py   (stdlib unittest)
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STORE))

import affect  # noqa: E402
import provenance  # noqa: E402
import trust  # noqa: E402

AFFECT_PARAMS = affect.load_parameters()
TRUST_PARAMS = trust.load_trust_parameters()
CHECK_RECORD = json.loads(
    (STORE / "records" / "fact-conflict-check-2026-12-03.json")
    .read_text())

INDEX = trust.INDEX
FAMILY_HISTORY = trust.FAMILY_HISTORY
JOURNALS = trust.JOURNALS
CRAFTING_LOG = "Eve - Custom Lingerie Design & Horology Crafting Log"
MEASUREMENT_SOURCE = "Recursive Drive folder listing, measured by this run"


def events_by_source(events):
    by = {}
    for ev in events:
        by.setdefault(ev["source"], []).append(ev["event"])
    return by


class TestEventDerivation(unittest.TestCase):
    """The event model, pinned against the Eve fixture's record."""

    @classmethod
    def setUpClass(cls):
        cls.events = trust.events_from_check_record(CHECK_RECORD)
        cls.by_source = events_by_source(cls.events)

    def test_event_count(self):
        self.assertEqual(len(self.events), 24)

    def test_index_sequence(self):
        self.assertEqual(self.by_source[INDEX],
                         ["contradiction_loss", "misattribution",
                          "corroboration"])

    def test_journals_single_self_contradiction(self):
        self.assertEqual(self.by_source[JOURNALS],
                         ["self_contradiction"])

    def test_family_history_clean(self):
        self.assertEqual(self.by_source[FAMILY_HISTORY],
                         ["corroboration", "corroboration"])

    def test_crafting_log_single_loss(self):
        self.assertEqual(self.by_source[CRAFTING_LOG],
                         ["contradiction_loss"])

    def test_blend_slot_yields_no_events(self):
        for ev in self.events:
            slot = ev["cause"].get("slot", {})
            self.assertNotEqual(
                (slot.get("subject"), slot.get("attribute")),
                ("Eve", "ancestry_blend"))

    def test_measurement_source_has_no_events(self):
        self.assertNotIn(MEASUREMENT_SOURCE, self.by_source)


class GateLegs(unittest.TestCase):
    """Legs 1-5 share one gate_legs run."""

    @classmethod
    def setUpClass(cls):
        cls.results, cls.ledger, cls.events = trust.gate_legs(
            CHECK_RECORD, AFFECT_PARAMS, TRUST_PARAMS)

    def test_leg1_ordering(self):
        r = self.results[1]
        print(f"\n[leg1] {json.dumps(r['measured'], sort_keys=True)}")
        self.assertTrue(r["pass"])

    def test_leg2_asymmetry(self):
        r = self.results[2]
        print(f"\n[leg2] {json.dumps(r['measured'], sort_keys=True)}")
        self.assertTrue(r["pass"])

    def test_leg3_scar(self):
        r = self.results[3]
        print(f"\n[leg3] {json.dumps(r['measured'], sort_keys=True)}")
        self.assertTrue(r["pass"])

    def test_leg4_self_contradiction(self):
        r = self.results[4]
        print(f"\n[leg4] {json.dumps(r['measured'], sort_keys=True)}")
        self.assertTrue(r["pass"])

    def test_leg5_determinism(self):
        r = self.results[5]
        print(f"\n[leg5] {json.dumps(r['measured'], sort_keys=True)}")
        self.assertTrue(r["pass"])


class TestLeg6Provenance(unittest.TestCase):
    def test_registration_into_dag_copy(self):
        ledger, events = trust.replay(CHECK_RECORD, AFFECT_PARAMS,
                                      TRUST_PARAMS)
        record = trust.build_run_record(
            ledger, events, "store/records/"
            "fact-conflict-check-2026-12-03.json", "2026-12-03",
            "source-trust-run-2026-12-03", CHECK_RECORD)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rec_path = td / "source-trust-run-test.json"
            rec_path.write_text(json.dumps(record, indent=1) + "\n")
            dag_path = td / "provenance.json"
            dag_path.write_text((STORE / "provenance.json")
                                .read_text())
            before = {a["id"] for a in json.loads(
                dag_path.read_text())["artifacts"]}
            added = trust.register_run(record, rec_path,
                                       dag_path=dag_path)
            # The leg as registered: every node PRESENT in the
            # copy and the copy verifies. When the copied DAG did
            # not yet contain this run (the pre-registration
            # state), registration must also have ADDED all of
            # them; against a post-registration DAG, register_run
            # is idempotent and correctly adds nothing. (The
            # stricter added-list-only assertion is the exact
            # state-sensitivity Increment 3 disclosed in
            # Increment 2's provenance test; this suite asserts
            # the leg as worded instead.)
            if record["run_id"] not in before:
                self.assertIn("source-trust-parameters-v1", added)
                self.assertIn(record["run_id"], added)
                for tid in record["transitions"]:
                    self.assertIn(f"{record['run_id']}-{tid}", added)
            dag = json.loads(dag_path.read_text())
            ids = {a["id"] for a in dag["artifacts"]}
            self.assertIn("source-trust-parameters-v1", ids)
            self.assertIn(record["run_id"], ids)
            for tid in record["transitions"]:
                self.assertIn(f"{record['run_id']}-{tid}", ids)
            old = provenance.DAG_FILE
            provenance.DAG_FILE = dag_path
            try:
                rc = provenance.cmd_verify()
            finally:
                provenance.DAG_FILE = old
            self.assertEqual(rc, 0)


class TestLeg7NoRegressionInProcess(unittest.TestCase):
    def test_fact_conflicts_fixture_verdicts_unchanged(self):
        import fact_conflicts
        fixture = json.loads(
            (STORE / "fixtures" / "eve-facts.json").read_text())
        slots = fact_conflicts.slot_table(fixture["claims"])
        verdicts = {}
        for (subj, attr), claims in slots.items():
            state, trit, _v = fact_conflicts.judge_slot(claims)
            verdicts[(subj, attr)] = (state, trit)
        self.assertEqual(verdicts[("Eve's mother", "ancestry")],
                         ("contested", 0))
        self.assertEqual(verdicts[("Eve's father", "ancestry")],
                         ("agreed", 1))
        self.assertEqual(verdicts[("Eve", "eye_color")],
                         ("contested", 0))
        self.assertEqual(verdicts[("Eve", "bust_size")],
                         ("contested", 0))
        self.assertEqual(verdicts[("Eve", "ancestry_blend")],
                         ("contested", 0))
        self.assertEqual(
            verdicts[("Eve Companion Knowledge Base", "file_count")],
            ("contested", 0))

    def test_real_dag_verifies(self):
        self.assertEqual(provenance.cmd_verify(), 0)


class TestAnnotation(unittest.TestCase):
    """The read-side wiring: contested slots carry source trust;
    verdicts are untouched."""

    def test_annotated_record(self):
        ledger, _events = trust.replay(CHECK_RECORD, AFFECT_PARAMS,
                                       TRUST_PARAMS)
        annotated = trust.annotate_record(CHECK_RECORD, ledger)
        by_slot = {(s["subject"], s["attribute"]): s
                   for s in annotated["slots"]}
        mother = by_slot[("Eve's mother", "ancestry")]
        self.assertEqual(mother["state"], "contested")
        self.assertEqual(mother["trit"], 0)
        sides = mother["source_trust"]["by_value"]
        self.assertEqual(set(sides),
                         {"French & Czech", "Czech & Russian"})
        fh = [e for e in sides["French & Czech"]
              if e["source"] == FAMILY_HISTORY]
        self.assertEqual(fh[0]["trust_trit"], 1)
        # The agreed control slot is not annotated (contested only).
        father = by_slot[("Eve's father", "ancestry")]
        self.assertNotIn("source_trust", father)
        # The original record was not mutated.
        orig = {(s["subject"], s["attribute"]): s
                for s in CHECK_RECORD["slots"]}
        self.assertNotIn("source_trust",
                         orig[("Eve's mother", "ancestry")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
