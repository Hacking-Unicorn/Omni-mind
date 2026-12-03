#!/usr/bin/env python3
"""Pre-registered gate tests for store/surprise.py (Increment 3):
prediction-error (surprise) as the law of memory formation.

Gate legs (registered before the first run; a failure on any leg
rejects the increment):
  1. no-form for the predictable — an in-family candidate (value 60
     at the known varying position) scores 0, projects trit 0, and
     does NOT form: the store is byte-identical after the decision.
  2. form for the surprising — a candidate with a second varying
     position ((1 + 1) rewritten as (2 + 0): three literal holes vs
     mem_0, not an instance of the adopted LGG, behaviorally the
     family golden 1602 at ctx 0 and 5) scores 1, projects trit +1,
     and forms through all of form.py's legs (compile, golden,
     written-file re-verify, golden_walk, provenance; the format
     leg's measurement is recorded as the surprise witness).
  3. determinism — the same candidate sequence scored twice gives
     identical scores and decisions.
  4. no regression — the bypassed formation path reproduces
     mem_4..mem_8 byte-for-byte from the pre-formation store state;
     golden_walk, conflicts, fact_conflicts and the affect gate
     surface are unchanged. (Exercised via surprise.regression(),
     the shell-level pattern of Increment 2.)
  5. provenance — every decision (form and no-form) is a DAG node
     carrying score, threshold and projection, and the DAG
     verifies.

Plus scoring unit tests: each metric component fires independently
(shape / value-range / behavior).

Run: python3 store/tests/test_surprise.py   (stdlib unittest)
"""

import sys
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STORE))

import distill  # noqa: E402
import form  # noqa: E402
import surprise  # noqa: E402

OMNIC = distill.Omnic()
MODEL = surprise.family_model(STORE)


class TestScoringComponents(unittest.TestCase):
    def test_predictable_scores_zero(self):
        text, spec = surprise.candidate_a(MODEL["fam"])
        dec = surprise.decide(MODEL, text, spec, OMNIC)
        s = dec["score"]
        self.assertEqual((s["shape_error"], s["value_error"],
                          s["behavior_error"], s["score"]),
                         (0.0, 0.0, 0.0, 0.0))
        self.assertTrue(s["lgg_instance"])
        self.assertEqual(dec["affect"]["projection"]["trit"], 0)
        self.assertEqual(dec["decision"], "NO-FORM")

    def test_shape_component_fires_alone(self):
        text, spec = surprise.candidate_b(MODEL["fam"])
        dec = surprise.decide(MODEL, text, spec, OMNIC)
        s = dec["score"]
        self.assertEqual(s["shape_error"], 1.0)
        self.assertEqual(s["hole_count"], 3)
        self.assertFalse(s["lgg_instance"])
        self.assertEqual(s["value_error"], 0.0)
        self.assertEqual(s["behavior_error"], 0.0)
        self.assertEqual(dec["affect"]["projection"]["trit"], 1)
        self.assertEqual(dec["decision"], "FORM")

    def test_value_component_fires_alone(self):
        text = form.construct(9, "range probe", 500, MODEL["fam"],
                              surprise.GATE_DATE)
        dec = surprise.decide(MODEL, text,
                              {"key": "probe", "value": 500}, OMNIC)
        s = dec["score"]
        self.assertEqual(s["shape_error"], 0.0)
        self.assertEqual(s["value_error"], 1.0)
        self.assertEqual(s["behavior_error"], 0.0)
        self.assertEqual(s["score"], 1.0)

    def test_behavior_component_fires(self):
        text = form.construct(9, "ctx probe", 60, MODEL["fam"],
                              surprise.GATE_DATE)
        text = text.replace("+ ctx * 0;", "+ ctx * 1;")
        dec = surprise.decide(MODEL, text,
                              {"key": "probe", "value": 60}, OMNIC)
        self.assertEqual(dec["score"]["behavior_error"], 1.0)
        self.assertEqual(dec["score"]["score"], 1.0)


class TestGateSequence(unittest.TestCase):
    """Legs 1, 2, 3, 5 — the scratch sequence, run once and shared."""

    @classmethod
    def setUpClass(cls):
        cls.ev = surprise.gate_sequence()

    def test_leg1_no_form(self):
        leg = self.ev["leg1_no_form"]
        self.assertEqual(leg["decision"]["decision"], "NO-FORM")
        self.assertEqual(leg["decision"]["score"]["score"], 0.0)
        self.assertTrue(leg["store_byte_identical_after_decision"])
        self.assertTrue(leg["pass"])

    def test_leg2_form(self):
        leg = self.ev["leg2_form"]
        self.assertEqual(leg["decision"]["decision"], "FORM")
        self.assertEqual(leg["decision"]["score"]["score"], 1.0)
        f = leg["formation"]
        self.assertEqual(f["verdict"], "FORMED")
        self.assertEqual(f["leg_compile"]["bc_words"], 62)
        self.assertTrue(f["leg_regression"]["golden_walk"]["all_pass"])
        self.assertEqual(f["leg_regression"]["direct_activation"], 60)
        self.assertTrue(f["leg_provenance"]["pass"])
        self.assertIsNotNone(leg["mem_9_source"])
        self.assertIn("(2 + 0)", leg["mem_9_source"])
        self.assertTrue(leg["pass"])

    def test_leg3_determinism(self):
        leg = self.ev["leg3_determinism"]
        self.assertTrue(leg["candidate_a_cores_identical"])
        self.assertTrue(leg["candidate_b_cores_identical"])
        self.assertTrue(leg["pass"])

    def test_leg5_provenance(self):
        leg = self.ev["leg5_provenance"]
        self.assertEqual(len(leg["decision_nodes_added"]), 2)
        self.assertTrue(leg["scratch_dag_verify"]["pass"])
        self.assertTrue(leg["original_memories_byte_identical"])
        self.assertTrue(leg["pass"])


class TestNoRegression(unittest.TestCase):
    """Leg 4 — shell-level surfaces, via surprise.regression()."""

    @classmethod
    def setUpClass(cls):
        cls.reg = surprise.regression()

    def test_formation_reproduction(self):
        r = self.reg["formation_reproduction"]
        for n in (4, 5, 6, 7, 8):
            self.assertTrue(r["formed"][f"mem_{n}"]["match"],
                            f"mem_{n} hash mismatch")
        self.assertEqual(r["dag_node_counts"], [14, 16, 18, 20, 22])
        self.assertTrue(r["pass"])

    def test_surfaces(self):
        self.assertTrue(self.reg["golden_walk"]["pass"])
        c = self.reg["conflicts"]
        self.assertTrue(c["pass"],
                        f"conflicts: {c['cases']} cases, "
                        f"{c['conflicts_found']} conflicts, "
                        f"identical={c['runs_identical']}")
        self.assertEqual(c["cases"], 64)
        self.assertEqual(c["conflicts_found"], 0)
        self.assertTrue(self.reg["fact_conflicts"]["pass"],
                        self.reg["fact_conflicts"]["differing_keys"])
        self.assertTrue(self.reg["affect_tests"]["pass"],
                        self.reg["affect_tests"]["disclosed_finding"])
        self.assertTrue(self.reg["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
