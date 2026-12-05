#!/usr/bin/env python3
"""Pre-registered gate tests for formation traces (Increment 6):
formation records its own surprise.

Gate legs (registered before the first run; a failure on any leg
rejects the increment; no retuning after seeing results):
  1. trace persisted and bound — a memory formed on a scratch
     store through the surprise gate has its trace record on
     disk, bound to its identity (memory field, memory SHA-256,
     DAG node parented on the memory, node hash = record bytes),
     carrying components / composite / threshold / projection /
     decision; the scratch DAG verifies.
  2. consolidation consumes the record — the new memory's
     schedule entry is tier 1 citing the trace node and
     schedules first by its recorded score; perturbing the
     recorded score in a throwaway copy moves it down the order
     (the scheduler reads, it does not recompute), and the
     perturbed copy's DAG verify fails naming the trace node.
  3. history untouched — the eight existing memories' fresh
     entries, orders, and pipeline trajectories reproduce
     Increment 5's recorded schedule and run exactly.
  4. determinism — two full scratch sequences produce
     byte-identical canonical cores.
  5. provenance — both scratch DAGs verify end-to-end with
     their trace nodes. (The real-DAG registration half is the
     gate run's, on GATE PASSED only.)
  6. no regression — in-process part here: the baselines and the
     fallback search list this increment must not disturb are
     pinned at their recorded state. The shell battery
     (consolidate.regression + test_consolidate) is the gate
     run's leg 6.

Run: python3 store/tests/test_formation_traces.py  (stdlib unittest)
"""

import sys
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STORE))

import consolidate  # noqa: E402
import formation_traces  # noqa: E402
import surprise  # noqa: E402


class ScratchFixture(unittest.TestCase):
    """Two full scratch sequences, run once and shared."""

    @classmethod
    def setUpClass(cls):
        cls.seq_a = formation_traces.scratch_sequence()
        cls.seq_b = formation_traces.scratch_sequence()


class TestLeg1TracePersisted(ScratchFixture):
    def test_trace_record_and_node(self):
        leg = self.seq_a["leg1_trace_persisted"]
        self.assertEqual(self.seq_a["mem_id"], "mem_9")
        self.assertEqual(leg["formation_verdict"], "FORMED")
        self.assertTrue(leg["trace_record_exists"])
        self.assertEqual(leg["trace_format"],
                         "omni-mind-formation-trace/1")
        self.assertEqual(leg["trace_memory_field"], "mem_9")
        self.assertTrue(leg["trace_memory_sha256_matches"])
        self.assertTrue(leg["components_match_decision"])
        self.assertTrue(leg["score_matches_decision"])
        self.assertTrue(leg["threshold_matches_projection"])
        self.assertTrue(leg["projection_matches_decision"])
        self.assertEqual(leg["decision_recorded"], "FORM")
        trace = self.seq_a["trace_record"]
        self.assertEqual(trace["components"],
                         {"shape_error": 1.0, "value_error": 0.0,
                          "behavior_error": 0.0})
        self.assertEqual(trace["surprise_score"], 1.0)
        self.assertEqual(trace["threshold"], 0.1875)
        self.assertTrue(leg["pass"], leg)

    def test_node_binding(self):
        leg = self.seq_a["leg1_trace_persisted"]
        self.assertTrue(leg["node_present"])
        self.assertEqual(leg["node_kind"], "formation-trace")
        self.assertEqual(leg["node_memory_field"], "mem_9")
        self.assertIn("mem_9", leg["node_parents"])
        self.assertIn("surprise-formation-mem_9",
                      leg["node_parents"])
        self.assertTrue(leg["node_hash_is_record_bytes"])


class TestLeg2Consumption(ScratchFixture):
    def test_tier1_citation_and_position(self):
        leg = self.seq_a["leg2_consumption"]
        self.assertEqual(leg["entry_origin"], "recorded-trace")
        self.assertEqual(leg["entry_score"], 1.0)
        self.assertEqual(leg["entry_cites_node"],
                         "formation-trace-mem_9")
        self.assertEqual(
            leg["entry_cites_artifact"],
            "store/records/formation-trace-mem_9-2026-12-03.json")
        self.assertEqual(leg["new_memory_position"], 0)
        self.assertEqual(leg["scheduled_order"][0], "mem_9")
        labels = leg["tier_labels"]
        self.assertEqual(labels["mem_9"], "recorded-trace")
        for mid in ("mem_0", "mem_1", "mem_3", "mem_4", "mem_5",
                    "mem_6", "mem_7", "mem_8"):
            self.assertEqual(labels[mid],
                             "computed-at-schedule-time", mid)
        self.assertTrue(leg["pass"], leg)

    def test_perturbation_moves_the_memory(self):
        leg = self.seq_a["leg2_consumption"]
        self.assertEqual(leg["perturbed_entry_score"], 0.0)
        self.assertEqual(leg["perturbed_entry_origin"],
                         "recorded-trace")
        self.assertTrue(leg["order_changed"])
        self.assertGreater(leg["perturbed_position"],
                           leg["new_memory_position"])
        # Consumption follows the record; integrity is the DAG's
        # verdict — the tampered copy fails verify, naming the
        # trace node.
        self.assertFalse(leg["perturbed_dag_verify_pass"])
        self.assertTrue(leg["perturbed_dag_names_trace_node"])


class TestLeg4Determinism(ScratchFixture):
    def test_cores_byte_identical(self):
        self.assertEqual(self.seq_a["core"], self.seq_b["core"])


class TestLeg5ScratchProvenance(ScratchFixture):
    def test_scratch_dags_verify(self):
        for seq in (self.seq_a, self.seq_b):
            leg = seq["leg5_scratch_dag"]
            self.assertTrue(leg["verify_pass"])
            self.assertTrue(leg["trace_node_present"])
            # Node count, re-registered 2026-12-04. Derivation
            # (counted from the store, not asserted): the scratch
            # DAG starts as a copy of the real DAG — 169 artifacts
            # in store/provenance.json — and form_gated appends
            # exactly three nodes per formation (the three
            # dag["artifacts"].append calls in store/surprise.py):
            # the formation record (id surprise-formation-<mem>,
            # kind formation-record), the memory itself (id <mem>,
            # kind memory), and the trace node (id
            # formation-trace-<mem>, kind formation-trace).
            # 169 + 1 + 1 + 1 = 172. Measured directly: a scratch
            # copy counts 169, and after one formation 172, the
            # added ids being surprise-formation-mem_9, mem_9,
            # formation-trace-mem_9. (The frozen 89 dated from
            # this test's increment, when the real DAG held 86.)
            # Re-registered 2026-12-05 for curriculum batch 2
            # (algebra & functions, module
            # store/modules/algebra-batch-2): the real DAG grew
            # 169 -> 209 (+1 batch node, +21 attempt records,
            # +18 lesson nodes, all registered by the module
            # gate), so the scratch count is 209 + 3 = 212 by
            # the same derivation.
            # Re-registered 2026-12-05 for the English reader
            # (branch build/english-reader): the real DAG grew
            # 209 -> 215 (+6 reader artifacts registered by the
            # reader's own runs: english-reader-parameters-v1,
            # english-corpus-v1, english-heldout-v1,
            # english-reader-claims-2026-12-05,
            # english-ingest-2026-12-05,
            # english-recover-2026-12-05), so the scratch count
            # is 215 + 3 = 218 by the same derivation.
            self.assertEqual(leg["node_count"], 218)
            self.assertTrue(leg["pass"])


class TestLeg3HistoryUntouched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.leg = formation_traces.leg3_reproduction()

    def test_entries_and_orders_reproduce_increment5(self):
        leg = self.leg
        self.assertTrue(leg["fresh_entries_match_recorded"], leg)
        self.assertTrue(leg["all_tier2"])
        self.assertTrue(leg["no_trace_found"])
        self.assertTrue(leg["scheduled_order_matches"])
        self.assertTrue(leg["control_order_matches"])
        self.assertTrue(leg["insertion_order_matches"])

    def test_pipeline_trajectories_reproduce_increment5(self):
        leg = self.leg
        self.assertTrue(leg["pipeline_scores_match"])
        self.assertTrue(leg["pipeline_orders_match"])
        self.assertTrue(leg["trajectories_match_recorded"])
        self.assertTrue(leg["pass"], leg)


class TestNoRegressionPins(unittest.TestCase):
    """Leg 6's in-process part: the recorded state this
    increment must not disturb."""

    def test_regression_baselines_unchanged(self):
        self.assertEqual(
            consolidate.BASELINE["test_affect"],
            {"ran": 6, "failures":
             ["test_every_projection_in_dag_and_dag_verifies"]})
        self.assertEqual(consolidate.BASELINE["test_surprise"],
                         {"ran": 10, "failures": []})
        self.assertEqual(consolidate.BASELINE["test_trust"],
                         {"ran": 16, "failures": []})

    def test_fallback_search_list_unchanged(self):
        self.assertEqual(
            [p for p, _ in consolidate.TRACE_SOURCES],
            ["records/formation-mem_*.json",
             "records/surprise-gate-run-2026-12-03.json",
             "records/affect-run-2026-12-03.json",
             "records/distill-run-2026-12-03.json",
             "records/distill-run-2026-12-03-grown.json",
             "records/source-trust-run-2026-12-03.json"])

    def test_trace_format_constant(self):
        self.assertEqual(surprise.TRACE_FORMAT,
                         "omni-mind-formation-trace/1")
        self.assertEqual(surprise.trace_node_id("mem_9"),
                         "formation-trace-mem_9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
