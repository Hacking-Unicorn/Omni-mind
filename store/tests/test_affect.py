#!/usr/bin/env python3
"""Pre-registered gate tests for store/affect.py (Increment 2).

Gate legs (registered before the first run; a failure on any leg
rejects the increment):
  1. determinism        — the gate scenario replayed twice yields
                          byte-identical canonical traces.
  2. projection soundness — dead-zone deltas project to 0; deltas
                          beyond the outer thresholds project to
                          +/-1; projection is monotonic in the
                          signal value.
  3. asymmetry          — a scripted adverse shock moves the slow
                          baseline, at the first drift step after
                          the shock, at least NEGATIVITY_ASYMMETRY_
                          RATIO x the mirror favourable shock
                          (the drift law measured where it applies:
                          identical post-decay gaps, opposite
                          directions). The cumulative displacement
                          over a full relaxation is also measured
                          and printed; it is expected to attenuate
                          below the rate ratio because the faster
                          drift closes its own gap sooner — that
                          attenuation is reported, not hidden.
  4. provenance         — registration honours its true contract:
                          into a DAG not yet containing the run,
                          register_run adds (and reports) the
                          parameters node, the run record, and one
                          node per projection; into a DAG already
                          containing the run — as the real DAG does
                          since this increment's own registration —
                          it adds and reports nothing (idempotent).
                          In both cases every projection is present
                          as a node and the DAG verifies via
                          provenance.py itself.
  5. no regression (in-process part) — fact_conflicts still judges
                          the Eve fixture as recorded (mother slot
                          contested, father slot agreed), and the
                          real provenance DAG still verifies. The
                          omnic-backed parts of the surface
                          (golden_walk, conflicts.py) are exercised
                          at shell level and reported in the
                          increment's results file.

Run: python3 store/tests/test_affect.py   (stdlib unittest)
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

PARAMS = affect.load_parameters()
SCENARIO = json.loads(
    (STORE / "fixtures" / "affect-scenario-gate.json").read_text())


def fresh_scenario():
    sc = json.loads(json.dumps(SCENARIO))
    return affect.resolve_adapter_steps(sc, PARAMS)


class TestDeterminism(unittest.TestCase):
    def test_replay_byte_identical(self):
        _r1, t1 = affect.run_scenario(fresh_scenario(), PARAMS)
        _r2, t2 = affect.run_scenario(fresh_scenario(), PARAMS)
        self.assertEqual(t1, t2)


class TestProjectionSoundness(unittest.TestCase):
    def sweep(self, name):
        layer = affect.AffectLayer(PARAMS)
        s = layer.signals[name]
        base = s["b"]
        dead = s["cfg"]["dead_zone"]
        outer = s["cfg"]["outer_threshold"]
        trits = []
        k = -48
        while k <= 48:
            s["x"] = base + k * 0.0078125
            p = layer.project(name)
            d = p["delta"]
            if abs(d) <= dead:
                self.assertEqual(p["trit"], 0,
                                 f"{name} dead-zone d={d}")
            if d > outer:
                self.assertEqual(p["trit"], 1,
                                 f"{name} beyond +outer d={d}")
            if d < -outer:
                self.assertEqual(p["trit"], -1,
                                 f"{name} beyond -outer d={d}")
            trits.append(p["trit"])
            k += 1
        self.assertEqual(trits, sorted(trits),
                         f"{name} projection not monotonic")

    def test_all_signals(self):
        for name in PARAMS["signals"]:
            self.sweep(name)


class TestAsymmetry(unittest.TestCase):
    def run_shock(self, impulse, steps_after=1):
        layer = affect.AffectLayer(PARAMS)
        s = layer.signals["trust_climate"]
        b0 = s["b"]
        layer.step([{"signal": "trust_climate", "impulse": impulse}])
        first = abs(s["b"] - b0)
        for _ in range(steps_after - 1):
            layer.step()
        return first, abs(s["b"] - b0)

    def test_adverse_moves_baseline_at_least_ratio(self):
        ratio = PARAMS["negativity_asymmetry"]["ratio"]
        adv_first, adv_full = self.run_shock(-0.25, steps_after=200)
        fav_first, fav_full = self.run_shock(+0.25, steps_after=200)
        measured = adv_first / fav_first
        print(f"\n[asymmetry] first-step displacement ratio: "
              f"{measured:.6f} (configured {ratio}); cumulative "
              f"200-step: adverse {adv_full:.6f}, favourable "
              f"{fav_full:.6f}, ratio {adv_full / fav_full:.4f}")
        self.assertGreaterEqual(measured, ratio * (1 - 1e-9))
        self.assertGreater(adv_full, fav_full)


class TestProvenance(unittest.TestCase):
    def _register(self, record, td, dag):
        rec_path = td / "affect-run-test.json"
        rec_path.write_text(json.dumps(record, indent=1) + "\n")
        dag_path = td / "provenance.json"
        dag_path.write_text(json.dumps(dag, indent=1) + "\n")
        added = affect.register_run(record, rec_path,
                                    dag_path=dag_path)
        return added, dag_path

    def _verify(self, dag_path):
        old = provenance.DAG_FILE
        provenance.DAG_FILE = dag_path
        try:
            return provenance.cmd_verify()
        finally:
            provenance.DAG_FILE = old

    def test_every_projection_in_dag_and_dag_verifies(self):
        record, _t = affect.run_scenario(fresh_scenario(), PARAMS)
        record["date"] = "2026-12-03"
        record["run_id"] = "affect-run-2026-12-03-gate-scenario"
        expected = {record["run_id"]} | {
            f"{record['run_id']}-{pid}"
            for pid in record["projections"]}
        real_dag = json.loads((STORE / "provenance.json").read_text())

        # Fresh registration: against a DAG not yet containing this
        # run, register_run adds the parameters node, the run record,
        # and one node per projection — and reports exactly those.
        with tempfile.TemporaryDirectory() as td:
            added, dag_path = self._register(record, Path(td),
                                             {"artifacts": []})
            self.assertEqual(set(added),
                             expected | {"affect-parameters-v1"})
            dag = json.loads(dag_path.read_text())
            ids = {a["id"] for a in dag["artifacts"]}
            for pid in record["projections"]:
                self.assertIn(f"{record['run_id']}-{pid}", ids)
            self.assertIn(record["run_id"], ids)
            self.assertEqual(self._verify(dag_path), 0)

        # Idempotency: the real DAG already contains this run (this
        # increment registered it), so re-registering against a copy
        # of the real DAG adds and reports nothing, every projection
        # is still present, and the copy still verifies.
        with tempfile.TemporaryDirectory() as td:
            added, dag_path = self._register(record, Path(td),
                                             real_dag)
            self.assertEqual(added, [])
            dag = json.loads(dag_path.read_text())
            ids = {a["id"] for a in dag["artifacts"]}
            for pid in record["projections"]:
                self.assertIn(f"{record['run_id']}-{pid}", ids)
            self.assertIn(record["run_id"], ids)
            self.assertEqual(self._verify(dag_path), 0)


class TestNoRegressionInProcess(unittest.TestCase):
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

    def test_real_dag_verifies(self):
        self.assertEqual(provenance.cmd_verify(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
