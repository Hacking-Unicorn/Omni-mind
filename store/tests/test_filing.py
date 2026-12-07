#!/usr/bin/env python3
"""The filing-by-arrangement gate as unittests (2026-12-03).

Legs a-d of the pre-registered gate (store/filing-parameters.json)
against the real store, plus the registration mechanics on a
copied DAG. Legs e (diff audit) and f (the recorded baseline
battery + DAG/scratch counts) are measured by the gate run; the
suite asserts the definitions they rely on (the allowed-diff set,
the branch-point counts). Run:
  python3 store/tests/test_filing.py
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent.parent
REPO = STORE_DIR.parent
sys.path.insert(0, str(STORE_DIR))

import distill  # noqa: E402
import filing  # noqa: E402
import subtree_consolidate as sc  # noqa: E402

EXPECTED_CENSUS = 36
EXPECTED_IDENTITIES = 51
EXPECTED_SHARED = {"neuron", "neuron5", "pid_output", "spread_of"}
CONTRIBUTION_NATS = 8 * distill.NATS_PER_WORD  # 88.722839111673


class TestCensusAndIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.index = filing.build_index(cls.scan)

    def test_census_counts(self):
        self.assertEqual(len(self.scan["artifacts"]), EXPECTED_CENSUS)
        self.assertEqual(len(self.index["subtrees"]),
                         EXPECTED_IDENTITIES)
        shared = {s["name"] for s in self.index["subtrees"].values()
                  if s["shared"]}
        self.assertEqual(shared, EXPECTED_SHARED)

    def test_index_inputs_are_the_census(self):
        inputs = {c["path"]: c["sha256"]
                  for c in self.index["inputs"]["census"]}
        actual = {rel: a["sha256"]
                  for rel, a in self.scan["artifacts"].items()}
        self.assertEqual(inputs, actual)
        self.assertTrue(self.index["derived"])
        self.assertFalse(self.index["authoritative"])


class TestLegADeterminism(unittest.TestCase):
    def test_build_twice_byte_identical(self):
        a = filing.derive_index(sc.scan_corpus())
        b = filing.derive_index(sc.scan_corpus())
        self.assertEqual(a, b)


class TestLegBRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = filing.build_index(sc.scan_corpus())

    def test_three_subtrees_recovered_exactly(self):
        for name, want in filing.EXPECTED_SUBTREES.items():
            got = next(s for s in self.index["subtrees"].values()
                       if s["name"] == name and s["shared"])
            self.assertEqual(got["carriers"], want["carriers"])
            self.assertEqual(got["body_token_count"],
                             want["body_token_count"])
            self.assertTrue(all(
                v == want["block_tokens"]
                for v in got["block_tokens_by_carrier"].values()))


class TestLegCMembership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.memb = filing.membership(cls.scan)
        cls.by_item = {e["item"]: e for e in cls.memb["entries"]}

    def test_record_reverified_and_lgg_matches(self):
        g = self.memb["generalization"]
        self.assertTrue(g["snapshot_reverified"])
        self.assertTrue(g["lgg_matches_record"])

    def test_eight_members_positive_and_matching(self):
        for mem in filing.EXPECTED_MEMBERS:
            e = self.by_item[f"store/memories/{mem}.omni"]
            self.assertTrue(e["instance"])
            self.assertEqual(e["contribution_tokens"], 8)
            self.assertEqual(e["contribution_nats"],
                             CONTRIBUTION_NATS)
            self.assertEqual(e["trit"], 1)

    def test_nonmembers_exactly_zero_with_reasons(self):
        for rel, e in self.by_item.items():
            if rel.startswith("store/memories/"):
                continue
            self.assertEqual(e["contribution_nats"], 0.0)
            self.assertEqual(e["trit"], 0)
            self.assertFalse(e["instance"])
            self.assertIsNotNone(e["reason"])

    def test_crosscheck_identity(self):
        cc = self.memb["crosscheck"]
        self.assertEqual(cc["net_tokens"], 5)
        self.assertEqual(cc["abstraction_tokens"], 59)
        self.assertLess(cc["float_residue_nats"], 1e-9)


class TestLegDRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = sc.scan_corpus()
        cls.index = filing.build_index(cls.scan)
        cls.memb = filing.memberships_by_item(
            filing.membership(cls.scan))

    def test_probes_equal_brute_force(self):
        for p in filing.probe_set(self.scan, self.index):
            if p["kind"] == "hash":
                got = {r["item"] for r in filing.query_by_hash(
                    self.index, p["hash"], self.memb)}
                want = filing.brute_force_by_hash(self.scan,
                                                  p["hash"])
            else:
                got = {r["item"] for r in filing.query_by_program(
                    self.index, p["text"], self.memb)}
                want = filing.brute_force_by_program(self.scan,
                                                     p["text"])
            self.assertEqual(got, want, f"probe {p['key']}")

    def test_fragment_probe_finds_only_neuron_carriers(self):
        text = filing.neuron_fragment_text(self.scan)
        got = {r["item"] for r in filing.query_by_program(
            self.index, text, self.memb)}
        self.assertEqual(got, set(
            filing.EXPECTED_SUBTREES["neuron"]["carriers"]))

    def test_every_result_carries_evidence(self):
        text = self.scan["artifacts"]["programs/agent.omni"]["text"]
        for r in filing.query_by_program(self.index, text,
                                         self.memb):
            self.assertTrue(r["shared_subtrees"])
            self.assertGreater(r["shared_mass"], 0)
            self.assertEqual(
                r["shared_mass"],
                sum(h["block_tokens_in_item"]
                    for h in r["shared_subtrees"]))
            self.assertTrue(r["memberships"])


class TestRegistrationMechanics(unittest.TestCase):
    def test_copied_dag_registration_idempotent(self):
        dag = json.loads(filing.DAG_FILE.read_text())
        dag["artifacts"] = [a for a in dag["artifacts"]
                            if not a["id"].startswith("filing-")]
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "provenance.json"
            copy.write_text(json.dumps(dag, indent=1) + "\n")
            added = filing.register_nodes(dag_path=copy)
            self.assertEqual(set(added),
                             {filing.INDEX_ID, filing.MEMBERSHIP_ID,
                              filing.PARAMS_ID})
            self.assertEqual(filing.register_nodes(dag_path=copy),
                             [])


class TestGateDefinitions(unittest.TestCase):
    def test_allowed_diff_and_branch_point_counts(self):
        self.assertIn("store/provenance.json",
                      filing.ALLOWED_DIFF_WITH_REGISTRATION)
        self.assertNotIn("store/provenance.json", filing.ALLOWED_DIFF)
        self.assertFalse(any(n.endswith(".omni")
                             for n in filing.ALLOWED_DIFF))
        self.assertEqual(filing.BRANCH_POINT_DAG_NODES, 126)
        self.assertEqual(filing.BRANCH_POINT_SCRATCH_NODES, 129)


def _tree_hashes(root):
    # __pycache__ is skipped: filing.py (unlike distill.py) does
    # not set dont_write_bytecode, so merely importing its
    # sibling modules litters the copy with .pyc files — the
    # BL-30 INFO note. The assertion here is about store
    # content, and the copytree that built the copy applies the
    # same ignore.
    out = {}
    for f in sorted(Path(root).rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            out[str(f.relative_to(root))] = \
                hashlib.sha256(f.read_bytes()).hexdigest()
    return out


class TestOutRefusalEndToEnd(unittest.TestCase):
    """BL-30 N-3: filing's --out arguments (build-index,
    membership, gate-run) had no refusal at all — `build-index
    --out memories/mem_0.omni` overwrote a marked memory with
    the index JSON. The shared distill.out_refusal (store
    containment + inode identity, records/ allowed as filing's
    record home) now guards all three before any work runs.
    Run against a copied store, the real store never a target:
    every attack refuses with exit 2, the copy byte-identical.
    """

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="filing-n3-"))
        self.copy = self.td / "store"
        shutil.copytree(
            STORE_DIR, self.copy,
            ignore=shutil.ignore_patterns("__pycache__"))
        self.before = _tree_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_filing(self, *argv):
        return subprocess.run(
            [sys.executable, str(self.copy / "filing.py"), *argv],
            capture_output=True, text=True)

    def assert_refused_and_untouched(self, r):
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(_tree_hashes(self.copy), self.before)

    def test_build_index_out_at_memory_refused(self):
        # Grok's N-3 invocation, verbatim shape.
        r = self.run_filing(
            "build-index", "--out",
            str(self.copy / "memories" / "mem_0.omni"))
        self.assert_refused_and_untouched(r)

    def test_membership_out_at_memory_refused(self):
        r = self.run_filing(
            "membership", "--out",
            str(self.copy / "memories" / "mem_0.omni"))
        self.assert_refused_and_untouched(r)

    def test_gate_run_out_at_memory_refused(self):
        r = self.run_filing(
            "gate-run", "--out",
            str(self.copy / "memories" / "mem_0.omni"))
        self.assert_refused_and_untouched(r)

    def test_build_index_out_hardlink_refused(self):
        alias = self.td / "alias.json"
        os.link(self.copy / "memories" / "mem_0.omni", alias)
        r = self.run_filing("build-index", "--out", str(alias))
        self.assert_refused_and_untouched(r)
        self.assertEqual(
            alias.read_bytes(),
            (self.copy / "memories" / "mem_0.omni").read_bytes())


if __name__ == "__main__":
    unittest.main()
