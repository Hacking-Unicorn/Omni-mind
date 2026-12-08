#!/usr/bin/env python3
"""provenance load-error handling — attack wave 1 fix rung 2,
find F14.

The wave found a duplicate node id escaping verify's error
handling: load_dag raised and cmd_verify never caught it, so
verify died with a traceback instead of a verdict in its own
FAIL format. The fix catches DAG load errors in both commands:
the refusal is principled — a FAIL line naming the defect, the
standard summary, exit 1 (trit 0: not verified, with the reason
on record) — never an unhandled exception. A minimal valid DAG
still verifies, pinning that the catch did not swallow the
happy path.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent


def make_repo(tmp, artifacts):
    """A scratch repo layout: repo/store/provenance.py (copied)
    + repo/store/provenance.json (the given artifacts)."""
    repo = Path(tmp) / "repo"
    sdir = repo / "store"
    sdir.mkdir(parents=True)
    shutil.copy(STORE / "provenance.py", sdir / "provenance.py")
    (sdir / "provenance.json").write_text(json.dumps(
        {"format": "omni-mind-provenance/1",
         "artifacts": artifacts}, indent=1))
    return sdir


def node(nid, file, sha):
    return {"artifact": {"file": file}, "id": nid, "kind": "memory",
            "parents": [], "produced_by": {"run": "test"},
            "sha256": sha}


class TestDuplicateNodeId(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="prov-f14-")
        self.sdir = make_repo(self.td, [node("dup", "store/x", "00"),
                                        node("dup", "store/x", "11")])

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_prov(self, *argv):
        return subprocess.run(
            [sys.executable, str(self.sdir / "provenance.py"),
             *argv], capture_output=True, text=True)

    def test_verify_refuses_in_fail_format(self):
        r = self.run_prov("verify")
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL graph: duplicate node id 'dup'",
                      r.stdout)
        self.assertIn("provenance verify: 1 failure(s)", r.stdout)
        self.assertNotIn("Traceback", r.stderr)

    def test_ancestry_refuses_without_traceback(self):
        r = self.run_prov("ancestry", "dup")
        self.assertEqual(r.returncode, 1)
        self.assertIn("duplicate node id 'dup'", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class TestValidDagStillVerifies(unittest.TestCase):
    def test_minimal_dag_verifies(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = make_repo(td, [])
            blob = sdir / "blob.txt"
            blob.write_bytes(b"provenance\n")
            sha = hashlib.sha256(b"provenance\n").hexdigest()
            (sdir / "provenance.json").write_text(json.dumps(
                {"format": "omni-mind-provenance/1",
                 "artifacts": [node("n1", "store/blob.txt", sha)]},
                indent=1))
            r = subprocess.run(
                [sys.executable, str(sdir / "provenance.py"),
                 "verify"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("all 1 nodes verified", r.stdout)


class TestVerifyScalesLinearly(unittest.TestCase):
    """Attack wave 1, F9 (fix rung 4): verify's structural check
    re-walked ancestry() once per node with no memoization, so
    diamond-heavy DAGs cost ~2x per layer (L=20: ~12 s; L=30
    extrapolates to hours) and the real 215-node DAG cost ~50 s on
    this box. The fix is one memoised pass (graph_defect): every
    node entered once. These tests pin the two halves of the rung's
    contract — the verdicts are byte-identical to the old walk's
    (the cycle and unknown-parent pins below pass against the
    pre-fix code too; they are identity pins, not new behaviour),
    and the cost is linear (the deep-diamond stress)."""

    # Post-fix, the L=30 stress below measures ~0.1-0.2 s on this
    # box; the pre-fix walk extrapolates to ~3 hours at its measured
    # ~2x/layer. 20 s is ~100x headroom over the linear time and
    # ~500x under the exponential one: generous to the box, fatal
    # to any regression back to per-path walks.
    STRESS_BOUND_S = 20.0
    STRESS_LAYERS = 30

    def run_prov(self, sdir, *argv):
        return subprocess.run(
            [sys.executable, str(sdir / "provenance.py"), *argv],
            capture_output=True, text=True)

    @staticmethod
    def tnode(nid, fname, parents, content):
        return {"artifact": {"file": f"store/{fname}"}, "id": nid,
                "kind": "test", "parents": parents,
                "produced_by": {"run": "test"},
                "sha256": hashlib.sha256(content).hexdigest()}

    def build(self, td, nodes, files):
        sdir = make_repo(td, nodes)
        for name, content in files.items():
            (sdir / name).write_bytes(content)
        # make_repo wrote the DAG already; files land beside it.
        return sdir

    def test_cycle_verdict_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = b"alpha artifact\n", b"beta artifact\n"
            sdir = self.build(td, [
                self.tnode("a", "a.txt", ["b"], a),
                self.tnode("b", "b.txt", ["a"], b)],
                {"a.txt": a, "b.txt": b})
            r = self.run_prov(sdir, "verify")
            self.assertEqual(r.returncode, 1)
            self.assertIn("FAIL graph: cycle in provenance graph "
                          "at 'a'", r.stdout)
            self.assertIn("provenance verify: 1 failure(s)",
                          r.stdout)
            self.assertNotIn("Traceback", r.stderr)

    def test_unknown_parent_verdict_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = b"alpha artifact\n", b"beta artifact\n"
            sdir = self.build(td, [
                self.tnode("a", "a.txt", [], a),
                self.tnode("b", "b.txt", ["ghost"], b)],
                {"a.txt": a, "b.txt": b})
            r = self.run_prov(sdir, "verify")
            self.assertEqual(r.returncode, 1)
            self.assertIn("FAIL b: parent 'ghost' is not a node",
                          r.stdout)
            self.assertIn("FAIL graph: unknown node id 'ghost'",
                          r.stdout)
            self.assertIn("provenance verify: 2 failure(s)",
                          r.stdout)
            self.assertNotIn("Traceback", r.stderr)

    def test_real_dag_verifies(self):
        dag = json.loads((STORE / "provenance.json").read_text())
        n = len(dag["artifacts"])
        r = subprocess.run(
            [sys.executable, str(STORE / "provenance.py"), "verify"],
            cwd=STORE.parent, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = r.stdout.strip().splitlines()
        self.assertEqual(
            lines[-1],
            f"provenance verify: all {n} nodes verified, "
            f"graph is a DAG")
        self.assertEqual(
            sum(1 for ln in lines if ln.startswith("ok   ")), n)

    def test_deep_diamond_within_bound(self):
        # The wave's construction, verbatim shape: 2-wide x L
        # layers, each node parented on both nodes of the prior
        # layer — the maximal shared-ancestry case.
        with tempfile.TemporaryDirectory() as td:
            nodes, files, prev = [], {}, []
            for layer in range(self.STRESS_LAYERS):
                cur = []
                for side in range(2):
                    fname = f"n{layer}_{side}.txt"
                    content = f"layer {layer} side {side}\n".encode()
                    files[fname] = content
                    nid = f"n{layer}_{side}"
                    nodes.append(self.tnode(nid, fname, list(prev),
                                            content))
                    cur.append(nid)
                prev = cur
            sdir = self.build(td, nodes, files)
            t0 = time.time()
            r = self.run_prov(sdir, "verify")
            dt = time.time() - t0
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn(
                f"all {2 * self.STRESS_LAYERS} nodes verified",
                r.stdout)
            self.assertLess(
                dt, self.STRESS_BOUND_S,
                f"verify of a {self.STRESS_LAYERS}-layer diamond "
                f"took {dt:.1f}s (bound {self.STRESS_BOUND_S}s) — "
                f"the per-path walk is back")


class TestMarkerConsistency(unittest.TestCase):
    """BL-30 N-4 (b): verify detects never-forget marker
    tampering. The marker lives on the memory's provenance
    node, outside the content its hash covers — so the hash
    pass alone verifies a stripped or forged marker clean.
    These fixtures build scratch DAGs whose hashes are all
    honest; only the marker state varies."""

    DATE = "2026-12-03"
    MARKER = {"marked_by": "explicit", "date": DATE,
              "basis": {"reason": "test"}}

    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="prov-marker-")
        self.repo = Path(self.td) / "repo"
        self.sdir = self.repo / "store"
        (self.sdir / "memories").mkdir(parents=True)
        (self.sdir / "records").mkdir()
        shutil.copy(STORE / "provenance.py",
                    self.sdir / "provenance.py")
        self.mem_bytes = b"stored token stream\n"
        (self.sdir / "memories" / "mem_1.omni").write_bytes(
            self.mem_bytes)
        self.mem_sha = hashlib.sha256(
            self.mem_bytes).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def write_dag(self, artifacts):
        (self.sdir / "provenance.json").write_text(json.dumps(
            {"format": "omni-mind-provenance/1",
             "artifacts": artifacts}, indent=1))

    def mem_node(self, marker="ABSENT", parents=()):
        n = {"artifact": {"file": "store/memories/mem_1.omni"},
             "id": "mem_1", "kind": "memory",
             "parents": list(parents),
             "produced_by": {"run": "test"},
             "sha256": self.mem_sha}
        if marker != "ABSENT":
            n["important"] = marker
        return n

    def record_node(self, nid, kind, rel, record, parents=(),
                    extra=None):
        p = self.repo / rel
        p.write_text(json.dumps(record, indent=1))
        n = {"artifact": {"file": rel}, "id": nid, "kind": kind,
             "parents": list(parents),
             "produced_by": {"run": "test"},
             "sha256": hashlib.sha256(
                 p.read_bytes()).hexdigest()}
        if extra:
            n.update(extra)
        return n

    def formation_node(self, marker):
        return self.record_node(
            "formation-mem_1", "formation-record",
            "store/records/formation-mem_1.json",
            {"memory": "mem_1", "important": marker})

    def marking_node(self, marker):
        return self.record_node(
            "importance-marking-mem_1", "importance-marking",
            "store/records/importance-marking-mem_1.json",
            {"memory": "mem_1", "marker": marker,
             "memory_sha256": self.mem_sha},
            parents=["mem_1"], extra={"memory": "mem_1"})

    def verify(self):
        return subprocess.run(
            [sys.executable, str(self.sdir / "provenance.py"),
             "verify"], capture_output=True, text=True)

    def test_unmarked_memory_verifies(self):
        self.write_dag([self.mem_node()])
        r = self.verify()
        self.assertEqual(r.returncode, 0, r.stdout[-400:])

    def test_formation_backed_marker_verifies(self):
        self.write_dag([
            self.formation_node(self.MARKER),
            self.mem_node(marker=self.MARKER,
                          parents=["formation-mem_1"])])
        r = self.verify()
        self.assertEqual(r.returncode, 0, r.stdout[-400:])

    def test_marking_backed_marker_verifies(self):
        self.write_dag([self.mem_node(marker=self.MARKER),
                        self.marking_node(self.MARKER)])
        r = self.verify()
        self.assertEqual(r.returncode, 0, r.stdout[-400:])

    def test_stripped_formation_marker_fails(self):
        # Red's shape: the formation record still carries the
        # marker; the memory node's copy was deleted by hand.
        self.write_dag([
            self.formation_node(self.MARKER),
            self.mem_node(parents=["formation-mem_1"])])
        r = self.verify()
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL mem_1", r.stdout)
        self.assertIn("stripped", r.stdout)
        self.assertNotIn("Traceback", r.stderr)

    def test_stripped_marking_marker_fails(self):
        self.write_dag([self.mem_node(),
                        self.marking_node(self.MARKER)])
        r = self.verify()
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL mem_1", r.stdout)
        self.assertIn("stripped", r.stdout)

    def test_forged_marker_fails(self):
        # A marker typed onto the node by hand, backed by no
        # record at all.
        self.write_dag([self.mem_node(marker=self.MARKER)])
        r = self.verify()
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL mem_1", r.stdout)
        self.assertIn("not backed", r.stdout)

    def test_mismatched_marker_fails(self):
        other = dict(self.MARKER, date="2026-12-04")
        self.write_dag([self.mem_node(marker=self.MARKER),
                        self.marking_node(other)])
        r = self.verify()
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL mem_1", r.stdout)
        self.assertIn("not backed", r.stdout)

    def test_malformed_marker_fails(self):
        broken = {"marked_by": "explicit", "date": self.DATE}
        self.write_dag([
            self.formation_node(broken),
            self.mem_node(marker=broken,
                          parents=["formation-mem_1"])])
        r = self.verify()
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL mem_1", r.stdout)
        self.assertIn("malformed", r.stdout)


if __name__ == "__main__":
    unittest.main()
