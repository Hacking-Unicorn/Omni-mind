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


if __name__ == "__main__":
    unittest.main()
