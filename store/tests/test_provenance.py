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


if __name__ == "__main__":
    unittest.main()
