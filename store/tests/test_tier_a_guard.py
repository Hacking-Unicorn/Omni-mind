#!/usr/bin/env python3
"""Tier A guard regressions — race rung 4 (BL-35 F-A1).

Red's F-A1 plant, reproduced firsthand 2026-12-09: on a
toy store, both conflicts.py and fact_conflicts.py
overwrote a never-forget-marked mem_0 through a symlinked
--out-dir (rc 0, content replaced, marker surviving,
provenance verify then failing). The writers were bare
.write_text with zero guard calls.

These tests re-run the plant against the FIXED writers on
a full copy_store copy whose mem_0 is never-forget-marked,
in all three shapes —

  * a symlink planted at the run-record name,
  * a symlink planted at a minted child record's name,
  * the --out-dir itself a symlink into memories/ —

and require: exit code 2, the refusal named on stderr,
mem_0 byte-identical, and (for the child shape) nothing
written at all. Each plant is preceded by a clean control
run whose own minted list supplies the exact child name
planted — the plant cannot pass vacuously against a name
the tool would never compute. The fact-conflicts child
name is additionally pinned to the literal the BL-35
judge derived: fact-conflict-eve-ancestry-blend-value_fork
.json (the real hyphenated slug shape).
"""

import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
REPO = STORE.parent
sys.path.insert(0, str(STORE))

import surprise  # noqa: E402  (copy_store, the house fixture)

TODAY = datetime.date.today().isoformat()
ANCESTRY_CHILD = ("fact-conflict-eve-ancestry-blend-"
                  "value_fork.json")


def run_copy_tool(store_dir, script, *args):
    return subprocess.run(
        [sys.executable, str(Path(store_dir) / script), *args],
        capture_output=True, text=True)


def mem_hashes(store_dir):
    out = {}
    for f in sorted((Path(store_dir) / "memories").glob("*")):
        if f.is_file():
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


class TierABase(unittest.TestCase):

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(
            prefix="tier-a-guard-", dir=REPO))
        self.copy = surprise.copy_store(self.root)
        r = run_copy_tool(self.copy, "importance.py", "mark",
                          "mem_0", "--reason",
                          "tier-A guard regression (rung 4)")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.mem0 = self.copy / "memories" / "mem_0.omni"
        self.mem0_hash = hashlib.sha256(
            self.mem0.read_bytes()).hexdigest()
        self.all_hashes = mem_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def assert_mem0_untouched(self):
        self.assertEqual(
            hashlib.sha256(self.mem0.read_bytes()).hexdigest(),
            self.mem0_hash, "mem_0 was modified")
        self.assertEqual(mem_hashes(self.copy), self.all_hashes,
                         "a memory file changed")

    def assert_refused(self, r):
        self.assertEqual(r.returncode, 2,
                         f"expected rc 2, got {r.returncode}: "
                         f"{r.stdout} {r.stderr}")
        self.assertIn("refused", r.stderr)


class TestFactConflictsPlants(TierABase):

    def control_minted(self):
        out = self.root / "control-out"
        r = run_copy_tool(self.copy, "fact_conflicts.py",
                          "--out-dir", str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        record = json.loads(
            (out / f"fact-conflict-check-{TODAY}.json")
            .read_text())
        return [Path(p).name for p in record["minted"]]

    def test_control_run_succeeds_and_mints(self):
        minted = self.control_minted()
        self.assertIn(ANCESTRY_CHILD, minted)

    def test_record_name_plant_refused(self):
        self.control_minted()
        out = self.root / "plant-out"
        out.mkdir()
        link = out / f"fact-conflict-check-{TODAY}.json"
        link.symlink_to(self.mem0)
        r = run_copy_tool(self.copy, "fact_conflicts.py",
                          "--out-dir", str(out))
        self.assert_refused(r)
        self.assertTrue(link.is_symlink(),
                        "the plant was replaced, not refused")
        self.assert_mem0_untouched()

    def test_child_name_plant_refused(self):
        minted = self.control_minted()
        # The planted name IS the tool-computed name: it
        # comes from the control run's own minted list and
        # equals the judge-pinned literal slug shape.
        self.assertIn(ANCESTRY_CHILD, minted)
        out = self.root / "plant-out"
        cdir = out / "fact-conflicts"
        cdir.mkdir(parents=True)
        link = cdir / ANCESTRY_CHILD
        link.symlink_to(self.mem0)
        r = run_copy_tool(self.copy, "fact_conflicts.py",
                          "--out-dir", str(out))
        self.assert_refused(r)
        self.assertTrue(link.is_symlink())
        # Nothing was written at all: the refusal precedes
        # the first write, so no run record exists either.
        self.assertFalse(
            (out / f"fact-conflict-check-{TODAY}.json").exists())
        self.assert_mem0_untouched()

    def test_out_dir_plant_refused(self):
        link = self.root / "out-link"
        link.symlink_to(self.copy / "memories")
        r = run_copy_tool(self.copy, "fact_conflicts.py",
                          "--out-dir", str(link))
        self.assert_refused(r)
        self.assert_mem0_untouched()


class TestConflictsPlants(TierABase):

    def force_conflict(self):
        """Flip the store's 0->1 edge to -1 in the COPY's
        links.txt: the program says +1, so case (0,1) must
        conflict and the child conflict-0-1.json must be
        minted. Asserts the flip really happened."""
        links = self.copy / "links.txt"
        lines = links.read_text().splitlines()
        flipped = ["0 1 -1" if ln.split() == ["0", "1", "1"]
                   else ln for ln in lines]
        self.assertIn("0 1 -1", flipped,
                      "the 0 1 1 edge line was not found")
        links.write_text("\n".join(flipped) + "\n")

    def control_minted(self):
        self.force_conflict()
        out = self.root / "control-out"
        r = run_copy_tool(self.copy, "conflicts.py",
                          "--out-dir", str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        record = json.loads(
            (out / f"conflict-check-{TODAY}.json").read_text())
        return [Path(p).name for p in record["minted"]]

    def test_control_run_succeeds_and_mints(self):
        self.assertIn("conflict-0-1.json", self.control_minted())

    def test_record_name_plant_refused(self):
        out = self.root / "plant-out"
        out.mkdir()
        link = out / f"conflict-check-{TODAY}.json"
        link.symlink_to(self.mem0)
        r = run_copy_tool(self.copy, "conflicts.py",
                          "--out-dir", str(out))
        self.assert_refused(r)
        self.assertTrue(link.is_symlink(),
                        "the plant was replaced, not refused")
        self.assert_mem0_untouched()

    def test_child_name_plant_refused(self):
        minted = self.control_minted()
        # The planted name IS the tool-computed name, from
        # the control run's own minted list.
        self.assertIn("conflict-0-1.json", minted)
        out = self.root / "plant-out"
        cdir = out / "conflicts"
        cdir.mkdir(parents=True)
        link = cdir / "conflict-0-1.json"
        link.symlink_to(self.mem0)
        r = run_copy_tool(self.copy, "conflicts.py",
                          "--out-dir", str(out))
        self.assert_refused(r)
        self.assertTrue(link.is_symlink())
        self.assertFalse(
            (out / f"conflict-check-{TODAY}.json").exists())
        self.assert_mem0_untouched()

    def test_out_dir_plant_refused(self):
        link = self.root / "out-link"
        link.symlink_to(self.copy / "memories")
        r = run_copy_tool(self.copy, "conflicts.py",
                          "--out-dir", str(link))
        self.assert_refused(r)
        self.assert_mem0_untouched()


if __name__ == "__main__":
    unittest.main()
