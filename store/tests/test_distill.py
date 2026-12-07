#!/usr/bin/env python3
"""distill abstraction-name safety — attack wave 1 fix rung 2,
find F8.

The wave showed `--abstraction-name "../../w2-canary/pwn"`
writing the candidate source and its compiled bytecode OUTSIDE
the scratch tree (path traversal through a name that becomes a
file stem in three directories), then dying on an uncaught
FileNotFoundError in the regression-copy step. The name is an
Omni function name and an include target as well as a file stem,
so the fix validates it as a bare identifier before any write,
and confines every name-derived path to its directory by
construction. These tests pin:

  the grammar (identifiers pass; separators, dot-segments,
      absolute paths, dots, spaces, empty names refuse);
  the confinement helper (a bare filename resolves inside; a
      traversal filename raises);
  end-to-end in a copied store: the wave's canary case refuses
      with exit 2 before the work directory is even created,
      nothing lands outside the tree, and a valid-name baseline
      run still executes the gate with the store's memories/
      byte-identical afterwards (distill cannot touch an
      original — Caleb's never-replace rule at this layer).

BL-27 F-1 (HIGH), pinned by the second half of this file: the
regression step rmtree's work/"store" before rebuilding it, so
`--work <repo root>` used to delete the live store itself and
crash in copytree. distill now refuses — before any write — a
--work that is the live store, an ancestor of it, a directory
inside it, or a non-empty directory it did not create (its own
scratch carries a marker and may be re-entered). The end-to-end
tests run the BL-27 invocation against a copied store and hash
the copy's whole tree before and after.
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
sys.path.insert(0, str(STORE))

import distill  # noqa: E402


class TestAbstractionNameGrammar(unittest.TestCase):
    def test_valid_names(self):
        for name in ("pack_mem", "a", "_x9", "Mem_0", "p"):
            self.assertTrue(distill.valid_abstraction_name(name),
                            name)

    def test_refused_names(self):
        for name in ("../../w2-canary/pwn", "a/b", "a\\b", "..",
                     ".", "", "/abs/path", "a.b", "a b", "9abc",
                     "a-b", "../pwn"):
            self.assertFalse(distill.valid_abstraction_name(name),
                             name)


class TestConfinedFile(unittest.TestCase):
    def test_bare_filename_resolves_inside(self):
        with tempfile.TemporaryDirectory() as td:
            p = distill.confined_file(td, "pack_mem.omni")
            self.assertEqual(p.parent, Path(td).resolve())
            self.assertEqual(p.name, "pack_mem.omni")

    def test_traversal_filename_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                distill.confined_file(td, "../../w2-canary/pwn.omni")


def mem_hashes(store_dir):
    out = {}
    for f in sorted((store_dir / "memories").glob("*")):
        if f.is_file():
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


class TestDistillEndToEnd(unittest.TestCase):
    """The wave's canary case and a valid-name baseline, run
    against a copied store (the real store is never a target)."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-f8-"))
        self.copy = self.td / "store"
        shutil.copytree(
            STORE, self.copy,
            ignore=shutil.ignore_patterns("__pycache__"))
        self.before = mem_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_distill(self, *extra):
        return subprocess.run(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--work", str(self.td / "work"),
             "--out", str(self.td / "record.json"), *extra],
            capture_output=True, text=True)

    def test_traversal_name_refused_before_any_write(self):
        r = self.run_distill("--abstraction-name",
                             "../../w2-canary/pwn")
        self.assertEqual(r.returncode, 2)
        self.assertIn("not a bare identifier", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        # Refused before the work directory was created, and no
        # file landed anywhere under the scratch root.
        self.assertFalse((self.td / "work").exists())
        landed = [p for p in self.td.rglob("pwn*")]
        self.assertEqual(landed, [])
        self.assertEqual(mem_hashes(self.copy), self.before)

    def test_valid_name_baseline_run_and_originals_untouched(self):
        r = self.run_distill()
        self.assertIn(r.returncode, (0, 1))
        self.assertNotIn("Traceback", r.stderr)
        rec = json.loads((self.td / "record.json").read_text())
        self.assertIn(rec["verdict"], (1, -1))
        self.assertEqual(
            rec["candidate"]["abstraction"]["name"], "pack_mem")
        # The never-replace invariant at this layer: a full gate
        # run leaves every original byte-identical.
        self.assertEqual(mem_hashes(self.copy), self.before)


def tree_hashes(root):
    out = {}
    for f in sorted(Path(root).rglob("*")):
        if f.is_file():
            out[str(f.relative_to(root))] = \
                hashlib.sha256(f.read_bytes()).hexdigest()
    return out


class TestWorkDirRefusal(unittest.TestCase):
    """The F1 guard's shapes, unit-level (BL-27)."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-f1-unit-"))
        self.store = self.td / "repo" / "store"
        self.store.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_store_itself_refused(self):
        self.assertIsNotNone(
            distill.work_dir_refusal(self.store, self.store))

    def test_ancestor_refused(self):
        self.assertIsNotNone(
            distill.work_dir_refusal(self.td / "repo", self.store))
        self.assertIsNotNone(
            distill.work_dir_refusal(self.td, self.store))

    def test_inside_store_refused(self):
        inner = self.store / "scratch"
        inner.mkdir()
        self.assertIsNotNone(
            distill.work_dir_refusal(inner, self.store))

    def test_foreign_nonempty_refused(self):
        foreign = self.td / "foreign"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("precious")
        self.assertIsNotNone(
            distill.work_dir_refusal(foreign, self.store))

    def test_fresh_empty_and_stamped_accepted(self):
        self.assertIsNone(
            distill.work_dir_refusal(self.td / "fresh", self.store))
        empty = self.td / "empty"
        empty.mkdir()
        self.assertIsNone(
            distill.work_dir_refusal(empty, self.store))
        stamped = self.td / "stamped"
        (stamped / "candidate").mkdir(parents=True)
        (stamped / distill.WORK_MARKER).write_text("x")
        self.assertIsNone(
            distill.work_dir_refusal(stamped, self.store))


class TestWorkDirEndToEnd(unittest.TestCase):
    """BL-27 F-1 end-to-end: the repo-root invocation and its
    sibling shapes, run against a copied store (the real store is
    never a target). Every refusal must land before any write,
    with the copy's whole tree byte-identical afterwards."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-f1-"))
        self.copy = self.td / "store"
        shutil.copytree(
            STORE, self.copy,
            ignore=shutil.ignore_patterns("__pycache__"))
        self.before = tree_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_attack(self, work):
        return subprocess.run(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--work", str(work),
             "--out", str(self.td / "record.json")],
            capture_output=True, text=True)

    def assert_refused_and_untouched(self, r):
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertTrue(self.copy.is_dir())
        self.assertEqual(tree_hashes(self.copy), self.before)

    def test_repo_root_work_refused_store_byte_identical(self):
        # The BL-27 invocation itself: --work is the store's
        # parent, so work/store was the store.
        self.assert_refused_and_untouched(self.run_attack(self.td))

    def test_store_itself_work_refused(self):
        self.assert_refused_and_untouched(self.run_attack(self.copy))

    def test_foreign_nonempty_work_refused(self):
        foreign = self.td / "foreign"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("precious")
        self.assert_refused_and_untouched(self.run_attack(foreign))
        self.assertEqual((foreign / "keep.txt").read_text(),
                         "precious")


if __name__ == "__main__":
    unittest.main()
