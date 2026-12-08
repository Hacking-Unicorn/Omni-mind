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

BL-29 F-1 + F-2 (both HIGH), pinned by the last section of this
file: --out had no guard at all (a record written straight over
an original memory), and the work-dir marker was a bare file
anyone could touch into a crafted directory whose candidate/
was symlinked at the live memories, so the candidate writes
rewrote originals in place on a REJECT run. distill now refuses
an --out that resolves inside the store, validates the stamp
as a record bound to the directory's resolved path (a bare or
transplanted stamp no longer suffices), and verifies every
write-through subdirectory resolves inside the work directory
— all before any write. Grok's repro shapes are the tests.

BL-30 N-1 (HIGH) + N-3 (MEDIUM), pinned by the last section of
this file: the BL-29 guards resolve paths, but a HARDLINK has
no path-level signature — a plant in candidate/ or bc/ under
an innocent name, or an --out hardlink outside the store, is
the same inode as a live memory, and in-place writes rewrote
a marked memory three ways on REJECT runs. distill now
refuses an --out whose inode identity is any store file's
(out_refusal's identity clause — shared with filing.py and
the consolidate drivers for their --out arguments, N-3), and
every write distill itself performs lands in a fresh inode:
pre-existing entries at write paths are unlinked, never
opened, and the file is created O_EXCL (fresh_write_text /
prepare_fresh_target). Grok's hardlink shapes are the tests.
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
        distill.stamp_work_dir(stamped)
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


class TestWorkStamp(unittest.TestCase):
    """BL-29 F-2, unit level: the stamp is a record bound to the
    directory, not a bare file. A touched marker, arbitrary text,
    or a stamp transplanted from another directory must all fail
    validation; only distill's own stamp for that directory
    passes."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-stamp-"))
        self.store = self.td / "repo" / "store"
        self.store.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def nonempty(self, name):
        d = self.td / name
        (d / "candidate").mkdir(parents=True)
        return d

    def test_own_stamp_valid(self):
        d = self.nonempty("own")
        distill.stamp_work_dir(d)
        self.assertTrue(distill.valid_stamp(d))
        self.assertIsNone(distill.work_dir_refusal(d, self.store))

    def test_bare_touched_marker_refused(self):
        d = self.nonempty("bare")
        (d / distill.WORK_MARKER).write_text("")
        self.assertFalse(distill.valid_stamp(d))
        self.assertIsNotNone(
            distill.work_dir_refusal(d, self.store))

    def test_arbitrary_text_marker_refused(self):
        d = self.nonempty("text")
        (d / distill.WORK_MARKER).write_text(
            "distill scratch directory; created by distill.py\n")
        self.assertFalse(distill.valid_stamp(d))
        self.assertIsNotNone(
            distill.work_dir_refusal(d, self.store))

    def test_transplanted_stamp_refused(self):
        a = self.nonempty("a")
        distill.stamp_work_dir(a)
        b = self.nonempty("b")
        (b / distill.WORK_MARKER).write_text(
            (a / distill.WORK_MARKER).read_text())
        self.assertFalse(distill.valid_stamp(b))
        self.assertIsNotNone(
            distill.work_dir_refusal(b, self.store))


class TestWorkWriteRefusal(unittest.TestCase):
    """BL-29 F-2, unit level: a write-through subdirectory that
    resolves outside the work directory refuses; plain dirs and
    an inward-pointing symlink pass."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-write-"))
        self.work = self.td / "work"
        self.work.mkdir()
        self.outside = self.td / "outside"
        self.outside.mkdir()

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_absent_and_plain_dirs_accepted(self):
        self.assertIsNone(distill.work_write_refusal(self.work))
        (self.work / "candidate").mkdir()
        (self.work / "bc").mkdir()
        self.assertIsNone(distill.work_write_refusal(self.work))

    def test_symlinked_candidate_refused(self):
        (self.work / "candidate").symlink_to(
            self.outside, target_is_directory=True)
        self.assertIsNotNone(distill.work_write_refusal(self.work))

    def test_symlinked_bc_and_store_refused(self):
        for name in ("bc", "store"):
            w = self.td / f"work-{name}"
            w.mkdir()
            (w / name).symlink_to(self.outside,
                                  target_is_directory=True)
            self.assertIsNotNone(distill.work_write_refusal(w),
                                 name)

    def test_inward_symlink_accepted(self):
        inner = self.work / "real-candidate"
        inner.mkdir()
        (self.work / "candidate").symlink_to(
            inner, target_is_directory=True)
        self.assertIsNone(distill.work_write_refusal(self.work))


class TestOutRefusal(unittest.TestCase):
    """BL-29 F-1, unit level: an --out resolving to the store
    itself or anything inside it refuses; outside targets and
    None pass; a symlink that lands in the store refuses by
    where it lands."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-out-"))
        self.store = self.td / "repo" / "store"
        (self.store / "memories").mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_store_and_inside_refused(self):
        for target in (self.store,
                       self.store / "memories" / "mem_0.omni",
                       self.store / "scratch-record.json",
                       self.store / "sub" / ".." / "record.json"):
            self.assertIsNotNone(
                distill.out_refusal(target, self.store), target)

    def test_outside_and_none_accepted(self):
        self.assertIsNone(
            distill.out_refusal(self.td / "record.json",
                                self.store))
        self.assertIsNone(distill.out_refusal(None, self.store))

    def test_symlink_into_store_refused(self):
        link = self.td / "link"
        link.symlink_to(self.store / "memories",
                        target_is_directory=True)
        self.assertIsNotNone(
            distill.out_refusal(link / "mem_0.omni", self.store))


class TestBL29EndToEnd(unittest.TestCase):
    """BL-29 F-1 + F-2 end-to-end, Grok's repro shapes against a
    copied store: every attack refuses with exit 2 before any
    write, the copy's whole tree byte-identical afterwards; and
    a legitimately stamped work directory still re-enters."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-bl29-"))
        self.copy = self.td / "store"
        shutil.copytree(
            STORE, self.copy,
            ignore=shutil.ignore_patterns("__pycache__"))
        self.before = tree_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_distill(self, work, out):
        return subprocess.run(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--work", str(work), "--out", str(out)],
            capture_output=True, text=True)

    def assert_refused_and_untouched(self, r):
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(tree_hashes(self.copy), self.before)

    def test_out_at_memory_file_refused(self):
        # Grok's F-1 invocation: the record would replace the
        # original mem_0 source.
        out = self.copy / "memories" / "mem_0.omni"
        r = self.run_distill(self.td / "work", out)
        self.assert_refused_and_untouched(r)

    def test_out_inside_store_nonmemory_refused(self):
        out = self.copy / "scratch-record.json"
        r = self.run_distill(self.td / "work", out)
        self.assert_refused_and_untouched(r)
        self.assertFalse(out.exists())

    def test_forged_marker_symlinked_candidate_refused(self):
        # Grok's F-2 invocation: a bare touched marker plus
        # candidate/ symlinked at the live memories.
        work = self.td / "attack"
        work.mkdir()
        (work / distill.WORK_MARKER).write_text("")
        (work / "candidate").symlink_to(
            self.copy / "memories", target_is_directory=True)
        out = self.td / "record.json"
        r = self.run_distill(work, out)
        self.assert_refused_and_untouched(r)
        self.assertFalse(out.exists())

    def test_valid_stamp_symlinked_candidate_refused(self):
        # The stamp is genuine; the symlink escape must still
        # refuse, on the containment check alone.
        work = self.td / "attack2"
        work.mkdir()
        distill.stamp_work_dir(work)
        (work / "candidate").symlink_to(
            self.copy / "memories", target_is_directory=True)
        out = self.td / "record.json"
        r = self.run_distill(work, out)
        self.assert_refused_and_untouched(r)
        self.assertIn("resolves outside", r.stderr)
        self.assertFalse(out.exists())

    def test_stamped_reentry_still_works(self):
        work = self.td / "work"
        out = self.td / "record.json"
        for _ in range(2):
            r = self.run_distill(work, out)
            self.assertIn(r.returncode, (0, 1))
            self.assertNotIn("Traceback", r.stderr)
            rec = json.loads(out.read_text())
            self.assertIn(rec["verdict"], (1, -1))
        self.assertTrue(distill.valid_stamp(work))
        self.assertEqual(tree_hashes(self.copy), self.before)


class TestOutRefusalIdentity(unittest.TestCase):
    """BL-30 N-1, unit level: the identity clause of
    out_refusal. An existing target that IS a store file under
    a different name (a hardlink alias) refuses wherever it
    sits; a store file at its own path passes only when the
    caller named that exact file in allow_files (BL-31 M1 —
    the allowance is one file, never a directory); hardlinks
    to non-store files are not the store's business."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-ident-"))
        self.store = self.td / "repo" / "store"
        (self.store / "memories").mkdir(parents=True)
        (self.store / "records").mkdir()
        self.mem = self.store / "memories" / "mem_0.omni"
        self.mem.write_text("fn main(ctx: i64) -> i64 { 1 }\n")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_outside_hardlink_to_memory_refused(self):
        alias = self.td / "h2out.json"
        os.link(self.mem, alias)
        self.assertIsNotNone(
            distill.out_refusal(alias, self.store))

    def test_outside_hardlink_to_nonstore_accepted(self):
        other = self.td / "other.txt"
        other.write_text("not store content")
        alias = self.td / "other-alias.txt"
        os.link(other, alias)
        self.assertIsNone(distill.out_refusal(alias, self.store))

    def test_own_record_file_allowed_by_exact_path(self):
        records = self.store / "records"
        own = records / "rec.json"
        # A not-yet-existing own record file is allowed...
        self.assertIsNone(distill.out_refusal(
            own, self.store, allow_files=(own,)))
        # ...and so is the same file once it exists (it is a
        # store file at its own path, not an alias).
        own.write_text("{}")
        self.assertIsNone(distill.out_refusal(
            own, self.store, allow_files=(own,)))

    def test_other_record_file_refused_despite_allowance(self):
        # BL-31 M1: naming one record file in the allowance
        # opens no other — a sibling record in the same
        # directory is refused, existing or not.
        records = self.store / "records"
        own = records / "rec.json"
        other = records / "importance-marking-mem_0.json"
        self.assertIsNotNone(distill.out_refusal(
            other, self.store, allow_files=(own,)))
        other.write_text("{}")
        self.assertIsNotNone(distill.out_refusal(
            other, self.store, allow_files=(own,)))

    def test_hardlink_inside_records_to_memory_refused(self):
        alias = self.store / "records" / "alias.json"
        os.link(self.mem, alias)
        self.assertIsNotNone(distill.out_refusal(
            alias, self.store,
            allow_files=(self.store / "records" / "rec.json",)))

    def test_memory_path_refused_despite_allowance(self):
        self.assertIsNotNone(distill.out_refusal(
            self.mem, self.store,
            allow_files=(self.store / "records" / "rec.json",)))

    def test_no_allowance_still_refuses_records(self):
        self.assertIsNotNone(distill.out_refusal(
            self.store / "records" / "rec.json", self.store))


class TestFreshWriteTargets(unittest.TestCase):
    """BL-30 N-1, unit level: distill's own writes land in
    fresh inodes. A planted hardlink or symlink at a write path
    is unlinked (the entry only), never written through."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-fresh-"))
        self.victim = self.td / "victim.omni"
        self.victim.write_text("live memory bytes")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_hardlink_unlinked_not_written_through(self):
        plant = self.td / "cand" / "mem_1.omni"
        plant.parent.mkdir()
        os.link(self.victim, plant)
        distill.fresh_write_text(plant, "candidate bytes")
        self.assertEqual(self.victim.read_text(),
                         "live memory bytes")
        self.assertEqual(plant.read_text(), "candidate bytes")
        self.assertNotEqual(plant.stat().st_ino,
                            self.victim.stat().st_ino)
        self.assertEqual(self.victim.stat().st_nlink, 1)

    def test_symlink_unlinked_not_followed(self):
        plant = self.td / "link.omni"
        plant.symlink_to(self.victim)
        distill.fresh_write_text(plant, "candidate bytes")
        self.assertEqual(self.victim.read_text(),
                         "live memory bytes")
        self.assertFalse(plant.is_symlink())
        self.assertEqual(plant.read_text(), "candidate bytes")

    def test_prepare_fresh_target_missing_path(self):
        p = self.td / "absent"
        self.assertEqual(distill.prepare_fresh_target(p), p)
        self.assertFalse(p.exists())

    def test_stamp_write_does_not_follow_hardlink(self):
        work = self.td / "work"
        work.mkdir()
        marker = work / distill.WORK_MARKER
        os.link(self.victim, marker)
        distill.stamp_work_dir(work)
        self.assertEqual(self.victim.read_text(),
                         "live memory bytes")
        self.assertEqual(self.victim.stat().st_nlink, 1)
        self.assertTrue(distill.valid_stamp(work))


class TestBL30EndToEnd(unittest.TestCase):
    """BL-30 N-1 end-to-end, Grok's hardlink shapes against a
    copied store: a hardlink planted in candidate/ or bc/ is
    unlinked and replaced by a fresh inode (the live memory it
    aliased byte-identical afterwards), and an --out hardlink
    outside the store refuses with exit 2 before any write."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="distill-bl30-"))
        self.copy = self.td / "store"
        shutil.copytree(
            STORE, self.copy,
            ignore=shutil.ignore_patterns("__pycache__"))
        self.before = tree_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_distill(self, work, out):
        return subprocess.run(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--work", str(work), "--out", str(out)],
            capture_output=True, text=True)

    def stamped_work(self):
        work = self.td / "work"
        work.mkdir()
        distill.stamp_work_dir(work)
        return work

    def test_candidate_hardlink_not_written_through(self):
        # Grok's H1 shape: candidate/<member> is a hardlink to
        # another live memory; the candidate write must land in
        # a fresh inode and the aliased memory must not move.
        work = self.stamped_work()
        (work / "candidate").mkdir()
        victim = self.copy / "memories" / "mem_0.omni"
        plant = work / "candidate" / "mem_1.omni"
        os.link(victim, plant)
        r = self.run_distill(work, self.td / "record.json")
        self.assertIn(r.returncode, (0, 1))
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(tree_hashes(self.copy), self.before)
        self.assertIn("DISTILL CANDIDATE", plant.read_text())
        self.assertNotEqual(plant.stat().st_ino,
                            victim.stat().st_ino)
        self.assertEqual(victim.stat().st_nlink, 1)

    def test_bytecode_hardlink_not_written_through(self):
        # Grok's H3 shape: bc/<name>_bc is a hardlink to a live
        # memory; omnic's in-place bytecode write must land in a
        # fresh inode.
        work = self.stamped_work()
        (work / "bc").mkdir()
        victim = self.copy / "memories" / "mem_0.omni"
        plant = work / "bc" / "new_mem_1.omni_bc"
        os.link(victim, plant)
        r = self.run_distill(work, self.td / "record.json")
        self.assertIn(r.returncode, (0, 1))
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(tree_hashes(self.copy), self.before)
        self.assertTrue(plant.exists())
        self.assertNotEqual(plant.stat().st_ino,
                            victim.stat().st_ino)
        self.assertEqual(victim.stat().st_nlink, 1)

    def test_out_hardlink_outside_store_refused(self):
        # Grok's H2 shape: --out names an outside file that is
        # the same inode as a live memory.
        out = self.td / "h2out.json"
        os.link(self.copy / "memories" / "mem_0.omni", out)
        r = self.run_distill(self.td / "work", out)
        self.assertEqual(r.returncode, 2)
        self.assertIn("refused", r.stderr)
        self.assertIn("hardlink", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(tree_hashes(self.copy), self.before)
        self.assertEqual(
            out.read_bytes(),
            (self.copy / "memories" / "mem_0.omni").read_bytes())


if __name__ == "__main__":
    unittest.main()
