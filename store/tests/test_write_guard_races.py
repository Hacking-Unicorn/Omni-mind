#!/usr/bin/env python3
"""BL-31 Area 1: the write-guard TOCTOU races, as regression
tests. Grok's BL-31 audit of 52ccac1 proved four HIGH races
against the BL-29/BL-30 write-guard, all inside the stated
threat model — a concurrent actor who can write only scratch
and outside paths, never the store:

  H1  a sibling gate-run's final record write is a plain
      write_text after a pre-run refusal: a hardlink planted
      at --out MID-RUN is written through, and the marked
      memory becomes the gate record. (Proven on surprise.py;
      consolidate, filing x3, mass and subtree shared the
      pattern.) The fix: every final record write is a fresh
      O_EXCL create through distill.fresh_write_text, relative
      to the --out parent descriptor anchored before the run.
  H2  distill --out parent-directory symlink swap: the parent
      resolves into the store at finish time, and
      prepare_fresh_target's unlink deletes the live store
      file. The fix: the --out parent is anchored (dirfd) when
      the refusal validates it; finish writes relative to it.
  H3  distill candidate/ directory swap mid-run rewrote eight
      memories. The fix: candidate/ and bc/ are anchored at
      creation; every write inside them is descriptor-relative.
  H4  omnic's in-place bytecode write raced a replant loop
      (won after 182 tries). The fix: omnic output goes to a
      private temp file in the same directory and is renamed
      onto the target — rename replaces a plant's name, never
      writes through it.
  M1  out_refusal's records/ allowance let any tool overwrite
      ANY committed record, including a never-forget marking
      record. The fix: allow_files — the allowance names the
      calling tool's own record file by exact path.

The race tests plant/swap ONCE, at the moment the run becomes
observable (its scratch dir or its work-dir stamp), which is
deterministic: the guarded write happens at the very end of
each run, long after the trigger. Each test asserts the same
invariants: every memory's bytes are unchanged, and the copied
store's provenance still verifies. On 52ccac1 the H1, H2, H3
and M1 shapes destroy or overwrite store content and these
tests fail; the H4 static plant fails there too.

Consolidate's H1 leg is NOT here: at current dates
consolidate.py's gate-run dies in its regression leg
(FileNotFoundError, BL-31's N-5 note) before ever reaching
its final write, so an end-to-end plant test cannot reach
the write it would test. Its refusal leg IS tested (M1), and
its write goes through the same shared helper the proven
siblings use (pinned by test_never_forget's source test).

Everything runs against copied stores, except the surprise
H1 leg, which runs on the real tree for the reason stated in
its class docstring. Run:
python3 store/tests/test_write_guard_races.py
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
REPO = STORE.parent
sys.path.insert(0, str(STORE))

import distill  # noqa: E402
import importance  # noqa: E402
import surprise  # noqa: E402

DATE = "2026-12-07"


def mem_hashes(store_dir):
    out = {}
    for f in sorted((Path(store_dir) / "memories").glob("*")):
        if f.is_file():
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def run_copy_tool(store_dir, script, *args):
    return subprocess.run(
        [sys.executable, str(Path(store_dir) / script), *args],
        capture_output=True, text=True)


def verify_rc(store_dir):
    return run_copy_tool(store_dir, "provenance.py",
                         "verify").returncode


def wait_for(predicate, timeout=120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


class CopyStoreCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="bl31-",
                                           dir=REPO))
        self.copy = surprise.copy_store(self.root)
        self.before = mem_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def assert_store_untouched(self, gate_run_rewrites=False):
        self.assertEqual(mem_hashes(self.copy), self.before)
        if not gate_run_rewrites:
            self.assertEqual(verify_rc(self.copy), 0)
            return
        # A gate run rewrites its own schedule record file in
        # the copied store (deterministic content, but not the
        # committed bytes on today's larger corpus), so the
        # copied DAG's hash for THAT node legitimately fails
        # until a registration run — pre-existing behavior of
        # every gate tool, not a guard breach. The invariant
        # here: no verify failure names a MEMORY.
        r = run_copy_tool(self.copy, "provenance.py", "verify")
        mem_fails = [ln for ln in r.stdout.splitlines()
                     if ln.startswith("FAIL mem_")]
        self.assertEqual(mem_fails, [])


class TestH1SurpriseLatePlant(unittest.TestCase):
    """Red's exact shape: plant the hardlink after the check,
    while the gate runs; the final write must not go through
    it. Red proved H1 on the REAL tree, and this leg runs
    there too (gate-run without --register writes nothing to
    the store — the pattern test_surprise's gate tests use):
    surprise's regression leg git-archives a historical commit
    with REPO as cwd, so a copied tree — whose root is not a
    git worktree root — can never complete a gate run at all
    (pathspec 'store' matches nothing under the copy prefix;
    pre-existing, the same unreachability class as
    consolidate's N-5). The --out directory sits under REPO
    so the plant hardlink is same-filesystem."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="bl31-h1-",
                                           dir=REPO))
        self.before = mem_hashes(STORE)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_late_hardlink_not_written_through(self):
        out = self.root / "rec.json"
        mem0 = STORE / "memories" / "mem_0.omni"
        # The gate scratch is a TemporaryDirectory under REPO,
        # not in the system temp dir.
        before_dirs = set(REPO.glob("surprise-gate-*"))
        proc = subprocess.Popen(
            [sys.executable, str(STORE / "surprise.py"),
             "gate-run", "--out", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        planted = []
        errors = []

        def planter():
            def trigger():
                new = set(REPO.glob("surprise-gate-*")) \
                    - before_dirs
                return bool(new) or proc.poll() is not None
            wait_for(trigger, timeout=30.0)
            if proc.poll() is not None:
                return
            try:
                os.link(mem0, out)
                planted.append(True)
            except FileExistsError:
                planted.append(True)
            except OSError as e:
                errors.append(repr(e))

        t = threading.Thread(target=planter, daemon=True)
        t.start()
        try:
            _so, se = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail("surprise gate-run did not finish")
        t.join(timeout=10)
        self.assertTrue(planted, "the plant never landed; the "
                                 f"race was not exercised "
                                 f"(planter errors: {errors}; "
                                 f"gate-run rc={proc.returncode}; "
                                 f"stderr tail: {se[-300:]})")
        self.assertIn(proc.returncode, (0, 1))
        # The live store is untouched and still verifies.
        self.assertEqual(mem_hashes(STORE), self.before)
        self.assertEqual(verify_rc(STORE), 0)
        # The record landed as its own file, not as mem_0.
        rec = json.loads(out.read_text())
        self.assertIn("verdict", rec)
        self.assertNotEqual(out.stat().st_ino,
                            mem0.stat().st_ino)


class TestH1SubtreeLatePlant(CopyStoreCase):
    def test_late_hardlink_not_written_through(self):
        outside = self.root / "outside"
        outside.mkdir()
        out = outside / "rec.json"
        mem0 = self.copy / "memories" / "mem_0.omni"
        # subtree's gate run works in a FIXED work root under
        # the copy's repo root, created at the very start of
        # the run — the deterministic observable.
        work_root = self.root / "subtree-consolidation-work"
        proc = subprocess.Popen(
            [sys.executable,
             str(self.copy / "subtree_consolidate.py"),
             "gate-run", "--out", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        planted = []
        errors = []

        def planter():
            def trigger():
                return work_root.exists() \
                    or proc.poll() is not None
            wait_for(trigger, timeout=60.0)
            if proc.poll() is not None:
                return
            try:
                os.link(mem0, out)
                planted.append(True)
            except FileExistsError:
                planted.append(True)
            except OSError as e:
                errors.append(repr(e))

        t = threading.Thread(target=planter, daemon=True)
        t.start()
        try:
            _so, se = proc.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail("subtree gate-run did not finish")
        t.join(timeout=10)
        self.assertTrue(planted, "the plant never landed; the "
                                 f"race was not exercised "
                                 f"(planter errors: {errors}; "
                                 f"gate-run rc={proc.returncode}; "
                                 f"stderr tail: {se[-300:]})")
        self.assertIn(proc.returncode, (0, 1))
        self.assert_store_untouched(gate_run_rewrites=True)
        rec = json.loads(out.read_text())
        self.assertIn("verdict", rec)
        self.assertNotEqual(out.stat().st_ino,
                            mem0.stat().st_ino)


class TestH2OutParentSwap(CopyStoreCase):
    """The --out parent starts safe and is swapped to the
    store's memories once the run is observable (its stamp).
    The record must land in the ORIGINAL directory; the live
    mem_0 must survive byte-for-byte."""

    def test_parent_swap_cannot_redirect_the_record(self):
        safe = self.root / "safe"
        safe.mkdir()
        outdir = self.root / "outdir"
        outdir.mkdir()
        lnk = outdir / "lnk"
        lnk.symlink_to(safe)
        out = lnk / "mem_0.omni"
        work = self.root / "work"
        proc = subprocess.Popen(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--work", str(work), "--out", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        swapped = []

        def swapper():
            if wait_for(lambda: (work / ".distill-work-dir")
                        .exists(), timeout=120.0):
                lnk.unlink()
                lnk.symlink_to(self.copy / "memories")
                swapped.append(True)

        t = threading.Thread(target=swapper, daemon=True)
        t.start()
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail("distill run did not finish")
        t.join(timeout=10)
        self.assertTrue(swapped, "the swap never happened; "
                                  "the race was not exercised")
        self.assert_store_untouched()
        # The record is in the directory that was validated at
        # refusal time — the safe one.
        landed = safe / "mem_0.omni"
        self.assertTrue(landed.exists())
        self.assertIn("verdict", json.loads(landed.read_text()))


class TestH3CandidateSwap(CopyStoreCase):
    """mv candidate away and symlink it at the store's
    memories once the stamp appears: the candidate writes
    must land in the real (renamed) candidate directory.
    Red's exact invocation: --pair mem_0 mem_1 --instance
    mem_3..mem_8 --abstraction-name mem_0 — the rewritten set
    is pair + instances (mem_0, mem_1, mem_3–mem_8 rewritten
    in her run; the writes happen in step 3, before the
    soundness verdict). The stamp-to-first-write window is
    milliseconds, so the swapper SIGSTOPs the run the moment
    the stamp appears, swaps, then SIGCONTs — the plant is
    in place before generation resumes, deterministically."""

    def test_candidate_swap_rewrites_no_memory(self):
        work = self.root / "work"
        out = self.root / "rec.json"
        proc = subprocess.Popen(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--instance", "mem_3", "mem_4", "mem_5", "mem_6",
             "mem_7", "mem_8",
             "--abstraction-name", "mem_0",
             "--work", str(work), "--out", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        swapped = []

        def swapper():
            # Tight poll: the stamp-to-first-write window is
            # tens of milliseconds (corpus load + LGG), and a
            # 50 ms poll lands after generation is done.
            stamp = work / ".distill-work-dir"
            deadline = time.time() + 120.0
            while not stamp.exists():
                if proc.poll() is not None \
                        or time.time() > deadline:
                    return
                time.sleep(0.001)
            os.kill(proc.pid, signal.SIGSTOP)
            try:
                time.sleep(0.05)
                shutil.move(str(work / "candidate"),
                            str(work / "cand_old"))
                (work / "candidate").symlink_to(
                    self.copy / "memories")
                swapped.append(True)
            finally:
                os.kill(proc.pid, signal.SIGCONT)

        t = threading.Thread(target=swapper, daemon=True)
        t.start()
        try:
            _so, _se = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail("distill run did not finish")
        t.join(timeout=10)
        self.assertTrue(swapped, "the swap never happened; "
                                  "the race was not exercised")
        self.assertIn(proc.returncode, (0, 1))
        self.assert_store_untouched()
        # Positive evidence: the candidate corpus was written
        # — into the anchored directory, now named cand_old.
        self.assertTrue((work / "cand_old" / "mem_3.omni")
                        .exists())
        self.assertTrue((work / "cand_old" / "mem_8.omni")
                        .exists())


class TestH4BytecodePlant(unittest.TestCase):
    def test_static_plant_at_bc_target_not_written_through(self):
        td = Path(tempfile.mkdtemp(prefix="bl31-h4-"))
        try:
            victim = td / "victim.omni"
            victim.write_bytes(b"fn main(ctx: i64) -> i64 {\n"
                               b"    return 7;\n}\n")
            before = victim.read_bytes()
            bc = td / "out.omni_bc"
            os.link(victim, bc)
            src = REPO / "programs" / "mlp.omni"
            c = distill.Omnic().compile(src, bc)
            self.assertEqual(victim.read_bytes(), before)
            self.assertTrue(bc.exists())
            self.assertNotEqual(bc.stat().st_ino,
                                victim.stat().st_ino)
            self.assertTrue(c["bc_words"])
        finally:
            shutil.rmtree(td, ignore_errors=True)


class TestH4ReplantLoop(CopyStoreCase):
    """Red's loop, running for the whole distill run: the
    bytecode target is replanted as a hardlink to mem_0
    continuously. Rename-based output never writes through
    any of the plants."""

    def test_replant_loop_never_lands(self):
        work = self.root / "work"
        out = self.root / "rec.json"
        mem0 = self.copy / "memories" / "mem_0.omni"
        target = work / "bc" / "new_mem_1.omni_bc"
        proc = subprocess.Popen(
            [sys.executable, str(self.copy / "distill.py"),
             "--pair", "mem_0", "mem_1",
             "--work", str(work), "--out", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)

        def planter():
            wait_for(lambda: (work / "bc").exists(),
                     timeout=120.0)
            while proc.poll() is None:
                try:
                    if os.path.lexists(target):
                        target.unlink()
                    os.link(mem0, target)
                except OSError:
                    pass
                time.sleep(0.005)

        t = threading.Thread(target=planter, daemon=True)
        t.start()
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail("distill run did not finish")
        t.join(timeout=10)
        self.assert_store_untouched()


class TestM1RecordAllowance(CopyStoreCase):
    """The records/ allowance is one file — the caller's own
    record — never the directory."""

    def setUp(self):
        super().setUp()
        _rec, rc = importance.mark_memory(self.copy, "mem_0",
                                          today=DATE)
        self.assertEqual(rc, 0)
        self.marking = self.copy / "records" / \
            importance.marking_record_name("mem_0", DATE)
        self.assertTrue(self.marking.exists())
        self.marking_bytes = self.marking.read_bytes()

    def test_filing_cannot_overwrite_the_marking_record(self):
        # Red's exact shape.
        r = run_copy_tool(self.copy, "filing.py", "build-index",
                          "--out", str(self.marking))
        self.assertEqual(r.returncode, 2, r.stdout[-300:])
        self.assertEqual(self.marking.read_bytes(),
                         self.marking_bytes)

    def test_filing_own_index_record_still_allowed(self):
        own = self.copy / "records" / \
            "filing-index-2026-12-03.json"
        r = run_copy_tool(self.copy, "filing.py", "build-index",
                          "--out", str(own))
        self.assertEqual(r.returncode, 0, r.stdout[-300:])

    def test_surprise_cannot_take_the_marking_record(self):
        r = run_copy_tool(self.copy, "surprise.py", "gate-run",
                          "--out", str(self.marking))
        self.assertEqual(r.returncode, 2, r.stdout[-300:])
        self.assertEqual(self.marking.read_bytes(),
                         self.marking_bytes)

    def test_consolidate_refusal_leg_names_only_its_own(self):
        # The refusal leg only: consolidate's full gate-run is
        # unreachable at current dates (BL-31 N-5 — its
        # regression leg crashes first), but the refusal runs
        # before the gate and must already refuse another
        # tool's record.
        other = self.copy / "records" / \
            "filing-index-2026-12-03.json"
        r = run_copy_tool(self.copy, "consolidate.py",
                          "gate-run", "--out", str(other))
        self.assertEqual(r.returncode, 2, r.stdout[-300:])


class TestSiblingWriteShapes(unittest.TestCase):
    """Filing's two inline record writes (build-index,
    membership) finish in well under a second — too fast for a
    timed plant even in Red's hands — so their H1 coverage is
    the shape: both go through the shared fresh-write helpers,
    and no plain write remains at a --out target in filing's
    main."""

    def test_filing_writes_are_fresh(self):
        src = (STORE / "filing.py").read_text()
        self.assertIn("fresh_write_bytes", src)
        self.assertNotIn("out.write_bytes(", src)
        self.assertNotIn("out.write_text(", src)


if __name__ == "__main__":
    unittest.main()
