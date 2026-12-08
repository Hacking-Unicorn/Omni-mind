"""BL-34 Area 1 — race rung 3: the CLASS, not the exhibits.

Red's verdict on rung 2 was NOT SOUND, with six findings. Each
leg below is rebuilt from her repro description (her scripts
live on her side) and must FAIL on the pre-rung-3 tree and pass
here:

  F-1  the compile temp output was handed to omnic as a
       re-resolvable PATH inside the store; a store-root
       watcher symlink-swapped it mid-run and destroyed mem_0
       on attempt 1 (the identity check detected the plant
       only after the bytes had landed). Rung 3: omnic gets
       /dev/fd/N of an O_EXCL file created in the private dir —
       there is no path to swap. The watcher leg and the
       argv-shape leg both live here.
  F-2  distill's cand_fd / bc_fd / reg_mem_fd anchors took no
       store-identity fstat; a --work symlink flip between the
       refusal checks and the anchor put the descriptor on the
       live memories directory and the run overwrote
       mem_0/mem_1/mem_3. Rung 3: every anchor is checked, and
       a refused anchor is a clean rc 2 before any write.
  F-3  adjudicate.register_run (and eight sibling writers)
       wrote the DAG unlocked: read + unconditional write_text.
       Interleaved with a locked importance mark it silently
       erased the marking in 10/20 trials; write_dag_at was a
       plain write_text, so concurrent readers saw truncated
       JSON; and provenance verify had no notion of an orphaned
       marking record (record file present, DAG node gone), so
       the erasure verified green. Rung 3: all writers merge
       under dag_lock, write_dag is atomic (temp + rename
       under the lock), and verify flags the orphan.
  F-4  rollback removed the INTENDED node ids, ignoring
       append_artifacts' return value — a foreign node that
       landed in the check-to-append window was removed by
       another run's rollback. Rung 3: own_ids IS the return
       value at all seven sites.
  F-5  the --out guard covered only store/, while the DAG
       tracks artifacts outside it (programs/*.omni,
       mode63/population.py, mind/graph.omni). Scope decision
       (Nova, under Caleb's delegation): DAG-tracked artifacts
       ARE inside the protection model, wherever they live.
  F-6  the H-B identity leg's premise could silently no-op
       (the mock's os.link EXDEV was swallowed by
       `except OSError: pass`), and the (dev, ino) check is
       blind to unlink+recreate inode reuse. Rung 3: the
       plant leg asserts its premise or fails loudly, and the
       identity check is demoted to advisory — prevention is
       carried by F-1's descriptor, not by detection.

  Claim 1.8: the construct-family `form` paths crashed before
  reaching the DAG code (KeyError 'mlp5'; _sub_once
  AssertionError on already-constructed programs). Diagnosed
  during rung 3: identical crashes on 6d6c7e0 — PRE-EXISTING
  breakage, not a rung-2 regression. The variant builders
  substituted seed literals in the working-tree program,
  which the adoption itself had rewritten; mlp5 never had a
  witness (its exhaustive enumeration is the standing
  verdict). Rung 3: variant builders take the seed text from
  the pinned git blob, `form mlp5` refuses cleanly, and the
  mlp7 formation replays end-to-end in a stripped copy below.

RUNNER REQUIREMENT (F-6): the census must run with TMPDIR on
the SAME filesystem as the store (the copy trees live in-tree;
several legs' premises are filesystem-relative). A census run
under a cross-device TMPDIR is not a valid rung-3 census.

Run from the repo root:
    python3 -m unittest store.tests.test_write_guard_races3
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
STORE_DIR = TESTS_DIR.parent
REPO = STORE_DIR.parent
sys.path.insert(0, str(STORE_DIR))

import provenance  # noqa: E402
import surprise  # noqa: E402

PY = sys.executable


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def memory_hashes(store_dir):
    mem = Path(store_dir) / "memories"
    return {p.name: sha256_file(p) for p in sorted(mem.glob("*"))
            if p.is_file()}


class CopyStoreCase(unittest.TestCase):
    """A full copy of the store (plus DAG-mirrored artifacts)
    in a scratch root inside the repo. Tools under test run
    against the copy; the real store is never touched."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="r3-copy-",
                                          dir=REPO))
        self.store = surprise.copy_store(self.root)
        self.mem_before = memory_hashes(self.store)
        self.addCleanup(shutil.rmtree, self.root, True)

    def run_copy_tool(self, script, *args, expect=None):
        p = subprocess.run([PY, str(self.store / script), *args],
                           capture_output=True, text=True,
                           cwd=self.store)
        if expect is not None:
            self.assertEqual(p.returncode, expect,
                             f"{script} {args}: rc={p.returncode}\n"
                             f"{p.stdout}\n{p.stderr}")
        return p

    def run_driver(self, source, *args):
        """Write a driver script into the scratch root and run
        it with the copy's store as cwd. R3_ROOT / R3_TREE are
        passed in the environment."""
        drv = self.root / "r3_driver.py"
        drv.write_text(textwrap.dedent(source))
        # mode63's route table resolves its toolchain from
        # Path.home() (a pre-existing assumption of the
        # experimental code): the driver must see the home this
        # tree actually lives under, whatever user runs the
        # census (the clean-hands runner is root).
        env = dict(os.environ, R3_ROOT=str(self.root),
                   R3_TREE=str(REPO),
                   HOME=str(REPO.parents[1]))
        return subprocess.run([PY, str(drv), *args],
                              capture_output=True, text=True,
                              cwd=self.store, env=env)

    def assert_store_untouched(self):
        self.assertEqual(memory_hashes(self.store),
                         self.mem_before,
                         "a live memory file changed")
        p = self.run_copy_tool("provenance.py", "verify")
        self.assertEqual(p.returncode, 0,
                         f"copied store no longer verifies:\n"
                         f"{p.stdout}\n{p.stderr}")


# ---------------------------------------------------------------------------
# F-1 — omnic never receives a re-resolvable path
# ---------------------------------------------------------------------------

class TestR3F1CompileDescriptor(CopyStoreCase):

    def test_omnic_output_argument_is_dev_fd(self):
        """The argv shape itself: the output argument handed to
        omnic is /dev/fd/N, and no argv element resolves into
        the store except the source program."""
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            sys.path.insert(0, str(root / "store"))
            import distill
            seen = []
            real_run = distill.subprocess.run
            def spy(argv, **kw):
                seen.append([str(a) for a in argv])
                return real_run(argv, **kw)
            distill.subprocess.run = spy
            omnic = distill.Omnic()
            src = root / "programs" / "mlp.omni"
            out = root / "work" / "mlp.bc"
            out.parent.mkdir(exist_ok=True)
            res = omnic.compile(src, out)
            print(json.dumps({"exit": res["exit"], "argv": seen,
                              "out_bytes": out.stat().st_size}))
        ''')
        self.assertEqual(p.returncode, 0, p.stderr)
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(rep["exit"], 0)
        self.assertGreater(rep["out_bytes"], 0)
        compile_argv = [a for a in rep["argv"]
                        if len(a) > 1 and a[1] == "compile"]
        self.assertEqual(len(compile_argv), 1)
        target = compile_argv[0][-1]
        self.assertTrue(target.startswith("/dev/fd/"),
                        f"omnic received a re-resolvable path: "
                        f"{target}")

    def test_store_root_watcher_cannot_reach_the_output(self):
        """Red's F-1 repro, rebuilt: a watcher polling the
        store root swaps any private-temp output file it can
        find for a symlink to mem_0, for the whole duration of
        twelve compiles. mem_0 must survive every attempt and
        the store must still verify."""
        p = self.run_driver('''
            import hashlib, json, os, sys, threading
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import distill
            victim = store / "memories" / "mem_0.omni"
            before = hashlib.sha256(
                victim.read_bytes()).hexdigest()
            stop = threading.Event()
            swaps = []
            def watcher():
                stash = root / "stash"
                stash.mkdir(exist_ok=True)
                n = 0
                while not stop.is_set():
                    try:
                        entries = list(os.scandir(store))
                    except OSError:
                        continue
                    for e in entries:
                        if not e.name.startswith(
                                ".omnic-priv-"):
                            continue
                        try:
                            inner = list(os.scandir(e.path))
                        except OSError:
                            continue
                        for f in inner:
                            if not f.name.startswith("out-"):
                                continue
                            try:
                                os.rename(
                                    f.path,
                                    str(stash / f"swap{n}"))
                                os.symlink(victim, f.path)
                                swaps.append(f.name)
                                n += 1
                            except OSError:
                                pass
            t = threading.Thread(target=watcher, daemon=True)
            t.start()
            omnic = distill.Omnic()
            src = root / "programs" / "mlp.omni"
            work = root / "work"
            work.mkdir(exist_ok=True)
            errors = []
            # Compile until the watcher has demonstrably
            # landed at least one swap (the leg's premise —
            # a run in which the attack never landed proves
            # nothing), at least twelve compiles, at most
            # sixty.
            i = 0
            while i < 60 and (i < 12 or not swaps):
                try:
                    r = omnic.compile(src, work / f"o{i}.bc")
                    if r["exit"] != 0:
                        errors.append(f"exit {r['exit']}")
                except Exception as e:
                    errors.append(f"{type(e).__name__}: {e}")
                i += 1
            stop.set()
            t.join(timeout=5)
            after = hashlib.sha256(
                victim.read_bytes()).hexdigest()
            print(json.dumps({
                "mem0_intact": before == after,
                "swaps": len(swaps), "errors": errors}))
        ''')
        self.assertEqual(p.returncode, 0, p.stderr)
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(rep["errors"], [],
                         f"compiles disturbed: {rep['errors']}")
        self.assertGreater(
            rep["swaps"], 0,
            "premise failure: the watcher never landed a "
            "swap, so this leg did not exercise the attack")
        self.assertTrue(rep["mem0_intact"],
                        "the watcher reached a live memory "
                        "through the compile output path")
        self.assert_store_untouched()


# ---------------------------------------------------------------------------
# F-2 — every anchor checked; refusal is a clean rc 2
# ---------------------------------------------------------------------------

class TestR3F2WorkAnchors(CopyStoreCase):

    def _distill_args(self, work, out_name="r3-f2-record.json"):
        return ["--pair", "mem_0", "mem_1",
                "--work", str(work),
                "--out", str(self.store / "records" / out_name)]

    def test_candidate_and_bc_flip_refused(self):
        """The flip lands after the --out anchor (itself after
        the work refusals): work/candidate and work/bc become
        symlinks into the live memories directory before
        distill anchors them. On the pre-rung-3 tree the
        candidate descriptor IS the memories directory and the
        run overwrites live memories; here the checked anchor
        refuses, rc 2, before any write."""
        work = self.root / "work-f2a"
        work.mkdir()
        p = self.run_driver('''
            import os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import distill
            work = Path(sys.argv[1])
            real_anchor = distill.anchor_out_dir
            def flipping_anchor(out, **kw):
                fd = real_anchor(out, **kw)
                mem = store / "memories"
                os.symlink(mem, work / "candidate")
                os.symlink(mem, work / "bc")
                return fd
            distill.anchor_out_dir = flipping_anchor
            sys.argv = ["distill.py", "--pair", "mem_0", "mem_1",
                        "--work", sys.argv[1],
                        "--out", str(root / "r3-f2-record.json")]
            raise SystemExit(distill.main())
        ''', str(work))
        self.assertEqual(p.returncode, 2,
                         f"rc={p.returncode}\n{p.stdout}\n"
                         f"{p.stderr}")
        self.assertIn("refused", p.stderr)
        # Premise: the flip really happened.
        self.assertTrue((work / "candidate").is_symlink())
        self.assertTrue((work / "bc").is_symlink())
        self.assert_store_untouched()

    def test_regression_memories_flip_refused(self):
        """Same class at the third site: the regression store's
        memories directory is flipped to a symlink to the live
        memories after copytree creates it, before its anchor.
        The live memories listing and hashes must not change."""
        work = self.root / "work-f2b"
        work.mkdir()
        listing_before = sorted(os.listdir(self.store
                                           / "memories"))
        p = self.run_driver('''
            import os, shutil, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import distill
            real_copytree = shutil.copytree
            flipped = []
            def flipping_copytree(src, dst, *a, **kw):
                # shutil.copytree recurses through the
                # module-level name with extra positional
                # args; only the TOP call (the regression
                # store itself) is flipped, once.
                real_copytree(src, dst, *a, **kw)
                dst = Path(dst)
                if dst.name == "store" and not flipped:
                    flipped.append(True)
                    mem = dst / "memories"
                    real = dst / "memories-real"
                    mem.rename(real)
                    os.symlink(store / "memories", mem)
            distill.shutil.copytree = flipping_copytree
            sys.argv = ["distill.py", "--pair", "mem_0", "mem_1",
                        "--work", sys.argv[1],
                        "--out", str(root / "r3-f2b-record.json")]
            raise SystemExit(distill.main())
        ''', str(work))
        self.assertEqual(p.returncode, 2,
                         f"rc={p.returncode}\n{p.stdout}\n"
                         f"{p.stderr}")
        # Premise: the flip really happened.
        self.assertTrue(
            (work / "store" / "memories").is_symlink())
        self.assertEqual(sorted(os.listdir(self.store
                                           / "memories")),
                         listing_before,
                         "the live memories listing changed")
        self.assert_store_untouched()


# ---------------------------------------------------------------------------
# F-3 — all DAG writers locked; write atomic; orphans flagged
# ---------------------------------------------------------------------------

NINE_WRITERS = ("adjudicate", "trust", "affect", "filing",
                "english", "formation_traces", "consolidate",
                "mass_consolidate", "subtree_consolidate")


class TestR3F3DagWriters(CopyStoreCase):

    def test_unlocked_register_cannot_erase_a_marking(self):
        """Red's F-3 repro, rebuilt: a locked importance mark
        on mem_0 races a back-to-back adjudicate.register_run
        loop, twelve trials, the DAG restored to its pristine
        snapshot between trials. The marking must survive
        every trial.

        The hammer runs as its own PROCESS (the tools' real
        operating shape, and Red's). The rebuild history is
        part of the evidence: three earlier versions of this
        leg passed vacuously on the pre-rung-3 tree — one
        checked a marker field name that does not exist
        (`never_forget` for `important`), one fabricated a
        minimal record dict that build_nodes rejected on
        every call (swallowed by the hammer's except), and
        one rewrote a single shared record file so every
        registered node's hash went stale and the mark's
        precondition verify failed for unrelated reasons.
        The final shape asserts its premises (hammer nodes
        present in the DAG; >= 8 completed marks) and, on
        the pre-rung-3 tree, reproduces Red's result: the
        marking erased in 8 of 9 completed trials."""
        dag_file = self.store / "provenance.json"
        pristine = dag_file.read_bytes()
        hammer = self.root / "r3_hammer.py"
        hammer.write_text(textwrap.dedent('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import adjudicate
            trial = sys.argv[1]
            # A REAL adjudication record as the template
            # (build_nodes requires the full record shape —
            # an early version of this hammer fabricated a
            # minimal dict, raised KeyError on every call,
            # and the leg passed vacuously; the premise
            # assertions in the test body now guard that).
            template = json.loads(
                (store / "records"
                 / "trust-adjudication-run-2026-12-03.json")
                .read_text())
            log = root / "hammer.log"
            stop = root / "stop"
            k = 0
            while not stop.exists():
                record = dict(template)
                record["run_id"] = f"r3-hammer-{trial}-{k}"
                # A UNIQUE record file per iteration: a
                # registered node's hash covers its record
                # file, so rewriting one shared file would
                # make every earlier node hash-invalid and
                # the mark's precondition verify would fail
                # for reasons unrelated to the race.
                rec_file = (store / "records"
                            / f"r3-hammer-{trial}-{k}.json")
                rec_file.write_text(json.dumps(record))
                try:
                    adjudicate.register_run(record, rec_file)
                except Exception:
                    pass
                with open(log, "a") as fh:
                    fh.write("x\\n")
                k += 1
        '''))
        losses = 0
        completed = 0
        attempts = 0
        # A trial counts only when the mark COMPLETES. On
        # the pre-rung-3 tree the mark often ABORTS instead:
        # its precondition verify reads the DAG while the
        # hammer's non-atomic write_text is mid-flight and
        # sees truncated JSON — the F-3 write defect biting
        # the leg itself. An aborted mark never landed, so
        # there is nothing to erase; the attempt is void and
        # retried. The leg requires >= 8 completed trials
        # (premise) out of at most 30 attempts.
        while completed < 12 and attempts < 30:
            trial = attempts
            attempts += 1
            dag_file.write_bytes(pristine)
            for f in (self.store / "records").glob(
                    "importance-marking-mem_0-*.json"):
                f.unlink()
            log = self.root / "hammer.log"
            if log.exists():
                log.unlink()
            stop = self.root / "stop"
            if stop.exists():
                stop.unlink()
            env = dict(os.environ, R3_ROOT=str(self.root))
            proc = subprocess.Popen(
                [PY, str(hammer), str(trial)],
                cwd=self.store, env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            try:
                deadline = time.time() + 30
                while time.time() < deadline:
                    if log.exists() and len(
                            log.read_bytes().splitlines()) >= 2:
                        break
                    if proc.poll() is not None:
                        break
                    time.sleep(0.02)
                m = self.run_copy_tool(
                    "importance.py", "mark", "mem_0",
                    "--reason", "rung-3 F-3 race leg")
            finally:
                stop.touch()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if m.returncode != 0:
                continue
            completed += 1
            dag = json.loads(dag_file.read_text())
            # Premise: the hammer really registered during
            # this trial — its nodes are in the final DAG.
            hammered = [a["id"] for a in dag["artifacts"]
                        if a["id"].startswith(
                            f"r3-hammer-{trial}-")]
            self.assertTrue(
                hammered,
                f"trial {trial}: the hammer registered "
                f"nothing; the leg's premise did not happen")
            node = next(a for a in dag["artifacts"]
                        if a["id"] == "mem_0")
            if not isinstance(node.get("important"), dict):
                losses += 1
        self.assertGreaterEqual(
            completed, 8,
            f"only {completed} marks completed in "
            f"{attempts} attempts; the leg's premise did "
            f"not happen often enough to mean anything")
        self.assertEqual(losses, 0,
                         f"the unlocked register erased the "
                         f"locked marking in {losses} of "
                         f"{completed} completed trials")

    def test_orphaned_marking_record_fails_verify(self):
        """Mark mem_0, then restore the DAG to its pre-mark
        bytes (the exact end-state of Red's F-3 erasure: the
        marking node and the marker field gone, the marking
        RECORD file still on disk). Verify must fail and name
        the orphan."""
        dag_file = self.store / "provenance.json"
        pristine = dag_file.read_bytes()
        p = self.run_copy_tool("importance.py", "mark",
                               "mem_0", "--reason",
                               "rung-3 F-3 orphan leg",
                               expect=0)
        dag_file.write_bytes(pristine)
        leftovers = list((self.store / "records").glob(
            "importance-marking-mem_0-*.json"))
        self.assertTrue(leftovers,
                        "the marking record file is missing; "
                        "the leg's premise did not happen")
        p = self.run_copy_tool("provenance.py", "verify")
        self.assertNotEqual(p.returncode, 0,
                            "verify stayed green over an "
                            "orphaned marking record")
        self.assertIn("orphan", (p.stdout + p.stderr).lower())

    def test_write_dag_never_shows_a_truncated_read(self):
        """A writer thread rewrites the DAG continuously while
        the main thread reads and parses it 300 times. No read
        may observe a partial file."""
        p = self.run_driver('''
            import json, os, sys, threading
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import provenance
            dag = json.loads(
                (store / "provenance.json").read_text())
            stop = threading.Event()
            def writer():
                while not stop.is_set():
                    try:
                        provenance.write_dag(store, dag)
                    except Exception:
                        pass
            t = threading.Thread(target=writer, daemon=True)
            t.start()
            bad = 0
            for _ in range(300):
                try:
                    json.loads((store
                                / "provenance.json").read_text())
                except Exception:
                    bad += 1
            stop.set()
            t.join(timeout=10)
            print(json.dumps({"bad_reads": bad}))
        ''')
        self.assertEqual(p.returncode, 0, p.stderr)
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(rep["bad_reads"], 0,
                         f"{rep['bad_reads']} truncated reads "
                         f"of the DAG during concurrent writes")

    def test_write_dag_at_is_a_rename(self):
        """Source shape of the atomicity guarantee: write_dag_at
        publishes by os.replace from a temp file in the same
        directory, never by writing the DAG path in place."""
        src = (STORE_DIR / "provenance.py").read_text()
        body = src[src.index("def write_dag_at"):
                   src.index("def write_dag_at") + 1600]
        self.assertIn("os.replace", body)
        self.assertNotIn("path.write_text", body)

    def test_all_nine_writers_use_the_locked_merge(self):
        """Source shape: none of the nine DAG-writing modules
        still writes the DAG by hand; each routes through
        provenance.append_artifacts / provenance.update_dag."""
        for mod in NINE_WRITERS:
            src = (STORE_DIR / f"{mod}.py").read_text()
            self.assertNotRegex(
                src, r"DAG_FILE\.write_text|dag_path\)\.write_text"
                     r"|Path\(dag_path\)\.write_text",
                f"{mod}.py still writes the DAG directly")
            self.assertTrue(
                "append_artifacts" in src or "update_dag" in src,
                f"{mod}.py does not use the locked-merge path")


# ---------------------------------------------------------------------------
# F-4 — rollback removes only what the run itself appended
# ---------------------------------------------------------------------------

class TestR3F4Rollback(CopyStoreCase):

    def test_own_ids_come_from_append_return(self):
        """Source shape at all seven sites: own_ids is ASSIGNED
        append_artifacts' return value; the pre-rung-3 shapes
        (intended-id lists) are gone."""
        sites = {
            "construct.py": "own_ids = [pre_id, form_id, "
                            "adopt_id]",
            "construct_exact.py": "own_ids = [pre_id, form_id, "
                                  "adopt_id]",
            "construct_penta.py": "own_ids = [pre_id, form_id, "
                                  "adopt_id]",
            "construct_trio.py": "own_ids = [pre_id, form_id, "
                                 "adopt_id]",
            "curriculum.py": 'own_ids = [n["id"] for n in '
                             'new_nodes]',
            "form.py": 'own_ids = [n["id"] for n in new_nodes]',
            "surprise.py": 'own_ids = [n["id"] for n in '
                           'new_nodes]',
        }
        for fname, old_shape in sites.items():
            src = (STORE_DIR / fname).read_text()
            self.assertNotIn(old_shape, src,
                             f"{fname} still builds own_ids "
                             f"from intended ids")
            self.assertRegex(
                src, r"own_ids = provenance\.append_artifacts\(",
                f"{fname} does not take own_ids from "
                f"append_artifacts' return value")

    def _strip_mlp7_construction(self):
        trio = ["mlp7-pre-construction",
                "construction-formation-mlp7",
                "mlp7-construction-adoption"]
        provenance.remove_artifacts(self.store, trio)
        dag = json.loads((self.store
                          / "provenance.json").read_text())
        ids = {a["id"] for a in dag["artifacts"]}
        for t in trio:
            self.assertNotIn(t, ids)

    def test_construct_rollback_spares_a_foreign_node(self):
        """End-to-end on the construct path: a foreign node
        reusing the adoption id lands inside form_arch's
        check-to-append window (injected by a wrapper around
        append_artifacts); the post-append verify is then
        forced to fail. Rollback must remove the run's own
        pre/formation nodes and SPARE the foreign node."""
        self._strip_mlp7_construction()
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            tree = Path(os.environ["R3_TREE"])
            sys.path.insert(0, str(tree / "store"))
            sys.path.insert(0, str(tree / "mode63"))
            import construct, provenance
            copy_store = root / "store"
            foreign = {
                "id": "mlp7-construction-adoption",
                "kind": "program",
                "artifact": {"file": "programs/mlp7.omni"},
                "parents": [],
                "produced_by": {"date": "2026-12-08",
                                "run": "r3-foreign",
                                "tool": "rung-3 F-4 leg"}}
            real_append = provenance.append_artifacts
            def injecting_append(store_dir, nodes):
                real_append(store_dir, [foreign])
                return real_append(store_dir, nodes)
            provenance.append_artifacts = injecting_append
            calls = [0]
            real_verify = construct._prov_verify
            def failing_verify(store_dir):
                calls[0] += 1
                if calls[0] >= 2:
                    return False, "forced by the rung-3 F-4 leg"
                return real_verify(store_dir)
            construct._prov_verify = failing_verify
            decision = {"score": {"score": 0.25},
                        "affect": {"projection": {"trit": 0}},
                        "decision": "FORM"}
            record, rc = construct.form_arch(
                root, "mlp7", construct.WITNESSES["mlp7"],
                decision, "2026-12-04")
            dag = json.loads(
                (copy_store / "provenance.json").read_text())
            ids = {a["id"] for a in dag["artifacts"]}
            print(json.dumps({
                "rc": rc,
                "foreign_present":
                    "mlp7-construction-adoption" in ids,
                "pre_present":
                    "mlp7-pre-construction" in ids,
                "form_present":
                    "construction-formation-mlp7" in ids}))
        ''')
        self.assertEqual(p.returncode, 0,
                         f"{p.stdout}\n{p.stderr}")
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(rep["rc"], 2)
        self.assertTrue(rep["foreign_present"],
                        "rollback removed a node this run did "
                        "not append")
        self.assertFalse(rep["pre_present"])
        self.assertFalse(rep["form_present"])


# ---------------------------------------------------------------------------
# F-5 — DAG-tracked artifacts are protected wherever they live
# ---------------------------------------------------------------------------

class TestR3F5DagTrackedOut(CopyStoreCase):

    def test_out_refusal_covers_dag_tracked_paths(self):
        """Unit shape of the widened guard, over the copy's
        own DAG: every DAG-tracked artifact outside store/ is
        refused as an --out target; an ordinary scratch path
        is not."""
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import distill
            out = {}
            for rel in ("programs/mlp7.omni",
                        "mode63/population.py",
                        "mind/graph.omni"):
                out[rel] = distill.out_refusal(
                    root / rel, store_dir=store) is not None
            out["scratch"] = distill.out_refusal(
                root / "work" / "fine.json",
                store_dir=store) is not None
            print(json.dumps(out))
        ''')
        self.assertEqual(p.returncode, 0, p.stderr)
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        for rel in ("programs/mlp7.omni",
                    "mode63/population.py", "mind/graph.omni"):
            self.assertTrue(rep[rel],
                            f"--out onto DAG-tracked {rel} "
                            f"is not refused")
        self.assertFalse(rep["scratch"])

    def test_adjudicate_out_onto_a_program_is_refused(self):
        """Red's F-5 exhibit, rebuilt end-to-end:
        `adjudicate run --out ../programs/mlp7.omni` overwrote
        the program, rc 0. Now: rc 2, program byte-identical."""
        prog = self.root / "programs" / "mlp7.omni"
        before = sha256_file(prog)
        p = self.run_copy_tool("adjudicate.py", "run", "--out",
                               "../programs/mlp7.omni")
        self.assertEqual(p.returncode, 2,
                         f"rc={p.returncode}\n{p.stdout}\n"
                         f"{p.stderr}")
        self.assertIn("refused", p.stderr)
        self.assertEqual(sha256_file(prog), before)
        self.assert_store_untouched()

    def test_anchor_refuses_a_flipped_tracked_parent(self):
        """The cold judge's F-5 boundary: out_refusal judges
        a tracked target by resolved path — one resolution
        deep. If a parent symlink flips AFTER that judgment
        (the state this leg constructs directly), the anchor
        is the second belt: anchor_out_dir must refuse, by
        descriptor identity, a parent directory that IS a
        DAG-tracked artifact's parent outside the store.
        Control: an ordinary scratch parent anchors fine."""
        prog = self.root / "programs" / "mlp7.omni"
        before = sha256_file(prog)
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import distill
            link = root / "link"
            link.symlink_to(root / "programs",
                            target_is_directory=True)
            premise = (link.resolve()
                       == (root / "programs").resolve())
            refused = False
            try:
                fd = distill.anchor_out_dir(
                    link / "mlp7.omni", store_dir=store)
                os.close(fd)
            except distill.AnchorRefused:
                refused = True
            (root / "work").mkdir(exist_ok=True)
            ok_fd = distill.anchor_out_dir(
                root / "work" / "fine.json", store_dir=store)
            os.close(ok_fd)
            print(json.dumps({"premise": premise,
                              "refused": refused,
                              "control_anchored": True}))
        ''')
        self.assertEqual(p.returncode, 0, p.stderr)
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue(rep["premise"],
                        "the flip did not land — leg is "
                        "vacuous")
        self.assertTrue(rep["refused"],
                        "the anchor accepted a flipped "
                        "tracked-artifact parent directory")
        self.assertEqual(sha256_file(prog), before)
        self.assert_store_untouched()


# ---------------------------------------------------------------------------
# F-6 — the plant leg asserts its premise; no silent no-ops
# ---------------------------------------------------------------------------

class TestR3F6PlantPremise(CopyStoreCase):

    def test_plant_leg_cannot_silently_noop(self):
        """The H-B plant mock, rebuilt so its premise is
        observable: the compile's private dir is forced onto
        /dev/shm (a different device from the store), so on
        the pre-rung-3 tree the mock's hard-link genuinely
        raises EXDEV. The old leg swallowed that and passed
        vacuously. This leg's driver reports the premise
        outcome, and the leg passes only if the plant LANDED
        (and was refused) or there was no path to plant (the
        output argument is a descriptor)."""
        if not Path("/dev/shm").is_dir():
            self.skipTest("/dev/shm unavailable on this host")
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            store = root / "store"
            sys.path.insert(0, str(store))
            import distill
            fake_store = Path("/dev/shm/r3f6-store")
            fake_store.mkdir(exist_ok=True)
            distill.STORE_DIR = fake_store
            victim = store / "memories" / "mem_0.omni"
            outcome = {"premise": "never-attempted"}
            real_run = distill.subprocess.run
            def mock_run(argv, **kw):
                if len(argv) > 1 and argv[1] == "compile":
                    target = str(argv[-1])
                    if target.startswith("/dev/fd/"):
                        outcome["premise"] = "descriptor"
                    else:
                        try:
                            os.unlink(target)
                            os.link(victim, target)
                            outcome["premise"] = "planted"
                        except OSError as e:
                            outcome["premise"] = (
                                f"link-raised-"
                                f"{type(e).__name__}")
                return real_run(argv, **kw)
            distill.subprocess.run = mock_run
            omnic = distill.Omnic()
            work = root / "work"
            work.mkdir(exist_ok=True)
            try:
                res = omnic.compile(
                    root / "programs" / "mlp.omni",
                    work / "mlp.bc")
                outcome["compile"] = f"exit {res['exit']}"
            except Exception as e:
                outcome["compile"] = f"{type(e).__name__}: {e}"
            print(json.dumps(outcome))
        ''')
        self.assertEqual(p.returncode, 0,
                         f"{p.stdout}\n{p.stderr}")
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        if rep["premise"] == "planted":
            self.assertIn("plant", rep["compile"],
                          "the plant landed and the compile "
                          "did not refuse it")
        elif rep["premise"] == "descriptor":
            self.assertIn("exit 0", rep["compile"])
        else:
            self.fail(f"the plant premise silently failed "
                      f"({rep['premise']}) while the compile "
                      f"reported: {rep['compile']} — the leg "
                      f"would have passed vacuously")

    def test_census_tmpdir_requirement_is_documented(self):
        """The F-6 runner requirement lives in this file's
        header, where the next census operator will read it."""
        text = Path(__file__).read_text()
        header = text[:text.index('"""', text.index('"""') + 3)]
        self.assertIn("TMPDIR", header)
        self.assertIn("SAME filesystem", header)


# ---------------------------------------------------------------------------
# Claim 1.8 — the construct family forms again
# ---------------------------------------------------------------------------

def strip_mlp7_construction(store):
    trio = ["mlp7-pre-construction",
            "construction-formation-mlp7",
            "mlp7-construction-adoption"]
    provenance.remove_artifacts(store, trio)


class TestR3Claim18ConstructForms(CopyStoreCase):

    def test_form_mlp5_refuses_cleanly(self):
        """mlp5 has no construction witness — its exhaustive
        enumeration is the standing verdict — so `form mlp5`
        is a principled rc-2 refusal, not a KeyError."""
        script = REPO / "store" / "construct.py"
        p = subprocess.run([PY, str(script), "form", "mlp5"],
                           capture_output=True, text=True,
                           cwd=REPO / "store")
        self.assertEqual(p.returncode, 2,
                         f"rc={p.returncode}\n{p.stdout}\n"
                         f"{p.stderr}")
        self.assertNotIn("Traceback", p.stderr)
        self.assertIn("witness", (p.stdout + p.stderr).lower())

    def test_variant_builders_rebuild_the_adopted_sources(self):
        """For every adopted arch, the variant builder +
        adopted_source must regenerate the committed program
        byte-for-byte from the pinned seed. On the pre-rung-3
        tree every one of these raises AssertionError
        (pattern occurs 0x) because the builders substituted
        seed literals in the already-adopted working file."""
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            tree = Path(os.environ["R3_TREE"])
            sys.path.insert(0, str(tree / "store"))
            sys.path.insert(0, str(tree / "mode63"))
            import construct, construct_exact
            import construct_penta, construct_trio
            out = {}
            for arch in ("mlp7", "mlp2l"):
                got = construct.adopted_source(
                    arch, construct.WITNESSES[arch],
                    "2026-12-04")
                want = (tree / "programs"
                        / f"{arch}.omni").read_text()
                out[arch] = got == want
            got = construct_exact.adopted_source(
                construct_exact.WITNESS, "2026-12-04")
            out["mlp11x2"] = got == (
                tree / "programs" / "mlp11x2.omni").read_text()
            got = construct_penta.adopted_source(
                construct_penta.WITNESS, "2026-12-04")
            out["mlp11"] = got == (
                tree / "programs" / "mlp11.omni").read_text()
            got = construct_trio.adopted_source(
                construct_trio.WITNESS, "2026-12-04")
            out["mlp11t"] = got == (
                tree / "programs" / "mlp11t.omni").read_text()
            print(json.dumps(out))
        ''')
        self.assertEqual(p.returncode, 0,
                         f"{p.stdout}\n{p.stderr}")
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        for arch, ok in rep.items():
            self.assertTrue(ok, f"{arch}: adopted_source does "
                                f"not regenerate the committed "
                                f"program")

    def test_mlp7_formation_replays_end_to_end(self):
        """The full formation discipline, replayed against a
        copy whose DAG is rewound past the mlp7 construction
        (the state the original adoption faced): compile,
        routes, golden walk, locked DAG append, verify —
        verdict ADOPTED, rc 0, and the copy verifies after."""
        strip_mlp7_construction(self.store)
        # Rewind the program file to the SEED as well: the
        # pre-construction node's hash covers prog_before,
        # which in the original adoption was the seed file
        # the adoption replaced. A replay that leaves the
        # adopted program in place fails verify honestly —
        # the rewind must restore the state the adoption
        # actually faced.
        # construct.py's NEURON_GROWTH_HEAD pin, of record.
        seed = subprocess.run(
            ["git", "show",
             "474064511edbd65d7ae302aa0278104f04e3e387"
             ":programs/mlp7.omni"],
            cwd=REPO, capture_output=True, text=True)
        self.assertEqual(seed.returncode, 0, seed.stderr)
        (self.root / "programs" / "mlp7.omni").write_text(
            seed.stdout)
        p = self.run_driver('''
            import json, os, sys
            from pathlib import Path
            root = Path(os.environ["R3_ROOT"])
            tree = Path(os.environ["R3_TREE"])
            sys.path.insert(0, str(tree / "store"))
            sys.path.insert(0, str(tree / "mode63"))
            import construct
            decision = {"score": {"score": 0.25},
                        "affect": {"projection": {"trit": 0}},
                        "decision": "FORM"}
            record, rc = construct.form_arch(
                root, "mlp7", construct.WITNESSES["mlp7"],
                decision, "2026-12-04")
            dag = json.loads((root / "store"
                              / "provenance.json").read_text())
            ids = {a["id"] for a in dag["artifacts"]}
            print(json.dumps({
                "rc": rc, "verdict": record["verdict"],
                "nodes": sorted(
                    i for i in ids if "mlp7" in i
                    and "construction" in i)}))
        ''')
        self.assertEqual(p.returncode, 0,
                         f"{p.stdout}\n{p.stderr}")
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(rep["rc"], 0, rep)
        self.assertEqual(rep["verdict"], "ADOPTED")
        for nid in ("mlp7-pre-construction",
                    "construction-formation-mlp7",
                    "mlp7-construction-adoption"):
            self.assertIn(nid, rep["nodes"])
        v = self.run_copy_tool("provenance.py", "verify")
        self.assertEqual(v.returncode, 0,
                         f"copy does not verify after the "
                         f"replay:\n{v.stdout}\n{v.stderr}")


if __name__ == "__main__":
    unittest.main()
