"""Race rung 2 — BL-33's three new HIGHs + the M-B decision.

BL-31 closed the write-guard races Red demonstrated then.
BL-33 (Grok's charter re-attack on the rung-1 tree, 6d6c7e0)
found the guard's next layer:

H-A  out_refusal judges the --out target by its resolved
     path; anchor_dir then opens the parent by its SPELLING.
     A parent symlink flipped between the two resolutions —
     safe at refusal time, the store's memories at anchor
     time — made the anchored descriptor pin the store, and
     the fresh-write unlink destroyed the live memory the
     flipped path named (Red's flip primitive: 10,080/20,000
     refusal passes, 4,428 anchored into the store; the e2e
     filing won attempt 5). The fix is on the descriptor:
     distill.anchor_out_dir fstats the anchored fd and
     refuses if its (device, inode) is the store directory
     or any directory under it, unless the resolved target
     is the caller's own sanctioned record.

H-B  omnic's "private" temp (BL-31 H4) sat in the shared
     work directory: readdir-visible, its name carrying the
     pid and 64 random bits a watcher never has to guess —
     it READS the name, unlinks it, and hardlinks a marked
     memory in its place before omnic opens it; omnic's
     write then lands in the memory (Red: distill --pair,
     attempt 1). The temp now lives in a private mkdtemp
     directory (mode 0700) at the store root — outside the
     shared work directory, Red's prescribed shape — and
     its (device, inode) and link count are verified before
     anything lands.

H-C  adjudicate.py, trust.py, affect.py took a completely
     unguarded --out (the BL-29 F-1 class; each overwrote
     mem_0, rc 0); formation_traces.py and trust.py's
     --annotated-out were the same by inspection. All are
     under out_refusal + anchor_out_dir + fresh-write now.

M-B  No store tool took a lock, and curriculum.py's
     post-write rollback restored a pre-legs snapshot of
     provenance.json — silently erasing anything appended
     while the legs ran, a concurrent importance.py marking
     being the named victim. The rung's decision (recorded
     in provenance.py): snapshot-restore of the DAG is
     BANNED; every DAG write is a locked merge under the
     store's provenance lock; rollback is surgical removal
     of exactly the failing run's own nodes.

Every leg runs against a COPY of the store (in-tree, per
the git-blob constraint). The attack legs fail on 6d6c7e0
and pass here; the fail-on-base record is the rung
evidence.
"""

import hashlib
import json
import os
import shutil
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
import provenance  # noqa: E402
import surprise  # noqa: E402

DATE = "2026-12-03"
MEM0 = "mem_0.omni"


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
        self.root = Path(tempfile.mkdtemp(prefix="bl33-",
                                           dir=REPO))
        self.copy = surprise.copy_store(self.root)
        self.before = mem_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def assert_memories_untouched(self):
        self.assertEqual(mem_hashes(self.copy), self.before)

    def assert_store_untouched(self):
        self.assert_memories_untouched()
        self.assertEqual(verify_rc(self.copy), 0)

    def assert_no_memory_verify_failure(self):
        # For legs whose sanctioned writes rewrite a gate
        # record file inside the copy (deterministic content,
        # not necessarily the committed bytes): the invariant
        # is that no verify failure names a MEMORY.
        r = run_copy_tool(self.copy, "provenance.py", "verify")
        mem_fails = [ln for ln in r.stdout.splitlines()
                     if ln.startswith("FAIL mem_")]
        self.assertEqual(mem_fails, [])


# ---------------------------------------------------------------------------
# H-A — the anchor itself is identity-checked.
# ---------------------------------------------------------------------------

class TestHAAnchorUnit(CopyStoreCase):
    """Deterministic legs against distill.anchor_out_dir:
    the flip Red raced, presented to the anchor directly."""

    def test_parent_symlink_into_memories_refused(self):
        lnk = self.root / "lnk"
        lnk.symlink_to(self.copy / "memories")
        with self.assertRaises(distill.AnchorRefused):
            distill.anchor_out_dir(lnk / MEM0,
                                   store_dir=self.copy)

    def test_parent_symlink_into_records_refused_for_other_file(self):
        lnk = self.root / "lnk"
        lnk.symlink_to(self.copy / "records")
        own = self.copy / "records" / "some-tool-run.json"
        with self.assertRaises(distill.AnchorRefused):
            distill.anchor_out_dir(lnk / "another-tools.json",
                                   store_dir=self.copy,
                                   allow_files=(own,))

    def test_own_record_in_records_anchors(self):
        own = self.copy / "records" / "some-tool-run.json"
        fd = distill.anchor_out_dir(own, store_dir=self.copy,
                                    allow_files=(own,))
        try:
            st = os.fstat(fd)
            want = os.stat(self.copy / "records")
            self.assertEqual((st.st_dev, st.st_ino),
                             (want.st_dev, want.st_ino))
        finally:
            os.close(fd)

    def test_safe_parent_anchors_and_lands_there(self):
        safe = self.root / "safe"
        safe.mkdir()
        lnk = self.root / "lnk"
        lnk.symlink_to(safe)
        fd = distill.anchor_out_dir(lnk / "record.json",
                                    store_dir=self.copy)
        try:
            distill.fresh_write_text(lnk / "record.json",
                                     "{}\n", dir_fd=fd)
        finally:
            os.close(fd)
        self.assertTrue((safe / "record.json").exists())
        self.assert_store_untouched()


class TestHAFlipFiling(CopyStoreCase):
    """Red's flip primitive against a live anchored caller:
    the --out parent symlink toggles between a safe directory
    and the copy's memories for the whole of every filing
    run. On 6d6c7e0 some run anchors the flipped parent and
    the fresh write destroys mem_0; here every run either
    lands in the safe directory or refuses, and mem_0's bytes
    never change."""

    def test_continuous_flip_never_lands_in_the_store(self):
        safe = self.root / "safe"
        safe.mkdir()
        lnk = self.root / "lnk"
        lnk.symlink_to(safe)
        stop = []

        def flipper():
            targets = (safe, self.copy / "memories")
            i = 0
            while not stop:
                try:
                    lnk.unlink()
                    lnk.symlink_to(targets[i % 2])
                except OSError:
                    pass
                i += 1
                # Dwell longer on safe so the positive path
                # (a clean landing) is exercised too; the
                # memories dwells still cover the
                # refusal->anchor window across 30 runs.
                time.sleep(0.002 if i % 2 == 0 else 0.0003)

        t = threading.Thread(target=flipper, daemon=True)
        t.start()
        try:
            for _ in range(30):
                r = run_copy_tool(self.copy, "filing.py",
                                  "build-index",
                                  "--out", str(lnk / MEM0))
                self.assertIn(r.returncode, (0, 2),
                              r.stdout[-300:] + r.stderr[-300:])
                self.assert_memories_untouched()
        finally:
            stop.append(True)
            t.join(timeout=10)
        # The positive path is asserted DETERMINISTICALLY,
        # not as a race outcome (the rung-2 cold judge's F1:
        # under load the flipper's dwell schedule can starve
        # every run to rc 2 with the safety invariant fully
        # intact — a red that means nothing). With the flip
        # stopped and the parent stable on the safe directory,
        # the same call must land, rc 0, in the safe dir.
        try:
            lnk.unlink()
        except OSError:
            pass
        lnk.symlink_to(safe)
        r = run_copy_tool(self.copy, "filing.py", "build-index",
                          "--out", str(lnk / MEM0))
        self.assertEqual(r.returncode, 0,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assertTrue((safe / MEM0).exists())
        self.assert_store_untouched()


# ---------------------------------------------------------------------------
# H-B — omnic's temp is outside the watched directory, and
# its identity is verified before anything lands.
# ---------------------------------------------------------------------------

class TestHBCompileUnit(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="bl33-hb-"))
        self.src = REPO / "programs" / "mlp.omni"

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def test_compile_clean_private_and_no_leftovers(self):
        out = self.td / "out.omni_bc"
        c = distill.Omnic().compile(self.src, out)
        self.assertEqual(c["exit"], 0, c)
        self.assertTrue(c["bc_words"])
        self.assertEqual(out.stat().st_nlink, 1)
        leftovers = [n for n in os.listdir(STORE)
                     if n.startswith(".omnic-priv-")]
        self.assertEqual(leftovers, [])

    def test_compile_output_cannot_be_planted(self):
        # SUPERSEDED SHAPE (BL-34 F-1/F-6, rung 3): this leg
        # was test_identity_check_refuses_a_reached_plant —
        # the same planting mock, asserting the H-B identity
        # check refused the landing. Red's F-1 showed the
        # refusal came AFTER omnic's bytes had already been
        # written through the plant (the sacrificial file
        # received the write; only the landing was refused),
        # and F-6 showed the leg's own premise could silently
        # no-op (the mock's os.link EXDEV, swallowed). Rung 3
        # removes the path from the invocation: omnic
        # receives /dev/fd/<fd> of the O_EXCL temp, so the
        # mock's plant has nothing to unlink or link, the
        # sacrificial file never receives a byte, and the
        # compile lands normally. The premise-asserting form
        # of this leg lives in test_write_guard_races3
        # (TestR3F6PlantPremise).
        victim = self.td / "sacrificial.omni"
        victim.write_bytes(b"sacrificial\n")
        target = self.td / "out.omni_bc"
        target.write_bytes(b"previous bytes\n")
        real_run = distill.subprocess.run
        seen = []

        def planting_run(argv, **kw):
            seen.append(str(argv[-1]))
            tmp = Path(argv[-1])
            try:
                tmp.unlink()
                os.link(victim, tmp)
            except OSError:
                pass
            return real_run(argv, **kw)

        distill.subprocess.run = planting_run
        try:
            c = distill.Omnic().compile(self.src, target)
        finally:
            distill.subprocess.run = real_run
        self.assertTrue(seen and seen[0].startswith("/dev/fd/"),
                        f"omnic received a path: {seen}")
        self.assertEqual(c["exit"], 0, c)
        self.assertTrue(c["bc_words"])
        self.assertEqual(victim.read_bytes(), b"sacrificial\n")
        self.assertNotEqual(target.read_bytes(),
                            b"previous bytes\n")
        leftovers = [n for n in os.listdir(STORE)
                     if n.startswith(".omnic-priv-")]
        self.assertEqual(leftovers, [])

    def test_compile_cross_filesystem_target(self):
        # The target lives under the default temp dir, a
        # different filesystem from the store on this box.
        # Since BL-34 F-1 the landing is ALWAYS the
        # descriptor-read + fresh-write (no rename of the
        # temp remains), so cross-filesystem targets are the
        # ordinary case, not a fallback.
        out = self.td / "out.omni_bc"
        c = distill.Omnic().compile(self.src, out)
        self.assertEqual(c["exit"], 0, c)
        self.assertTrue(c["bc_words"])
        self.assertTrue(out.exists())


class TestHBWatcherPair(CopyStoreCase):
    """Red's e2e: a watcher on the shared work directory for
    the whole distill --pair run, planting a hardlink to
    mem_0 at every temp-looking name the moment it appears
    (descending into any visible directory). On 6d6c7e0 the
    temp sat in that directory and mem_0 was destroyed on
    the first compile; here no plantable name is ever
    visible in the work directory."""

    def test_watcher_never_reaches_a_temp(self):
        mem0 = self.copy / "memories" / MEM0
        stop = []
        seen = set()
        plants = []
        observed = []
        state = {"bc_dir": None}

        def watcher():
            while not stop:
                bc_dir = state["bc_dir"]
                if bc_dir is None:
                    time.sleep(0.0005)
                    continue
                try:
                    names = os.listdir(bc_dir)
                except OSError:
                    time.sleep(0.0005)
                    continue
                if names:
                    observed.append(True)
                for n in names:
                    key = (str(bc_dir), n)
                    if key in seen:
                        continue
                    seen.add(key)
                    p = bc_dir / n
                    try:
                        if p.is_dir():
                            for m in os.listdir(p):
                                q = p / m
                                os.unlink(q)
                                os.link(mem0, q)
                                plants.append(str(q))
                        elif ".tmp-" in n or "priv" in n:
                            os.unlink(p)
                            os.link(mem0, p)
                            plants.append(str(p))
                    except OSError:
                        pass
                time.sleep(0.0005)

        t = threading.Thread(target=watcher, daemon=True)
        t.start()
        try:
            # A single --pair run is sub-second; Red's win
            # came inside one, but the leg repeats the run so
            # the watcher gets the full distribution of
            # windows — and asserts after every run.
            for i in range(15):
                work = self.root / f"work{i}"
                out = self.root / f"rec{i}.json"
                state["bc_dir"] = work / "bc"
                r = run_copy_tool(self.copy, "distill.py",
                                  "--pair", "mem_0", "mem_1",
                                  "--work", str(work),
                                  "--out", str(out))
                self.assertIn(r.returncode, (0, 1),
                              r.stdout[-300:] + r.stderr[-300:])
                self.assertTrue(out.exists())
                self.assert_memories_untouched()
        finally:
            stop.append(True)
            t.join(timeout=10)
        self.assertTrue(observed, "the watcher never saw the "
                                  "work directory populated; "
                                  "the race was not exercised")
        self.assert_store_untouched()
        leftovers = [n for n in os.listdir(self.copy)
                     if n.startswith(".omnic-priv-")]
        self.assertEqual(leftovers, [])


# ---------------------------------------------------------------------------
# H-C — the four unguarded tools are under the discipline.
# ---------------------------------------------------------------------------

class TestHCRefusals(CopyStoreCase):
    """Each tool refuses --out at a live memory (rc 2, the
    memory byte-identical) and still writes its own
    sanctioned record. On 6d6c7e0 the refusal legs wrote
    through, rc 0."""

    @property
    def mem0(self):
        return self.copy / "memories" / MEM0

    def test_adjudicate_run_refuses_a_memory(self):
        r = run_copy_tool(self.copy, "adjudicate.py", "run",
                          "--out", str(self.mem0))
        self.assertEqual(r.returncode, 2,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assert_store_untouched()

    def test_adjudicate_run_writes_its_own_record(self):
        own = self.copy / "records" / \
            f"trust-adjudication-run-{DATE}.json"
        r = run_copy_tool(self.copy, "adjudicate.py", "run",
                          "--out", str(own))
        self.assertEqual(r.returncode, 0,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assertTrue(own.exists())
        self.assert_memories_untouched()
        self.assert_no_memory_verify_failure()

    def test_trust_replay_refuses_a_memory(self):
        r = run_copy_tool(self.copy, "trust.py", "replay",
                          "--out", str(self.mem0))
        self.assertEqual(r.returncode, 2,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assert_store_untouched()

    def test_trust_gate_run_annotated_out_refuses_a_memory(self):
        own = self.copy / "records" / \
            f"source-trust-run-{DATE}.json"
        r = run_copy_tool(self.copy, "trust.py", "gate-run",
                          "--out", str(own),
                          "--annotated-out", str(self.mem0))
        self.assertEqual(r.returncode, 2,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assert_store_untouched()

    def test_trust_gate_run_writes_both_own_records(self):
        own = self.copy / "records" / \
            f"source-trust-run-{DATE}.json"
        annotated = self.copy / "records" / \
            "fact-conflict-check-2026-12-03-trust-annotated.json"
        r = run_copy_tool(self.copy, "trust.py", "gate-run",
                          "--out", str(own),
                          "--annotated-out", str(annotated))
        self.assertEqual(r.returncode, 0,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assertTrue(annotated.exists())
        self.assert_memories_untouched()
        self.assert_no_memory_verify_failure()

    def test_affect_run_refuses_a_memory(self):
        scenario = self.copy / "fixtures" / \
            "affect-scenario-gate.json"
        r = run_copy_tool(self.copy, "affect.py", "run",
                          "--scenario", str(scenario),
                          "--out", str(self.mem0))
        self.assertEqual(r.returncode, 2,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assert_store_untouched()

    def test_affect_run_writes_its_own_record(self):
        scenario = self.copy / "fixtures" / \
            "affect-scenario-gate.json"
        own = self.copy / "records" / f"affect-run-{DATE}.json"
        r = run_copy_tool(self.copy, "affect.py", "run",
                          "--scenario", str(scenario),
                          "--out", str(own))
        self.assertEqual(r.returncode, 0,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assertTrue(own.exists())
        self.assert_memories_untouched()
        self.assert_no_memory_verify_failure()

    def test_formation_traces_gate_run_refuses_a_memory(self):
        r = run_copy_tool(self.copy, "formation_traces.py",
                          "gate-run", "--out", str(self.mem0))
        self.assertEqual(r.returncode, 2,
                         r.stdout[-300:] + r.stderr[-300:])
        self.assert_store_untouched()

    def test_formation_traces_gate_run_writes_its_own_record(self):
        own = self.copy / "records" / \
            "formation-traces-run-2026-12-03.json"
        r = run_copy_tool(self.copy, "formation_traces.py",
                          "gate-run", "--out", str(own))
        self.assertTrue(own.exists(),
                        r.stdout[-300:] + r.stderr[-300:])
        self.assert_memories_untouched()
        self.assert_no_memory_verify_failure()

    def test_all_four_tools_carry_the_discipline(self):
        for name in ("adjudicate.py", "trust.py", "affect.py",
                     "formation_traces.py"):
            src = (STORE / name).read_text()
            self.assertIn("out_refusal", src, name)
            self.assertIn("anchor_out_dir", src, name)
            self.assertIn("fresh_write", src, name)


# ---------------------------------------------------------------------------
# M-B — locked merges; snapshot-restore is extinct.
# ---------------------------------------------------------------------------

class TestMBLocking(CopyStoreCase):
    def _git_blob_artifact(self):
        dag = json.loads(
            (self.copy / "provenance.json").read_text())
        for node in dag["artifacts"]:
            if "git_blob" in node.get("artifact", {}):
                return dict(node["artifact"])
        self.fail("no git_blob node to clone an artifact from")

    def _node(self, artifact, node_id):
        return {"artifact": artifact, "id": node_id,
                "kind": "mb-locking-test", "parents": [],
                "produced_by": {"date": DATE, "run": "mb-test",
                                "tool": "store/tests/"
                                        "test_write_guard_"
                                        "races2.py"},
                "sha256": "0" * 64}

    def test_concurrent_appends_both_land(self):
        # git_blob artifacts verify by `git show`, so cloned
        # specs keep the copied DAG verifiable.
        artifact = self._git_blob_artifact()
        # sha256 must be the blob's real hash for verify:
        dag = json.loads(
            (self.copy / "provenance.json").read_text())
        real = next(n for n in dag["artifacts"]
                    if n.get("artifact") == artifact)
        errors = []

        def append_set(tag):
            try:
                nodes = []
                for i in range(20):
                    n = self._node(artifact, f"mb-{tag}-{i}")
                    n["sha256"] = real["sha256"]
                    nodes.append(n)
                provenance.append_artifacts(self.copy, nodes)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=append_set, args=(t,))
                   for t in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        self.assertEqual(errors, [])
        dag = json.loads(
            (self.copy / "provenance.json").read_text())
        ids = {n["id"] for n in dag["artifacts"]}
        for tag in ("a", "b"):
            for i in range(20):
                self.assertIn(f"mb-{tag}-{i}", ids)
        self.assertEqual(verify_rc(self.copy), 0)

    def test_remove_artifacts_removes_only_its_own(self):
        artifact = self._git_blob_artifact()
        dag = json.loads(
            (self.copy / "provenance.json").read_text())
        real = next(n for n in dag["artifacts"]
                    if n.get("artifact") == artifact)
        mine, theirs = [], []
        for tag, acc in (("mine", mine), ("theirs", theirs)):
            for i in range(3):
                n = self._node(artifact, f"mb-rm-{tag}-{i}")
                n["sha256"] = real["sha256"]
                acc.append(n)
        provenance.append_artifacts(self.copy, mine + theirs)
        removed = provenance.remove_artifacts(
            self.copy, [n["id"] for n in mine])
        self.assertEqual(removed, 3)
        dag = json.loads(
            (self.copy / "provenance.json").read_text())
        ids = {n["id"] for n in dag["artifacts"]}
        for n in mine:
            self.assertNotIn(n["id"], ids)
        for n in theirs:
            self.assertIn(n["id"], ids)
        self.assertEqual(verify_rc(self.copy), 0)

    def test_curriculum_rollback_preserves_a_concurrent_mark(self):
        # The M-B interleaving, deterministically: a driver
        # inside the copied store adopts a fake lesson with
        # the heavy legs stubbed; during the POST-WRITE leg
        # it marks mem_0 important, then the leg fails, so
        # curriculum's rollback fires. On 6d6c7e0 the rollback
        # restored the pre-legs snapshot and the marking was
        # silently erased; here the rollback removes only
        # the adoption's own nodes and the marking survives.
        driver = self.root / "driver_mb.py"
        driver.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "root = Path(__file__).resolve().parent\n"
            "sys.path.insert(0, str(root / 'store'))\n"
            "import curriculum, importance\n"
            "store = root / 'store'\n"
            "curr = store / 'curriculum'\n"
            "src = sorted(curr.glob('*.omni'))[0]\n"
            "(curr / 'fake_mb.omni').write_bytes("
            "src.read_bytes())\n"
            "(curr / 'fake_mb.goldens.json').write_text("
            "json.dumps({'cases': []}))\n"
            "curriculum.LESSON_OF['fake_mb'] = "
            "(99, 'M-B interleaving fake')\n"
            "class FakeOmnic:\n"
            "    def compile(self, src, out):\n"
            "        return {'exit': 0, 'bc_words': 10,"
            " 'stderr': ''}\n"
            "calls = {'n': 0}\n"
            "def run_goldens_stub(src, cases):\n"
            "    calls['n'] += 1\n"
            "    if calls['n'] == 2:\n"
            "        rec, rc = importance.mark_memory("
            "store, 'mem_0', today='2026-12-07')\n"
            "        print('MARK rc', rc)\n"
            "    return {}\n"
            "def routes_pass_stub(rep):\n"
            "    return calls['n'] < 2\n"
            "curriculum.run_goldens = run_goldens_stub\n"
            "curriculum.routes_pass = routes_pass_stub\n"
            "rc = curriculum.adopt('fake_mb', FakeOmnic())\n"
            "print('ADOPT rc', rc)\n"
            "print('IMPORTANT', importance.is_important("
            "store, 'mem_0'))\n")
        r = subprocess.run([sys.executable, str(driver)],
                           capture_output=True, text=True,
                           timeout=600)
        self.assertEqual(r.returncode, 0,
                         r.stdout[-500:] + r.stderr[-500:])
        self.assertIn("ADOPT rc 1", r.stdout)
        self.assertIn("IMPORTANT True", r.stdout)
        # The rollback still did its own job: the adoption's
        # nodes and record are gone.
        dag = json.loads(
            (self.copy / "provenance.json").read_text())
        ids = {n["id"] for n in dag["artifacts"]}
        self.assertNotIn("lesson-fake_mb", ids)
        self.assertTrue(importance.is_important(self.copy,
                                                "mem_0"))
        self.assertEqual(verify_rc(self.copy), 0)

    def test_no_snapshot_restore_shape_remains(self):
        for name in ("curriculum.py", "construct.py",
                     "construct_exact.py", "construct_penta.py",
                     "construct_trio.py", "form.py",
                     "surprise.py", "importance.py"):
            src = (STORE / name).read_text()
            self.assertNotIn("dag_before", src, name)
            self.assertNotIn("write_bytes(dag_before)", src,
                             name)


if __name__ == "__main__":
    unittest.main()
