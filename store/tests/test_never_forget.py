#!/usr/bin/env python3
"""The never-forget marker — BL-27 finding F-2, closed as code.

Grok's BL-27 audit found Caleb's founding constraint ("We don't
want to forget memories that are important, ever", 2026-12-03)
was doctrine only: no `important` marker existed in the code, so
nothing structural stopped a forgetting, decay, or
replacement-by-abstraction path from taking an important memory.
store/importance.py is the marker; this suite pins its contract:

  (a) survival under distill — an important memory survives a
      distill run that ADOPTS an abstraction over its unimportant
      neighbors: it is excluded from the rewrite set, the
      exclusion is in the gate record, and its bytes are
      untouched. (The scratch corpus is grown by three formed
      memories first: on the bare 8-memory corpus the adopted
      abstraction's margin is exactly one instance wide, so any
      single exclusion would flip the verdict on MDL arithmetic
      alone and the survival claim could not be separated from
      the pricing.)
  (b) persistence — an explicitly marked memory's marker is read
      back from the store on disk by a fresh process, the copied
      DAG verifies with the marker in place, the audit view tags
      the memory, and the memory's own bytes never moved.
  (c) both marking paths produce the marker — the formation
      gate (a high-surprise gated formation is marked by the
      gate, a merely-formable one is not) and explicit marking
      (form.py --important at formation; importance.mark_memory
      post-hoc, covered in (b)'s class).
  (d) candidacy — an important memory cannot be chosen as a
      distill candidate even when it is the highest-MDL-gain
      candidate the store has: mem_1 is half of the adopted
      pack_mem pair (+55.45 nats, the largest gain on record),
      and marking it refuses the full grown run outright.
  (e) no disturbance — with nothing marked, a distill record
      carries no never_forget key (the pre-guard gate's bytes),
      and the consolidation scheduler's orders are untouched;
      with mem_1 marked, the scheduler scores it but never
      orders it.

Everything runs against copied stores; the live store is never
a target. Run: python3 store/tests/test_never_forget.py
"""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
REPO = STORE.parent
sys.path.insert(0, str(STORE))

import form  # noqa: E402
import importance  # noqa: E402
import surprise  # noqa: E402

DATE = "2026-12-03"  # the store's frozen gate date


def plain_copy(td):
    """A bare copytree copy (test_distill's style): enough for
    tools that do not verify the DAG."""
    copy = Path(td) / "store"
    shutil.copytree(STORE, copy,
                    ignore=shutil.ignore_patterns("__pycache__"))
    return copy


def mem_hashes(store_dir):
    out = {}
    for f in sorted((Path(store_dir) / "memories").glob("*")):
        if f.is_file():
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def dag_nodes(store_dir):
    dag = json.loads((Path(store_dir) / "provenance.json")
                     .read_text())
    return {a["id"]: a for a in dag["artifacts"]}


def run_copy_tool(store_dir, script, *args):
    return subprocess.run(
        [sys.executable, str(Path(store_dir) / script), *args],
        capture_output=True, text=True)


class TestGateMarkerUnit(unittest.TestCase):
    """The threshold and the marker shapes, no store involved."""

    def decision(self, score):
        return {"score": {"score": score, "shape_error": score,
                          "value_error": 0.0, "behavior_error": 0.0},
                "affect": {"projection": {"trit": 1,
                                          "outer_threshold": 0.1875}}}

    def test_at_and_above_the_bar_marks(self):
        for score in (0.5, 0.75, 1.0):
            mk = importance.gate_marker(self.decision(score), DATE)
            self.assertIsNotNone(mk, score)
            self.assertEqual(mk["marked_by"], "formation-gate")
            self.assertEqual(mk["basis"]["surprise_score"], score)
            self.assertEqual(mk["basis"]["score_min"],
                             importance.IMPORTANCE_SCORE_MIN)

    def test_below_the_bar_does_not_mark(self):
        # 0.3 clears the formation bar (~0.2143) but is not
        # importance: kept, not protected.
        for score in (0.0, 0.2143, 0.3, 0.4999):
            self.assertIsNone(
                importance.gate_marker(self.decision(score), DATE),
                score)

    def test_explicit_marker_shape(self):
        mk = importance.explicit_marker(DATE, reason="founding")
        self.assertEqual(mk["marked_by"], "explicit")
        self.assertEqual(mk["basis"]["reason"], "founding")


class TestExplicitMarkingPersistence(unittest.TestCase):
    """(b) + the post-hoc half of (c): mark mem_3 in a copied
    store and read the marker back cold. The copy is a full
    copy_store copy: marking runs the DAG verify as its
    precondition, and the DAG names artifacts outside store/."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="neverforget-b-",
                                          dir=REPO))
        self.copy = surprise.copy_store(self.root)
        self.before = mem_hashes(self.copy)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_marker_persists_across_save_load(self):
        record, rc = importance.mark_memory(
            self.copy, "mem_3", today=DATE, reason="test (b)")
        self.assertEqual(rc, 0, record)
        self.assertEqual(record["verdict"], "MARKED")

        # Fresh load from disk — nothing in-process is consulted.
        nodes = dag_nodes(self.copy)
        mk = importance.marker_of(nodes["mem_3"])
        self.assertIsNotNone(mk)
        self.assertEqual(mk["marked_by"], "explicit")
        self.assertEqual(mk["date"], DATE)
        self.assertEqual(mk["basis"]["reason"], "test (b)")
        self.assertEqual(importance.important_ids(self.copy),
                         ["mem_3"])
        self.assertTrue(importance.is_important(self.copy, "mem_3"))
        self.assertFalse(importance.is_important(self.copy, "mem_0"))

        # The marking is itself provenance: a record file and a
        # DAG node parented on the memory it protects.
        rec = self.copy / "records" / \
            importance.marking_record_name("mem_3", DATE)
        self.assertTrue(rec.exists())
        node = nodes[importance.marking_node_id("mem_3")]
        self.assertEqual(node["kind"], "importance-marking")
        self.assertEqual(node["parents"], ["mem_3"])
        self.assertEqual(node["sha256"],
                         hashlib.sha256(rec.read_bytes()).hexdigest())

        # The copied DAG verifies with the marker in place, and a
        # fresh process (the copy's own CLI) reads the trit back.
        r = run_copy_tool(self.copy, "provenance.py", "verify")
        self.assertEqual(r.returncode, 0, r.stdout[-500:])
        r = run_copy_tool(self.copy, "importance.py", "check",
                          "mem_3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("+1 (important", r.stdout)

        # The audit view tags the marked memory.
        r = run_copy_tool(self.copy, "provenance.py", "ancestry",
                          "mem_3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("IMPORTANT — never-forget", r.stdout)

        # The memory's own bytes never moved: the marker lives on
        # the node, not in the content the node's hash covers.
        self.assertEqual(mem_hashes(self.copy), self.before)

    def test_marking_is_idempotent_and_refuses_unknown(self):
        _rec, rc = importance.mark_memory(self.copy, "mem_3",
                                          today=DATE)
        self.assertEqual(rc, 0)
        record, rc = importance.mark_memory(self.copy, "mem_3",
                                            today=DATE)
        self.assertEqual(rc, 0)
        self.assertIn("ALREADY MARKED", record["verdict"])
        record, rc = importance.mark_memory(self.copy, "mem_99",
                                            today=DATE)
        self.assertEqual(rc, 2)
        self.assertIn("no memory node", record["verdict"])


class TestDistillEnforcement(unittest.TestCase):
    """(a), (d), and the distill half of (e). Each test gets a
    fresh plain copy; marking is done on the copy only."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="neverforget-d-"))

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def run_distill(self, copy, pair, instances):
        out = self.td / "record.json"
        cmd = [sys.executable, str(copy / "distill.py"),
               "--pair", *pair]
        if instances:
            cmd += ["--instance", *instances]
        cmd += ["--work", str(self.td / "work"), "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        rec = json.loads(out.read_text()) if out.exists() else None
        return r, rec

    def test_important_instance_survives_an_adopting_run(self):
        # Grow the scratch corpus by three formed, unimportant
        # memories so the abstraction's margin is wider than one
        # instance (see the module docstring).
        root = Path(tempfile.mkdtemp(prefix="neverforget-a-",
                                     dir=REPO))
        try:
            copy = surprise.copy_store(root)
            for value, name in ((11, "growth one"),
                                (22, "growth two"),
                                (33, "growth three")):
                r = run_copy_tool(
                    copy, "form.py", "form", "--value", str(value),
                    "--name", name, "--date", DATE)
                self.assertEqual(r.returncode, 0, r.stdout[-400:])
            _rec, rc = importance.mark_memory(copy, "mem_3",
                                              today=DATE)
            self.assertEqual(rc, 0)
            before = mem_hashes(copy)

            r, rec = self.run_distill(
                copy, ("mem_0", "mem_1"),
                [f"mem_{i}" for i in (3, 4, 5, 6, 7, 8, 9, 10, 11)])
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertEqual(rec["verdict"], 1, rec["verdict_reason"])
            # The exemption is on record, and mem_3 is nowhere in
            # the rewrite set or the candidate.
            self.assertEqual(rec["never_forget"]
                             ["excluded_instances"], ["mem_3"])
            self.assertEqual(rec["never_forget"]
                             ["important_in_pair"], [])
            self.assertNotIn("mem_3.omni", rec["mdl_rewrite_set"])
            self.assertEqual(len(rec["mdl_rewrite_set"]), 10)
            self.assertEqual(
                [w["id"] for w in rec["candidate"]["rewritten"]],
                ["mem_0", "mem_1"] +
                [f"mem_{i}" for i in (4, 5, 6, 7, 8, 9, 10, 11)])
            # The arithmetic prices the exemption exactly: 11
            # memories, 605 tokens before; the untouched mem_3
            # (55) + the abstraction (59) + ten rewrites (47
            # each) after.
            self.assertEqual(rec["mdl"]["tokens_before"], 605)
            self.assertEqual(rec["mdl"]["tokens_after"], 584)
            self.assertAlmostEqual(rec["mdl"]["delta_mdl_nats"],
                                   21 * 16 * math.log(2), places=9)
            # Survival is byte-level: every original, the marked
            # one included, is untouched by the run.
            self.assertEqual(mem_hashes(copy), before)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_important_pair_member_refuses_the_grown_run(self):
        root = Path(tempfile.mkdtemp(prefix="neverforget-d-",
                                     dir=REPO))
        try:
            copy = surprise.copy_store(root)
            _rec, rc = importance.mark_memory(copy, "mem_1",
                                              today=DATE)
            self.assertEqual(rc, 0)
            before = mem_hashes(copy)
            # The highest-MDL-gain candidacy on record: the
            # adopted pack_mem set, +55.45 nats. Marking mem_1
            # removes it from candidacy entirely — the run is
            # refused before any candidate exists.
            r, rec = self.run_distill(
                copy, ("mem_0", "mem_1"),
                [f"mem_{i}" for i in (3, 4, 5, 6, 7, 8)])
            self.assertEqual(r.returncode, 1)
            self.assertNotIn("Traceback", r.stderr)
            self.assertEqual(rec["verdict"], -1)
            self.assertIn("never-forget", rec["verdict_reason"])
            self.assertEqual(rec["never_forget"]
                             ["important_in_pair"], ["mem_1"])
            self.assertNotIn("candidate", rec)
            self.assertEqual(mem_hashes(copy), before)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_unmarked_run_carries_no_never_forget_key(self):
        copy = plain_copy(self.td)
        r, rec = self.run_distill(copy, ("mem_0", "mem_1"),
                                  ["mem_3"])
        self.assertIn(r.returncode, (0, 1))
        self.assertNotIn("never_forget", rec)


class TestFormationMarking(unittest.TestCase):
    """(c): the gate marks high surprise at formation; explicit
    marking at formation marks regardless of score."""

    def scratch(self):
        td = tempfile.TemporaryDirectory(prefix="neverforget-c-",
                                         dir=REPO)
        self.addCleanup(td.cleanup)
        return surprise.copy_store(Path(td.name))

    def test_gate_marks_high_surprise(self):
        scratch = self.scratch()
        model = surprise.family_model(scratch)
        text, spec = surprise.candidate_b(model["fam"])
        omnic = surprise.distill.Omnic()
        dec = surprise.decide(model, text, spec, omnic)
        self.assertEqual(dec["decision"], "FORM")
        self.assertEqual(dec["score"]["score"], 1.0)
        rec, rc = surprise.form_gated(scratch, text, spec["name"],
                                      spec["value"], dec)
        self.assertEqual(rc, 0, rec.get("verdict"))
        self.assertEqual(rec["verdict"], "FORMED")
        mem_id = rec["candidate"]["id"]
        self.assertTrue(importance.is_important(scratch, mem_id))
        mk = rec["important"]
        self.assertEqual(mk["marked_by"], "formation-gate")
        self.assertEqual(mk["basis"]["surprise_score"], 1.0)
        # The trace — the gate decision's persisted form — cites
        # the marker too.
        trace = json.loads(
            (scratch / "records" /
             surprise.trace_record_name(mem_id, DATE)).read_text())
        self.assertEqual(trace["important"], mk)

    def test_gate_leaves_merely_formable_unmarked(self):
        scratch = self.scratch()
        model = surprise.family_model(scratch)
        fam = model["fam"]
        n = max(fam) + 1
        # Value 127: outside the observed range [7, 99] by 28 of
        # the 92-wide range — value_error 28/92 ~= 0.304, above
        # the formation bar (~0.2143), below the importance bar.
        text = form.construct(n, "formable, not important", 127,
                              fam, DATE)
        text = text.replace("by store/form.py",
                            "by store/surprise.py")
        spec = {"key": "NF", "name": "formable, not important",
                "value": 127}
        omnic = surprise.distill.Omnic()
        dec = surprise.decide(model, text, spec, omnic)
        self.assertEqual(dec["decision"], "FORM")
        self.assertAlmostEqual(dec["score"]["score"], 28 / 92,
                               places=12)
        self.assertIsNone(importance.gate_marker(dec, DATE))
        rec, rc = surprise.form_gated(scratch, text, spec["name"],
                                      127, dec)
        self.assertEqual(rc, 0, rec.get("verdict"))
        mem_id = rec["candidate"]["id"]
        self.assertNotIn("important", rec)
        self.assertFalse(importance.is_important(scratch, mem_id))
        node = dag_nodes(scratch)[mem_id]
        self.assertNotIn("important", node)

    def test_explicit_marking_at_formation(self):
        root = Path(tempfile.mkdtemp(prefix="neverforget-cf-",
                                     dir=REPO))
        try:
            copy = surprise.copy_store(root)
            r = run_copy_tool(copy, "form.py", "form", "--value",
                              "11", "--name", "marked at birth",
                              "--date", DATE, "--important")
            self.assertEqual(r.returncode, 0, r.stdout[-400:])
            self.assertTrue(importance.is_important(copy, "mem_9"))
            node = dag_nodes(copy)["mem_9"]
            self.assertEqual(node["important"]["marked_by"],
                             "explicit")
            rec = json.loads(
                (copy / "records" /
                 f"formation-mem_9-{DATE}.json").read_text())
            self.assertEqual(rec["important"]["marked_by"],
                             "explicit")
            # And the unmarked twin path: no flag, no marker.
            r = run_copy_tool(copy, "form.py", "form", "--value",
                              "22", "--name", "unmarked at birth",
                              "--date", DATE)
            self.assertEqual(r.returncode, 0, r.stdout[-400:])
            self.assertFalse(importance.is_important(copy, "mem_10"))
        finally:
            shutil.rmtree(root, ignore_errors=True)


class TestSchedulerExemption(unittest.TestCase):
    """(e), scheduler half: consolidate scores a marked memory
    but never orders it; unmarked stores schedule exactly as
    before (pinned by test_consolidate's own suite)."""

    def test_marked_memory_scored_but_never_ordered(self):
        import consolidate
        root = Path(tempfile.mkdtemp(prefix="neverforget-e-",
                                     dir=REPO))
        try:
            copy = surprise.copy_store(root)
            _rec, rc = importance.mark_memory(copy, "mem_1",
                                              today=DATE)
            self.assertEqual(rc, 0)
            work = root / "work"
            work.mkdir()
            pipe = consolidate.run_pipeline(copy, work)
            self.assertEqual(pipe["never_forget_exempt"], ["mem_1"])
            self.assertNotIn("mem_1", pipe["scheduled_order"])
            self.assertNotIn("mem_1", pipe["control_order"])
            self.assertEqual(len(pipe["scheduled_order"]), 7)
            # Measurement is not selection: mem_1 is still scored.
            by_id = {e["memory"]: e for e in pipe["scores"]}
            self.assertEqual(by_id["mem_1"]["score"], 1.0)
            # Every replay step ran through the gate cleanly with
            # the marked memory nowhere in any prefix.
            for label in ("scheduled", "control"):
                for step in pipe["trajectories"][label]:
                    self.assertNotIn("mem_1", step["prefix"])
                    self.assertTrue(step["soundness_all_pass"],
                                    (label, step))
        finally:
            shutil.rmtree(root, ignore_errors=True)


class TestFailClosedEnforcement(unittest.TestCase):
    """BL-30 N-4 (a): when the marker state cannot be determined,
    enforcement refuses — it never treats memories as unmarked.
    The tolerant readers stay tolerant for read-only paths."""

    def corrupt_copy(self, td):
        copy = plain_copy(td)
        (copy / "provenance.json").write_text("{ not json")
        return copy

    def test_tolerant_readers_stay_tolerant(self):
        with tempfile.TemporaryDirectory() as td:
            copy = self.corrupt_copy(td)
            self.assertFalse(
                importance.is_important(copy, "mem_1"))
            self.assertEqual(importance.important_ids(copy), [])

    def test_strict_readers_raise_on_corrupt_dag(self):
        with tempfile.TemporaryDirectory() as td:
            copy = self.corrupt_copy(td)
            with self.assertRaises(
                    importance.ImportanceUndetermined):
                importance.is_important_strict(copy, "mem_1")
            with self.assertRaises(
                    importance.ImportanceUndetermined):
                importance.important_ids_strict(copy)
            with self.assertRaises(
                    importance.ImportanceUndetermined):
                importance.exempt_members(
                    copy, ["store/memories/mem_1.omni"])

    def test_strict_readers_raise_on_missing_dag(self):
        with tempfile.TemporaryDirectory() as td:
            copy = plain_copy(td)
            (copy / "provenance.json").unlink()
            with self.assertRaises(
                    importance.ImportanceUndetermined):
                importance.important_ids_strict(copy)

    def test_strict_readers_agree_on_a_healthy_store(self):
        with tempfile.TemporaryDirectory() as td:
            copy = plain_copy(td)
            self.assertEqual(
                importance.important_ids_strict(copy), [])
            self.assertFalse(
                importance.is_important_strict(copy, "mem_1"))

    def test_consolidate_pipeline_refuses(self):
        import consolidate
        root = Path(tempfile.mkdtemp(prefix="nf-closed-",
                                      dir=REPO))
        try:
            copy = self.corrupt_copy(root)
            work = root / "work"
            work.mkdir()
            with self.assertRaises(
                    importance.ImportanceUndetermined):
                consolidate.run_pipeline(copy, work)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_distill_run_refuses_with_reason_on_record(self):
        with tempfile.TemporaryDirectory() as td:
            copy = self.corrupt_copy(td)
            out = Path(td) / "record.json"
            r = subprocess.run(
                [sys.executable, str(copy / "distill.py"),
                 "--pair", "mem_0", "mem_1",
                 "--work", str(Path(td) / "work"),
                 "--out", str(out)],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 2,
                             r.stdout[-300:] + r.stderr[-300:])
            self.assertNotIn("Traceback", r.stderr)
            rec = json.loads(out.read_text())
            self.assertIn("undetermined",
                          rec["verdict_reason"])
            self.assertNotIn("candidate", rec)


class TestReplacementPathEnumeration(unittest.TestCase):
    """BL-30 N-2's honesty mechanism. store/importance.py claims
    the store's replacement paths are exactly distill,
    consolidate, subtree_consolidate and mass_consolidate, and
    that each enforces the marker. That claim is kept true by
    enumeration, not prose: every store module whose source
    shows a memory-enumerating signal must either import
    importance (it enforces, or it participates in marking) or
    appear in EXEMPT with its reason. A future driver that
    enumerates memories in one of the signalled idioms and
    does neither fails here the day it lands — and an
    exemption that goes stale fails too. The pin is exactly
    as wide as SIGNALS: a driver enumerating memories in an
    idiom the set does not cover is invisible until the set
    grows (curriculum.py's path-glob was exactly that blind
    spot until the 2026-12-07 cold judge found it), so
    extending SIGNALS is part of landing such a driver."""

    SIGNALS = {
        "defines MEM_DIR": re.compile(r"^MEM_DIR\s*=", re.M),
        "globs the memories dir": re.compile(r"MEM_DIR\.glob"),
        "globs a memories path":
            re.compile(r"\"memories\"\)\s*\.glob\("),
        "runs the corpus scan": re.compile(r"scan_corpus\("),
        "scores memories": re.compile(r"score_memories\("),
        "builds the family model":
            re.compile(r"family_model\("),
    }

    EXEMPT = {
        "conflicts.py":
            "reads memories to detect contradictions between "
            "them — measurement feeding adjudication; it never "
            "selects a memory for replacement, decay, or "
            "removal",
        "filing.py":
            "derives the structure index and membership "
            "measurements over subtree_consolidate's corpus "
            "scan; it selects nothing for replacement, and the "
            "scan it consumes is produced by an enforcing "
            "module",
        "formation_traces.py":
            "a reproduction harness: it re-runs enforcing "
            "modules' measurements over scratch copies (and "
            "the live store read-only) to compare against "
            "recorded traces; it holds no selection logic and "
            "writes no memory",
        "curriculum.py":
            "store_fingerprint hashes every memory (and "
            "link and record) to prove a curriculum batch "
            "changed none of them — a read-only fingerprint; "
            "it selects nothing for replacement, decay, or "
            "removal",
        "construct.py":
            "the construction channel: family_model is "
            "read-only candidacy measurement; construction "
            "adds new artifacts and never rewrites, replaces, "
            "or removes an existing memory",
        "construct_exact.py":
            "the construction channel's exact witness: same "
            "read-only family_model measurement, same "
            "add-only discipline as construct.py",
        "construct_trio.py":
            "the construction channel's trio witness: same "
            "read-only family_model measurement, same "
            "add-only discipline as construct.py",
        "construct_penta.py":
            "the construction channel's penta witness: same "
            "read-only family_model measurement, same "
            "add-only discipline as construct.py",
    }

    REPLACEMENT_PATHS = ("distill.py", "consolidate.py",
                         "subtree_consolidate.py",
                         "mass_consolidate.py")

    def drivers(self):
        found = {}
        for path in sorted(STORE.glob("*.py")):
            src = path.read_text()
            hits = [name for name, rx in self.SIGNALS.items()
                    if rx.search(src)]
            if hits:
                found[path.name] = (
                    hits, "import importance" in src)
        return found

    def test_every_memory_driver_enforces_or_is_exempt(self):
        found = self.drivers()
        # The claim itself: the four replacement paths are
        # enumerated, and each imports the marker module.
        for name in self.REPLACEMENT_PATHS:
            self.assertIn(name, found)
            self.assertTrue(
                found[name][1],
                f"{name} no longer imports importance")
        for name, (hits, imports) in found.items():
            if imports:
                continue
            self.assertIn(
                name, self.EXEMPT,
                f"{name} enumerates memories ({hits}) but "
                f"neither imports importance nor carries a "
                f"reasoned exemption in this test")
        # No stale exemptions: an exempt module that starts
        # importing importance, or stops enumerating memories,
        # leaves the list.
        for name in self.EXEMPT:
            self.assertIn(name, found, name)
            self.assertFalse(found[name][1], name)

    def test_gate_run_records_land_on_fresh_inodes(self):
        # Write-guard judge F1: the gate-run record writes of
        # distill and its five sibling tools all go through
        # distill's shared fresh-inode helper; none of them
        # writes its --out record in place.
        for name in ("distill.py",) + self.REPLACEMENT_PATHS[1:] \
                + ("surprise.py", "filing.py"):
            src = (STORE / name).read_text()
            self.assertIn("fresh_write_text", src, name)
            self.assertNotIn("out_path.write_text", src, name)


if __name__ == "__main__":
    unittest.main()
