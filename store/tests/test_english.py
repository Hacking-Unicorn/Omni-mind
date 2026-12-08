#!/usr/bin/env python3
"""Pre-registered gate tests for store/english.py — English
skill v1, THE RENDERER (outbound only; no parser exists in
this increment).

What is being gated: the renderer emits English views of
verified store state — verdict view (fact_conflicts), trust
view (Increment 4 ledgers + adjudication leanings), filing
view (compression memberships) — by filling governed templates
(store/english-parameters.json) with recorded values only.
Every sentence carries its fills and its trace in the
companion record.

The gate is registered in design/english-render-registration.md
(committed before any renderer result) and restated here:

  (a) Traceability — 100% of sentences over the REAL state
      trace to their nodes; every fill re-checked against the
      traced source records (deep search), every quote anchor
      a verbatim substring of its recorded quote, every quoted
      span in a sentence one of its fills.
  (b) Qualifier fidelity — golden fragments G-a..G-f with the
      frozen required/forbidden string assertions.
  (c) Determinism — same state + date, byte-identical record.
  (d) Ablation — in a copied store tree the renderer leaves
      every pre-existing file byte-identical except the
      append-only provenance.json (pre-existing nodes
      unchanged) and its own new record; no judgment module
      imports the renderer; the render record offered to
      fact_conflicts.py as a fixture is refused and produces
      no check record.
  (e) No regressions (in-suite leg) — the provenance DAG
      verifies in full, which pins every pre-existing citizen
      to its recorded hash.

Run: python3 tests/test_english.py
"""

import hashlib
import importlib.util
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
sys.path.insert(0, str(STORE))

import english  # noqa: E402

DATE = "2026-12-03"


def deep_values(obj, strings, numbers):
    """Collect every string (keys and values) and number in a
    parsed JSON structure. List/dict lengths are collected as
    numbers too: a count of recorded items (e.g. the 8 pack_mem
    instances) is a structural fact of the record."""
    if isinstance(obj, dict):
        numbers.add(len(obj))
        for k, v in obj.items():
            strings.add(str(k))
            deep_values(v, strings, numbers)
    elif isinstance(obj, list):
        numbers.add(len(obj))
        for v in obj:
            deep_values(v, strings, numbers)
    elif isinstance(obj, str):
        strings.add(obj)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        numbers.add(obj)


def iter_fills(node):
    """Yield every fill dict in a sentence structure."""
    if isinstance(node, dict):
        if "kind" in node and "rendered" in node and "raw" in node:
            yield node
        for v in node.values():
            yield from iter_fills(v)
    elif isinstance(node, list):
        for v in node:
            yield from iter_fills(v)


def quoted_spans(text):
    return re.findall(r"“([^”]*)”", text)


class RenderBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = english.build_render(DATE)
        cls.sentences = [s for v in ("verdict", "trust", "filing")
                         for s in cls.record["views"][v]["sentences"]]
        cls.dag, cls.nodes = __import__("provenance").load_dag()

    def sentence(self, pred):
        hits = [s for s in self.sentences if pred(s)]
        self.assertEqual(len(hits), 1, f"expected exactly one "
                                       f"sentence, got {len(hits)}")
        return hits[0]


class TestCounts(RenderBase):
    def test_sentence_counts(self):
        # Frozen by the current recorded state: 6 slots (5
        # contested + 1 agreed) + 2 attributions; 9 ledgers +
        # 6 leanings; 5 program citizens + 8 pack_mem instances.
        self.assertEqual(self.record["counts"],
                         {"verdict": 8, "trust": 15, "filing": 13})
        self.assertEqual(len(self.sentences), 36)

    def test_record_marks_itself_not_a_source(self):
        self.assertIs(self.record["source_eligible"], False)
        self.assertEqual(self.record["format"],
                         "omni-mind-english-render/1")


class TestTraceability(RenderBase):
    """Gate leg (a)."""

    def traced_material(self, sentence):
        strings, numbers = set(), set()
        for ref in sentence["trace"]["records"]:
            data = json.loads((STORE.parent / ref["path"]).read_text())
            deep_values(data, strings, numbers)
        return strings, numbers

    def test_every_sentence_has_a_trace(self):
        for s in self.sentences:
            self.assertTrue(s["trace"]["nodes"], s["id"])
            self.assertTrue(s["trace"]["records"], s["id"])
            for nid in s["trace"]["nodes"]:
                self.assertIn(nid, self.nodes, f"{s['id']}: {nid}")
            for ref in s["trace"]["records"]:
                actual = hashlib.sha256(
                    (STORE.parent / ref["path"]).read_bytes()).hexdigest()
                self.assertEqual(actual, ref["sha256"],
                                 f"{s['id']}: hash of {ref['path']}")

    def test_inputs_match_dag_nodes(self):
        for entry in self.record["inputs"]:
            node = self.nodes[entry["node"]]
            self.assertEqual(node["sha256"], entry["sha256"])
            self.assertEqual(node["artifact"]["file"], entry["path"])

    def test_every_fill_is_in_its_traced_records(self):
        params = english.load_parameters()
        limit = params["rendering"]["quote_anchor"]["max_chars"]
        for s in self.sentences:
            strings, numbers = self.traced_material(s)
            for fill in iter_fills(s):
                raw, rendered, kind = (fill["raw"], fill["rendered"],
                                       fill["kind"])
                where = f"{s['id']} fill {rendered[:40]!r} ({kind})"
                if kind == "recorded":
                    self.assertTrue(
                        str(raw) in strings or raw in numbers, where)
                    self.assertEqual(rendered, str(raw), where)
                elif kind == "display":
                    if isinstance(raw, list):
                        for el in raw:
                            self.assertIn(str(el), strings, where)
                        parts = (rendered.split(", ")
                                 if ", " in rendered else [rendered])
                        self.assertEqual(sorted(parts),
                                         sorted(str(e) for e in raw),
                                         where)
                    else:
                        self.assertIn(str(raw), strings, where)
                        self.assertEqual(
                            rendered, str(raw).replace("_", " "), where)
                elif kind == "number":
                    self.assertIn(raw, numbers, where)
                    self.assertEqual(rendered,
                                     english.fmt_num(raw, params), where)
                elif kind == "trit":
                    self.assertIn(raw, numbers, where)
                    self.assertEqual(rendered,
                                     "0" if raw == 0 else f"{raw:+d}",
                                     where)
                elif kind == "quote_anchor":
                    self.assertIn(raw, strings, where)
                    self.assertIn(rendered, raw, where)
                    self.assertTrue(
                        rendered == raw or len(raw) > limit, where)
                elif kind == "derived":
                    expect = (raw["tokens"] * raw["bits_per_token"]
                              * math.log(2))
                    self.assertEqual(rendered,
                                     english.fmt_num(expect, params),
                                     where)
                    self.assertIn(raw["tokens"], numbers, where)
                elif kind == "template":
                    pass  # fixed template text; checked by the span scan
                else:
                    self.fail(f"unknown fill kind {kind!r} in {s['id']}")

    def test_quoted_spans_are_fills(self):
        for s in self.sentences:
            fills = [f["rendered"] for f in iter_fills(s)]
            allowed = set(fills)
            for f in iter_fills(s):
                if f["kind"] == "quote_anchor":
                    allowed.add(f["rendered"] + "…")
            for span in quoted_spans(s["text"]):
                self.assertIn(span, allowed,
                              f"{s['id']}: quoted span {span[:40]!r} "
                              f"is not one of its fills")

    def test_count_clauses_match_conflict_records(self):
        # The "(N claims in total)" fills are template fills whose
        # raw count is re-derived here from the minted records.
        for s in self.sentences:
            if not s["kind"].startswith("contested_slot"):
                continue
            crec = None
            for ref in s["trace"]["records"]:
                data = json.loads((STORE.parent / ref["path"]).read_text())
                if data.get("format") == "omni-mind-fact-conflict/1":
                    crec = data
            self.assertIsNotNone(crec, s["id"])
            for clause in s["clause_fills"]:
                cc = clause["count_clause"]
                value = clause["value"]["raw"]
                self.assertEqual(cc["raw"],
                                 len(crec["values"][str(value)]),
                                 f"{s['id']}: count for {value!r}")


class TestQualifierFidelity(RenderBase):
    """Gate leg (b) — the frozen golden fragments."""

    def test_g_a_contested_slot(self):
        s = self.sentence(
            lambda x: x.get("slot") == {"subject": "Eve's mother",
                                        "attribute": "ancestry"}
            and x["kind"].startswith("contested_slot"))
        self.assertIn("The sources disagree about the ancestry "
                      "of Eve's mother", s["text"])
        self.assertIn("The slot is unresolved (trit 0)", s["text"])
        for v in self.record["views"]["verdict"]["sentences"]:
            self.assertNotIn("leans toward", v["text"])

    def test_g_b_advisory_leaning(self):
        s = self.sentence(lambda x: x.get("leaning_id") == "L5")
        for req in ("Advisory leaning", "not a verdict",
                    "leans toward", "French & Czech", "0.578956",
                    "remains contested and unresolved"):
            self.assertIn(req, s["text"])
        for bad in ("Mind has determined", "is the answer",
                    "settled"):
            self.assertNotIn(bad, s["text"])

    def test_g_c_zero_membership_not_rendered(self):
        with tempfile.TemporaryDirectory() as td:
            sched = json.loads(english.SCHEDULE_RECORD.read_text())
            sched["savings"][0]["saving"] = 0
            fake = Path(td) / "schedule.json"
            fake.write_text(json.dumps(sched))
            real = english.SCHEDULE_RECORD
            english.SCHEDULE_RECORD = fake
            try:
                sentences, not_rendered = english.render_filing(
                    english.load_parameters())
            finally:
                english.SCHEDULE_RECORD = real
        member = sched["savings"][0]["member"]
        self.assertFalse(any(member in s["text"] for s in sentences))
        hits = [n for n in not_rendered if n["item"] == member]
        self.assertEqual(len(hits), 1)
        self.assertIn("≈0", hits[0]["reason"])

    def test_g_d_scarred_ledger(self):
        s = self.sentence(
            lambda x: x["kind"] == "trust_ledger"
            and "Master Index" in x.get("source", ""))
        for req in ("scarred", "repair impedance Ω is 2",
                    "2 damage events"):
            self.assertIn(req, s["text"])

    def test_g_e_no_lean_fragment(self):
        with tempfile.TemporaryDirectory() as td:
            adj = json.loads(english.ADJ_RECORD.read_text())
            adj["leanings"]["L1"]["leaning_trit"] = 0
            adj["leanings"]["L1"]["margin"] = 0.05
            fake = Path(td) / "adj.json"
            fake.write_text(json.dumps(adj))
            real = english.ADJ_RECORD
            english.ADJ_RECORD = fake
            try:
                sentences, _ = english.render_trust(
                    english.load_parameters())
            finally:
                english.ADJ_RECORD = real
        hits = [s for s in sentences if s.get("leaning_id") == "L1"]
        self.assertEqual(len(hits), 1)
        for req in ("does not lean", "not a verdict",
                    "at or below the dead zone"):
            self.assertIn(req, hits[0]["text"])
        self.assertNotIn("leans toward", hits[0]["text"])

    def test_g_f_agreed_slot(self):
        s = self.sentence(
            lambda x: x.get("slot") == {"subject": "Eve's father",
                                        "attribute": "ancestry"}
            and x["kind"] == "agreed_slot")
        self.assertIn("The sources agree on the ancestry of "
                      "Eve's father", s["text"])
        self.assertIn("Japanese & Thai", s["text"])
        self.assertNotIn("disagree", s["text"])
        self.assertNotIn("unresolved", s["text"])


class TestDeterminism(RenderBase):
    """Gate leg (c)."""

    def test_byte_identical(self):
        again = english.build_render(DATE)
        self.assertEqual(json.dumps(self.record, indent=1),
                         json.dumps(again, indent=1))

    def test_build_writes_nothing(self):
        paths = [english.CHECK_RECORD, english.FIXTURE,
                 english.TRUST_RECORD, english.ADJ_RECORD,
                 english.SCHEDULE_RECORD, english.DISTILL_RECORD]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in paths}
        english.build_render(DATE)
        after = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in paths}
        self.assertEqual(before, after)


class TestAblation(unittest.TestCase):
    """Gate leg (d)."""

    def test_renderer_deleted_records_stand(self):
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "store"
            shutil.copytree(
                STORE, copy,
                ignore=shutil.ignore_patterns("__pycache__"))

            def snap(root):
                # Bytecode caches are not store citizens; neither
                # is the provenance lock file (BL-34 F-3: every DAG
                # writer takes dag_lock, whose standing lock file
                # is a synchronization artifact, not store data).
                return {str(p.relative_to(root)):
                        hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(root.rglob("*"))
                        if p.is_file()
                        and "__pycache__" not in p.parts
                        and p.name != ".provenance.lock"}

            before = snap(copy)
            dag_before = {a["id"]: a for a in
                          json.loads((copy / "provenance.json")
                                     .read_text())["artifacts"]}
            spec = importlib.util.spec_from_file_location(
                "english_copy", copy / "english.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            record = mod.build_render(DATE)
            rec_path = copy / "records" / f"english-render-{DATE}.json"
            rec_path.write_text(json.dumps(record, indent=1) + "\n")
            mod.register_render(record, rec_path)
            after = snap(copy)
            for rel, h in before.items():
                if rel == "provenance.json":
                    continue
                self.assertEqual(after[rel], h,
                                 f"renderer modified {rel}")
            new_files = set(after) - set(before)
            self.assertEqual(
                new_files, {f"records/english-render-{DATE}.json"})
            dag_after = {a["id"]: a for a in
                         json.loads((copy / "provenance.json")
                                    .read_text())["artifacts"]}
            for nid, node in dag_before.items():
                self.assertEqual(dag_after[nid], node,
                                 f"DAG node {nid} changed")

    def test_no_judgment_module_imports_the_renderer(self):
        for name in ("fact_conflicts", "trust", "adjudicate",
                     "distill", "conflicts"):
            src = (STORE / f"{name}.py").read_text()
            self.assertIsNone(
                re.search(r"^\s*(import\s+english|from\s+english)",
                          src, re.M),
                f"{name}.py imports the renderer")

    def test_rendering_refused_as_a_source(self):
        record = english.build_render(DATE)
        with tempfile.TemporaryDirectory() as td:
            fake_fixture = Path(td) / "render.json"
            fake_fixture.write_text(json.dumps(record, indent=1))
            out_dir = Path(td) / "out"
            r = subprocess.run(
                [sys.executable, str(STORE / "fact_conflicts.py"),
                 "--fixture", str(fake_fixture),
                 "--out-dir", str(out_dir)],
                capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(
                list(out_dir.rglob("fact-conflict-check-*.json"))
                if out_dir.exists() else False)


class TestNoRegression(unittest.TestCase):
    """Gate leg (e), in-suite portion: the DAG verifies in
    full — every pre-existing citizen pinned to its recorded
    hash, which is exactly the citizens-unchanged claim."""

    def test_provenance_verifies(self):
        import provenance
        self.assertEqual(provenance.cmd_verify(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
