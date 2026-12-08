#!/usr/bin/env python3
"""Pre-registered gate tests for the English READER
(store/english.py, read/recover paths) — the inverse of the
adopted renderer: text -> omni-mind-fact-claims/2 claims, and
the render record's sentences -> recovered traced fills.

The gate is registered in design/english-reader-registration.md
(committed before any parser result; amendments 1-2 likewise)
and restated here:

  (a) Appendix precision — all 20 brief-appendix examples land
      exactly on their frozen expected tuples (13 claims,
      7 refusals), including proposition bookkeeping: the
      (Eve, kind, cartographer) assertion+denial pair stands
      at 0 with negation_fork set; the denial-only ancestry
      proposition stands at -1; the hedged-only eye-color
      proposition stands at 0.
  (b) Zero silent negation drops — every emitted claim whose
      quote carries a copula negation has polarity -1; the
      two named hard cases (appendix 13 contraction, 17
      unlisted modal) are refusals, not claims.
  (c) 100% anchoring — every claim and refusal quote equals
      its source document text at its recorded char span.
  (d) View round-trip — the 36 render-record sentences
      recover exactly (36/36, 0 mismatches) and, offered to
      the claims surface as text, yield 0 claims (view
      templates take dispatch precedence).
  (e) Held-out — H1 (verbatim review sentences): 1 maps,
      9 refused with their registered classes. H2 (in-scope):
      12 claims, 0 refusals; canonical re-render -> re-parse
      reproduces identical tuples; the /1 projection through
      fact_conflicts.slot_table/judge_slot matches the 15
      registered slot outcomes.
  (f) Determinism — build_ingest/build_recover twice are
      byte-identical, and the committed artifacts equal fresh
      builds byte for byte.
  (g) Separation — in a copied store the read run leaves
      every pre-existing file byte-identical except the
      append-only provenance.json (pre-existing nodes
      unchanged) and creates exactly its two artifacts; no
      judgment module imports english; the render record
      offered as a claims source is refused wholesale
      (rendering-not-a-source); the ingest record carries no
      slot verdicts.
  (h) /1 no-regression — fact_conflicts.py on the Eve fixture
      reproduces the committed 2026-12-03 check record and
      conflict records (date/path fields normalized); the DAG
      holds exactly 215 nodes and verifies in full.

Run: python3 tests/test_english_reader.py
"""

import contextlib
import hashlib
import io
import json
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
import fact_conflicts  # noqa: E402
import provenance  # noqa: E402

DATE = "2026-12-05"
ABL_DATE = "2026-12-06"


def claim_tuple(c):
    t = {k: c.get(k) for k in ("subject", "attribute", "value",
                               "kind", "polarity", "modality",
                               "tense")}
    if "target" in c:
        t["target"] = c["target"]
    return t


class ReaderBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture, cls.record = english.build_ingest(DATE)
        cls.recover = english.build_recover(DATE)
        cls.corpus = english.load_json(english.CORPUS_FILE)
        cls.heldout = english.load_json(english.HELDOUT_FILE)
        cls.rparams = english.load_reader_parameters()
        cls.relations = english.relation_table(
            english.load_parameters())
        cls.docs = {d["id"]: d["text"] for d in
                    english.reader_documents()}


class TestAppendixPrecision(ReaderBase):
    """Gate leg (a)."""

    def test_appendix_outcomes(self):
        by_source = {}
        for c in self.fixture["claims"]:
            by_source.setdefault(c["source"], []).append(c)
        for r in self.record["refusals"]:
            by_source.setdefault(r["source"], []).append(r)
        doc_id = self.corpus["document"]["id"]
        got = by_source[doc_id]
        self.assertEqual(len(got), 20)
        for item in self.corpus["items"]:
            hit = [g for g in got
                   if g["quote"] == item["sentence"]]
            self.assertEqual(len(hit), 1, item["sentence"])
            exp = item["expected"]
            if exp["outcome"] == "refuses":
                self.assertEqual(hit[0].get("class"),
                                 exp["class"], item["sentence"])
            else:
                self.assertEqual(claim_tuple(hit[0]),
                                 exp["claim"], item["sentence"])
                if exp["outcome"] == "maps_flagged":
                    self.assertEqual(
                        hit[0]["ambiguity"]["categories"],
                        exp["ambiguity"]["categories"])

    def test_appendix_counts(self):
        doc_id = self.corpus["document"]["id"]
        claims = [c for c in self.fixture["claims"]
                  if c["source"] == doc_id]
        refusals = [r for r in self.record["refusals"]
                    if r["source"] == doc_id]
        self.assertEqual(len(claims), 13)
        self.assertEqual(len(refusals), 7)

    def test_proposition_bookkeeping(self):
        corpus_doc = [d for d in english.reader_documents()
                      if d["id"] == self.corpus["document"]["id"]]
        fixture, record = english.build_ingest(
            DATE, documents=corpus_doc)
        props = {(p["subject"], p["attribute"], p["value"]): p
                 for p in record["propositions"]}
        fork = props[("Eve", "kind", "cartographer")]
        self.assertEqual(fork["assertions"], 1)
        self.assertEqual(fork["denials"], 1)
        self.assertTrue(fork["negation_fork"])
        self.assertEqual(fork["standing_trit"], 0)
        denial = props[("Eve's mother", "ancestry",
                        "Czech & Russian")]
        self.assertEqual(denial["denials"], 1)
        self.assertEqual(denial["standing_trit"], -1)
        hedged = props[("Eve", "eye_color", "hazel-green")]
        self.assertTrue(hedged["hedged_only"])
        self.assertEqual(hedged["standing_trit"], 0)
        # Example 8: exactly one claim, no manufactured inverse.
        inv = [c for c in fixture["claims"]
               if c["subject"] == "cartographer"]
        self.assertEqual(inv, [])


class TestNoSilentNegation(ReaderBase):
    """Gate leg (b)."""

    def test_negated_quotes_carry_negative_polarity(self):
        for c in self.fixture["claims"]:
            if re.search(r"\b(is|was|are|were) not\b",
                         c["quote"]):
                self.assertEqual(c["polarity"], -1, c["quote"])

    def test_named_hard_cases_refuse(self):
        # The registration names appendix 13 and 17: a
        # first-person sentence and a negated multi-clause
        # sentence. Both must refuse with their frozen classes
        # rather than parse — in particular 17's "is not" must
        # never surface as a positive eye-color claim.
        by_quote = {r["quote"]: r["class"]
                    for r in self.record["refusals"]}
        claim_quotes = {c["quote"] for c in self.fixture["claims"]}
        for n in (13, 17):
            item = self.corpus["items"][n - 1]
            self.assertEqual(item["n"], n)
            self.assertEqual(by_quote[item["sentence"]],
                             item["expected"]["class"])
            self.assertNotIn(item["sentence"], claim_quotes)
        for r in self.record["refusals"]:
            self.assertTrue(r["class"])


class TestAnchoring(ReaderBase):
    """Gate leg (c)."""

    def test_every_quote_matches_its_span(self):
        checked = 0
        for entry in (list(self.fixture["claims"])
                      + list(self.record["refusals"])
                      + list(self.record["view_sentences"])):
            text = self.docs[entry["source"]]
            start, end = entry["span"]
            self.assertEqual(text[start:end], entry["quote"])
            checked += 1
        self.assertEqual(checked, 26 + 16)


class TestViewRoundTrip(ReaderBase):
    """Gate leg (d)."""

    def test_recover_all_exact(self):
        self.assertEqual(self.recover["counts"],
                         {"sentences": 36, "exact": 36})
        self.assertTrue(self.recover["all_exact"])
        for s in self.recover["sentences"]:
            self.assertEqual(s["mismatches"], [], s["id"])

    def test_committed_recover_record_matches_build(self):
        committed = (STORE / "records"
                     / f"english-recover-{DATE}.json").read_text()
        self.assertEqual(
            committed,
            json.dumps(self.recover, indent=1) + "\n")

    def test_view_texts_yield_zero_claims(self):
        render = english.build_render("2026-12-03")
        texts = [s["text"] for v in ("verdict", "trust", "filing")
                 for s in render["views"][v]["sentences"]]
        self.assertEqual(len(texts), 36)
        claims, refusals, views = english.parse_document(
            "\n".join(texts), "view-texts", self.rparams,
            self.relations, english.load_parameters())
        self.assertEqual(claims, [])
        self.assertEqual(refusals, [])
        self.assertEqual(len(views), 36)


class TestHeldOut(ReaderBase):
    """Gate leg (e)."""

    def outcomes(self, doc):
        claims, refusals, _ = english.parse_document(
            self.docs[doc["id"]], doc["id"], self.rparams,
            self.relations, english.load_parameters())
        by_quote = {}
        for c in claims:
            by_quote[c["quote"]] = ("claim", claim_tuple(c))
        for r in refusals:
            by_quote[r["quote"]] = ("refusal", r["class"])
        return by_quote

    def check_doc(self, doc):
        by_quote = self.outcomes(doc)
        for item in doc["items"]:
            kind, got = by_quote[item["sentence"]]
            exp = item["expected"]
            if exp["outcome"] == "refuses":
                self.assertEqual((kind, got),
                                 ("refusal", exp["class"]),
                                 item["sentence"])
            else:
                self.assertEqual(kind, "claim", item["sentence"])
                self.assertEqual(got, exp["claim"],
                                 item["sentence"])

    def test_h1_verbatim_refusals(self):
        doc = self.heldout["documents"][0]
        self.check_doc(doc)
        claims, refusals, _ = english.parse_document(
            self.docs[doc["id"]], doc["id"], self.rparams,
            self.relations, english.load_parameters())
        self.assertEqual(len(claims), 1)
        self.assertEqual(len(refusals), 9)

    def test_h2_maps(self):
        doc = self.heldout["documents"][1]
        self.check_doc(doc)
        claims, refusals, _ = english.parse_document(
            self.docs[doc["id"]], doc["id"], self.rparams,
            self.relations, english.load_parameters())
        self.assertEqual(len(claims), 12)
        self.assertEqual(refusals, [])

    def test_h2_rerender_round_trip(self):
        doc = self.heldout["documents"][1]
        for item in doc["items"]:
            if not item["expected"].get("rerender"):
                continue
            r = english.parse_claim_sentence(
                item["sentence"], self.rparams, self.relations)
            self.assertEqual(r["outcome"], "claim")
            rendered = english.render_claim(
                r, self.rparams, self.relations)
            r2 = english.parse_claim_sentence(
                rendered, self.rparams, self.relations)
            self.assertEqual(r2["outcome"], "claim", rendered)
            self.assertEqual(claim_tuple(r2), claim_tuple(r),
                             rendered)

    def test_projection_outcomes(self):
        projected = []
        for doc_id in [self.corpus["document"]["id"]] + [
                d["id"] for d in self.heldout["documents"]]:
            claims, _, _ = english.parse_document(
                self.docs[doc_id], doc_id, self.rparams,
                self.relations, english.load_parameters())
            for c in claims:
                if (c["kind"] == "assertion" and c["polarity"] == 1
                        and c["modality"] == "asserted"):
                    projected.append({
                        "id": f"proj-{len(projected)}",
                        "subject": c["subject"],
                        "attribute": c["attribute"],
                        "value": c["value"], "source": doc_id,
                        "kind": "assertion", "quote": c["quote"]})
        slots = fact_conflicts.slot_table(projected)
        got = []
        for (subject, attribute), slot_claims in slots.items():
            state, _trit, values = fact_conflicts.judge_slot(
                slot_claims)
            got.append({"subject": subject,
                        "attribute": attribute, "state": state,
                        "distinct_values": sorted(
                            str(v) for v in values)})
        expected = self.heldout["projection_expectations"]["slots"]
        key = lambda s: (s["subject"], s["attribute"])  # noqa: E731
        self.assertEqual(sorted(got, key=key),
                         sorted(expected, key=key))


class TestDeterminism(ReaderBase):
    """Gate leg (f)."""

    def test_builds_byte_identical(self):
        fixture2, record2 = english.build_ingest(DATE)
        self.assertEqual(json.dumps(self.fixture, indent=1),
                         json.dumps(fixture2, indent=1))
        self.assertEqual(json.dumps(self.record, indent=1),
                         json.dumps(record2, indent=1))
        recover2 = english.build_recover(DATE)
        self.assertEqual(json.dumps(self.recover, indent=1),
                         json.dumps(recover2, indent=1))

    def test_committed_artifacts_match_builds(self):
        claims_file = (STORE / "fixtures"
                       / f"english-reader-claims-{DATE}.json")
        self.assertEqual(
            claims_file.read_text(),
            json.dumps(self.fixture, indent=1) + "\n")
        ingest_file = (STORE / "records"
                       / f"english-ingest-{DATE}.json")
        self.assertEqual(
            ingest_file.read_text(),
            json.dumps(self.record, indent=1) + "\n")


class TestSeparation(unittest.TestCase):
    """Gate leg (g)."""

    def test_read_run_in_copied_store(self):
        # The whole repo is copied, not just the store: some DAG
        # artifacts resolve to files outside store/ (programs/),
        # and the run's own provenance verify must be able to
        # resolve them in the copy exactly as in the real tree.
        repo = STORE.parent
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "repo"
            shutil.copytree(
                repo, copy,
                ignore=shutil.ignore_patterns("__pycache__"))
            store_copy = copy / "store"

            def snap(root):
                # The provenance lock file is not a store citizen
                # (BL-34 F-3: every DAG writer takes dag_lock,
                # whose standing lock file is a synchronization
                # artifact, not store data) — same class as the
                # bytecode caches excluded beside it.
                return {str(p.relative_to(root)):
                        hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(root.rglob("*"))
                        if p.is_file()
                        and "__pycache__" not in p.parts
                        and p.name != ".provenance.lock"}

            before = snap(copy)
            dag_before = {a["id"]: a for a in
                          json.loads((store_copy / "provenance.json")
                                     .read_text())["artifacts"]}
            r = subprocess.run(
                [sys.executable, str(store_copy / "english.py"),
                 "read", "--date", ABL_DATE],
                capture_output=True, text=True, cwd=store_copy)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("26 claims, 16 refusals", r.stdout)
            after = snap(copy)
            for rel, h in before.items():
                if rel == "store/provenance.json":
                    continue
                self.assertEqual(after[rel], h,
                                 f"reader modified {rel}")
            new_files = set(after) - set(before)
            self.assertEqual(
                new_files,
                {f"store/fixtures/english-reader-claims-"
                 f"{ABL_DATE}.json",
                 f"store/records/english-ingest-{ABL_DATE}.json"})
            dag_after = {a["id"]: a for a in
                         json.loads((store_copy / "provenance.json")
                                    .read_text())["artifacts"]}
            for nid, node in dag_before.items():
                self.assertEqual(dag_after[nid], node,
                                 f"DAG node {nid} changed")
            # Exactly two new nodes: the ablation date's claims
            # fixture and ingest record (parameters/corpus/
            # held-out nodes already exist and are skipped).
            self.assertEqual(
                set(dag_after) - set(dag_before),
                {f"english-reader-claims-{ABL_DATE}",
                 f"english-ingest-{ABL_DATE}"})

    def test_no_judgment_module_imports_english(self):
        for name in ("fact_conflicts", "trust", "adjudicate",
                     "distill", "conflicts"):
            src = (STORE / f"{name}.py").read_text()
            self.assertIsNone(
                re.search(r"^\s*(import\s+english|from\s+english)",
                          src, re.M),
                f"{name}.py imports english")

    def test_rendering_refused_as_claims_source(self):
        render_text = (STORE / "records"
                       / "english-render-2026-12-04.json").read_text()
        claims, refusals, views = english.parse_document(
            render_text, "render-record",
            english.load_reader_parameters(),
            english.relation_table(english.load_parameters()),
            english.load_parameters())
        self.assertEqual(claims, [])
        self.assertEqual(views, [])
        self.assertEqual(len(refusals), 1)
        self.assertEqual(refusals[0]["class"],
                         "rendering-not-a-source")
        self.assertEqual(refusals[0]["quote"], render_text)

    def test_ingest_record_carries_no_verdicts(self):
        _fixture, record = english.build_ingest(DATE)
        self.assertEqual(
            set(record),
            {"format", "run_id", "date", "tool", "parameters",
             "relations_parameters", "claims_fixture",
             "claims_fixture_format", "documents", "coverage",
             "refusals", "view_sentences", "propositions",
             "note"})
        self.assertNotIn("slots", record)
        for p in record["propositions"]:
            self.assertNotIn("state", p)
            self.assertNotIn("trit", p)


def normalize(obj):
    """Date and absolute-path fields normalized for the /1
    no-regression comparison (the committed 2026-12-03 records
    carry their own run date and their own worktree's paths)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "date":
                out[k] = "<date>"
            elif k == "minted" and isinstance(v, list):
                out[k] = sorted(Path(str(x)).name for x in v)
            elif k == "minted":
                out[k] = "<date>"
            else:
                out[k] = normalize(v)
        return out
    if isinstance(obj, list):
        return [normalize(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("/"):
        return Path(obj).name
    return obj


class TestNoRegression(unittest.TestCase):
    """Gate leg (h)."""

    def test_fact_conflicts_reproduces_committed(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            r = subprocess.run(
                [sys.executable, str(STORE / "fact_conflicts.py"),
                 "--fixture",
                 str(STORE / "fixtures" / "eve-facts.json"),
                 "--out-dir", str(out_dir)],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            new_checks = list(out_dir.glob(
                "fact-conflict-check-*.json"))
            self.assertEqual(len(new_checks), 1)
            committed = json.loads(
                (STORE / "records"
                 / "fact-conflict-check-2026-12-03.json")
                .read_text())
            self.assertEqual(normalize(json.loads(
                new_checks[0].read_text())), normalize(committed))
            new_conf = {p.name: normalize(json.loads(
                p.read_text()))
                for p in (out_dir / "fact-conflicts").glob("*.json")}
            old_conf = {p.name: normalize(json.loads(
                p.read_text()))
                for p in (STORE / "records" / "fact-conflicts")
                .glob("*.json")}
            self.assertEqual(new_conf, old_conf)

    def test_dag_holds_215_and_verifies(self):
        _dag, nodes = provenance.load_dag()
        self.assertEqual(len(nodes), 215)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(provenance.cmd_verify(), 0)


class TestWave1ReaderRegressions(ReaderBase):
    """Attack wave 1 fix rung 1 — the reader soundness group
    (F1-F5). Each test pins the wave's attack cases plus the
    sound controls around them: the repaired sentences refuse
    with the registered class, the neighboring governed
    sentences still land."""

    def parse(self, sentence):
        return english.parse_claim_sentence(
            sentence, self.rparams, self.relations)

    def assertRefusal(self, sentence, cls):
        r = self.parse(sentence)
        self.assertEqual(r["outcome"], "refusal", sentence)
        self.assertEqual(r["class"], cls, sentence)

    def test_f1_hedge_shielded_quantifiers_refuse(self):
        # The hedge adverb is deleted only after the initial
        # scan; the quantifier check now lives in
        # _subject_class, so the shielded forms refuse exactly
        # like the unshielded ones.
        for s in ("Possibly every crate contains 12 files.",
                  "Reportedly no crate contains 12 files.",
                  "Possibly some crate contains 12 files.",
                  "Probably all mothers are a family."):
            self.assertRefusal(s, "quantified-claim")
        self.assertRefusal("Every crate contains 12 files.",
                           "quantified-claim")
        self.assertRefusal(
            "In the log, every crate contains 12 files.",
            "quantified-claim")
        r = self.parse("Eve's crate contains 3 files.")
        self.assertEqual(r["outcome"], "claim")

    def test_f2_existential_there_refuses(self):
        self.assertRefusal("There contains 3 files.",
                           "unparseable-subject")
        self.assertRefusal("The capital of there is Paris.",
                           "unparseable-subject")
        # The pre-existing copula-second special case still
        # refuses, and an ordinary G2-of still lands.
        self.assertRefusal("There is a crate.",
                           "unparseable-subject")
        r = self.parse("The capital of France is Paris.")
        self.assertEqual(r["outcome"], "claim")
        self.assertEqual(r["value"], "Paris")

    def test_f3_double_negation_refuses_in_g2(self):
        for s in ("The eye color of Eve is not not hazel-green.",
                  "Eve's eye color is not not hazel-green.",
                  "The ancestry of Eve's mother is not not "
                  "French and Czech."):
            self.assertRefusal(s, "out-of-grammar")
        # G1 refused the identical construction all along.
        self.assertRefusal("Eve is not not a cartographer.",
                           "out-of-grammar")
        # Single negation still lands, polarity -1, clean value.
        for s in ("Eve's eye color is not hazel-green.",
                  "The eye color of Eve is not hazel-green."):
            r = self.parse(s)
            self.assertEqual(r["outcome"], "claim", s)
            self.assertEqual(r["value"], "hazel-green")
            self.assertEqual(r["polarity"], -1)

    def test_f4_empty_values_refuse(self):
        for s in ("Eve is a a.", "Eve is a the.",
                  "The eye color of Eve is the.",
                  "Eve's eye color is the."):
            self.assertRefusal(s, "out-of-grammar")
        r = self.parse("Eve is a cartographer.")
        self.assertEqual(r["outcome"], "claim")
        self.assertEqual(r["value"], "cartographer")

    def test_f5_clause_material_refuses(self):
        for s in ("The mother of Eve is the woman who is "
                  "French.",
                  "The mother of Eve is the woman who is not "
                  "French.",
                  "Eve is a cartographer (the best, honestly)."):
            self.assertRefusal(s, "out-of-grammar")
        # A plain complex noun phrase is not clause material.
        r = self.parse("The mother of Eve is the woman from "
                       "Prague.")
        self.assertEqual(r["outcome"], "claim")
        self.assertEqual(r["value"], "woman from Prague")


class TestWave1Rung3Regressions(ReaderBase):
    """Attack wave 1 fix rung 3 — the reader-structure group
    (F6, F12, F13). Each test pins the wave's attack cases
    plus the sound controls around them."""

    def parse(self, sentence):
        return english.parse_claim_sentence(
            sentence, self.rparams, self.relations)

    def test_f6_digit_fusion_splits_the_document(self):
        # The wave's document: the '.' before '5' has no
        # digit before it, so it is no decimal point — it
        # terminates, and the second clause is its own item,
        # refused on its own feet instead of landing inside
        # the first claim's value.
        text = "Eve is a cartographer.5 files remain."
        items = english.split_sentences(text)
        self.assertEqual([s for _a, _b, s in items],
                         ["Eve is a cartographer.",
                          "5 files remain."])
        claims, refusals, _views = english.parse_document(
            text, "wave1-f6", self.rparams, self.relations,
            english.load_parameters())
        self.assertEqual(
            [(c["subject"], c["attribute"], c["value"])
             for c in claims],
            [("Eve", "kind", "cartographer")])
        self.assertEqual([r["class"] for r in refusals],
                         ["out-of-grammar"])
        # The decimal and dotted-name controls still hold:
        # digit-flanked dots never terminate.
        self.assertEqual(
            len(english.split_sentences(
                "The value is 0.541685.")), 1)
        self.assertEqual(
            len(english.split_sentences("See mem_0.omni.")), 1)
        self.assertEqual(
            len(english.split_sentences("Version 1.2.3.")), 1)

    def test_f6_terminator_run_leaves_no_residue(self):
        # The splitter consumes a terminator run as one
        # sentence end; the parser strips the whole run.
        for s in ("Eve is a cartographer...",
                  "Eve is a cartographer.."):
            r = self.parse(s)
            self.assertEqual(r["outcome"], "claim", s)
            self.assertEqual(r["value"], "cartographer", s)
        r = self.parse("Eve is a cartographer.")
        self.assertEqual(r["value"], "cartographer")

    def test_f12_longest_governed_attribute(self):
        # The wave's direct-input cases: the split is at the
        # longest governed attribute, so multi-token
        # attributes land whole.
        r = self.parse("The date of birth of Eve is unknown.")
        self.assertEqual(r["outcome"], "claim")
        self.assertEqual(
            (r["subject"], r["attribute"], r["value"]),
            ("Eve", "date_of_birth", "unknown"))
        r = self.parse(
            "The place of birth of Eve's mother is Prague.")
        self.assertEqual(
            (r["subject"], r["attribute"], r["value"]),
            ("Eve's mother", "place_of_birth", "Prague"))
        # Single-'of' controls are unchanged.
        r = self.parse("The mother of Eve is the woman from "
                       "Prague.")
        self.assertEqual(
            (r["subject"], r["attribute"], r["value"]),
            ("Eve", "mother", "woman from Prague"))
        r = self.parse("The capital of France is Paris.")
        self.assertEqual(
            (r["subject"], r["attribute"], r["value"]),
            ("France", "capital", "Paris"))
        # The gives-form's own claim now survives its
        # canonical re-render (the fuzz's F12 path).
        r1 = self.parse("The index gives Eve's date of birth "
                        "as Prague.")
        self.assertEqual(r1["outcome"], "claim")
        rendered = english.render_claim(
            r1, self.rparams, self.relations)
        r2 = self.parse(rendered)
        self.assertEqual(r2["outcome"], "claim")
        self.assertEqual(
            (r2["subject"], r2["attribute"], r2["value"]),
            ("Eve", "date_of_birth", "Prague"))

    def test_f13_past_tense_rerenders_in_the_past(self):
        # The wave's case and its G2 sibling: a past claim's
        # canonical form is past, and the tuple — tense
        # included — survives the round trip.
        for s in ("Eve was not a cartographer.",
                  "Eve was a cartographer.",
                  "The eye color of Eve was hazel-green.",
                  "Eve's mother's place of birth was not "
                  "Prague."):
            r1 = self.parse(s)
            self.assertEqual(r1["outcome"], "claim", s)
            self.assertEqual(r1["tense"], "past", s)
            rendered = english.render_claim(
                r1, self.rparams, self.relations)
            self.assertIn(" was ", rendered, s)
            r2 = self.parse(rendered)
            self.assertEqual(r2["outcome"], "claim", rendered)
            for key in ("subject", "attribute", "value",
                        "polarity", "modality", "tense"):
                self.assertEqual(r2[key], r1[key],
                                 f"{s} -> {rendered}")
        # Present-tense controls render exactly as before.
        r1 = self.parse("Eve is not a cartographer.")
        self.assertEqual(
            english.render_claim(r1, self.rparams,
                                 self.relations),
            "Eve is not a cartographer.")
        # A hedged past claim has no canonical form: the
        # governed hedge surface has no past — declared,
        # like the hedged G3/G6 limitations.
        r1 = self.parse("Eve was possibly a cartographer.")
        self.assertEqual(r1["outcome"], "claim")
        self.assertEqual((r1["modality"], r1["tense"]),
                         ("hedged", "past"))
        with self.assertRaises(ValueError):
            english.render_claim(r1, self.rparams,
                                 self.relations)

    def test_f12_f13_bounded_round_trip_fuzz(self):
        # The wave's 2,400-case round-trip fuzz, bounded to
        # a deterministic seed in the standing suite (the
        # full run is the rung's own verification, not a
        # suite cost). Baseline on the wave's seed: 476
        # tense-only breaks (F13) and 130 attribute
        # mis-slots (F12); the fixed tree must show none.
        import random
        rng = random.Random(20261205)
        subjects = ["Eve", "Eve's mother",
                    "Eve's mother's friend",
                    "the cartographer", "Nova", "the index"]
        kind_values = ["cartographer", "engineer", "actress",
                       "keeper", "French speaker", "map maker"]
        attrs = ["eye color", "ancestry", "date of birth",
                 "place of birth", "mother", "name"]
        values = ["hazel-green", "French and Czech", "Prague",
                  "mem_0.omni", "0.541685", "bank"]

        def tup(r):
            return (r["subject"], r["attribute"], r["value"],
                    r["polarity"], r["modality"], r["tense"],
                    r["kind"], r.get("target"))

        def gen():
            s = rng.choice(subjects)
            pol = rng.choice([1, 1, -1])
            tense = rng.choice(["present", "past"])
            cop = {("present", 1): "is",
                   ("present", -1): "is not",
                   ("past", 1): "was",
                   ("past", -1): "was not"}[(tense, pol)]
            fam = rng.choice(["g1", "g2of", "g2poss", "g6"])
            if fam == "g1":
                v = rng.choice(kind_values)
                art = "an" if v[:1].lower() in "aeiou" else "a"
                yield f"{s} {cop} {art} {v}."
            elif fam == "g2of":
                yield (f"The {rng.choice(attrs)} of {s} "
                       f"{cop} {rng.choice(values)}.")
            elif fam == "g2poss":
                if "'s" not in s and not s.startswith("Eve"):
                    s = "Eve's mother"
                yield (f"{s}'s {rng.choice(attrs)} {cop} "
                       f"{rng.choice(values)}."
                       ).replace("'s's", "'s")
            elif fam == "g6":
                yield (f"{s} contains "
                       f"{rng.randint(0, 999)} files.")
            for r in self.relations:
                surf = (r["surface_past"] if tense == "past"
                        else r["surface_present"])
                yield (f"{s} {surf} "
                       f"{rng.choice(['Prague', 'the archive'])}.")
            yield (f"The index gives Eve's "
                   f"{rng.choice(attrs)} as "
                   f"{rng.choice(values)}.")

        breaks = []
        for _i in range(40):
            for sent in gen():
                r1 = self.parse(sent)
                self.assertEqual(r1["outcome"], "claim", sent)
                try:
                    rendered = english.render_claim(
                        r1, self.rparams, self.relations)
                except ValueError:
                    continue  # declared limitation, not a break
                r2 = self.parse(rendered)
                if r2["outcome"] != "claim" \
                        or tup(r1) != tup(r2):
                    breaks.append((sent, rendered))
        self.assertEqual(breaks, [])


if __name__ == "__main__":
    unittest.main()
