#!/usr/bin/env python3
"""fact_conflicts polarity/modality regressions — attack wave 1
fix rung 1, find F10.

The wave found fact_conflicts.judge_slot grouping by value
only: an assertion and a DENIAL of one value judged "agreed"
(trit +1) — the denial counted as corroboration — and a
hedged-only slot judged "agreed" although the reader's
registered semantics give a hedged claim trit 0 permanently.
The invariant lived in the reader suite's projection
convention, not in the judge. These tests pin the judge's own
enforcement, at judge_slot level and end-to-end through the
CLI on the wave's crafted fixture shape:

  assertion + denial of one value -> contested, trit 0, and a
      minted "negation_fork" conflict;
  hedged-only slot -> "hedged", trit 0, no conflict, never
      agreed;
  a hedge neither corroborates another value nor breaks a
      fork;
  denials alone -> "denied", trit 0;
  claims without /2 polarity/modality fields default to
      asserted +1 — the /1 fixture's verdicts are unchanged.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STORE))

import fact_conflicts  # noqa: E402


def claim(cid, value, polarity=1, modality="asserted",
          subject="Eve", attribute="eye_color", source="doc-a",
          kind="assertion"):
    return {"id": cid, "subject": subject, "attribute": attribute,
            "value": value, "source": source, "kind": kind,
            "polarity": polarity, "modality": modality,
            "quote": f"quote for {cid}"}


def judge(claims):
    slots = fact_conflicts.slot_table(claims)
    assert len(slots) == 1
    return fact_conflicts.judge_slot(next(iter(slots.values())))


class TestPolarityModality(unittest.TestCase):
    def test_denial_is_a_fork_not_corroboration(self):
        state, trit, _ = judge([
            claim("a1", "hazel-green", source="doc-a"),
            claim("a2", "hazel-green", polarity=-1,
                  source="doc-b")])
        self.assertEqual((state, trit), ("contested", 0))

    def test_hedged_only_slot_never_agreed(self):
        state, trit, _ = judge([
            claim("a3", "French & Czech", modality="hedged",
                  attribute="ancestry", source="doc-c")])
        self.assertEqual((state, trit), ("hedged", 0))

    def test_hedge_neither_corroborates_nor_breaks(self):
        # A hedged claim on a second value does not contest the
        # standing assertion of the first.
        state, trit, _ = judge([
            claim("a1", "hazel-green"),
            claim("a2", "blue", modality="hedged")])
        self.assertEqual((state, trit), ("agreed", 1))
        # A hedged restatement does not break a negation fork.
        state, trit, _ = judge([
            claim("a1", "hazel-green"),
            claim("a2", "hazel-green", polarity=-1),
            claim("a3", "hazel-green", modality="hedged")])
        self.assertEqual((state, trit), ("contested", 0))

    def test_denial_only_slot_is_denied(self):
        state, trit, _ = judge([
            claim("a1", "hazel-green", polarity=-1)])
        self.assertEqual((state, trit), ("denied", 0))

    def test_two_asserted_values_still_contested(self):
        state, trit, _ = judge([
            claim("a1", "hazel-green"),
            claim("a2", "blue", source="doc-b")])
        self.assertEqual((state, trit), ("contested", 0))

    def test_unmarked_claims_default_to_asserted(self):
        # The /1 shape: no polarity/modality keys at all.
        bare = [{"id": "b1", "subject": "Eve's father",
                 "attribute": "ancestry", "value": "German",
                 "source": "doc-a", "kind": "assertion",
                 "quote": "q"}]
        state, trit, _ = judge(bare)
        self.assertEqual((state, trit), ("agreed", 1))


class TestCraftedFixtureEndToEnd(unittest.TestCase):
    """The wave's crafted /2 fixture through the CLI entry."""

    def run_fixture(self, claims):
        fixture = {"format": "omni-mind-fact-claims/2",
                   "claims": claims}
        with tempfile.TemporaryDirectory() as td:
            fx = Path(td) / "crafted.json"
            fx.write_text(json.dumps(fixture, indent=1))
            out = Path(td) / "out"
            rc = fact_conflicts.main(
                ["--fixture", str(fx), "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            record = json.loads(next(
                out.glob("fact-conflict-check-*.json"))
                .read_text())
            minted = {p.name: json.loads(p.read_text())
                      for p in (out / "fact-conflicts").glob("*.json")
                      } if (out / "fact-conflicts").exists() else {}
            return record, minted

    def test_wave_fixture_verdicts(self):
        record, minted = self.run_fixture([
            claim("a1", "hazel-green", source="doc-a"),
            claim("a2", "hazel-green", polarity=-1,
                  source="doc-b"),
            claim("a3", "French & Czech", modality="hedged",
                  attribute="ancestry", source="doc-c")])
        slots = {(s["subject"], s["attribute"]): s
                 for s in record["slots"]}
        eye = slots[("Eve", "eye_color")]
        self.assertEqual((eye["state"], eye["trit"]),
                         ("contested", 0))
        self.assertEqual(eye["stances"]["hazel-green"]
                         ["assertions"], ["a1"])
        self.assertEqual(eye["stances"]["hazel-green"]
                         ["denials"], ["a2"])
        anc = slots[("Eve", "ancestry")]
        self.assertEqual((anc["state"], anc["trit"]),
                         ("hedged", 0))
        self.assertEqual(record["conflicts"], 1)
        forks = [c for c in minted.values()
                 if c["kind"] == "negation_fork"]
        self.assertEqual(len(forks), 1)
        self.assertEqual(forks[0]["slot"],
                         {"subject": "Eve",
                          "attribute": "eye_color"})
        self.assertEqual(forks[0]["pairs"],
                         [{"a": "a1", "b": "a2",
                           "values": ["hazel-green", "hazel-green"],
                           "sources": ["doc-a", "doc-b"]}])

    def test_committed_fixture_verdicts_unchanged(self):
        fixture = json.loads(
            (STORE / "fixtures" / "eve-facts.json").read_text())
        slots = fact_conflicts.slot_table(fixture["claims"])
        verdicts = {}
        for (subj, attr), claims in slots.items():
            state, trit, _v = fact_conflicts.judge_slot(claims)
            verdicts[(subj, attr)] = (state, trit)
        self.assertEqual(verdicts[("Eve's mother", "ancestry")],
                         ("contested", 0))
        self.assertEqual(verdicts[("Eve's father", "ancestry")],
                         ("agreed", 1))


class TestReaderAttributionKey(unittest.TestCase):
    """Attack wave 1 fix rung 3, find F11: the judge required
    the /1 attribution key ('about_document') and died with a
    KeyError on the committed READER fixture, whose /2
    index_attribution claims name the described document
    'target'. The judge now resolves either key — and the
    /2 key is genuinely checked, not merely tolerated."""

    def run_main(self, fixture_path):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            rc = fact_conflicts.main(
                ["--fixture", str(fixture_path),
                 "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            record = json.loads(next(
                out.glob("fact-conflict-check-*.json"))
                .read_text())
            minted = {p.name: json.loads(p.read_text())
                      for p in (out / "fact-conflicts").glob("*.json")
                      } if (out / "fact-conflicts").exists() else {}
            return record, minted

    def test_committed_reader_fixture_runs(self):
        # The wave's crash repro, end to end: the judge
        # consumes the fixture its own pipeline produces.
        record, _minted = self.run_main(
            STORE / "fixtures" /
            "english-reader-claims-2026-12-05.json")
        self.assertEqual(record["claims"], 26)
        self.assertEqual(len(record["slots"]), 16)
        attrs = {a["claim"]: a for a in record["attributions"]}
        self.assertEqual(set(attrs), {"r011", "r026"})
        self.assertEqual(attrs["r011"]["about_document"],
                         "Family History")
        self.assertEqual(attrs["r026"]["about_document"],
                         "Personal History")
        # No assertion in the fixture is sourced from a
        # document under those names (assertions carry
        # corpus ids), so both attributions record honestly
        # as unjudged — not verified, not crashed.
        self.assertEqual(attrs["r011"]["state"], "unjudged")
        self.assertEqual(attrs["r026"]["state"], "unjudged")

    def test_target_key_is_checked(self):
        # A /2 index_attribution whose 'target' names a
        # document the fixture DOES carry assertions from:
        # a matching value verifies, a differing one mints
        # an index_misattribution — the key is load-bearing.
        def fixture(attributed):
            return {"format": "omni-mind-fact-claims/2",
                    "claims": [
                        claim("a1", "French & Czech",
                              attribute="ancestry",
                              source="Family History"),
                        {"id": "i1", "subject": "Eve",
                         "attribute": "ancestry",
                         "value": attributed,
                         "source": "the index",
                         "kind": "index_attribution",
                         "polarity": 1, "modality": "asserted",
                         "quote": "quote for i1",
                         "target": "Family History"}]}

        with tempfile.TemporaryDirectory() as td:
            fx = Path(td) / "ok.json"
            fx.write_text(json.dumps(
                fixture("French & Czech"), indent=1))
            record, minted = self.run_main(fx)
        self.assertEqual(record["attributions"][0]["state"],
                         "verified")
        self.assertEqual(record["conflicts"], 0)

        with tempfile.TemporaryDirectory() as td:
            fx = Path(td) / "bad.json"
            fx.write_text(json.dumps(
                fixture("Czech & Russian"), indent=1))
            record, minted = self.run_main(fx)
        self.assertEqual(record["attributions"][0]["state"],
                         "misattribution")
        self.assertEqual(record["conflicts"], 1)
        kinds = [c["kind"] for c in minted.values()]
        self.assertEqual(kinds, ["index_misattribution"])


if __name__ == "__main__":
    unittest.main()
