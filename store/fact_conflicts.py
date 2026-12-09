#!/usr/bin/env python3
"""Fact-level contradiction objects for the Omni-Mind store.

conflicts.py judges one relation (edge weights) from two sources.
This is the generalization to fact claims: a fixture of sourced
claims (format omni-mind-fact-claims/1), each claim naming a
(subject, attribute) slot, a value, and the document that states
it. Three claim kinds:

  assertion         a document states the value in its own voice;
  measurement       a value measured by the checking run itself
                    (e.g. a folder listing counted firsthand);
  index_attribution a document reports what ANOTHER document says
                    (an index entry). Attributions do not assert a
                    value; they are checked against the document
                    they describe.

Semantics (Kleene, as in conflicts.py — disagreement demotes a
slot to unknown; it is never averaged away):

  - A slot whose assertions/measurements agree on one value is
    AGREED (trit +1, settled relative to the fixture).
  - A slot with two or more distinct asserted values is
    CONTESTED (trit 0, unknown-contested) and mints a first-class
    conflict record (format omni-mind-fact-conflict/1): kind
    "value_fork", or "claim_vs_measurement" when a measurement is
    one of the sides.
  - An index_attribution whose value differs from the single value
    its target document asserts mints an "index_misattribution"
    conflict: the index sides against the document it indexes.
    An attribution that matches is recorded as verified.

Polarity and modality (format /2 claims carry them; /1 claims
omit them and default to polarity +1, modality "asserted" —
exactly the /1 semantics). The judge applies the reader's own
proposition bookkeeping (english.py proposition_bookkeeping) at
the slot:

  - A hedged claim contributes trit 0 permanently: it can never
    create a standing value, corroborate an assertion, or break
    a fork. A slot with only hedged claims is "hedged" (trit 0),
    never "agreed".
  - A value both asserted and denied is a negation fork: the
    slot is "contested" (trit 0) and mints a "negation_fork"
    conflict. A denial is never corroboration of the value it
    denies.
  - A slot whose only asserted-modality claims are denials is
    "denied" (trit 0): a standing denial, recorded, not a
    disagreement and not an agreement.

Every run writes the full per-slot table to a run record
(store/records/fact-conflict-check-<date>.json), conflict or not —
an agreed slot is a result, and it is recorded, not assumed.

Usage:
  python3 fact_conflicts.py [--fixture FILE] [--out-dir DIR]

Stdlib only, following the repo's host-side pattern.
"""

import argparse
import datetime
import itertools
import json
import re
import sys
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
DEFAULT_FIXTURE = STORE_DIR / "fixtures" / "eve-facts.json"

sys.path.insert(0, str(STORE_DIR))
import distill  # noqa: E402  (the write guard; rung 4)
JUDGING_KINDS = ("assertion", "measurement")


def slug(text):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-",
                                     str(text).lower())).strip("-")


def slot_table(claims):
    """Group judging claims (assertions + measurements) by slot."""
    slots = {}
    for c in claims:
        if c["kind"] in JUDGING_KINDS:
            slots.setdefault((c["subject"], c["attribute"]), []).append(c)
    return slots


def claim_stance(c):
    """The stance a judging claim takes toward its value:
    "assertion", "denial", or "hedge". Modality is consulted
    first, mirroring the reader's bookkeeping: a hedged claim is
    a hedge whatever its polarity. Claims without the /2 fields
    default to polarity +1, modality "asserted"."""
    if c.get("modality", "asserted") == "hedged":
        return "hedge"
    return "assertion" if c.get("polarity", 1) == 1 else "denial"


def stance_breakdown(slot_claims):
    """{value: {"assertions": [...], "denials": [...],
    "hedges": [...]}} over one slot's judging claims."""
    out = {}
    for c in slot_claims:
        bucket = out.setdefault(
            c["value"],
            {"assertions": [], "denials": [], "hedges": []})
        bucket[claim_stance(c) + "s"].append(c)
    return out


def judge_slot(slot_claims):
    """Return (state, trit, values) for one slot's judging claims.

    values groups every judging claim by value (the historical
    return shape). The verdict itself is polarity/modality
    aware: a value with both assertions and denials is a
    negation fork (contested); two or more values with standing
    assertions are contested; exactly one standing asserted
    value is agreed; denials alone are "denied"; hedges alone
    are "hedged" — a hedge never creates a standing value."""
    values = {}
    for c in slot_claims:
        values.setdefault(c["value"], []).append(c)
    if not values:
        return "unjudged", 0, values
    breakdown = stance_breakdown(slot_claims)
    forked = [v for v, b in breakdown.items()
              if b["assertions"] and b["denials"]]
    standing = [v for v, b in breakdown.items()
                if b["assertions"] and not b["denials"]]
    if forked or len(standing) >= 2:
        return "contested", 0, values
    if len(standing) == 1:
        return "agreed", 1, values
    if any(b["denials"] for b in breakdown.values()):
        return "denied", 0, values
    if any(b["hedges"] for b in breakdown.values()):
        return "hedged", 0, values
    return "unjudged", 0, values


def cross_pairs(values):
    """Every claim pair (a, b) whose values differ, ids ascending."""
    pairs = []
    flat = [c for cs in values.values() for c in cs]
    for a, b in itertools.combinations(sorted(flat,
                                              key=lambda c: c["id"]), 2):
        if a["value"] != b["value"]:
            pairs.append({"a": a["id"], "b": b["id"],
                          "values": [a["value"], b["value"]],
                          "sources": [a["source"], b["source"]]})
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    ap.add_argument("--out-dir", default=str(STORE_DIR / "records"))
    args = ap.parse_args(argv)

    fixture_path = Path(args.fixture)
    out_dir = Path(args.out_dir)
    today = datetime.date.today().isoformat()
    fixture = json.loads(fixture_path.read_text())
    claims = fixture["claims"]
    by_id = {c["id"]: c for c in claims}

    slots = slot_table(claims)
    slot_results = []
    conflicts = []

    for (subject, attribute), slot_claims in sorted(slots.items()):
        state, trit, values = judge_slot(slot_claims)
        breakdown = stance_breakdown(slot_claims)
        entry_claims = []
        for c in slot_claims:
            ec = {"id": c["id"], "value": c["value"],
                  "source": c["source"], "kind": c["kind"]}
            if "polarity" in c:
                ec["polarity"] = c["polarity"]
            if "modality" in c:
                ec["modality"] = c["modality"]
            entry_claims.append(ec)
        entry = {
            "subject": subject, "attribute": attribute,
            "state": state, "trit": trit,
            "claims": entry_claims,
            "distinct_values": {str(v): [c["id"] for c in cs]
                                for v, cs in values.items()},
        }
        if any("polarity" in c or "modality" in c
               for c in slot_claims):
            entry["stances"] = {
                str(v): {stance: [c["id"] for c in cs]
                         for stance, cs in b.items()}
                for v, b in breakdown.items()}
        slot_results.append(entry)
        if state == "contested":
            slot_ref = {"subject": subject, "attribute": attribute}

            def claim_view(c):
                return {"id": c["id"], "source": c["source"],
                        "kind": c["kind"], "quote": c["quote"]}

            forked = {v: b for v, b in breakdown.items()
                      if b["assertions"] and b["denials"]}
            if forked:
                pairs = []
                for v, b in forked.items():
                    for a in b["assertions"]:
                        for d in b["denials"]:
                            pair = sorted((a, d),
                                          key=lambda c: c["id"])
                            pairs.append({
                                "a": pair[0]["id"], "b": pair[1]["id"],
                                "values": [v, v],
                                "sources": [pair[0]["source"],
                                            pair[1]["source"]]})
                conflicts.append({
                    "format": "omni-mind-fact-conflict/1",
                    "kind": "negation_fork",
                    "slot": slot_ref,
                    "values": {str(v): [claim_view(c) for c in
                                        b["assertions"] + b["denials"]]
                               for v, b in forked.items()},
                    "pairs": pairs,
                    "semantics": "one value is both asserted and "
                                 "denied for a single fact slot; "
                                 "the slot's trit is 0 "
                                 "(unknown-contested) — a denial "
                                 "forks the assertion, it never "
                                 "corroborates the value it denies",
                    "minted": today,
                })
            asserted = {v: b["assertions"]
                        for v, b in breakdown.items()
                        if b["assertions"]}
            if len(asserted) >= 2:
                kinds = {c["kind"] for cs in asserted.values()
                         for c in cs}
                kind = ("claim_vs_measurement"
                        if "measurement" in kinds else "value_fork")
                conflicts.append({
                    "format": "omni-mind-fact-conflict/1",
                    "kind": kind,
                    "slot": slot_ref,
                    "values": {str(v): [claim_view(c) for c in cs]
                               for v, cs in asserted.items()},
                    "pairs": cross_pairs(asserted),
                    "semantics": "two or more distinct values "
                                 "asserted for one fact slot; the "
                                 "slot's trit is 0 "
                                 "(unknown-contested) — disagreement "
                                 "is preserved, never averaged",
                    "minted": today,
                })

    # Index attributions: checked against the document they describe.
    attribution_results = []
    assertions_by_doc_slot = {}
    for c in claims:
        if c["kind"] == "assertion":
            key = (c["subject"], c["attribute"], c["source"])
            assertions_by_doc_slot.setdefault(key, set()).add(c["value"])
    for c in claims:
        if c["kind"] != "index_attribution":
            continue
        # The document the attribution describes: /1 claims
        # name it 'about_document'; the reader's /2 claims
        # name it 'target' (wave-1 F11 — the judge required
        # the /1 key and died with a KeyError on the committed
        # reader fixture, the artifact its own pipeline
        # produces). A claim carrying neither key describes
        # nothing the judge can look up: it records unjudged,
        # it does not crash the run.
        about = c.get("about_document", c.get("target"))
        target = assertions_by_doc_slot.get(
            (c["subject"], c["attribute"], about), set())
        entry = {"claim": c["id"], "slot": {"subject": c["subject"],
                                            "attribute": c["attribute"]},
                 "index": c["source"], "about_document": about,
                 "attributed_value": c["value"],
                 "document_values": sorted(str(v) for v in target)}
        if len(target) == 1 and c["value"] not in target:
            entry["state"] = "misattribution"
            conflicts.append({
                "format": "omni-mind-fact-conflict/1",
                "kind": "index_misattribution",
                "slot": {"subject": c["subject"],
                         "attribute": c["attribute"]},
                "index": {"source": c["source"], "claim": c["id"],
                          "attributed_value": c["value"],
                          "quote": c["quote"]},
                "document": {"source": about,
                             "asserted_values": sorted(str(v)
                                                       for v in target),
                             "claims": [o["id"] for o in claims
                                        if o["kind"] == "assertion"
                                        and o["source"] == about
                                        and o["subject"] == c["subject"]
                                        and o["attribute"] ==
                                        c["attribute"]]},
                "semantics": "the index attributes a value to a "
                             "document that asserts a different one; "
                             "the index sides against the document "
                             "it indexes",
                "minted": today,
            })
        elif len(target) == 1:
            entry["state"] = "verified"
        else:
            entry["state"] = "unjudged"
        attribution_results.append(entry)

    # -- Guarded record writes (race rung 4, BL-35 F-A1) ----
    # Same class as conflicts.py: the --out-dir writes were
    # bare .write_text, and a symlink planted at the
    # run-record name or at a minted child's (deterministic,
    # tool-computed) name overwrote a never-forget-marked
    # memory, rc 0. The whole output set is computed first,
    # then written through distill.guarded_write_records:
    # targets resolving under the store's records/ tree are
    # sanctioned by exact path; anything resolving anywhere
    # else is refused by name before any write, rc 2.
    writes = []
    minted_files = []
    if conflicts:
        cdir = out_dir / "fact-conflicts"
        for c in conflicts:
            name = (f"fact-conflict-{slug(c['slot']['subject'])}-"
                    f"{slug(c['slot']['attribute'])}-{c['kind']}.json")
            writes.append((cdir / name,
                           json.dumps(c, indent=1) + "\n"))
            minted_files.append(str(cdir / name))

    record = {
        "format": "omni-mind-fact-conflict-check/1",
        "date": today,
        "fixture": str(fixture_path),
        "fixture_format": fixture["format"],
        "claims": len(claims),
        "slots": slot_results,
        "attributions": attribution_results,
        "conflicts": len(conflicts),
        "minted": minted_files,
    }
    rec_name = f"fact-conflict-check-{today}.json"
    writes.append((out_dir / rec_name,
                   json.dumps(record, indent=1) + "\n"))
    refusal = distill.guarded_write_records(writes,
                                            store_dir=STORE_DIR)
    if refusal is not None:
        print(f"fact_conflicts: {refusal}; refused before any "
              f"write", file=sys.stderr)
        return 2

    print(f"fact conflict check: {len(claims)} claims, "
          f"{len(slot_results)} slots, {len(conflicts)} conflict(s)")
    for s in slot_results:
        vals = ", ".join(f"{v} x{len(ids)}"
                         for v, ids in s["distinct_values"].items())
        print(f"  slot ({s['subject']}, {s['attribute']}): "
              f"{s['state']} (trit {s['trit']:+d}) — {vals}")
    for a in attribution_results:
        print(f"  attribution {a['claim']}: index {a['index']!r} on "
              f"({a['slot']['subject']}, {a['slot']['attribute']}) -> "
              f"{a['state']}")
    for c in conflicts:
        print(f"  CONFLICT [{c['kind']}] "
              f"({c['slot']['subject']}, {c['slot']['attribute']})")
    print(f"run record: {out_dir / rec_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
