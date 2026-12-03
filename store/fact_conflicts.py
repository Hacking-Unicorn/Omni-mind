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


def judge_slot(slot_claims):
    """Return (state, trit, values) for one slot's judging claims."""
    values = {}
    for c in slot_claims:
        values.setdefault(c["value"], []).append(c)
    if not values:
        return "unjudged", 0, values
    if len(values) == 1:
        return "agreed", 1, values
    return "contested", 0, values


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
        entry = {
            "subject": subject, "attribute": attribute,
            "state": state, "trit": trit,
            "claims": [{"id": c["id"], "value": c["value"],
                        "source": c["source"], "kind": c["kind"]}
                       for c in slot_claims],
            "distinct_values": {str(v): [c["id"] for c in cs]
                                for v, cs in values.items()},
        }
        slot_results.append(entry)
        if state == "contested":
            kinds = {c["kind"] for c in slot_claims}
            kind = ("claim_vs_measurement" if "measurement" in kinds
                    else "value_fork")
            conflicts.append({
                "format": "omni-mind-fact-conflict/1",
                "kind": kind,
                "slot": {"subject": subject, "attribute": attribute},
                "values": {str(v): [{"id": c["id"],
                                     "source": c["source"],
                                     "kind": c["kind"],
                                     "quote": c["quote"]}
                                    for c in cs]
                           for v, cs in values.items()},
                "pairs": cross_pairs(values),
                "semantics": "two or more distinct values asserted "
                             "for one fact slot; the slot's trit is 0 "
                             "(unknown-contested) — disagreement is "
                             "preserved, never averaged",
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
        target = assertions_by_doc_slot.get(
            (c["subject"], c["attribute"], c["about_document"]), set())
        entry = {"claim": c["id"], "slot": {"subject": c["subject"],
                                            "attribute": c["attribute"]},
                 "index": c["source"], "about_document": c["about_document"],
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
                "document": {"source": c["about_document"],
                             "asserted_values": sorted(str(v)
                                                       for v in target),
                             "claims": [o["id"] for o in claims
                                        if o["kind"] == "assertion"
                                        and o["source"] ==
                                        c["about_document"]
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

    out_dir.mkdir(parents=True, exist_ok=True)
    minted_files = []
    if conflicts:
        cdir = out_dir / "fact-conflicts"
        cdir.mkdir(parents=True, exist_ok=True)
        for c in conflicts:
            name = (f"fact-conflict-{slug(c['slot']['subject'])}-"
                    f"{slug(c['slot']['attribute'])}-{c['kind']}.json")
            (cdir / name).write_text(json.dumps(c, indent=1) + "\n")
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
    (out_dir / rec_name).write_text(json.dumps(record, indent=1) + "\n")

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
