#!/usr/bin/env python3
"""English skill v1 — the renderer. Outbound transducer ONLY.

Design: design/english-skill-brief.md (section 4, outbound
rendering; section 1, scope law). Build registration:
design/english-render-registration.md. Nova's rulings: rendering
ships before reading; the relation vocabulary is the brief's
six, governed, carried in english-parameters.json for the
future parser increment — THIS MODULE CONTAINS NO PARSER and
ingests nothing.

What this module is: template slot-filling over verified store
state. It reads the judgment layer's records — the fact-conflict
check record and its minted conflict records, the source-trust
run, the trust-adjudication run, the subtree-consolidation
schedule, the grown distill record — and emits English sentences
whose every filled value comes from those records. Templates
are governed data (store/english-parameters.json), not code
discretion: this module may only fill slots.

What this module is not: it has NO write path to any verdict,
trust, or filing record. It writes exactly one artifact of its
own — the companion render record
(store/records/english-render-<date>.json, format
omni-mind-english-render/1) — and appends that record's nodes
to the provenance DAG. The render record is marked
source_eligible: false; a rendering is a view of state, never
a source for the claims it renders (brief section 1).

Every emitted sentence carries, in the companion record, its
fills (each with the recorded raw value beside the rendered
display string) and its trace (DAG node ids + record files with
SHA--256 hashes + claim ids). A sentence with no trace is a
build error, enforced by the gate in store/tests/test_english.py.

Usage:
  python3 english.py render [--date YYYY-MM-DD]

Stdlib only, deterministic, following the repo's host-side
pattern (fact_conflicts.py, adjudicate.py).
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import distill  # noqa: E402  (the write guard; rung 4)
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
PARAMS_FILE = STORE_DIR / "english-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
RECORDS_DIR = STORE_DIR / "records"

CHECK_RECORD = RECORDS_DIR / "fact-conflict-check-2026-12-03.json"
CONFLICTS_DIR = RECORDS_DIR / "fact-conflicts"
FIXTURE = STORE_DIR / "fixtures" / "eve-facts.json"
TRUST_RECORD = RECORDS_DIR / "source-trust-run-2026-12-03.json"
ADJ_RECORD = RECORDS_DIR / "trust-adjudication-run-2026-12-03.json"
SCHEDULE_RECORD = RECORDS_DIR / "subtree-consolidation-schedule-2026-12-03.json"
DISTILL_RECORD = STORE_DIR / "distill-run-2026-12-03-grown.json"

# DAG node ids of the rendered state (verified against
# provenance.json by the gate; a rename breaks the build loudly).
NODE_CHECK = "eve-fact-conflict-check-2026-12-03"
NODE_FIXTURE = "eve-facts-fixture"
NODE_TRUST = "source-trust-run-2026-12-03"
NODE_ADJ = "trust-adjudication-run-2026-12-03"
NODE_SCHEDULE = "subtree-consolidation-schedule-2026-12-03"
NODE_DISTILL = "distill-run-2026-12-03-grown"
NODE_PARAMS = "english-parameters-v1"


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def load_parameters():
    return load_json(PARAMS_FILE)


# ----------------------------------------------------------------
# Governed surface rules (english-parameters.json)
# ----------------------------------------------------------------

def fmt_num(x, params):
    """The one number format: decimal_places places, zeros trimmed."""
    places = params["rendering"]["number_format"]["decimal_places"]
    s = f"{float(x):.{places}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def display_attr(key):
    """Slot key -> display form: underscores render as spaces."""
    return str(key).replace("_", " ")


def anchor_quote(quote, params):
    """Shorten a quote per the governed rule. Returns
    (anchor, ellipsis): the anchor is a verbatim substring of
    the quote; the ellipsis is template punctuation, '' when
    the quote fits whole."""
    limit = params["rendering"]["quote_anchor"]["max_chars"]
    if len(quote) <= limit:
        return quote, ""
    cut = quote[:limit]
    if " " in cut:
        cut = cut[:cut.rfind(" ")]
    return cut, "…"


# ----------------------------------------------------------------
# Fills. Every value placed into a template is a fill dict:
#   raw      the recorded value (or the inputs of a derivation)
#   rendered the exact string placed in the sentence
#   kind     recorded | display | number | trit | quote_anchor |
#            derived | template
# The gate (tests/test_english.py) re-checks every fill against
# the traced source records; an invented string cannot pass.
# ----------------------------------------------------------------

def f_recorded(raw):
    return {"raw": raw, "rendered": str(raw), "kind": "recorded"}


def f_display(raw):
    if isinstance(raw, list):
        rendered = " / ".join(str(v) for v in raw)
    else:
        rendered = display_attr(raw)
    return {"raw": raw, "rendered": rendered, "kind": "display"}


def f_number(raw, params):
    return {"raw": raw, "rendered": fmt_num(raw, params),
            "kind": "number"}


def f_trit(raw):
    raw = int(raw)
    return {"raw": raw, "rendered": f"{raw:+d}" if raw else "0",
            "kind": "trit"}


def f_quote(quote, params):
    anchor, ellipsis = anchor_quote(quote, params)
    return ({"raw": quote, "rendered": anchor, "kind": "quote_anchor"},
            {"raw": bool(ellipsis), "rendered": ellipsis,
             "kind": "template"})


def f_template(rendered, raw=None):
    return {"raw": raw, "rendered": rendered, "kind": "template"}


def fill_text(template, fills):
    """Fill a template from fill dicts (rendered strings only)."""
    return template.format_map(
        {k: v["rendered"] for k, v in fills.items()})


def record_ref(path):
    p = Path(path)
    try:
        rel = str(p.relative_to(REPO))
    except ValueError:
        rel = str(p)
    return {"path": rel, "sha256": sha256(p.read_bytes())}


# ----------------------------------------------------------------
# Verdict view — fact_conflicts state
# ----------------------------------------------------------------

def _conflict_index():
    """(subject, attribute, kind) -> minted conflict record."""
    idx = {}
    for path in sorted(CONFLICTS_DIR.glob("*.json")):
        rec = load_json(path)
        slot = rec["slot"]
        idx[(slot["subject"], slot["attribute"], rec["kind"])] = (path, rec)
    return idx


def _value_clause(value, claims, params, templates):
    """One clause for one distinct value of a contested slot.
    The anchor claim is the lowest claim id; the quote comes
    from the minted conflict record."""
    anchor = min(claims, key=lambda c: c["id"])
    q_fill, e_fill = f_quote(anchor["quote"], params)
    fills = {
        "value": f_recorded(value),
        "source": f_recorded(anchor["source"]),
        "quote_anchor": q_fill,
        "ellipsis": e_fill,
        "count_clause": f_template(
            templates["count_clause"].format(count=len(claims))
            if len(claims) > 1 else "", raw=len(claims)),
    }
    tmpl = (templates["clause_measurement"] if anchor["kind"] == "measurement"
            else templates["clause_assertion"])
    return fill_text(tmpl, fills), fills, [c["id"] for c in claims]


def render_verdicts(params):
    templates = params["rendering"]["templates"]
    check = load_json(CHECK_RECORD)
    fixture = load_json(FIXTURE)
    fixture_claims = {c["id"]: c for c in fixture["claims"]}
    conflicts = _conflict_index()
    sentences = []
    not_rendered = []

    for slot in check["slots"]:
        subject, attribute = slot["subject"], slot["attribute"]
        base_fills = {"subject": f_recorded(subject),
                      "attribute": f_display(attribute)}
        if slot["state"] == "agreed":
            anchor = min(slot["claims"], key=lambda c: c["id"])
            quote = fixture_claims[anchor["id"]]["quote"]
            q_fill, e_fill = f_quote(quote, params)
            fills = dict(base_fills)
            fills.update({
                "value": f_recorded(anchor["value"]),
                "source": f_recorded(anchor["source"]),
                "quote_anchor": q_fill, "ellipsis": e_fill,
            })
            sentences.append({
                "view": "verdict", "kind": "agreed_slot",
                "slot": {"subject": subject, "attribute": attribute},
                "text": fill_text(templates["verdict_agreed"], fills),
                "fills": fills,
                "trace": {"nodes": [NODE_CHECK, NODE_FIXTURE],
                          "records": [record_ref(CHECK_RECORD),
                                      record_ref(FIXTURE)],
                          "claims": [c["id"] for c in slot["claims"]]},
            })
        elif slot["state"] == "contested":
            kinds = {c["kind"] for c in slot["claims"]}
            kind = ("claim_vs_measurement" if "measurement" in kinds
                    else "value_fork")
            cpath, crec = conflicts[(subject, attribute, kind)]
            clauses, clause_fills, claim_ids = [], [], []
            for value, claims in crec["values"].items():
                text, fills, ids = _value_clause(value, claims,
                                                 params, templates)
                clauses.append(text)
                clause_fills.append(fills)
                claim_ids.extend(ids)
            fills = dict(base_fills)
            fills["clauses"] = f_template("; ".join(clauses))
            sentences.append({
                "view": "verdict", "kind": f"contested_slot:{kind}",
                "slot": {"subject": subject, "attribute": attribute},
                "text": fill_text(templates["verdict_contested"], fills),
                "fills": fills, "clause_fills": clause_fills,
                "trace": {"nodes": [NODE_CHECK],
                          "records": [record_ref(CHECK_RECORD),
                                      record_ref(cpath)],
                          "claims": sorted(claim_ids)},
            })
        else:
            not_rendered.append({
                "item": f"slot ({subject}, {attribute})",
                "reason": f"slot state {slot['state']!r} has no "
                          f"rendering template; nothing is stated",
            })

    for att in check["attributions"]:
        subject = att["slot"]["subject"]
        attribute = att["slot"]["attribute"]
        if att["state"] not in ("verified", "misattribution"):
            not_rendered.append({
                "item": f"attribution {att['claim']} on "
                        f"({subject}, {attribute})",
                "reason": f"attribution state {att['state']!r} is "
                          f"unjudged; nothing is stated",
            })
            continue
        fills = {
            "index": f_recorded(att["index"]),
            "attributed_value": f_recorded(att["attributed_value"]),
            "about_document": f_recorded(att["about_document"]),
            "attribute": f_display(attribute),
            "subject": f_recorded(subject),
            "document_values": f_display(att["document_values"]),
        }
        tmpl = (templates["attribution_verified"]
                if att["state"] == "verified"
                else templates["attribution_misattribution"])
        sentences.append({
            "view": "verdict", "kind": f"attribution:{att['state']}",
            "slot": {"subject": subject, "attribute": attribute},
            "text": fill_text(tmpl, fills),
            "fills": fills,
            "trace": {"nodes": [NODE_CHECK],
                      "records": [record_ref(CHECK_RECORD)],
                      "claims": [att["claim"]]},
        })
    return sentences, not_rendered


# ----------------------------------------------------------------
# Trust view — Increment 4 ledgers + adjudication leanings
# ----------------------------------------------------------------

def render_trust(params):
    templates = params["rendering"]["templates"]
    trust = load_json(TRUST_RECORD)
    adj = load_json(ADJ_RECORD)
    sentences = []

    for source, led in trust["sources"].items():
        omega = led["omega"]
        scar_tmpl = (templates["scar_clause_scarred"] if omega > 1
                     else templates["scar_clause_unscarred"])
        fills = {
            "source": f_recorded(source),
            "x": f_number(led["x"], params),
            "baseline": f_number(led["baseline"], params),
            "trit": f_trit(led["projection"]["trit"]),
            "damages": f_recorded(led["damages"]),
            "damage_word": f_template(
                "event" if led["damages"] == 1 else "events",
                raw=led["damages"]),
            "repairs": f_recorded(led["repairs"]),
            "repair_word": f_template(
                "repair" if led["repairs"] == 1 else "repairs",
                raw=led["repairs"]),
            "omega": f_number(omega, params),
            "scar_clause": f_template(scar_tmpl, raw=omega),
        }
        sentences.append({
            "view": "trust", "kind": "trust_ledger",
            "source": source,
            "text": fill_text(templates["trust_ledger"], fills),
            "fills": fills,
            "trace": {"nodes": [NODE_TRUST],
                      "records": [record_ref(TRUST_RECORD)],
                      "claims": []},
        })

    for lid in adj["leaning_order"]:
        lean = adj["leanings"][lid]
        subject = lean["slot"]["subject"]
        attribute = lean["slot"]["attribute"]
        base = {"subject": f_recorded(subject),
                "attribute": f_display(attribute),
                "margin": f_number(lean["margin"], params),
                "dead_zone": f_number(lean["dead_zone"], params)}
        if lean["leaning_trit"] == 0:
            sentences.append({
                "view": "trust", "kind": "advisory_no_lean",
                "leaning_id": lid,
                "slot": {"subject": subject, "attribute": attribute},
                "text": fill_text(templates["trust_no_lean"], base),
                "fills": base,
                "trace": {"nodes": [NODE_ADJ,
                                    f"{NODE_ADJ}-{lid}", NODE_TRUST],
                          "records": [record_ref(ADJ_RECORD)],
                          "claims": []},
            })
            continue
        favored = next(s for s in lean["sides"]
                       if s["label"] == lean["favored_side"])
        others = [s for s in lean["sides"]
                  if s["label"] != lean["favored_side"]]
        other = max(others, key=lambda s: s["balance"])
        fills = dict(base)
        fills.update({
            "favored_value": f_recorded(lean["favored_value"]),
            "favored_balance": f_number(favored["balance"], params),
            "other_balance": f_number(other["balance"], params),
        })
        kind_clause_fills = None
        if lean["item_kind"] == "index_misattribution":
            kc = {"index": f_recorded(lean["index"]),
                  "about_document": f_recorded(lean["about_document"])}
            fills["kind_clause"] = f_template(fill_text(
                templates["leaning_kind_clause_misattribution"], kc))
            kind_clause_fills = kc
        else:
            fills["kind_clause"] = f_template("")
        claim_ids = [c["claim"] for s in lean["sides"]
                     for c in s["contributions"]]
        sentences.append({
            "view": "trust", "kind": "advisory_leaning",
            "leaning_id": lid,
            "slot": {"subject": subject, "attribute": attribute},
            "text": fill_text(templates["trust_leaning"], fills),
            "fills": fills, "kind_clause_fills": kind_clause_fills,
            "trace": {"nodes": [NODE_ADJ, f"{NODE_ADJ}-{lid}",
                                NODE_TRUST],
                      "records": [record_ref(ADJ_RECORD)],
                      "claims": sorted(claim_ids)},
        })
    return sentences, []


# ----------------------------------------------------------------
# Filing view — compression memberships (distill records)
# ----------------------------------------------------------------

def tokens_to_nats(tokens, params):
    bits = params["rendering"]["nats_encoding"]["bits_per_token"]
    return tokens * bits * math.log(2)


def render_filing(params):
    templates = params["rendering"]["templates"]
    schedule = load_json(SCHEDULE_RECORD)
    distill = load_json(DISTILL_RECORD)
    sentences = []
    not_rendered = []

    for entry in schedule["savings"]:
        member = entry["member"]
        if entry["saving"] <= 0:
            not_rendered.append({
                "item": member,
                "reason": "measured compression saving is "
                          f"{entry['saving']} tokens (≈0); not "
                          f"rendered as a membership",
            })
            continue
        carried = entry["subtrees_carried"]
        carry_fills = []
        clauses = []
        for name in carried:
            cf = {"name": f_recorded(name),
                  "block": f_recorded(entry["block_tokens"][name])}
            carry_fills.append(cf)
            clauses.append(fill_text(templates["filing_carry"], cf))
        nats_raw = tokens_to_nats(entry["saving"], params)
        fills = {
            "member": f_recorded(member),
            "subtree_names": f_display(carried),
            "carry_clauses": f_template(", ".join(clauses)),
            "that_those": f_template("those" if len(carried) > 1
                                     else "that", raw=len(carried)),
            "part_word": f_template("parts" if len(carried) > 1
                                    else "part", raw=len(carried)),
            "saving": f_recorded(entry["saving"]),
            "nats": {"raw": {"tokens": entry["saving"],
                             "bits_per_token": params["rendering"]
                             ["nats_encoding"]["bits_per_token"]},
                     "rendered": fmt_num(nats_raw, params),
                     "kind": "derived",
                     "rule": "tokens * bits_per_token * ln 2 "
                             "(english-parameters nats_encoding)"},
        }
        # subtree_names joins with ", " (a display of the list);
        # f_display joins lists with " / " for values — override:
        fills["subtree_names"] = {
            "raw": carried, "rendered": ", ".join(carried),
            "kind": "display"}
        sentences.append({
            "view": "filing", "kind": "program_membership",
            "member": member,
            "text": fill_text(templates["filing_program"], fills),
            "fills": fills, "carry_fills": carry_fills,
            "trace": {"nodes": [NODE_SCHEDULE],
                      "records": [record_ref(SCHEDULE_RECORD)],
                      "claims": []},
        })

    family = distill["candidate"]["abstraction"]["name"]
    total_nats = distill["mdl"]["delta_mdl_nats"]
    instances = distill["anti_unification"]["instances"]
    names = {f["name"] for f in distill["corpus_snapshot"]["files"]}
    for inst in instances:
        member = f"{inst['id']}.omni"
        if member not in names:
            raise ValueError(f"instance {member!r} not in the "
                             f"distill corpus snapshot")
        fills = {
            "member": f_recorded(member),
            "family": f_recorded(family),
            "total_nats": f_number(total_nats, params),
            "count": f_recorded(len(instances)),
        }
        sentences.append({
            "view": "filing", "kind": "memory_membership",
            "member": member,
            "text": fill_text(templates["filing_memory"], fills),
            "fills": fills,
            "trace": {"nodes": [NODE_DISTILL],
                      "records": [record_ref(DISTILL_RECORD)],
                      "claims": []},
        })

    # Citizens with no measured compression membership: checked,
    # not rendered (trit-0 honesty in output — absence of a
    # measurement is stated as such, never dressed as a filing).
    for path in sorted((STORE_DIR / "curriculum").glob("*.omni")):
        not_rendered.append({
            "item": f"store/curriculum/{path.name}",
            "reason": "no compression membership is recorded for "
                      "this citizen; none is rendered",
        })
    return sentences, not_rendered


# ----------------------------------------------------------------
# The companion render record
# ----------------------------------------------------------------

INPUTS = [
    (NODE_CHECK, CHECK_RECORD),
    (NODE_FIXTURE, FIXTURE),
    (NODE_TRUST, TRUST_RECORD),
    (NODE_ADJ, ADJ_RECORD),
    (NODE_SCHEDULE, SCHEDULE_RECORD),
    (NODE_DISTILL, DISTILL_RECORD),
]


def build_render(date, params=None):
    """Pure: state -> companion record payload. No writes."""
    params = params or load_parameters()
    verdict, nr_v = render_verdicts(params)
    trust, nr_t = render_trust(params)
    filing, nr_f = render_filing(params)
    views = {}
    counts = {}
    for name, sents in (("verdict", verdict), ("trust", trust),
                        ("filing", filing)):
        for i, s in enumerate(sents, 1):
            s["id"] = f"{name[0].upper()}{i}"
        views[name] = {"sentences": sents}
        counts[name] = len(sents)
    return {
        "format": "omni-mind-english-render/1",
        "run_id": f"english-render-{date}",
        "date": date,
        "tool": "store/english.py",
        "parameters": NODE_PARAMS,
        "source_eligible": False,
        "source_note": "A rendering is a view of state, not "
                       "evidence. This record must never be "
                       "ingested as a source for the claims it "
                       "renders (brief section 1).",
        "inputs": [{"node": node, **record_ref(path)}
                   for node, path in INPUTS],
        "views": views,
        "not_rendered": nr_v + nr_t + nr_f,
        "counts": counts,
    }


def register_render(record, record_path, dag_path=DAG_FILE,
                    params_path=PARAMS_FILE):
    """Append the parameters node (if new) and the render-record
    node to the provenance DAG. Returns node ids added.
    Mirrors adjudicate.register_run.

    The append is a LOCKED MERGE (BL-34 F-3): nodes are built
    locally, then provenance.append_artifacts merges them
    under dag_lock from a fresh read. The pre-rung-3 shape
    (read, mutate in memory, unconditional write_text) could
    silently erase a concurrent writer's append — including
    a never-forget marking."""
    def rel(p):
        p = Path(p).resolve()
        try:
            return str(p.relative_to(REPO.resolve()))
        except ValueError:
            return str(p)

    nodes_out = []

    def add(node, artifact_bytes):
        node["sha256"] = sha256(artifact_bytes)
        nodes_out.append(node)

    add({"id": NODE_PARAMS, "kind": "english-parameters",
         "artifact": {"file": rel(params_path)},
         "parents": [],
         "produced_by": {"date": record["date"],
                         "run": "english-render-increment",
                         "tool": "store/english.py"},
         "note": "Governed parameters for the English skill: "
                 "the closed relation vocabulary (brief section "
                 "2.2, Nova's ruling: the proposed six) and the "
                 "rendering surface rules + templates (brief "
                 "section 4). Frozen before the first render."},
        Path(params_path).read_bytes())

    add({"id": record["run_id"], "kind": "english-render-record",
         "artifact": {"file": rel(record_path)},
         "parents": [NODE_PARAMS] + [n for n, _ in INPUTS],
         "produced_by": {"date": record["date"],
                         "run": record["run_id"],
                         "tool": "store/english.py"},
         "note": f"{sum(record['counts'].values())} rendered "
                 f"sentences over the current store state "
                 f"(verdict/trust/filing views); read-only over "
                 f"every record it renders; source_eligible: "
                 f"false — a rendering is never a source."},
        Path(record_path).read_bytes())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def _fresh_store_write(path, text):
    """Write one of this tool's fixed-path store artifacts
    (a records/ run record or the reader claims fixture)
    through the write guard (race rung 4, BL-35 F-A2
    Tier B): the artifact's parent directory is anchored
    and the file is written fresh relative to the
    descriptor, so a planted entry at the artifact's name
    is unlinked and replaced, never followed into a
    memory. The registration that follows reads the file
    back for its node hash, unchanged."""
    fd = distill.anchor_dir(path.parent)
    try:
        distill.fresh_write_text(path, text, dir_fd=fd)
    finally:
        os.close(fd)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["render", "read", "recover"])
    ap.add_argument("--date", default=None)
    args = ap.parse_args(argv)
    date = args.date or datetime.date.today().isoformat()

    if args.command == "read":
        return _main_read(date)
    if args.command == "recover":
        return _main_recover(date)

    record = build_render(date)
    record_path = RECORDS_DIR / f"english-render-{date}.json"
    _fresh_store_write(record_path,
                       json.dumps(record, indent=1) + "\n")
    added = register_render(record, record_path)
    print(f"english render: {record['counts']} "
          f"({sum(record['counts'].values())} sentences, "
          f"{len(record['not_rendered'])} not rendered)")
    for view in ("verdict", "trust", "filing"):
        for s in record["views"][view]["sentences"]:
            print(f"  [{s['id']}] {s['text']}")
    print(f"run record: {record_path}")
    print(f"provenance: added {len(added)} node(s): {added}")
    import provenance
    rc = provenance.cmd_verify()
    if rc != 0:
        print("GATE REJECTED — provenance verify failed after "
              "registration", file=sys.stderr)
        return 1
    return 0


# ================================================================
# THE READER (inbound) — the parser increment.
#
# Design: design/english-skill-brief.md sections 1-3 (scope
# law, inbound grammar, source discipline). Build registration:
# design/english-reader-registration.md. The reader TRANSCRIBES:
# it emits claims (fact-claims/2) and refusal records, and it
# recovers view structures from the renderer's own sentences.
# It has no write path to any verdict: fact_conflicts judges
# the claims it emits; recovered views are source_eligible:
# false and are never emitted as claims (dispatch law: a
# sentence matching a governed view template is a view sentence
# in every entry point, never claim-parsed).
#
# Grammar data is governed: relations are consumed from
# english-parameters.json (never duplicated); the reader's own
# sets (hedges, refused modals, pronouns, refusal classes,
# ambiguity lexicon, canonical re-rendering) live in
# english-reader-parameters.json.
# ================================================================

READER_PARAMS_FILE = STORE_DIR / "english-reader-parameters.json"
CORPUS_FILE = STORE_DIR / "fixtures" / "english-corpus-v1.json"
HELDOUT_FILE = STORE_DIR / "fixtures" / "english-heldout-v1.json"
RENDER_RECORD_FILE = RECORDS_DIR / "english-render-2026-12-04.json"

NODE_READER_PARAMS = "english-reader-parameters-v1"
NODE_CORPUS = "english-corpus-v1"
NODE_HELDOUT = "english-heldout-v1"
NODE_RENDER_RECORD = "english-render-2026-12-04"


def load_reader_parameters():
    return load_json(READER_PARAMS_FILE)


def relation_table(params=None):
    params = params or load_parameters()
    return params["relations"]["table"]


# ----------------------------------------------------------------
# Sentence splitting. Every non-whitespace character of a
# document is accounted for: terminated sentences, plus any
# unterminated residue as a fragment item (refused downstream).
# ----------------------------------------------------------------

_SENT_CLOSERS = '”"\')]'


def split_sentences(text):
    """Split into orthographic sentences with char spans, every
    character accounted for (sentences plus the whitespace
    between them cover the document; a trailing fragment with
    no terminator is still an item). A '.', '!' or '?' ends a
    sentence only when followed — after any closing quotes or
    brackets — by whitespace or end of text; a '.' between two
    digits (a decimal point, 0.541685) never terminates, and
    neither does a '.' inside a dotted name (mem_0.omni),
    being followed by a letter. (Gate-found: the naive
    first-terminator split fragmented the renderer's own trust
    and filing sentences at their decimals and file names, and
    the fragments misparsed as claims.) A '.' immediately
    before a digit but with no digit before it is NOT a
    decimal point — a decimal has an integer part — so it
    terminates, and the digit opens the next sentence
    (wave-1 F6: 'Eve is a cartographer.5 files remain.'
    fused the second clause into the first claim's value)."""
    items = []
    n = len(text)
    start = None
    i = 0
    while i < n:
        ch = text[i]
        if start is None:
            if ch.isspace():
                i += 1
                continue
            start = i
        if ch in ".!?":
            if ch == "." and 0 < i < n - 1 \
                    and text[i - 1].isdigit() \
                    and text[i + 1].isdigit():
                i += 1
                continue
            j = i + 1
            while j < n and text[j] in _SENT_CLOSERS:
                j += 1
            if j >= n or text[j].isspace():
                items.append((start, j, text[start:j]))
                start = None
                i = j
                continue
            if ch == "." and j == i + 1 and j < n \
                    and text[j].isdigit():
                # Not a decimal (no digit before the '.'):
                # the '.' ends this sentence; the digit
                # starts the next item.
                items.append((start, i + 1, text[start:i + 1]))
                start = None
                i = i + 1
                continue
        i += 1
    if start is not None:
        end = n
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            items.append((start, end, text[start:end]))
    return items


# ----------------------------------------------------------------
# The claims parser. All-or-nothing per sentence (brief section
# 1): a sentence maps completely or produces a refusal with a
# reason class. Refusal precedence is the registered order in
# english-reader-parameters.json.
# ----------------------------------------------------------------

def _refusal(cls):
    return {"outcome": "refusal", "class": cls}


def _tok(t):
    return t.strip(",;:")


def _stem(tok):
    return tok[:-2] if tok.endswith("'s") else tok


def _subject_class(subj, rparams):
    """The refusal class a subject forces, or None. Every
    shape consults this, so the checks here hold in every
    subject position — including a subject that becomes
    initial only after hedge deletion (wave-1 F1: the
    sentence-initial scan in parse_claim_sentence runs on the
    pre-hedge token stream, so a hedge adverb shielded a
    quantifier from it) and the governed existential set
    (wave-1 F2: 'there' was checked only in the copula-second
    special case, never here). Check order mirrors the
    registered refusal precedence: quantified-claim before
    the subject classes."""
    if not subj or not subj.strip():
        return "out-of-grammar"
    first = _stem(_tok(subj.split(" ")[0])).lower()
    if first in rparams["quantifiers_refused"]["markers"]:
        return "quantified-claim"
    pron = rparams["pronouns_refused"]
    if first in pron["existential"]["markers"]:
        return pron["existential"]["class"]
    if first in pron["first_person"]["markers"]:
        return "unparseable-subject"
    if first in pron["third_person"]["markers"]:
        return "pronoun-subject"
    return None


def _strip_subject(text, log):
    if text.startswith("The "):
        log.append("subject-article-stripped")
        return text[4:]
    if text.startswith("the "):
        log.append("subject-article-stripped")
        return text[4:]
    return text


def _normalize_np(text, log, what):
    """J5-style noun-phrase normalization, every step logged:
    blend 'and' -> '&', then strip one leading article."""
    toks = text.split(" ")
    if "and" in toks:
        toks = ["&" if t == "and" else t for t in toks]
        log.append(f"blend-and-to-ampersand: {what}")
    if toks and toks[0].lower() in ("a", "an", "the"):
        toks = toks[1:]
        log.append(f"article-stripped: {what}")
    return " ".join(toks)


def _normalize_attribute(text, log):
    key = "_".join(text.lower().split())
    if key != text:
        log.append(f"attribute-normalized: {text} -> {key}")
    return key


_RELATIVE_MARKERS = ("who", "whom", "whose", "which")


def _value_refusal(raw, value):
    """Guards on a governed value noun phrase, mirroring the
    subject-side guards in _subject_class (wave-1 F3/F4/F5).
    Returns a refusal dict or None:

    - empty after normalization (F4): an article-only NP is
      not a value; subjects were already guarded, values were
      not.
    - opening with 'not' (F3): the shape consumed its one
      governed negation as polarity; a second 'not' opening
      the value is double negation, which no governed shape
      admits (G1 already refuses the identical construction).
    - clause material (F5): a relative pronoun or a
      parenthesized aside inside the value is a second
      proposition — absorbing it fabricates, so the sentence
      refuses whole."""
    if not value:
        return _refusal("out-of-grammar")
    toks = value.split(" ")
    if toks[0].lower() == "not":
        return _refusal("out-of-grammar")
    if any(_tok(t).lower() in _RELATIVE_MARKERS for t in toks):
        return _refusal("out-of-grammar")
    if "(" in raw or ")" in raw:
        return _refusal("out-of-grammar")
    return None


def _find_copula(toks, rparams):
    """(index, negated) of the first copula phrase, or None."""
    copulas = rparams["grammar"]["copulas"]
    for i, t in enumerate(toks):
        if _tok(t) in copulas:
            neg = i + 1 < len(toks) and _tok(toks[i + 1]) == "not"
            return i, neg
    return None


def _shape_g2_of(text, rparams, log):
    m = re.match(r"^[Tt]he (.+?) (is|are|was|were)( not)? (.+)$",
                 text)
    if not m:
        return None
    segment = m.group(1)
    parts = segment.split(" of ")
    if len(parts) < 2:
        return None
    # The attribute/subject split is at the LONGEST governed
    # attribute (wave-1 F12): the candidate split points are
    # the segment's " of "s, and the winner is the last split
    # whose attribute side is non-empty and fits
    # attribute_max_tokens. 'The date of birth of Eve ...'
    # splits as attribute 'date of birth', subject 'Eve' —
    # never attribute 'date', subject 'birth of Eve' (the
    # first-"of" split this shape used before, which
    # mis-slotted every multi-token attribute the possessive
    # and gives shapes produce).
    max_attr = rparams["grammar"]["attribute_max_tokens"]
    chosen = None
    for k in range(1, len(parts)):
        n_attr = len(" of ".join(parts[:k]).split())
        if 1 <= n_attr <= max_attr:
            chosen = k
    if chosen is None:
        return None
    subject = _strip_subject(" of ".join(parts[chosen:]), log)
    cls = _subject_class(subject, rparams)
    if cls:
        return _refusal(cls)
    attribute = _normalize_attribute(" of ".join(parts[:chosen]),
                                     log)
    value = _normalize_np(m.group(4), log, "value")
    bad = _value_refusal(m.group(4), value)
    if bad:
        return bad
    return {"subject": subject,
            "attribute": attribute,
            "value": value,
            "polarity": -1 if m.group(3) else 1,
            "tense": "past" if m.group(2) in ("was", "were")
                     else "present"}


def _possessive_split(pre_toks):
    """Split pre-copula tokens at the LAST possessive token:
    (subject, attribute_tokens) or None."""
    poss = [i for i, t in enumerate(pre_toks) if t.endswith("'s")]
    if not poss:
        return None
    j = poss[-1]
    subject = " ".join(pre_toks[:j] + [_stem(pre_toks[j])])
    return subject, pre_toks[j + 1:]


def _shape_g1(text, rparams, log):
    m = re.match(r"^(.+?) (is|are|was|were)( not)? (a|an) (.+)$",
                 text)
    if not m:
        return None
    subject = _strip_subject(m.group(1), log)
    cls = _subject_class(subject, rparams)
    if cls:
        return _refusal(cls)
    value = _normalize_np(m.group(5), log, "value")
    bad = _value_refusal(m.group(5), value)
    if bad:
        return bad
    return {"subject": subject, "attribute": "kind",
            "value": value,
            "polarity": -1 if m.group(3) else 1,
            "tense": "past" if m.group(2) in ("was", "were")
                     else "present"}


def _shape_g2_possessive(text, rparams, log):
    toks = text.split(" ")
    found = _find_copula(toks, rparams)
    if not found:
        return None
    i, neg = found
    split = _possessive_split(toks[:i])
    if not split:
        return None
    subject, attr_toks = split
    if not 1 <= len(attr_toks) <= rparams["grammar"]["attribute_max_tokens"]:
        return None
    cls = _subject_class(subject, rparams)
    if cls:
        return _refusal(cls)
    value_toks = toks[i + 2:] if neg else toks[i + 1:]
    if not value_toks:
        return None
    attribute = _normalize_attribute(" ".join(attr_toks), log)
    raw_value = " ".join(value_toks)
    value = _normalize_np(raw_value, log, "value")
    bad = _value_refusal(raw_value, value)
    if bad:
        return bad
    return {"subject": subject,
            "attribute": attribute,
            "value": value,
            "polarity": -1 if neg else 1,
            "tense": "past" if toks[i] in ("was", "were")
                     else "present"}


def _shape_g6(text, rparams, log):
    m = re.match(r"^(.+?) contains (\d+) ([A-Za-z]+)$", text)
    if not m:
        return None
    noun = m.group(3)
    if not noun.endswith("s"):
        return None
    subject = _strip_subject(m.group(1), log)
    cls = _subject_class(subject, rparams)
    if cls:
        return _refusal(cls)
    return {"subject": subject,
            "attribute": noun[:-1].lower() + "_count",
            "value": m.group(2), "polarity": 1, "tense": "present"}


def _shape_g3(text, rparams, relations, log):
    toks = text.split(" ")
    entries = []
    for rel in relations:
        for tense_key, surf_key in (("present", "surface_present"),
                                    ("past", "surface_past")):
            entries.append((rel, tense_key, rel[surf_key]))
    entries.sort(key=lambda e: -len(e[2].split(" ")))
    for rel, tense_key, surface in entries:
        surf_toks = surface.split(" ")
        variants = [(surf_toks, 1)]
        if surf_toks[0] in ("is", "was"):
            variants.append((surf_toks[:1] + ["not"] + surf_toks[1:], -1))
        for variant, polarity in variants:
            n = len(variant)
            for i in range(len(toks) - n + 1):
                if toks[i:i + n] != variant:
                    continue
                subj_toks, obj_toks = toks[:i], toks[i + n:]
                if not subj_toks or not obj_toks:
                    continue
                subject = _strip_subject(" ".join(subj_toks), log)
                cls = _subject_class(subject, rparams)
                if cls:
                    return _refusal(cls)
                raw_value = " ".join(obj_toks)
                value = _normalize_np(raw_value, log, "object")
                bad = _value_refusal(raw_value, value)
                if bad:
                    return bad
                tense = tense_key
                if rel["surface_present"] == rel["surface_past"]:
                    tense = ("past" if surf_toks[0] in ("was", "were")
                             or surface == "lived in" else "present")
                return {"subject": subject,
                        "attribute": rel["slot_key"],
                        "value": value,
                        "polarity": polarity, "tense": tense}
    return None


def _shape_g5_gives(text, rparams, log):
    m = re.match(r"^(.+?) gives (.+?) as (.+)$", text)
    if not m:
        return None
    split = _possessive_split(m.group(2).split(" "))
    if not split:
        return None
    subject, attr_toks = split
    if not 1 <= len(attr_toks) <= rparams["grammar"]["attribute_max_tokens"]:
        return None
    cls = _subject_class(subject, rparams)
    if cls:
        return _refusal(cls)
    attribute = _normalize_attribute(" ".join(attr_toks), log)
    value = _normalize_np(m.group(3), log, "value")
    bad = _value_refusal(m.group(3), value)
    if bad:
        return bad
    return {"subject": subject,
            "attribute": attribute,
            "value": value,
            "polarity": 1, "tense": "present",
            "target": _normalize_np(m.group(1), log,
                                    "attribution target")}


def _parse_shapes(text, rparams, relations, log):
    """Shape dispatch. Registered precedence among shapes: the
    G1 indefinite-article form is tried before G2-possessive —
    a post-copula NP opening with a|an is a kind value, and the
    pre-copula possessive chain is its subject (Amendment 2 to
    the registration: 'Eve's mother is a cartographer' is G1
    over subject 'Eve's mother', never G2 over attribute
    'mother')."""
    for shape in (_shape_g2_of, _shape_g5_gives, _shape_g6,
                  _shape_g1, _shape_g2_possessive):
        r = shape(text, rparams, log)
        if r is not None:
            return r
    return _shape_g3(text, rparams, relations, log)


def parse_claim_sentence(sentence, rparams, relations):
    """One terminated sentence -> a claim dict (outcome 'claim')
    or a refusal dict (outcome 'refusal', with 'class')."""
    log = []
    if not sentence or sentence[-1] not in ".!?":
        return _refusal("out-of-grammar")
    terminator = sentence[-1]
    # The splitter consumes a terminator RUN ('...') as one
    # sentence end; strip the whole run, so residue dots never
    # reach a value (wave-1 F6: 'Eve is a cartographer...'
    # landed kind 'cartographer..').
    end = len(sentence)
    while end > 0 and sentence[end - 1] in ".!?":
        end -= 1
    text = sentence[:end].strip()
    target = None

    # 1. G5 attribution prefix: "In DOC, <sentence>."
    m = re.match(r"^In (.+), (.+)$", text)
    if m:
        target = _normalize_np(m.group(1), log, "attribution target")
        text = m.group(2)

    # 2. Question form.
    if terminator == "?":
        return _refusal("question-form")
    if terminator == "!":
        return _refusal("out-of-grammar")

    toks = text.split(" ")

    # 3. Contractions (possessive 's is structural, never fires).
    contr = rparams["contractions_refused"]
    for tok in toks:
        t = _tok(tok).lower()
        if t in contr["pronoun_forms"] or any(
                t.endswith(s) for s in contr["suffixes"]):
            return _refusal("unexpanded-contraction")

    # 4. Meta-claims.
    padded = " " + text.lower() + " "
    for pat in rparams["meta_claim_patterns"]["patterns"]:
        if f" {pat} " in padded:
            return _refusal("meta-claim")

    # 5. Multi-clause (parenthesized commas do not fire).
    if "," in re.sub(r"\([^)]*\)", "", text) or \
            ";" in re.sub(r"\([^)]*\)", "", text):
        return _refusal("multi-clause")

    # 6-7. Quantified and subject classes, sentence-initial.
    first = _stem(_tok(toks[0])).lower() if toks else ""
    if first in rparams["quantifiers_refused"]["markers"]:
        return _refusal("quantified-claim")
    pron = rparams["pronouns_refused"]
    if first == "there" and len(toks) > 1 and \
            _tok(toks[1]).lower() in rparams["grammar"]["copulas"]:
        return _refusal("unparseable-subject")
    if first in pron["first_person"]["markers"]:
        return _refusal("unparseable-subject")
    if first in pron["third_person"]["markers"]:
        return _refusal("pronoun-subject")

    # 8. Unlisted modals.
    for tok in toks:
        if _tok(tok).lower() in rparams["modals_refused"]["markers"]:
            return _refusal("unlisted-modal")

    # 9. Hedges: recognized, downgraded, never upgraded. A
    # hedged sentence that fails to parse without its hedge
    # refuses with the underlying failure class.
    hedged = False
    if "is said to" in padded:
        return _refusal("out-of-grammar")
    for i in range(len(toks) - 1):
        if _tok(toks[i]).lower() in \
                rparams["hedges"]["modal_copula_markers"] and \
                _tok(toks[i + 1]).lower() == "be":
            toks[i:i + 2] = ["is"]
            hedged = True
            log.append("hedge: modal copula (may/might/could be)")
            break
    for i, tok in enumerate(toks):
        if _tok(tok).lower() in rparams["hedges"]["adverb_markers"]:
            del toks[i]
            hedged = True
            log.append("hedge: adverb marker removed for shape parse")
            break
    text = " ".join(toks)

    # 10. Shapes.
    r = _parse_shapes(text, rparams, relations, log)
    if r is None:
        return _refusal("out-of-grammar")
    if r.get("outcome") == "refusal":
        return r
    if "target" in r:  # the gives-form carries its own target
        if target is not None:
            return _refusal("out-of-grammar")  # nested attribution
        target = r.pop("target")
    claim = {"outcome": "claim",
             "subject": r["subject"], "attribute": r["attribute"],
             "value": r["value"],
             "kind": "index_attribution" if target is not None
                     else "assertion",
             "polarity": r["polarity"],
             "modality": "hedged" if hedged else "asserted",
             "tense": r["tense"],
             "judgment_log": log}
    if target is not None:
        claim["target"] = target
    lex = rparams["ambiguity_lexicon"]["entries"]
    if claim["value"] in lex:
        claim["ambiguity"] = {
            "value": claim["value"],
            "categories": lex[claim["value"]],
            "note": "surface ambiguity at the filing surface; "
                    "recorded, never resolved (brief section 5 "
                    "ex. 19)"}
    return claim


# ----------------------------------------------------------------
# View recovery — the renderer's sentences parsed back to the
# structures they render. Template inversion over the governed
# templates of english-parameters.json. Recovered structures
# are views of views: source_eligible false, never claims.
# ----------------------------------------------------------------

_NUM = r"-?\d+(?:\.\d+)?"


def _clause_regex(measurement):
    if measurement:
        head = (r"“(?P<value>[^”]*)” — measured by the checking "
                r"run \((?P<source>.+?): ")
    else:
        head = r"“(?P<value>[^”]*)” — stated by (?P<source>.+?) \("
    return re.compile(
        "^" + head +
        r"“(?P<quote_anchor>[^”]*?)(?P<ellipsis>…?)”\)"
        r"(?P<count_clause> \(\d+ claims in total\))?")


def _recover_clause_chain(clauses_text):
    """Consume the '; '-joined clause string left to right.
    Returns (clause_fills_list, ok)."""
    out = []
    rest = clauses_text
    while rest:
        matched = None
        for measurement in (False, True):
            m = _clause_regex(measurement).match(rest)
            if m:
                matched = (measurement, m)
                break
        if not matched:
            return out, False
        measurement, m = matched
        cc = m.group("count_clause") or ""
        fills = {
            "value": {"raw": m.group("value"),
                      "rendered": m.group("value"),
                      "kind": "recorded"},
            "source": {"raw": m.group("source"),
                       "rendered": m.group("source"),
                       "kind": "recorded"},
            "quote_anchor": {"raw": None,
                             "rendered": m.group("quote_anchor"),
                             "kind": "quote_anchor"},
            "ellipsis": {"raw": bool(m.group("ellipsis")),
                         "rendered": m.group("ellipsis"),
                         "kind": "template"},
            "count_clause": {
                "raw": int(re.search(r"\((\d+) claims", cc).group(1))
                       if cc else 1,
                "rendered": cc, "kind": "template"},
            "_clause_kind": "measurement" if measurement
                            else "assertion",
        }
        out.append(fills)
        rest = rest[m.end():]
        if rest.startswith("; "):
            rest = rest[2:]
        elif rest:
            return out, False
    return out, True


def _f_rec(rendered):
    return {"raw": rendered, "rendered": rendered, "kind": "recorded"}


def recover_sentence(text, params=None):
    """Parse one rendered sentence back to its structure, or
    None if it matches no governed view template. The returned
    structure mirrors the render record's sentence entries
    (view, kind, identity, fills) with raw values recovered
    from the text alone where the text carries them."""
    params = params or load_parameters()
    t = params["rendering"]["templates"]

    m = re.match(r"^The sources agree on the (?P<attribute>.+?) of "
                 r"(?P<subject>.+?): “(?P<value>[^”]*)” — stated by "
                 r"(?P<source>.+?) \(“(?P<quote_anchor>[^”]*?)"
                 r"(?P<ellipsis>…?)”\)\.$", text)
    if m:
        return {"view": "verdict", "kind": "agreed_slot",
                "slot": {"subject": m.group("subject"),
                         "attribute": display_attr_key(m.group("attribute"))},
                "fills": {
                    "subject": _f_rec(m.group("subject")),
                    "attribute": {"raw": display_attr_key(m.group("attribute")),
                                  "rendered": m.group("attribute"),
                                  "kind": "display"},
                    "value": _f_rec(m.group("value")),
                    "source": _f_rec(m.group("source")),
                    "quote_anchor": {"raw": None,
                                     "rendered": m.group("quote_anchor"),
                                     "kind": "quote_anchor"},
                    "ellipsis": {"raw": bool(m.group("ellipsis")),
                                 "rendered": m.group("ellipsis"),
                                 "kind": "template"}}}

    m = re.match(r"^The sources disagree about the (?P<attribute>.+?) "
                 r"of (?P<subject>.+?): (?P<clauses>.+)\. The slot is "
                 r"unresolved \(trit 0\)\.$", text)
    if m:
        clause_fills, ok = _recover_clause_chain(m.group("clauses"))
        if not ok:
            return None
        kind = ("claim_vs_measurement" if any(
            c["_clause_kind"] == "measurement" for c in clause_fills)
            else "value_fork")
        return {"view": "verdict", "kind": f"contested_slot:{kind}",
                "slot": {"subject": m.group("subject"),
                         "attribute": display_attr_key(m.group("attribute"))},
                "fills": {
                    "subject": _f_rec(m.group("subject")),
                    "attribute": {"raw": display_attr_key(m.group("attribute")),
                                  "rendered": m.group("attribute"),
                                  "kind": "display"},
                    "clauses": {"raw": None,
                                "rendered": m.group("clauses"),
                                "kind": "template"}},
                "clause_fills": clause_fills}

    for state, tail in (("verified",
                         r" — the attribution checks out\.$"),
                        ("misattribution",
                         r" — the attribution does not check out "
                         r"\(index_misattribution\)\.$")):
        m = re.match(
            r"^Attribution check: (?P<index>.+?) attributes "
            r"“(?P<attributed_value>[^”]*)” to (?P<about1>.+?) for "
            r"the (?P<attribute>.+?) of (?P<subject>.+?); "
            r"(?P<joiner>but )?(?P<about2>.+?) states "
            r"“(?P<document_values>[^”]*)”" + tail, text)
        if m and m.group("about1") == m.group("about2") and \
                (state == "misattribution") == bool(m.group("joiner")):
            return {"view": "verdict", "kind": f"attribution:{state}",
                    "slot": {"subject": m.group("subject"),
                             "attribute": display_attr_key(m.group("attribute"))},
                    "fills": {
                        "index": _f_rec(m.group("index")),
                        "attributed_value": _f_rec(m.group("attributed_value")),
                        "about_document": _f_rec(m.group("about1")),
                        "attribute": {"raw": display_attr_key(m.group("attribute")),
                                      "rendered": m.group("attribute"),
                                      "kind": "display"},
                        "subject": _f_rec(m.group("subject")),
                        "document_values": {
                            "raw": m.group("document_values").split(" / "),
                            "rendered": m.group("document_values"),
                            "kind": "display"}}}

    m = re.match(
        r"^(?P<source>.+?): trust state (?P<x>" + _NUM +
        r") against a baseline of (?P<baseline>" + _NUM +
        r") \(trit (?P<trit>[+-]?\d)\); (?P<damages>\d+) damage "
        r"(?P<damage_word>events?) and (?P<repairs>\d+) "
        r"(?P<repair_word>repairs?) on its ledger; repair "
        r"impedance Ω is (?P<omega>" + _NUM +
        r")(?P<scar_clause> — scarred: damage has raised the cost "
        r"of repair| — unscarred)\.$", text)
    if m:
        return {"view": "trust", "kind": "trust_ledger",
                "source": m.group("source"),
                "fills": {
                    "source": _f_rec(m.group("source")),
                    "x": {"raw": None, "rendered": m.group("x"),
                          "kind": "number"},
                    "baseline": {"raw": None,
                                 "rendered": m.group("baseline"),
                                 "kind": "number"},
                    "trit": {"raw": int(m.group("trit")),
                             "rendered": m.group("trit"),
                             "kind": "trit"},
                    "damages": _f_rec(m.group("damages")),
                    "damage_word": {"raw": int(m.group("damages")),
                                    "rendered": m.group("damage_word"),
                                    "kind": "template"},
                    "repairs": _f_rec(m.group("repairs")),
                    "repair_word": {"raw": int(m.group("repairs")),
                                    "rendered": m.group("repair_word"),
                                    "kind": "template"},
                    "omega": {"raw": None, "rendered": m.group("omega"),
                              "kind": "number"},
                    "scar_clause": {"raw": None,
                                    "rendered": m.group("scar_clause"),
                                    "kind": "template"}}}

    m = re.match(
        r"^Advisory leaning — not a verdict: on the trust "
        r"evidence, Mind leans toward “(?P<favored_value>[^”]*)” "
        r"for the (?P<attribute>.+?) of (?P<subject>.+?)"
        r"(?P<kind_clause> \(the index-attribution item: "
        r"(?P<kc_index>.+?) against (?P<kc_about>.+?)\))?\. The "
        r"trust balance is (?P<favored_balance>" + _NUM +
        r") against (?P<other_balance>" + _NUM +
        r") \(margin (?P<margin>" + _NUM +
        r"); dead zone (?P<dead_zone>" + _NUM +
        r")\)\. The slot itself remains contested and "
        r"unresolved; this leaning changes no verdict\.$", text)
    if m:
        fills = {
            "subject": _f_rec(m.group("subject")),
            "attribute": {"raw": display_attr_key(m.group("attribute")),
                          "rendered": m.group("attribute"),
                          "kind": "display"},
            "favored_value": _f_rec(m.group("favored_value")),
            "favored_balance": {"raw": None,
                                "rendered": m.group("favored_balance"),
                                "kind": "number"},
            "other_balance": {"raw": None,
                              "rendered": m.group("other_balance"),
                              "kind": "number"},
            "margin": {"raw": None, "rendered": m.group("margin"),
                       "kind": "number"},
            "dead_zone": {"raw": None,
                          "rendered": m.group("dead_zone"),
                          "kind": "number"},
            "kind_clause": {"raw": None,
                            "rendered": m.group("kind_clause") or "",
                            "kind": "template"},
        }
        out = {"view": "trust", "kind": "advisory_leaning",
               "slot": {"subject": m.group("subject"),
                        "attribute": display_attr_key(m.group("attribute"))},
               "fills": fills}
        if m.group("kind_clause"):
            out["kind_clause_fills"] = {
                "index": _f_rec(m.group("kc_index")),
                "about_document": _f_rec(m.group("kc_about"))}
        else:
            out["kind_clause_fills"] = None
        return out

    m = re.match(
        r"^Advisory check — not a verdict: the trust evidence "
        r"does not lean on the (?P<attribute>.+?) of "
        r"(?P<subject>.+?); the margin (?P<margin>" + _NUM +
        r") is at or below the dead zone (?P<dead_zone>" + _NUM +
        r")\. The slot remains contested and unresolved\.$", text)
    if m:
        return {"view": "trust", "kind": "advisory_no_lean",
                "slot": {"subject": m.group("subject"),
                         "attribute": display_attr_key(m.group("attribute"))},
                "fills": {
                    "subject": _f_rec(m.group("subject")),
                    "attribute": {"raw": display_attr_key(m.group("attribute")),
                                  "rendered": m.group("attribute"),
                                  "kind": "display"},
                    "margin": {"raw": None,
                               "rendered": m.group("margin"),
                               "kind": "number"},
                    "dead_zone": {"raw": None,
                                  "rendered": m.group("dead_zone"),
                                  "kind": "number"}}}

    m = re.match(
        r"^(?P<member>.+?) files under (?P<subtree_names>.+?): it "
        r"carries (?P<carries>.+?); rewriting it against "
        r"(?P<that_those>that|those) shared (?P<part_word>parts?) "
        r"saves (?P<saving>\d+) tokens, which is (?P<nats>" +
        _NUM + r") nats at the store's encoding of 16 bits per "
        r"token\.$", text)
    if m:
        carry_fills = []
        rest = m.group("carries")
        ok = True
        while rest:
            cm = re.match(r"^(?P<name>[^,]+?) \((?P<block>\d+) "
                          r"tokens\)(, |$)", rest)
            if not cm:
                ok = False
                break
            carry_fills.append({
                "name": _f_rec(cm.group("name")),
                "block": _f_rec(cm.group("block"))})
            rest = rest[cm.end():]
        if not ok:
            return None
        names = m.group("subtree_names").split(", ")
        return {"view": "filing", "kind": "program_membership",
                "member": m.group("member"),
                "fills": {
                    "member": _f_rec(m.group("member")),
                    "subtree_names": {"raw": names,
                                      "rendered": m.group("subtree_names"),
                                      "kind": "display"},
                    "carry_clauses": {"raw": None,
                                      "rendered": m.group("carries"),
                                      "kind": "template"},
                    "that_those": {"raw": len(names),
                                   "rendered": m.group("that_those"),
                                   "kind": "template"},
                    "part_word": {"raw": len(names),
                                  "rendered": m.group("part_word"),
                                  "kind": "template"},
                    "saving": _f_rec(m.group("saving")),
                    "nats": {"raw": {"tokens": int(m.group("saving")),
                                     "bits_per_token": 16},
                             "rendered": m.group("nats"),
                             "kind": "derived"}},
                "carry_fills": carry_fills}

    m = re.match(
        r"^(?P<member>.+?) is an instance of (?P<family1>.+?)\. "
        r"The (?P<family2>.+?) family's measured compression "
        r"gain is (?P<total_nats>" + _NUM +
        r") nats across its (?P<count>\d+) instances \(distill "
        r"verdict: ADOPT\)\.$", text)
    if m and m.group("family1") == m.group("family2"):
        return {"view": "filing", "kind": "memory_membership",
                "member": m.group("member"),
                "fills": {
                    "member": _f_rec(m.group("member")),
                    "family": _f_rec(m.group("family1")),
                    "total_nats": {"raw": None,
                                   "rendered": m.group("total_nats"),
                                   "kind": "number"},
                    "count": _f_rec(m.group("count"))}}
    return None


def display_attr_key(display):
    """Display form -> slot key (the renderer's display rule,
    inverted): spaces render underscores."""
    return display.replace(" ", "_")


def _fill_consistency(fill, recovered_rendered, params, where):
    """Per-kind raw-consistency of one recovered fill against
    the render record's recorded fill. Returns mismatch strings."""
    out = []
    raw, kind = fill["raw"], fill["kind"]
    if recovered_rendered != fill["rendered"]:
        out.append(f"{where}: recovered {recovered_rendered!r} "
                   f"!= rendered {fill['rendered']!r}")
        return out
    if kind == "recorded":
        if recovered_rendered != str(raw):
            out.append(f"{where}: recorded fill raw {raw!r} "
                       f"!= recovered {recovered_rendered!r}")
    elif kind == "display":
        if isinstance(raw, list):
            parts = (recovered_rendered.split(", ")
                     if ", " in recovered_rendered
                     else recovered_rendered.split(" / "))
            if sorted(parts) != sorted(str(e) for e in raw):
                out.append(f"{where}: display list mismatch")
        elif recovered_rendered != str(raw).replace("_", " "):
            out.append(f"{where}: display of {raw!r} mismatch")
    elif kind == "number":
        if fmt_num(raw, params) != recovered_rendered:
            out.append(f"{where}: number {raw!r} formats to "
                       f"{fmt_num(raw, params)!r}, recovered "
                       f"{recovered_rendered!r}")
    elif kind == "trit":
        parsed = int(recovered_rendered)
        if parsed != raw:
            out.append(f"{where}: trit {raw!r} != {parsed}")
    elif kind == "quote_anchor":
        if recovered_rendered not in raw:
            out.append(f"{where}: anchor not a substring of raw")
    elif kind == "derived":
        expect = fmt_num(raw["tokens"] * raw["bits_per_token"]
                         * math.log(2), params)
        if expect != recovered_rendered:
            out.append(f"{where}: derived nats {expect!r} != "
                       f"{recovered_rendered!r}")
    elif kind == "template":
        pass  # fixed text; checked by the rendered comparison
    else:
        out.append(f"{where}: unknown fill kind {kind!r}")
    return out


def check_recovery(entry, recovered, params):
    """Equivalence of a recovered structure against its render
    record entry, under the registration's declared equivalence.
    Returns mismatch strings; [] == exact."""
    out = []
    sid = entry["id"]
    if recovered is None:
        return [f"{sid}: no view template matched"]
    if recovered["view"] != entry["view"]:
        out.append(f"{sid}: view {recovered['view']} != {entry['view']}")
    if recovered["kind"] != entry["kind"]:
        out.append(f"{sid}: kind {recovered['kind']} != {entry['kind']}")
    for key in ("slot", "source", "member"):
        if key in entry and recovered.get(key) != entry[key]:
            out.append(f"{sid}: identity {key} {recovered.get(key)} "
                       f"!= {entry[key]}")

    def walk(rec_fills, entry_fills, where):
        for name, e_fill in entry_fills.items():
            if name not in rec_fills:
                out.append(f"{where}: fill {name} not recovered")
                continue
            r_fill = rec_fills[name]
            out.extend(_fill_consistency(
                e_fill, r_fill["rendered"], params, f"{where}:{name}"))
            if e_fill["kind"] == "template" and \
                    isinstance(e_fill.get("raw"), int):
                # count clauses and plurality words carry their raw
                if name == "count_clause":
                    cc = r_fill["rendered"]
                    n = (int(re.search(r"\((\d+) claims", cc).group(1))
                         if cc else 1)
                    if n != e_fill["raw"]:
                        out.append(f"{where}:count_clause raw "
                                   f"{e_fill['raw']} != {n}")
                elif name in ("damage_word", "repair_word",
                              "that_those", "part_word"):
                    pair = {"damage_word": ("event", "events"),
                            "repair_word": ("repair", "repairs"),
                            "that_those": ("that", "those"),
                            "part_word": ("part", "parts")}[name]
                    expect = pair[0] if e_fill["raw"] == 1 else pair[1]
                    if r_fill["rendered"] != expect:
                        out.append(f"{where}:{name} raw "
                                   f"{e_fill['raw']} expects "
                                   f"{expect!r}, recovered "
                                   f"{r_fill['rendered']!r}")

    walk(recovered["fills"], entry["fills"], sid)
    if "clause_fills" in entry:
        rec_clauses = recovered.get("clause_fills", [])
        if len(rec_clauses) != len(entry["clause_fills"]):
            out.append(f"{sid}: clause count {len(rec_clauses)} "
                       f"!= {len(entry['clause_fills'])}")
        for i, (rc, ec) in enumerate(zip(rec_clauses,
                                         entry["clause_fills"])):
            walk(rc, ec, f"{sid}:clause{i}")
            rec_kind = ("clause_measurement" if rc["_clause_kind"]
                        == "measurement" else "clause_assertion")
            # the record's clause template choice is visible in
            # its trace via the anchor claim kind; both clause
            # templates were tried, and a kind swap would change
            # the recovered clause text's fixed words, which the
            # rendered comparison above already pins.
            _ = rec_kind
    if "carry_fills" in entry:
        rec_carry = recovered.get("carry_fills", [])
        if len(rec_carry) != len(entry["carry_fills"]):
            out.append(f"{sid}: carry count mismatch")
        for i, (rc, ec) in enumerate(zip(rec_carry,
                                         entry["carry_fills"])):
            walk(rc, ec, f"{sid}:carry{i}")
    if "kind_clause_fills" in entry:
        rec_kc = recovered.get("kind_clause_fills")
        ent_kc = entry["kind_clause_fills"]
        if (rec_kc is None) != (ent_kc is None):
            out.append(f"{sid}: kind_clause presence mismatch")
        elif rec_kc is not None:
            walk(rec_kc, ent_kc, f"{sid}:kind_clause")
    return out


def build_recover(date, render_record=None, params=None):
    """Pure: render record -> recover record payload."""
    params = params or load_parameters()
    render_record = render_record or load_json(RENDER_RECORD_FILE)
    sentences = []
    counts = {"sentences": 0, "exact": 0}
    for view in ("verdict", "trust", "filing"):
        for entry in render_record["views"][view]["sentences"]:
            recovered = recover_sentence(entry["text"], params)
            mismatches = check_recovery(entry, recovered, params)
            counts["sentences"] += 1
            counts["exact"] += 0 if mismatches else 1
            sentences.append({
                "id": entry["id"], "view": entry["view"],
                "kind": entry["kind"],
                "exact": not mismatches,
                "mismatches": mismatches,
                "recovered": recovered,
                "identity_note": "leaning_id and sentence id are "
                                 "record bookkeeping, not carried "
                                 "by the sentence text; identity "
                                 "is compared on view, kind, and "
                                 "slot/source/member."})
    return {
        "format": "omni-mind-english-recover/1",
        "run_id": f"english-recover-{date}",
        "date": date,
        "tool": "store/english.py",
        "parameters": NODE_READER_PARAMS,
        "source_eligible": False,
        "source_note": "Recovered view structures are views of "
                       "the renderer's views. They are never "
                       "claims and never enter fact_conflicts "
                       "(brief section 1; reader registration, "
                       "dispatch law).",
        "input": record_ref(RENDER_RECORD_FILE),
        "counts": counts,
        "all_exact": counts["exact"] == counts["sentences"],
        "sentences": sentences,
    }


def _past_copula(head):
    """The canonical past copula for a noun-phrase head:
    'were' for a plural head, 'was' otherwise. Plurality is
    the grammar's own signal — the G6 rule treats a noun
    ending in 's' as plural — applied to the head token.
    The claim tuple records tense only (the parser accepts
    was/were for every subject), so this is surface polish
    on the canonical form, never a tuple distinction."""
    return "were" if head.endswith("s") else "was"


def _past_form(template, head):
    """The past-tense form of a governed present-tense
    copula template: the governed past copula (grammar
    past_copulas) substituted at the template's copula
    position, agreeing with the noun-phrase head."""
    return template.replace(
        " is ", " " + _past_copula(head) + " ", 1)


def render_claim(claim, rparams, relations):
    """The canonical re-rendering of a parsed claim (reader
    parameters, canonical_rendering templates): the surface a
    claim's structure renders back to, for the held-out
    meaning-preservation leg. Equivalence is on claim tuples
    after re-parsing, not on surface identity with the original
    sentence. Past-tense G1/G2 claims render in the past: the
    governed present template with the governed past copula
    substituted (wave-1 F13 — the present-only templates
    silently re-rendered every past claim as present).
    Hedged G3/G5/G6, denied verb-led G3, and hedged past-tense
    G1/G2 (the governed hedge surface 'may be' has no past
    form) have no canonical form in v1 (declared limitation;
    no registered claim needs one) and raise ValueError."""
    t = rparams["canonical_rendering"]["templates"]
    inner = dict(claim)
    target = inner.pop("target", None)
    if target is not None:
        s = render_claim(inner, rparams, relations)
        if s.startswith("The "):
            s = "the " + s[4:]
        return t["g5"].format(target_surface="the " + target,
                              inner=s)
    subject, attribute, value = (claim["subject"],
                                 claim["attribute"],
                                 claim["value"])
    pol, mod = claim["polarity"], claim["modality"]
    past = claim["tense"] == "past"
    if attribute == "kind":
        article = "an" if value[:1].lower() in "aeiou" else "a"
        if past:
            if mod == "hedged":
                raise ValueError("no canonical G1 hedged past "
                                 "form")
            key = "g1_denied" if pol < 1 else "g1_asserted"
            head = subject.split(" ")[-1] if subject else ""
            return _past_form(t[key], head).format(
                subject=subject, article=article, value=value)
        key = ("g1_hedged" if mod == "hedged"
               else "g1_denied" if pol < 1 else "g1_asserted")
        return t[key].format(subject=subject, article=article,
                             value=value)
    if attribute.endswith("_count"):
        if pol < 1 or mod == "hedged":
            raise ValueError("no canonical G6 denied/hedged form")
        return t["g6"].format(
            subject=subject, number=value,
            plural=attribute[:-len("_count")] + "s")
    rel = next((r for r in relations
                if r["slot_key"] == attribute), None)
    if rel is not None:
        surface = (rel["surface_past"] if claim["tense"] == "past"
                   else rel["surface_present"])
        if mod == "hedged":
            raise ValueError("no canonical G3 hedged form")
        if pol < 1:
            toks = surface.split(" ")
            if toks[0] not in ("is", "was"):
                raise ValueError("no canonical verb-led G3 "
                                 "denied form (do-support is out "
                                 "of grammar)")
            return t["g3_denied_copula_led"].format(
                subject=subject, first_word=toks[0],
                rest=" ".join(toks[1:]), object=value)
        return t["g3"].format(subject=subject, surface=surface,
                              object=value)
    attribute_display = attribute.replace("_", " ")
    if past:
        if mod == "hedged":
            raise ValueError("no canonical G2 hedged past form")
        key = "g2_denied" if pol < 1 else "g2_asserted"
        head = attribute_display.split(" ")[0]
        return _past_form(t[key], head).format(
            subject=subject,
            attribute_display=attribute_display,
            value=value)
    key = ("g2_hedged" if mod == "hedged"
           else "g2_denied" if pol < 1 else "g2_asserted")
    return t[key].format(
        subject=subject,
        attribute_display=attribute_display,
        value=value)


# ----------------------------------------------------------------
# Ingestion: documents -> claims fixture + ingest record.
# ----------------------------------------------------------------

def reader_documents():
    corpus = load_json(CORPUS_FILE)
    docs = [{"id": corpus["document"]["id"],
             "text": "\n".join(i["sentence"] for i in corpus["items"])}]
    held = load_json(HELDOUT_FILE)
    for d in held["documents"]:
        docs.append({"id": d["id"],
                     "text": "\n".join(i["sentence"]
                                       for i in d["items"])})
    return docs


def parse_document(text, doc_id, rparams, relations, params):
    """(claims, refusals, views) for one document. Claims and
    refusals carry their verbatim quote and char span."""
    claims, refusals, views = [], [], []
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and \
                obj.get("format") == "omni-mind-english-render/1":
            # A rendering is never a source for the claims it
            # renders (brief section 1): refused wholesale.
            return [], [{"source": doc_id, "quote": text,
                         "span": [0, len(text)],
                         "class": "rendering-not-a-source"}], []
    items = split_sentences(text)
    i = 0
    while i < len(items):
        start, end, sent = items[i]
        span = [start, end]
        recovered = recover_sentence(sent, params)
        if recovered is None:
            # View units are render-record sentences; some span
            # two or three orthographic sentences (filing_memory
            # two; advisory leanings three). The longest view
            # match wins (dispatch law).
            for k in (3, 2):
                if i + k - 1 < len(items):
                    joined = text[start:items[i + k - 1][1]]
                    recovered = recover_sentence(joined, params)
                    if recovered is not None:
                        sent = joined
                        span = [start, items[i + k - 1][1]]
                        i += k - 1
                        break
        i += 1
        if recovered is not None:
            views.append({"source": doc_id, "quote": sent,
                          "span": span, "recovered": recovered})
            continue
        r = parse_claim_sentence(sent, rparams, relations)
        if r["outcome"] == "claim":
            claim = {"subject": r["subject"],
                     "attribute": r["attribute"],
                     "value": r["value"], "source": doc_id,
                     "kind": r["kind"], "polarity": r["polarity"],
                     "modality": r["modality"], "tense": r["tense"],
                     "quote": sent, "span": span,
                     "judgment_log": r["judgment_log"]}
            if "target" in r:
                claim["target"] = r["target"]
            if "ambiguity" in r:
                claim["ambiguity"] = r["ambiguity"]
            claims.append(claim)
        else:
            refusals.append({"source": doc_id, "quote": sent,
                             "span": span, "class": r["class"]})
    return claims, refusals, views


def proposition_bookkeeping(claims):
    """Brief section 2.3 semantics at the transcription layer:
    per proposition (subject, attribute, value), the assertion /
    denial / hedge counts and the standing they imply. This is
    the reader's own summary of what it transcribed — labeled
    as such in the ingest record; it is not a verdict, and
    fact_conflicts remains the judge of slots."""
    props = {}
    for c in claims:
        if c["kind"] != "assertion":
            continue
        key = (c["subject"], c["attribute"], c["value"])
        p = props.setdefault(key, {"assertions": 0, "denials": 0,
                                   "hedges": 0})
        if c["modality"] == "hedged":
            p["hedges"] += 1
        elif c["polarity"] == 1:
            p["assertions"] += 1
        else:
            p["denials"] += 1
    out = []
    for (s, a, v), p in sorted(props.items()):
        if p["assertions"] and p["denials"]:
            standing, fork = 0, True
        elif p["denials"]:
            standing, fork = -1, False
        elif p["assertions"]:
            standing, fork = 1, False
        else:
            standing, fork = 0, False
        out.append({"subject": s, "attribute": a, "value": v,
                    **p, "standing_trit": standing,
                    "negation_fork": fork,
                    "hedged_only": bool(p["hedges"]
                                        and not p["assertions"]
                                        and not p["denials"])})
    return out


def build_ingest(date, documents=None, rparams=None, params=None):
    """Pure: documents -> (claims fixture payload, ingest
    record payload). No writes."""
    rparams = rparams or load_reader_parameters()
    params = params or load_parameters()
    relations = relation_table(params)
    documents = documents if documents is not None \
        else reader_documents()
    all_claims, all_refusals, all_views = [], [], []
    doc_summaries = []
    n = 0
    for doc in documents:
        claims, refusals, views = parse_document(
            doc["text"], doc["id"], rparams, relations, params)
        for c in claims:
            n += 1
            c2 = {"id": f"r{n:03d}"}
            c2.update(c)
            all_claims.append(c2)
        all_refusals.extend(refusals)
        all_views.extend(views)
        doc_summaries.append({
            "id": doc["id"],
            "text_sha256": sha256(doc["text"].encode()),
            "sentences": len(split_sentences(doc["text"])),
            "claims": len(claims), "refusals": len(refusals),
            "view_sentences": len(views)})
    claims_fixture = {
        "format": "omni-mind-fact-claims/2",
        "id": f"english-reader-claims-{date}",
        "date": date,
        "tool": "store/english.py",
        "parameters": NODE_READER_PARAMS,
        "relations_parameters": NODE_PARAMS,
        "source_documents": [d["id"] for d in documents],
        "claims": all_claims,
    }
    ingest = {
        "format": "omni-mind-english-ingest/1",
        "run_id": f"english-ingest-{date}",
        "date": date,
        "tool": "store/english.py",
        "parameters": NODE_READER_PARAMS,
        "relations_parameters": NODE_PARAMS,
        "claims_fixture": f"english-reader-claims-{date}",
        "claims_fixture_format": "omni-mind-fact-claims/2",
        "note": "Transcription, not judgment (brief section 1): "
                "this record carries claims, refusals, and the "
                "section 2.3 proposition bookkeeping of the "
                "transcription layer. It contains no slot "
                "verdicts; fact_conflicts judges the emitted "
                "claims.",
        "documents": doc_summaries,
        "refusals": all_refusals,
        "view_sentences": [
            {"source": v["source"], "span": v["span"],
             "view": v["recovered"]["view"],
             "kind": v["recovered"]["kind"]}
            for v in all_views],
        "propositions": proposition_bookkeeping(all_claims),
        "coverage": {
            "sentences": sum(d["sentences"]
                             for d in doc_summaries),
            "claims": len(all_claims),
            "refusals": len(all_refusals),
            "view_sentences": len(all_views),
            "refusals_by_class": {
                cls: sum(1 for r in all_refusals
                         if r["class"] == cls)
                for cls in sorted({r["class"]
                                   for r in all_refusals})}},
    }
    return claims_fixture, ingest


# ----------------------------------------------------------------
# DAG registration for the reader's artifacts (mirrors
# register_render / adjudicate.register_run).
# ----------------------------------------------------------------

def _dag_add(nodes_out, node, artifact_bytes):
    """Collect a node for the locked merge (BL-34 F-3): the
    sha is computed locally; presence/absence is decided by
    provenance.append_artifacts under dag_lock, whose return
    value is the register function's return value."""
    node["sha256"] = sha256(artifact_bytes)
    nodes_out.append(node)


def _rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


def _reader_params_node(date):
    return {"id": NODE_READER_PARAMS,
            "kind": "english-reader-parameters",
            "artifact": {"file": _rel(READER_PARAMS_FILE)},
            "parents": [NODE_PARAMS],
            "produced_by": {"date": date,
                            "run": "english-reader-increment",
                            "tool": "store/english.py"},
            "note": "Governed parameters for the English "
                    "reader: hedge markers, refused modals, "
                    "quantifier/pronoun/contraction sets, "
                    "refusal classes with precedence, the "
                    "ambiguity lexicon, canonical re-rendering "
                    "templates. Relations are consumed from "
                    "english-parameters-v1, never duplicated."}


def register_ingest(claims_fixture, claims_path, ingest,
                    ingest_path, dag_path=DAG_FILE):
    # LOCKED MERGE (BL-34 F-3), as in register_render.
    nodes_out = []
    date = ingest["date"]
    _dag_add(nodes_out, _reader_params_node(date),
             READER_PARAMS_FILE.read_bytes())
    _dag_add(nodes_out,
             {"id": NODE_CORPUS, "kind": "english-corpus-fixture",
              "artifact": {"file": _rel(CORPUS_FILE)},
              "parents": [NODE_READER_PARAMS],
              "produced_by": {"date": date,
                              "run": "english-reader-increment",
                              "tool": "store/english.py"},
              "note": "The brief section 5 appendix as a "
                      "fixture (omni-mind-english-corpus/1): "
                      "20 frozen examples, transcribed verbatim "
                      "from design/english-skill-brief.md."},
             CORPUS_FILE.read_bytes())
    _dag_add(nodes_out,
             {"id": NODE_HELDOUT, "kind": "english-heldout-fixture",
              "artifact": {"file": _rel(HELDOUT_FILE)},
              "parents": [NODE_READER_PARAMS],
              "produced_by": {"date": date,
                              "run": "english-reader-increment",
                              "tool": "store/english.py"},
              "note": "Held-out corpus (omni-mind-english-"
                      "heldout/1), frozen in the reader "
                      "pre-registration commit before the "
                      "parser ran: 10 sentences verbatim from "
                      "the Eve companion review + 12 in-scope "
                      "Eve-content sentences, with expected "
                      "mappings and projection outcomes."},
             HELDOUT_FILE.read_bytes())
    claims_node = claims_fixture["id"]
    _dag_add(nodes_out,
             {"id": claims_node, "kind": "fact-claims-fixture",
              "artifact": {"file": _rel(claims_path)},
              "parents": [NODE_CORPUS, NODE_HELDOUT,
                          NODE_READER_PARAMS],
              "produced_by": {"date": date,
                              "run": ingest["run_id"],
                              "tool": "store/english.py"},
              "note": "Claims transcribed by the English "
                      "reader (omni-mind-fact-claims/2): every "
                      "claim quote-anchored to a verbatim span "
                      "of its source document, normalizations "
                      "logged per claim."},
             Path(claims_path).read_bytes())
    _dag_add(nodes_out,
             {"id": ingest["run_id"], "kind": "english-ingest-record",
              "artifact": {"file": _rel(ingest_path)},
              "parents": [claims_node, NODE_CORPUS, NODE_HELDOUT,
                          NODE_READER_PARAMS, NODE_PARAMS],
              "produced_by": {"date": date,
                              "run": ingest["run_id"],
                              "tool": "store/english.py"},
              "note": "Reader run record: claims emitted, "
                      "every refusal logged with its class and "
                      "span, coverage, and the section 2.3 "
                      "proposition bookkeeping. Transcription, "
                      "not judgment."},
             Path(ingest_path).read_bytes())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def register_recover(record, record_path, dag_path=DAG_FILE):
    # LOCKED MERGE (BL-34 F-3), as in register_render.
    nodes_out = []
    _dag_add(nodes_out,
             _reader_params_node(record["date"]),
             READER_PARAMS_FILE.read_bytes())
    _dag_add(nodes_out,
             {"id": record["run_id"], "kind": "english-recover-record",
              "artifact": {"file": _rel(record_path)},
              "parents": [NODE_RENDER_RECORD, NODE_PARAMS,
                          NODE_READER_PARAMS],
              "produced_by": {"date": record["date"],
                              "run": record["run_id"],
                              "tool": "store/english.py"},
              "note": "Round-trip recovery over the render "
                      "record's 36 sentences: every sentence "
                      "parsed back to its traced structure "
                      "under the registration's declared "
                      "equivalence. source_eligible: false — "
                      "recovered views are never claims."},
             Path(record_path).read_bytes())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def _main_read(date):
    claims_fixture, ingest = build_ingest(date)
    claims_path = (STORE_DIR / "fixtures"
                   / f"english-reader-claims-{date}.json")
    _fresh_store_write(claims_path,
                       json.dumps(claims_fixture, indent=1) + "\n")
    ingest_path = RECORDS_DIR / f"english-ingest-{date}.json"
    _fresh_store_write(ingest_path,
                       json.dumps(ingest, indent=1) + "\n")
    added = register_ingest(claims_fixture, claims_path, ingest,
                            ingest_path)
    cov = ingest["coverage"]
    print(f"english read: {cov['claims']} claims, "
          f"{cov['refusals']} refusals, "
          f"{cov['view_sentences']} view sentences "
          f"({cov['sentences']} sentences)")
    print(f"claims fixture: {claims_path}")
    print(f"run record: {ingest_path}")
    print(f"provenance: added {len(added)} node(s): {added}")
    import provenance
    rc = provenance.cmd_verify()
    if rc != 0:
        print("GATE REJECTED — provenance verify failed after "
              "registration", file=sys.stderr)
        return 1
    return 0


def _main_recover(date):
    record = build_recover(date)
    record_path = RECORDS_DIR / f"english-recover-{date}.json"
    _fresh_store_write(record_path,
                       json.dumps(record, indent=1) + "\n")
    added = register_recover(record, record_path)
    print(f"english recover: {record['counts']['exact']}/"
          f"{record['counts']['sentences']} sentences exact")
    print(f"run record: {record_path}")
    print(f"provenance: added {len(added)} node(s): {added}")
    import provenance
    rc = provenance.cmd_verify()
    if rc != 0:
        print("GATE REJECTED — provenance verify failed after "
              "registration", file=sys.stderr)
        return 1
    return 0 if record["all_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
