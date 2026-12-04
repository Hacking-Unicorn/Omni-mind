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
import sys
from pathlib import Path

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
    Mirrors adjudicate.register_run."""
    def rel(p):
        p = Path(p).resolve()
        try:
            return str(p.relative_to(REPO.resolve()))
        except ValueError:
            return str(p)

    dag = json.loads(Path(dag_path).read_text())
    have = {a["id"] for a in dag["artifacts"]}
    added = []

    def add(node, artifact_bytes):
        if node["id"] in have:
            return
        node["sha256"] = sha256(artifact_bytes)
        dag["artifacts"].append(node)
        have.add(node["id"])
        added.append(node["id"])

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
    Path(dag_path).write_text(json.dumps(dag, indent=1) + "\n")
    return added


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["render"])
    ap.add_argument("--date", default=None)
    args = ap.parse_args(argv)
    date = args.date or datetime.date.today().isoformat()

    record = build_render(date)
    record_path = RECORDS_DIR / f"english-render-{date}.json"
    record_path.write_text(json.dumps(record, indent=1) + "\n")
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


if __name__ == "__main__":
    sys.exit(main())
