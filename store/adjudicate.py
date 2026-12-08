#!/usr/bin/env python3
"""Trust-weighted adjudication for the Omni-Mind store: trust
begins to vote — carefully.

Increment 4 (store/trust.py) gave every teller a trust ledger and
stopped, deliberately, at annotation: trust annotated the
fact_conflicts report and changed no verdict, and its results
report named the open question — whether trust should ever WEIGH
a judgment. This module opens that question one careful step.

For each contested fact slot (and for each index_misattribution),
it computes a trust-weighted balance per side — the sum, over the
side's claims, of the asserting sources' trust values from the
Increment 4 ledger at report time — and emits a LEANING: a trit
(+1 toward side A / -1 toward side B / 0 no lean, against the
dead-zone frozen in adjudicate-parameters.json) recorded as its
own provenance DAG node, citing the trust states used and the
slot's conflict object.

The labeling law, without exception: a leaning is ADVISORY. It
never overwrites the contested slot's trit-0, never modifies a
fact_conflicts verdict or record, and every surface that carries
it labels it as a leaning. The contradiction object remains the
truth of record; the leaning is advice with provenance, recorded
beside the preserved contradiction — the first step past the
brain's habit of silently resolving disagreements, taken without
repeating it.

Composition, not reinvention: trust states come from
trust.replay() over the same check record (trust.py's dynamics
are untouched), verdicts come from the check record itself
(fact_conflicts.py is untouched), and the weighting formula,
measurement weight, and dead-zone are data in
adjudicate-parameters.json, frozen before the first run.

Deterministic: record order throughout, fixed arithmetic, no
clocks or randomness (the run date is supplied by the caller).
Stdlib only.

Usage:
  python3 adjudicate.py run --record FILE --out FILE [--date D]
  python3 adjudicate.py gate-run --record FILE --out FILE
             [--date D] [--register]
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
PARAMS_FILE = STORE_DIR / "adjudicate-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
CHECK_RECORD = STORE_DIR / "records" / "fact-conflict-check-2026-12-03.json"
CONFLICTS_DIR = STORE_DIR / "records" / "fact-conflicts"

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import distill  # noqa: E402
import fact_conflicts  # noqa: E402
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)
import trust  # noqa: E402

RECORDS_DIR = STORE_DIR / "records"

LEANING_LABEL = ("ADVISORY LEANING — trust-weighted advice with "
                 "provenance; NOT a verdict")
LEANING_SEMANTICS = (
    "the slot remains contested (trit 0, unknown-contested) in "
    "fact_conflicts; this leaning does not modify, resolve, or "
    "supersede the slot's verdict or its contradiction object, "
    "which remains the truth of record")


def canonical(obj):
    return affect.canonical(obj)


def load_adjudicate_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------
# The weighting core
# ----------------------------------------------------------------

def _contribution(claim, trust_states, params):
    """One claim's contribution to its side's balance. A
    measurement is weighted at the parameters' measurement weight
    (it is the referee's own observation, not a teller); any other
    claim is weighted at its source's trust value."""
    if claim["kind"] == "measurement":
        return {"claim": claim["id"], "source": claim["source"],
                "kind": claim["kind"],
                "weight": params["weighting"]["measurement_weight"]
                ["value"],
                "weight_kind": "measurement-referee"}
    st = trust_states.get(claim["source"])
    if st is None:
        raise ValueError(
            f"no trust-ledger state for source {claim['source']!r}")
    return {"claim": claim["id"], "source": claim["source"],
            "kind": claim["kind"], "weight": st["x"],
            "weight_kind": "source-trust",
            "source_trust_trit": st["trit"]}


def weigh_sides(sides, trust_states, params):
    """sides: [{"value": v, "role": r, "claims": [claim, ...]}]
    in any order. Returns the leaning core: sides labeled A, B, ...
    in sorted str(value) order, each with its balance and
    contributions; the margin (top minus runner-up); the leaning
    trit and favored value against the frozen dead-zone."""
    dz = params["dead_zone"]["value"]
    weighed = []
    for side in sorted(sides, key=lambda s: str(s["value"])):
        contribs = [_contribution(c, trust_states, params)
                    for c in side["claims"]]
        weighed.append({
            "value": side["value"], "role": side["role"],
            "balance": sum(c["weight"] for c in contribs),
            "contributions": contribs})
    for i, side in enumerate(weighed):
        side["label"] = chr(ord("A") + i)
    ranked = sorted(weighed, key=lambda s: -s["balance"])
    top, runner_up = ranked[0], ranked[1]
    margin = top["balance"] - runner_up["balance"]
    if margin > dz:
        favored = top
        trit = 1 if top is weighed[0] else -1
    else:
        favored, trit = None, 0
    return {"sides": weighed, "margin": margin, "dead_zone": dz,
            "leaning_trit": trit,
            "favored_value": (favored["value"] if favored else None),
            "favored_side": (favored["label"] if favored else None),
            "favored_role": (favored["role"] if favored else None)}


def _conflict_file(subject, attribute, kind):
    name = (f"fact-conflict-{fact_conflicts.slug(subject)}-"
            f"{fact_conflicts.slug(attribute)}-{kind}.json")
    return name if (CONFLICTS_DIR / name).exists() else None


def _trust_citation(sides_core, trust_states):
    used = {}
    for side in sides_core["sides"]:
        for c in side["contributions"]:
            if c["weight_kind"] == "source-trust":
                st = trust_states[c["source"]]
                used[c["source"]] = {"x": st["x"],
                                     "baseline": st["baseline"],
                                     "omega": st["omega"],
                                     "trit": st["trit"]}
    return used


def adjudicate_slot(slot, trust_states, params):
    """The leaning for one contested slot of a check record."""
    by_value = {}
    for c in slot["claims"]:
        by_value.setdefault(c["value"], []).append(c)
    sides = [{"value": v, "role": "assertion", "claims": cs}
             for v, cs in by_value.items()]
    core = weigh_sides(sides, trust_states, params)
    kinds = {c["kind"] for c in slot["claims"]}
    kind = ("claim_vs_measurement" if "measurement" in kinds
            else "value_fork")
    return {
        "item_kind": kind,
        "slot": {"subject": slot["subject"],
                 "attribute": slot["attribute"]},
        "slot_state": slot["state"], "slot_trit": slot["trit"],
        "conflict_id": f"{kind}:({slot['subject']}, "
                       f"{slot['attribute']})",
        "conflict_record": _conflict_file(slot["subject"],
                                          slot["attribute"], kind),
        **core,
        "trust_states_used": _trust_citation(core, trust_states)}


def adjudicate_attribution(att, record, trust_states, params):
    """The leaning for one index_misattribution: the index's
    attributed value (weighted at the index's trust) against the
    document's own asserted value (weighted at the document's
    trust, over the document's assertion claims on the slot)."""
    slot = next(s for s in record["slots"]
                if s["subject"] == att["slot"]["subject"]
                and s["attribute"] == att["slot"]["attribute"])
    doc_claims = [c for c in slot["claims"]
                  if c["kind"] == "assertion"
                  and c["source"] == att["about_document"]]
    sides = [
        {"value": att["attributed_value"], "role": "index_attribution",
         "claims": [{"id": att["claim"], "source": att["index"],
                     "kind": "index_attribution"}]},
        {"value": doc_claims[0]["value"], "role": "document_assertion",
         "claims": doc_claims}]
    core = weigh_sides(sides, trust_states, params)
    subj, attr = att["slot"]["subject"], att["slot"]["attribute"]
    return {
        "item_kind": "index_misattribution",
        "slot": {"subject": subj, "attribute": attr},
        "slot_state": slot["state"], "slot_trit": slot["trit"],
        "conflict_id": f"index_misattribution:({subj}, {attr})",
        "conflict_record": _conflict_file(subj, attr,
                                          "index_misattribution"),
        "index": att["index"], "about_document": att["about_document"],
        **core,
        "trust_states_used": _trust_citation(core, trust_states)}


def trust_states_from_ledger(ledger):
    states = {}
    for name, row in ledger.final_table().items():
        states[name] = {"x": row["x"], "baseline": row["baseline"],
                        "omega": row["omega"],
                        "trit": row["projection"]["trit"]}
    return states


def adjudicate_record(record, ledger, params):
    """All leanings for a check record, in the record's own
    order: contested slots in record order, then
    misattributions. Returns (leanings, trust_states). The input
    record is read, never mutated."""
    trust_states = trust_states_from_ledger(ledger)
    leanings = []
    for slot in record["slots"]:
        if slot["state"] != "contested":
            continue
        leanings.append(adjudicate_slot(slot, trust_states, params))
    for att in record["attributions"]:
        if att["state"] == "misattribution":
            leanings.append(adjudicate_attribution(
                att, record, trust_states, params))
    for i, body in enumerate(leanings, 1):
        body["id"] = f"L{i}"
        body["format"] = "omni-mind-trust-leaning/1"
        body["label"] = LEANING_LABEL
        body["semantics"] = LEANING_SEMANTICS
        body["parameters"] = params["id"]
        core = {k: body[k] for k in sorted(body)}
        body["canonical"] = canonical(core)
    return leanings, trust_states


# ----------------------------------------------------------------
# The adversarial measurement (gate leg 4 — report-only)
# ----------------------------------------------------------------

def adversarial_measurement(ledger, params):
    """One high-trust voice against two low-trust ones, measured
    through the same weighing core: the replayed Family History
    state asserting one side, two synthetic sources at the
    replayed Master Index state asserting the other. Report-only:
    this function measures and records; nothing in the gate
    asserts which way it lands."""
    trust_states = trust_states_from_ledger(ledger)
    fh_x = trust_states[trust.FAMILY_HISTORY]["x"]
    idx_x = trust_states[trust.INDEX]["x"]
    synth = {trust.FAMILY_HISTORY: trust_states[trust.FAMILY_HISTORY],
             "synthetic-low-trust-a": {
                 **trust_states[trust.INDEX]},
             "synthetic-low-trust-b": {
                 **trust_states[trust.INDEX]}}
    sides = [
        {"value": "asserted-by-one-trusted-source",
         "role": "assertion",
         "claims": [{"id": "adv-1", "source": trust.FAMILY_HISTORY,
                     "kind": "assertion"}]},
        {"value": "asserted-by-two-untrusted-sources",
         "role": "assertion",
         "claims": [{"id": "adv-2", "source": "synthetic-low-trust-a",
                     "kind": "assertion"},
                    {"id": "adv-3", "source": "synthetic-low-trust-b",
                     "kind": "assertion"}]}]
    core = weigh_sides(sides, synth, params)
    return {
        "construction": "one claim from a source at the replayed "
                        "Family History trust state vs two claims "
                        "from sources at the replayed Master Index "
                        "trust state, through weigh_sides unchanged",
        "high_trust_source": trust.FAMILY_HISTORY,
        "high_trust_x": fh_x,
        "low_trust_source_state": trust.INDEX,
        "low_trust_x_each": idx_x,
        "low_trust_count": 2,
        **core}


# ----------------------------------------------------------------
# Run record + provenance registration
# ----------------------------------------------------------------

def build_run_record(leanings, adversarial, record_path, date,
                     run_id, check_record, gate=None,
                     scorecard=None):
    rec = {
        "format": "omni-mind-trust-adjudication-run/1",
        "run_id": run_id,
        "date": date,
        "check_record": record_path,
        "check_record_claims": check_record["claims"],
        "parameters": "trust-adjudication-parameters-v1",
        "trust_source": "store/trust.py replay of the check "
                        "record (Increment 4 ledger, report-time "
                        "states)",
        "leaning_order": [b["id"] for b in leanings],
        "leanings": {b["id"]: b for b in leanings},
        "adversarial_measurement": adversarial,
    }
    if scorecard is not None:
        rec["expectation_scorecard"] = scorecard
    if gate is not None:
        rec["gate"] = gate
    return rec


def build_nodes(record, record_artifact, run_id):
    nodes = [{
        "id": run_id, "kind": "trust-adjudication-run-record",
        "artifact": record_artifact,
        "parents": ["trust-adjudication-parameters-v1",
                    "source-trust-run-2026-12-03",
                    "eve-fact-conflict-check-2026-12-03"],
        "produced_by": {"date": record["date"], "run": run_id,
                        "tool": "store/adjudicate.py"},
        "note": f"{len(record['leanings'])} advisory leaning(s) "
                f"over the contested items of "
                f"{record['check_record']}; no fact_conflicts "
                f"verdict modified",
    }]
    for lid, body in sorted(record["leanings"].items()):
        if "file" in record_artifact:
            art = {"embedded_source_in": record_artifact["file"],
                   "field": f"leanings.{lid}.canonical"}
        else:
            art = record_artifact
        nodes.append({
            "id": f"{run_id}-{lid}", "kind": "trust-leaning",
            "artifact": art, "parents": [run_id],
            "produced_by": {"date": record["date"], "run": run_id,
                            "tool": "store/adjudicate.py"},
            "note": f"advisory leaning on ({body['slot']['subject']}, "
                    f"{body['slot']['attribute']}) "
                    f"[{body['item_kind']}]: trit "
                    f"{body['leaning_trit']:+d}, favored "
                    f"{body['favored_value']!r}, margin "
                    f"{body['margin']:.6f} — NOT a verdict; the "
                    f"slot remains contested (trit 0)",
        })
    return nodes


def register_run(record, record_path, dag_path=DAG_FILE,
                 params_path=PARAMS_FILE):
    """Append this run's nodes (and the parameters node, if new)
    to the provenance DAG. Returns the list of node ids added.

    The append is a LOCKED MERGE (BL-34 F-3): the nodes are
    built locally, then provenance.append_artifacts re-reads
    the current DAG under dag_lock and appends only the ids
    not already present. The pre-rung-3 shape read the DAG,
    mutated the in-memory copy, and wrote it back with an
    unconditional write_text — a locked importance marking
    that landed between the read and the write was silently
    erased (10 of Red's 20 trials; 12 of 12 in the rung-3
    rebuild)."""
    def rel(p):
        p = Path(p).resolve()
        try:
            return str(p.relative_to(REPO.resolve()))
        except ValueError:
            return str(p)

    nodes_out = []

    def add(node, artifact_bytes):
        node["sha256"] = hashlib.sha256(artifact_bytes).hexdigest()
        nodes_out.append(node)

    add({"id": "trust-adjudication-parameters-v1",
         "kind": "trust-adjudication-parameters",
         "artifact": {"file": rel(params_path)},
         "parents": ["source-trust-parameters-v1"],
         "produced_by": {"date": record["date"],
                         "run": "trust-adjudication-increment",
                         "tool": "store/adjudicate.py"},
         "note": "Weighting formula, measurement weight, and "
                 "dead-zone for trust-weighted advisory leanings "
                 "over contested fact slots. Design parameters; "
                 "frozen before the first adjudication run."},
        Path(params_path).read_bytes())

    record_bytes = Path(record_path).read_bytes()
    run_id = record["run_id"]
    nodes = build_nodes(record, {"file": rel(record_path)}, run_id)
    for node in nodes:
        if node["kind"] == "trust-adjudication-run-record":
            add(node, record_bytes)
        else:
            lid = node["id"].rsplit("-", 1)[1]
            add(node, record["leanings"][lid]["canonical"].encode())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


# ----------------------------------------------------------------
# The pre-registered gate (legs 1, 2, 3, 5 in-process; leg 4 is
# the report-only adversarial measurement; leg 6's registration
# half is the CLI's; leg 7 is the shell battery). Expected
# directions for every item, with reasoning, are registered in
# store/tests/test_adjudicate.py's header, committed before the
# gate run.
# ----------------------------------------------------------------

# Per-item expected favored values, registered before the first
# run (reasoning in the test-suite header; derived by hand from
# Increment 4's published trust table, not from any adjudication
# output). Keyed by (subject, attribute, item_kind).
EXPECTATIONS = {
    ("Eve's mother", "ancestry", "value_fork"):
        "French & Czech",
    ("Eve", "eye_color", "value_fork"):
        "hazel-green",
    ("Eve", "bust_size", "value_fork"):
        "28A",
    ("Eve Companion Knowledge Base", "file_count",
     "claim_vs_measurement"):
        45,
    ("Eve", "ancestry_blend", "value_fork"):
        "Japanese/Czech",
    ("Eve's mother", "ancestry", "index_misattribution"):
        "French & Czech",
}


def scorecard(leanings):
    card = []
    for body in leanings:
        key = (body["slot"]["subject"], body["slot"]["attribute"],
               body["item_kind"])
        expected = EXPECTATIONS[key]
        card.append({
            "id": body["id"], "slot": body["slot"],
            "item_kind": body["item_kind"],
            "expected_favored": expected,
            "measured_favored": body["favored_value"],
            "leaning_trit": body["leaning_trit"],
            "margin": body["margin"],
            "hit": body["favored_value"] == expected})
    return card


def gate_legs(record, ledger, params):
    """Run the in-process gate legs. Returns (results, leanings,
    adversarial). Legs 2 and 3 are the brief's pass/fail
    directional legs; the remaining items' expectations are
    scored and reported (the scorecard rides in the run record)
    but a miss there is a finding, not a rejection — the scoping
    registered in the test-suite header."""
    results = {}
    before = canonical(record)
    leanings, _ = adjudicate_record(record, ledger, params)
    adversarial = adversarial_measurement(ledger, params)
    card = scorecard(leanings)
    by_key = {(c["slot"]["subject"], c["slot"]["attribute"],
               c["item_kind"]): c for c in card}

    # Leg 1 (in-process part): adjudication does not mutate its
    # input, and every adjudicated item's slot stays contested
    # at trit 0 in the record it read.
    results[1] = {"pass": bool(
        canonical(record) == before
        and all(b["slot_state"] == "contested"
                and b["slot_trit"] == 0 for b in leanings)),
        "measured": {"input_record_unmutated":
                     canonical(record) == before,
                     "items": len(leanings),
                     "all_slots_contested_trit_0": all(
                         b["slot_state"] == "contested"
                         and b["slot_trit"] == 0
                         for b in leanings)}}

    # Leg 2: the Index items lean against the Index — the
    # misattribution toward the document's own side, the
    # file-count toward the measured value.
    mis = by_key[("Eve's mother", "ancestry", "index_misattribution")]
    cnt = by_key[("Eve Companion Knowledge Base", "file_count",
                  "claim_vs_measurement")]
    results[2] = {"pass": bool(mis["hit"] and cnt["hit"]
                               and mis["leaning_trit"] != 0
                               and cnt["leaning_trit"] != 0),
                  "measured": {"misattribution": mis,
                               "file_count": cnt}}

    # Leg 3: the ancestry fork, against the expectation stated
    # in the test-suite header (lean toward French & Czech).
    anc = by_key[("Eve's mother", "ancestry", "value_fork")]
    anc_body = next(b for b in leanings
                    if b["item_kind"] == "value_fork"
                    and b["slot"]["subject"] == "Eve's mother")
    results[3] = {"pass": bool(anc["hit"]
                               and anc["leaning_trit"] != 0),
                  "measured": {"scorecard_entry": anc,
                               "balances": {
                                   s["value"]: s["balance"]
                                   for s in anc_body["sides"]},
                               "margin": anc_body["margin"]}}

    # Leg 5: two full adjudications are byte-identical.
    leanings2, _ = adjudicate_record(record, ledger, params)
    adversarial2 = adversarial_measurement(ledger, params)
    core1 = canonical({"leanings": [b["canonical"] for b in leanings],
                       "adversarial": adversarial})
    core2 = canonical({"leanings": [b["canonical"]
                                    for b in leanings2],
                       "adversarial": adversarial2})
    results[5] = {"pass": bool(core1 == core2),
                  "measured": {"canonical_bytes": len(core1),
                               "leanings": len(leanings)}}
    return results, leanings, adversarial, card


# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------

def _load(record_path):
    affect_params = affect.load_parameters()
    trust_params = trust.load_trust_parameters()
    adj_params = load_adjudicate_parameters()
    record = json.loads(Path(record_path).read_text())
    return affect_params, trust_params, adj_params, record


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "gate-run"):
        p = sub.add_parser(name)
        p.add_argument("--record", default=str(CHECK_RECORD))
        p.add_argument("--out", required=True)
        p.add_argument("--date", default="2026-12-03")
        if name == "gate-run":
            p.add_argument("--register", action="store_true")
    args = ap.parse_args(argv)

    # BL-33 H-C: this tool's --out was never brought under
    # the write-guard — the BL-29 F-1 class in a tool the
    # earlier rungs did not reach: `--out <store>/memories/
    # mem_0.omni` overwrote the memory with the run record,
    # rc 0. The shared discipline now runs before any write
    # (and before the gate legs): distill.out_refusal (store
    # containment + inode identity; this tool's own run
    # record allowed by exact path — BL-31 M1), the parent
    # anchored and identity-checked (BL-33 H-A), and the
    # record written as a fresh inode relative to that
    # descriptor (BL-31 H1). Boundary (write-guard judge
    # F2): this guard protects the designated --out target;
    # an actor who can already write inside the store itself
    # is outside the model.
    own_record = RECORDS_DIR / \
        f"trust-adjudication-run-{args.date}.json"
    refusal = distill.out_refusal(
        args.out, store_dir=STORE_DIR, allow_files=(own_record,))
    if refusal is not None:
        print(f"adjudicate: --out {args.out!r} refused: "
              f"{refusal}; refused before any write",
              file=sys.stderr)
        return 2
    try:
        out_fd = distill.anchor_out_dir(
            args.out, store_dir=STORE_DIR,
            allow_files=(own_record,))
    except OSError as e:
        print(f"adjudicate: --out {args.out!r} refused: its "
              f"parent directory cannot be anchored ({e}); "
              f"refused before any write", file=sys.stderr)
        return 2

    affect_params, trust_params, adj_params, record = _load(
        args.record)
    rel_record = str(Path(args.record).resolve()
                     .relative_to(REPO.resolve())) \
        if Path(args.record).resolve().is_relative_to(REPO.resolve()) \
        else str(args.record)
    run_id = f"trust-adjudication-run-{args.date}"
    record_hash_before = hashlib.sha256(
        Path(args.record).read_bytes()).hexdigest()

    ledger, _events = trust.replay(record, affect_params,
                                   trust_params)

    if args.cmd == "run":
        leanings, _ = adjudicate_record(record, ledger, adj_params)
        adversarial = adversarial_measurement(ledger, adj_params)
        run = build_run_record(leanings, adversarial, rel_record,
                               args.date, run_id, record,
                               scorecard=scorecard(leanings))
        distill.fresh_write_text(
            args.out, json.dumps(run, indent=1) + "\n",
            dir_fd=out_fd)
        print(f"adjudication: {len(leanings)} leaning(s) "
              f"-> {args.out}")
        return 0

    # gate-run: legs first; nothing is written or registered
    # unless every pass/fail leg passes (Increment 3's lesson).
    results, leanings, adversarial, card = gate_legs(
        record, ledger, adj_params)
    # Leg 1 (file part): the check record's bytes are untouched
    # by the adjudication itself.
    results[1]["measured"]["check_record_sha256"] = \
        record_hash_before
    for leg in sorted(results):
        r = results[leg]
        print(f"leg {leg}: {'PASS' if r['pass'] else 'FAIL'} "
              f"{json.dumps(r['measured'], sort_keys=True)}")
    print("adversarial (report-only): "
          + json.dumps(adversarial, sort_keys=True))
    print("scorecard: " + json.dumps(card, sort_keys=True))
    if not all(r["pass"] for r in results.values()):
        print("GATE REJECTED — no record written, nothing "
              "registered.")
        return 1
    run = build_run_record(leanings, adversarial, rel_record,
                           args.date, run_id, record, gate={
                               str(leg): results[leg]
                               for leg in sorted(results)},
                           scorecard=card)
    distill.fresh_write_text(
        args.out, json.dumps(run, indent=1) + "\n",
        dir_fd=out_fd)
    print(f"gate run record -> {args.out}")
    if args.register:
        added = register_run(run, args.out)
        print(f"provenance: added {len(added)} node(s)")
        import provenance
        rc = provenance.cmd_verify()
        if rc != 0:
            print("GATE REJECTED — provenance verify failed after "
                  "registration.")
            return 1
        after = hashlib.sha256(
            Path(args.record).read_bytes()).hexdigest()
        if after != record_hash_before:
            print("GATE REJECTED — the check record changed "
                  "during the gate run.")
            return 1
        print(f"check record unchanged: sha256 {after}")
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
