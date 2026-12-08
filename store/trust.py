#!/usr/bin/env python3
"""Per-source trust dynamics for the Omni-Mind store.

Increment 2 (store/affect.py) gave Mind aggregate weather: one
trust_climate signal for the whole source environment. This module
gives the weather an address book: every source that makes claims
in Mind's store carries its OWN trust state, driven by what
fact_conflicts.py's judgments did to that source's claims. The
design source is the framework's associative-memory specification
(reviewed 2026-12-03, section 2.3 point 7): a trust metric T(t)
with asymmetric damage/repair, and repair impedance Omega(t) —
"scar tissue" that raises barriers and slows repair.

Composition, not reinvention: a source's trust state IS an
affect.AffectLayer holding a single signal bound to the affect
parameters' trust_climate definition (same step order, same
asymmetric baseline drift, same projection thresholds). What this
module adds on top is the per-source event model and Omega:

  Events (derived deterministically from a fact_conflicts check
  record; see events_from_check_record):
    corroboration       the claim agrees with the slot's consensus
                        (agreed slot, measurement's value, majority
                        side of a fork, or a verified attribution)
    contradiction_loss  the claim lands on the losing side of a
                        fired conflict (minority side, or the
                        asserted side against a measurement)
    misattribution      an index_attribution that is wrong about
                        the document it describes
    self_contradiction  the source asserts both sides of one slot
                        (once per split slot, replacing per-claim
                        events on that slot; split sources do not
                        count toward the slot's majority consensus)

  Consensus is a LEDGER-ONLY notion (trust-parameters.json): it
  scores tellers; it changes no fact_conflicts verdict — a
  contested slot stays trit 0 whatever the ledger concludes.

  Dynamics: a damage event's impulse lands at full strength and
  only then raises the source's Omega by the configured growth
  (a blow is never damped by the scar it creates). A repair
  event's effective impulse is its base impulse divided by the
  source's current Omega: scar tissue measurably damps every
  subsequent repair, and Omega never decreases. Trust projects
  to a trit through the affect layer's projection (dead-zone
  around the baseline is 0 = unknown: a new source starts at
  trit 0 and must earn +1). Every transition records its cause
  (event type, slot, conflict id) and is individually
  addressable in the run record (transitions.<tid>.canonical)
  so it can be registered as a provenance DAG node.

Read side: annotate_record() returns a copy of a check record in
which every contested slot also carries, per side and per claim,
the asserting source's trust trit at report time (after the
replay). Trust annotates the report; it does not vote in it.

Deterministic: fixed event order (the check record's own order),
fixed arithmetic, no clocks or randomness (the run date is
supplied by the caller). Stdlib only.

Usage:
  python3 trust.py replay --record FILE --out FILE [--date D]
  python3 trust.py gate-run --record FILE --out FILE
             --annotated-out FILE [--date D] [--register]
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
PARAMS_FILE = STORE_DIR / "trust-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
CHECK_RECORD = STORE_DIR / "records" / "fact-conflict-check-2026-12-03.json"

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import distill  # noqa: E402
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)

RECORDS_DIR = STORE_DIR / "records"
ANNOTATED_RECORD = CHECK_RECORD.with_name(
    CHECK_RECORD.stem + "-trust-annotated.json")

JUDGING_KINDS = ("assertion", "measurement")
DAMAGE_EVENTS = ("contradiction_loss", "misattribution",
                 "self_contradiction")


def canonical(obj):
    return affect.canonical(obj)


def load_trust_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------
# The ledger
# ----------------------------------------------------------------

class TrustLedger:
    """Per-source trust states, stepped by claim-outcome events."""

    def __init__(self, affect_params, trust_params):
        self.affect_params = affect_params
        self.params = trust_params
        cfg = affect_params["signals"]["trust_climate"]
        self._layer_params = {
            "negativity_asymmetry": affect_params["negativity_asymmetry"],
            "signals": {"trust": cfg},
        }
        self.sources = {}
        self.transitions = []
        self._seq = 0

    def _source(self, name):
        st = self.sources.get(name)
        if st is None:
            st = {"layer": affect.AffectLayer(self._layer_params),
                  "omega": self.params["impedance"]["initial"],
                  "damages": 0, "repairs": 0}
            self.sources[name] = st
        return st

    def state(self, name):
        st = self._source(name)
        s = st["layer"].signals["trust"]
        return {"x": s["x"], "baseline": s["b"], "omega": st["omega"],
                "damages": st["damages"], "repairs": st["repairs"]}

    def project(self, name):
        st = self._source(name)
        p = st["layer"].project("trust")
        return {"trit": p["trit"], "zone": p["zone"],
                "delta": p["delta"], "value": p["value"],
                "baseline": p["baseline"]}

    def apply_impulse(self, source, impulse, event_type, cause):
        """The engine primitive: one affect step for one source,
        with impedance applied by event class. `impulse` is the
        BASE impulse; repairs are divided by the source's current
        Omega, damages land at full strength and then grow Omega.
        Returns the transition record."""
        st = self._source(source)
        s = st["layer"].signals["trust"]
        x0, b0, om0 = s["x"], s["b"], st["omega"]
        is_damage = event_type in DAMAGE_EVENTS
        effective = impulse if is_damage else impulse / om0
        applied_map = st["layer"].step(
            [{"signal": "trust", "impulse": effective}])
        applied = applied_map.get("trust", 0.0)
        if is_damage:
            st["omega"] = om0 + \
                self.params["impedance"]["growth_per_damage"]
            st["damages"] += 1
        else:
            st["repairs"] += 1
        self._seq += 1
        tid = f"t{self._seq:04d}"
        tr = {"id": tid, "seq": self._seq, "source": source,
              "event": event_type, "cause": cause,
              "impulse_base": impulse, "impedance_before": om0,
              "impulse_effective": effective,
              "impulse_applied": applied,
              "x_before": x0, "baseline_before": b0,
              "x_after": s["x"], "baseline_after": s["b"],
              "impedance_after": st["omega"],
              "projection_after": self.project(source)}
        body = {k: tr[k] for k in sorted(tr)}
        tr["canonical"] = canonical(body)
        self.transitions.append(tr)
        return tr

    def apply(self, source, event_type, cause):
        """Apply a named event at its configured base impulse."""
        base = self.params["events"][event_type]["impulse"]
        return self.apply_impulse(source, base, event_type, cause)

    def final_table(self):
        table = {}
        for name in sorted(self.sources):
            row = self.state(name)
            row["projection"] = self.project(name)
            table[name] = row
        return table


# ----------------------------------------------------------------
# Event derivation from a fact_conflicts check record
# ----------------------------------------------------------------

def _consensus(slot):
    """The ledger-only consensus for one slot (see
    trust-parameters.json): measurement value first, then an
    agreed slot's single value, then the strict majority of
    non-split sources in a value_fork; None when there is none."""
    judging = [c for c in slot["claims"] if c["kind"] in JUDGING_KINDS]
    meas = {c["value"] for c in judging if c["kind"] == "measurement"}
    if len(meas) == 1:
        return next(iter(meas))
    values = {c["value"] for c in judging}
    if len(values) == 1:
        return next(iter(values))
    by_source = {}
    for c in judging:
        by_source.setdefault(c["source"], set()).add(c["value"])
    counts = {}
    for src, vals in by_source.items():
        if len(vals) >= 2:
            continue  # split sources do not count toward consensus
        counts[next(iter(vals))] = counts.get(next(iter(vals)), 0) + 1
    if not counts:
        return None
    top = max(counts.values())
    winners = [v for v, n in counts.items() if n == top]
    return winners[0] if len(winners) == 1 else None


def _slot_conflict_id(slot):
    if slot["state"] != "contested":
        return None
    kinds = {c["kind"] for c in slot["claims"]}
    kind = ("claim_vs_measurement" if "measurement" in kinds
            else "value_fork")
    return f"{kind}:({slot['subject']}, {slot['attribute']})"


def events_from_check_record(record):
    """Translate a fact_conflicts check record (format
    omni-mind-fact-conflict-check/1) into the trust event stream,
    in the record's own order: slots in record order (claims by
    id within a slot), then attributions in record order.
    Measurement claims generate no events (the measuring run is
    the referee, not a teller)."""
    events = []
    for slot in record["slots"]:
        subj, attr = slot["subject"], slot["attribute"]
        judging = [c for c in slot["claims"]
                   if c["kind"] in JUDGING_KINDS]
        by_source = {}
        for c in judging:
            by_source.setdefault(c["source"], []).append(c)
        split = {src for src, cs in by_source.items()
                 if len({c["value"] for c in cs}) >= 2}
        consensus = _consensus(slot)
        conflict_id = _slot_conflict_id(slot)
        emitted_split = set()
        for c in sorted(judging, key=lambda c: c["id"]):
            if c["kind"] == "measurement":
                continue
            src = c["source"]
            if src in split:
                if src not in emitted_split:
                    emitted_split.add(src)
                    events.append({
                        "source": src, "event": "self_contradiction",
                        "cause": {
                            "slot": {"subject": subj, "attribute": attr},
                            "conflict_id": conflict_id,
                            "claims": sorted(x["id"]
                                             for x in by_source[src])}})
                continue
            if consensus is None:
                continue
            etype = ("corroboration" if c["value"] == consensus
                     else "contradiction_loss")
            events.append({
                "source": src, "event": etype,
                "cause": {"slot": {"subject": subj, "attribute": attr},
                          "conflict_id": conflict_id,
                          "claims": [c["id"]]}})
    for att in record["attributions"]:
        subj, attr = att["slot"]["subject"], att["slot"]["attribute"]
        if att["state"] == "misattribution":
            events.append({
                "source": att["index"], "event": "misattribution",
                "cause": {"slot": {"subject": subj, "attribute": attr},
                          "conflict_id":
                              f"index_misattribution:({subj}, {attr})",
                          "claims": [att["claim"]],
                          "about_document": att["about_document"]}})
        elif att["state"] == "verified":
            events.append({
                "source": att["index"], "event": "corroboration",
                "cause": {"slot": {"subject": subj, "attribute": attr},
                          "conflict_id": None,
                          "kind": "verified_attribution",
                          "claims": [att["claim"]],
                          "about_document": att["about_document"]}})
    return events


# ----------------------------------------------------------------
# Replay + read-side annotation
# ----------------------------------------------------------------

def replay(record, affect_params, trust_params):
    """Replay a check record's judgments as a trust event stream.
    Returns (ledger, events)."""
    ledger = TrustLedger(affect_params, trust_params)
    events = events_from_check_record(record)
    for ev in events:
        ledger.apply(ev["source"], ev["event"], ev["cause"])
    return ledger, events


def build_run_record(ledger, events, record_path, date, run_id,
                     check_record):
    transitions = {}
    for tr in ledger.transitions:
        transitions[tr["id"]] = tr
    return {
        "format": "omni-mind-source-trust-run/1",
        "run_id": run_id,
        "date": date,
        "check_record": record_path,
        "check_record_claims": check_record["claims"],
        "parameters": ledger.params["id"],
        "affect_parameters": ledger.affect_params["id"],
        "events": len(events),
        "transition_order": [tr["id"] for tr in ledger.transitions],
        "transitions": transitions,
        "sources": ledger.final_table(),
    }


def annotate_record(record, ledger):
    """Read-side wiring: a copy of the check record in which every
    contested slot also carries each side's source-trust trit at
    report time (the ledger's state after the replay). Verdict
    fields are untouched — trust annotates, it does not vote."""
    rec = copy.deepcopy(record)
    for slot in rec["slots"]:
        if slot["state"] != "contested":
            continue
        sides = {}
        for c in slot["claims"]:
            if c["kind"] == "measurement":
                continue
            p = ledger.project(c["source"])
            sides.setdefault(str(c["value"]), []).append({
                "claim": c["id"], "source": c["source"],
                "trust_trit": p["trit"], "trust_value": p["value"],
                "trust_baseline": p["baseline"]})
        slot["source_trust"] = {
            "annotated_by": "store/trust.py",
            "at": "report time (post-replay ledger state)",
            "semantics": "annotation only; the slot's state and "
                         "trit are fact_conflicts' own and are "
                         "not modified by trust",
            "by_value": sides}
    return rec


# ----------------------------------------------------------------
# Provenance registration (affect.register_run's pattern)
# ----------------------------------------------------------------

def build_nodes(record, record_artifact, run_id):
    nodes = [{
        "id": run_id, "kind": "source-trust-run-record",
        "artifact": record_artifact,
        "parents": ["source-trust-parameters-v1",
                    "affect-parameters-v1",
                    "eve-fact-conflict-check-2026-12-03"],
        "produced_by": {"date": record["date"], "run": run_id,
                        "tool": "store/trust.py"},
        "note": f"{len(record['transitions'])} trust transition(s) "
                f"over {len(record['sources'])} source(s), replayed "
                f"from {record['check_record']}",
    }]
    for tid, tr in sorted(record["transitions"].items()):
        if "file" in record_artifact:
            art = {"embedded_source_in": record_artifact["file"],
                   "field": f"transitions.{tid}.canonical"}
        else:
            art = record_artifact
        nodes.append({
            "id": f"{run_id}-{tid}", "kind": "source-trust-transition",
            "artifact": art, "parents": [run_id],
            "produced_by": {"date": record["date"], "run": run_id,
                            "tool": "store/trust.py"},
            "note": f"{tr['event']} on {tr['source']!r}: "
                    f"x {tr['x_before']:.6f} -> {tr['x_after']:.6f}, "
                    f"omega -> {tr['impedance_after']}",
        })
    return nodes


def register_run(record, record_path, dag_path=DAG_FILE,
                 params_path=PARAMS_FILE):
    """Append this run's nodes (and the parameters node, if new) to
    the provenance DAG. Returns the list of node ids added.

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
        node["sha256"] = hashlib.sha256(artifact_bytes).hexdigest()
        nodes_out.append(node)

    add({"id": "source-trust-parameters-v1",
         "kind": "source-trust-parameters",
         "artifact": {"file": rel(params_path)}, "parents": [],
         "produced_by": {"date": record["date"],
                         "run": "source-trust-increment",
                         "tool": "store/trust.py"},
         "note": "Event model, impulse magnitudes, consensus rule, "
                 "and repair-impedance formula for the per-source "
                 "trust ledger. Design parameters abstracted from "
                 "Caleb's framework corpus; not measurements of "
                 "any real-world source."},
        Path(params_path).read_bytes())

    record_bytes = Path(record_path).read_bytes()
    run_id = record["run_id"]
    nodes = build_nodes(record, {"file": rel(record_path)}, run_id)
    for node in nodes:
        if node["kind"] == "source-trust-run-record":
            add(node, record_bytes)
        else:
            tid = node["id"].rsplit("-", 1)[1]
            add(node, record["transitions"][tid]["canonical"]
                .encode())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


# ----------------------------------------------------------------
# The pre-registered gate (legs 1-6; leg 7's in-process part lives
# in the test suite and the increment's shell-level battery)
# ----------------------------------------------------------------

INDEX = ("Eve - Full Master Index & Knowledge Base Architecture "
         "Blueprint")
FAMILY_HISTORY = ("Eve - Family History, Ancestry & Cultural "
                  "Heritage Deep-Dive")
JOURNALS = "Eve - Private Journals, Backstory & Childhood Archives"


def gate_legs(record, affect_params, trust_params):
    """Run the replay-dependent gate legs against a check record.
    Returns {leg: {"pass": bool, "measured": {...}}}. Margins were
    pre-registered in store/tests/test_trust.py before the first
    run; this function only measures."""
    results = {}

    ledger, events = replay(record, affect_params, trust_params)
    idx = ledger.state(INDEX)
    fh = ledger.state(FAMILY_HISTORY)
    jo = ledger.state(JOURNALS)
    results[1] = {"pass": bool(
        ledger.project(INDEX)["trit"] == -1
        and ledger.project(FAMILY_HISTORY)["trit"] == 1
        and fh["x"] - idx["x"] >= 0.25),
        "measured": {"index_x": idx["x"],
                     "family_history_x": fh["x"],
                     "margin": fh["x"] - idx["x"],
                     "required_margin": 0.25,
                     "index_trit": ledger.project(INDEX)["trit"],
                     "family_history_trit":
                         ledger.project(FAMILY_HISTORY)["trit"]}}

    # Leg 2: mirror impulses on fresh sources (Increment 2's
    # method: baseline displacement at the first drift step).
    ratio = affect_params["negativity_asymmetry"]["ratio"]
    displ = {}
    for label, impulse, etype in (("damage", -0.25,
                                   "contradiction_loss"),
                                  ("repair", 0.25, "corroboration")):
        fresh = TrustLedger(affect_params, trust_params)
        b0 = fresh.state("fresh")["baseline"]
        fresh.apply_impulse("fresh", impulse, etype,
                            {"kind": "gate-leg-2-mirror"})
        displ[label] = abs(fresh.state("fresh")["baseline"] - b0)
    measured_ratio = displ["damage"] / displ["repair"]
    results[2] = {"pass": bool(measured_ratio >= ratio * (1 - 1e-9)),
                  "measured": {"damage_displacement": displ["damage"],
                               "repair_displacement": displ["repair"],
                               "ratio": measured_ratio,
                               "configured_ratio": ratio}}

    # Leg 3: an identical repair restores strictly less on a
    # twice-damaged source than on a never-damaged one.
    def repair_delta(damages):
        led = TrustLedger(affect_params, trust_params)
        for _ in range(damages):
            led.apply("fresh", "contradiction_loss",
                      {"kind": "gate-leg-3-scar-setup"})
        x0 = led.state("fresh")["x"]
        tr = led.apply("fresh", "corroboration",
                       {"kind": "gate-leg-3-repair"})
        return led.state("fresh")["x"] - x0, tr
    d_fresh, tr_fresh = repair_delta(0)
    d_scar, tr_scar = repair_delta(2)
    results[3] = {"pass": bool(d_scar < d_fresh
                               and tr_scar["impedance_before"] == 2.0
                               and tr_scar["impulse_effective"]
                               == tr_fresh["impulse_effective"] / 2),
                  "measured": {"fresh_delta_x": d_fresh,
                               "scarred_delta_x": d_scar,
                               "scarred_impedance": 2.0,
                               "fresh_applied":
                                   tr_fresh["impulse_applied"],
                               "scarred_applied":
                                   tr_scar["impulse_applied"],
                               "scarred_effective":
                                   tr_scar["impulse_effective"]}}

    # Leg 4: the Journals between a clean source and the Index,
    # in value and in scar.
    results[4] = {"pass": bool(
        fh["x"] > jo["x"] > idx["x"]
        and jo["x"] - idx["x"] >= 0.05
        and fh["omega"] == 1.0 and jo["omega"] == 1.5
        and idx["omega"] == 2.0),
        "measured": {"family_history_x": fh["x"],
                     "journals_x": jo["x"], "index_x": idx["x"],
                     "journals_minus_index": jo["x"] - idx["x"],
                     "omegas": {"family_history": fh["omega"],
                                "journals": jo["omega"],
                                "index": idx["omega"]},
                     "trits": {
                         "family_history":
                             ledger.project(FAMILY_HISTORY)["trit"],
                         "journals": ledger.project(JOURNALS)["trit"],
                         "index": ledger.project(INDEX)["trit"]}}}

    # Leg 5: the replay is byte-identical across two runs.
    cores = []
    for _ in range(2):
        led2, ev2 = replay(record, affect_params, trust_params)
        core = {"events": ev2,
                "transitions": [t["canonical"]
                                for t in led2.transitions],
                "sources": led2.final_table()}
        cores.append(canonical(core))
    results[5] = {"pass": bool(cores[0] == cores[1]),
                  "measured": {"canonical_bytes": len(cores[0]),
                               "events": len(events),
                               "transitions": len(ledger.transitions)}}
    return results, ledger, events


# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------

def _load(record_path):
    affect_params = affect.load_parameters()
    trust_params = load_trust_parameters()
    record = json.loads(Path(record_path).read_text())
    return affect_params, trust_params, record


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("replay", "gate-run"):
        p = sub.add_parser(name)
        p.add_argument("--record", default=str(CHECK_RECORD))
        p.add_argument("--out", required=True)
        p.add_argument("--date", default="2026-12-03")
        if name == "gate-run":
            p.add_argument("--annotated-out", required=True)
            p.add_argument("--register", action="store_true")
    args = ap.parse_args(argv)

    # BL-33 H-C: this tool's --out (and gate-run's
    # --annotated-out) were never brought under the
    # write-guard — the BL-29 F-1 class: `--out <store>/
    # memories/mem_0.omni` overwrote the memory with the run
    # record, rc 0. The shared discipline now runs before
    # any write (and before the gate legs), for BOTH targets:
    # distill.out_refusal (store containment + inode
    # identity; each target's own record allowed by exact
    # path — BL-31 M1), the parent anchored and
    # identity-checked (BL-33 H-A), and each record written
    # as a fresh inode relative to its descriptor (BL-31
    # H1). Boundary (write-guard judge F2): this guard
    # protects the designated targets; an actor who can
    # already write inside the store itself is outside the
    # model.
    targets = [(args.out, RECORDS_DIR /
                f"source-trust-run-{args.date}.json")]
    if args.cmd == "gate-run":
        targets.append((args.annotated_out, ANNOTATED_RECORD))
    out_fds = {}
    for target, own in targets:
        refusal = distill.out_refusal(
            target, store_dir=STORE_DIR, allow_files=(own,))
        if refusal is not None:
            print(f"trust: --out {target!r} refused: "
                  f"{refusal}; refused before any write",
                  file=sys.stderr)
            return 2
        try:
            out_fds[target] = distill.anchor_out_dir(
                target, store_dir=STORE_DIR, allow_files=(own,))
        except OSError as e:
            print(f"trust: --out {target!r} refused: its "
                  f"parent directory cannot be anchored "
                  f"({e}); refused before any write",
                  file=sys.stderr)
            return 2
    out_fd = out_fds[args.out]
    annotated_fd = out_fds.get(
        getattr(args, "annotated_out", None))

    affect_params, trust_params, record = _load(args.record)
    rel_record = str(Path(args.record).resolve()
                     .relative_to(REPO.resolve())) \
        if Path(args.record).resolve().is_relative_to(REPO.resolve()) \
        else str(args.record)
    run_id = f"source-trust-run-{args.date}"

    if args.cmd == "replay":
        ledger, events = replay(record, affect_params, trust_params)
        run = build_run_record(ledger, events, rel_record,
                               args.date, run_id, record)
        distill.fresh_write_text(
            args.out, json.dumps(run, indent=1) + "\n",
            dir_fd=out_fd)
        print(f"trust replay: {len(events)} event(s), "
              f"{len(ledger.transitions)} transition(s), "
              f"{len(ledger.sources)} source(s) -> {args.out}")
        return 0

    # gate-run: legs first; nothing is written or registered
    # unless every leg passes (Increment 3's lesson).
    results, ledger, events = gate_legs(record, affect_params,
                                        trust_params)
    for leg in sorted(results):
        r = results[leg]
        print(f"leg {leg}: {'PASS' if r['pass'] else 'FAIL'} "
              f"{json.dumps(r['measured'], sort_keys=True)}")
    if not all(r["pass"] for r in results.values()):
        print("GATE REJECTED — no record written, nothing "
              "registered.")
        return 1
    run = build_run_record(ledger, events, rel_record, args.date,
                           run_id, record)
    run["gate"] = {str(leg): results[leg] for leg in sorted(results)}
    distill.fresh_write_text(
        args.out, json.dumps(run, indent=1) + "\n",
        dir_fd=out_fd)
    annotated = annotate_record(record, ledger)
    distill.fresh_write_text(
        args.annotated_out,
        json.dumps(annotated, indent=1) + "\n",
        dir_fd=annotated_fd)
    print(f"gate run record -> {args.out}")
    print(f"annotated check record -> {args.annotated_out}")
    if args.register:
        added = register_run(run, args.out)
        print(f"provenance: added {len(added)} node(s)")
        import provenance
        rc = provenance.cmd_verify()
        if rc != 0:
            print("GATE REJECTED — provenance verify failed after "
                  "registration.")
            return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
