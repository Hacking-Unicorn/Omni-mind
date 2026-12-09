#!/usr/bin/env python3
"""Formation traces — formation records its own surprise
(Increment 6 of the research-driven campaign, 2026-12-03).

Increment 5's consolidation scheduler went looking for a recorded
per-memory surprise/salience trace and measured that none exists:
Increment 3's gate computes the full surprise record at decision
time — the three components (shape / value / behavior), the
composite score, the projection threshold, the projection, the
decision — but on the formation path only the composite and the
projection were carried into the formation record. A formed
memory's own surprise, the number that admitted it, was not
persisted as a record bound to that memory, so consolidation fell
back to leave-one-out scores computed at schedule time for every
memory, forever.

This increment closes that gap at both ends:

  WRITE (store/surprise.py, form_gated): a successful gated
  formation persists its trace — the full decision record — as
  store/records/formation-trace-<mem>-<date>.json and registers a
  `formation-trace` node in the provenance DAG, bound to the
  memory by id (the node's `memory` field, its parents) and by
  content (the record carries the memory's SHA-256; the node
  carries the record's). Same transaction as the formation: one
  DAG write, one verify, the same rollback.

  READ (store/consolidate.py, score_memories): tier 1 now
  consults the DAG's formation-trace nodes first. The score is
  read from the cited record, never recomputed, and the schedule
  entry's recorded_trace cites the node and artifact consumed —
  per-memory tier labelling (origin: "recorded-trace" vs
  "computed-at-schedule-time") on mixed corpora, never silently
  blended. Increment 5's record-file search remains as fallback;
  the eight pre-trace memories' entries are byte-identical to
  the recorded schedule.

THE GATE (pre-registered; a failure on any leg rejects the
increment; no retuning after seeing results):

  1. trace persisted and bound — a new memory formed on a
     SCRATCH store through the surprise gate has its trace
     record on disk, bound to its identity (record's memory
     field and memory SHA-256; DAG node with the memory as
     parent, node's hash = the record's bytes), carrying the
     three components, the composite, the threshold, the
     projection and the decision — and the scratch DAG verifies.
  2. consolidation consumes the record — over that scratch
     store, the new memory's schedule entry is tier 1
     (origin "recorded-trace") citing the trace node, and the
     memory schedules by its recorded score; perturbing the
     recorded score in a throwaway copy moves the memory in the
     scheduled order accordingly (the scheduler reads the
     record, it does not recompute — a recomputation would be
     immune to the perturbation). The perturbed copy's DAG
     verify fails on the trace node: consumption follows the
     record, integrity is the DAG's verdict, and the two are
     not confused.
  3. history untouched — the eight existing memories still
     schedule via tier 2 exactly as Increment 5 measured: fresh
     score entries match the recorded schedule (origin, score,
     components, recorded-trace result) and a fresh pipeline's
     orders and both trajectories reproduce the recorded run.
  4. determinism — two full scratch sequences (decide, form,
     schedule, perturb) produce byte-identical canonical cores.
  5. provenance — every scratch DAG verifies end-to-end with
     its trace node; the official run record registers in the
     real DAG (on GATE PASSED only) and the real DAG verifies.
  6. no regression — consolidate.regression()'s battery at its
     recorded baselines (test_affect 5/6 with Increment 2's
     known state-sensitive provenance case as the sole failure;
     test_surprise 10/10; test_trust 16/16; golden_walk all-pass;
     conflicts 0/64; fact_conflicts record-identical) and
     Increment 5's own suite (test_consolidate) still green.

Usage:
  python3 formation_traces.py gate-run --out FILE [--register]

Environment: OMNIC / OMNI_DIR, same convention as distill.py.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
RECORDS_DIR = STORE_DIR / "records"
DAG_FILE = STORE_DIR / "provenance.json"
GATE_DATE = "2026-12-03"
RUN_ID = "formation-traces-run-2026-12-03"
SCHEDULE_RECORD = "consolidation-schedule-2026-12-03.json"
RUN_RECORD = "consolidation-run-2026-12-03.json"

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import consolidate  # noqa: E402
import distill  # noqa: E402
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)
import surprise  # noqa: E402

PERTURBED_SCORE = 0.0


def sha256(b):
    return surprise.sha256(b)


# ---------------------------------------------------------------------------
# The scratch sequence — decide, form, schedule, perturb.
# ---------------------------------------------------------------------------

def _dag_nodes(store_dir):
    dag = json.loads((Path(store_dir) / "provenance.json")
                     .read_text())
    return {a["id"]: a for a in dag["artifacts"]}


def _verify_full(store_dir):
    """provenance.py verify over store_dir, full output kept (the
    tamper leg needs the FAIL line, not just the tail)."""
    r = subprocess.run([sys.executable,
                        str(Path(store_dir) / "provenance.py"),
                        "verify"],
                       capture_output=True, text=True)
    return r.returncode == 0, r.stdout


def scratch_sequence():
    """One full run over a fresh scratch copy of the store:
    candidate B decided and formed through the surprise gate, the
    trace read back, the corpus scheduled, the trace perturbed in
    a throwaway copy and the corpus re-scheduled. Returns the
    evidence dict (legs 1, 2 and the scratch half of 5) plus a
    canonical core for the determinism leg. Both scratch roots
    are removed before returning."""
    omnic = distill.Omnic()
    ev = {}
    with tempfile.TemporaryDirectory(prefix="traces-seq-",
                                     dir=REPO) as td:
        root = Path(td)
        scratch = surprise.copy_store(root)
        model = surprise.family_model(scratch)
        b_text, b_spec = surprise.candidate_b(model["fam"])
        dec = surprise.decide(model, b_text, b_spec, omnic)
        form_rec, rc = surprise.form_gated(
            scratch, b_text, b_spec["name"], b_spec["value"], dec)
        mem_id = form_rec["candidate"]["id"]
        ev["mem_id"] = mem_id
        ev["decision"] = dec
        ev["formation"] = {k: v for k, v in form_rec.items()
                           if k != "candidate"}
        ev["formation_candidate_sha256"] = \
            form_rec.get("candidate", {}).get("sha256")

        # -- Leg 1: the trace record and its DAG node ------------
        trace_name = surprise.trace_record_name(mem_id, GATE_DATE)
        trace_path = scratch / "records" / trace_name
        trace = json.loads(trace_path.read_text()) \
            if trace_path.exists() else None
        nodes = _dag_nodes(scratch)
        node = nodes.get(surprise.trace_node_id(mem_id))
        mem_bytes = (scratch / "memories" / f"{mem_id}.omni") \
            .read_bytes()
        ok, out = _verify_full(scratch)
        leg1 = {
            "formed_rc": rc,
            "formation_verdict": form_rec.get("verdict"),
            "trace_record_exists": trace is not None,
            "trace_format": trace.get("format") if trace else None,
            "trace_memory_field": trace.get("memory")
                                  if trace else None,
            "trace_memory_sha256_matches":
                trace is not None
                and trace.get("memory_sha256") == sha256(mem_bytes),
            "components_match_decision":
                trace is not None and trace.get("components") == {
                    "shape_error": dec["score"]["shape_error"],
                    "value_error": dec["score"]["value_error"],
                    "behavior_error":
                        dec["score"]["behavior_error"]},
            "score_matches_decision":
                trace is not None
                and trace.get("surprise_score")
                == dec["score"]["score"],
            "threshold_matches_projection":
                trace is not None and trace.get("threshold")
                == dec["affect"]["projection"]["outer_threshold"],
            "projection_matches_decision":
                trace is not None and trace.get("projection")
                == dec["affect"]["projection"],
            "decision_recorded": trace.get("decision")
                                 if trace else None,
            "node_present": node is not None,
            "node_kind": node.get("kind") if node else None,
            "node_memory_field": node.get("memory")
                                 if node else None,
            "node_parents": node.get("parents") if node else None,
            "node_hash_is_record_bytes":
                node is not None and trace_path.exists()
                and node.get("sha256")
                == sha256(trace_path.read_bytes()),
            "scratch_dag_verify": {"pass": ok,
                                   "nodes": len(nodes)}}
        leg1["pass"] = all([
            rc == 0, form_rec.get("verdict") == "FORMED",
            leg1["trace_record_exists"],
            leg1["trace_format"] == surprise.TRACE_FORMAT,
            leg1["trace_memory_field"] == mem_id,
            leg1["trace_memory_sha256_matches"],
            leg1["components_match_decision"],
            leg1["score_matches_decision"],
            leg1["threshold_matches_projection"],
            leg1["projection_matches_decision"],
            leg1["decision_recorded"] == "FORM",
            leg1["node_present"],
            leg1["node_kind"] == "formation-trace",
            leg1["node_memory_field"] == mem_id,
            leg1["node_parents"] is not None
            and mem_id in leg1["node_parents"]
            and f"surprise-formation-{mem_id}"
            in leg1["node_parents"],
            leg1["node_hash_is_record_bytes"], ok])
        ev["leg1_trace_persisted"] = leg1
        ev["trace_record"] = trace

        # -- Leg 2: consolidation consumes the record ------------
        entries = consolidate.score_memories(scratch, omnic)
        insertion = consolidate.insertion_order(scratch)
        orders = consolidate.build_schedule(entries, insertion)
        by_id = {e["memory"]: e for e in entries}
        entry = by_id[mem_id]
        pos_before = orders["scheduled"].index(mem_id)
        leg2 = {
            "entry_origin": entry["origin"],
            "entry_score": entry["score"],
            "entry_cites_node":
                entry["recorded_trace"].get("node"),
            "entry_cites_artifact":
                entry["recorded_trace"].get("artifact"),
            "tier_labels": {e["memory"]: e["origin"]
                            for e in entries},
            "scheduled_order": orders["scheduled"],
            "control_order": orders["control"],
            "new_memory_position": pos_before}

        # Perturb the recorded score in a throwaway copy: the
        # scheduler must follow the record (position moves), and
        # the copy's DAG must call the tampering by name.
        with tempfile.TemporaryDirectory(prefix="traces-perturb-",
                                         dir=REPO) as td2:
            root2 = Path(td2)
            for child in root.iterdir():
                if child.is_dir():
                    shutil.copytree(child, root2 / child.name)
                else:
                    shutil.copy(child, root2 / child.name)
            pstore = root2 / "store"
            ptrace_path = pstore / "records" / trace_name
            ptrace = json.loads(ptrace_path.read_text())
            ptrace["surprise_score"] = PERTURBED_SCORE
            ptrace_path.write_text(json.dumps(ptrace, indent=1)
                                   + "\n")
            pentries = consolidate.score_memories(pstore, omnic)
            pinsertion = consolidate.insertion_order(pstore)
            porders = consolidate.build_schedule(pentries,
                                                 pinsertion)
            pby_id = {e["memory"]: e for e in pentries}
            pok, pout = _verify_full(pstore)
            leg2.update({
                "perturbed_score": PERTURBED_SCORE,
                "perturbed_entry_score":
                    pby_id[mem_id]["score"],
                "perturbed_entry_origin":
                    pby_id[mem_id]["origin"],
                "perturbed_scheduled_order":
                    porders["scheduled"],
                "perturbed_position":
                    porders["scheduled"].index(mem_id),
                "order_changed":
                    porders["scheduled"] != orders["scheduled"],
                "perturbed_dag_verify_pass": pok,
                "perturbed_dag_names_trace_node":
                    f"FAIL {surprise.trace_node_id(mem_id)}"
                    in pout})
        leg2["pass"] = all([
            leg2["entry_origin"] == "recorded-trace",
            leg2["entry_score"] == dec["score"]["score"],
            leg2["entry_cites_node"]
            == surprise.trace_node_id(mem_id),
            leg2["entry_cites_artifact"]
            == f"store/records/{trace_name}",
            pos_before == 0,
            leg2["perturbed_entry_score"] == PERTURBED_SCORE,
            leg2["perturbed_entry_origin"] == "recorded-trace",
            leg2["order_changed"],
            leg2["perturbed_position"] > pos_before,
            not leg2["perturbed_dag_verify_pass"],
            leg2["perturbed_dag_names_trace_node"]])
        ev["leg2_consumption"] = leg2
        ev["leg5_scratch_dag"] = {
            "verify_pass": leg1["scratch_dag_verify"]["pass"],
            "node_count": leg1["scratch_dag_verify"]["nodes"],
            "trace_node_present": leg1["node_present"],
            "pass": leg1["scratch_dag_verify"]["pass"]
                    and leg1["node_present"]}

        # -- Canonical core (leg 4) -------------------------------
        ev["core"] = affect.canonical({
            "decision": {"score": dec["score"],
                         "affect": dec["affect"],
                         "decision": dec["decision"]},
            "formation": ev["formation"],
            "trace_record": trace,
            "schedule": {
                "entries": [
                    {"memory": e["memory"], "origin": e["origin"],
                     "score": e["score"],
                     "recorded_trace": e["recorded_trace"]}
                    for e in entries],
                "scheduled_order": orders["scheduled"],
                "control_order": orders["control"]},
            "perturbed": {
                "entry_score": leg2["perturbed_entry_score"],
                "scheduled_order":
                    leg2["perturbed_scheduled_order"]},
            "dag_node_count":
                leg1["scratch_dag_verify"]["nodes"]})
    return ev


# ---------------------------------------------------------------------------
# Leg 3 — history untouched: the eight pre-trace memories.
# ---------------------------------------------------------------------------

_ENTRY_KEYS = ("memory", "value", "origin", "score", "components",
               "recorded_trace", "leave_one_out")
_STEP_KEYS = ("k", "prefix", "tokens_before", "tokens_after",
              "delta_mdl_nats", "soundness_all_pass",
              "regression_all_pass", "verdict")


def _entry_view(e):
    return {k: e.get(k) for k in _ENTRY_KEYS}


def _step_view(s):
    return {k: s[k] for k in _STEP_KEYS}


def leg3_reproduction():
    """Fresh scores over the REAL store vs the recorded schedule;
    a fresh pipeline over a scratch copy vs the recorded run's
    trajectories."""
    omnic = distill.Omnic()
    committed_sched = json.loads(
        (RECORDS_DIR / SCHEDULE_RECORD).read_text())
    committed_run = json.loads(
        (RECORDS_DIR / RUN_RECORD).read_text())
    fresh = consolidate.score_memories(STORE_DIR, omnic)
    insertion = consolidate.insertion_order(STORE_DIR)
    orders = consolidate.build_schedule(fresh, insertion)
    entries_match = [_entry_view(e) for e in fresh] == \
        [_entry_view(e) for e in committed_sched["scores"]]
    leg = {"fresh_entries_match_recorded": entries_match,
           "all_tier2": all(e["origin"]
                            == "computed-at-schedule-time"
                            for e in fresh),
           "no_trace_found": all(
               not e["recorded_trace"]["found"] for e in fresh),
           "scheduled_order_matches":
               orders["scheduled"]
               == committed_sched["scheduled_order"],
           "control_order_matches":
               orders["control"] == committed_sched["control_order"],
           "insertion_order_matches":
               insertion == committed_sched["insertion_order"]}
    with tempfile.TemporaryDirectory(prefix="traces-leg3-",
                                     dir=REPO) as td:
        root = Path(td)
        sstore = surprise.copy_store(root)
        work = root / "work"
        work.mkdir()
        pipe = consolidate.run_pipeline(sstore, work)
        traj_match = all(
            [_step_view(s) for s in pipe["trajectories"][lab]]
            == [_step_view(s)
                for s in committed_run["trajectories"][lab]]
            for lab in ("scheduled", "control"))
        leg["pipeline_scores_match"] = \
            [_entry_view(e) for e in pipe["scores"]] == \
            [_entry_view(e) for e in committed_sched["scores"]]
        leg["pipeline_orders_match"] = \
            pipe["scheduled_order"] \
            == committed_sched["scheduled_order"] and \
            pipe["control_order"] == committed_sched["control_order"]
        leg["trajectories_match_recorded"] = traj_match
    leg["pass"] = all(leg.values())
    return leg


# ---------------------------------------------------------------------------
# Leg 6 — no regression (the shell battery).
# ---------------------------------------------------------------------------

def _run_suite_file(name):
    r = subprocess.run(
        [sys.executable, str(STORE_DIR / "tests" / f"{name}.py")],
        capture_output=True, text=True)
    import re
    m = re.search(r"Ran (\d+) tests", r.stderr)
    fails = sorted(re.findall(r"^FAIL: (\S+)", r.stderr, re.M))
    return {"ran": int(m.group(1)) if m else None,
            "failures": fails, "returncode": r.returncode}


def leg6_regression():
    ev = dict(consolidate.regression(STORE_DIR))
    tc = _run_suite_file("test_consolidate")
    ev["test_consolidate"] = {
        **tc, "baseline": {"ran": 12, "failures": []},
        "pass": tc["ran"] == 12 and tc["failures"] == []}
    ev["pass"] = all(v["pass"] for v in ev.values()
                     if isinstance(v, dict) and "pass" in v)
    return ev


# ---------------------------------------------------------------------------
# The official gate run.
# ---------------------------------------------------------------------------

def gate_run(out_path, register=False, out_fd=None):
    seq_a = scratch_sequence()
    seq_b = scratch_sequence()
    leg4 = {"cores_byte_identical": seq_a["core"] == seq_b["core"]}
    leg4["pass"] = leg4["cores_byte_identical"]
    leg3 = leg3_reproduction()
    leg6 = leg6_regression()

    leg5 = {"scratch_dags": [seq_a["leg5_scratch_dag"],
                             seq_b["leg5_scratch_dag"]],
            "note": "the run-record node is appended to the real "
                    "DAG only on GATE PASSED (below); the final "
                    "real-DAG verify is asserted by the CLI after "
                    "registration, as in Increment 5's gate run"}
    leg5["pass"] = all(s["pass"] for s in leg5["scratch_dags"])

    record = {"format": "omni-mind-formation-traces-run/1",
              "id": RUN_ID, "date": GATE_DATE,
              "tool": "store/formation_traces.py",
              "design": "gated formation persists its full "
                        "surprise decision as a formation-trace "
                        "record + DAG node; consolidation tier 1 "
                        "reads traces from the DAG, citing the "
                        "node consumed; Increment 5's fallback "
                        "search and all tier-2 entries unchanged",
              "leg1_trace_persisted": seq_a["leg1_trace_persisted"],
              "leg2_consumption": seq_a["leg2_consumption"],
              "leg3_history_untouched": leg3,
              "leg4_determinism": leg4,
              "leg5_provenance": leg5,
              "leg6_no_regression": leg6}
    record["verdict"] = (
        "GATE PASSED" if all([seq_a["leg1_trace_persisted"]["pass"],
                              seq_a["leg2_consumption"]["pass"],
                              leg3["pass"], leg4["pass"],
                              leg5["pass"], leg6["pass"]])
        else "GATE FAILED — increment REJECTED")
    out_path = Path(out_path)
    if out_fd is not None:
        # BL-33 H-C: the record is written as a fresh inode
        # relative to the parent descriptor main anchored
        # after the refusal — never a plain write through
        # whatever entry sits at the spelled path (BL-31 H1).
        distill.fresh_write_text(
            out_path, json.dumps(record, indent=1) + "\n",
            dir_fd=out_fd)
    else:
        # Rung 4 (BL-35 F-A2 Tier B): the unanchored fallback
        # is gone. A caller that supplies no anchored
        # descriptor gets a refusal, not a bare write — the
        # CLI (main, below) always anchors, so this fires
        # only for a direct programmatic caller who skipped
        # the discipline.
        raise ValueError(
            "formation_traces.gate_run: no anchored out_fd "
            "supplied; refusing the unanchored record write "
            f"to {out_path} (rung 4)")
    print(f"formation traces gate run: {record['verdict']} "
          f"-> {out_path}")
    if register and record["verdict"].startswith("GATE PASSED"):
        # LOCKED MERGE (BL-34 F-3): the presence check and the
        # append are one locked operation
        # (provenance.append_artifacts). The pre-rung-3 shape
        # read the DAG, appended in memory, and wrote it back
        # with an unconditional write_text — the last of the
        # nine writers Red's F-3 class named.
        node = {
            "artifact": {"file": "store/records/"
                                 + out_path.name},
            "id": RUN_ID,
            "kind": "formation-traces-run-record",
            "parents": ["surprise-gate-2026-12-03",
                        "consolidation-run-2026-12-03"],
            "produced_by": {"date": GATE_DATE, "run": RUN_ID,
                            "tool": "store/"
                                      "formation_traces.py"},
            "sha256": sha256(out_path.read_bytes()),
            "verdict": {"reading": record["verdict"]}}
        added = provenance.append_artifacts(STORE_DIR, [node])
        if added:
            ok, msg = surprise._provenance_verify(STORE_DIR)
            print(f"provenance: registered {RUN_ID}; "
                  f"verify: {msg}")
            if not ok:
                return 1
    elif register:
        print("provenance: not registered (gate did not pass)")
    return 0 if record["verdict"].startswith("GATE PASSED") else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("gate-run")
    s1.add_argument("--out", required=True)
    s1.add_argument("--register", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "gate-run":
        # BL-33 H-C: this tool's --out was never brought
        # under the write-guard — the BL-29 F-1 class (the
        # plain write_text at the end of gate_run): `--out
        # <store>/memories/mem_0.omni` would overwrite the
        # memory with the gate record. The shared discipline
        # runs before the gate: distill.out_refusal (store
        # containment + inode identity; this tool's own run
        # record allowed by exact path — BL-31 M1), the
        # parent anchored and identity-checked (BL-33 H-A),
        # and the record written fresh relative to the
        # descriptor (BL-31 H1). Boundary (write-guard judge
        # F2): this guard protects the designated --out
        # target; an actor who can already write inside the
        # store itself is outside the model.
        own_record = RECORDS_DIR / f"{RUN_ID}.json"
        refusal = distill.out_refusal(
            args.out, store_dir=STORE_DIR,
            allow_files=(own_record,))
        if refusal is not None:
            print(f"formation_traces: --out {args.out!r} "
                  f"refused: {refusal}; refused before any "
                  f"write", file=sys.stderr)
            return 2
        try:
            out_fd = distill.anchor_out_dir(
                args.out, store_dir=STORE_DIR,
                allow_files=(own_record,))
        except OSError as e:
            print(f"formation_traces: --out {args.out!r} "
                  f"refused: its parent directory cannot be "
                  f"anchored ({e}); refused before any write",
                  file=sys.stderr)
            return 2
        return gate_run(Path(args.out), register=args.register,
                        out_fd=out_fd)
    return 2


if __name__ == "__main__":
    sys.exit(main())
