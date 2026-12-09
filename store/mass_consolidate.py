#!/usr/bin/env python3
"""Mass consolidation — a savings-ordered schedule against both
prior orders on the subtree corpus (2026-12-03).

The subtree consolidation test measured that replay order moves
the delta-MDL trajectory on its heterogeneous 5-program corpus
(savings {53, 70, 203}; subtrees neuron/pid_output/spread_of) —
but its registered surprise-first order TIED insertion order on
adoption point (k=2 both) and TRAILED by 1,597.01 nats at k=2,
because the control front-loads both agent programs and unlocks
all three shared subtrees at once. The diagnosis recorded in
its report: the tier-2 surprise score measures a member's
IDIOSYNCRASY (how unpredictable it is to the family), not its
SHARED MASS (how much reusable structure its inclusion
unlocks). This module runs the named open question under the
frozen definition in store/mass-consolidate-parameters.json:

  THE ONE VARIABLE is the scheduler's ordering key: per-instance
  distill savings (shared mass), descending, ties by insertion
  order. Everything else — corpus, savings measurement, the
  surprise order and insertion control (re-run identically and
  checked against the subtree record's frozen trajectories),
  candidate construction, gate arithmetic, soundness discipline,
  trajectory computation — is the subtree run's, reused by
  import from store/subtree_consolidate.py, not reimplemented.

The scheduler adopts nothing; the distill gate (delta-MDL > 4
nats AND 100% soundness) remains the only adoption judge. This
module does NOT change store/consolidate.py's default ordering
key; its design conclusion is a recommendation with evidence,
recorded in the results report.

NEVER-FORGET (BL-30 N-2): the corpus is the subtree run's,
whose scan includes store/memories, so a stored memory can be
a corpus member under any of the three orders. A member that
is a marked memory (store/importance.py) is dropped from all
three orders — measurement (savings, scores) still covers it;
selection never does — and the exemption is recorded in the
schedule and run records, through the same shared machinery
the other drivers use. This driver was marker-blind until
this rung. The marker read is STRICT (BL-30 N-4): an
undeterminable marker state refuses the run. Threat-model
boundary, as at every guard in this codebase: the guards
protect the designated targets (the orders built here, the
--out record); an actor who can already write inside the
store itself is outside the model.

Usage:
  python3 mass_consolidate.py scan
  python3 mass_consolidate.py schedule
  python3 mass_consolidate.py regression
  python3 mass_consolidate.py gate-run --out FILE [--register]

Environment: OMNIC / OMNI_DIR, same convention as distill.py.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
PARAMS_FILE = STORE_DIR / "mass-consolidate-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
RECORDS_DIR = STORE_DIR / "records"
SUBTREE_RUN_RECORD = RECORDS_DIR / \
    "subtree-consolidation-run-2026-12-03.json"
GATE_DATE = "2026-12-03"
RUN_ID = "mass-consolidation-run-2026-12-03"
SCHEDULE_ID = "mass-consolidation-schedule-2026-12-03"
PARAMS_ID = "mass-consolidation-parameters-v1"
LABELS = ("mass", "scheduled", "control")

sys.path.insert(0, str(STORE_DIR))
import distill  # noqa: E402
import importance  # noqa: E402  (the never-forget marker, BL-30 N-2)
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)
import subtree_consolidate as sc  # noqa: E402

NATS_PER_WORD = sc.NATS_PER_WORD
DELTA_MDL_GATE = sc.DELTA_MDL_GATE
sha256 = sc.sha256

FROZEN_SAVINGS = {"programs/mlp.omni": 53,
                  "mode63/mlp_tuned.omni": 53,
                  "programs/pid_sim.omni": 70,
                  "programs/agent.omni": 203,
                  "programs/agent2.omni": 203,
                  "programs/mlp11.omni": 124,
                  "programs/mlp11t.omni": 71,
                  "programs/mlp11x2.omni": 53,
                  "programs/mlp2l.omni": 53,
                  "programs/mlp5.omni": 53,
                  "programs/mlp7.omni": 53}
FROZEN_FINAL = 7796.519486938265


def load_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


def frozen_reference():
    rec = json.loads(SUBTREE_RUN_RECORD.read_text())
    return {
        "scheduled_order": rec["scheduled_order"],
        "control_order": rec["control_order"],
        "scheduled_delta_mdl_nats":
        [s["delta_mdl_nats"] for s in rec["trajectories"]
         ["scheduled"]],
        "control_delta_mdl_nats":
        [s["delta_mdl_nats"] for s in rec["trajectories"]
         ["control"]],
        "final_delta_mdl_nats":
        rec["trajectories"]["control"][-1]["delta_mdl_nats"]}


# ---------------------------------------------------------------------------
# The one variable — the mass order.
# ---------------------------------------------------------------------------

def build_mass_order(savings_rows, insertion):
    """Members sorted by per-instance saving DESCENDING; ties
    break by insertion order (Increment 5's tie convention)."""
    sav = {r["member"]: r["saving"] for r in savings_rows}
    pos = {rel: n for n, rel in enumerate(insertion)}
    return sorted(insertion,
                  key=lambda rel: (-sav[rel], pos[rel]))


def build_all_orders(scan, defs):
    """Savings, scores, and the three orders. The surprise
    (scheduled) and insertion (control) orders are the subtree
    module's own constructions, unchanged."""
    savings = sc.savings_table(scan, defs)
    entries = sc.score_members(scan)
    insertion, git_rows = sc.insertion_order(scan)
    orders_sc = sc.build_orders(entries, insertion)
    orders = {"mass": build_mass_order(savings, insertion),
              "scheduled": orders_sc["scheduled"],
              "control": orders_sc["control"]}
    return savings, entries, insertion, git_rows, orders


# ---------------------------------------------------------------------------
# Replay — the subtree run's replay, with this increment's record
# format and ids. Construction, accounting, and soundness are
# sc.build_candidate / sc.check_program / the baseline's measured
# goldens, reused verbatim.
# ---------------------------------------------------------------------------

def replay(scan, order, omnic, defs, work_root, label, baseline):
    work_root = Path(work_root)
    steps, raw = [], {}
    tokens_before = sum(scan["artifacts"][rel]["tokens"]
                        for rel in scan["corpus"])
    for k in range(1, len(order) + 1):
        prefix = order[:k]
        cand = sc.build_candidate(scan, prefix, defs)
        cdir = work_root / f"{label}-k{k}-candidate"
        cdir.mkdir(parents=True, exist_ok=True)
        for name, a in cand["abstractions"].items():
            (cdir / f"{name}.omni").write_text(a["text"])
        for rel, rw in cand["rewritten"].items():
            (cdir / Path(rel).name).write_text(rw["text"])
        tokens_after = sum(
            scan["artifacts"][rel]["tokens"]
            for rel in scan["corpus"] if rel not in prefix) \
            + sum(rw["tokens"] for rw in cand["rewritten"].values()) \
            + sum(a["tokens"] for a in cand["abstractions"].values())
        dmdl = (tokens_before - tokens_after) * NATS_PER_WORD
        checks = {}
        for name, a in cand["abstractions"].items():
            c = omnic.compile(cdir / f"{name}.omni",
                              cdir / f"{name}.omni_bc")
            checks[f"abstraction:{name}"] = {
                "compile_exit": c["exit"], "runs": [],
                "pass": c["exit"] == 0}
        for rel in prefix:
            rw = cand["rewritten"][rel]
            goldens = baseline[rel]["measured_goldens"]
            checks[f"member:{rel}"] = sc.check_program(
                omnic, cdir / Path(rel).name, goldens,
                cdir / f"{Path(rel).stem}.omni_bc")
        sound = all(c["pass"] for c in checks.values())
        verdict = 1 if (dmdl > DELTA_MDL_GATE and sound) else -1
        rec = {
            "format": "omni-mind-mass-consolidation-step/1",
            "id": f"mass-consolidation-replay-{label}-k{k}-"
                  f"{GATE_DATE}",
            "date": GATE_DATE, "label": label, "k": k,
            "prefix": prefix,
            "extractable_subtrees": cand["extractable"],
            "donors": {n: a["donor"] for n, a in
                       cand["abstractions"].items()},
            "abstraction_tokens": {n: a["tokens"] for n, a in
                                   cand["abstractions"].items()},
            "rewritten_tokens": {rel: rw["tokens"] for rel, rw in
                                 cand["rewritten"].items()},
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "delta_mdl_nats": dmdl,
            "soundness_all_pass": sound,
            "soundness_checks": checks,
            "baseline_all_pass": all(b["pass"]
                                     for b in baseline.values()),
            "verdict": verdict,
            "abstraction_sources": {n: a["text"] for n, a in
                                    cand["abstractions"].items()},
            "rewritten_sources": {rel: rw["text"] for rel, rw in
                                  cand["rewritten"].items()}}
        out_file = work_root / f"{label}-k{k}.json"
        out_file.write_text(json.dumps(rec, indent=1) + "\n")
        raw[k] = rec
        steps.append({
            "k": k, "prefix": prefix,
            "extractable_subtrees": cand["extractable"],
            "donors": {n: a["donor"] for n, a in
                       cand["abstractions"].items()},
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "delta_mdl_nats": dmdl,
            "soundness_all_pass": sound,
            "verdict": verdict,
            "record_sha256": sha256(out_file.read_bytes())})
    return steps, raw


def run_pipeline(work_root):
    """Scan -> savings -> scores -> three orders -> baseline ->
    three replays. Canonical core: no absolute paths, no clocks
    — two runs over the same repo state with the same work_root
    produce byte-identical canonical serializations."""
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    omnic = distill.Omnic()
    defs = sc.std_definitions(omnic)
    scan = sc.scan_corpus()
    savings, entries, insertion, git_rows, orders = \
        build_all_orders(scan, defs)
    # Never-forget (BL-30 N-2): a corpus member that is a
    # marked memory is exempt from replacement — dropped from
    # all three orders, the exemption recorded below; savings
    # and scores still measure it. The shared strict reader
    # raises ImportanceUndetermined on an undeterminable
    # marker state (BL-30 N-4), and the run refuses. With no
    # marked member the orders are exactly the pre-guard
    # orders and the record gains no key.
    exempt = importance.exempt_members(STORE_DIR, scan["corpus"])
    if exempt:
        orders = {label: [m for m in order if m not in exempt]
                  for label, order in orders.items()}
    baseline = sc.baseline_soundness(scan, omnic, work_root)
    trajectories = {}
    for label in LABELS:
        steps, _ = replay(scan, orders[label], omnic, defs,
                          work_root, label, baseline)
        trajectories[label] = steps
    scan_record = {
        "subtrees": {n: {k: v for k, v in s.items()
                         if k != "identity"}
                     for n, s in scan["subtrees"].items()},
        "corpus": scan["corpus"],
        "artifact_tokens": {rel: scan["artifacts"][rel]["tokens"]
                            for rel in scan["corpus"]},
        "artifact_sha256": {rel: scan["artifacts"][rel]["sha256"]
                            for rel in scan["corpus"]}}
    out = {"scan": scan_record, "savings": savings,
           "scores": entries, "insertion_order": insertion,
           "git_entry": git_rows, "orders": orders,
           "baseline_soundness": baseline,
           "trajectories": trajectories}
    if exempt:
        out["never_forget_exempt"] = exempt
    return out


def canonical_core(pipe):
    return sc.canonical_core(pipe)


adoption_point = sc.adoption_point


# ---------------------------------------------------------------------------
# Provenance registration.
# ---------------------------------------------------------------------------

def _rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


def step_node_id(label, k):
    return f"mass-consolidation-replay-{label}-k{k}-{GATE_DATE}"


def register_nodes(schedule_record, trajectories, schedule_path,
                   step_files, dag_path=DAG_FILE,
                   params_path=PARAMS_FILE):
    """Append the parameters, schedule, and replay-step nodes
    (idempotent). step_files maps (label, k) -> the raw step
    record file. Returns the list of node ids added.

    The append is a LOCKED MERGE (BL-34 F-3): nodes are built
    locally, then provenance.append_artifacts merges them
    under dag_lock from a fresh read. The pre-rung-3 shape
    (read, mutate in memory, unconditional write_text) could
    silently erase a concurrent writer's append — including
    a never-forget marking."""
    nodes_out = []

    def add(node, artifact_bytes):
        node["sha256"] = sha256(artifact_bytes)
        nodes_out.append(node)

    produced = {"date": GATE_DATE, "run": RUN_ID,
                "tool": "store/mass_consolidate.py"}
    add({"id": PARAMS_ID, "kind": "mass-consolidation-parameters",
         "artifact": {"file": _rel(params_path)}, "parents": [],
         "produced_by": {"date": GATE_DATE,
                         "run": "mass-consolidation-increment",
                         "tool": "store/mass_consolidate.py"},
         "note": "The one variable (ordering key = per-instance "
                 "distill savings, descending), the frozen "
                 "savings table and reference trajectories, and "
                 "the seven pre-registered gate legs for the "
                 "mass consolidation test. Design parameters; "
                 "not measurements."},
        Path(params_path).read_bytes())

    add({"id": SCHEDULE_ID, "kind": "mass-consolidation-schedule",
         "artifact": {"file": _rel(schedule_path)},
         "parents": [PARAMS_ID, sc.SCHEDULE_ID, sc.RUN_ID],
         "produced_by": produced,
         "note": "The frozen corpus and its re-measured savings "
                 "table, every member's tier-2 score, and the "
                 "three replay orders (mass: savings descending; "
                 "scheduled: leave-one-out subtree prediction "
                 "error, descending; control: git insertion "
                 "order)."},
        Path(schedule_path).read_bytes())

    for (label, k), path in sorted(step_files.items()):
        step = next(s for s in trajectories[label] if s["k"] == k)
        add({"id": step_node_id(label, k),
             "kind": "mass-consolidation-replay-step",
             "artifact": {"file": _rel(path)},
             "parents": [SCHEDULE_ID], "produced_by": produced,
             "note": f"{label} replay, prefix k={k} "
                     f"({' + '.join(step['prefix'])}): delta-MDL "
                     f"{step['delta_mdl_nats']:.4f} nats, "
                     f"soundness "
                     f"{'PASS' if step['soundness_all_pass'] else 'FAIL'}, "
                     f"verdict {step['verdict']}"},
            Path(path).read_bytes())

    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def register_run_record(record_path, dag_path=DAG_FILE):
    """Append the run-record node (parents: the schedule and
    every replay step). Idempotent. Returns added ids.

    LOCKED MERGE (BL-34 F-3): the step ids are read from the
    DAG, so the read and the append are one locked operation
    (provenance.update_dag) — the parents are computed from
    the fresh DAG under the lock, not from a stale snapshot."""
    node = {
        "id": RUN_ID, "kind": "mass-consolidation-run-record",
        "artifact": {"file": _rel(record_path)},
        "produced_by": {"date": GATE_DATE, "run": RUN_ID,
                        "tool": "store/mass_consolidate.py"},
        "sha256": sha256(Path(record_path).read_bytes()),
        "verdict": {"reading": "see record"}}

    def _merge(dag):
        if RUN_ID in {a["id"] for a in dag["artifacts"]}:
            return []
        step_ids = [a["id"] for a in dag["artifacts"]
                    if a["kind"]
                    == "mass-consolidation-replay-step"]
        node["parents"] = [SCHEDULE_ID] + step_ids
        dag["artifacts"].append(node)
        return [RUN_ID]

    return provenance.update_dag(Path(dag_path).parent, _merge)


# ---------------------------------------------------------------------------
# Leg 7 — no regression. The suites/surfaces portion is the
# subtree module's regression (its recorded baseline equals the
# current recorded state — the subtree run's leg 6 measured its
# surfaces identical to that baseline); the formation-traces
# scratch-count delta is measured here against the CURRENT
# baseline of 111 nodes (98 at the subtree branch point + the
# subtree registration's 13 in the completed state; Amendment 1
# in the parameters — the subtree report's 110 was a
# mid-registration snapshot, proven by rewind measurement).
# ---------------------------------------------------------------------------

SCRATCH_BASELINE = 111


def regression(store_dir=STORE_DIR):
    return sc.regression(store_dir)


def scratch_node_count():
    return sc.scratch_node_count()


# ---------------------------------------------------------------------------
# The gate run.
# ---------------------------------------------------------------------------

def gate_run(out_path, register=False, out_fd=None):
    params = load_parameters()
    ref = frozen_reference()

    # Leg 1 first, and it gates everything: re-measure the
    # savings table before any replay. On disagreement, stop.
    omnic = distill.Omnic()
    defs = sc.std_definitions(omnic)
    scan = sc.scan_corpus()
    savings_rows = sc.savings_table(scan, defs)
    measured_savings = {r["member"]: r["saving"]
                        for r in savings_rows}
    leg1 = {"frozen_savings": FROZEN_SAVINGS,
            "measured_savings": measured_savings,
            "pass": measured_savings == FROZEN_SAVINGS}
    if not leg1["pass"]:
        record = {"format": "omni-mind-mass-consolidation-run/1",
                  "id": RUN_ID, "date": GATE_DATE,
                  "tool": "store/mass_consolidate.py",
                  "leg1_frozen_savings": leg1,
                  "verdict": "DISCREPANCY — frozen savings table "
                             "not reproduced; run stopped, no "
                             "further leg claimed"}
        out_path = Path(out_path)
        distill.fresh_write_text(out_path,
                                 json.dumps(record, indent=1)
                                 + "\n", dir_fd=out_fd)
        print(f"mass consolidation gate run: {record['verdict']} "
              f"-> {out_path}")
        return 1

    work_root = REPO / "mass-consolidation-work"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    pipe_a = run_pipeline(work_root)
    # Write guard (race rung 4, BL-35 F-A2 Tier B — the copy
    # channel): the step records land in records/ FRESH
    # relative to an anchored records/ descriptor, never
    # copied through whatever entry sits at the destination
    # name (see consolidate.py).
    rec_fd = distill.anchor_dir(RECORDS_DIR)
    step_files = {}
    for label in LABELS:
        for s in pipe_a["trajectories"][label]:
            src = work_root / f"{label}-k{s['k']}.json"
            dst = RECORDS_DIR / \
                f"mass-consolidation-replay-{label}-k{s['k']}" \
                f"-{GATE_DATE}.json"
            distill.fresh_write_bytes(dst, src.read_bytes(),
                                      dir_fd=rec_fd)
            step_files[(label, s["k"])] = dst
    os.close(rec_fd)

    # Leg 5 — determinism: run B over the same repo state with
    # the same work root (wiped between runs).
    for p in work_root.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    pipe_b = run_pipeline(work_root)
    leg5 = {"cores_byte_identical":
            canonical_core(pipe_a) == canonical_core(pipe_b),
            "raw_record_hashes_identical":
            [s["record_sha256"] for lab in LABELS
             for s in pipe_a["trajectories"][lab]]
            == [s["record_sha256"] for lab in LABELS
                for s in pipe_b["trajectories"][lab]]}
    leg5["pass"] = leg5["cores_byte_identical"] and \
        leg5["raw_record_hashes_identical"]
    shutil.rmtree(work_root)

    # Leg 2 — three trajectories; the surprise and insertion
    # orders re-run identically and checked against the frozen
    # reference from the subtree record.
    traj = {lab: [s["delta_mdl_nats"]
                  for s in pipe_a["trajectories"][lab]]
            for lab in LABELS}
    leg2 = {"orders": pipe_a["orders"],
            "trajectories": traj,
            "scheduled_reproduces_frozen":
            traj["scheduled"] == ref["scheduled_delta_mdl_nats"]
            and pipe_a["orders"]["scheduled"]
            == ref["scheduled_order"],
            "control_reproduces_frozen":
            traj["control"] == ref["control_delta_mdl_nats"]
            and pipe_a["orders"]["control"] == ref["control_order"]}
    leg2["pass"] = leg2["scheduled_reproduces_frozen"] and \
        leg2["control_reproduces_frozen"]

    # Leg 3 — adoption point and the k=2 contest.
    adopt = {lab: adoption_point(pipe_a["trajectories"][lab])
             for lab in LABELS}

    def no_later(a, b):
        if a is None and b is None:
            return True
        if a is None:
            return False
        if b is None:
            return True
        return a <= b

    leg3 = {"adoption_points": adopt,
            "delta_mdl_at_k2": {lab: traj[lab][1]
                                for lab in LABELS},
            "mass_adoption_no_later_than_both":
            no_later(adopt["mass"], adopt["scheduled"])
            and no_later(adopt["mass"], adopt["control"]),
            "mass_k2_at_least_both":
            traj["mass"][1] >= traj["scheduled"][1]
            and traj["mass"][1] >= traj["control"][1]}
    leg3["pass"] = leg3["mass_adoption_no_later_than_both"] and \
        leg3["mass_k2_at_least_both"]

    # Leg 4 — full-corpus fidelity across all three orders.
    finals = {lab: pipe_a["trajectories"][lab][-1]
              for lab in LABELS}
    leg4 = {"final_delta_mdl_nats":
            {lab: f["delta_mdl_nats"] for lab, f in finals.items()},
            "final_verdicts": {lab: f["verdict"]
                               for lab, f in finals.items()},
            "final_soundness": {lab: f["soundness_all_pass"]
                                for lab, f in finals.items()},
            "frozen_final_delta_mdl_nats": ref[
                "final_delta_mdl_nats"]}
    leg4["pass"] = len({f["delta_mdl_nats"]
                        for f in finals.values()}) == 1 \
        and finals["mass"]["delta_mdl_nats"] \
        == ref["final_delta_mdl_nats"] \
        and len({f["verdict"] for f in finals.values()}) == 1

    schedule_record = {
        "format": "omni-mind-mass-consolidation-schedule/1",
        "id": SCHEDULE_ID, "date": GATE_DATE,
        "tool": "store/mass_consolidate.py",
        "parameters": PARAMS_ID,
        "scan": pipe_a["scan"], "savings": pipe_a["savings"],
        "scores": pipe_a["scores"],
        "git_entry": pipe_a["git_entry"],
        "insertion_order": pipe_a["insertion_order"],
        "orders": pipe_a["orders"]}
    if "never_forget_exempt" in pipe_a:
        schedule_record["never_forget_exempt"] = \
            pipe_a["never_forget_exempt"]
    schedule_path = RECORDS_DIR / f"{SCHEDULE_ID}.json"
    # Write guard (race rung 4, BL-35 F-A2 Tier B): fresh
    # write relative to an anchored records/ descriptor,
    # as in consolidate.py — a planted entry at the
    # schedule's name is unlinked, never followed.
    rec_fd = distill.anchor_dir(RECORDS_DIR)
    try:
        distill.fresh_write_text(
            schedule_path,
            json.dumps(schedule_record, indent=1) + "\n",
            dir_fd=rec_fd)
    finally:
        os.close(rec_fd)

    # Leg 7 — no regression (suites + store surfaces; the
    # scratch-count delta completes after registration below).
    leg7 = regression(STORE_DIR)

    record = {"format": "omni-mind-mass-consolidation-run/1",
              "id": RUN_ID, "date": GATE_DATE,
              "tool": "store/mass_consolidate.py",
              "design": "mass consolidation test: the frozen "
                        "subtree corpus replayed under three "
                        "orders — savings-descending (mass), "
                        "surprise-descending, insertion control — "
                        "through the distill gate's arithmetic "
                        "and soundness discipline; the scheduler "
                        "adopts nothing",
              "parameters_note": params["the_one_variable"],
              "schedule_record": {
                  "file": f"store/records/{schedule_path.name}",
                  "sha256": sha256(schedule_path.read_bytes())},
              "scan": pipe_a["scan"], "savings": pipe_a["savings"],
              "scores": pipe_a["scores"],
              "insertion_order": pipe_a["insertion_order"],
              "orders": pipe_a["orders"],
              "baseline_soundness": pipe_a["baseline_soundness"],
              "trajectories": pipe_a["trajectories"],
              "leg1_frozen_savings": leg1,
              "leg2_three_trajectories": leg2,
              "leg3_adoption_point": leg3,
              "leg4_full_corpus_fidelity": leg4,
              "leg5_determinism": leg5,
              "leg7_no_regression": leg7}
    if "never_forget_exempt" in pipe_a:
        record["never_forget_exempt"] = \
            pipe_a["never_forget_exempt"]

    # Leg 6 — provenance, and leg 7's scratch-count delta, both
    # completed with registration.
    if register:
        added = register_nodes(schedule_record,
                               pipe_a["trajectories"], schedule_path,
                               step_files)
        ok, msg = sc._provenance_verify(STORE_DIR)
        dag = json.loads(DAG_FILE.read_text())
        have = {a["id"] for a in dag["artifacts"]}
        expected = [PARAMS_ID, SCHEDULE_ID] + \
            [step_node_id(lab, s["k"])
             for lab in LABELS
             for s in pipe_a["trajectories"][lab]]
        leg6 = {"registered": True, "nodes_added": added,
                "expected_nodes_present":
                all(i in have for i in expected),
                "dag_verify_after_step_registration":
                {"pass": ok, "summary": msg},
                "dag_node_count_at_record_time": len(dag["artifacts"])}
        leg6["pass"] = leg6["expected_nodes_present"] and ok
        scratch = scratch_node_count()
        # Amendment 1: the delta is checked against the TOTAL of
        # this increment's step-registration nodes present in
        # the DAG (registration is idempotent — a re-run after a
        # partial or failed attempt adds 0, and the leg must not
        # fail for that bookkeeping reason).
        present = [i for i in expected if i in have]
        leg7["formation_traces_scratch"] = {
            "baseline_node_count": SCRATCH_BASELINE,
            "measured_node_count_after_step_registration":
            scratch["node_count"],
            "expected_delta": len(present),
            "measured_delta": scratch["node_count"]
            - SCRATCH_BASELINE,
            "scratch_verify_pass": scratch["pass"]}
        leg7["formation_traces_scratch"]["pass"] = \
            leg7["formation_traces_scratch"]["measured_delta"] \
            == len(present) and scratch["pass"]
        leg7["pass"] = leg7["pass"] and \
            leg7["formation_traces_scratch"]["pass"]
    else:
        leg6 = {"registered": False, "pass": False,
                "note": "gate-run invoked without --register; "
                        "leg 6 not run against the real DAG (the "
                        "suite exercises registration against a "
                        "copy)"}
    record["leg6_provenance"] = leg6
    record["leg7_no_regression"] = leg7

    legs = [leg1["pass"], leg2["pass"], leg3["pass"],
            leg4["pass"], leg5["pass"], leg6["pass"],
            leg7["pass"]]
    if all(legs):
        record["verdict"] = "GATE PASSED"
    else:
        failed = [f"leg{i + 1}" for i, p in enumerate(legs)
                  if not p]
        record["verdict"] = "GATE FAILED — increment REJECTED " \
                            f"on {', '.join(failed)}"
    out_path = Path(out_path)
    # The run record lands on a fresh inode (write-guard judge
    # F1), relative to the --out parent descriptor main
    # anchored before the run when one was passed (BL-31 H1:
    # a hardlink planted at the target mid-run is unlinked,
    # never written through; a parent swap cannot redirect
    # the write either).
    distill.fresh_write_text(out_path,
                             json.dumps(record, indent=1) + "\n",
                             dir_fd=out_fd)
    print(f"mass consolidation gate run: {record['verdict']} "
          f"-> {out_path}")
    if register and record["verdict"] == "GATE PASSED":
        added = register_run_record(out_path)
        ok, msg = sc._provenance_verify(STORE_DIR)
        print(f"provenance: added {added}; verify: {msg}")
        if not ok:
            return 1
    return 0 if record["verdict"] == "GATE PASSED" else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan")
    sub.add_parser("schedule")
    sub.add_parser("regression")
    s3 = sub.add_parser("gate-run")
    s3.add_argument("--out", required=True)
    s3.add_argument("--register", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "scan":
        scan = sc.scan_corpus()
        omnic = distill.Omnic()
        defs = sc.std_definitions(omnic)
        savings, _e, _i, _g, orders = build_all_orders(scan, defs)
        print(json.dumps({"savings": savings, "orders": orders},
                         indent=1))
        return 0
    if args.cmd == "schedule":
        scan = sc.scan_corpus()
        omnic = distill.Omnic()
        defs = sc.std_definitions(omnic)
        savings, entries, insertion, _g, orders = \
            build_all_orders(scan, defs)
        print(json.dumps({"savings": savings, "scores": entries,
                          "insertion_order": insertion,
                          "orders": orders}, indent=1))
        return 0
    if args.cmd == "regression":
        reg = regression(STORE_DIR)
        print(json.dumps(reg, indent=1))
        return 0 if reg["pass"] else 1
    if args.cmd == "gate-run":
        # BL-30 N-3: refuse an --out that would overwrite store
        # content — by location or by inode identity — before
        # the gate runs (the record is written last; the shared
        # check is distill.out_refusal, this tool's own run
        # record file allowed by exact path — BL-31 M1).
        refusal = distill.out_refusal(
            args.out, store_dir=STORE_DIR,
            allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        if refusal is not None:
            print(f"mass_consolidate: --out {args.out!r} "
                  f"refused: {refusal}; refused before any write",
                  file=sys.stderr)
            return 2
        try:
            out_fd = distill.anchor_out_dir(
                args.out, store_dir=STORE_DIR,
                allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        except OSError as e:
            print(f"mass_consolidate: --out {args.out!r} "
                  f"refused: its parent directory cannot be "
                  f"anchored ({e}); refused before any write",
                  file=sys.stderr)
            return 2
        try:
            return gate_run(Path(args.out),
                            register=args.register, out_fd=out_fd)
        except importance.ImportanceUndetermined as e:
            # Fail closed (BL-30 N-4): no replay orders are
            # built on an undetermined marker state.
            print(f"mass_consolidate: never-forget marker "
                  f"state undetermined — {e}; gate run refused",
                  file=sys.stderr)
            return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
