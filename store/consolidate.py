#!/usr/bin/env python3
"""Consolidation scheduling — the dream cycle, disciplined
(Increment 5 of the research-driven campaign, 2026-12-03).

The Female Framework's plasticity engine keeps an episodic buffer
of high-prediction-error events and consolidates it offline in a
"dream cycle" (review 2026-12-03 SS2.3 point 7). Mind's distill
already replays the corpus through anti-unification, but in plain
insertion order and only ever at full size. This module is the
framework's scheduling contribution, under Mind's discipline
(review SS5 point 4): a scheduler that

  1. SCORES every stored memory for replay priority
     (store/consolidate-parameters.json is the frozen definition):
     tier 1, a recorded per-memory surprise/salience trace if one
     exists — searched first among the provenance DAG's
     `formation-trace` nodes (Increment 6: gated formation now
     persists its full decision as a trace bound to the memory,
     content-addressed and DAG-verifiable; the schedule entry
     cites the node it consumed), then over the enumerated record
     sources below (Increment 5's search, unchanged — as of
     2026-12-03 it finds nothing for any memory, and every tier-2
     entry still says so); tier 2, a leave-one-out prediction
     error computed at schedule time by Increment 3's own scorer
     (store/surprise.py) against the family model of the remaining
     memories, recorded in full and labelled computed, never
     passed off as a recorded trace.
  2. ORDERS the corpus highest-score-first (ties by insertion
     order) — the dream cycle's high-|IPE|-first replay — with
     plain insertion order kept as the control.
  3. REPLAYS both orders through the EXISTING distill machinery
     (store/distill.py, unmodified), prefix by prefix: at prefix
     k the rewrite set is the first k memories of the order, and
     the step's delta-MDL is whatever the machinery measures.
  4. ADOPTS NOTHING. The distill gate (delta-MDL > 4 nats AND
     100% soundness) remains the only adoption judge; the
     scheduler's products are a schedule, two measured
     trajectories, and provenance — the same recorded-not-landed
     discipline as the ADOPT it replays.
  5. NEVER-FORGET (BL-27 F-2): a memory marked important
     (store/importance.py) is scored like any other — measurement
     is not selection — but is kept out of both replay orders:
     every prefix of a replay rewrites its members, and a marked
     memory is exempt from replacement-by-abstraction, forever.
     The scheduler reads the marker STRICTLY (BL-30 N-4): if the
     marker state cannot be determined, the run refuses rather
     than schedule on a guess. Threat-model boundary, as at
     every guard in this codebase: the guards protect the
     designated targets (the orders built here, the --out
     record); an actor who can already write inside the store
     itself is outside the model, and no claim here survives
     that actor by design.

Every schedule decision and replay step is registered in the
provenance DAG (parameters, schedule record, one node per replay
step record, the run record).

Usage:
  python3 consolidate.py schedule
  python3 consolidate.py regression
  python3 consolidate.py gate-run --out FILE [--register]

Environment: OMNIC / OMNI_DIR, same convention as distill.py.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
MEM_DIR = STORE_DIR / "memories"
RECORDS_DIR = STORE_DIR / "records"
PARAMS_FILE = STORE_DIR / "consolidate-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
ADOPT_RECORD = "distill-run-2026-12-03-grown.json"
GATE_DATE = "2026-12-03"
RUN_ID = "consolidation-run-2026-12-03"
SCHEDULE_ID = "consolidation-schedule-2026-12-03"
PARAMS_ID = "consolidation-parameters-v1"

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import distill  # noqa: E402
import form  # noqa: E402
import importance  # noqa: E402  (the never-forget marker, BL-27 F-2)
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)
import surprise  # noqa: E402

HISTORICAL_CONTROL_K7_NATS = -33.27  # formation report SS4, rounded


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# Tier 1 — a recorded per-memory trace. Primary source (Increment
# 6): the provenance DAG's formation-trace nodes. Fallback: the
# record-file search below (Increment 5's, unchanged).
# ---------------------------------------------------------------------------

def search_dag_trace(store_dir, mem_id):
    """A recorded trace, DAG form: a `formation-trace` node in the
    store's provenance DAG bound to mem_id (the node's `memory`
    field), whose artifact is the trace record the gated formation
    persisted. The score is READ from that record — never
    recomputed — and the returned citation names the node and the
    artifact, so a schedule entry that consumed the trace says
    exactly which provenance record fed it. The record's binding
    is checked as read (record's memory field must equal mem_id).
    Content integrity of the record is the DAG's own business
    (provenance.py verify hashes every artifact); consumption
    here follows the record, as Increment 5's tier 1 followed the
    record files it read."""
    store_dir = Path(store_dir)
    dag_path = store_dir / "provenance.json"
    if not dag_path.exists():
        return {"found": False}
    try:
        dag = json.loads(dag_path.read_text())
    except Exception:
        return {"found": False}
    for node in dag.get("artifacts", []):
        if node.get("kind") != "formation-trace" \
                or node.get("memory") != mem_id:
            continue
        art = node.get("artifact", {})
        if "file" not in art:
            continue
        rec_path = store_dir.parent / art["file"]
        try:
            rec = json.loads(rec_path.read_text())
        except Exception:
            continue
        if rec.get("memory") != mem_id \
                or not isinstance(rec.get("surprise_score"),
                                  (int, float)):
            continue
        return {"found": True, "node": node["id"],
                "artifact": art["file"], "key": "surprise_score",
                "score": rec["surprise_score"],
                "components": rec.get("components"),
                "threshold": rec.get("threshold"),
                "projection_trit":
                    (rec.get("projection") or {}).get("trit"),
                "decision": rec.get("decision")}
    return {"found": False}

TRACE_SOURCES = [
    ("records/formation-mem_*.json",
     "formation records: legs and verdict only, no surprise/salience "
     "field"),
    ("records/surprise-gate-run-2026-12-03.json",
     "scores two scratch candidates (A/B); no store memory is scored"),
    ("records/affect-run-2026-12-03.json",
     "affect scenario projections; no per-memory entries"),
    ("records/distill-run-2026-12-03.json",
     "goldens and substitutions; no per-memory score"),
    ("records/distill-run-2026-12-03-grown.json",
     "goldens and substitutions; no per-memory score"),
    ("records/source-trust-run-2026-12-03.json",
     "per-source trust for Eve documents, not store memories"),
]


def _walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def search_recorded_trace(store_dir, mem_id):
    """A recorded trace is a record object that identifies mem_id
    (an id / candidate.id / memory field equal to it) AND carries a
    numeric surprise or salience score. Returns the found trace
    dict, or None. The searched sources are the enumerated
    TRACE_SOURCES; the search result is itself recorded in the
    schedule, so 'none found' is a measured statement, not an
    assumption."""
    store_dir = Path(store_dir)
    for pattern, _note in TRACE_SOURCES:
        for path in sorted(store_dir.glob(pattern)):
            try:
                data = json.loads(path.read_text())
            except Exception:
                continue
            for node in _walk(data):
                ident = node.get("id") or node.get("memory")
                cand = node.get("candidate")
                if ident is None and isinstance(cand, dict):
                    ident = cand.get("id")
                if ident != mem_id:
                    continue
                for key in ("surprise", "salience",
                            "surprise_score", "salience_score"):
                    if isinstance(node.get(key), (int, float)):
                        return {"found": True, "source":
                                str(path.relative_to(store_dir)),
                                "key": key, "score": node[key]}
    return {"found": False,
            "searched": [p for p, _ in TRACE_SOURCES]}


# ---------------------------------------------------------------------------
# Tier 2 — leave-one-out prediction error (Increment 3's scorer).
# ---------------------------------------------------------------------------

def loo_model(fam, exclude_idx, adopt_lgg_body):
    """The family model of the remaining memories, in the shape
    surprise.score_candidate consumes: fam[0] is the shape
    reference (the lowest-indexed remaining member, aliased at key
    0 if its own index differs), lgg reconstructed from the two
    lowest-indexed remaining members and required to equal the
    ADOPT record's LGG, range over the remaining values."""
    remaining = {i: m for i, m in fam.items() if i != exclude_idx}
    idxs = sorted(remaining)
    bodies = [distill.parse_program(remaining[i]["text"])["fns"][0]
              ["body"] for i in idxs[:2]]
    state = {"holes": {}}
    lgg = distill.anti_unify(bodies[0], bodies[1], state)
    lgg_body = distill.emit(lgg, {0: "value"})
    if lgg_body != adopt_lgg_body:
        raise ValueError(f"LOO model inconsistent: reconstructed "
                         f"LGG {lgg_body!r} != ADOPT record's "
                         f"{adopt_lgg_body!r}")
    fam_arg = dict(remaining)
    fam_arg[0] = remaining[idxs[0]]
    values = sorted(m["value"] for m in remaining.values())
    return {"fam": fam_arg, "lgg": lgg, "lgg_body": lgg_body,
            "range": [values[0], values[-1]],
            "reference": remaining[idxs[0]]["id"],
            "remaining": [remaining[i]["id"] for i in idxs]}


def score_memories(store_dir, omnic):
    """One score entry per stored memory, in index order. Every
    entry records its origin: a recorded trace (tier 1) or a
    leave-one-out computation (tier 2) with all components."""
    store_dir = Path(store_dir)
    fam = surprise.load_family(store_dir / "memories")
    adopt = json.loads((store_dir / ADOPT_RECORD).read_text())
    adopt_lgg_body = adopt["anti_unification"]["lgg_body"]
    entries = []
    for idx in sorted(fam):
        m = fam[idx]
        # Tier 1, primary: the DAG's formation-trace nodes
        # (Increment 6); fallback: the record-file search
        # (Increment 5's, unchanged). A memory with neither falls
        # to tier 2 with the fallback search's result recorded —
        # byte-identical to Increment 5's entries for the eight
        # pre-trace memories.
        trace = search_dag_trace(store_dir, m["id"])
        if not trace["found"]:
            trace = search_recorded_trace(store_dir, m["id"])
        if trace["found"]:
            entries.append({
                "memory": m["id"], "value": m["value"],
                "origin": "recorded-trace",
                "recorded_trace": trace, "score": trace["score"],
                "components": None})
            continue
        model = loo_model(fam, idx, adopt_lgg_body)
        comp = surprise.score_candidate(model, m["text"], omnic)
        entries.append({
            "memory": m["id"], "value": m["value"],
            "origin": "computed-at-schedule-time",
            "recorded_trace": trace,
            "score": comp["score"],
            "components": {
                "shape_error": comp["shape_error"],
                "value_error": comp["value_error"],
                "behavior_error": comp["behavior_error"]},
            "leave_one_out": {
                "reference": model["reference"],
                "remaining": model["remaining"],
                "range": model["range"],
                "lgg_body": model["lgg_body"]},
            "score_record": comp})
    return entries


# ---------------------------------------------------------------------------
# Orders.
# ---------------------------------------------------------------------------

def insertion_order(store_dir):
    """The order memories entered the store: originals (no
    formation record) in index order, then formed memories in
    formation-record order."""
    store_dir = Path(store_dir)
    fam = surprise.load_family(store_dir / "memories")
    formed = []
    for f in sorted((store_dir / "records")
                    .glob("formation-mem_*.json")):
        rec = json.loads(f.read_text())
        formed.append(rec["candidate"]["id"])
    originals = [fam[i]["id"] for i in sorted(fam)
                 if fam[i]["id"] not in formed]
    return originals + formed


def build_schedule(entries, insertion):
    pos = {mid: n for n, mid in enumerate(insertion)}
    by_id = {e["memory"]: e for e in entries}
    scheduled = sorted(insertion,
                       key=lambda mid: (-by_id[mid]["score"],
                                        pos[mid]))
    return {"scheduled": scheduled, "control": list(insertion)}


# ---------------------------------------------------------------------------
# Replay — the existing distill machinery, prefix by prefix.
# ---------------------------------------------------------------------------

def replay(store_dir, order, work_root, label):
    """For each prefix k = 2..|order|, run store/distill.py
    (the store_dir's own copy) with pair = the order's first two
    and instances = the rest of the prefix. Returns (steps, raw)
    where steps are the canonical per-step measurements and raw
    maps k -> the distill record file written under work_root."""
    store_dir = Path(store_dir)
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    steps, raw = [], {}
    for k in range(2, len(order) + 1):
        prefix = order[:k]
        out = work_root / f"{label}-k{k}.json"
        cmd = [sys.executable, str(store_dir / "distill.py"),
               "--pair", prefix[0], prefix[1]]
        if k > 2:
            cmd += ["--instance"] + prefix[2:]
        cmd += ["--work", str(work_root / f"{label}-k{k}-work"),
                "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           env=env)
        if not out.exists():
            raise RuntimeError(
                f"distill replay {label} k={k} produced no record: "
                f"rc={r.returncode} stdout={r.stdout[-300:]} "
                f"stderr={r.stderr[-300:]}")
        rec = json.loads(out.read_text())
        steps.append({
            "k": k, "prefix": prefix,
            "tokens_before": rec["mdl"]["tokens_before"],
            "tokens_after": rec["mdl"]["tokens_after"],
            "delta_mdl_nats": rec["mdl"]["delta_mdl_nats"],
            "soundness_all_pass": rec["soundness"]["all_pass"],
            "regression_all_pass":
                rec["regression_golden_walk"]["all_pass"],
            "verdict": rec["verdict"],
            "record_sha256": sha256(out.read_bytes())})
        raw[k] = out
    return steps, raw


def run_pipeline(store_dir, work_root):
    """Scores -> schedule -> both replays. The returned dict is
    the canonical run core: no absolute paths, no clocks — two
    runs over the same store state with the same work_root produce
    byte-identical canonical serializations."""
    omnic = distill.Omnic()
    entries = score_memories(store_dir, omnic)
    insertion = insertion_order(store_dir)
    orders = build_schedule(entries, insertion)
    # Never-forget (BL-27 F-2): a marked memory is exempt from
    # replacement-by-abstraction, so it has no place in a replay
    # order — every prefix rewrites its members. Scoring still
    # measures it (measurement is not selection); the orders drop
    # it, and the exemption is recorded here. distill.py's own
    # guard is the backstop for direct callers. With no marked
    # memories the orders are exactly the pre-guard schedule.
    # The read is the STRICT one (BL-30 N-4): an undeterminable
    # marker state raises ImportanceUndetermined and the run
    # refuses — it never schedules on a guessed 'nothing marked'.
    exempt = importance.important_ids_strict(store_dir)
    if exempt:
        orders = {label: [m for m in order if m not in exempt]
                  for label, order in orders.items()}
    steps_s, _ = replay(store_dir, orders["scheduled"],
                        work_root, "scheduled")
    steps_c, _ = replay(store_dir, orders["control"],
                        work_root, "control")
    out = {"scores": entries, "insertion_order": insertion,
           "scheduled_order": orders["scheduled"],
           "control_order": orders["control"],
           "trajectories": {"scheduled": steps_s,
                            "control": steps_c}}
    if exempt:
        out["never_forget_exempt"] = exempt
    return out


def canonical_core(pipe):
    return affect.canonical(pipe)


# ---------------------------------------------------------------------------
# Provenance registration.
# ---------------------------------------------------------------------------

def _rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


def _provenance_verify(store_dir):
    r = subprocess.run([sys.executable,
                        str(Path(store_dir) / "provenance.py"),
                        "verify"],
                       capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode == 0, tail


def step_node_id(label, k):
    return f"consolidation-replay-{label}-k{k}-{GATE_DATE}"


def register_nodes(schedule_record, trajectories, schedule_path,
                   step_files, dag_path=DAG_FILE,
                   params_path=PARAMS_FILE):
    """Append the parameters, schedule, and replay-step nodes
    (idempotent: ids already present are skipped). step_files maps
    (label, k) -> the raw distill record file to register. Returns
    the list of node ids added.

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
                "tool": "store/consolidate.py"}
    add({"id": PARAMS_ID, "kind": "consolidation-parameters",
         "artifact": {"file": _rel(params_path)}, "parents": [],
         "produced_by": {"date": GATE_DATE,
                         "run": "consolidation-increment",
                         "tool": "store/consolidate.py"},
         "note": "Scheduling-score definition (tier-1 recorded "
                 "trace search; tier-2 leave-one-out prediction "
                 "error), insertion order, and the prefix replay "
                 "definition for the consolidation scheduler. "
                 "Design parameters from the framework's dream "
                 "cycle; not measurements."},
        Path(params_path).read_bytes())

    parents = [PARAMS_ID] + list(schedule_record["insertion_order"]) \
        + ["distill-run-2026-12-03-grown", "surprise-gate-2026-12-03"]
    add({"id": SCHEDULE_ID, "kind": "consolidation-schedule",
         "artifact": {"file": _rel(schedule_path)},
         "parents": parents, "produced_by": produced,
         "note": "Replay orders for the corpus: scheduled "
                 "(highest leave-one-out prediction error first) "
                 "and control (insertion order), with every "
                 "memory's score, its origin, and its components."},
        Path(schedule_path).read_bytes())

    for (label, k), path in sorted(step_files.items()):
        step = next(s for s in trajectories[label] if s["k"] == k)
        add({"id": step_node_id(label, k),
             "kind": "consolidation-replay-step",
             "artifact": {"file": _rel(path)},
             "parents": [SCHEDULE_ID], "produced_by": produced,
             "note": f"{label} replay, prefix k={k} "
                     f"({' + '.join(step['prefix'])}): delta-MDL "
                     f"{step['delta_mdl_nats']:.4f} nats, soundness "
                     f"{'PASS' if step['soundness_all_pass'] else 'FAIL'}, "
                     f"verdict {step['verdict']}"},
            Path(path).read_bytes())

    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def register_run_record(record_path, schedule_record,
                        dag_path=DAG_FILE):
    """Append the run-record node (parents: the schedule and every
    replay step). Idempotent. Returns added ids.

    LOCKED MERGE (BL-34 F-3): step_ids are deterministic in
    the schedule record, so the node is built locally and
    merged by provenance.append_artifacts under dag_lock;
    its presence check is part of the locked operation."""
    step_ids = [step_node_id(label, s["k"])
                for label in ("scheduled", "control")
                for s in schedule_record["trajectories"][label]]
    node = {
        "id": RUN_ID, "kind": "consolidation-run-record",
        "artifact": {"file": _rel(record_path)},
        "parents": [SCHEDULE_ID] + step_ids,
        "produced_by": {"date": GATE_DATE, "run": RUN_ID,
                        "tool": "store/consolidate.py"},
        "sha256": sha256(Path(record_path).read_bytes()),
        "verdict": {"reading": schedule_record["verdict"]}}
    return provenance.append_artifacts(Path(dag_path).parent,
                                       [node])


# ---------------------------------------------------------------------------
# Leg 6 — no regression. Baselines are the store's current recorded
# state, captured on build/source-trust before this branch's first
# code (and matching Increment 4's report, leg 7): test_affect 5/6
# with the single failure being Increment 2's known state-sensitive
# provenance assertion; test_surprise 10/10; test_trust 16/16;
# conflicts 0 over 64 cases; fact_conflicts record-identical;
# golden_walk all-pass.
# ---------------------------------------------------------------------------

BASELINE = {
    "test_affect": {"ran": 6, "failures":
                    ["test_every_projection_in_dag_and_dag_verifies"]},
    "test_surprise": {"ran": 10, "failures": []},
    "test_trust": {"ran": 16, "failures": []},
}

_SUITE_RE = re.compile(r"Ran (\d+) tests")
_FAIL_RE = re.compile(r"^FAIL: (\S+)", re.M)


def _run_suite(name, store_dir):
    r = subprocess.run([sys.executable,
                        str(Path(store_dir) / "tests" /
                            f"{name}.py")],
                       capture_output=True, text=True,
                       env=dict(os.environ))
    m = _SUITE_RE.search(r.stderr)
    return {"ran": int(m.group(1)) if m else None,
            "failures": sorted(_FAIL_RE.findall(r.stderr)),
            "returncode": r.returncode}


def _record_diff(a, b, skip):
    return [k for k in sorted(set(a) | set(b))
            if k not in skip and a.get(k) != b.get(k)]


def regression(store_dir=STORE_DIR):
    """Leg 6 over a scratch copy of the store (plus the suites,
    which are read-only against the real store)."""
    store_dir = Path(store_dir)
    ev = {}
    for name in ("test_affect", "test_surprise", "test_trust"):
        got = _run_suite(name, store_dir)
        want = BASELINE[name]
        ev[name] = {**got, "baseline": want,
                    "pass": got["ran"] == want["ran"]
                            and got["failures"] == want["failures"]}
    omnic = distill.Omnic()
    env = dict(os.environ, OMNIC=omnic.bin, OMNI_DIR=omnic.dir)
    with tempfile.TemporaryDirectory(prefix="consolidation-reg-",
                                     dir=REPO) as td:
        root = Path(td)
        sstore = surprise.copy_store(root)

        reg = form.run_golden_walk(omnic, sstore)
        ev["golden_walk"] = {"all_pass": reg["all_pass"],
                             "pass": reg["all_pass"]}

        def run_conflicts(out_name):
            out_c = root / out_name
            r = subprocess.run(
                [sys.executable, str(sstore / "conflicts.py"),
                 "--links", str(sstore / "links.txt"),
                 "--out-dir", str(out_c),
                 "--scratch", str(root / f"{out_name}-scratch")],
                capture_output=True, text=True, env=env)
            rec = json.loads(
                (out_c / f"conflict-check-{GATE_DATE}.json")
                .read_text())
            return r.returncode, rec

        rc1, c1 = run_conflicts("out-conflicts-1")
        rc2, c2 = run_conflicts("out-conflicts-2")
        keys = ("case_surface", "cases", "conflicts")
        ev["conflicts"] = {
            "returncodes": [rc1, rc2], "cases": len(c1["cases"]),
            "conflicts_found": c1["conflicts"],
            "runs_identical": all(c1[k] == c2[k] for k in keys),
            "pass": rc1 == 0 and rc2 == 0 and len(c1["cases"]) == 64
                    and c1["conflicts"] == 0
                    and all(c1[k] == c2[k] for k in keys)}

        out_f = root / "out-fact"
        r = subprocess.run(
            [sys.executable, str(sstore / "fact_conflicts.py"),
             "--fixture", str(sstore / "fixtures" / "eve-facts.json"),
             "--out-dir", str(out_f)],
            capture_output=True, text=True, env=env)
        new_rec = json.loads(
            (out_f / f"fact-conflict-check-{GATE_DATE}.json")
            .read_text())
        old_rec = json.loads(
            (store_dir / "records" /
             f"fact-conflict-check-{GATE_DATE}.json").read_text())
        diffs = _record_diff(old_rec, new_rec,
                             skip={"date", "fixture", "minted"})
        minted_same = sorted(Path(p).name
                             for p in old_rec["minted"]) == \
            sorted(Path(p).name for p in new_rec["minted"])
        ev["fact_conflicts"] = {
            "returncode": r.returncode, "differing_keys": diffs,
            "minted_basenames_identical": minted_same,
            "pass": r.returncode == 0 and not diffs and minted_same}
    ev["pass"] = all(v["pass"] for v in ev.values())
    return ev


# ---------------------------------------------------------------------------
# The gate run.
# ---------------------------------------------------------------------------

def gate_run(out_path, register=False, out_fd=None):
    work_root = REPO / "consolidation-work"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    # Run A — the official pipeline. Its raw step records are the
    # ones copied into the store and registered.
    pipe_a = run_pipeline(STORE_DIR, work_root)
    # Write guard (race rung 4, BL-35 F-A2 Tier B — the copy
    # channel): the step records land in records/ at
    # tool-computed names; they are written FRESH relative to
    # an anchored records/ descriptor, never copied through
    # whatever entry sits at the destination name (a planted
    # symlink there was a live-store write through
    # shutil.copy). The same descriptor serves the schedule
    # write below.
    rec_fd = distill.anchor_dir(RECORDS_DIR)
    step_files = {}
    for label in ("scheduled", "control"):
        for s in pipe_a["trajectories"][label]:
            src = work_root / f"{label}-k{s['k']}.json"
            dst = RECORDS_DIR / \
                f"consolidation-replay-{label}-k{s['k']}-{GATE_DATE}.json"
            distill.fresh_write_bytes(dst, src.read_bytes(),
                                      dir_fd=rec_fd)
            step_files[(label, s["k"])] = dst

    # Leg 1 — determinism: run B over the same store state with
    # the same work root (wiped between runs); canonical cores and
    # every raw record hash must be byte-identical.
    for p in work_root.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    pipe_b = run_pipeline(STORE_DIR, work_root)
    leg1 = {"cores_byte_identical":
            canonical_core(pipe_a) == canonical_core(pipe_b),
            "raw_record_hashes_identical":
            [s["record_sha256"] for lab in ("scheduled", "control")
             for s in pipe_a["trajectories"][lab]]
            == [s["record_sha256"] for lab in ("scheduled", "control")
                for s in pipe_b["trajectories"][lab]]}
    leg1["pass"] = leg1["cores_byte_identical"] and \
        leg1["raw_record_hashes_identical"]
    shutil.rmtree(work_root)

    schedule_record = {
        "format": "omni-mind-consolidation-schedule/1",
        "id": SCHEDULE_ID, "date": GATE_DATE,
        "tool": "store/consolidate.py",
        "parameters": PARAMS_ID,
        "scores": pipe_a["scores"],
        "insertion_order": pipe_a["insertion_order"],
        "scheduled_order": pipe_a["scheduled_order"],
        "control_order": pipe_a["control_order"]}
    schedule_path = RECORDS_DIR / f"{SCHEDULE_ID}.json"
    # Write guard (race rung 4, BL-35 F-A2 Tier B): the
    # schedule record lands fresh relative to the anchored
    # records/ descriptor opened above — a planted entry at
    # its name is unlinked, never followed. Leg 2 re-reads
    # it from disk below, unchanged.
    try:
        distill.fresh_write_text(
            schedule_path,
            json.dumps(schedule_record, indent=1) + "\n",
            dir_fd=rec_fd)
    finally:
        os.close(rec_fd)

    # Leg 2 — order validity, verified from the recorded schedule
    # (re-read from disk) against independently re-derived scores.
    on_disk = json.loads(schedule_path.read_text())
    fresh = {e["memory"]: e["score"]
             for e in score_memories(STORE_DIR, distill.Omnic())}
    recorded = {e["memory"]: e["score"] for e in on_disk["scores"]}
    sched_scores = [recorded[m] for m in on_disk["scheduled_order"]]
    leg2 = {"recorded_scores_match_rederived": recorded == fresh,
            "monotone_non_increasing":
            all(a >= b for a, b in zip(sched_scores,
                                       sched_scores[1:])),
            "scheduled_scores": sched_scores}
    leg2["pass"] = leg2["recorded_scores_match_rederived"] and \
        leg2["monotone_non_increasing"]

    # Leg 3 — full-corpus fidelity vs the recorded ADOPT.
    adopt = json.loads((STORE_DIR / ADOPT_RECORD).read_text())
    full = pipe_a["trajectories"]["scheduled"][-1]
    leg3 = {"scheduled_full_delta_mdl_nats": full["delta_mdl_nats"],
            "recorded_adopt_delta_mdl_nats":
            adopt["mdl"]["delta_mdl_nats"],
            "soundness_all_pass": full["soundness_all_pass"],
            "regression_all_pass": full["regression_all_pass"],
            "verdict": full["verdict"]}
    leg3["pass"] = full["delta_mdl_nats"] == \
        adopt["mdl"]["delta_mdl_nats"] and \
        full["soundness_all_pass"] and full["regression_all_pass"] \
        and full["verdict"] == adopt["verdict"] == 1

    # Leg 4 — prefix efficacy at k = 7.
    s7 = next(s for s in pipe_a["trajectories"]["scheduled"]
              if s["k"] == 7)
    c7 = next(s for s in pipe_a["trajectories"]["control"]
              if s["k"] == 7)
    leg4 = {"scheduled_k7_delta_mdl_nats": s7["delta_mdl_nats"],
            "control_k7_delta_mdl_nats": c7["delta_mdl_nats"],
            "historical_control_k7_nats": HISTORICAL_CONTROL_K7_NATS,
            "control_matches_historical":
            abs(c7["delta_mdl_nats"]
                - HISTORICAL_CONTROL_K7_NATS) < 0.005}
    leg4["pass"] = s7["delta_mdl_nats"] >= c7["delta_mdl_nats"]

    # Leg 6 — no regression (leg 5 completes below, with
    # registration).
    leg6 = regression(STORE_DIR)

    record = {"format": "omni-mind-consolidation-run/1",
              "id": RUN_ID, "date": GATE_DATE,
              "tool": "store/consolidate.py",
              "design": "offline consolidation scheduling: "
                        "leave-one-out-surprise-ordered replay "
                        "through the unmodified distill machinery; "
                        "the scheduler adopts nothing",
              "schedule_record": {
                  "file": f"store/records/{schedule_path.name}",
                  "sha256": sha256(schedule_path.read_bytes())},
              "scores": pipe_a["scores"],
              "insertion_order": pipe_a["insertion_order"],
              "scheduled_order": pipe_a["scheduled_order"],
              "control_order": pipe_a["control_order"],
              "trajectories": pipe_a["trajectories"],
              "leg1_determinism": leg1,
              "leg2_order_validity": leg2,
              "leg3_full_corpus_fidelity": leg3,
              "leg4_prefix_efficacy": leg4,
              "leg6_no_regression": leg6}

    # Leg 5 — provenance: register schedule + steps (+ parameters)
    # and verify; the run-record node is appended last, after this
    # record is written, and the CLI asserts the final verify.
    if register:
        added = register_nodes(schedule_record,
                               pipe_a["trajectories"], schedule_path,
                               step_files)
        ok, msg = _provenance_verify(STORE_DIR)
        dag = json.loads(DAG_FILE.read_text())
        have = {a["id"] for a in dag["artifacts"]}
        expected = [PARAMS_ID, SCHEDULE_ID] + \
            [step_node_id(lab, s["k"])
             for lab in ("scheduled", "control")
             for s in pipe_a["trajectories"][lab]]
        leg5 = {"registered": True, "nodes_added": added,
                "expected_nodes_present":
                all(i in have for i in expected),
                "dag_verify_after_step_registration":
                {"pass": ok, "summary": msg},
                "dag_node_count_at_record_time": len(dag["artifacts"])}
        leg5["pass"] = leg5["expected_nodes_present"] and ok
    else:
        leg5 = {"registered": False,
                "pass": False,
                "note": "gate-run invoked without --register; leg 5 "
                        "not run against the real DAG (the suite "
                        "exercises registration against a copy)"}
    record["leg5_provenance"] = leg5

    record["verdict"] = (
        "GATE PASSED" if all([leg1["pass"], leg2["pass"],
                              leg3["pass"], leg4["pass"],
                              leg5["pass"], leg6["pass"]])
        else "GATE FAILED — increment REJECTED")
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
    print(f"consolidation gate run: {record['verdict']} "
          f"-> {out_path}")
    if register and record["verdict"].startswith("GATE PASSED"):
        added = register_run_record(out_path, record)
        ok, msg = _provenance_verify(STORE_DIR)
        print(f"provenance: added {added}; verify: {msg}")
        if not ok:
            return 1
    return 0 if record["verdict"].startswith("GATE PASSED") else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("schedule")
    sub.add_parser("regression")
    s3 = sub.add_parser("gate-run")
    s3.add_argument("--out", required=True)
    s3.add_argument("--register", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "schedule":
        omnic = distill.Omnic()
        entries = score_memories(STORE_DIR, omnic)
        insertion = insertion_order(STORE_DIR)
        orders = build_schedule(entries, insertion)
        print(json.dumps({"scores": entries,
                          "insertion_order": insertion,
                          **orders}, indent=1))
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
        # record file allowed by exact path — BL-31 M1: the
        # allowance names ONE file, not the records/ directory).
        refusal = distill.out_refusal(
            args.out, store_dir=STORE_DIR,
            allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        if refusal is not None:
            print(f"consolidate: --out {args.out!r} refused: "
                  f"{refusal}; refused before any write",
                  file=sys.stderr)
            return 2
        try:
            out_fd = distill.anchor_out_dir(
                args.out, store_dir=STORE_DIR,
                allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        except OSError as e:
            print(f"consolidate: --out {args.out!r} refused: "
                  f"its parent directory cannot be anchored "
                  f"({e}); refused before any write",
                  file=sys.stderr)
            return 2
        try:
            return gate_run(Path(args.out),
                            register=args.register, out_fd=out_fd)
        except importance.ImportanceUndetermined as e:
            # Fail closed (BL-30 N-4): the scheduler will not
            # build replay orders on an undetermined marker
            # state.
            print(f"consolidate: never-forget marker state "
                  f"undetermined — {e}; gate run refused",
                  file=sys.stderr)
            return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
