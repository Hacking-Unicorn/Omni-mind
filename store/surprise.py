#!/usr/bin/env python3
"""Surprise-gated memory formation — prediction error as the law of
formation (Increment 3 of the research-driven campaign, 2026-12-03).

Until now store/form.py formed whatever it was handed: validity was
the only criterion. The Female Framework's plasticity design (review
2026-12-03, SS2.3 point 7, SS5) logs an episode when interoceptive
prediction error (IPE) is high — what surprises the system is what
the system keeps. This module puts that law in front of formation,
operationalized against the store's own family model:

  THE FAMILY MODEL (the "predictor"). The adopted abstraction
  pack_mem(value, ctx) = (value + 100) * 10 + (1 + 1) + ctx * 0 —
  the least general generalization of mem_0 + mem_1, adopted by the
  Phase 3 distill gate (store/distill-run-2026-12-03-grown.json,
  verdict +1 ADOPT, dMDL +55.45 nats) — plus the stored instances
  mem_0..mem_8 and their observed value range [7, 99]. "Prediction"
  in this increment means exactly this model's expectation, a
  narrow deliberate definition, not a general world-model.

  PREDICTION ERROR of a candidate program, three components, each
  computed from the store's actual contents, deterministic, and
  recorded per candidate:

    shape_error    — anti-unify the candidate body against mem_0's
                     (the distill gate's own machinery). Exactly
                     one hole whose two subtrees are numeric
                     literals, at the known varying position, and
                     the candidate is an instance of the LGG:
                     error 0. Otherwise min(1, holes/2); an
                     unparsable candidate or a signature mismatch
                     is error 1.
    value_error    — the candidate's value vs the observed range
                     of stored values: 0 inside [lo, hi], else the
                     distance outside, normalized by the range
                     width, clamped to 1.
    behavior_error — run the candidate (omnic, ctx 0 and ctx 5):
                     the abstraction predicts the packed golden
                     (value + 100) * 10 + 2 at both contexts (the
                     family's + ctx * 0 convention). 0 iff both
                     runs reproduce it exactly; else 1.

  score = max(shape_error, value_error, behavior_error): the worst
  violated expectation dominates, the way a single large prediction
  error dominates an episodic-logging trigger.

  THE GATE. The score is fed to the affect layer (store/affect.py)
  as a single impulse on the `surprise` signal of a fresh layer;
  formation proceeds iff the surprise PROJECTION is trit +1 (delta
  beyond the outer threshold, 0.1875 over the 0.125 baseline — in
  score terms, any score above exactly 192/875 ≈ 0.219429; BL-31
  L1 corrected an earlier ~0.2143 figure here, which was 3/14 and
  ignored drift — Red's exact derivation, confirmed by float
  bisection with zero divergences over all p/q, q ≤ 5000). Below +1 the candidate is
  logged as predicted / no-form, with full provenance, and nothing
  is written.

  FORMATION on the gated path runs every one of form.py's
  mandatory legs — precondition DAG verify, compile, golden at
  ctx 0 and 5, write + in-place re-verify, golden_walk regression,
  provenance append + verify, rollback on any post-write failure.
  A successful formation also persists its TRACE (Increment 6,
  2026-12-03): the full decision record — the three score
  components, the composite score, the projection threshold, the
  projection, the decision — written as a first-class record
  (store/records/formation-trace-<mem>-<date>.json) and registered
  as a `formation-trace` DAG node bound to the formed memory, in
  the same transaction as the formation itself (same rollback).
  Before Increment 6 the decision's components lived only in gate
  records for scratch candidates; a formed memory carried just
  the composite and the projection, and consolidation (Increment
  5) found no recorded per-memory trace for any memory. The trace
  is what consolidation's tier 1 now reads.
  NEVER-FORGET (BL-27 F-2): a gated formation whose composite
  score reaches importance.IMPORTANCE_SCORE_MIN marks the formed
  memory important in the same transaction — the marker on its
  provenance node, cited in the trace — and distill plus the
  consolidation scheduler exempt marked memories from
  replacement-by-abstraction thereafter (store/importance.py).
  The format leg also runs, and its measurement is recorded: on
  this path its family-conformance veto is the one criterion the
  surprise gate exists to supersede (a candidate whose body
  differed from mem_0 in exactly the value literal would have
  shape_error 0 and could never be surprising in shape); its
  measurement is the surprise witness, not a skipped check. Every
  SOUNDNESS leg keeps its veto.

Usage:
  python3 surprise.py score --value V --name NAME
  python3 surprise.py score-source --file F [--value V]
  python3 surprise.py gate-run --out FILE [--register]
  python3 surprise.py regression

Environment: OMNIC / OMNI_DIR, same convention as distill.py.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
MEM_DIR = STORE_DIR / "memories"
RECORDS_DIR = STORE_DIR / "records"
ADOPT_RECORD = "distill-run-2026-12-03-grown.json"
GATE_DATE = "2026-12-03"
GATE_RUN_ID = "surprise-gate-2026-12-03"
GATE_RECORD_FILE = "surprise-gate-run-2026-12-03.json"

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import distill  # noqa: E402
import provenance  # noqa: E402  (the DAG lock + merge helpers, BL-33 M-B)
import form  # noqa: E402
import importance  # noqa: E402  (the never-forget marker, BL-27 F-2)

PARAMS = affect.load_parameters()


# ---------------------------------------------------------------------------
# Family model — loaded from whichever store directory is in play, so
# the gate can run against scratch copies unchanged.
# ---------------------------------------------------------------------------

def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_family(mem_dir):
    """Existing members of the pack_mem family in mem_dir:
    {index: {id, value, text, tokens}} — form.family()'s extraction,
    parameterized by directory."""
    out = {}
    for f in sorted(Path(mem_dir).glob("mem_*.omni")):
        idx = int(f.stem.split("_")[1])
        text = f.read_text()
        prog = distill.parse_program(text)
        body = prog["fns"][0]["body"]
        inner = body[2][2][2]
        assert inner[0] == "bin" and inner[1] == "+" \
            and inner[2][0] == "num" and inner[3] == ("num", 100), \
            f"{f}: body shape is not the pack_mem family shape"
        out[idx] = {"id": f.stem, "file": f, "text": text,
                    "value": inner[2][1],
                    "tokens": len(distill.tokenize(text))}
    return out


def family_model(store_dir):
    """The predictor: the adopted LGG (reconstructed by anti-unifying
    mem_0 + mem_1 and checked against the ADOPT record's stated LGG)
    plus the stored instances and their observed value range."""
    store_dir = Path(store_dir)
    fam = load_family(store_dir / "memories")
    b0 = distill.parse_program(fam[0]["text"])["fns"][0]["body"]
    b1 = distill.parse_program(fam[1]["text"])["fns"][0]["body"]
    state = {"holes": {}}
    lgg = distill.anti_unify(b0, b1, state)
    lgg_body = distill.emit(lgg, {0: "value"})
    adopt_path = store_dir / ADOPT_RECORD
    adopt = json.loads(adopt_path.read_text())
    recorded = adopt["anti_unification"]["lgg_body"]
    if lgg_body != recorded:
        raise ValueError(f"family model inconsistent: reconstructed "
                         f"LGG {lgg_body!r} != ADOPT record's "
                         f"{recorded!r}")
    values = sorted(m["value"] for m in fam.values())
    return {"fam": fam, "lgg": lgg, "lgg_body": lgg_body,
            "adopt_record": f"store/{ADOPT_RECORD}",
            "adopt_record_sha256": sha256(adopt_path.read_bytes()),
            "adopt_verdict": adopt.get("verdict"),
            "observed_values": values,
            "range": [values[0], values[-1]]}


def extract_value(body):
    """The candidate's value literal at the family's known varying
    position, or None if the shape does not reach it."""
    try:
        inner = body[2][2][2]
        if inner[0] == "bin" and inner[1] == "+" \
                and inner[2][0] == "num" and inner[3] == ("num", 100):
            return inner[2][1]
    except (IndexError, TypeError):
        pass
    return None


# ---------------------------------------------------------------------------
# Scoring — prediction error of one candidate against the family model.
# ---------------------------------------------------------------------------

def score_candidate(model, source_text, omnic, declared_value=None):
    """Deterministic prediction-error score with all components.
    Returns the score record (no paths, no clocks — replaying it
    over the same store state yields the identical record)."""
    fam = model["fam"]
    comp = {"source_sha256": sha256(source_text.encode())}
    try:
        prog = distill.parse_program(source_text)
        fn = prog["fns"][0]
        ref = distill.parse_program(fam[0]["text"])["fns"][0]
        sig_ok = (fn["attrs"] == ref["attrs"]
                  and fn["params"] == ref["params"]
                  and fn["ret"] == ref["ret"]
                  and fn["name"] == ref["name"])
    except Exception as e:
        comp.update({"parse_error": str(e), "shape_error": 1.0,
                     "value_error": 1.0, "behavior_error": 1.0,
                     "score": 1.0})
        return comp
    body = fn["body"]

    # -- shape component -------------------------------------------------
    state = {"holes": {}}
    distill.anti_unify(body, ref["body"], state)
    holes = [{"candidate": repr(a), "reference": repr(b)}
             for (a, b) in sorted(state["holes"].keys(),
                                  key=lambda p: (repr(p[0]), repr(p[1])))]
    n_holes = len(state["holes"])
    one_numeric_hole = n_holes == 1 and all(
        a[0] == "num" and b[0] == "num"
        for (a, b) in state["holes"].keys())
    env = {}
    lgg_instance = distill.match_lgg(model["lgg"], body, env) \
        if sig_ok else False
    if not sig_ok:
        shape_error = 1.0
    elif one_numeric_hole and lgg_instance:
        shape_error = 0.0
    else:
        shape_error = min(1.0, 0.5 * n_holes)
    comp["holes_vs_mem0"] = holes
    comp["hole_count"] = n_holes
    comp["signature_matches_family"] = sig_ok
    comp["lgg_instance"] = lgg_instance
    comp["format_leg"] = form.format_leg(source_text, fam)
    comp["shape_error"] = shape_error

    # -- value component -------------------------------------------------
    value = extract_value(body)
    if value is None:
        value = declared_value
    comp["extracted_value"] = value
    lo, hi = model["range"]
    if value is None:
        value_error = 1.0
    elif lo <= value <= hi:
        value_error = 0.0
    else:
        dist_out = (lo - value) if value < lo else (value - hi)
        value_error = min(1.0, dist_out / (hi - lo))
    comp["value_error"] = value_error

    # -- behavior component ----------------------------------------------
    predicted = form.packed_golden(value) if value is not None \
        else None
    with tempfile.TemporaryDirectory(prefix="surprise-score-") as td:
        cand = Path(td) / "candidate.omni"
        cand.write_text(source_text)
        comp["behavior"] = {
            "compile": omnic.compile(cand, Path(td) / "candidate.bc"),
            "runs": {str(ctx): omnic.run(cand, ctx) for ctx in (0, 5)},
            "predicted_packed": predicted}
    runs = comp["behavior"]["runs"]
    behavior_error = 0.0
    if predicted is None or comp["behavior"]["compile"]["exit"] != 0 \
            or any(runs[str(c)]["exit"] != 0
                   or runs[str(c)]["value"] != predicted
                   for c in (0, 5)):
        behavior_error = 1.0
    comp["behavior_error"] = behavior_error

    comp["score"] = max(shape_error, value_error, behavior_error)
    return comp


def decide(model, source_text, spec, omnic):
    """Score a candidate and take the gate's decision: feed the score
    to a fresh affect layer as one surprise impulse; FORM iff the
    surprise projection is trit +1."""
    comp = score_candidate(model, source_text, omnic,
                           declared_value=spec.get("value"))
    layer = affect.AffectLayer(PARAMS)
    applied = layer.step([{"signal": "surprise",
                           "impulse": comp["score"]}])
    proj = layer.project("surprise")
    decision = "FORM" if proj["trit"] == 1 else "NO-FORM"
    return {"format": "omni-mind-surprise-decision/1",
            "date": GATE_DATE,
            "candidate": spec,
            "family_model": {
                "lgg_body": model["lgg_body"],
                "adopt_record": model["adopt_record"],
                "adopt_record_sha256": model["adopt_record_sha256"],
                "observed_values": model["observed_values"],
                "range": model["range"]},
            "score": comp,
            "affect": {"impulse": comp["score"], "applied": applied,
                       "post_step_state": layer.snapshot(),
                       "projection": proj},
            "decision": decision}


# ---------------------------------------------------------------------------
# The formation trace — the gate's full decision, persisted as a
# first-class provenance record bound to the formed memory
# (Increment 6). One trace per gated formation, written inside
# form_gated's transaction.
# ---------------------------------------------------------------------------

TRACE_FORMAT = "omni-mind-formation-trace/1"


def trace_node_id(mem_id):
    return f"formation-trace-{mem_id}"


def trace_record_name(mem_id, today):
    return f"formation-trace-{mem_id}-{today}.json"


def build_trace_record(mem_id, decision, memory_sha256, today):
    """The persisted trace: the decision record verbatim (the
    three components, the composite, the affect trace, the
    projection with its threshold, the decision), plus the flat
    fields a consumer reads — bound to the memory's identity by
    id and by content hash."""
    score = decision["score"]
    proj = decision["affect"]["projection"]
    return {"format": TRACE_FORMAT,
            "id": trace_node_id(mem_id),
            "memory": mem_id,
            "date": today,
            "tool": "store/surprise.py",
            "formation_record": f"surprise-formation-{mem_id}",
            "memory_sha256": memory_sha256,
            "surprise_score": score["score"],
            "components": {"shape_error": score["shape_error"],
                           "value_error": score["value_error"],
                           "behavior_error":
                               score["behavior_error"]},
            "threshold": proj["outer_threshold"],
            "projection": proj,
            "decision": decision["decision"],
            "decision_record": decision}


# ---------------------------------------------------------------------------
# Formation on the gated path — form.py's mandatory legs, run against
# an arbitrary store directory, for a candidate given as source text.
# ---------------------------------------------------------------------------

def _provenance_verify(store_dir):
    r = subprocess.run([sys.executable,
                        str(Path(store_dir) / "provenance.py"),
                        "verify"],
                       capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode == 0, tail


def form_gated(store_dir, source_text, name, value, decision,
               today=GATE_DATE, important=False):
    """Form source_text into store_dir as the next memory index,
    through form.py's legs. Returns the formation record. The
    format leg's measurement is recorded (see module docstring);
    every soundness leg keeps its veto, with rollback. On success
    the formation trace (build_trace_record) is written and its
    node appended in the same transaction.

    Never-forget (BL-27 F-2): if the gate's own score clears
    importance.IMPORTANCE_SCORE_MIN, the formed memory is marked
    important in the same transaction — the marker lands on the
    memory's provenance node, and is cited in the formation
    record and the trace. The `important` parameter is the
    explicit override: mark regardless of score."""
    store_dir = Path(store_dir)
    mem_dir = store_dir / "memories"
    records_dir = store_dir / "records"
    omnic = distill.Omnic()
    fam = load_family(mem_dir)
    record = {"tool": "store/surprise.py", "date": today,
              "kind": "surprise-gated-formation",
              "gate_decision": decision["decision"],
              "surprise_score": decision["score"]["score"],
              "surprise_projection": decision["affect"]["projection"]}

    ok, msg = _provenance_verify(store_dir)
    record["precondition_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not verify"
        return record, 2
    if value <= 0 or value in {m["value"] for m in fam.values()} \
            or not name or '"' in name or "\n" in name:
        record["verdict"] = "ABORT: value/name guards (form.py's)"
        return record, 2

    n = max(fam) + 1
    mem_id = f"mem_{n}"
    record["candidate"] = {"id": mem_id, "value": value, "name": name,
                           "sha256": sha256(source_text.encode()),
                           "source": source_text}

    with tempfile.TemporaryDirectory(prefix="surprise-form-") as td:
        td = Path(td)
        cand = td / f"{mem_id}.omni"
        cand.write_text(source_text)

        leg = form.format_leg(source_text, fam)
        record["leg_format"] = {
            **leg,
            "role": "measurement — the deviation counted here is "
                    "the surprise witness; on the gated path the "
                    "format leg's family-conformance veto is "
                    "superseded by the gate's +1 surprise "
                    "projection. All soundness legs below kept "
                    "their veto."}
        comp = omnic.compile(cand, td / f"{mem_id}.omni_bc")
        record["leg_compile"] = comp
        if comp["exit"] != 0 or comp["bc_words"] != form.FAMILY_WORDS:
            record["verdict"] = "REJECT (compile): exit/words mismatch"
            return record, 1
        golden = form.packed_golden(value)
        runs = {ctx: omnic.run(cand, ctx) for ctx in (0, 5)}
        record["leg_golden"] = {"expected_packed": golden,
                                "runs": {str(k): v for k, v
                                         in runs.items()}}
        if any(r["value"] != golden or r["exit"] != 0
               for r in runs.values()):
            record["verdict"] = "REJECT (golden)"
            return record, 1

        target = mem_dir / f"{mem_id}.omni"
        if target.exists():
            record["verdict"] = "ABORT: target file already exists"
            return record, 2
        rec_file = records_dir / f"surprise-formation-{mem_id}-{today}.json"
        trace_file = records_dir / trace_record_name(mem_id, today)
        own_ids = []

        def rollback():
            if target.exists():
                target.unlink()
            # Surgical DAG rollback (BL-33 M-B): remove only
            # the nodes this transaction appended — never
            # restore snapshot bytes, which would erase
            # anything appended since (an importance marking
            # is Grok's example).
            provenance.remove_artifacts(store_dir, own_ids)
            if rec_file.exists():
                rec_file.unlink()
            if trace_file.exists():
                trace_file.unlink()

        target.write_text(source_text)
        comp2 = omnic.compile(target, td / f"written_{mem_id}.omni_bc")
        run2 = omnic.run(target, 0)
        record["leg_written_file"] = {"compile": comp2, "run": run2}
        if comp2["exit"] != 0 or comp2["bc_words"] != form.FAMILY_WORDS \
                or run2["value"] != golden:
            rollback()
            record["verdict"] = "REJECT (written file): rolled back"
            return record, 1

        reg = form.run_golden_walk(omnic, store_dir)
        act = form.activate(omnic, store_dir, n)
        record["leg_regression"] = {"golden_walk": reg,
                                    "direct_activation": act}
        if not reg["all_pass"] or act != value:
            rollback()
            record["verdict"] = "REJECT (regression): rolled back"
            return record, 1

        # The formation trace (Increment 6): the full decision,
        # persisted in the same transaction — the formation record
        # cites it, both files are written, then their DAG nodes
        # land in one DAG write, one verify, the same rollback.
        trace = build_trace_record(mem_id, decision,
                                   sha256(target.read_bytes()), today)
        # Never-forget (BL-27 F-2): the gate marks what it barely
        # predicted. The marker is computed from the decision
        # alone (importance.gate_marker), attached to the trace
        # and the formation record here — the success path only —
        # and set on the memory node in the DAG write below.
        marker = importance.gate_marker(decision, today)
        if marker is None and important:
            marker = importance.explicit_marker(today,
                                                at_formation=True)
        if marker is not None:
            trace["important"] = marker
            record["important"] = marker
        record["formation_trace"] = {
            "record": f"store/records/{trace_file.name}",
            "node": trace_node_id(mem_id),
            "surprise_score": trace["surprise_score"],
            "components": trace["components"],
            "threshold": trace["threshold"]}
        record["verdict"] = "FORMED"
        rec_file.write_text(json.dumps(record, indent=1) + "\n")
        trace_file.write_text(json.dumps(trace, indent=1) + "\n")

        parents_family = [fam[i]["id"] for i in sorted(fam)]
        new_nodes = []
        new_nodes.append({
            "artifact": {"file":
                         f"store/records/{rec_file.name}"},
            "id": f"surprise-formation-{mem_id}",
            "kind": "formation-record",
            "parents": parents_family,
            "produced_by": {"date": today,
                            "run": "surprise-gated-formation",
                            "tool": "store/surprise.py"},
            "sha256": sha256(rec_file.read_bytes()),
            "verdict": {"reading": "FORMED", "value": value,
                        "golden_packed": golden,
                        "surprise_score": decision["score"]["score"],
                        "surprise_trit":
                            decision["affect"]["projection"]["trit"]}})
        mem_node = {
            "artifact": {"file": f"store/memories/{mem_id}.omni"},
            "id": mem_id,
            "kind": "memory",
            "parents": [f"surprise-formation-{mem_id}"] + parents_family,
            "produced_by": {"date": today,
                            "run": "surprise-gated-formation",
                            "tool": "store/surprise.py"},
            "sha256": sha256(target.read_bytes())}
        if marker is not None:
            mem_node["important"] = marker
        new_nodes.append(mem_node)
        new_nodes.append({
            "artifact": {"file":
                         f"store/records/{trace_file.name}"},
            "id": trace_node_id(mem_id),
            "kind": "formation-trace",
            "memory": mem_id,
            "parents": [mem_id, f"surprise-formation-{mem_id}"],
            "produced_by": {"date": today,
                            "run": "surprise-gated-formation",
                            "tool": "store/surprise.py"},
            "sha256": sha256(trace_file.read_bytes()),
            "verdict": {"reading": decision["decision"],
                        "surprise_score": trace["surprise_score"],
                        "surprise_trit":
                            decision["affect"]["projection"]["trit"],
                        "threshold": trace["threshold"]}})
        # own_ids is the append's RETURN VALUE (BL-34 F-4):
        # rollback removes only ids this call proves it
        # appended — never an id another writer landed first.
        own_ids = provenance.append_artifacts(store_dir, new_nodes)

        ok, msg = _provenance_verify(store_dir)
        record["leg_provenance"] = {"pass": ok, "summary": msg}
        if not ok:
            rollback()
            record["verdict"] = "REJECT (provenance): rolled back"
            return record, 1
    return record, 0


# ---------------------------------------------------------------------------
# Scratch stores and fingerprints. Scratch roots live inside the repo
# so the DAG's two git_blob nodes still resolve under `git show`.
# ---------------------------------------------------------------------------

def copy_store(root):
    """Copy the real store into root/store and mirror every
    artifact file the DAG references outside store/ alongside it,
    so a copied provenance DAG verifies outside the real tree.
    The mirror set is DERIVED from the copied provenance.json
    itself — every node's `file` / `embedded_source_in` path that
    does not live under store/ is carried over — so a copy is
    complete by construction and cannot drift when future nodes
    reference new repo-root files. (The previous hardcoded mirror
    list — the whole mind/ tree, mode63/population.py,
    programs/mlp.omni — predated the construction adoptions and
    silently dropped their five programs/*.omni artifacts.)
    `git_blob` artifacts carry no files: they resolve by
    `git show` because scratch roots live inside the real repo
    (see regression()). Returns the store path."""
    root = Path(root)
    dst = root / "store"
    shutil.copytree(STORE_DIR, dst,
                    ignore=shutil.ignore_patterns("__pycache__"))
    dag = json.loads((dst / "provenance.json").read_text())
    mirrored = set()
    for node in dag["artifacts"]:
        art = node.get("artifact", {})
        for key in ("file", "embedded_source_in"):
            rel = art.get(key)
            if not rel or rel.startswith("store/") \
                    or rel in mirrored:
                continue
            mirrored.add(rel)
            src = REPO / rel
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, target)
            else:
                shutil.copy(src, target)
    return dst


def fingerprint(store_dir):
    """{relative path: sha256} for every file under store_dir."""
    store_dir = Path(store_dir)
    out = {}
    for p in sorted(store_dir.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(store_dir))] = sha256(p.read_bytes())
    return out


def append_decision_nodes(store_dir, decisions, today=GATE_DATE):
    """Append one DAG node per gate decision (artifact: the decision
    record file, written into the store's records/). Returns the
    node ids added. The decision record carries the score, the
    thresholds (inside the projection), and the projection."""
    store_dir = Path(store_dir)
    nodes = []
    for key, dec in decisions:
        rec_name = f"surprise-decision-{key}-{today}.json"
        rec_file = store_dir / "records" / rec_name
        # Rung 4 (BL-35 F-A2 Tier C call-out): this site's
        # only caller (gate leg 5) passes the scratch copy,
        # never the live store — verified in the rung-4
        # census — and the write is a fresh write anyway, so
        # a planted entry at the record name could not be
        # followed even if a future caller passed a live
        # store_dir.
        distill.fresh_write_text(
            rec_file, json.dumps(dec, indent=1) + "\n")
        node_id = f"surprise-decision-{key}-{today}"
        nodes.append({
            "artifact": {"file": f"store/records/{rec_name}"},
            "id": node_id,
            "kind": "surprise-gate-decision",
            "parents": ["affect-parameters-v1",
                        "distill-run-2026-12-03-grown"],
            "produced_by": {"date": today, "run": GATE_RUN_ID,
                            "tool": "store/surprise.py"},
            "sha256": sha256(rec_file.read_bytes()),
            "verdict": {"reading": dec["decision"],
                        "surprise_score": dec["score"]["score"],
                        "surprise_trit":
                            dec["affect"]["projection"]["trit"],
                        "outer_threshold":
                            dec["affect"]["projection"]
                            ["outer_threshold"]}})
    # One locked merge for the whole batch (BL-33 M-B).
    return provenance.append_artifacts(store_dir, nodes)


# ---------------------------------------------------------------------------
# The two pre-registered candidates.
# ---------------------------------------------------------------------------

def candidate_a(fam, today=GATE_DATE):
    """Predictable, in-family: value 60 at the known varying
    position, built by form.py's own surgery."""
    n = max(fam) + 1
    text = form.construct(n, "predicted control", 60, fam, today)
    spec = {"key": "A", "name": "predicted control", "value": 60,
            "construction": "form.construct surgery on mem_0: value "
                            "60 at the family's one varying position"}
    return text, spec


def candidate_b(fam, today=GATE_DATE):
    """Surprising in shape, same value: form.construct's output with
    the confidence expression (1 + 1) rewritten as (2 + 0) — a second
    varying position (three literal holes vs mem_0), behaviorally
    identical (golden 1602 at ctx 0 and 5), so the abstraction's
    shape cannot reproduce it while its behavior still passes every
    soundness leg."""
    n = max(fam) + 1
    text = form.construct(n, "surprise proof (shape)", 60, fam, today)
    text = text.replace("by store/form.py", "by store/surprise.py")
    text = text.replace(
        f"store/records/formation-mem_{n}-{today}.json",
        f"store/records/surprise-formation-mem_{n}-{today}.json")
    lines = text.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if "return (" in ln and "(1 + 1)" in ln:
            lines[i] = ln.replace("(1 + 1)", "(2 + 0)")
            break
    else:
        raise ValueError("candidate B: return line not found")
    text = "".join(lines)
    spec = {"key": "B", "name": "surprise proof (shape)", "value": 60,
            "construction": "form.construct surgery (value 60), then "
                            "the confidence expression (1 + 1) "
                            "rewritten as (2 + 0): a second varying "
                            "position, behaviorally identical"}
    return text, spec


# ---------------------------------------------------------------------------
# Gate legs 1, 2, 3, 5 — the scratch sequence.
# ---------------------------------------------------------------------------

def gate_sequence():
    """Run candidates A and B against a scratch copy of the store.
    Returns the evidence dict for legs 1/2/3/5. The scratch root is
    inside the repo (git_blob resolution) and is removed before
    returning; everything probative is in the evidence."""
    omnic = distill.Omnic()
    model = family_model(STORE_DIR)
    ev = {}
    with tempfile.TemporaryDirectory(prefix="surprise-gate-",
                                     dir=REPO) as td:
        scratch = copy_store(Path(td))
        smodel = family_model(scratch)
        f0 = fingerprint(scratch)

        # Leg 1 — predictable candidate does NOT form.
        a_text, a_spec = candidate_a(smodel["fam"])
        dec_a = decide(smodel, a_text, a_spec, omnic)
        f_after_a = fingerprint(scratch)
        ev["leg1_no_form"] = {
            "decision": dec_a,
            "store_byte_identical_after_decision": f_after_a == f0,
            "pass": dec_a["decision"] == "NO-FORM"
                    and dec_a["affect"]["projection"]["trit"] == 0
                    and f_after_a == f0}

        # Leg 2 — surprising candidate forms through all legs.
        b_text, b_spec = candidate_b(smodel["fam"])
        dec_b = decide(smodel, b_text, b_spec, omnic)
        form_rec, rc = form_gated(scratch, b_text, b_spec["name"],
                                  b_spec["value"], dec_b)
        mem9 = scratch / "memories" / "mem_9.omni"
        ev["leg2_form"] = {
            "decision": dec_b,
            "formation": {k: v for k, v in form_rec.items()
                          if k != "candidate"},
            "formation_candidate_sha256":
                form_rec.get("candidate", {}).get("sha256"),
            "mem_9_source": mem9.read_text() if mem9.exists() else None,
            "mem_9_sha256": sha256(mem9.read_bytes())
                            if mem9.exists() else None,
            "pass": dec_b["decision"] == "FORM"
                    and dec_b["affect"]["projection"]["trit"] == 1
                    and rc == 0
                    and form_rec.get("verdict") == "FORMED"}

        # Leg 3 — determinism: re-score and re-decide both
        # candidates against the pre-formation model; the score and
        # decision cores must be identical.
        def core(dec):
            return affect.canonical(
                {"score": dec["score"], "affect": dec["affect"],
                 "decision": dec["decision"]})
        a2_text, _ = candidate_a(model["fam"])
        b2_text, _ = candidate_b(model["fam"])
        dec_a2 = decide(model, a2_text, a_spec, omnic)
        dec_b2 = decide(model, b2_text, b_spec, omnic)
        ev["leg3_determinism"] = {
            "candidate_a_cores_identical": core(dec_a) == core(dec_a2),
            "candidate_b_cores_identical": core(dec_b) == core(dec_b2),
            "pass": core(dec_a) == core(dec_a2)
                    and core(dec_b) == core(dec_b2)}

        # Leg 5 — every decision a DAG node; the DAG verifies.
        added = append_decision_nodes(
            scratch, [("A", dec_a), ("B", dec_b)])
        ok, msg = _provenance_verify(scratch)
        f_end = fingerprint(scratch)
        mem_diff = {p: (f0.get(p), f_end.get(p))
                    for p in set(f0) | set(f_end)
                    if f0.get(p) != f_end.get(p)}
        ev["leg5_provenance"] = {
            "decision_nodes_added": added,
            "scratch_dag_verify": {"pass": ok, "summary": msg},
            "store_files_changed_by_run": sorted(mem_diff),
            "original_memories_byte_identical": all(
                f_end.get(f"memories/mem_{i}.omni")
                == f0.get(f"memories/mem_{i}.omni")
                for i in (0, 1, 3, 4, 5, 6, 7, 8)),
            "pass": ok and len(added) == 2}
        ev["scratch_dag_node_count"] = len(json.loads(
            (scratch / "provenance.json").read_text())["artifacts"])
    return ev


# ---------------------------------------------------------------------------
# Gate leg 4 — no regression.
# ---------------------------------------------------------------------------

def _written_record_path(stdout):
    """The path a writer states it wrote: the `run record: <path>`
    line conflicts.py and fact_conflicts.py print as their final
    line. A fresh run's record is read from the writer's own
    statement, so reader and writer agree by construction — the
    writer names its record with the RUN date, and any hardcoded
    date on the reader's side (the former GATE_DATE construction)
    silently breaks on every other day."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("run record:"):
            return Path(line.split(":", 1)[1].strip())
    raise ValueError("tool output has no 'run record:' line")


def _record_diff(a, b, skip):
    """Key-by-key diff of two JSON records, skipping volatile keys."""
    diffs = []
    for k in sorted(set(a) | set(b)):
        if k in skip:
            continue
        if a.get(k) != b.get(k):
            diffs.append(k)
    return diffs


def regression():
    """Leg 4, shell-level (the Increment 2 pattern): (a) the
    bypassed formation path reproduces mem_4..mem_8 from the
    pre-formation store state; (b) golden_walk over the current
    store; (c) conflicts.py and (d) fact_conflicts.py verdicts
    unchanged; (e) the affect gate tests still pass."""
    ev = {}
    omnic = distill.Omnic()
    env = dict(__import__("os").environ,
               OMNIC=omnic.bin, OMNI_DIR=omnic.dir)

    # (a) formation reproduction from the fd4faaf store state.
    with tempfile.TemporaryDirectory(prefix="surprise-repro-",
                                     dir=REPO) as td:
        root = Path(td)
        # The fd4faaf DAG also references mind/graph.omni,
        # mode63/population.py and programs/mlp.omni — archive
        # those paths at the same commit so its hashes verify.
        arc = subprocess.run(["git", "archive", "fd4faaf", "store",
                              "mind", "mode63", "programs"],
                             cwd=REPO, capture_output=True)
        subprocess.run(["tar", "-x", "-C", str(root)],
                       input=arc.stdout, check=True)
        sstore = root / "store"
        (sstore / "records").mkdir(exist_ok=True)
        for mod in ("form.py", "distill.py", "provenance.py",
                    "importance.py"):
            shutil.copy(STORE_DIR / mod, sstore / mod)
        # The recorded context: each memory's committed formation
        # record states the date it was formed under (its `date`
        # field; the record's filename carries the same date).
        # Reproduction supplies exactly that recorded date to the
        # scratch formation (form.py --date), so the claim under
        # test is "same inputs + same recorded context -> same
        # bytes": the date stays inside the formed bytes and their
        # hash (form.py's docstring), never normalized away, and
        # no date is hardcoded on this reader's side.
        committed_records = {}
        for n in (4, 5, 6, 7, 8):
            matches = sorted(RECORDS_DIR.glob(
                f"formation-mem_{n}-*.json"))
            if len(matches) != 1:
                raise ValueError(
                    f"expected exactly one committed formation "
                    f"record for mem_{n}, found {len(matches)}")
            committed_records[n] = (
                matches[0], json.loads(matches[0].read_text()))
        formed = {}
        dag_counts = []
        for n, value, name in [(4, 50, "formation proof"),
                               (5, 10, "formation proof (2)"),
                               (6, 20, "formation proof (3)"),
                               (7, 30, "formation proof (4)"),
                               (8, 40, "formation proof (5)")]:
            r = subprocess.run(
                [sys.executable, str(sstore / "form.py"), "form",
                 "--value", str(value), "--name", name,
                 "--date", committed_records[n][1]["date"]],
                capture_output=True, text=True, env=env)
            if r.returncode != 0:
                formed[str(value)] = {"error": r.stdout[-500:]}
                continue
            dag = json.loads((sstore / "provenance.json").read_text())
            dag_counts.append(len(dag["artifacts"]))
        for n in (4, 5, 6, 7, 8):
            f = sstore / "memories" / f"mem_{n}.omni"
            committed = committed_records[n][1]
            formed[f"mem_{n}"] = {
                "scratch_sha256": sha256(f.read_bytes())
                                  if f.exists() else None,
                "committed_sha256": committed["candidate"]["sha256"],
                "date_context": committed["date"],
                "match": f.exists() and sha256(f.read_bytes())
                         == committed["candidate"]["sha256"]}
        ok, msg = _provenance_verify(sstore)
        ev["formation_reproduction"] = {
            "context": {
                "claim": "same inputs + same recorded context "
                         "-> same bytes",
                "formation_dates": {
                    f"mem_{n}": committed_records[n][1]["date"]
                    for n in (4, 5, 6, 7, 8)},
                "source": "field 'date' of each memory's committed "
                          "formation record (store/records/"
                          "formation-mem_<n>-<date>.json), supplied "
                          "to the scratch formation via form.py "
                          "--date; the date remains inside the "
                          "formed bytes and their hash"},
            "formed": formed, "dag_node_counts": dag_counts,
            "final_dag_verify": {"pass": ok, "summary": msg},
            "pass": all(v.get("match") for k, v in formed.items()
                        if k.startswith("mem_"))
                    and dag_counts == [14, 16, 18, 20, 22] and ok}

    # (b)-(d) surfaces over a copy of the current store.
    with tempfile.TemporaryDirectory(prefix="surprise-surfaces-",
                                     dir=REPO) as td:
        root = Path(td)
        sstore = copy_store(root)
        reg = form.run_golden_walk(omnic, sstore)
        ev["golden_walk"] = {"all_pass": reg["all_pass"],
                             "cases": reg["cases"],
                             "pass": reg["all_pass"]}

        # conflicts.py: the committed check record predates the
        # grown corpus (9 cases over nodes {0,1,3}); it is not a
        # valid baseline for the current store. The Increment 2
        # standard applies: two fresh runs over the current store
        # must agree exactly and find 0 conflicts over 64 cases.
        def run_conflicts(out_name):
            out_c = root / out_name
            r = subprocess.run(
                [sys.executable, str(sstore / "conflicts.py"),
                 "--links", str(sstore / "links.txt"),
                 "--out-dir", str(out_c),
                 "--scratch", str(root / f"{out_name}-scratch")],
                capture_output=True, text=True, env=env)
            rec = json.loads(
                _written_record_path(r.stdout).read_text())
            return r.returncode, rec

        rc1, c1 = run_conflicts("out-conflicts-1")
        rc2, c2 = run_conflicts("out-conflicts-2")
        keys = ("case_surface", "cases", "conflicts")
        ev["conflicts"] = {
            "returncodes": [rc1, rc2],
            "cases": len(c1["cases"]),
            "conflicts_found": c1["conflicts"],
            "runs_identical": all(c1[k] == c2[k] for k in keys),
            "note": "the committed records/conflict-check record "
                    "predates mem_4..mem_8 (9 cases over nodes "
                    "{0,1,3}) and is stale as a baseline; two fresh "
                    "runs over the current store are compared "
                    "instead (the Increment 2 method)",
            "pass": rc1 == 0 and rc2 == 0
                    and len(c1["cases"]) == 64
                    and c1["conflicts"] == 0
                    and all(c1[k] == c2[k] for k in keys)}

        out_f = root / "out-fact"
        r = subprocess.run(
            [sys.executable, str(sstore / "fact_conflicts.py"),
             "--fixture", str(sstore / "fixtures" / "eve-facts.json"),
             "--out-dir", str(out_f)],
            capture_output=True, text=True, env=env)
        new_rec = json.loads(
            _written_record_path(r.stdout).read_text())
        old_rec = json.loads(
            (RECORDS_DIR / f"fact-conflict-check-{GATE_DATE}.json")
            .read_text())
        diffs = _record_diff(old_rec, new_rec,
                             skip={"date", "fixture", "minted"})
        minted_same = sorted(Path(p).name for p in old_rec["minted"]) \
            == sorted(Path(p).name for p in new_rec["minted"])
        ev["fact_conflicts"] = {"returncode": r.returncode,
                                "differing_keys": diffs,
                                "minted_basenames_identical": minted_same,
                                "pass": r.returncode == 0 and not diffs
                                        and minted_same}

    # (e) affect gate tests, unmodified — run in two states.
    # The criteria encode the contract test_affect.py asserts
    # since chain item #6 (commit 86767b7 rewrote TestProvenance
    # into two legs): register_run honours its full idempotence
    # contract — into a DAG not yet containing the gate run it
    # adds (and reports) exactly {the parameters node, the run
    # record, one node per projection}; into a copy of the real
    # DAG — which has contained the run since Increment 2's
    # registration — it adds and reports nothing; in both legs
    # every projection is present as a node and the DAG verifies
    # via provenance.py itself. The test constructs both states
    # itself (an empty DAG; a copy of the containing store's
    # DAG), so the suite is no longer state-sensitive, and this
    # leg requires the full suite, 6/6, in each state it runs:
    # (i) the current store; (ii) a scratch copy of the current
    # store — the state this regression itself works against,
    # whose copied DAG must still satisfy the idempotency leg
    # and verify. The superseded criteria (tolerate the
    # TestProvenance failure in the current state; require 6/6
    # only against a planted pre-registration DAG, 26 nodes from
    # build/eve-contradiction-test) encoded the first-registration
    # contract 86767b7 replaced, and are retired with it: against
    # the planted DAG the rewritten idempotency leg cannot hold,
    # because it reads the containing store's DAG as the real DAG
    # and the planted one does not contain the run.
    def run_affect_tests(test_file):
        r = subprocess.run([sys.executable, str(test_file)],
                           capture_output=True, text=True, env=env)
        fails = [ln.split("FAIL: ")[1].split(" ")[0]
                 for ln in r.stderr.splitlines()
                 if ln.startswith("FAIL: ")]
        return r.returncode, fails

    rc_cur, fails_cur = run_affect_tests(
        STORE_DIR / "tests" / "test_affect.py")
    with tempfile.TemporaryDirectory(prefix="surprise-affect-",
                                     dir=REPO) as td:
        root = Path(td)
        sstore = copy_store(root)
        rc_copy, fails_copy = run_affect_tests(
            sstore / "tests" / "test_affect.py")
    ev["affect_tests"] = {
        "current_state": {"returncode": rc_cur, "failures": fails_cur},
        "copied_current_state": {"returncode": rc_copy,
                                 "failures": fails_copy},
        "disclosed_finding": "store/tests/test_affect.py as "
            "rewritten by 86767b7 (chain item #6): TestProvenance "
            "asserts register_run's full idempotence contract "
            "(exact add-set {parameters node, run record, one "
            "node per projection} on fresh registration; adds "
            "and reports nothing against the real DAG; every "
            "projection present; the DAG verifies in both legs). "
            "This leg requires the full suite to pass 6/6 in the "
            "current state and against a copy of it; no failure "
            "is tolerated in either state. (The key name is kept "
            "from the superseded criteria: test_surprise.py "
            "reads it as the assertion diagnostic.)",
        "pass": rc_cur == 0 and fails_cur == []
                and rc_copy == 0 and fails_copy == []}
    ev["pass"] = all(ev[k]["pass"] for k in
                     ("formation_reproduction", "golden_walk",
                      "conflicts", "fact_conflicts", "affect_tests"))
    return ev


# ---------------------------------------------------------------------------
# The official gate run.
# ---------------------------------------------------------------------------

def gate_run(out_path, register=False, out_fd=None):
    ev = gate_sequence()
    reg = regression()
    record = {"format": "omni-mind-surprise-gate-run/1",
              "id": GATE_RUN_ID, "date": GATE_DATE,
              "tool": "store/surprise.py",
              "design": "prediction-error (surprise) gate in front of "
                        "store/form.py formation; see module "
                        "docstring for the metric and the gate",
              "leg1_no_form": ev["leg1_no_form"],
              "leg2_form": ev["leg2_form"],
              "leg3_determinism": ev["leg3_determinism"],
              "leg4_no_regression": reg,
              "leg5_provenance": ev["leg5_provenance"],
              "scratch_dag_node_count": ev["scratch_dag_node_count"]}
    record["attempts"] = (
        "Attempt 1 of this gate run FAILED on defects in this "
        "increment's own scratch/regression harness, not in the "
        "gated design: scratch store copies did not mirror the "
        "DAG's repo-level artifacts (mind/graph.omni, "
        "mode63/population.py, programs/mlp.omni), so copied DAGs "
        "failed verify with 3 resolution failures and legs 2/5/4a "
        "aborted on the precondition; the conflicts comparison "
        "used the stale committed record (9 cases, pre-growth) as "
        "its baseline; the fact-conflict comparison counted "
        "absolute minted paths as differences; and the run "
        "registered its FAILED record in the real DAG (rolled "
        "back: provenance.json restored to 42/42 before attempt "
        "2). All defects fixed in store/surprise.py; attempt 2 is "
        "the run recorded below. Attempt 1 also exposed a genuine "
        "finding, kept: Increment 2's TestProvenance case is "
        "state-sensitive (see leg 4, affect_tests).")
    record["verdict"] = (
        "GATE PASSED" if all([ev["leg1_no_form"]["pass"],
                              ev["leg2_form"]["pass"],
                              ev["leg3_determinism"]["pass"],
                              reg["pass"],
                              ev["leg5_provenance"]["pass"]])
        else "GATE FAILED — increment REJECTED")
    out_path = Path(out_path)
    # The run record lands on a fresh inode (write-guard judge
    # F1), relative to the --out parent descriptor main
    # anchored before the run when one was passed (BL-31 H1:
    # a hardlink planted at the target mid-run — Grok's proven
    # shape against this very write — is unlinked, never
    # written through; a parent swap cannot redirect the
    # write either).
    distill.fresh_write_text(out_path,
                             json.dumps(record, indent=1) + "\n",
                             dir_fd=out_fd)
    print(f"surprise gate run: {record['verdict']} -> {out_path}")
    if register and record["verdict"].startswith("GATE PASSED"):
        # Registration is a locked merge (BL-33 M-B): the
        # node lands in the current DAG under the store's
        # provenance lock; append_artifacts skips it if the
        # id is already present.
        added = provenance.append_artifacts(STORE_DIR, [{
                "artifact": {"file": "store/records/"
                                     + out_path.name},
                "id": GATE_RUN_ID,
                "kind": "surprise-gate-run-record",
                "parents": ["distill-run-2026-12-03-grown",
                            "affect-run-2026-12-03-gate-scenario"],
                "produced_by": {"date": GATE_DATE, "run": GATE_RUN_ID,
                                "tool": "store/surprise.py"},
                "sha256": sha256(out_path.read_bytes()),
                "verdict": {"reading": record["verdict"]}}])
        if added:
            ok, msg = _provenance_verify(STORE_DIR)
            print(f"provenance: registered {GATE_RUN_ID}; "
                  f"verify: {msg}")
            if not ok:
                return 1
    return 0 if record["verdict"].startswith("GATE PASSED") else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("score")
    s1.add_argument("--value", type=int, required=True)
    s1.add_argument("--name", required=True)
    s2 = sub.add_parser("score-source")
    s2.add_argument("--file", required=True)
    s2.add_argument("--value", type=int, default=None)
    s3 = sub.add_parser("gate-run")
    s3.add_argument("--out", required=True)
    s3.add_argument("--register", action="store_true")
    sub.add_parser("regression")
    args = ap.parse_args(argv)

    omnic = distill.Omnic()
    if args.cmd == "score":
        model = family_model(STORE_DIR)
        n = max(model["fam"]) + 1
        text = form.construct(n, args.name, args.value,
                              model["fam"], GATE_DATE)
        spec = {"key": "adhoc", "name": args.name, "value": args.value,
                "construction": "form.construct surgery on mem_0"}
        print(json.dumps(decide(model, text, spec, omnic), indent=1))
        return 0
    if args.cmd == "score-source":
        model = family_model(STORE_DIR)
        text = Path(args.file).read_text()
        spec = {"key": "adhoc", "name": "external source",
                "value": args.value,
                "construction": f"source file {args.file}"}
        print(json.dumps(decide(model, text, spec, omnic), indent=1))
        return 0
    if args.cmd == "gate-run":
        # BL-30 N-3: refuse an --out that would overwrite store
        # content — by location or by inode identity — before
        # the gate runs (the record is written last; the shared
        # check is distill.out_refusal, this tool's own gate
        # record file allowed by exact path — BL-31 M1).
        # Boundary (write-guard judge F2): this guard protects
        # the designated --out target; an actor who can already
        # write inside the store itself is outside the model.
        refusal = distill.out_refusal(
            args.out, store_dir=STORE_DIR,
            allow_files=(RECORDS_DIR / GATE_RECORD_FILE,))
        if refusal is not None:
            print(f"surprise: --out {args.out!r} refused: "
                  f"{refusal}; refused before any write",
                  file=sys.stderr)
            return 2
        try:
            out_fd = distill.anchor_out_dir(
                args.out, store_dir=STORE_DIR,
                allow_files=(RECORDS_DIR / GATE_RECORD_FILE,))
        except OSError as e:
            print(f"surprise: --out {args.out!r} refused: its "
                  f"parent directory cannot be anchored ({e}); "
                  f"refused before any write", file=sys.stderr)
            return 2
        return gate_run(Path(args.out), register=args.register,
                        out_fd=out_fd)
    if args.cmd == "regression":
        reg = regression()
        print(json.dumps({k: reg[k] for k in
                          ("formation_reproduction", "golden_walk",
                           "conflicts", "fact_conflicts",
                           "affect_tests", "pass")}, indent=1))
        return 0 if reg["pass"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
