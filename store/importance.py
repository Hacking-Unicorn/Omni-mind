#!/usr/bin/env python3
"""The never-forget marker — Caleb's founding constraint, as code.

Caleb's rule, stated 2026-12-03 and recorded in MEMORY.md before
any forgetting mechanism existed in Mind, verbatim in force:

    "We don't want to forget memories that are important, ever."

Until this module the rule was doctrine only (Grok's BL-27 audit,
finding F-2): no `important` marker existed anywhere in the code,
so nothing structural prevented a future forgetting, decay, or
replacement-by-abstraction path from taking an important memory.
This module is the marker and its enforcement seam:

  THE MARKER lives on the memory's node in store/provenance.json
  as an "important" field:

      "important": {"marked_by": "formation-gate" | "explicit",
                    "date": "YYYY-MM-DD",
                    "basis": {...the evidence the marking rests on}}

  The DAG node is the memory's record of record: the field is
  persisted with the store, carried by every store copy
  (surprise.copy_store copies provenance.json), and visible in the
  audit view (provenance.py ancestry tags a marked node). It does
  NOT live in the memory's .omni bytes: those bytes are the
  content the node's sha256 covers, and a protection flag must be
  able to land on an existing memory without rewriting the memory
  it protects. Absence of the field is the unmarked state — trit
  discipline: unmarked is 0 (not asserted important), never a
  stored false.

  MARKING PATHS, two, both recorded:
    - the formation gate (surprise.py): a candidate formed through
      the surprise gate whose composite prediction-error score is
      at least IMPORTANCE_SCORE_MIN is marked at formation, basis
      = the gate's own decision record (score, components,
      projection). See the constant's comment for its derivation.
    - explicit marking: form.py --important at formation time, or
      this module's `mark` command on an existing memory. The
      post-hoc path is a transaction in form.py's style: a marking
      record file (store/records/importance-marking-<mem>-<date>
      .json), one DAG node of kind "importance-marking" parented
      on the memory, the field set on the memory node in the same
      DAG write, the DAG verified, rollback on any failure.

  ENFORCEMENT lives at the only replacement path the store has:
  distill.py refuses a run whose pair names an important memory
  (the pair defines the abstraction; there is no run without it)
  and excludes an important instance from the rewrite set,
  recording the exclusion in the gate record. consolidate.py's
  scheduler keeps important memories out of both replay orders.
  No other forgetting-adjacent path over memories exists in the
  codebase as of this writing: nothing deletes a memory file
  (every unlink/rmtree in store/ targets scratch, rollback, or a
  derived index), and affect.py's decay acts on signal state, not
  on memories. The guard is stated here so a future path knows
  its obligation: check is_important() before selecting a memory
  for forgetting, decay, or replacement, and skip it.

Usage:
  python3 importance.py list                 # marked memories
  python3 importance.py check mem_N          # trit: +1 marked, 0 not
  python3 importance.py mark mem_N [--reason TEXT] [--date D]

Environment: none (pure store reads/writes, stdlib only).
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
RECORDS_DIR = STORE_DIR / "records"

# The formation-gate importance bar, on surprise.py's composite
# score (the max of the shape / value / behavior prediction
# errors, each in [0, 1]). Declared here as a design constant, in
# form.py's FAMILY_VALUE_MAX style — stated, not a silent side
# effect of some other check:
#
#   Formation itself requires the surprise projection at trit +1,
#   which the affect layer reaches at a score of ~0.2143 (delta
#   after decay must clear the 0.1875 outer threshold over the
#   0.125 baseline). Importance is the stronger claim and takes
#   the stronger bar: the candidate's worst violated expectation
#   is at least half of the maximal prediction error (0.5 on the
#   score's own [0, 1] scale). A memory the system half-maximally
#   failed to predict is one it must never be allowed to lose;
#   a merely formable surprise (0.2143 < score < 0.5) is kept,
#   but not placed in the protected class.
IMPORTANCE_SCORE_MIN = 0.5

MARKER_FORMAT = "omni-mind-importance-marking/1"


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def dag_file(store_dir):
    return Path(store_dir) / "provenance.json"


def load_dag(store_dir):
    return json.loads(dag_file(store_dir).read_text())


def memory_node(dag, mem_id):
    """The DAG node for a stored memory, or None."""
    for a in dag["artifacts"]:
        if a["id"] == mem_id and a.get("kind") == "memory":
            return a
    return None


def marker_of(node):
    """The node's never-forget marker dict, or None if unmarked."""
    if node is None:
        return None
    m = node.get("important")
    return m if isinstance(m, dict) else None


def is_important(store_dir, mem_id):
    """True iff mem_id's provenance node carries the marker.
    A store with no provenance.json, or a memory with no node,
    is unmarked (0), never an error: the guard that calls this
    must fail toward keeping memories, and an unreadable marker
    state asserts nothing."""
    try:
        dag = load_dag(store_dir)
    except Exception:
        return False
    return marker_of(memory_node(dag, mem_id)) is not None


def important_ids(store_dir):
    """All marked memory ids in the store at store_dir, sorted."""
    try:
        dag = load_dag(store_dir)
    except Exception:
        return []
    return sorted(a["id"] for a in dag["artifacts"]
                  if a.get("kind") == "memory"
                  and marker_of(a) is not None)


def gate_marker(decision, today):
    """The formation-gate marker for a surprise.decide() decision
    record, or None if the decision's score is below the bar.
    The basis is the gate's own evidence: the composite score,
    its three components, and the projection that admitted the
    memory — so a later reader can re-derive why this memory is
    protected without trusting this module's say-so."""
    score = decision["score"]["score"]
    if score < IMPORTANCE_SCORE_MIN:
        return None
    proj = decision["affect"]["projection"]
    return {"marked_by": "formation-gate",
            "date": today,
            "basis": {"rule": "surprise score >= "
                              "IMPORTANCE_SCORE_MIN at formation",
                      "surprise_score": score,
                      "score_min": IMPORTANCE_SCORE_MIN,
                      "components": {
                          "shape_error":
                              decision["score"]["shape_error"],
                          "value_error":
                              decision["score"]["value_error"],
                          "behavior_error":
                              decision["score"]["behavior_error"]},
                      "projection_trit": proj["trit"],
                      "outer_threshold": proj["outer_threshold"]}}


def explicit_marker(today, reason=None, at_formation=False):
    """The explicit-marking marker: a human/operator decision,
    recorded as such — no score is claimed for it."""
    basis = {"rule": "explicit marking by the operator"}
    if at_formation:
        basis["rule"] = "explicit marking at formation time"
    if reason:
        basis["reason"] = reason
    return {"marked_by": "explicit", "date": today, "basis": basis}


def apply_marker(dag, mem_id, marker):
    """Set the marker on mem_id's memory node in an in-memory DAG
    (the caller's transaction writes and verifies it). Raises
    ValueError if the store has no such memory node."""
    node = memory_node(dag, mem_id)
    if node is None:
        raise ValueError(f"no memory node {mem_id!r} in the DAG")
    node["important"] = marker
    return node


def marking_node_id(mem_id):
    return f"importance-marking-{mem_id}"


def marking_record_name(mem_id, today):
    return f"importance-marking-{mem_id}-{today}.json"


def _provenance_verify(store_dir):
    r = subprocess.run([sys.executable,
                        str(Path(store_dir) / "provenance.py"),
                        "verify"],
                       capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode == 0, tail


def mark_memory(store_dir, mem_id, today=None, reason=None):
    """Post-hoc explicit marking of an existing memory, as one
    transaction (form.py's discipline): precondition DAG verify;
    write the marking record; set the field on the memory node
    and append the marking node in one DAG write; verify again;
    roll back on any failure. Returns (record, exit_code):
    0 marked (or already marked — idempotent, recorded as such),
    1 post-write rejection (rolled back), 2 abort (nothing
    written)."""
    store_dir = Path(store_dir)
    if today is None:
        today = _date.today().isoformat()
    else:
        try:
            today = _date.fromisoformat(today).isoformat()
        except ValueError:
            return {"tool": "store/importance.py",
                    "kind": "importance-marking",
                    "verdict": f"ABORT: date {today!r} is not an "
                               f"ISO calendar date"}, 2
    record = {"format": MARKER_FORMAT, "tool": "store/importance.py",
              "kind": "importance-marking", "memory": mem_id,
              "date": today}

    ok, msg = _provenance_verify(store_dir)
    record["precondition_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not verify"
        return record, 2

    dag_path = dag_file(store_dir)
    dag_before = dag_path.read_bytes()
    dag = json.loads(dag_before)
    node = memory_node(dag, mem_id)
    if node is None:
        record["verdict"] = f"ABORT: no memory node {mem_id!r} " \
                            f"in the store's DAG"
        return record, 2
    existing = marker_of(node)
    if existing is not None:
        record["marker"] = existing
        record["verdict"] = "ALREADY MARKED: the memory already " \
                             "carries the never-forget marker; " \
                             "nothing written"
        return record, 0

    marker = explicit_marker(today, reason=reason)
    rec_file = store_dir / "records" / \
        marking_record_name(mem_id, today)
    if rec_file.exists():
        record["verdict"] = "ABORT: marking record file already " \
                            "exists"
        return record, 2
    record["marker"] = marker
    record["memory_sha256"] = node["sha256"]
    record["verdict"] = "MARKED"
    rec_file.write_text(json.dumps(record, indent=1) + "\n")

    def rollback():
        dag_path.write_bytes(dag_before)
        if rec_file.exists():
            rec_file.unlink()

    apply_marker(dag, mem_id, marker)
    dag["artifacts"].append({
        "artifact": {"file": f"store/records/{rec_file.name}"},
        "id": marking_node_id(mem_id),
        "kind": "importance-marking",
        "memory": mem_id,
        "parents": [mem_id],
        "produced_by": {"date": today, "run": "importance-marking",
                        "tool": "store/importance.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": "MARKED", "marked_by": "explicit"}})
    dag_path.write_text(json.dumps(dag, indent=1) + "\n")

    ok, msg = _provenance_verify(store_dir)
    record["leg_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        rollback()
        record["verdict"] = "REJECT (provenance): rolled back"
        return record, 1
    return record, 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    c = sub.add_parser("check")
    c.add_argument("mem")
    m = sub.add_parser("mark")
    m.add_argument("mem")
    m.add_argument("--reason", default=None)
    m.add_argument("--date", default=None,
                   help="marking date (ISO); default: today")
    args = ap.parse_args()
    if args.cmd == "list":
        ids = important_ids(STORE_DIR)
        for mid in ids:
            dag = load_dag(STORE_DIR)
            mk = marker_of(memory_node(dag, mid))
            print(f"{mid}: marked_by={mk['marked_by']} "
                  f"date={mk['date']}")
        print(f"importance: {len(ids)} marked "
              f"{'memory' if len(ids) == 1 else 'memories'}")
        return 0
    if args.cmd == "check":
        marked = is_important(STORE_DIR, args.mem)
        print(f"importance check {args.mem}: "
              f"{'+1 (important — never forget)' if marked else '0 (unmarked)'}")
        return 0
    if args.cmd == "mark":
        record, rc = mark_memory(STORE_DIR, args.mem,
                                 today=args.date, reason=args.reason)
        print(json.dumps(record, indent=1))
        return rc
    return 2


if __name__ == "__main__":
    sys.exit(main())
