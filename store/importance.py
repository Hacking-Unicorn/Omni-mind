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

  ENFORCEMENT lives at every replacement path the store has —
  the paths that can select an existing memory and rewrite it
  as (or into) an abstraction. As of this writing they are
  exactly four, and each one enforces:

    - distill.py refuses a run whose pair names an important
      memory (the pair defines the abstraction; there is no run
      without it) and excludes an important instance from the
      rewrite set, recording the exclusion in the gate record.
    - consolidate.py's scheduler keeps important memories out
      of both replay orders, recording the exemption.
    - subtree_consolidate.py and mass_consolidate.py build
      replay orders over a corpus that includes store/memories;
      they drop marked memories from every order and record
      the exemption in their run records (BL-30 N-2: these two
      were marker-blind until this rung — the earlier claim
      that distill + consolidate were the only replacement
      paths was wrong, and this paragraph is its correction).

  The enumeration is kept honest mechanically, not by this
  prose: tests/test_never_forget.py's replacement-path
  enumeration scans every store module for the
  memory-enumeration idioms in use in this codebase (its
  SIGNALS set) and asserts each module matching one either
  imports this module or carries a reasoned exemption in
  the test. The pin is exactly as wide as that signal
  set — it grew a path-glob signal when a cold judge found
  curriculum.py enumerating memories in an idiom the set
  did not cover (2026-12-07) — and a future driver in a
  still-new idiom must extend the set as part of landing. Nothing else in the codebase selects a memory for
  forgetting, decay, or replacement: nothing deletes a memory
  file (every unlink/rmtree in store/ targets scratch,
  rollback, or a derived index), and affect.py's decay acts on
  signal state, not on memories. A future path that selects
  memories inherits the obligation: check importance before
  selecting, and skip the marked.

  ENFORCEMENT FAILS CLOSED (BL-30 N-4): the enforcement call
  sites use the strict readers (important_ids_strict,
  is_important_strict, exempt_members), which raise
  ImportanceUndetermined when the DAG cannot be loaded — a
  corrupt or missing provenance.json is never read as "nothing
  is marked". The tolerant readers (is_important,
  important_ids) remain for read-only paths (the CLI, the
  ancestry view), where an unreadable marker state asserting
  nothing is the honest display; enforcement never uses them.

  PROTECTION IS KEYED BY RECORD, NOT CONTENT (N-6, ratified by
  Caleb 2026-12-07): the marker lives on one memory's
  provenance node, under its id. A byte-for-byte copy of a
  marked memory's content under a new id is a NEW memory —
  unmarked, trit 0 — and the original's protection does not
  transfer to it. The original remains protected under its own
  record; the copy earns (or is given) its own marker on its
  own merits, or it is ordinary, replaceable knowledge.

  THREAT-MODEL BOUNDARY, stated once here and at each guard:
  the guards in this codebase protect DESIGNATED targets —
  distill's work directories and --out paths, the consolidate
  drivers' orders, confined writes. An actor who can already
  write inside the store itself (editing memories,
  provenance.json, or these modules directly) is outside the
  model: no guard here claims to survive its own store being
  rewritten underneath it. What the marker system does claim
  is narrower and checkable: no tool in the codebase, run as
  designed, will select a marked memory for replacement — and
  provenance verify detects a marker that was stripped,
  forged, or mismatched by hand (BL-30 N-4).

Usage:
  python3 importance.py list                 # marked memories
  python3 importance.py check mem_N          # trit: +1 marked, 0 not
  python3 importance.py mark mem_N [--reason TEXT] [--date D]

Environment: none (pure store reads/writes, stdlib only).
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import date as _date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402  (the DAG lock + merge helpers,
                   # BL-33 M-B)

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


class ImportanceUndetermined(Exception):
    """The store's marker state could not be determined — the
    DAG is missing, unreadable, or not the expected shape.
    Enforcement raises this rather than guess: an undetermined
    marker state must never be read as 'nothing is marked'
    (BL-30 N-4, fail closed)."""


def load_dag_strict(store_dir):
    """load_dag for enforcement: any failure to load or parse
    the DAG — or a DAG without an artifacts list — raises
    ImportanceUndetermined with the reason."""
    try:
        dag = load_dag(store_dir)
    except Exception as e:
        raise ImportanceUndetermined(
            f"cannot load the provenance DAG at "
            f"{dag_file(store_dir)}: {e}") from e
    if not isinstance(dag, dict) \
            or not isinstance(dag.get("artifacts"), list):
        raise ImportanceUndetermined(
            f"the provenance DAG at {dag_file(store_dir)} has "
            f"no artifacts list; marker state undetermined")
    return dag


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
    Tolerant reader for READ-ONLY paths (the CLI, displays):
    a store with no provenance.json, or a memory with no node,
    is unmarked (0), never an error — an unreadable marker
    state asserts nothing, and a display may say so. Enforcement
    never calls this: it uses is_important_strict, which
    refuses to proceed when the state is undetermined
    (BL-30 N-4)."""
    try:
        dag = load_dag(store_dir)
    except Exception:
        return False
    return marker_of(memory_node(dag, mem_id)) is not None


def important_ids(store_dir):
    """All marked memory ids in the store at store_dir, sorted.
    Tolerant (read-only paths): an unloadable DAG yields []."""
    try:
        dag = load_dag(store_dir)
    except Exception:
        return []
    return sorted(a["id"] for a in dag["artifacts"]
                  if a.get("kind") == "memory"
                  and marker_of(a) is not None)


def is_important_strict(store_dir, mem_id):
    """is_important for enforcement: raises
    ImportanceUndetermined when the marker state cannot be
    determined. A memory with no node in a loadable DAG is
    unmarked (the DAG is the record of record); a DAG that
    cannot be loaded at all is never 'unmarked'."""
    dag = load_dag_strict(store_dir)
    return marker_of(memory_node(dag, mem_id)) is not None


def important_ids_strict(store_dir):
    """important_ids for enforcement: raises
    ImportanceUndetermined when the marker state cannot be
    determined (BL-30 N-4)."""
    dag = load_dag_strict(store_dir)
    return sorted(a["id"] for a in dag["artifacts"]
                  if a.get("kind") == "memory"
                  and marker_of(a) is not None)


def member_memory_id(member):
    """The memory id a corpus member path names, or None if the
    member is not a stored memory. Corpus members are repo-
    relative paths (subtree_consolidate's scan); a stored memory
    is any member whose parent directory is a memories/ dir and
    whose stem is the memory's id (store/memories/mem_1.omni ->
    mem_1)."""
    p = Path(member)
    if p.parent.name == "memories" and p.suffix == ".omni":
        return p.stem
    return None


def exempt_members(store_dir, members):
    """The subset of `members` (corpus member paths, in the
    order given) that are never-forget-marked memories — the
    members an enforcement point must drop from any replacement
    order it builds. Strict: raises ImportanceUndetermined when
    the marker state cannot be determined (BL-30 N-2 + N-4;
    shared by subtree_consolidate and mass_consolidate so the
    two drivers cannot drift apart on what 'marked' means)."""
    marked = set(important_ids_strict(store_dir))
    return [m for m in members
            if member_memory_id(m) in marked]


def marker_shape_defect(marker):
    """None if `marker` is a well-formed never-forget marker,
    else a message naming the defect. The shape is this
    module's contract: a dict with marked_by one of the two
    marking paths, an ISO calendar date, and a basis dict.
    provenance.py's verify uses the same rules (restated there
    so the verifier stays standalone) to detect hand-edited
    markers (BL-30 N-4)."""
    if not isinstance(marker, dict):
        return "marker is not an object"
    if marker.get("marked_by") not in ("formation-gate",
                                       "explicit"):
        return f"marked_by {marker.get('marked_by')!r} is not " \
               f"a marking path"
    try:
        _date.fromisoformat(marker.get("date"))
    except (TypeError, ValueError):
        return f"date {marker.get('date')!r} is not an ISO " \
               f"calendar date"
    if not isinstance(marker.get("basis"), dict):
        return "basis is missing or not an object"
    return None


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
    dag = json.loads(dag_path.read_bytes())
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
    record["marker"] = marker
    record["memory_sha256"] = node["sha256"]
    record["verdict"] = "MARKED"
    record_text = json.dumps(record, indent=1) + "\n"

    # The DAG mutation is a LOCKED MERGE (BL-33 M-B): the
    # marker is applied to a fresh read under the store's
    # provenance lock, so a registration another tool appends
    # concurrently is preserved — and this function's own
    # rollback, below, removes only its own delta. The
    # pre-BL-33 shape restored a snapshot's bytes, the exact
    # erasure M-B names (in curriculum's hands there; the
    # shape is banned store-wide, this site included).
    #
    # Rung 4 (BL-35 F-A2 Tier B): the marking record file is
    # created INSIDE the locked transaction, with
    # O_CREAT|O_EXCL — create-or-fail makes "the record file
    # does not already exist" a property of the write
    # itself, not a check-then-write pair outside the lock
    # (the pre-rung-4 shape tested rec_file.exists() here,
    # then wrote the file bare, then entered the lock: two
    # concurrent markings could both pass the check).
    created = []

    def _apply(dag_now):
        node_now = memory_node(dag_now, mem_id)
        if node_now is None:
            raise ValueError(f"no memory node {mem_id!r} in "
                             f"the DAG at write time")
        if marker_of(node_now) is not None:
            raise ValueError(f"{mem_id!r} was marked "
                             f"concurrently; this marking "
                             f"stands down")
        try:
            fd = os.open(rec_file,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                         0o666)
        except FileExistsError:
            raise ValueError(
                "marking record file already exists: "
                f"{rec_file.name}")
        created.append(True)
        with os.fdopen(fd, "wb") as fh:
            fh.write(record_text.encode())
        marking_node = {
            "artifact": {"file": f"store/records/"
                                 f"{rec_file.name}"},
            "id": marking_node_id(mem_id),
            "kind": "importance-marking",
            "memory": mem_id,
            "parents": [mem_id],
            "produced_by": {"date": today,
                            "run": "importance-marking",
                            "tool": "store/importance.py"},
            "sha256": sha256(record_text.encode()),
            "verdict": {"reading": "MARKED",
                        "marked_by": "explicit"}}
        apply_marker(dag_now, mem_id, marker)
        dag_now["artifacts"].append(marking_node)

    try:
        provenance.update_dag(store_dir, _apply)
    except ValueError as e:
        if created and rec_file.exists():
            rec_file.unlink()
        record["verdict"] = f"ABORT: {e}"
        return record, 2

    def rollback():
        def _unapply(dag_now):
            node_now = memory_node(dag_now, mem_id)
            if node_now is not None \
                    and marker_of(node_now) == marker:
                node_now.pop("important", None)
            dag_now["artifacts"] = [
                a for a in dag_now["artifacts"]
                if a["id"] != marking_node_id(mem_id)]
        provenance.update_dag(store_dir, _unapply)
        if rec_file.exists():
            rec_file.unlink()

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
