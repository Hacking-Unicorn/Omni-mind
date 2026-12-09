#!/usr/bin/env python3
"""Provenance DAG reader/verifier for the Omni-Mind store.

The DAG lives in store/provenance.json (format omni-mind-provenance/1):
every artifact the system produces — a stored memory, a distill
candidate and its verdict record, a tuner adoption — records its
content hash (SHA-256), its parents, and its producing run.

Usage:
  python3 provenance.py ancestry <node-id>   # walk parents to the roots
  python3 provenance.py verify               # re-check every content hash
                                             # and the graph's structure

Artifact locations: a working-tree file, a git blob (rev:path), or a
source string embedded in a JSON record field. `verify` recomputes
each hash from its location and fails loudly on any mismatch, on a
parent that names no node, or on a cycle. Stdlib only, following the
repo's host-side pattern (distill.py, run_store.sh).

`verify` also checks never-forget marker consistency (BL-30 N-4,
store/importance.py): a memory node's `important` marker lives
outside the content its hash covers, so the hash pass alone cannot
see a hand-edited marker. A marker must be well-formed AND backed
by the record that created it — the importance-marking node's
record, or the formation record that is the memory's parent — and
a backing record whose memory carries no marker (or a different
one) is a stripped or forged marker: reported, exit nonzero.
The reconciliation also runs the other way (BL-34 F-3): a
marking RECORD whose verdict is MARKED but which no
importance-marking node names is an orphaned marking — the
marking was erased from the DAG while its record survived —
and is likewise reported, exit nonzero.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
DAG_FILE = STORE_DIR / "provenance.json"
LOCK_NAME = ".provenance.lock"


def load_dag():
    dag = json.loads(DAG_FILE.read_text())
    nodes = {}
    for a in dag["artifacts"]:
        if a["id"] in nodes:
            raise ValueError(f"duplicate node id {a['id']!r}")
        nodes[a["id"]] = a
    return dag, nodes


# ---------------------------------------------------------------------------
# The store-wide DAG write discipline (BL-33 M-B)
# ---------------------------------------------------------------------------
# Until this rung, NO store tool took a lock, and the DAG's
# writers followed a snapshot pattern: read provenance.json,
# mutate in memory, write it back — and, on a post-write
# failure, RESTORE THE SNAPSHOT BYTES. Grok's M-B: a snapshot
# restore is a whole-file replace, so anything appended
# between the snapshot and the restore is silently erased —
# concretely, curriculum.py's post-write rollback could drop
# an importance.py marking appended in that window, returning
# a never-forget-marked memory to unmarked with no trace.
#
# The decision, now the store's discipline:
#
#   1. provenance.json is written ONLY as a locked merge.
#      dag_lock() is an flock on the store's .provenance.lock;
#      append_artifacts / remove_artifacts / update_dag take
#      it, re-read the CURRENT DAG under the lock, apply only
#      their own delta, and write back — so a cooperating
#      writer's appends are never the medium another writer's
#      write travels through.
#   2. Snapshot-restore of the DAG is BANNED. A rollback
#      removes exactly the node ids its own run appended
#      (remove_artifacts), under the same lock, from a fresh
#      read. Even a writer that has not yet adopted the lock
#      cannot be erased by a rollback that follows this rule.
#
# Adopted in this rung by every site that carried the
# snapshot-restore shape — the two parties M-B named
# (curriculum.py, the eraser; importance.py, the erased,
# whose own rollback had the same shape), the construct
# family (construct / construct_exact / construct_penta /
# construct_trio), and the formation transactions in
# form.py and surprise.py — plus surprise.py's decision-node
# and gate-registration appends. The snapshot-restore shape
# is extinct (pinned by a census source test).
#
# RUNG 3 (BL-34 F-3) completes the adoption: the nine
# register writers the paragraph above used to enumerate as
# lock-adopters-owed — adjudicate, trust, affect, filing,
# english, formation_traces, consolidate, mass_consolidate,
# subtree_consolidate — now merge through append_artifacts /
# update_dag like everyone else. Red's F-3 demonstration was
# that the "narrower lost-update" framing was wrong: an
# unlocked register_run interleaved with a locked importance
# mark erased the marking in 10 of her 20 trials (12 of 12
# in the rung-3 census rebuild), because a whole-DAG
# write_text destroys whatever landed after the writer's
# read, marking included. As of this rung there is no
# unlocked DAG writer left in the store: every write travels
# through dag_lock, and write_dag_at publishes atomically
# (temp + rename), so lock-free READERS never see a partial
# file either.

@contextlib.contextmanager
def dag_lock(store_dir):
    """The store-wide provenance lock: an exclusive flock on
    <store_dir>/.provenance.lock, held for the block. The
    lock file is created if needed; it carries no content —
    its identity is the lock. Blocking: a second writer
    waits rather than interleaving."""
    store_dir = Path(store_dir)
    fd = os.open(store_dir / LOCK_NAME,
                 os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def read_dag_at(store_dir):
    return json.loads(
        (Path(store_dir) / "provenance.json").read_text())


def write_dag_at(store_dir, dag):
    """Publish the DAG atomically (BL-34 F-3): serialize to a
    temp file in the same directory, fsync, and os.replace
    over provenance.json. A concurrent reader therefore sees
    the old DAG or the new one, never a truncated file — the
    pre-rung-3 write_text published in place, and readers
    racing a registration observed partial JSON. Callers hold
    dag_lock (append_artifacts / remove_artifacts /
    update_dag), so writers are serialized as well; the
    rename is what makes the write atomic for READERS, who
    take no lock."""
    store_dir = Path(store_dir)
    target = store_dir / "provenance.json"
    fd, tmp = tempfile.mkstemp(prefix=".provenance.json.tmp-",
                               dir=store_dir)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(dag, indent=1) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def append_artifacts(store_dir, nodes):
    """Append `nodes` to the store's DAG as one locked merge:
    re-read under the lock, append each node whose id is not
    already present, write back. Returns the ids actually
    added. Appends by another writer that landed before this
    call are preserved — they are in the DAG this call
    re-read. (BL-33 M-B.)"""
    with dag_lock(store_dir):
        dag = read_dag_at(store_dir)
        ids = {a["id"] for a in dag["artifacts"]}
        added = []
        for node in nodes:
            if node["id"] not in ids:
                dag["artifacts"].append(node)
                ids.add(node["id"])
                added.append(node["id"])
        if added:
            write_dag_at(store_dir, dag)
        return added


def remove_artifacts(store_dir, ids):
    """Remove exactly the named node ids from the store's
    DAG, as one locked merge from a fresh read — the only
    sanctioned rollback shape for DAG writes (BL-33 M-B).
    Returns the number of nodes removed. Nodes appended by
    anyone else, before or after the caller's own append,
    are untouched."""
    drop = set(ids)
    with dag_lock(store_dir):
        dag = read_dag_at(store_dir)
        before = len(dag["artifacts"])
        dag["artifacts"] = [a for a in dag["artifacts"]
                            if a["id"] not in drop]
        removed = before - len(dag["artifacts"])
        if removed:
            write_dag_at(store_dir, dag)
        return removed


def update_dag(store_dir, fn):
    """A locked read-modify-write of the store's DAG: fn is
    called with the freshly read DAG and mutates it in
    place; the DAG is written back under the same lock.
    Returns fn's result. (BL-33 M-B.)"""
    with dag_lock(store_dir):
        dag = read_dag_at(store_dir)
        out = fn(dag)
        write_dag_at(store_dir, dag)
        return out


class WriteConflict(OSError):
    """A verified write (race rung 4) found the target's
    current state in conflict with the caller's pre-read —
    a concurrent writer or a plant touched the path between
    the caller's read and the write. The write was NOT
    performed."""


def verified_write_bytes(store_dir, path, data, expect_sha256):
    """Replace the EXISTING file at `path` with `data`, the
    Tier C rollback-discipline primitive (race rung 4,
    BL-35 F-A2): under the store's dag_lock, a
    read-hash-verify -> write -> re-hash sequence. The
    file's current bytes must hash to `expect_sha256` (the
    bytes the caller read before its verification legs) or
    the write is refused with WriteConflict and nothing is
    written; after the write, the bytes on disk must hash
    to sha256(data) or WriteConflict is raised (the caller
    decides what a post-write conflict means for its own
    rollback). Returns the new file's sha256.

    This is a DETECT discipline, fenced by the census
    register: it is barred from DAG-tracked and
    never-forget memory sinks (its sanctioned targets are
    the construction family's program files, whose in-place
    replacement + rollback IS the design)."""
    path = Path(path)
    want = hashlib.sha256(data).hexdigest()
    with dag_lock(store_dir):
        try:
            current = path.read_bytes()
        except OSError as e:
            raise WriteConflict(
                f"verified write to {path}: cannot re-read "
                f"the target under the lock ({e})")
        if hashlib.sha256(current).hexdigest() != expect_sha256:
            raise WriteConflict(
                f"verified write to {path}: the target's "
                f"bytes changed since the caller's pre-read "
                f"(expected sha256 {expect_sha256}, found "
                f"{hashlib.sha256(current).hexdigest()}); "
                f"refusing to overwrite")
        fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        after = path.read_bytes()
        if hashlib.sha256(after).hexdigest() != want:
            raise WriteConflict(
                f"verified write to {path}: the bytes on "
                f"disk after the write do not hash to the "
                f"written data; a concurrent writer is "
                f"active")
    return want


def verified_create_bytes(store_dir, path, data):
    """Create a NEW file at `path` with `data`, under the
    store's dag_lock (race rung 4, the form.py half of
    Tier C): refuses with WriteConflict if ANY entry
    already sits at the path — os.path.lexists, so a
    planted symlink, even a dangling one, refuses rather
    than being followed — then creates with
    O_CREAT|O_EXCL and re-reads to verify the bytes on
    disk hash to sha256(data). Returns the new file's
    sha256."""
    path = Path(path)
    want = hashlib.sha256(data).hexdigest()
    with dag_lock(store_dir):
        if os.path.lexists(path):
            raise WriteConflict(
                f"verified create at {path}: an entry "
                f"already exists at the target path; "
                f"refusing to write through it")
        fd = os.open(path,
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o666)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        after = path.read_bytes()
        if hashlib.sha256(after).hexdigest() != want:
            raise WriteConflict(
                f"verified create at {path}: the bytes on "
                f"disk after the write do not hash to the "
                f"written data; a concurrent writer is "
                f"active")
    return want


def artifact_bytes(node):
    """Resolve a node's artifact to the bytes its hash covers."""
    art = node["artifact"]
    if "file" in art:
        return (REPO / art["file"]).read_bytes()
    if "git_blob" in art:
        r = subprocess.run(["git", "show", art["git_blob"]],
                           cwd=REPO, capture_output=True)
        if r.returncode != 0:
            raise ValueError(f"git show {art['git_blob']} failed: "
                             f"{r.stderr.decode().strip()}")
        return r.stdout
    if "embedded_source_in" in art:
        rec = json.loads((REPO / art["embedded_source_in"]).read_text())
        cur = rec
        for part in art["field"].split("."):
            cur = cur[part]
        return cur.encode()
    raise ValueError(f"node {node['id']!r}: unknown artifact location")


def _marker_shape_defect(marker):
    """None if the marker is well-formed, else a message. The
    marker contract is store/importance.py's; the rules are
    restated here so this verifier stays standalone (its tests
    copy this file alone)."""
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


def marker_defects(nodes):
    """Never-forget marker consistency (BL-30 N-4): a list of
    (memory id, message), one per inconsistency between a
    memory node's `important` marker and the records that are
    supposed to back it.

    A marker is created exactly two ways, and each leaves a
    record: at formation, the formation record (a parent of the
    memory node) carries the same marker under "important"; by
    post-hoc marking, an importance-marking node names the
    memory and its record carries the marker plus the memory's
    content hash. So: a marker with no matching backing record
    is forged or mismatched; a backing record whose memory
    carries no marker (or a different one) means the marker was
    stripped or altered by hand. The marker itself is not
    covered by the node's content hash, which is why this pass
    exists at all."""
    defects = []
    marking = {}
    for node in nodes.values():
        if node.get("kind") == "importance-marking":
            marking[node.get("memory")] = node
    for node in nodes.values():
        if node.get("kind") != "memory":
            continue
        mem = node["id"]
        marker = node.get("important")
        formation_markers = []
        for pid in node["parents"]:
            parent = nodes.get(pid)
            if parent is None \
                    or parent.get("kind") != "formation-record":
                continue
            try:
                rec = json.loads(artifact_bytes(parent).decode())
            except Exception:
                continue
            if isinstance(rec.get("important"), dict):
                formation_markers.append(rec["important"])
        if marker is None:
            if mem in marking:
                defects.append(
                    (mem, "importance marker stripped: an "
                          "importance-marking record protects "
                          "this memory but its node carries no "
                          "marker"))
            if formation_markers:
                defects.append(
                    (mem, "importance marker stripped: its "
                          "formation record carries a marker its "
                          "node lacks"))
            continue
        defect = _marker_shape_defect(marker)
        if defect is not None:
            defects.append(
                (mem, f"malformed importance marker: {defect}"))
            continue
        backed = any(fm == marker for fm in formation_markers)
        mnode = marking.get(mem)
        if not backed and mnode is not None:
            try:
                rec = json.loads(artifact_bytes(mnode).decode())
                backed = rec.get("memory") == mem \
                    and rec.get("marker") == marker \
                    and rec.get("memory_sha256") == node["sha256"]
            except Exception:
                backed = False
        if not backed:
            defects.append(
                (mem, "importance marker is not backed by its "
                      "marking/formation record (forged or "
                      "mismatched)"))
    return defects


def orphan_marking_defects(nodes, records_dir):
    """Orphaned marking records (BL-34 F-3): a list of
    (memory id, message), one per importance-marking RECORD
    file on disk whose verdict is MARKED but which no
    importance-marking node in the DAG names.

    marker_defects cross-checks markers against records for
    nodes PRESENT in the DAG; it cannot see this case at all.
    When an unlocked whole-DAG overwrite erased a marking
    (Red's F-3), the marking node and the marker field
    vanished together, the record file survived — and verify
    stayed green over a memory whose never-forget marking had
    been silently annulled. The record is the surviving half
    of the marking transaction, so verify now reconciles in
    this direction too: a MARKED record with no node naming
    it is a defect, reported, exit nonzero."""
    defects = []
    named = set()
    for node in nodes.values():
        if node.get("kind") != "importance-marking":
            continue
        fname = node.get("artifact", {}).get("file", "")
        if fname:
            named.add(Path(fname).name)
    records_dir = Path(records_dir)
    if not records_dir.is_dir():
        return defects
    for rec_file in sorted(records_dir.glob(
            "importance-marking-*.json")):
        if rec_file.name in named:
            continue
        try:
            rec = json.loads(rec_file.read_text())
        except Exception as e:
            defects.append(
                (rec_file.stem, f"importance-marking record "
                                 f"{rec_file.name} is unreadable "
                                 f"({e}); its marking cannot be "
                                 f"reconciled with the DAG"))
            continue
        if rec.get("verdict") != "MARKED":
            continue
        mem = rec.get("memory", rec_file.stem)
        defects.append(
            (mem, f"orphaned importance-marking record "
                  f"{rec_file.name}: the record marks this "
                  f"memory never-forget, but no "
                  f"importance-marking node in the DAG names "
                  f"it — the marking was erased from the DAG "
                  f"while its record survives"))
    return defects


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def ancestry(nodes, node_id):
    """Yield (depth, node) in DFS pre-order from node_id to the roots.
    Raises on unknown ids and cycles."""
    seen = set()

    def walk(nid, depth, path):
        if nid not in nodes:
            raise ValueError(f"unknown node id {nid!r}")
        if nid in path:
            raise ValueError(f"cycle in provenance graph at {nid!r}")
        node = nodes[nid]
        yield depth, node
        for p in node["parents"]:
            yield from walk(p, depth + 1, path | {nid})

    yield from walk(node_id, 0, frozenset())
    return seen


def graph_defect(nodes):
    """Return the graph's first structural defect — an unknown parent
    id or a cycle — as the message ancestry() would raise, or None
    if the graph is a DAG over known ids.

    One memoised pass (white/grey/black DFS): every node is entered
    once, so shared ancestors are walked once, not once per path —
    the per-node ancestry() walks this replaces are exponential on
    diamond-heavy DAGs (attack wave 1, F9). The traversal order —
    nodes in DAG order, parents in listed order, a defect reported
    at the same descent the old walks reported it — keeps verify's
    FAIL lines identical: a subtree already proven defect-free
    (black) is never re-entered, and no node on a path to a defect
    can be black before that defect is reached, so skipping black
    subtrees cannot change which defect is found first."""
    WHITE, GREY, BLACK = 0, 1, 2
    color = dict.fromkeys(nodes, WHITE)
    for start in nodes:
        if color[start] != WHITE:
            continue
        color[start] = GREY
        stack = [(start, iter(nodes[start]["parents"]))]
        while stack:
            nid, parents = stack[-1]
            descended = False
            for p in parents:
                if p not in nodes:
                    return f"unknown node id {p!r}"
                if color[p] == GREY:
                    return f"cycle in provenance graph at {p!r}"
                if color[p] == WHITE:
                    color[p] = GREY
                    stack.append((p, iter(nodes[p]["parents"])))
                    descended = True
                    break
                # BLACK: proven defect-free; do not re-walk.
            if not descended:
                color[nid] = BLACK
                stack.pop()
    return None


def cmd_ancestry(node_id):
    try:
        _dag, nodes = load_dag()
    except ValueError as e:
        # A structurally broken DAG (duplicate id, malformed JSON)
        # is a refusal, never a traceback (attack wave 1, F14).
        print(f"FAIL graph: {e}", file=sys.stderr)
        return 1
    for depth, node in ancestry(nodes, node_id):
        run = node["produced_by"]
        by = run.get("run", "?")
        if "commit" in run:
            by += f" @ {run['commit']}"
        # The never-forget marker (store/importance.py, BL-27 F-2)
        # is shown where the audit view shows the memory itself.
        tag = ""
        if isinstance(node.get("important"), dict):
            mk = node["important"]
            tag = (f" [IMPORTANT — never-forget: marked_by "
                   f"{mk.get('marked_by', '?')} "
                   f"{mk.get('date', '')}]")
        print(f"{'  ' * depth}{node['id']} [{node['kind']}] "
              f"sha256:{node['sha256'][:12]}… produced_by: {by}{tag}")
    return 0


def cmd_verify():
    try:
        _dag, nodes = load_dag()
    except ValueError as e:
        # A structurally broken DAG (duplicate id, malformed JSON)
        # is a verification failure reported in verify's own FAIL
        # format — the principled refusal (trit 0: not verified,
        # with the reason on record) — never an unhandled
        # exception (attack wave 1, F14).
        print(f"FAIL graph: {e}")
        print("provenance verify: 1 failure(s)")
        return 1
    bad = 0
    for node in nodes.values():
        try:
            actual = sha256(artifact_bytes(node))
        except Exception as e:  # resolution failure is a verification failure
            print(f"FAIL {node['id']}: cannot resolve artifact: {e}")
            bad += 1
            continue
        if actual != node["sha256"]:
            print(f"FAIL {node['id']}: hash mismatch "
                  f"(recorded {node['sha256'][:12]}…, actual {actual[:12]}…)")
            bad += 1
        else:
            print(f"ok   {node['id']} [{node['kind']}] sha256:{actual[:12]}…")
        for p in node["parents"]:
            if p not in nodes:
                print(f"FAIL {node['id']}: parent {p!r} is not a node")
                bad += 1
    # Structural check across the whole graph — one memoised pass
    # (graph_defect), not an ancestry() walk per node (F9).
    defect = graph_defect(nodes)
    if defect is not None:
        print(f"FAIL graph: {defect}")
        bad += 1
    for mem, msg in marker_defects(nodes):
        print(f"FAIL {mem}: {msg}")
        bad += 1
    for mem, msg in orphan_marking_defects(
            nodes, STORE_DIR / "records"):
        print(f"FAIL {mem}: {msg}")
        bad += 1
    if bad:
        print(f"provenance verify: {bad} failure(s)")
        return 1
    print(f"provenance verify: all {len(nodes)} nodes verified, "
          f"graph is a DAG")
    return 0


def main(argv):
    if len(argv) == 3 and argv[1] == "ancestry":
        return cmd_ancestry(argv[2])
    if len(argv) == 2 and argv[1] == "verify":
        return cmd_verify()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
