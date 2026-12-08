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
"""

import hashlib
import json
import subprocess
import sys
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
DAG_FILE = STORE_DIR / "provenance.json"


def load_dag():
    dag = json.loads(DAG_FILE.read_text())
    nodes = {}
    for a in dag["artifacts"]:
        if a["id"] in nodes:
            raise ValueError(f"duplicate node id {a['id']!r}")
        nodes[a["id"]] = a
    return dag, nodes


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
