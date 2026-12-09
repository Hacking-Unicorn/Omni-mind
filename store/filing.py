#!/usr/bin/env python3
"""Filing by arrangement, v1 — relatedness derived from structure,
membership measured as compression (2026-12-03).

Implements the filing model Caleb approved on 2026-12-03, under the
frozen definition in store/filing-parameters.json:

  Filing information has three possible homes — stored, recomputed,
  or arranged. This module builds the third. Nothing about filing
  is stored as state: there are no filing tables, no membership
  edges, no judgment cache in the store. Instead —

  1. INVENTORY: the store's program citizens, derived by the same
     scan the subtree machinery uses (subtree_consolidate
     .scan_corpus over SCAN_DIRS: programs/, mode63/, mind/,
     store/memories/).
  2. STRUCTURE INDEX (derived, never authoritative): each
     program's canonical subtree set — fn-definition block
     identities under subtree_consolidate.block_identity (name,
     normalized params, return type, body token stream via
     distill.tokenize; attributes excluded) — inverted:
     subtree content hash -> carrier set. The index is written as
     a DERIVED artifact stating its inputs (the census, with
     hashes) on its face, and is exactly reproducible from the
     store alone: the gate deletes it and re-derives it
     byte-identically (leg a). It is a cache, and the gate proves
     it is a cache.
  3. MEMBERSHIP BY COMPRESSION: an item files under a
     generalization with the nats the generalization's rewrite
     saves on it — the per-instance delta-MDL the distill records
     carry — never by assignment. At this tip the store holds
     exactly one adopted generalization (pack_mem, distill grown
     record, verdict +1). Instance-hood is re-verified against the
     current files (distill.anti_unify / match_lgg); recorded
     token values are reused only after the record's corpus
     snapshot hashes are re-verified against the current memory
     files. A non-instance measures exactly 0.0 nats — trit 0,
     reported as such, with its reason; approximately-zero is not
     a rounding category.
  4. QUERY: by subtree hash, or by program (path or text).
     Candidates are the items sharing canonical structure with
     the query, ranked by shared-subtree mass; every result
     carries its evidence (the shared subtrees, the mass, the
     item's compression memberships). No evidence, no result.

The scheduler adopts nothing; filing adopts nothing. The distill
gate remains the only adoption judge, and generalizations enter
the membership computation only through their existing adopted
records.

Usage:
  python3 filing.py census
  python3 filing.py build-index [--out FILE]
  python3 filing.py membership [--out FILE]
  python3 filing.py query-hash <subtree-hash>
  python3 filing.py query-program <relpath-or-file>
  python3 filing.py regression
  python3 filing.py gate-run --out FILE [--register]
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
PARAMS_FILE = STORE_DIR / "filing-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
RECORDS_DIR = STORE_DIR / "records"
GROWN_RECORD = STORE_DIR / "distill-run-2026-12-03-grown.json"
RUN_DATE = "2026-12-03"
RUN_ID = "filing-arrangement-run-2026-12-03"
INDEX_ID = "filing-index-2026-12-03"
MEMBERSHIP_ID = "filing-membership-2026-12-03"
PARAMS_ID = "filing-arrangement-parameters-v1"
INDEX_FILE = RECORDS_DIR / "filing-index-2026-12-03.json"
MEMBERSHIP_FILE = RECORDS_DIR / "filing-membership-2026-12-03.json"
BRANCH_POINT = "d5d296d"
BRANCH_POINT_DAG_NODES = 126
BRANCH_POINT_SCRATCH_NODES = 129
GENERALIZATION_NODE = "distill-run-2026-12-03-grown"

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import distill  # noqa: E402
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)
import subtree_consolidate as sc  # noqa: E402

NATS_PER_WORD = distill.NATS_PER_WORD

# The subtree record the index must recover exactly (gate leg b):
# subtree-consolidation results, section 1.
EXPECTED_SUBTREES = {
    "neuron": {
        "carriers": ["mode63/mlp_tuned.omni", "programs/agent.omni",
                     "programs/agent2.omni", "programs/mlp.omni",
                     "programs/mlp11.omni", "programs/mlp11x2.omni",
                     "programs/mlp2l.omni", "programs/mlp5.omni",
                     "programs/mlp7.omni"],
        "block_tokens": 56, "body_token_count": 12},
    "pid_output": {
        "carriers": ["programs/agent.omni", "programs/agent2.omni",
                     "programs/pid_sim.omni"],
        "block_tokens": 70, "body_token_count": 26},
    "spread_of": {
        "carriers": ["programs/agent.omni", "programs/agent2.omni"],
        "block_tokens": 83, "body_token_count": 39},
}

EXPECTED_MEMBERS = ["mem_0", "mem_1", "mem_3", "mem_4", "mem_5",
                    "mem_6", "mem_7", "mem_8"]
EXPECTED_CONTRIBUTION_TOKENS = 8
EXPECTED_ABSTRACTION_TOKENS = 59
EXPECTED_DELTA_MDL_NATS = 55.451774444794864

ALLOWED_DIFF = {
    "store/filing.py", "store/filing-parameters.json",
    "store/tests/test_filing.py",
    "store/records/filing-index-2026-12-03.json",
    "store/records/filing-membership-2026-12-03.json",
    "store/records/filing-arrangement-run-2026-12-03.json",
}
ALLOWED_DIFF_WITH_REGISTRATION = ALLOWED_DIFF | {"store/provenance.json"}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# 1+2. Inventory and the derived structure index.
# ---------------------------------------------------------------------------

def subtree_hash(identity):
    """The content hash of a canonical block identity: sha256 over
    the affect.canonical JSON of [name, params, ret, body_tokens]."""
    name, params, ret, body_tokens = identity
    material = affect.canonical([name, params, ret,
                                 list(body_tokens)])
    return sha256(material.encode())


def census(scan):
    """The inventory: every scanned artifact with the hash the
    index derivation is pinned to."""
    return [{"path": rel,
             "sha256": scan["artifacts"][rel]["sha256"],
             "tokens": scan["artifacts"][rel]["tokens"],
             "blocks": len(scan["artifacts"][rel]["blocks"])}
            for rel in sorted(scan["artifacts"])]


def build_index(scan):
    """The derived structure index: subtree content hash -> the
    subtree's canonical measurements and its carrier set. Pure
    derivation from the scan; contains no timestamps, no absolute
    paths, nothing the census hashes do not pin."""
    by_identity = {}
    for rel in sorted(scan["artifacts"]):
        for b in scan["artifacts"][rel]["blocks"]:
            ident = sc.block_identity(b)
            entry = by_identity.setdefault(ident, {
                "name": ident[0], "params": ident[1], "ret": ident[2],
                "body_token_count": len(ident[3]),
                "block_tokens_by_carrier": {},
                "carriers": []})
            entry["block_tokens_by_carrier"][rel] = b["block_tokens"]
            if rel not in entry["carriers"]:
                entry["carriers"].append(rel)
    subtrees = {}
    for ident, entry in by_identity.items():
        entry["carriers"] = sorted(entry["carriers"])
        entry["block_tokens_by_carrier"] = dict(
            sorted(entry["block_tokens_by_carrier"].items()))
        entry["shared"] = len(entry["carriers"]) >= 2
        subtrees[subtree_hash(ident)] = entry
    return {"format": "omni-mind-filing-index/1",
            "id": INDEX_ID, "date": RUN_DATE,
            "derived": True, "authoritative": False,
            "derivation": "store/filing.py build_index over "
                          "subtree_consolidate.scan_corpus; "
                          "canonicalization "
                          "subtree_consolidate.block_identity; "
                          "subtree hash = sha256 of "
                          "affect.canonical([name, params, ret, "
                          "body_tokens])",
            "parameters": PARAMS_ID,
            "inputs": {"census": census(scan)},
            "subtrees": subtrees}


def serialize(obj):
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


def derive_index(scan):
    """The index artifact bytes, derived from the store alone."""
    return serialize(build_index(scan)).encode()


# ---------------------------------------------------------------------------
# 3. Membership by compression.
# ---------------------------------------------------------------------------

def load_grown_record():
    return json.loads(GROWN_RECORD.read_text())


def membership(scan):
    """Every census citizen's filing under the store's adopted
    generalizations (at this tip: pack_mem only). Returns the
    membership record dict. Recorded token values are reused only
    after the grown record's corpus snapshot is re-verified
    against the current memory files."""
    rec = load_grown_record()
    snapshot = {f["name"]: f for f in rec["corpus_snapshot"]["files"]}

    # Re-verify the record's snapshot against the current files
    # before reusing anything it carries.
    snapshot_ok = True
    for name, s in snapshot.items():
        cur = scan["artifacts"][f"store/memories/{name}"]
        if cur["sha256"] != s["sha256"] or cur["tokens"] != s["tokens"]:
            snapshot_ok = False
    if not snapshot_ok:
        raise ValueError("grown distill record snapshot does not "
                         "match the current memory files; recorded "
                         "values may not be reused")

    # Rebuild the LGG from the current pair and require it to be
    # the record's LGG.
    def load_mem(mem):
        text = (distill.MEM_DIR / f"{mem}.omni").read_text()
        prog = distill.parse_program(text)
        if len(prog["fns"]) != 1 or prog["fns"][0]["name"] != "main":
            raise ValueError(f"{mem} is not a single-main program")
        return prog["fns"][0]

    fn0, fn1 = load_mem("mem_0"), load_mem("mem_1")
    state = {"holes": {}}
    lgg = distill.anti_unify(fn0["body"], fn1["body"], state)
    n_holes = len(state["holes"])
    hole_names = {k: ("value" if n_holes == 1 else f"value{k}")
                  for k in range(n_holes)}
    lgg_body_now = distill.emit(lgg, hole_names)
    lgg_matches_record = \
        lgg_body_now == rec["anti_unification"]["lgg_body"]

    rewritten_tokens = {r["id"]: len(distill.tokenize(r["source"]))
                        for r in rec["candidate"]["rewritten"]}
    abstraction_tokens = len(distill.tokenize(
        rec["candidate"]["abstraction"]["source"]))

    entries = []
    for row in census(scan):
        rel = row["path"]
        entry = {"item": rel, "generalization": "pack_mem",
                 "contribution_tokens": 0, "contribution_nats": 0.0,
                 "trit": 0, "instance": False, "reason": None}
        if rel.startswith("store/memories/"):
            mem = Path(rel).stem
            fn = load_mem(mem)
            env = {}
            entry["instance"] = bool(
                distill.match_lgg(lgg, fn["body"], env))
            is_inst = entry["instance"]
            if is_inst:
                saved = snapshot[f"{mem}.omni"]["tokens"] \
                    - rewritten_tokens[mem]
                entry["contribution_tokens"] = saved
                entry["contribution_nats"] = saved * NATS_PER_WORD
                entry["trit"] = 1 if saved > 0 else \
                    (-1 if saved < 0 else 0)
                entry["substitution"] = {
                    hole_names[k]: distill.emit_subst(v, None)
                    for k, v in env.items()}
            else:
                entry["reason"] = "memory does not match the " \
                                  "pack_mem LGG"
        else:
            try:
                prog = distill.parse_program(
                    scan["artifacts"][rel]["text"])
            except Exception as e:
                entry["reason"] = f"outside the distill parser " \
                                  f"subset ({type(e).__name__})"
            else:
                fns = prog["fns"]
                if len(fns) != 1 or fns[0]["name"] != "main":
                    entry["reason"] = "not a single-main program; " \
                                      "the pack_mem LGG does not " \
                                      "apply"
                elif distill.match_lgg(lgg, fns[0]["body"], {}):
                    entry["instance"] = True
                    entry["reason"] = "instance of the LGG outside " \
                                      "the recorded rewrite set; " \
                                      "no recorded rewrite exists, " \
                                      "contribution not measurable " \
                                      "from the record"
                else:
                    entry["reason"] = "not an instance of the " \
                                      "pack_mem LGG"
        entries.append(entry)

    contributions = [e for e in entries if e["item"].startswith(
        "store/memories/")]
    total_saved = sum(e["contribution_tokens"] for e in contributions)
    crosscheck = {
        "sum_contribution_tokens": total_saved,
        "abstraction_tokens": abstraction_tokens,
        "net_tokens": total_saved - abstraction_tokens,
        "net_nats_token_domain": (total_saved - abstraction_tokens)
                                 * NATS_PER_WORD,
        "sum_contribution_nats": sum(e["contribution_nats"]
                                     for e in contributions),
        "record_delta_mdl_nats": rec["mdl"]["delta_mdl_nats"],
        "float_residue_nats": abs(
            sum(e["contribution_nats"] for e in contributions)
            - abstraction_tokens * NATS_PER_WORD
            - rec["mdl"]["delta_mdl_nats"])}
    return {"format": "omni-mind-filing-membership/1",
            "id": MEMBERSHIP_ID, "date": RUN_DATE,
            "parameters": PARAMS_ID,
            "index": INDEX_ID,
            "generalization": {
                "name": "pack_mem",
                "record": "store/distill-run-2026-12-03-grown.json",
                "dag_node": GENERALIZATION_NODE,
                "verdict": rec["verdict"],
                "delta_mdl_nats": rec["mdl"]["delta_mdl_nats"],
                "lgg_body": rec["anti_unification"]["lgg_body"],
                "lgg_rebuilt_from_current_files": lgg_body_now,
                "lgg_matches_record": lgg_matches_record,
                "snapshot_reverified": snapshot_ok},
            "crosscheck": crosscheck,
            "entries": entries}


# ---------------------------------------------------------------------------
# 4. Query — by hash, by program; brute force for the gate.
# ---------------------------------------------------------------------------

def memberships_by_item(membership_record):
    out = {}
    for e in membership_record["entries"]:
        out.setdefault(e["item"], []).append({
            "generalization": e["generalization"],
            "contribution_nats": e["contribution_nats"],
            "trit": e["trit"]})
    return out


def query_by_hash(index, sub_hash, memb=None):
    sub = index["subtrees"].get(sub_hash)
    if sub is None:
        return []
    memb = memb or {}
    results = []
    for rel in sub["carriers"]:
        results.append({
            "item": rel,
            "shared_subtrees": [{
                "name": sub["name"], "hash": sub_hash,
                "block_tokens_in_item":
                    sub["block_tokens_by_carrier"][rel]}],
            "shared_mass": sub["block_tokens_by_carrier"][rel],
            "memberships": memb.get(rel, [])})
    results.sort(key=lambda r: (-r["shared_mass"], r["item"]))
    return results


def query_by_program(index, text, memb=None):
    memb = memb or {}
    q_ids = {}
    for b in sc.extract_blocks(text):
        q_ids[subtree_hash(sc.block_identity(b))] = b["name"]
    results = []
    for sub_hash, name in sorted(q_ids.items()):
        sub = index["subtrees"].get(sub_hash)
        if sub is None:
            continue
        for rel in sub["carriers"]:
            hit = {"name": sub["name"], "hash": sub_hash,
                   "block_tokens_in_item":
                       sub["block_tokens_by_carrier"][rel]}
            for r in results:
                if r["item"] == rel:
                    r["shared_subtrees"].append(hit)
                    r["shared_mass"] += hit["block_tokens_in_item"]
                    break
            else:
                results.append({"item": rel, "shared_subtrees": [hit],
                                "shared_mass":
                                    hit["block_tokens_in_item"],
                                "memberships": memb.get(rel, [])})
    for r in results:
        r["shared_subtrees"].sort(key=lambda h: h["name"])
    results.sort(key=lambda r: (-r["shared_mass"], r["item"]))
    return results


def brute_force_by_program(scan, text):
    """The gate's independent path: per-item identity intersection
    over the census texts. No index consulted."""
    q_ids = {sc.block_identity(b) for b in sc.extract_blocks(text)}
    out = set()
    for rel, art in scan["artifacts"].items():
        ids = {sc.block_identity(b) for b in art["blocks"]}
        if q_ids & ids:
            out.add(rel)
    return out


def brute_force_by_hash(scan, sub_hash):
    out = set()
    for rel, art in scan["artifacts"].items():
        for b in art["blocks"]:
            if subtree_hash(sc.block_identity(b)) == sub_hash:
                out.add(rel)
    return out


def neuron_fragment_text(scan):
    """A non-store fragment program carrying the neuron block
    verbatim (its text taken from a carrier), for the probe set."""
    block = sc.member_blocks(scan, "programs/agent.omni")["neuron"]
    return block["text"] + "\n"


def probe_set(scan, index):
    """The frozen probes: (kind, key, payload). Program probes are
    (relpath) read from the census; the fragment probe is text."""
    probes = []
    by_name = {s["name"]: h for h, s in index["subtrees"].items()
               if s["shared"]}
    for name in ("neuron", "pid_output", "spread_of"):
        probes.append({"kind": "hash", "key": name,
                       "hash": by_name[name]})
    for rel in scan["corpus"]:
        probes.append({"kind": "program", "key": rel,
                       "text": scan["artifacts"][rel]["text"]})
    probes.append({"kind": "program",
                   "key": "fragment:neuron-block-verbatim",
                   "text": neuron_fragment_text(scan)})
    return probes


# ---------------------------------------------------------------------------
# Provenance registration.
# ---------------------------------------------------------------------------

def _rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


def _provenance_verify():
    r = subprocess.run([sys.executable,
                        str(STORE_DIR / "provenance.py"), "verify"],
                       capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode == 0, tail


def register_nodes(index_path=INDEX_FILE,
                   membership_path=MEMBERSHIP_FILE,
                   dag_path=DAG_FILE):
    # LOCKED MERGE (BL-34 F-3): nodes are built locally, then
    # provenance.append_artifacts merges them under dag_lock
    # from a fresh read. The pre-rung-3 shape (read, mutate in
    # memory, unconditional write_text) could silently erase
    # a concurrent writer's append — including a never-forget
    # marking.
    nodes_out = []

    def add(node, artifact_bytes):
        node["sha256"] = sha256(artifact_bytes)
        nodes_out.append(node)

    produced = {"date": RUN_DATE, "run": RUN_ID,
                "tool": "store/filing.py"}
    add({"id": PARAMS_ID, "kind": "filing-parameters",
         "artifact": {"file": _rel(PARAMS_FILE)}, "parents": [],
         "produced_by": {"date": RUN_DATE,
                         "run": "filing-arrangement-increment",
                         "tool": "store/filing.py"},
         "note": "Filing by arrangement, v1: census rule, "
                 "canonicalization (subtree block identity, reused "
                 "from the subtree machinery), the derived "
                 "structure index, membership by compression "
                 "(per-instance delta-MDL under adopted "
                 "generalizations), the evidence-carrying query, "
                 "and the six-leg gate. Design parameters; not "
                 "measurements."},
        Path(PARAMS_FILE).read_bytes())
    add({"id": INDEX_ID, "kind": "filing-index",
         "artifact": {"file": _rel(index_path)},
         "parents": [PARAMS_ID],
         "produced_by": produced,
         "note": "DERIVED artifact — the inverted structure index "
                 "(subtree content hash -> carriers), reproducible "
                 "from the store alone; gate leg a deletes and "
                 "re-derives it byte-identically. Not authoritative "
                 "filing state."},
        Path(index_path).read_bytes())
    add({"id": MEMBERSHIP_ID, "kind": "filing-membership",
         "artifact": {"file": _rel(membership_path)},
         "parents": [PARAMS_ID, INDEX_ID, GENERALIZATION_NODE],
         "produced_by": produced,
         "note": "Membership by compression: every census "
                 "citizen's filing under pack_mem, the store's one "
                 "adopted generalization — the 8 memories at "
                 "+88.722839111673 nats each (instance-hood "
                 "re-verified), every non-member at exactly 0.0 "
                 "(trit 0) with its reason."},
        Path(membership_path).read_bytes())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def register_run_record(record_path, dag_path=DAG_FILE):
    # LOCKED MERGE (BL-34 F-3), as in register_nodes: the
    # presence check and the append are one locked operation
    # (append_artifacts), not a read followed by a write.
    node = {
        "id": RUN_ID, "kind": "filing-run-record",
        "artifact": {"file": _rel(record_path)},
        "parents": [PARAMS_ID, INDEX_ID, MEMBERSHIP_ID],
        "produced_by": {"date": RUN_DATE, "run": RUN_ID,
                        "tool": "store/filing.py"},
        "sha256": sha256(Path(record_path).read_bytes()),
        "verdict": {"reading": "see record"}}
    return provenance.append_artifacts(Path(dag_path).parent,
                                       [node])


# ---------------------------------------------------------------------------
# The gate run.
# ---------------------------------------------------------------------------

def _fresh_records_write(path, data):
    """Write one of this gate's fixed-path store artifacts
    (the filing index / membership record, both in records/)
    through the write guard (race rung 4, BL-35 F-A2 Tier B):
    the records/ directory is anchored and the file is
    written fresh relative to the descriptor, so a planted
    entry at the artifact's name is unlinked and replaced,
    never followed into a memory."""
    fd = distill.anchor_dir(RECORDS_DIR)
    try:
        if isinstance(data, bytes):
            distill.fresh_write_bytes(path, data, dir_fd=fd)
        else:
            distill.fresh_write_text(path, data, dir_fd=fd)
    finally:
        os.close(fd)


def git_diff_names():
    r = subprocess.run(["git", "diff", "--name-only", BRANCH_POINT],
                       cwd=REPO, capture_output=True, text=True)
    return sorted(x for x in r.stdout.splitlines() if x)


def gate_run(out_path, register=False, out_fd=None):
    scan = sc.scan_corpus()

    # Leg a — derivation determinism: build twice; delete the
    # artifact and re-derive from the store alone.
    bytes_a = derive_index(scan)
    bytes_b = derive_index(sc.scan_corpus())
    _fresh_records_write(INDEX_FILE, bytes_a)
    INDEX_FILE.unlink()
    bytes_c = derive_index(sc.scan_corpus())
    _fresh_records_write(INDEX_FILE, bytes_c)
    lega = {"build_twice_byte_identical": bytes_a == bytes_b,
            "delete_and_rederive_byte_identical": bytes_a == bytes_c,
            "artifact_sha256": sha256(bytes_a),
            "artifact_bytes": len(bytes_a)}
    lega["pass"] = lega["build_twice_byte_identical"] and \
        lega["delete_and_rederive_byte_identical"]
    index = json.loads(bytes_a.decode())

    # Leg b — known-structure recovery from the index alone.
    legb = {"subtrees": {}, "pass": True}
    for name, want in EXPECTED_SUBTREES.items():
        got = next((s for s in index["subtrees"].values()
                    if s["name"] == name and s["shared"]), None)
        row = {"found": got is not None,
               "carriers": got["carriers"] if got else None,
               "expected_carriers": want["carriers"],
               "block_tokens_by_carrier":
                   got["block_tokens_by_carrier"] if got else None,
               "expected_block_tokens": want["block_tokens"],
               "body_token_count":
                   got["body_token_count"] if got else None,
               "expected_body_token_count": want["body_token_count"]}
        row["pass"] = row["found"] \
            and row["carriers"] == want["carriers"] \
            and all(v == want["block_tokens"]
                    for v in row["block_tokens_by_carrier"].values()) \
            and row["body_token_count"] == want["body_token_count"]
        legb["subtrees"][name] = row
        legb["pass"] = legb["pass"] and row["pass"]

    # Leg c — membership sanity.
    memb = membership(scan)
    _fresh_records_write(MEMBERSHIP_FILE, serialize(memb))
    by_item = {e["item"]: e for e in memb["entries"]}
    mem_rows = {}
    legc_pass = memb["generalization"]["snapshot_reverified"] \
        and memb["generalization"]["lgg_matches_record"]
    for mem in EXPECTED_MEMBERS:
        e = by_item[f"store/memories/{mem}.omni"]
        ok = e["instance"] and e["trit"] == 1 and \
            e["contribution_tokens"] == EXPECTED_CONTRIBUTION_TOKENS \
            and e["contribution_nats"] == \
            EXPECTED_CONTRIBUTION_TOKENS * NATS_PER_WORD
        mem_rows[mem] = {**e, "pass": ok}
        legc_pass = legc_pass and ok
    nonmembers = {rel: e for rel, e in by_item.items()
                  if not rel.startswith("store/memories/")}
    nonmember_ok = all(e["contribution_nats"] == 0.0
                       and e["trit"] == 0 and not e["instance"]
                       for e in nonmembers.values())
    cc = memb["crosscheck"]
    crosscheck_ok = cc["net_tokens"] == \
        EXPECTED_MEMBERS.__len__() * EXPECTED_CONTRIBUTION_TOKENS \
        - EXPECTED_ABSTRACTION_TOKENS \
        and cc["float_residue_nats"] < 1e-9 \
        and abs(cc["net_nats_token_domain"]
                - EXPECTED_DELTA_MDL_NATS) < 1e-9
    legc = {"members": mem_rows,
            "nonmember_count": len(nonmembers),
            "nonmembers_all_zero_trit0": nonmember_ok,
            "crosscheck": cc, "crosscheck_pass": crosscheck_ok,
            "lgg_matches_record":
                memb["generalization"]["lgg_matches_record"],
            "snapshot_reverified":
                memb["generalization"]["snapshot_reverified"]}
    legc["pass"] = legc_pass and nonmember_ok and crosscheck_ok

    # Leg d — retrieval completeness vs brute force, with a
    # worked example.
    memb_map = memberships_by_item(memb)
    probes = probe_set(scan, index)
    probe_rows = []
    legd_pass = True
    for p in probes:
        if p["kind"] == "hash":
            got = {r["item"] for r in
                   query_by_hash(index, p["hash"], memb_map)}
            want = brute_force_by_hash(scan, p["hash"])
        else:
            got = {r["item"] for r in
                   query_by_program(index, p["text"], memb_map)}
            want = brute_force_by_program(scan, p["text"])
        ok = got == want
        legd_pass = legd_pass and ok
        probe_rows.append({"kind": p["kind"], "key": p["key"],
                           "index_results": sorted(got),
                           "brute_force_results": sorted(want),
                           "pass": ok})
    worked = query_by_program(
        index, scan["artifacts"]["programs/agent.omni"]["text"],
        memb_map)
    legd = {"probes": probe_rows,
            "worked_example": {
                "query": "programs/agent.omni (as program text)",
                "results": worked},
            "pass": legd_pass}

    # Leg f, first half — the recorded baseline battery, and the
    # branch-point scratch count, both before registration.
    reg = sc.regression(STORE_DIR)
    scratch_before = sc.scratch_node_count()
    legf = {"regression": reg,
            "scratch_branch_point_measured_at_freeze":
                BRANCH_POINT_SCRATCH_NODES,
            "scratch_measured_before_registration":
                scratch_before["node_count"],
            "dag_nodes_before_registration":
                len(json.loads(DAG_FILE.read_text())["artifacts"])}

    # Leg e — zero stored filing state: the tracked diff against
    # the branch point, before registration.
    diff_before = git_diff_names()
    lege = {"diff_before_registration": diff_before,
            "diff_subset_of_allowed":
                set(diff_before) <= ALLOWED_DIFF,
            "no_omni_modified":
                not any(n.endswith(".omni") for n in diff_before)}
    lege["pass"] = lege["diff_subset_of_allowed"] and \
        lege["no_omni_modified"]

    record = {"format": "omni-mind-filing-run/1",
              "id": RUN_ID, "date": RUN_DATE,
              "tool": "store/filing.py",
              "design": "filing by arrangement, v1: the derived "
                        "structure index, membership by "
                        "compression, and the evidence-carrying "
                        "query — no stored filing state",
              "parameters": PARAMS_ID,
              "census": census(scan),
              "leg_a_derivation_determinism": lega,
              "leg_b_known_structure_recovery": legb,
              "leg_c_membership_sanity": legc,
              "leg_d_retrieval_completeness": legd,
              "leg_e_zero_stored_filing_state": lege}

    # Registration, then leg f's DAG half and leg e's second half.
    if register:
        added = register_nodes()
        ok, msg = _provenance_verify()
        dag_count = len(json.loads(DAG_FILE.read_text())["artifacts"])
        scratch_after = sc.scratch_node_count()
        legf.update({
            "registered_nodes_added_before_run_record": added,
            "dag_verify_after_registration": {"pass": ok,
                                              "summary": msg},
            "dag_node_count_after_registration": dag_count,
            "dag_count_pass": dag_count == BRANCH_POINT_DAG_NODES
                              + len(added),
            "scratch_measured_after_registration":
                scratch_after["node_count"],
            "scratch_delta": scratch_after["node_count"]
                             - scratch_before["node_count"],
            "scratch_delta_pass":
                scratch_after["node_count"]
                - scratch_before["node_count"] == len(added)
                and scratch_after["pass"]})
        legf["pass"] = reg["pass"] and ok and legf["dag_count_pass"] \
            and legf["scratch_delta_pass"]
        diff_after = git_diff_names()
        lege["diff_after_registration"] = diff_after
        lege["diff_after_subset_of_allowed_with_registration"] = \
            set(diff_after) <= ALLOWED_DIFF_WITH_REGISTRATION
        lege["pass"] = lege["pass"] and \
            lege["diff_after_subset_of_allowed_with_registration"]
    else:
        legf["pass"] = False
        legf["note"] = "gate-run invoked without --register; the " \
                       "DAG half of leg f not run against the " \
                       "real DAG"
    record["leg_e_zero_stored_filing_state"] = lege
    record["leg_f_no_regression"] = legf

    legs = [lega["pass"], legb["pass"], legc["pass"], legd["pass"],
            lege["pass"], legf["pass"]]
    record["verdict"] = "GATE PASSED" if all(legs) else \
        "GATE FAILED — increment REJECTED on " + ", ".join(
            f"leg {c}" for c, p in zip("abcdef", legs) if not p)
    out_path = Path(out_path)
    # The run record lands on a fresh inode (write-guard judge
    # F1), relative to the --out parent descriptor main
    # anchored before the run when one was passed (BL-31 H1:
    # a hardlink planted at the target mid-run is unlinked,
    # never written through; a parent swap cannot redirect
    # the write either).
    distill.fresh_write_text(out_path, serialize(record),
                             dir_fd=out_fd)
    print(f"filing gate run: {record['verdict']} -> {out_path}")
    if register and record["verdict"] == "GATE PASSED":
        added = register_run_record(out_path)
        ok, msg = _provenance_verify()
        print(f"provenance: added {added}; verify: {msg}")
        if not ok:
            return 1
    return 0 if record["verdict"] == "GATE PASSED" else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("census")
    s = sub.add_parser("build-index")
    s.add_argument("--out", default=None)
    s = sub.add_parser("membership")
    s.add_argument("--out", default=None)
    s = sub.add_parser("query-hash")
    s.add_argument("hash")
    s = sub.add_parser("query-program")
    s.add_argument("path")
    sub.add_parser("regression")
    s = sub.add_parser("gate-run")
    s.add_argument("--out", required=True)
    s.add_argument("--register", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "census":
        scan = sc.scan_corpus()
        print(json.dumps({"census": census(scan),
                          "subtrees": {
                              s["name"]: s["carriers"]
                              for s in scan["subtrees"].values()}},
                         indent=1))
        return 0
    if args.cmd == "build-index":
        out_fd = None
        if args.out:
            # BL-31 M1: the allowance is this subcommand's own
            # index file by exact path, not the records/ dir.
            refusal = distill.out_refusal(
                args.out, store_dir=STORE_DIR,
                allow_files=(INDEX_FILE,))
            if refusal is not None:
                print(f"filing: --out {args.out!r} refused: "
                      f"{refusal}; refused before any write",
                      file=sys.stderr)
                return 2
            try:
                out_fd = distill.anchor_out_dir(
                    args.out, store_dir=STORE_DIR,
                    allow_files=(INDEX_FILE,))
            except OSError as e:
                print(f"filing: --out {args.out!r} refused: "
                      f"its parent directory cannot be "
                      f"anchored ({e}); refused before any "
                      f"write", file=sys.stderr)
                return 2
        scan = sc.scan_corpus()
        data = derive_index(scan)
        out = Path(args.out) if args.out else INDEX_FILE
        # Fresh inode, anchored when --out was given (BL-31
        # H1): a late plant at the target is never written
        # through.
        distill.fresh_write_bytes(out, data, dir_fd=out_fd)
        print(f"filing: index derived ({len(data)} bytes, "
              f"sha256 {sha256(data)[:16]}…) -> {out}")
        return 0
    if args.cmd == "membership":
        out_fd = None
        if args.out:
            refusal = distill.out_refusal(
                args.out, store_dir=STORE_DIR,
                allow_files=(MEMBERSHIP_FILE,))
            if refusal is not None:
                print(f"filing: --out {args.out!r} refused: "
                      f"{refusal}; refused before any write",
                      file=sys.stderr)
                return 2
            try:
                out_fd = distill.anchor_out_dir(
                    args.out, store_dir=STORE_DIR,
                    allow_files=(MEMBERSHIP_FILE,))
            except OSError as e:
                print(f"filing: --out {args.out!r} refused: "
                      f"its parent directory cannot be "
                      f"anchored ({e}); refused before any "
                      f"write", file=sys.stderr)
                return 2
        scan = sc.scan_corpus()
        memb = membership(scan)
        out = Path(args.out) if args.out else MEMBERSHIP_FILE
        distill.fresh_write_text(out, serialize(memb),
                                 dir_fd=out_fd)
        print(f"filing: membership written -> {out}")
        return 0
    if args.cmd == "query-hash":
        scan = sc.scan_corpus()
        index = build_index(scan)
        memb = memberships_by_item(membership(scan))
        print(json.dumps(query_by_hash(index, args.hash, memb),
                         indent=1))
        return 0
    if args.cmd == "query-program":
        scan = sc.scan_corpus()
        index = build_index(scan)
        memb = memberships_by_item(membership(scan))
        p = Path(args.path)
        text = (REPO / args.path).read_text() \
            if (REPO / args.path).exists() else p.read_text()
        print(json.dumps(query_by_program(index, text, memb),
                         indent=1))
        return 0
    if args.cmd == "regression":
        reg = sc.regression(STORE_DIR)
        print(json.dumps(reg, indent=1))
        return 0 if reg["pass"] else 1
    if args.cmd == "gate-run":
        # BL-30 N-3: the gate record is written last, after the
        # whole gate has run — an unguarded --out here overwrote
        # a marked memory with the record (the BL-29 F-1 class in
        # a sibling tool). The shared refusal (distill.out_
        # refusal: store containment + inode identity, this
        # tool's own run record file allowed by exact path —
        # BL-31 M1) runs before the gate, not after it.
        # Boundary (write-guard judge F2): this guard protects
        # the designated --out target; an actor who can already
        # write inside the store itself is outside the model.
        refusal = distill.out_refusal(
            args.out, store_dir=STORE_DIR,
            allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        if refusal is not None:
            print(f"filing: --out {args.out!r} refused: "
                  f"{refusal}; refused before any write",
                  file=sys.stderr)
            return 2
        try:
            out_fd = distill.anchor_out_dir(
                args.out, store_dir=STORE_DIR,
                allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        except OSError as e:
            print(f"filing: --out {args.out!r} refused: its "
                  f"parent directory cannot be anchored ({e}); "
                  f"refused before any write", file=sys.stderr)
            return 2
        return gate_run(Path(args.out), register=args.register,
                        out_fd=out_fd)
    return 2


if __name__ == "__main__":
    sys.exit(main())
