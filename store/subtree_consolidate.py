#!/usr/bin/env python3
"""Subtree consolidation — the first corpus where replay order can
matter (the neuron-subtree consolidation test, 2026-12-03).

Increment 5's consolidation scheduler passed its prefix-efficacy
leg by equality: on the pack_mem corpus every instance saves
identically (8 tokens), so delta-MDL is a function of prefix size
alone and no order can beat another. Its report named the
successor corpus — the verbatim shared fn subtrees across the
repo's whole programs (the Phase 3 opening report's named second
distill candidate: the `neuron` subtree duplicated across
programs/mlp.omni, programs/agent.omni, programs/agent2.omni) —
and this module runs it, under the frozen definition in
store/subtree-consolidate-parameters.json:

  1. DERIVES the corpus by rule (never a hand-picked list): scan
     the repo's .omni artifacts, extract every fn-definition
     block, and take every block identity (name, params, return
     type, body token stream — attributes excluded, distill's
     convention) carried by >= 2 artifacts as a subtree; the
     corpus is every artifact carrying >= 1 subtree.
  2. MEASURES the per-instance savings table (each member's
     full-extraction saving) — gate leg 1: heterogeneity, or the
     increment closes as a negative finding.
  3. SCORES members (tier 1: a recorded trace, searched exactly
     as Increment 5 searched — none exists for program artifacts
     and the absence is recorded; tier 2: leave-one-out
     prediction error in the subtree sense, computed at schedule
     time and labelled with that origin) and ORDERS the corpus
     highest-score-first against the insertion-order control
     (git entry order).
  4. REPLAYS both orders prefix by prefix through the distill
     gate's arithmetic and soundness discipline: at each prefix
     the extractable subtrees (>= 2 carriers in the prefix) are
     extracted into standalone abstraction files, carriers are
     rewritten to include them, delta-MDL is measured on the
     stored token stream, and every changed file must compile
     and reproduce its baseline-measured behavior on its
     documented cases (Amendment 1). Two stated departures
     from Increment 5's replay (frozen in the parameters): the
     snapshot is the corpus, not the full store; and the
     candidate construction is shared-subtree extraction, the
     Phase 3 brief's named whole-program form, because distill.py
     anti-unifies single-main memory bodies and whole programs
     are outside its parser subset.
  5. ADOPTS NOTHING. The distill gate (delta-MDL > 4 nats AND
     100% soundness) remains the only adoption judge; candidates
     live in scratch and no repo file is modified.
  6. NEVER-FORGET (BL-30 N-2): the scan's dirs include
     store/memories, so a stored memory can be a corpus member
     and a replay prefix would rewrite it. A member that is a
     marked memory (store/importance.py) is therefore dropped
     from both orders — measurement (savings, scores) still
     covers it; selection never does — and the exemption is
     recorded in the schedule and run records. This driver was
     marker-blind until this rung; the enforcement is the same
     shared machinery consolidate.py uses, not a copy. The
     marker read is STRICT (BL-30 N-4): an undeterminable
     marker state refuses the run. Threat-model boundary, as
     at every guard in this codebase: the guards protect the
     designated targets (the orders built here, the --out
     record); an actor who can already write inside the store
     itself is outside the model.

Every schedule decision and replay step is registered in the
provenance DAG (parameters, schedule, one node per replay step,
the run record).

Usage:
  python3 subtree_consolidate.py scan
  python3 subtree_consolidate.py schedule
  python3 subtree_consolidate.py regression
  python3 subtree_consolidate.py gate-run --out FILE [--register]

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
PARAMS_FILE = STORE_DIR / "subtree-consolidate-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
RECORDS_DIR = STORE_DIR / "records"
GATE_DATE = "2026-12-03"
RUN_ID = "subtree-consolidation-run-2026-12-03"
SCHEDULE_ID = "subtree-consolidation-schedule-2026-12-03"
PARAMS_ID = "subtree-consolidation-parameters-v1"
SCAN_DIRS = ["programs", "mode63", "mind", "store/memories"]

sys.path.insert(0, str(STORE_DIR))
import affect  # noqa: E402
import consolidate  # noqa: E402
import distill  # noqa: E402
import form  # noqa: E402
import importance  # noqa: E402  (the never-forget marker, BL-30 N-2)
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)
import surprise  # noqa: E402

NATS_PER_WORD = distill.NATS_PER_WORD
DELTA_MDL_GATE = distill.DELTA_MDL_GATE


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# Corpus derivation — fn blocks, identities, subtrees.
# ---------------------------------------------------------------------------

def extract_blocks(text):
    """Every fn-definition block in a source text: the contiguous
    #[...] attribute run immediately above a `fn name(` line
    through the first line that is exactly `}`. Returns a list of
    dicts with the block's name, normalized params, return type,
    body token stream, full-block token count, the step_budget
    literal if present, the block text, and its line span."""
    lines = text.splitlines()
    blocks = []
    for i, ln in enumerate(lines):
        if not ln.startswith("fn ") or "(" not in ln:
            continue
        start = i
        j = i - 1
        while j >= 0 and lines[j].startswith("#["):
            start = j
            j -= 1
        end = None
        for k in range(i, len(lines)):
            if lines[k] == "}":
                end = k
                break
        if end is None:
            continue
        sig = ln
        name = sig[3:sig.index("(")].strip()
        params = " ".join(sig[sig.index("(") + 1:
                              sig.rindex(")")].split())
        ret = sig[sig.index("->") + 2:sig.rindex("{")].strip() \
            if "->" in sig else None
        body_text = "\n".join(lines[i + 1:end])
        block_text = "\n".join(lines[start:end + 1])
        m = re.search(r"step_budget\(([0-9]+)\)", block_text)
        blocks.append({
            "name": name, "params": params, "ret": ret,
            "body_tokens": distill.tokenize(body_text),
            "block_tokens": len(distill.tokenize(block_text)),
            "step_budget": int(m.group(1)) if m else None,
            "text": block_text, "span": [start, end]})
    return blocks


def block_identity(b):
    return (b["name"], b["params"], b["ret"],
            tuple(b["body_tokens"]))


def scan_corpus(repo=REPO):
    """The corpus, derived by the frozen rule. Returns the scan:
    every scanned artifact, every subtree (identity, carriers,
    per-carrier block measurements), and the corpus members."""
    artifacts = {}
    for d in SCAN_DIRS:
        for f in sorted((Path(repo) / d).glob("*.omni")):
            rel = str(f.relative_to(repo))
            text = f.read_text()
            artifacts[rel] = {
                "path": rel, "text": text,
                "tokens": len(distill.tokenize(text)),
                "sha256": sha256(text.encode()),
                "blocks": extract_blocks(text)}
    by_identity = {}
    for rel, art in artifacts.items():
        for b in art["blocks"]:
            by_identity.setdefault(block_identity(b),
                                   []).append((rel, b))
    subtrees = {}
    for ident, carriers in by_identity.items():
        if len({rel for rel, _ in carriers}) < 2:
            continue
        name = ident[0]
        subtrees[name] = {
            "name": name, "params": ident[1], "ret": ident[2],
            "identity": [ident[0], ident[1], ident[2],
                         list(ident[3])],
            "body_token_count": len(ident[3]),
            "carriers": sorted({rel for rel, _ in carriers}),
            "block_tokens_by_carrier":
                {rel: b["block_tokens"] for rel, b in carriers},
            "step_budget_by_carrier":
                {rel: b["step_budget"] for rel, b in carriers}}
    corpus = sorted({rel for s in subtrees.values()
                     for rel in s["carriers"]})
    return {"artifacts": artifacts, "subtrees": subtrees,
            "corpus": corpus}


def member_blocks(scan, rel):
    """The subtree blocks a corpus member carries: name -> the
    member's block record. A block counts iff its identity is
    exactly the subtree identity recorded for its name."""
    out = {}
    for b in scan["artifacts"][rel]["blocks"]:
        s = scan["subtrees"].get(b["name"])
        if not s or rel not in s["carriers"]:
            continue
        ident = block_identity(b)
        if [ident[0], ident[1], ident[2], list(ident[3])] == \
                s["identity"]:
            out[b["name"]] = b
    return out


# ---------------------------------------------------------------------------
# Goldens — the artifacts' own documented examples.
# ---------------------------------------------------------------------------

GOLDEN_RE = re.compile(r"main\(([^)]*)\)\s*->\s*(-?[0-9]+)")


def documented_goldens(text):
    out = []
    for m in GOLDEN_RE.finditer(text):
        args = [int(x.strip()) for x in m.group(1).split(",")]
        out.append({"args": args, "expected": int(m.group(2))})
    return out


# ---------------------------------------------------------------------------
# omnic — distill's binary/cwd convention, multi-argument runs.
# ---------------------------------------------------------------------------

def run_multi(omnic, src, args):
    r = subprocess.run([omnic.bin, "run", str(src)]
                       + [str(a) for a in args],
                       cwd=omnic.dir, capture_output=True, text=True)
    m = re.search(r"Int\((-?[0-9]+)\)", r.stdout)
    return {"exit": r.returncode,
            "value": int(m.group(1)) if m else None}


def check_program(omnic, src, goldens, bc_path):
    c = omnic.compile(src, bc_path)
    runs = []
    all_ok = c["exit"] == 0
    for g in goldens:
        r = run_multi(omnic, src, g["args"])
        ok = r["value"] == g["expected"]
        all_ok = all_ok and ok
        runs.append({"args": g["args"], "expected": g["expected"],
                     "got": r["value"], "pass": ok})
    return {"compile_exit": c["exit"], "runs": runs,
            "pass": all_ok}


# ---------------------------------------------------------------------------
# Candidate construction.
# ---------------------------------------------------------------------------

def std_definitions(omnic):
    """ident -> std file, from `fn NAME(` definitions under the
    Omni checkout's std/ (the include derivation, frozen)."""
    defs = {}
    std_dir = Path(omnic.dir) / "std"
    for f in sorted(std_dir.glob("*.omni")):
        for m in re.finditer(r"^fn ([A-Za-z_][A-Za-z0-9_]*)\(",
                             f.read_text(), re.M):
            defs.setdefault(m.group(1), f.name)
    return defs


def subtree_std_includes(scan, name, defs):
    """The std files subtree `name`'s abstraction must include:
    files defining an identifier the body calls. Identifiers
    defined nowhere in std are builtins and need no include."""
    sample = scan["subtrees"][name]["carriers"][0]
    block = member_blocks(scan, sample)[name]
    called = set()
    toks = block["body_tokens"]
    for a, b in zip(toks, toks[1:]):
        if b == "(" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a):
            called.add(a)
    return sorted({defs[c] for c in called if c in defs})


BANNER = ("// SUBTREE CONSOLIDATION CANDIDATE (2026-12-03): "
          "generated by\n// store/subtree_consolidate.py — "
          "admission is decided by the gate\n// record, not by "
          "this file.\n")


def build_candidate(scan, order_prefix, defs):
    """The candidate for an ordered prefix: extractable subtrees,
    abstraction files (donor = earliest carrier in the order),
    and rewritten member texts. Pure text construction — token
    counts and soundness are measured by the caller."""
    prefix = list(order_prefix)
    subs = scan["subtrees"]
    extractable = sorted(
        name for name, s in subs.items()
        if sum(1 for rel in prefix if rel in s["carriers"]) >= 2)
    abstractions = {}
    for name in extractable:
        donor = next(rel for rel in prefix
                     if rel in subs[name]["carriers"])
        block = next(b for b in scan["artifacts"][donor]["blocks"]
                     if b["name"] == name)
        includes = subtree_std_includes(scan, name, defs)
        text = BANNER + "".join(f'include "std/{f}";\n'
                                for f in includes) \
            + ("\n" if includes else "") + block["text"] + "\n"
        abstractions[name] = {"donor": donor, "text": text,
                              "std_includes": includes,
                              "tokens": len(distill.tokenize(text))}
    rewritten = {}
    for rel in prefix:
        art = scan["artifacts"][rel]
        carried = [n for n in extractable
                   if rel in subs[n]["carriers"]]
        if not carried:
            rewritten[rel] = {"text": art["text"], "carried": [],
                              "dropped_std_includes": [],
                              "tokens": art["tokens"]}
            continue
        lines = art["text"].splitlines()
        spans = []
        for b in art["blocks"]:
            if b["name"] in carried:
                spans.append(tuple(b["span"]))
        for s, e in sorted(spans, reverse=True):
            del lines[s:e + 1]
        dropped = []
        for name in carried:
            for f in abstractions[name]["std_includes"]:
                inc = f'include "std/{f}";'
                if inc in lines:
                    lines.remove(inc)
                    dropped.append(f)
        last_inc = None
        for i, ln in enumerate(lines):
            if ln.startswith("include "):
                last_inc = i
        if last_inc is None:
            last_inc = next(i for i, ln in enumerate(lines)
                            if ln.startswith("#[") or
                            ln.startswith("fn ")) - 1
        for name in carried:
            last_inc += 1
            lines.insert(last_inc, f'include "{name}.omni";')
        text = BANNER + "\n".join(lines) + "\n"
        rewritten[rel] = {"text": text, "carried": carried,
                          "dropped_std_includes": dropped,
                          "tokens": len(distill.tokenize(text))}
    return {"extractable": extractable,
            "abstractions": abstractions, "rewritten": rewritten}


# ---------------------------------------------------------------------------
# Per-instance savings (gate leg 1).
# ---------------------------------------------------------------------------

def savings_table(scan, defs):
    """Each corpus member's full-extraction saving: its original
    token count minus its token count in the full-corpus
    candidate (every subtree it carries extracted), plus the
    per-subtree block measurements the saving is built from."""
    full = build_candidate(scan, scan["corpus"], defs)
    rows = []
    for rel in scan["corpus"]:
        art = scan["artifacts"][rel]
        blocks = member_blocks(scan, rel)
        rows.append({
            "member": rel, "tokens": art["tokens"],
            "subtrees_carried": sorted(blocks),
            "block_tokens": {n: b["block_tokens"]
                             for n, b in sorted(blocks.items())},
            "step_budget": {n: b["step_budget"]
                            for n, b in sorted(blocks.items())},
            "rewritten_tokens": full["rewritten"][rel]["tokens"],
            "saving": art["tokens"]
                      - full["rewritten"][rel]["tokens"]})
    return rows


# ---------------------------------------------------------------------------
# Scoring — tier 1 (recorded trace) then tier 2 (LOO, subtree sense).
# ---------------------------------------------------------------------------

def score_members(scan):
    """One score entry per corpus member, in corpus order. Tier 1
    is searched exactly as Increment 5 searched (DAG formation
    traces, then the enumerated record sources — the search keys
    on store-memory ids, and its result for a program artifact is
    recorded, never assumed). Tier 2 is the leave-one-out model
    of the frozen definition."""
    entries = []
    for rel in scan["corpus"]:
        art = scan["artifacts"][rel]
        trace = consolidate.search_dag_trace(STORE_DIR, rel)
        if not trace.get("found"):
            trace = consolidate.search_recorded_trace(STORE_DIR, rel)
        if trace.get("found"):
            entries.append({
                "member": rel, "origin": "recorded-trace",
                "recorded_trace": trace, "score": trace["score"],
                "predicted_mass": None,
                "total_tokens": art["tokens"]})
            continue
        rest = [r for r in scan["corpus"] if r != rel]
        model = set()
        for name, s in scan["subtrees"].items():
            if sum(1 for r in rest if r in s["carriers"]) >= 2:
                model.add(name)
        predicted = sum(b["block_tokens"]
                        for n, b in member_blocks(scan, rel).items()
                        if n in model)
        score = 1.0 - predicted / art["tokens"]
        entries.append({
            "member": rel, "origin": "computed-at-schedule-time",
            "recorded_trace": trace, "score": score,
            "predicted_mass": predicted,
            "model_subtrees": sorted(model),
            "total_tokens": art["tokens"]})
    return entries


def insertion_order(scan, repo=REPO):
    """Git entry order: each member's earliest commit timestamp
    (git log --diff-filter=A), ties by path. The commit per
    member is recorded."""
    rows = []
    for rel in scan["corpus"]:
        r = subprocess.run(
            ["git", "log", "--diff-filter=A", "--format=%ct %h",
             "--", rel], cwd=repo, capture_output=True, text=True)
        lines = [ln for ln in r.stdout.strip().splitlines() if ln]
        ts, commit = (int(lines[-1].split()[0]), lines[-1].split()[1]) \
            if lines else (None, None)
        rows.append({"member": rel, "first_commit": commit,
                     "first_commit_ts": ts})
    order = [r["member"] for r in
             sorted(rows, key=lambda r: (r["first_commit_ts"],
                                         r["member"]))]
    return order, rows


def build_orders(entries, insertion):
    pos = {rel: n for n, rel in enumerate(insertion)}
    by_id = {e["member"]: e for e in entries}
    scheduled = sorted(insertion,
                       key=lambda rel: (-by_id[rel]["score"],
                                        pos[rel]))
    return {"scheduled": scheduled, "control": list(insertion)}


# ---------------------------------------------------------------------------
# Replay — prefix by prefix through the gate's arithmetic and
# soundness discipline.
# ---------------------------------------------------------------------------

def baseline_soundness(scan, omnic, work_root):
    """Every corpus original, copied into the work root, compiles;
    for each of its documented cases the expected value is
    MEASURED from the original itself — two consecutive runs,
    required to agree (Amendment 1: distill's baseline discipline;
    documented-vs-measured agreement is recorded per case, and
    mode63/mlp_tuned.omni's documented examples are stale)."""
    base_dir = Path(work_root) / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for rel in scan["corpus"]:
        art = scan["artifacts"][rel]
        dst = base_dir / Path(rel).name
        dst.write_text(art["text"])
        c = omnic.compile(dst, base_dir / f"{Path(rel).stem}.omni_bc")
        cases = []
        measured_goldens = []
        all_ok = c["exit"] == 0
        for g in documented_goldens(art["text"]):
            r1 = run_multi(omnic, dst, g["args"])
            r2 = run_multi(omnic, dst, g["args"])
            deterministic = r1["value"] == r2["value"] \
                and r1["value"] is not None
            all_ok = all_ok and deterministic
            cases.append({
                "args": g["args"], "documented": g["expected"],
                "measured": r1["value"],
                "documented_matches_measured":
                    r1["value"] == g["expected"],
                "deterministic": deterministic})
            measured_goldens.append({"args": g["args"],
                                     "expected": r1["value"]})
        out[rel] = {"compile_exit": c["exit"], "cases": cases,
                    "documented_agree":
                    sum(1 for x in cases
                        if x["documented_matches_measured"]),
                    "pass": all_ok,
                    "measured_goldens": measured_goldens}
    return out


def replay(scan, order, omnic, defs, work_root, label,
           baseline):
    """For each prefix k = 1..n: build the candidate, measure
    delta-MDL on the corpus snapshot, and run the step's
    soundness (every abstraction compiles; every rewritten
    member compiles and reproduces its documented goldens).
    Returns (steps, raw) where raw maps k -> the step record
    dict (the evidence file content)."""
    work_root = Path(work_root)
    steps, raw = [], {}
    tokens_before = sum(scan["artifacts"][rel]["tokens"]
                        for rel in scan["corpus"])
    for k in range(1, len(order) + 1):
        prefix = order[:k]
        cand = build_candidate(scan, prefix, defs)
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
            checks[f"member:{rel}"] = check_program(
                omnic, cdir / Path(rel).name, goldens,
                cdir / f"{Path(rel).stem}.omni_bc")
        sound = all(c["pass"] for c in checks.values())
        verdict = 1 if (dmdl > DELTA_MDL_GATE and sound) else -1
        rec = {
            "format": "omni-mind-subtree-consolidation-step/1",
            "id": f"subtree-consolidation-replay-{label}-k{k}-"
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
    """Scan -> savings -> scores -> orders -> baseline -> both
    replays. The returned dict is the canonical run core: no
    absolute paths, no clocks — two runs over the same repo state
    with the same work_root produce byte-identical canonical
    serializations."""
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    omnic = distill.Omnic()
    defs = std_definitions(omnic)
    scan = scan_corpus()
    savings = savings_table(scan, defs)
    entries = score_members(scan)
    insertion, git_rows = insertion_order(scan)
    orders = build_orders(entries, insertion)
    # Never-forget (BL-30 N-2): a corpus member that is a
    # marked memory is exempt from replacement — dropped from
    # both orders, the exemption recorded below; savings and
    # scores still measure it. The shared strict reader raises
    # ImportanceUndetermined on an undeterminable marker state
    # (BL-30 N-4), and the run refuses. With no marked member
    # the orders are exactly the pre-guard orders and the
    # record gains no key.
    exempt = importance.exempt_members(STORE_DIR, scan["corpus"])
    if exempt:
        orders = {label: [m for m in order if m not in exempt]
                  for label, order in orders.items()}
    baseline = baseline_soundness(scan, omnic, work_root)
    steps_s, _ = replay(scan, orders["scheduled"], omnic, defs,
                        work_root, "scheduled", baseline)
    steps_c, _ = replay(scan, orders["control"], omnic, defs,
                        work_root, "control", baseline)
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
           "git_entry": git_rows,
           "scheduled_order": orders["scheduled"],
           "control_order": orders["control"],
           "baseline_soundness": baseline,
           "trajectories": {"scheduled": steps_s,
                            "control": steps_c}}
    if exempt:
        out["never_forget_exempt"] = exempt
    return out


def canonical_core(pipe):
    return affect.canonical(pipe)


def adoption_point(steps):
    for s in steps:
        if s["verdict"] == 1:
            return s["k"]
    return None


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
    return f"subtree-consolidation-replay-{label}-k{k}-{GATE_DATE}"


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
                "tool": "store/subtree_consolidate.py"}
    add({"id": PARAMS_ID, "kind": "subtree-consolidation-parameters",
         "artifact": {"file": _rel(params_path)}, "parents": [],
         "produced_by": {"date": GATE_DATE,
                         "run": "subtree-consolidation-increment",
                         "tool": "store/subtree_consolidate.py"},
         "note": "Corpus rule, per-instance savings definition, "
                 "tier-1/tier-2 scheduling score, insertion order, "
                 "and the shared-subtree replay definition for "
                 "the subtree consolidation test. Design "
                 "parameters; not measurements."},
        Path(params_path).read_bytes())

    add({"id": SCHEDULE_ID, "kind": "subtree-consolidation-schedule",
         "artifact": {"file": _rel(schedule_path)},
         "parents": [PARAMS_ID, "consolidation-run-2026-12-03"],
         "produced_by": produced,
         "note": "The derived corpus and its measured savings "
                 "table, every member's score with its origin, "
                 "and the two replay orders (scheduled: "
                 "leave-one-out subtree prediction error, "
                 "descending; control: git insertion order)."},
        Path(schedule_path).read_bytes())

    for (label, k), path in sorted(step_files.items()):
        step = next(s for s in trajectories[label] if s["k"] == k)
        add({"id": step_node_id(label, k),
             "kind": "subtree-consolidation-replay-step",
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
        "id": RUN_ID, "kind": "subtree-consolidation-run-record",
        "artifact": {"file": _rel(record_path)},
        "produced_by": {"date": GATE_DATE, "run": RUN_ID,
                        "tool": "store/subtree_consolidate.py"},
        "sha256": sha256(Path(record_path).read_bytes()),
        "verdict": {"reading": "see record"}}

    def _merge(dag):
        if RUN_ID in {a["id"] for a in dag["artifacts"]}:
            return []
        step_ids = [a["id"] for a in dag["artifacts"]
                    if a["kind"]
                    == "subtree-consolidation-replay-step"]
        node["parents"] = [SCHEDULE_ID] + step_ids
        dag["artifacts"].append(node)
        return [RUN_ID]

    return provenance.update_dag(Path(dag_path).parent, _merge)


# ---------------------------------------------------------------------------
# Leg 6 — no regression. Baselines captured on
# build/trust-adjudication (this branch's point) in this
# environment, before this branch's first code, and matching the
# trust-adjudication report's recorded battery: test_affect 5/6
# with the single failure being Increment 2's known
# state-sensitive provenance assertion; test_surprise 8 pass +
# the TestNoRegression setUpClass error (the date-boundary
# artifact the adjudication report records: hard-coded GATE_DATE
# 2026-12-03 vs the sandbox UTC clock); test_formation_traces
# 10/11 with the sole failure test_scratch_dags_verify, whose
# scratch node count (98 at the branch point, real DAG 95) shifts
# by exactly the number of nodes a registration adds — the same
# disclosed class. The scratch-count delta is checked separately
# in the gate run, after registration.
# ---------------------------------------------------------------------------

BASELINE = {
    "suites": {
        "test_affect": {"ran": 6, "failures":
                        ["test_every_projection_in_dag_and_dag"
                         "_verifies"], "errors": []},
        "test_surprise": {"ran": 8, "failures": [],
                          "errors": ["setUpClass"]},
        "test_trust": {"ran": 16, "failures": [], "errors": []},
        "test_consolidate": {"ran": 12, "failures": [],
                             "errors": []},
        "test_formation_traces": {"ran": 11, "failures":
                                  ["test_scratch_dags_verify"],
                                  "errors": []},
        "test_adjudicate": {"ran": 14, "failures": [],
                            "errors": []},
    },
    "golden_walk_all_pass": True,
    "conflicts": {"returncodes": [0, 0], "cases": 64,
                  "conflicts_found": 0, "runs_identical": True},
    "fact_conflicts": {"returncode": 0, "differing_keys": [],
                       "minted_basenames_identical": True},
    "formation_traces_scratch_node_count": 98,
    "dag_node_count": 95,
}

_SUITE_RE = re.compile(r"Ran (\d+) tests")
_FAIL_RE = re.compile(r"^FAIL: (\S+)", re.M)
_ERR_RE = re.compile(r"^ERROR: (\S+)", re.M)


def _run_suite(name, store_dir):
    r = subprocess.run([sys.executable,
                        str(Path(store_dir) / "tests" /
                            f"{name}.py")],
                       capture_output=True, text=True,
                       env=dict(os.environ))
    m = _SUITE_RE.search(r.stderr)
    return {"ran": int(m.group(1)) if m else None,
            "failures": sorted(_FAIL_RE.findall(r.stderr)),
            "errors": sorted(_ERR_RE.findall(r.stderr)),
            "returncode": r.returncode}


def regression(store_dir=STORE_DIR):
    """Leg 6 (the scratch-count delta is measured separately,
    post-registration, in the gate run)."""
    store_dir = Path(store_dir)
    ev = {"suites": {}}
    for name, want in BASELINE["suites"].items():
        got = _run_suite(name, store_dir)
        ev["suites"][name] = {
            **got, "baseline": want,
            "pass": got["ran"] == want["ran"]
                    and got["failures"] == want["failures"]
                    and got["errors"] == want["errors"]}
    omnic = distill.Omnic()
    env = dict(os.environ, OMNIC=omnic.bin, OMNI_DIR=omnic.dir)
    with tempfile.TemporaryDirectory(prefix="subtree-reg-",
                                     dir=REPO) as td:
        root = Path(td)
        sstore = surprise.copy_store(root)

        reg = form.run_golden_walk(omnic, sstore)
        ev["golden_walk"] = {"all_pass": reg["all_pass"],
                             "pass": reg["all_pass"]
                             == BASELINE["golden_walk_all_pass"]}

        def run_conflicts(out_name):
            out_c = root / out_name
            r = subprocess.run(
                [sys.executable, str(sstore / "conflicts.py"),
                 "--links", str(sstore / "links.txt"),
                 "--out-dir", str(out_c),
                 "--scratch", str(root / f"{out_name}-scratch")],
                capture_output=True, text=True, env=env)
            files = sorted(out_c.glob("conflict-check-*.json"))
            rec = json.loads(files[0].read_text()) if files \
                else None
            return r.returncode, rec

        rc1, c1 = run_conflicts("out-conflicts-1")
        rc2, c2 = run_conflicts("out-conflicts-2")
        keys = ("case_surface", "cases", "conflicts")
        got = {"returncodes": [rc1, rc2],
               "cases": len(c1["cases"]) if c1 else None,
               "conflicts_found": c1["conflicts"] if c1 else None,
               "runs_identical": bool(c1 and c2 and
                                      all(c1[k] == c2[k]
                                          for k in keys))}
        ev["conflicts"] = {**got, "baseline": BASELINE["conflicts"],
                           "pass": got == BASELINE["conflicts"]}

        out_f = root / "out-fact"
        r = subprocess.run(
            [sys.executable, str(sstore / "fact_conflicts.py"),
             "--fixture", str(sstore / "fixtures" / "eve-facts.json"),
             "--out-dir", str(out_f)],
            capture_output=True, text=True, env=env)
        new_files = sorted(out_f.glob("fact-conflict-check-*.json"))
        new_rec = json.loads(new_files[0].read_text())
        old_rec = json.loads(
            (store_dir / "records" /
             "fact-conflict-check-2026-12-03.json").read_text())
        diffs = consolidate._record_diff(
            old_rec, new_rec, skip={"date", "fixture", "minted"})
        minted_same = sorted(Path(p).name
                             for p in old_rec["minted"]) == \
            sorted(Path(p).name for p in new_rec["minted"])
        got = {"returncode": r.returncode, "differing_keys": diffs,
               "minted_basenames_identical": minted_same}
        ev["fact_conflicts"] = {
            **got, "baseline": BASELINE["fact_conflicts"],
            "pass": got == BASELINE["fact_conflicts"]}
    ev["pass"] = all(v["pass"] for v in ev["suites"].values()) \
        and ev["golden_walk"]["pass"] and ev["conflicts"]["pass"] \
        and ev["fact_conflicts"]["pass"]
    return ev


def scratch_node_count():
    """The formation-traces scratch sequence's DAG node count
    (the state-sensitive expectation of leg 6)."""
    import formation_traces
    seq = formation_traces.scratch_sequence()
    leg = seq["leg5_scratch_dag"]
    return {"node_count": leg["node_count"], "pass": leg["pass"]}


# ---------------------------------------------------------------------------
# The gate run.
# ---------------------------------------------------------------------------

def gate_run(out_path, register=False, out_fd=None):
    work_root = REPO / "subtree-consolidation-work"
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
    for label in ("scheduled", "control"):
        for s in pipe_a["trajectories"][label]:
            src = work_root / f"{label}-k{s['k']}.json"
            dst = RECORDS_DIR / \
                f"subtree-consolidation-replay-{label}-k{s['k']}" \
                f"-{GATE_DATE}.json"
            distill.fresh_write_bytes(dst, src.read_bytes(),
                                      dir_fd=rec_fd)
            step_files[(label, s["k"])] = dst
    os.close(rec_fd)

    # Leg 4 — determinism: run B over the same repo state with
    # the same work root (wiped between runs).
    for p in work_root.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    pipe_b = run_pipeline(work_root)
    leg4 = {"cores_byte_identical":
            canonical_core(pipe_a) == canonical_core(pipe_b),
            "raw_record_hashes_identical":
            [s["record_sha256"] for lab in ("scheduled", "control")
             for s in pipe_a["trajectories"][lab]]
            == [s["record_sha256"] for lab in ("scheduled", "control")
                for s in pipe_b["trajectories"][lab]]}
    leg4["pass"] = leg4["cores_byte_identical"] and \
        leg4["raw_record_hashes_identical"]
    shutil.rmtree(work_root)

    # Leg 1 — heterogeneity of the per-instance savings.
    savings_values = sorted({r["saving"] for r in pipe_a["savings"]})
    leg1 = {"savings_by_member":
            {r["member"]: r["saving"] for r in pipe_a["savings"]},
            "distinct_savings_values": savings_values,
            "pass": len(savings_values) >= 2}

    # Leg 2 — trajectories and adoption points.
    s_adopt = adoption_point(pipe_a["trajectories"]["scheduled"])
    c_adopt = adoption_point(pipe_a["trajectories"]["control"])
    if s_adopt is None and c_adopt is None:
        leg2_pass = True
    elif s_adopt is None:
        leg2_pass = False
    elif c_adopt is None:
        leg2_pass = True
    else:
        leg2_pass = s_adopt <= c_adopt
    leg2 = {"scheduled_adoption_point": s_adopt,
            "control_adoption_point": c_adopt,
            "scheduled_trajectory":
            [s["delta_mdl_nats"]
             for s in pipe_a["trajectories"]["scheduled"]],
            "control_trajectory":
            [s["delta_mdl_nats"]
             for s in pipe_a["trajectories"]["control"]],
            "pass": leg2_pass}

    # Leg 3 — full-corpus fidelity.
    fs = pipe_a["trajectories"]["scheduled"][-1]
    fc = pipe_a["trajectories"]["control"][-1]
    leg3 = {"scheduled_final_delta_mdl_nats": fs["delta_mdl_nats"],
            "control_final_delta_mdl_nats": fc["delta_mdl_nats"],
            "scheduled_final_verdict": fs["verdict"],
            "control_final_verdict": fc["verdict"],
            "scheduled_final_soundness": fs["soundness_all_pass"],
            "control_final_soundness": fc["soundness_all_pass"]}
    leg3["pass"] = fs["delta_mdl_nats"] == fc["delta_mdl_nats"] \
        and fs["verdict"] == fc["verdict"]

    schedule_record = {
        "format": "omni-mind-subtree-consolidation-schedule/1",
        "id": SCHEDULE_ID, "date": GATE_DATE,
        "tool": "store/subtree_consolidate.py",
        "parameters": PARAMS_ID,
        "scan": pipe_a["scan"], "savings": pipe_a["savings"],
        "scores": pipe_a["scores"],
        "git_entry": pipe_a["git_entry"],
        "insertion_order": pipe_a["insertion_order"],
        "scheduled_order": pipe_a["scheduled_order"],
        "control_order": pipe_a["control_order"]}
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

    # Leg 6 — no regression (suites + store surfaces; the
    # scratch-count delta completes after registration below).
    leg6 = regression(STORE_DIR)

    record = {"format": "omni-mind-subtree-consolidation-run/1",
              "id": RUN_ID, "date": GATE_DATE,
              "tool": "store/subtree_consolidate.py",
              "design": "subtree consolidation test: the derived "
                        "whole-program corpus replayed in "
                        "surprise order vs insertion order "
                        "through the distill gate's arithmetic "
                        "and soundness discipline; the scheduler "
                        "adopts nothing",
              "schedule_record": {
                  "file": f"store/records/{schedule_path.name}",
                  "sha256": sha256(schedule_path.read_bytes())},
              "scan": pipe_a["scan"], "savings": pipe_a["savings"],
              "scores": pipe_a["scores"],
              "insertion_order": pipe_a["insertion_order"],
              "scheduled_order": pipe_a["scheduled_order"],
              "control_order": pipe_a["control_order"],
              "baseline_soundness": pipe_a["baseline_soundness"],
              "trajectories": pipe_a["trajectories"],
              "leg1_heterogeneity": leg1,
              "leg2_trajectories": leg2,
              "leg3_full_corpus_fidelity": leg3,
              "leg4_determinism": leg4,
              "leg6_no_regression": leg6}
    if "never_forget_exempt" in pipe_a:
        record["never_forget_exempt"] = \
            pipe_a["never_forget_exempt"]

    # Leg 5 — provenance, and leg 6's scratch-count delta, both
    # completed with registration.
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
        scratch = scratch_node_count()
        leg6["formation_traces_scratch"] = {
            "baseline_node_count":
            BASELINE["formation_traces_scratch_node_count"],
            "measured_node_count_after_step_registration":
            scratch["node_count"],
            "expected_delta": len(added),
            "measured_delta": scratch["node_count"]
            - BASELINE["formation_traces_scratch_node_count"],
            "scratch_verify_pass": scratch["pass"]}
        leg6["formation_traces_scratch"]["pass"] = \
            leg6["formation_traces_scratch"]["measured_delta"] \
            == len(added) and scratch["pass"]
        leg6["pass"] = leg6["pass"] and \
            leg6["formation_traces_scratch"]["pass"]
    else:
        leg5 = {"registered": False, "pass": False,
                "note": "gate-run invoked without --register; "
                        "leg 5 not run against the real DAG (the "
                        "suite exercises registration against a "
                        "copy)"}
    record["leg5_provenance"] = leg5
    record["leg6_no_regression"] = leg6

    legs = [leg1["pass"], leg2["pass"], leg3["pass"],
            leg4["pass"], leg5["pass"], leg6["pass"]]
    if not leg1["pass"]:
        record["verdict"] = "NEGATIVE FINDING — corpus still " \
                            "symmetric; increment closes with " \
                            "no further leg claimed"
    elif all(legs):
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
    print(f"subtree consolidation gate run: {record['verdict']} "
          f"-> {out_path}")
    if register and record["verdict"] == "GATE PASSED":
        added = register_run_record(out_path)
        ok, msg = _provenance_verify(STORE_DIR)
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
        scan = scan_corpus()
        omnic = distill.Omnic()
        defs = std_definitions(omnic)
        print(json.dumps({
            "subtrees": {n: {k: v for k, v in s.items()
                             if k != "identity"}
                         for n, s in scan["subtrees"].items()},
            "corpus": scan["corpus"],
            "savings": savings_table(scan, defs)}, indent=1))
        return 0
    if args.cmd == "schedule":
        scan = scan_corpus()
        entries = score_members(scan)
        insertion, _rows = insertion_order(scan)
        orders = build_orders(entries, insertion)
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
        # record file allowed by exact path — BL-31 M1).
        refusal = distill.out_refusal(
            args.out, store_dir=STORE_DIR,
            allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        if refusal is not None:
            print(f"subtree_consolidate: --out {args.out!r} "
                  f"refused: {refusal}; refused before any write",
                  file=sys.stderr)
            return 2
        try:
            out_fd = distill.anchor_out_dir(
                args.out, store_dir=STORE_DIR,
                allow_files=(RECORDS_DIR / f"{RUN_ID}.json",))
        except OSError as e:
            print(f"subtree_consolidate: --out {args.out!r} "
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
            print(f"subtree_consolidate: never-forget marker "
                  f"state undetermined — {e}; gate run refused",
                  file=sys.stderr)
            return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
