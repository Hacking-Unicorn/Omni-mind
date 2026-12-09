#!/usr/bin/env python3
"""Construction-channel adoption — Omni Mind (2026-12-03).

A second discovery channel for program-memories, registered as its
own increment BEFORE any of its results existed (the registration
below is verbatim). Caleb's standing doctrine for Omni is
learn-by-construction: the proposer constructs; the verifier
judges. The neuron-growth increment
(omni-mind-neuron-growth-results-2026-12-03.md) registered a
tuner-only gate and rejected mlp5 / mlp7 / mlp2l at 0/30 seeds
each — while hand-constructed witness thetas for mlp7 and mlp2l
verified at 0/96 on QUAD on the sound omnic routes. This module
tests the construction basis on its own registered terms.

THE REGISTRATION (verbatim):

  "a solution discovered by construction is adoptable if (a) its
  construction rationale is recorded (the derivation, not just
  the numbers), (b) it verifies 0 errors on the full QUAD case
  set on all three sound routes, with the defective route shown
  to match sim(x3:=0) exactly, and (c) it enters the store
  through the existing formation discipline (compile, goldens,
  re-verify, provenance) — the surprise gate's role for
  constructed solutions: record the candidate's surprise score
  and the construction provenance; construction is a distinct,
  labeled discovery channel, not a bypass."

The formation discipline is form.py's, mapped to a program-memory
candidate (the pack_mem family legs that have no analogue are
named as such in the record): precondition DAG verify; compile;
goldens — for a program-memory the golden set is QUAD itself,
reproduced exactly on the three sound routes with the defective
route matching sim(x3:=0); write (canonical program file +
formation record); written-file re-verify (compile + the full
route verification from the written file); regression
(golden_walk over the store, store memories fingerprint
unchanged); provenance append + verify, with rollback on any
post-write failure. The discipline runs on a SCRATCH store first;
only a clean scratch pass proceeds to this copy's real store.

Usage:
  python3 construct.py baseline
  python3 construct.py verify ARCH        # fresh witness check
  python3 construct.py form ARCH          # scratch, then real
  python3 construct.py mlp5               # the mlp5 attempt
  python3 construct.py nonregression

Records land in construction-adoption-run-2026-12-03/ (repo root).
Environment: the route helpers come from mode63/neurongrowth.py;
the compile/golden-walk legs use distill.Omnic's convention.
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
RECORDS_DIR = STORE_DIR / "records"
RUN_DIR = REPO / "construction-adoption-run-2026-12-03"
NEURON_GROWTH_HEAD = "474064511edbd65d7ae302aa0278104f04e3e387"

sys.path.insert(0, str(STORE_DIR))
sys.path.insert(0, str(REPO / "mode63"))
import distill  # noqa: E402
import form  # noqa: E402
import surprise  # noqa: E402
import provenance  # noqa: E402  (the DAG lock
                   # + merge helpers, BL-33 M-B)
import neurongrowth as ng  # noqa: E402

TODAY = _date.today().isoformat()

WITNESSES = {
    "mlp7": (-14, -14, -14, -14, -14, -14, -28, -1),
    "mlp2l": (-14, -14, -14, -14, -14, -14, 0, 0, 0, -1),
}

TUNER_BEST_ERRORS = {"mlp7": 1, "mlp2l": 3, "mlp5": 4}

DERIVATIONS = {
    "mlp7": (
        "Pair-hinge coverage. (1) A pair hinge at bias -14 pays "
        "ReLU(xi + xj - 14), positive iff the pair sum reaches 15. "
        "Over QUAD's grammar (off-diagonal companions are 0, -10, "
        "or other highs; mid values live only on the diagonal) a "
        "pair sum reaches 15 exactly when both members read >= 8 "
        "— verified exhaustively over all 96 cases x 6 pairs, "
        "zero violations. So each pair hinge is a hot-pair "
        "detector: it pays (sum - 14) >= 2 on a genuine hot pair "
        "and exactly 0 otherwise. Any fault input (>= 2 sensors "
        ">= 8) contains a hot pair, so pair evidence >= 2. "
        "(2) The global hinge at bias -28 pays ReLU(total - 28). "
        "The strongest negative input, (7,7,7,7), totals exactly "
        "28 — the maximum over all negative cases — so the "
        "global hinge pays 0 on every negative; on faults it is "
        "pure bonus. (3) Threshold t = -1: every positive scores "
        ">= 2 - 1 = +1 > 0; every negative scores exactly "
        "0 + 0 - 1 = -1 < 0. The knife edges are the isolated "
        "(8,8) pair (score exactly +1) and (7,7,7,7) (exactly "
        "-1): the construction is tight, with min signed score "
        "+1 over the 96 cases (margin 153 in the tuner's capped "
        "accounting)."),
    "mlp2l": (
        "Lossless conjunction. (1) Layer 1 is the same six pair "
        "hinges at bias -14 as mlp7: hot-pair detectors paying "
        "(sum - 14) >= 2 on a genuine hot pair, 0 otherwise (the "
        "pair-sum >= 15 iff both >= 8 fact, verified over the "
        "case set). (2) Layer 2's biases are 0, and hinge outputs "
        "are non-negative, so each conjunction neuron passes its "
        "input sum through unchanged: g0 = h01 + h23, "
        "g1 = h02 + h13, g2 = h03 + h12. The three conjunctions "
        "partition the six pairs — each pair is counted exactly "
        "once — so the score is the total pair evidence plus "
        "t = -1, with no global hinge needed: the second layer "
        "is a lossless summer, not an approximation. (3) Any "
        "fault input has a hot pair, so score >= 2 - 1 = +1; "
        "every negative has none, so score = -1. Min signed "
        "score +1 over the 96 cases (margin 153)."),
}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def write_run_record(name, record):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    p = RUN_DIR / name
    p.write_text(json.dumps(record, indent=1) + "\n")
    return p


# ---------------------------------------------------------------------------
# Route verification — gate leg (b), implemented exactly as registered:
# the three sound routes must reproduce the simulation (and hence the
# label) on every case; the defective default `run` route must match
# the simulation with x3 := 0 on every case.
# ---------------------------------------------------------------------------

def verify_routes(path, arch, theta):
    sim = ng.ARCHS[arch]["sim"]
    out = {}
    for route in ng.ROUTES:
        bad = []
        for (x, label) in ng.DATASET4:
            r = ng.run_route(route, Path(path), list(x))
            if r["exit"] != 0 or r["value"] is None:
                bad.append({"case": list(x), "label": label,
                            "fault": "exit/value", "got": r})
                continue
            y, s = ng.unpack(r["value"])
            if route == "rust-run":
                ey, es = sim((x[0], x[1], x[2], 0), theta)
            else:
                ey, es = sim(x, theta)
            es = max(-50, min(50, es))
            if y != ey or s != es or (route != "rust-run"
                                      and y != label):
                bad.append({"case": list(x), "label": label,
                            "got": [y, s], "expected": [ey, es]})
        out[route] = {
            "cases": len(ng.DATASET4), "mismatches": bad,
            "basis": ("sim(x3:=0) — the defective route, per the "
                      "isolated argument defect"
                      if route == "rust-run" else
                      "simulation + label, exact")}
    return out


def routes_pass(rep):
    return all(len(r["mismatches"]) == 0 for r in rep.values())


def sim_receipts(arch, theta):
    """The derivation's numeric receipts, recomputed from the sim:
    errors, margin, min signed score, min positive / max negative
    score."""
    e, m, _errs, cases = ng.make_eval(ng.ARCHS[arch]["sim"])(theta)
    return {"errors": e, "margin": m,
            "min_signed_score": min(lab * s for (_x, lab, _y, s)
                                    in cases),
            "min_positive_score": min(s for (_x, lab, _y, s)
                                      in cases if lab == 1),
            "max_negative_score": max(s for (_x, lab, _y, s)
                                      in cases if lab == -1)}


# ---------------------------------------------------------------------------
# The adopted source: witness literals (neurongrowth.variant_text's
# asserted substitution) + the header's UNTUNED paragraph replaced by
# the adoption note + the examples block regenerated at the adopted
# theta (each example recomputed from the sim, never hand-written).
# ---------------------------------------------------------------------------

EXAMPLE_INPUTS = [(10, 10, 10, 10), (0, 0, 0, 0), (10, 0, 0, 0),
                  (5, 5, 5, 5), (8, 8, 8, 8)]
EXAMPLE_DESCS = {(10, 10, 10, 10): "fault", (0, 0, 0, 0): "healthy",
                 (10, 0, 0, 0): "one high, healthy",
                 (5, 5, 5, 5): "middling, healthy",
                 (8, 8, 8, 8): "fault"}


def _replace_span(lines, start_pred, end_pred, new_lines):
    i = next(k for k, ln in enumerate(lines) if start_pred(ln))
    j = next(k for k in range(i, len(lines)) if end_pred(lines[k]))
    return lines[:i] + new_lines + lines[j + 1:]


BRIEF_DERIVATIONS = {
    "mlp7": [
        "// Derivation, in brief: pair bias -14 makes each pair",
        "// hinge a hot-pair detector (a pair sum reaches 15",
        "// exactly when both sensors read >= 8); global bias -28",
        "// keeps the strongest negative, (7,7,7,7), at exactly",
        "// zero global evidence; threshold -1 then splits the",
        "// weakest positive (score +1) from every negative (-1).",
    ],
    "mlp2l": [
        "// Derivation, in brief: layer 1 is six pair hinges at",
        "// -14 (hot-pair detectors, as in mlp7); layer 2's biases",
        "// are 0, so the conjunction layer sums the six pair",
        "// hinges losslessly — each pair counted exactly once —",
        "// and threshold -1 splits any hot pair's evidence",
        "// (score >= +1) from every negative (exactly -1).",
    ],
}


def seed_text(arch):
    """The arch's SEED program text, read from the pinned
    neuron-growth commit (BL-34 claim 1.8). The variant
    builders substitute seed literals; after this module's
    own adoption rewrote programs/<arch>.omni with the
    adopted theta, the working file no longer contains those
    literals and building from it asserts (pattern occurs
    0x). The seed is immutable history, so it is read from
    the same pinned blob the pre-construction node cites."""
    r = subprocess.run(
        ["git", "show",
         f"{NEURON_GROWTH_HEAD}:programs/{arch}.omni"],
        cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(
            f"seed_text: git show {NEURON_GROWTH_HEAD}:"
            f"programs/{arch}.omni failed: "
            f"{r.stderr.strip()}")
    return r.stdout


def adopted_source(arch, theta, today):
    if arch not in WITNESSES:
        raise ValueError(
            f"adopted_source: no construction witness exists "
            f"for {arch!r} (the mlp5 exhaustive enumeration "
            f"is the standing verdict for that arch); there "
            f"is nothing to form")
    text = ng.variant_text(arch, theta,
                           base_text=seed_text(arch))
    sim = ng.ARCHS[arch]["sim"]
    rec_name = f"construction-formation-{arch}-{today}.json"

    note = [
        f"// ADOPTED {today} by CONSTRUCTION — discovery channel:",
        "// construction (store/construct.py), NOT the standing",
        "// tuner. The v5 tuner's registered gate rejected this",
        f"// architecture (best {TUNER_BEST_ERRORS[arch]} error(s) in "
        "30 seeds;",
        "// omni-mind-neuron-growth-results-2026-12-03.md). The",
        "// theta below was derived by hand (full derivation in",
        "// the formation record) and verified at 0 errors on all",
        "// 96 QUAD cases on the three sound omnic routes; on the",
        "// defective default `run` route its outputs match the",
        "// simulation with x3 := 0 exactly (the isolated argument",
        "// defect, neuron-growth report SS1.7). Formation record:",
        f"// store/records/{rec_name}; provenance node",
        f"// {arch}-construction-adoption.",
        "//",
    ] + BRIEF_DERIVATIONS[arch]
    lines = text.splitlines()
    lines = _replace_span(
        lines,
        lambda ln: "The literals below are the UNTUNED" in ln,
        lambda ln: ln.rstrip().endswith("mlp.omni's did."),
        note)

    ex = [f"// Examples at the adopted theta (omnic run {arch}.omni"
          " <x0..x3>):"]
    for x in EXAMPLE_INPUTS:
        y, s = sim(x, theta)
        packed = (y + 1) * 200 + (max(-50, min(50, s)) + 50)
        desc = EXAMPLE_DESCS[x]
        word = "fault" if y == 1 else "healthy"
        assert word in desc, (arch, x, y, desc)
        args = ", ".join(str(v) for v in x)
        ex.append(f"//   main({args}) -> {packed}  ({desc}, "
                  f"score {s})")
    i = next(k for k, ln in enumerate(lines)
             if ln.startswith("// Examples at the reference"))
    j = next(k for k in range(i, len(lines))
             if lines[k].startswith("// =="))
    lines = lines[:i] + ex + lines[j:]
    text = "\n".join(lines) + "\n"
    if "UNTUNED reference theta" in text:
        raise ValueError("adopted_source: UNTUNED paragraph survived")
    return text


# ---------------------------------------------------------------------------
# Formation — form.py's discipline, run against an arbitrary repo root
# (a scratch copy first, then this copy's real tree). Every soundness
# leg keeps its veto; any post-write failure rolls the write back.
# ---------------------------------------------------------------------------

def _prov_verify(store_dir):
    return surprise._provenance_verify(store_dir)


def form_arch(root, arch, theta, decision, today):
    """Run the formation discipline for one constructed candidate
    against the tree at `root` (Path). Returns the formation record
    (the on-disk record is the same dict minus leg_provenance, per
    form.py's pattern: the DAG node's hash covers the file as
    written before the provenance leg is appended)."""
    root = Path(root)
    store_dir = root / "store"
    prog_path = root / "programs" / f"{arch}.omni"
    rec_name = f"construction-formation-{arch}-{today}.json"
    rec_file = store_dir / "records" / rec_name
    omnic = distill.Omnic()
    source_text = adopted_source(arch, theta, today)

    record = {"tool": "store/construct.py", "date": today,
              "kind": "construction-adoption-formation",
              "discovery_channel": "construction",
              "registration_basis": "(a) derivation recorded; "
                                    "(b) 0 errors on QUAD on the "
                                    "three sound routes, defective "
                                    "route == sim(x3:=0); "
                                    "(c) formation discipline",
              "candidate": {"arch": arch, "theta": list(theta),
                            "program_file": f"programs/{arch}.omni",
                            "sha256": sha256(source_text.encode()),
                            "source": source_text},
              "derivation": DERIVATIONS[arch],
              "derivation_receipts": sim_receipts(arch, theta),
              "surprise_gate_record": {
                  "role": "recorded, per the registration: the "
                          "surprise score and the construction "
                          "provenance are the gate's contribution "
                          "on this channel; the adoption basis is "
                          "the construction registration, not the "
                          "gate's FORM/NO-FORM decision",
                  "decision_record": decision}}

    ok, msg = _prov_verify(store_dir)
    record["precondition_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not verify"
        return record, 2

    mem_before = surprise.fingerprint(store_dir / "memories")
    links_before = sha256((store_dir / "links.txt").read_bytes())

    with tempfile.TemporaryDirectory(prefix="construct-cand-") as td:
        cand = Path(td) / f"{arch}.omni"
        cand.write_text(source_text)

        comp = omnic.compile(cand, Path(td) / f"{arch}.bc")
        record["leg_compile"] = {
            **comp,
            "note": "exit 0 required; bc_words recorded, not "
                    "compared to form.FAMILY_WORDS (62) — that "
                    "constant is the pack_mem family's, and this "
                    "candidate is not a family member"}
        if comp["exit"] != 0:
            record["verdict"] = "REJECT (compile)"
            return record, 1

        rep = verify_routes(cand, arch, theta)
        record["leg_goldens"] = {
            "golden_set": "QUAD, 96 cases (the program-memory "
                          "analogue of form.py's packed golden)",
            "routes": rep, "pass": routes_pass(rep)}
        if not routes_pass(rep):
            record["verdict"] = "REJECT (goldens): route " \
                                "verification failed"
            return record, 1

    # -- Write + post-write legs, with rollback ----------------------
    prog_before = prog_path.read_bytes()
    dag_path = store_dir / "provenance.json"
    own_ids = []

    def rollback():
        # Rung 4 (BL-35 F-A2 Tier C): the restore goes
        # through provenance.verified_write_bytes — it lands
        # only if the file still holds exactly the bytes
        # this run wrote; a concurrent change is detected
        # and recorded, never silently overwritten.
        try:
            provenance.verified_write_bytes(
                store_dir, prog_path, prog_before,
                sha256(source_text.encode()))
        except provenance.WriteConflict as e:
            record["rollback_refused"] = str(e)
        # Surgical DAG rollback (BL-33 M-B): remove only the
        # nodes this run appended — never restore snapshot
        # bytes, which would erase anything appended since
        # the snapshot (an importance marking is Grok's
        # example). Before the append, own_ids is empty and
        # the DAG half is a no-op.
        provenance.remove_artifacts(store_dir, own_ids)
        if rec_file.exists():
            rec_file.unlink()

    # Rung 4 (BL-35 F-A2 Tier C): the in-place adoption
    # write is a verified write under the store lock — the
    # target's bytes are re-read and must still hash to the
    # pre-read (prog_before) or the write is refused before
    # it lands; the written bytes are re-hashed after.
    try:
        provenance.verified_write_bytes(
            store_dir, prog_path, source_text.encode(),
            sha256(prog_before))
    except provenance.WriteConflict as e:
        record["verdict"] = f"ABORT: {e}"
        return record, 2
    with tempfile.TemporaryDirectory(prefix="construct-written-") \
            as td:
        comp2 = omnic.compile(prog_path, Path(td) / f"{arch}.bc")
        rep2 = verify_routes(prog_path, arch, theta)
    record["leg_written_file"] = {"compile": comp2, "routes": rep2,
                                  "pass": comp2["exit"] == 0
                                          and routes_pass(rep2)}
    if not record["leg_written_file"]["pass"]:
        rollback()
        record["verdict"] = "REJECT (written file): rolled back"
        return record, 1

    reg = form.run_golden_walk(omnic, store_dir)
    mem_after = surprise.fingerprint(store_dir / "memories")
    links_after = sha256((store_dir / "links.txt").read_bytes())
    record["leg_regression"] = {
        "golden_walk": reg,
        "store_memories_unchanged": mem_after == mem_before,
        "links_unchanged": links_after == links_before}
    if not reg["all_pass"] or mem_after != mem_before \
            or links_after != links_before:
        rollback()
        record["verdict"] = "REJECT (regression): rolled back"
        return record, 1

    record["verdict"] = "ADOPTED"
    # Rung 4: the formation record lands fresh relative to
    # an anchored records/ descriptor (the Tier B shape).
    rec_fd = distill.anchor_dir(rec_file.parent)
    try:
        distill.fresh_write_text(
            rec_file, json.dumps(record, indent=1) + "\n",
            dir_fd=rec_fd)
    finally:
        os.close(rec_fd)

    dag = json.loads(dag_path.read_text())
    new_nodes = []
    pre_id = f"{arch}-pre-construction"
    form_id = f"construction-formation-{arch}"
    adopt_id = f"{arch}-construction-adoption"
    if any(a["id"] in (pre_id, form_id, adopt_id)
           for a in dag["artifacts"]):
        rollback()
        record["verdict"] = "ABORT: provenance node id already " \
                            "present (rolled back)"
        return record, 2
    new_nodes.append({
        "artifact": {"git_blob":
                     f"{NEURON_GROWTH_HEAD}:programs/{arch}.omni"},
        "id": pre_id, "kind": "program", "parents": [],
        "produced_by": {"date": "2026-12-03",
                        "run": "neuron-growth",
                        "tool": "mode63/neurongrowth.py"},
        "sha256": sha256(prog_before)})
    new_nodes.append({
        "artifact": {"file": f"store/records/{rec_name}"},
        "id": form_id, "kind": "formation-record",
        "parents": [pre_id],
        "produced_by": {"date": today, "run": "construction-adoption",
                        "tool": "store/construct.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": "ADOPTED",
                    "discovery_channel": "construction",
                    "theta": list(theta),
                    "surprise_score":
                        decision["score"]["score"],
                    "surprise_trit":
                        decision["affect"]["projection"]["trit"]}})
    new_nodes.append({
        "artifact": {"file": f"programs/{arch}.omni"},
        "id": adopt_id, "kind": "construction-adoption",
        "parents": [form_id, pre_id],
        "produced_by": {"date": today, "run": "construction-adoption",
                        "tool": "store/construct.py"},
        "sha256": sha256(prog_path.read_bytes()),
        "verdict": {"reading": "ADOPTED",
                    "discovery_channel": "construction"}})
    # own_ids is the append's RETURN VALUE (BL-34 F-4): the
    # ids this call proves it appended. The pre-rung-3 shape
    # assigned the INTENDED ids and ignored the return, so a
    # rollback could remove a node another writer had
    # appended first in the check-to-append window.
    own_ids = provenance.append_artifacts(store_dir,
                                          new_nodes)
    if set(own_ids) != {pre_id, form_id, adopt_id}:
        # A construction node id was already present —
        # appended by another writer first. This run's
        # formation is not the one the DAG now records; roll
        # back only this run's own appends and abort.
        rollback()
        record["verdict"] = "ABORT: a construction node id " \
                            "was appended by another writer " \
                            "first (rolled back)"
        return record, 2

    ok, msg = _prov_verify(store_dir)
    record["leg_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        rollback()
        record["verdict"] = "REJECT (provenance): rolled back"
        return record, 1
    return record, 0


def scratch_form(arch, theta, decision, today):
    """The full discipline against a scratch copy of the store
    (inside the repo, per surprise.py's git_blob constraint). The
    scratch tree is removed afterwards; the record is the
    evidence."""
    with tempfile.TemporaryDirectory(prefix="construction-scratch-",
                                     dir=REPO) as td:
        root = Path(td)
        surprise.copy_store(root)
        for a in ARCH_PROGRAMS:
            dst = root / "programs" / f"{a}.omni"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((REPO / "programs" / f"{a}.omni")
                            .read_bytes())
        return form_arch(root, arch, theta, decision, today)


ARCH_PROGRAMS = ("mlp5", "mlp7", "mlp2l")


# ---------------------------------------------------------------------------
# mlp5 — the construction attempt. Three honest stages: the symmetric
# construction (which fails on exactly the blind-spot cases), a
# two-level hand construction (which fails worse, and says why), and
# an EXHAUSTIVE enumeration of the integer theta space — which turns
# "no witness found" into "no witness exists (in this space)".
# ---------------------------------------------------------------------------

def mlp5_attempt():
    ev = ng.make_eval(ng.sim_mlp5)
    rec = {"arch": "mlp5", "date": TODAY,
           "theta_space": "integer thetas in the tuner's bounds: "
                          "5 pair biases in [-16, 0], t in "
                          "[-12, 0] — the space the program idiom "
                          "and the tuner both work in"}

    e, m, errs, _ = ev((-14,) * 5 + (-1,))
    rec["construction_1_symmetric"] = {
        "theta": [-14] * 5 + [-1],
        "rationale": "mlp7's pair-hinge argument restricted to "
                     "mlp5's five pairs: bias -14 hot-pair "
                     "detectors, threshold -1",
        "errors": e, "margin": m,
        "misses": [list(x) for (x, _l, _y) in errs],
        "reading": "fails on exactly the cases whose only hot "
                   "pair is (0,3) — the pair mlp5 does not have"}

    best = None
    for t in range(-12, 1):
        th = (-14, -14, -6, -6, -14, t)
        e2, m2, errs2, _ = ev(th)
        if best is None or e2 < best["errors"]:
            best = {"theta": list(th), "errors": e2, "margin": m2,
                    "misses": [list(x) for (x, _l, _y) in errs2]}
    rec["construction_2_two_level"] = {
        **best,
        "rationale": "make two of the blind-spot case's cross "
                     "pairs — (0,2) and (2,3) — sensitive (bias "
                     "-6, paying out from pair sum 7) so an "
                     "isolated (0,3) pair collects evidence "
                     "through them, keeping the remaining pairs "
                     "at -14; threshold swept exactly over "
                     "[-12, 0], best shown",
        "reading": "fails worse: the sensitive pairs also pay "
                   "out on mid diagonals and on singles at sensor "
                   "2 (which sits in both sensitive pairs), and "
                   "the threshold cannot separate the two — the "
                   "counting tension the exhaustive stage then "
                   "settles"}

    import numpy as np
    S = np.array([[x[i] + x[j] for (i, j) in ng.PAIRS_MLP5]
                  for (x, _lab, _f) in ng.QUAD], dtype=np.int64)
    L = np.array([lab for (_x, lab, _f) in ng.QUAD], dtype=np.int64)

    def errors_for(biases, t):
        H = np.maximum(S[None, :, :] + biases[:, None, :], 0)
        y = np.sign(H.sum(axis=2) + t)
        return (y != L[None, :]).sum(axis=1)

    best_err, best_list, zero = 10 ** 9, [], 0
    grid = list(itertools.product(range(-16, 1), repeat=5))
    for start in range(0, len(grid), 8192):
        arr = np.array(grid[start:start + 8192], dtype=np.int64)
        errs_t = np.stack([errors_for(arr, t)
                           for t in range(-12, 1)], axis=1)
        bi = errs_t.argmin(axis=1)
        be = errs_t[np.arange(len(arr)), bi]
        for k in range(len(arr)):
            e3 = int(be[k])
            if e3 < best_err:
                best_err = e3
                best_list = [(tuple(int(v) for v in arr[k]),
                              int(bi[k]) - 12)]
            elif e3 == best_err and len(best_list) < 5:
                best_list.append((tuple(int(v) for v in arr[k]),
                                  int(bi[k]) - 12))
            if e3 == 0:
                zero += 1
    th = best_list[0][0] + (best_list[0][1],)
    e4, m4, errs4, _ = ev(th)
    rec["stage_3_exhaustive_grid"] = {
        "bias_vectors": len(grid), "thresholds_per_vector": 13,
        "thetas_examined": len(grid) * 13,
        "zero_error_thetas": zero,
        "min_errors": best_err,
        "example_min_theta": list(th), "example_min_margin": m4,
        "example_min_misses": [list(x) for (x, _l, _y) in errs4],
        "sanity": "the grid reproduces both known points exactly: "
                  "the tuner's best theta scores 4 and the "
                  "symmetric construction scores 7 under the "
                  "same accounting (checked in the design run)"}
    rec["verdict"] = (
        "NO WITNESS EXISTS in the integer theta space: the "
        "exhaustive stage examined every theta and the minimum "
        "is 4 errors. mlp5's capacity question is therefore "
        "closed, not open: five pair hinges without the (0,3) "
        "pair cannot represent QUAD. The obstruction, named: a "
        "theta must either leave the seven (0,3)-only cases "
        "starved of evidence or pay out on the mid diagonals "
        "and the (10,-10,-10,10) case — the min-error thetas "
        "miss exactly those four (the three mid diagonals plus "
        "(10,-10,-10,10)), having bought the (0,3) cases with "
        "sensitive distance-2 pairs" if best_err == 4 and zero == 0
        else f"grid result: min {best_err} errors, {zero} zero-"
             "error thetas — see record")
    return rec


# ---------------------------------------------------------------------------
# Baseline / non-regression
# ---------------------------------------------------------------------------

def baseline():
    return {"date": TODAY,
            "store_fingerprint": surprise.fingerprint(STORE_DIR),
            "tuner_md5": _md5(REPO / "mode63" / "tuner.py"),
            "population_md5": _md5(REPO / "mode63" / "population.py")}


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def nonregression(base):
    from tuner import DATASET
    text = (REPO / "programs" / "mlp.omni").read_text()
    rep = ng.verify_program(text, DATASET, ng.sim_control,
                            (-12, -14, -14, -3))
    now = surprise.fingerprint(STORE_DIR)
    changed = sorted(k for k in set(base["store_fingerprint"])
                     | set(now)
                     if base["store_fingerprint"].get(k)
                     != now.get(k))
    sanctioned = {"provenance.json"} | {
        f"records/construction-formation-{a}-{TODAY}.json"
        for a in ("mlp7", "mlp2l")}
    return {
        "mlp3_routes": {r: {"cases": v["cases"],
                            "mismatches": len(v["mismatches"])}
                        for r, v in rep.items()},
        "mlp3_pass": all(len(v["mismatches"]) == 0
                         for v in rep.values()),
        "tuner_md5": _md5(REPO / "mode63" / "tuner.py"),
        "population_md5": _md5(REPO / "mode63" / "population.py"),
        "tuner_files_unchanged":
            _md5(REPO / "mode63" / "tuner.py") == base["tuner_md5"]
            and _md5(REPO / "mode63" / "population.py")
            == base["population_md5"],
        "store_changed_files": changed,
        "store_changes_sanctioned": set(changed) <= sanctioned,
        "control_lower_bound": ng.control_lower_bound(),
        "control_facts": "the mlp3-topology floor on QUAD stands "
                         "as recorded (12 errors, from "
                         "control_lower_bound over the unchanged "
                         "case set)"}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def cmd_baseline():
    rec = baseline()
    p = write_run_record("baseline.json", rec)
    print(f"baseline: {len(rec['store_fingerprint'])} store files; "
          f"tuner md5 {rec['tuner_md5']}; -> {p}")


def cmd_verify(arch):
    if arch not in WITNESSES:
        print(f"construct: ABORT: no construction witness "
              f"exists for arch {arch!r}; nothing to verify "
              f"(the mlp5 exhaustive enumeration is the "
              f"standing verdict for that arch)")
        return 2
    theta = WITNESSES[arch]
    text = ng.variant_text(arch, theta,
                           base_text=seed_text(arch))
    with tempfile.TemporaryDirectory(prefix="construct-verify-") \
            as td:
        cand = Path(td) / f"{arch}.omni"
        cand.write_text(text)
        rep = verify_routes(cand, arch, theta)
    rec = {"arch": arch, "theta": list(theta), "date": TODAY,
           "kind": "witness-reverification (fresh, construction "
                   "increment)",
           "sim_receipts": sim_receipts(arch, theta),
           "routes": rep, "pass": routes_pass(rep)}
    p = write_run_record(f"witness-reverify-{arch}.json", rec)
    print(f"{arch} witness re-verify: pass={rec['pass']} "
          f"sim errors={rec['sim_receipts']['errors']} -> {p}")
    return 0 if rec["pass"] else 1


def cmd_form(arch):
    if arch not in WITNESSES:
        # A principled refusal, not a KeyError (BL-34 claim
        # 1.8): mlp5's construction attempt ended in an
        # EXHAUSTIVE enumeration of its theta space — no
        # witness exists, so there is nothing to form. The
        # enumeration record (cmd `mlp5`) is the verdict.
        print(f"construct: ABORT: no construction witness "
              f"exists for arch {arch!r}; form is not "
              f"available (the mlp5 exhaustive enumeration "
              f"is the standing verdict for that arch)")
        return 2
    theta = WITNESSES[arch]
    model = surprise.family_model(STORE_DIR)
    source_text = adopted_source(arch, theta, TODAY)
    decision = surprise.decide(
        model, source_text,
        {"key": arch, "name": f"{arch} QUAD witness (construction)",
         "value": None}, distill.Omnic())
    print(f"{arch}: surprise score "
          f"{decision['score']['score']}, projection trit "
          f"{decision['affect']['projection']['trit']}, gate "
          f"decision {decision['decision']} (recorded; the "
          f"adoption basis is the construction registration)")

    srec, src = scratch_form(arch, theta, decision, TODAY)
    sp = write_run_record(f"formation-scratch-{arch}.json",
                          {k: v for k, v in srec.items()
                           if k != "candidate"} |
                          {"candidate_sha256":
                           srec.get("candidate", {}).get("sha256")})
    print(f"{arch} scratch formation: {srec['verdict']} -> {sp}")
    if src != 0 or srec["verdict"] != "ADOPTED":
        print(f"{arch}: scratch discipline did not pass cleanly; "
              f"real store NOT touched")
        return 1
    rec, rc = form_arch(REPO, arch, theta, decision, TODAY)
    rp = write_run_record(f"formation-real-{arch}.json",
                          {k: v for k, v in rec.items()
                           if k != "candidate"} |
                          {"candidate_sha256":
                           rec.get("candidate", {}).get("sha256")})
    print(f"{arch} real formation: {rec['verdict']} -> {rp}")
    return rc


def cmd_mlp5():
    rec = mlp5_attempt()
    p = write_run_record("mlp5-attempt.json", rec)
    print(f"mlp5 attempt: {rec['verdict']} -> {p}")
    return 0


def cmd_nonregression():
    base = json.loads((RUN_DIR / "baseline.json").read_text())
    rec = nonregression(base)
    p = write_run_record("nonregression.json", rec)
    print(f"nonregression: mlp3 pass={rec['mlp3_pass']}, tuner "
          f"unchanged={rec['tuner_files_unchanged']}, store "
          f"changes sanctioned={rec['store_changes_sanctioned']} "
          f"-> {p}")
    return 0 if (rec["mlp3_pass"] and rec["tuner_files_unchanged"]
                 and rec["store_changes_sanctioned"]) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "verify", "form",
                                    "mlp5", "nonregression"])
    ap.add_argument("arch", nargs="?", choices=["mlp5", "mlp7",
                                                "mlp2l"])
    args = ap.parse_args()
    if args.cmd == "baseline":
        cmd_baseline()
        return 0
    if args.cmd == "verify":
        return cmd_verify(args.arch)
    if args.cmd == "form":
        return cmd_form(args.arch)
    if args.cmd == "mlp5":
        return cmd_mlp5()
    if args.cmd == "nonregression":
        return cmd_nonregression()
    return 2


if __name__ == "__main__":
    sys.exit(main())
