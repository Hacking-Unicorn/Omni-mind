#!/usr/bin/env python3
"""Construction-channel adoption for EXACT — Omni Mind
(2026-12-03).

The EXACT increment (mode63/exact.py) is the family's first
test of a NON-MONOTONE rule: PENTA's 262 cases relabeled "fault
iff exactly two sensors read >= 8". Its adoption gate is the
construction registration, verbatim in force (from
store/construct.py, the registration under which mlp7 and mlp2l
were adopted):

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

Instantiated for EXACT (the substitutions are the ones the
pre-registration names on its face): the case set is EXACT's
262; the defective route must match sim(x3:=0, x4:=0) — the
default `run` route zeroes every argument past the third, and
the program's main takes five arguments; the golden set is
EXACT itself; the compile leg records bc_words without
comparing it to form.FAMILY_WORDS. Candidate precedence, per
the pre-registration: the constructed mlp11x2 witness first; a
tuner-found 0-error theta would enter under the same
verification with its channel labeled tuner-found only if
construction failed. (By the pre-registration's monotonicity
theorem, no tuner-found candidate can exist for either
single-layer control topology.)

The candidate is a COMPOSITION: its first layer is the adopted
mlp11's pair-hinge bank, the witness biases (-14 x10) reused
verbatim as a component. The composition is recorded three
ways: in this module's derivation text, in the formation
record's `composition` field, and structurally — the adoption
node appended to the provenance DAG lists
mlp11-construction-adoption among its parents.

The formation discipline is form.py's, via the same mapping
construct_penta.py / construct_trio.py used: precondition DAG
verify; compile; goldens; write (canonical program file +
formation record); written-file re-verify; regression
(golden_walk, store memories fingerprint unchanged); provenance
append + verify, with rollback on any post-write failure.
Scratch store first; only a clean scratch pass proceeds to this
copy's real store.

Usage:
  python3 construct_exact.py verify   # fresh witness check
  python3 construct_exact.py form     # scratch, then real
  python3 construct_exact.py nonregression

Records land in exact-run-2026-12-03/ (repo root).
"""

import argparse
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
RECORDS_DIR = STORE_DIR / "records"
RUN_DIR = REPO / "exact-run-2026-12-03"
# The commit that introduced programs/mlp11x2.omni at its
# reference theta (the pre-construction artifact's git blob).
EXACT_PROGRAM_COMMIT = "914e80c539be93311f0ddd982008907b4634e2c4"
# The reused citizen: the adopted mlp11, its program file at
# its adoption commit in this copy's history and its provenance
# node.
COMPOSED_CITIZEN = {
    "arch": "mlp11",
    "program_file": "programs/mlp11.omni",
    "formation_record":
        "store/records/construction-formation-mlp11-"
        "2026-12-04.json",
    "provenance_node": "mlp11-construction-adoption",
    "component_reused": "the hidden pair-hinge layer: the ten "
                        "pair biases (-14 x10) of mlp11's "
                        "adopted witness theta, verbatim, as "
                        "this program's layer 1",
    "not_reused": "mlp11's global hinge and threshold — its "
                  "output stage, which is not part of the "
                  "hidden layer being composed",
}

sys.path.insert(0, str(STORE_DIR))
sys.path.insert(0, str(REPO / "mode63"))
import construct  # noqa: E402  (QUAD discipline helpers)
import distill  # noqa: E402
import form  # noqa: E402
import surprise  # noqa: E402
import provenance  # noqa: E402  (the DAG lock
                   # + merge helpers, BL-33 M-B)
import neurongrowth as ng  # noqa: E402
import penta as pt  # noqa: E402
import trio as tr  # noqa: E402
import exact as ex  # noqa: E402

TODAY = _date.today().isoformat()
ARCH = "mlp11x2"
WITNESS = ex.WITNESS_MLP11X2

DERIVATION = (
    "Composition over a proven obstruction. (0) The "
    "obstruction: every unit of the family's single-layer "
    "idiom is ReLU(subset-sum + bias), non-decreasing in each "
    "sensor, so every single-layer score is non-decreasing in "
    "each sensor — but EXACT is not: (8,8,0,0,0) is a fault "
    "and (8,8,8,0,0), the same case with one sensor raised, "
    "is not. No single-layer theta separates EXACT (the "
    "pre-registration's lemma and theorem); depth of positive "
    "composition cannot escape it either, so the construction "
    "introduces a sign change in exactly two places, each "
    "shown forced in the pre-registration. (1) COMPOSITION: "
    "layer 1 is the adopted mlp11's pair-hinge bank, its "
    "witness biases -14 x10 reused verbatim as a component "
    "(the citizen: programs/mlp11.omni at its adopted theta; "
    "formation record store/records/construction-formation-"
    "mlp11-2026-12-04.json; provenance node "
    "mlp11-construction-adoption — also a structural parent "
    "of this adoption's provenance node. mlp11's global hinge "
    "and threshold are its output stage and are not part of "
    "the composed component.) By the pair-sum fact a pair "
    "hinge fires iff both members read >= 8, paying >= 2, so "
    "a case with k hot sensors fires exactly C(k,2) hinges — "
    "the pair-count claim, verified exhaustively over all "
    "262 cases before the witness was built on it (zero "
    "violations; firing counts {0,0,1,3,6,10} for k = 0..5). "
    "EXACT is therefore exactly 'pair-count == 1'. (2) THE "
    "COUNT WIRE: the payment sum does not determine k "
    "((10,10,0,0,0) and (8,8,8,0,0) both pay P = 6, labels "
    "opposite), so layer 2 forms the count: with excess "
    "hinges q_j = ReLU(p_j - 2), p_j - q_j = min(p_j, 2) = "
    "2 on a firing pair (payments are >= 2) and 0 on a silent "
    "one, hence cnt2 = P - Q = 2*C(k,2) in {0, 2, 6, 12, 20} "
    "— verified exhaustively over all 262 cases, zero "
    "violations. (3) THE WINDOW: hat(cnt2) = ReLU(cnt2) - "
    "ReLU(cnt2 - 2) - ReLU(cnt2 - 4) takes values {0, 2, 0, "
    "-6, -14} at the attainable counts — 2 exactly at "
    "cnt2 = 2, <= 0 elsewhere (one subtracted hinge plateaus "
    "at 2; the second, at -4, pulls the plateau down). "
    "Threshold t = -1: the score is +1 exactly when k = 2 "
    "and <= -1 for every other k (k in {0,1,3} at exactly "
    "-1; k = 4 at -7; k = 5 at -15). The knife edges are the "
    "isolated pair (8,8,0,0,0) at exactly +1 and the triple "
    "(8,8,8,0,0) at exactly -1: min signed score +1 over the "
    "262 cases (margin 310 in the tuner's capped accounting).")

BRIEF_DERIVATION = [
    "// Derivation, in brief: layer 1 is the adopted mlp11's",
    "// pair bank (biases -14, hot-pair detectors); the count",
    "// wire cnt2 = P - Q is twice the hot-pair count C(k,2)",
    "// (an excess hinge at -2 caps each payment's count",
    "// contribution at exactly 2); the window hat(cnt2) =",
    "// ReLU(cnt2) - ReLU(cnt2 - 2) - ReLU(cnt2 - 4) is 2 only",
    "// at cnt2 = 2, and threshold -1 splits exactly-2-hot",
    "// (score +1) from every other count (score <= -1).",
]

EXAMPLE_INPUTS = [(8, 8, 0, 0, 0), (10, 10, 0, 0, 0),
                  (8, 8, 8, 0, 0), (0, 0, 0, 0, 0),
                  (7, 7, 7, 7, 7)]
EXAMPLE_DESCS = {(8, 8, 0, 0, 0): "fault",
                 (10, 10, 0, 0, 0): "fault",
                 (8, 8, 8, 0, 0): "three high, healthy",
                 (0, 0, 0, 0, 0): "healthy",
                 (7, 7, 7, 7, 7): "healthy"}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def write_run_record(name, record):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    p = RUN_DIR / name
    p.write_text(json.dumps(record, indent=1) + "\n")
    return p


def _replace_span(lines, start_pred, end_pred, new_lines):
    i = next(k for k, ln in enumerate(lines) if start_pred(ln))
    j = next(k for k in range(i, len(lines)) if end_pred(lines[k]))
    return lines[:i] + new_lines + lines[j + 1:]


def seed_text():
    """The arch's SEED program text, read from the pinned
    program commit (BL-34 claim 1.8; see construct.seed_text
    for the reasoning)."""
    r = subprocess.run(
        ["git", "show",
         f"{EXACT_PROGRAM_COMMIT}:programs/{ARCH}.omni"],
        cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"seed_text: git show "
                         f"{EXACT_PROGRAM_COMMIT}:programs/"
                         f"{ARCH}.omni failed: "
                         f"{r.stderr.strip()}")
    return r.stdout


def adopted_source(theta, today, channel="construction",
                   tuner_note=None):
    text = ex.variant_text_mlp11x2(theta,
                                   base_text=seed_text())
    rec_name = f"construction-formation-{ARCH}-{today}.json"
    if channel == "construction":
        note = [
            f"// ADOPTED {today} by CONSTRUCTION — discovery "
            f"channel:",
            "// construction (store/construct_exact.py), NOT "
            "the",
            "// standing tuner. The standing v5 tuner, run "
            "under",
            "// this increment's registration on the EXACT "
            "task,",
            "// found no 0-error theta for this architecture",
            "// (see exact-run-2026-12-03/mlp11x2/"
            "summary.json).",
            "// The theta below was derived by hand (full",
            "// derivation in the formation record) and "
            "verified",
            "// at 0 errors on all 262 EXACT cases on the "
            "three",
            "// sound omnic routes; on the defective default",
            "// `run` route its outputs match the simulation "
            "with",
            "// x3 := 0 and x4 := 0 exactly (the isolated "
            "argument",
            "// defect, neuron-growth report SS1.7). "
            "Formation",
            f"// record: store/records/{rec_name}; provenance "
            f"node",
            f"// {ARCH}-construction-adoption.",
            "//",
            "// COMPOSITION: layer 1 is the adopted mlp11's",
            "// pair-hinge bank — its witness biases (-14 x10)",
            "// reused verbatim as a component (citizen:",
            "// programs/mlp11.omni; provenance node",
            "// mlp11-construction-adoption, a parent of this",
            "// program's adoption node).",
            "//",
        ] + BRIEF_DERIVATION
    else:
        note = [
            f"// ADOPTED {today} — discovery channel: "
            f"TUNER-FOUND",
            "// (standing v5, store/construct_exact.py "
            "formation",
            "// under the construction registration's "
            "verification",
            "// discipline, per the EXACT pre-registration's",
            "// candidate precedence). " + (tuner_note or ""),
            f"// record: store/records/{rec_name}; provenance "
            f"node",
            f"// {ARCH}-construction-adoption.",
            "//",
        ] + BRIEF_DERIVATION
    lines = text.splitlines()
    lines = _replace_span(
        lines,
        lambda ln: "The literals below are the UNTUNED" in ln,
        lambda ln: ln.rstrip().endswith("mlp.omni's did."),
        note)

    ex_lines = [f"// Examples at the adopted theta (omnic run "
                f"{ARCH}.omni <x0..x4>):"]
    for x in EXAMPLE_INPUTS:
        y, s = ex.sim_mlp11x2(x, theta)
        packed = (y + 1) * 200 + (max(-50, min(50, s)) + 50)
        desc = EXAMPLE_DESCS[x]
        word = "fault" if y == 1 else "healthy"
        assert word in desc, (x, y, desc)
        args = ", ".join(str(v) for v in x)
        ex_lines.append(f"//   main({args}) -> {packed}  "
                        f"({desc}, score {s})")
    i = next(k for k, ln in enumerate(lines)
             if ln.startswith("// Examples at the reference"))
    j = next(k for k in range(i, len(lines))
             if lines[k].startswith("// =="))
    lines = lines[:i] + ex_lines + lines[j:]
    text = "\n".join(lines) + "\n"
    if "UNTUNED reference theta" in text:
        raise ValueError("adopted_source: UNTUNED paragraph "
                         "survived")
    return text


def form_arch(root, theta, decision, today,
              channel="construction"):
    """form.py's discipline for the EXACT candidate against
    the tree at `root`. Mirrors construct_trio.form_arch leg
    for leg, with the EXACT golden set and route basis, and
    the composition recorded in the candidate and in the
    provenance append."""
    root = Path(root)
    store_dir = root / "store"
    prog_path = root / "programs" / f"{ARCH}.omni"
    rec_name = f"construction-formation-{ARCH}-{today}.json"
    rec_file = store_dir / "records" / rec_name
    omnic = distill.Omnic()
    source_text = adopted_source(theta, today, channel=channel)

    record = {"tool": "store/construct_exact.py", "date": today,
              "kind": "construction-adoption-formation",
              "discovery_channel": channel,
              "registration_basis": "(a) derivation recorded; "
                                    "(b) 0 errors on EXACT on "
                                    "the three sound routes, "
                                    "defective route == "
                                    "sim(x3:=0, x4:=0); "
                                    "(c) formation discipline",
              "candidate": {"arch": ARCH, "theta": list(theta),
                            "program_file":
                                f"programs/{ARCH}.omni",
                            "sha256": sha256(
                                source_text.encode()),
                            "source": source_text},
              "composition": COMPOSED_CITIZEN,
              "derivation": DERIVATION,
              "derivation_receipts": ex.sim_receipts_e(
                  ex.sim_mlp11x2, theta),
              "surprise_gate_record": {
                  "role": "recorded, per the registration: the "
                          "surprise score and the construction "
                          "provenance are the gate's "
                          "contribution on this channel; the "
                          "adoption basis is the construction "
                          "registration, not the gate's "
                          "FORM/NO-FORM decision",
                  "decision_record": decision}}

    ok, msg = surprise._provenance_verify(store_dir)
    record["precondition_provenance"] = {"pass": ok,
                                         "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not " \
                            "verify"
        return record, 2

    mem_before = surprise.fingerprint(store_dir / "memories")
    links_before = sha256((store_dir / "links.txt").read_bytes())

    with tempfile.TemporaryDirectory(
            prefix="exact-cand-") as td:
        cand = Path(td) / f"{ARCH}.omni"
        cand.write_text(source_text)

        comp = omnic.compile(cand, Path(td) / f"{ARCH}.bc")
        record["leg_compile"] = {
            **comp,
            "note": "exit 0 required; bc_words recorded, not "
                    "compared to form.FAMILY_WORDS (62) — that "
                    "constant is the pack_mem family's, and "
                    "this candidate is not a family member"}
        if comp["exit"] != 0:
            record["verdict"] = "REJECT (compile)"
            return record, 1

        rep = ex.verify_routes_exact(cand, theta)
        record["leg_goldens"] = {
            "golden_set": "EXACT, 262 cases (the program-"
                          "memory analogue of form.py's "
                          "packed golden)",
            "routes": rep, "pass": ex.routes_pass_exact(rep)}
        if not ex.routes_pass_exact(rep):
            record["verdict"] = "REJECT (goldens): route " \
                                "verification failed"
            return record, 1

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
    with tempfile.TemporaryDirectory(
            prefix="exact-written-") as td:
        comp2 = omnic.compile(prog_path,
                              Path(td) / f"{ARCH}.bc")
        rep2 = ex.verify_routes_exact(prog_path, theta)
    record["leg_written_file"] = {
        "compile": comp2, "routes": rep2,
        "pass": comp2["exit"] == 0 and ex.routes_pass_exact(rep2)}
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
    pre_id = f"{ARCH}-pre-construction"
    form_id = f"construction-formation-{ARCH}"
    adopt_id = f"{ARCH}-construction-adoption"
    citizen_id = COMPOSED_CITIZEN["provenance_node"]
    if any(a["id"] in (pre_id, form_id, adopt_id)
           for a in dag["artifacts"]):
        rollback()
        record["verdict"] = "ABORT: provenance node id already " \
                            "present (rolled back)"
        return record, 2
    if not any(a["id"] == citizen_id for a in dag["artifacts"]):
        rollback()
        record["verdict"] = "ABORT: composed citizen's " \
                            "provenance node absent (rolled " \
                            "back)"
        return record, 2
    new_nodes.append({
        "artifact": {"git_blob":
                     f"{EXACT_PROGRAM_COMMIT}:"
                     f"programs/{ARCH}.omni"},
        "id": pre_id, "kind": "program", "parents": [],
        "produced_by": {"date": "2026-12-03",
                        "run": "exact",
                        "tool": "mode63/exact.py"},
        "sha256": sha256(prog_before)})
    new_nodes.append({
        "artifact": {"file": f"store/records/{rec_name}"},
        "id": form_id, "kind": "formation-record",
        "parents": [pre_id],
        "produced_by": {"date": today, "run": "exact",
                        "tool": "store/construct_exact.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": "ADOPTED",
                    "discovery_channel": channel,
                    "theta": list(theta),
                    "composes": citizen_id,
                    "surprise_score":
                        decision["score"]["score"],
                    "surprise_trit":
                        decision["affect"]["projection"]
                        ["trit"]}})
    new_nodes.append({
        "artifact": {"file": f"programs/{ARCH}.omni"},
        "id": adopt_id, "kind": "construction-adoption",
        "parents": [form_id, pre_id, citizen_id],
        "produced_by": {"date": today, "run": "exact",
                        "tool": "store/construct_exact.py"},
        "sha256": sha256(prog_path.read_bytes()),
        "verdict": {"reading": "ADOPTED",
                    "discovery_channel": channel,
                    "composes": citizen_id}})
    # own_ids is the append's RETURN VALUE (BL-34 F-4), as
    # in construct.py: rollback removes only ids this call
    # proves it appended, and a foreign node that took one
    # of the three ids first aborts the formation.
    own_ids = provenance.append_artifacts(store_dir,
                                          new_nodes)
    if set(own_ids) != {pre_id, form_id, adopt_id}:
        rollback()
        record["verdict"] = "ABORT: a construction node id " \
                            "was appended by another writer " \
                            "first (rolled back)"
        return record, 2

    ok, msg = surprise._provenance_verify(store_dir)
    record["leg_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        rollback()
        record["verdict"] = "REJECT (provenance): rolled back"
        return record, 1
    return record, 0


def scratch_form(theta, decision, today,
                 channel="construction"):
    with tempfile.TemporaryDirectory(prefix="exact-scratch-",
                                     dir=REPO) as td:
        root = Path(td)
        surprise.copy_store(root)
        for a in ("mlp5", "mlp7", "mlp2l", "mlp11", "mlp11t",
                  "mlp11x2"):
            dst = root / "programs" / f"{a}.omni"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((REPO / "programs" / f"{a}.omni")
                            .read_bytes())
        return form_arch(root, theta, decision, today,
                         channel=channel)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def cmd_verify():
    theta = WITNESS
    text = ex.variant_text_mlp11x2(theta,
                                   base_text=seed_text())
    with tempfile.TemporaryDirectory(
            prefix="exact-witness-") as td:
        cand = Path(td) / f"{ARCH}.omni"
        cand.write_text(text)
        rep = ex.verify_routes_exact(cand, theta)
    rec = {"arch": ARCH, "theta": list(theta), "date": TODAY,
           "kind": "witness route verification (fresh, EXACT "
                   "increment)",
           "sim_receipts": ex.sim_receipts_e(ex.sim_mlp11x2,
                                             theta),
           "routes": rep, "pass": ex.routes_pass_exact(rep)}
    p = write_run_record("witness-reverify-mlp11x2.json", rec)
    print(f"mlp11x2 witness route verify: pass={rec['pass']} "
          f"sim errors={rec['sim_receipts']['errors']} -> {p}")
    return 0 if rec["pass"] else 1


def cmd_form():
    theta = WITNESS
    channel = "construction"
    model = surprise.family_model(STORE_DIR)
    source_text = adopted_source(theta, TODAY, channel=channel)
    decision = surprise.decide(
        model, source_text,
        {"key": ARCH,
         "name": f"{ARCH} EXACT witness (construction)",
         "value": None}, distill.Omnic())
    print(f"mlp11x2: surprise score "
          f"{decision['score']['score']}, projection trit "
          f"{decision['affect']['projection']['trit']}, gate "
          f"decision {decision['decision']} (recorded; the "
          f"adoption basis is the construction registration)")

    srec, src = scratch_form(theta, decision, TODAY,
                             channel=channel)
    sp = write_run_record(
        "formation-scratch-mlp11x2.json",
        {k: v for k, v in srec.items() if k != "candidate"} |
        {"candidate_sha256":
         srec.get("candidate", {}).get("sha256")})
    print(f"mlp11x2 scratch formation: {srec['verdict']} -> {sp}")
    if src != 0 or srec["verdict"] != "ADOPTED":
        print("mlp11x2: scratch discipline did not pass "
              "cleanly; real store NOT touched")
        return 1
    rec, rc = form_arch(REPO, theta, decision, TODAY,
                        channel=channel)
    rp = write_run_record(
        "formation-real-mlp11x2.json",
        {k: v for k, v in rec.items() if k != "candidate"} |
        {"candidate_sha256":
         rec.get("candidate", {}).get("sha256")})
    print(f"mlp11x2 real formation: {rec['verdict']} -> {rp}")
    return rc


def cmd_nonregression():
    base = json.loads((RUN_DIR / "baseline.json").read_text())
    from tuner import DATASET
    text = (REPO / "programs" / "mlp.omni").read_text()
    rep3 = ng.verify_program(text, DATASET, ng.sim_control,
                             (-12, -14, -14, -3))
    quad = {}
    for a, th in (("mlp7", construct.WITNESSES["mlp7"]),
                  ("mlp2l", construct.WITNESSES["mlp2l"])):
        rep = construct.verify_routes(
            REPO / "programs" / f"{a}.omni", a, th)
        quad[a] = {"routes": {
            r: {"cases": v["cases"],
                "mismatches": len(v["mismatches"])}
            for r, v in rep.items()},
            "pass": construct.routes_pass(rep)}
    rep11 = pt.verify_routes5(REPO / "programs" / "mlp11.omni",
                              pt.WITNESS_MLP11)
    penta11 = {"routes": {
        r: {"cases": v["cases"],
            "mismatches": len(v["mismatches"])}
        for r, v in rep11.items()},
        "pass": pt.routes_pass5(rep11)}
    rep11t = tr.verify_routes_trio(
        REPO / "programs" / "mlp11t.omni", tr.WITNESS_MLP11T)
    trio11t = {"routes": {
        r: {"cases": v["cases"],
            "mismatches": len(v["mismatches"])}
        for r, v in rep11t.items()},
        "pass": tr.routes_pass_trio(rep11t)}
    now = surprise.fingerprint(STORE_DIR)
    changed = sorted(
        k for k in set(base["store_fingerprint"]) | set(now)
        if base["store_fingerprint"].get(k) != now.get(k))
    sanctioned = {"provenance.json",
                  f"records/construction-formation-{ARCH}-"
                  f"{TODAY}.json",
                  "construct_exact.py"}
    rec = {
        "date": TODAY,
        "mlp3_routes": {r: {"cases": v["cases"],
                            "mismatches":
                                len(v["mismatches"])}
                        for r, v in rep3.items()},
        "mlp3_pass": all(len(v["mismatches"]) == 0
                         for v in rep3.values()),
        "quad_adopted_reverify": quad,
        "quad_adopted_pass": all(v["pass"]
                                 for v in quad.values()),
        "penta_mlp11_reverify": penta11,
        "penta_mlp11_pass": penta11["pass"],
        "trio_mlp11t_reverify": trio11t,
        "trio_mlp11t_pass": trio11t["pass"],
        "quad_control_lower_bound": ng.control_lower_bound(),
        "tuner_md5": construct._md5(REPO / "mode63"
                                     / "tuner.py"),
        "population_md5": construct._md5(REPO / "mode63"
                                          / "population.py"),
        "tuner_files_unchanged":
            construct._md5(REPO / "mode63" / "tuner.py")
            == base["tuner_md5"]
            and construct._md5(REPO / "mode63"
                               / "population.py")
            == base["population_md5"],
        "store_changed_files": changed,
        "store_changes_sanctioned": set(changed) <= sanctioned}
    p = write_run_record("nonregression.json", rec)
    ok = (rec["mlp3_pass"] and rec["quad_adopted_pass"]
          and rec["penta_mlp11_pass"] and rec["trio_mlp11t_pass"]
          and rec["tuner_files_unchanged"]
          and rec["store_changes_sanctioned"]
          and rec["quad_control_lower_bound"][0] == 12)
    print(f"nonregression: mlp3={rec['mlp3_pass']}, "
          f"quad adopted={rec['quad_adopted_pass']}, "
          f"penta mlp11={rec['penta_mlp11_pass']}, "
          f"trio mlp11t={rec['trio_mlp11t_pass']}, tuner "
          f"unchanged={rec['tuner_files_unchanged']}, store "
          f"sanctioned={rec['store_changes_sanctioned']} -> {p}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "form",
                                    "nonregression"])
    args = ap.parse_args()
    if args.cmd == "verify":
        return cmd_verify()
    if args.cmd == "form":
        return cmd_form()
    if args.cmd == "nonregression":
        return cmd_nonregression()
    return 2


if __name__ == "__main__":
    sys.exit(main())
