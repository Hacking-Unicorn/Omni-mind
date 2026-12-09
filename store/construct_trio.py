#!/usr/bin/env python3
"""Construction-channel adoption for TRIO — Omni Mind (2026-12-03).

The TRIO increment (mode63/trio.py) is the first test of a rule
that is not pair-shaped: PENTA's 262 cases relabeled "fault iff
at least three sensors read >= 8". Its adoption gate is the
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

Instantiated for TRIO (the substitutions are the ones the
pre-registration names on its face): the case set is TRIO's
262; the defective route must match sim(x3:=0, x4:=0) — the
default `run` route zeroes every argument past the third, and
the program's main takes five arguments; the golden set is TRIO
itself; the compile leg records bc_words without comparing it
to form.FAMILY_WORDS. Candidate precedence, per the
pre-registration: the constructed mlp11t witness first; a
tuner-found 0-error theta would enter under the same
verification with its channel labeled tuner-found only if
construction failed. (By the pre-registration's proven floor,
no tuner-found candidate can exist for the control topology.)

The formation discipline is form.py's, via the same mapping
construct_penta.py used: precondition DAG verify; compile;
goldens; write (canonical program file + formation record);
written-file re-verify; regression (golden_walk, store memories
fingerprint unchanged); provenance append + verify, with
rollback on any post-write failure. Scratch store first; only
a clean scratch pass proceeds to this copy's real store.

Usage:
  python3 construct_trio.py verify   # fresh witness route check
  python3 construct_trio.py form     # scratch, then real
  python3 construct_trio.py nonregression

Records land in trio-run-2026-12-03/ (repo root).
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
RUN_DIR = REPO / "trio-run-2026-12-03"
# The commit that introduced programs/mlp11t.omni at its
# reference theta (the pre-construction artifact's git blob).
TRIO_PROGRAM_COMMIT = "7b51ea043ab8ecaa5afe18079f6f32debaa622a0"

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

TODAY = _date.today().isoformat()
ARCH = "mlp11t"
WITNESS = tr.WITNESS_MLP11T

DERIVATION = (
    "Triple-hinge coverage, the pair-hinge derivation one arity "
    "up. (1) A triple hinge at bias -22 pays ReLU(xi + xj + xk "
    "- 22), positive iff the triple sum reaches 23. Over the "
    "case grammar (PENTA's 262 cases, relabeled) a triple sum "
    "reaches 23 exactly when all three members read >= 8 — "
    "verified exhaustively over all 262 cases x 10 triples, "
    "zero violations: the minimum all-hot triple sum is 24 "
    "(8+8+8) and the maximum non-hot triple sum is 21 (7+7+7), "
    "so -22 = -(24 - 2) prices each hinge to pay >= 2 on a "
    "genuine hot triple and exactly 0 on every other triple — "
    "the pair idiom's -14 = -(16 - 2) one arity up. Any fault "
    "input (>= 3 sensors >= 8) contains a hot triple, so triple "
    "evidence >= 2; any non-fault input (<= 2 hot) contains "
    "none, so triple evidence is exactly 0. (2) The global "
    "hinge at bias -35 pays ReLU(total - 35). The strongest "
    "negative input, (7,7,7,7,7), totals exactly 35 — the "
    "maximum over all negative cases — so the global hinge "
    "pays 0 on every negative and is pure bonus on faults (the "
    "arithmetic is PENTA's, unchanged: the all-sevens diagonal "
    "is the worst negative under both rules). (3) Threshold "
    "t = -1: the weakest positive — exactly three sensors at "
    "8, total 24 — collects one firing triple paying 24 - 22 "
    "= 2 and no global payment, scoring exactly +1 > 0; every "
    "negative scores exactly 0 + 0 - 1 = -1 < 0. The knife "
    "edges are (8,8,8,0,0) at exactly +1 and (7,7,7,7,7) at "
    "exactly -1: the construction is tight, with min signed "
    "score +1 over the 262 cases (margin 330 in the tuner's "
    "capped accounting).")

BRIEF_DERIVATION = [
    "// Derivation, in brief: triple bias -22 makes each triple",
    "// hinge a hot-triple detector (a triple sum reaches 23",
    "// exactly when all three sensors read >= 8); global bias",
    "// -35 keeps the strongest negative, (7,7,7,7,7), at exactly",
    "// zero global evidence; threshold -1 then splits the",
    "// weakest positive (score +1) from every negative (-1).",
]

EXAMPLE_INPUTS = [(9, 9, 9, 9, 9), (0, 0, 0, 0, 0),
                  (10, 0, 0, 0, 0), (5, 5, 5, 5, 5),
                  (8, 8, 8, 8, 8)]
EXAMPLE_DESCS = {(9, 9, 9, 9, 9): "fault",
                 (0, 0, 0, 0, 0): "healthy",
                 (10, 0, 0, 0, 0): "one high, healthy",
                 (5, 5, 5, 5, 5): "middling, healthy",
                 (8, 8, 8, 8, 8): "fault"}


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
         f"{TRIO_PROGRAM_COMMIT}:programs/{ARCH}.omni"],
        cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"seed_text: git show "
                         f"{TRIO_PROGRAM_COMMIT}:programs/"
                         f"{ARCH}.omni failed: "
                         f"{r.stderr.strip()}")
    return r.stdout


def adopted_source(theta, today, channel="construction",
                   tuner_note=None):
    text = tr.variant_text_mlp11t(theta,
                                  base_text=seed_text())
    rec_name = f"construction-formation-{ARCH}-{today}.json"
    if channel == "construction":
        note = [
            f"// ADOPTED {today} by CONSTRUCTION — discovery "
            f"channel:",
            "// construction (store/construct_trio.py), NOT the",
            "// standing tuner. The standing v5 tuner, run under",
            "// this increment's registration on the TRIO task,",
            "// found no 0-error theta for this architecture",
            "// (see trio-run-2026-12-03/mlp11t/summary.json).",
            "// The theta below was derived by hand (full",
            "// derivation in the formation record) and verified",
            "// at 0 errors on all 262 TRIO cases on the three",
            "// sound omnic routes; on the defective default",
            "// `run` route its outputs match the simulation with",
            "// x3 := 0 and x4 := 0 exactly (the isolated argument",
            "// defect, neuron-growth report SS1.7). Formation",
            f"// record: store/records/{rec_name}; provenance node",
            f"// {ARCH}-construction-adoption.",
            "//",
        ] + BRIEF_DERIVATION
    else:
        note = [
            f"// ADOPTED {today} — discovery channel: TUNER-FOUND",
            "// (standing v5, store/construct_trio.py formation",
            "// under the construction registration's verification",
            "// discipline, per the TRIO pre-registration's",
            "// candidate precedence). " + (tuner_note or ""),
            f"// record: store/records/{rec_name}; provenance node",
            f"// {ARCH}-construction-adoption.",
            "//",
        ] + BRIEF_DERIVATION
    lines = text.splitlines()
    lines = _replace_span(
        lines,
        lambda ln: "The literals below are the UNTUNED" in ln,
        lambda ln: ln.rstrip().endswith("mlp.omni's did."),
        note)

    ex = [f"// Examples at the adopted theta (omnic run "
          f"{ARCH}.omni <x0..x4>):"]
    for x in EXAMPLE_INPUTS:
        y, s = tr.sim_mlp11t(x, theta)
        packed = (y + 1) * 200 + (max(-50, min(50, s)) + 50)
        desc = EXAMPLE_DESCS[x]
        word = "fault" if y == 1 else "healthy"
        assert word in desc, (x, y, desc)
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
        raise ValueError("adopted_source: UNTUNED paragraph "
                         "survived")
    return text


def form_arch(root, theta, decision, today, channel="construction"):
    """form.py's discipline for the TRIO candidate against the
    tree at `root`. Mirrors construct_penta.form_arch leg for
    leg, with the TRIO golden set and route basis."""
    root = Path(root)
    store_dir = root / "store"
    prog_path = root / "programs" / f"{ARCH}.omni"
    rec_name = f"construction-formation-{ARCH}-{today}.json"
    rec_file = store_dir / "records" / rec_name
    omnic = distill.Omnic()
    source_text = adopted_source(theta, today, channel=channel)

    record = {"tool": "store/construct_trio.py", "date": today,
              "kind": "construction-adoption-formation",
              "discovery_channel": channel,
              "registration_basis": "(a) derivation recorded; "
                                    "(b) 0 errors on TRIO on "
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
              "derivation": DERIVATION,
              "derivation_receipts": tr.sim_receipts_t(
                  tr.sim_mlp11t, theta),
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
            prefix="trio-cand-") as td:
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

        rep = tr.verify_routes_trio(cand, theta)
        record["leg_goldens"] = {
            "golden_set": "TRIO, 262 cases (the program-"
                          "memory analogue of form.py's "
                          "packed golden)",
            "routes": rep, "pass": tr.routes_pass_trio(rep)}
        if not tr.routes_pass_trio(rep):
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
            prefix="trio-written-") as td:
        comp2 = omnic.compile(prog_path,
                              Path(td) / f"{ARCH}.bc")
        rep2 = tr.verify_routes_trio(prog_path, theta)
    record["leg_written_file"] = {
        "compile": comp2, "routes": rep2,
        "pass": comp2["exit"] == 0 and tr.routes_pass_trio(rep2)}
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
    if any(a["id"] in (pre_id, form_id, adopt_id)
           for a in dag["artifacts"]):
        rollback()
        record["verdict"] = "ABORT: provenance node id already " \
                            "present (rolled back)"
        return record, 2
    new_nodes.append({
        "artifact": {"git_blob":
                     f"{TRIO_PROGRAM_COMMIT}:"
                     f"programs/{ARCH}.omni"},
        "id": pre_id, "kind": "program", "parents": [],
        "produced_by": {"date": "2026-12-03",
                        "run": "trio",
                        "tool": "mode63/trio.py"},
        "sha256": sha256(prog_before)})
    new_nodes.append({
        "artifact": {"file": f"store/records/{rec_name}"},
        "id": form_id, "kind": "formation-record",
        "parents": [pre_id],
        "produced_by": {"date": today, "run": "trio",
                        "tool": "store/construct_trio.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": "ADOPTED",
                    "discovery_channel": channel,
                    "theta": list(theta),
                    "surprise_score":
                        decision["score"]["score"],
                    "surprise_trit":
                        decision["affect"]["projection"]
                        ["trit"]}})
    new_nodes.append({
        "artifact": {"file": f"programs/{ARCH}.omni"},
        "id": adopt_id, "kind": "construction-adoption",
        "parents": [form_id, pre_id],
        "produced_by": {"date": today, "run": "trio",
                        "tool": "store/construct_trio.py"},
        "sha256": sha256(prog_path.read_bytes()),
        "verdict": {"reading": "ADOPTED",
                    "discovery_channel": channel}})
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


def scratch_form(theta, decision, today, channel="construction"):
    with tempfile.TemporaryDirectory(prefix="trio-scratch-",
                                     dir=REPO) as td:
        root = Path(td)
        surprise.copy_store(root)
        for a in ("mlp5", "mlp7", "mlp2l", "mlp11", "mlp11t"):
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
    text = tr.variant_text_mlp11t(theta,
                                  base_text=seed_text())
    with tempfile.TemporaryDirectory(
            prefix="trio-witness-") as td:
        cand = Path(td) / f"{ARCH}.omni"
        cand.write_text(text)
        rep = tr.verify_routes_trio(cand, theta)
    rec = {"arch": ARCH, "theta": list(theta), "date": TODAY,
           "kind": "witness route verification (fresh, TRIO "
                   "increment)",
           "sim_receipts": tr.sim_receipts_t(tr.sim_mlp11t, theta),
           "routes": rep, "pass": tr.routes_pass_trio(rep)}
    p = write_run_record("witness-reverify-mlp11t.json", rec)
    print(f"mlp11t witness route verify: pass={rec['pass']} "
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
         "name": f"{ARCH} TRIO witness (construction)",
         "value": None}, distill.Omnic())
    print(f"mlp11t: surprise score "
          f"{decision['score']['score']}, projection trit "
          f"{decision['affect']['projection']['trit']}, gate "
          f"decision {decision['decision']} (recorded; the "
          f"adoption basis is the construction registration)")

    srec, src = scratch_form(theta, decision, TODAY,
                             channel=channel)
    sp = write_run_record(
        "formation-scratch-mlp11t.json",
        {k: v for k, v in srec.items() if k != "candidate"} |
        {"candidate_sha256":
         srec.get("candidate", {}).get("sha256")})
    print(f"mlp11t scratch formation: {srec['verdict']} -> {sp}")
    if src != 0 or srec["verdict"] != "ADOPTED":
        print("mlp11t: scratch discipline did not pass cleanly; "
              "real store NOT touched")
        return 1
    rec, rc = form_arch(REPO, theta, decision, TODAY,
                        channel=channel)
    rp = write_run_record(
        "formation-real-mlp11t.json",
        {k: v for k, v in rec.items() if k != "candidate"} |
        {"candidate_sha256":
         rec.get("candidate", {}).get("sha256")})
    print(f"mlp11t real formation: {rec['verdict']} -> {rp}")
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
    now = surprise.fingerprint(STORE_DIR)
    changed = sorted(
        k for k in set(base["store_fingerprint"]) | set(now)
        if base["store_fingerprint"].get(k) != now.get(k))
    sanctioned = {"provenance.json",
                  f"records/construction-formation-{ARCH}-"
                  f"{TODAY}.json"}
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
          and rec["penta_mlp11_pass"]
          and rec["tuner_files_unchanged"]
          and rec["store_changes_sanctioned"]
          and rec["quad_control_lower_bound"][0] == 12)
    print(f"nonregression: mlp3={rec['mlp3_pass']}, "
          f"quad adopted={rec['quad_adopted_pass']}, "
          f"penta mlp11={rec['penta_mlp11_pass']}, tuner "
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
