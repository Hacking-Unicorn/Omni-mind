#!/usr/bin/env python3
"""Memory formation — the learn -> ADOPT -> store path, host-side.

Stage 3 of the 2026-12-03 additions build established that the
store had NO legitimate formation path: `mind/learn.omni` judges a
candidate and returns a verdict trit, but its header defers storing
to "once the storage intrinsics (kv_put / db_get) work via `run`" —
and they still do not (M3_CODE_9; see store/README.md). The only
formation event in the store's history was the implementer
hand-authoring mem_0 / mem_1 / mem_3 in commit c72beb1.

This writer completes the designed path host-side, following the
repo's host-side precedent (distill.py, provenance.py,
conflicts.py). FOUNDATION SS2.4's pipeline, mapped to what exists:

  1. Propose  — a candidate (value, name) is given to this writer.
  2. Verify   — the candidate program is constructed in EXACTLY the
                family's format and checked before any write:
                (a) format: anti-unifying the candidate's body
                    against mem_0's (the distill gate's own
                    machinery) yields exactly one hole, and the
                    hole substitutions are exactly the two value
                    literals; the token count is the family's 55.
                (b) compile: `omnic compile` exits 0 and the
                    compiled size is the family's 62 words. The
                    value ceiling this implies — the literal takes
                    a second word at 32768 — is declared as an
                    admissibility rule in form() (FAMILY_VALUE_MAX),
                    not left as this leg's silent side effect.
                (c) golden: `omnic run` at ctx 0 reproduces the
                    family's packed golden (value + 100) * 10 +
                    (1 + 1); at ctx 5 the result is identical
                    (ctx is folded in as + ctx * 0).
  3. Measure  — token count and compiled words, recorded (above).
  4. Judge    — the ADOPT leg is this gate itself: every leg green
                or nothing is written. (learn.omni's trit judgment
                of a bare value has no store-side evidence source;
                the store's own checks are the ones the existing
                memories pass, and those are legs (a)-(c) plus the
                regression below.)
  5. Insert   — write store/memories/mem_<n>.omni, re-verify the
                written file in place, append the provenance nodes
                (formation record + the memory, parents = the
                formation run and the family's existing instances),
                and run the golden_walk regression over the store.
                Any post-write failure rolls the write back.

The format is not invented: the candidate is produced by string
surgery on mem_0 (title line, body comment, value literal — the
only positions in which the family's members differ in code), and
leg (a) machine-proves the result differs from mem_0 in exactly
the value literal. Index allocation follows the mem_3 precedent:
indices continue above the highest existing index; node 2 is
never allocated (its absence is the golden set's unknown node —
mem_3's header and run_store.sh both depend on it). New memories
are deliberately NOT linked (no links.txt edges), like mem_3, so
the golden_walk cases are unaffected; they live only in the
store, not in mind/, also like mem_3.

The formation date is provenance, and it is IN the formed bytes:
construct() stamps "Formed <date>" and the dated formation-record
path into the candidate, and the candidate's sha256 covers exactly
those bytes. form() therefore takes the date as an explicit,
injectable input (the formation_date parameter / --date flag):
the production default is the real current date, behavior
unchanged when the input is not supplied; a caller replaying a
recorded formation (the surprise gate's reproduction leg) supplies
the date the original formation record records, so the
reproduction claim is "same inputs + same recorded context ->
same bytes" — the date stays load-bearing in the hash, never
normalized away, and never dropped from the formed file.

Usage:
  python3 form.py form --value V --name NAME [--dry-run]
                       [--date YYYY-MM-DD] [--important]

Environment: OMNIC / OMNI_DIR, same convention as distill.py.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
MEM_DIR = STORE_DIR / "memories"
REPO = STORE_DIR.parent
RECORDS_DIR = STORE_DIR / "records"

sys.path.insert(0, str(STORE_DIR))
import distill  # the gate's lexer / parser / anti-unifier / omnic route
import importance  # the never-forget marker (BL-27 F-2)
import provenance  # the DAG lock + merge helpers (BL-33 M-B)

FAMILY_TOKENS = 55   # every existing member, per the distill snapshot
FAMILY_WORDS = 62    # every existing member's compiled .omni_bc words
# The largest formable value. The value literal is the family's
# only width-variable position, and the compiler gives it a second
# word at 2**15: a candidate with value >= 32768 compiles to 63
# words and breaks the family's 62-word shape (probed at the
# boundary: 32767 -> 62 words, all legs pass; 32768 -> 63 words).
# Declared here as an admissibility ceiling — attack wave 1, F15:
# it was previously an undeclared side effect of the compile
# leg's word check, refusing admissible-looking inputs under a
# misleading verdict. A width-aware leg was considered and
# rejected: it would bake the external compiler's literal
# encoding into this gate as an inferred formula, while the
# 62-word shape is the family's own declared invariant.
FAMILY_VALUE_MAX = 32767
GOLDEN_WALK = [("0", "10", 99), ("1", "10", 99), ("0", "0", 42),
               ("0", "1", 99), ("2", "10", 0), ("3", "0", 7)]


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def packed_golden(value):
    return (value + 100) * 10 + (1 + 1)


def family():
    """Existing members: {index: {id, value, text, tokens}}."""
    out = {}
    for f in sorted(MEM_DIR.glob("mem_*.omni")):
        idx = int(f.stem.split("_")[1])
        text = f.read_text()
        prog = distill.parse_program(text)
        body = prog["fns"][0]["body"]
        # The value literal: in (V + 100) * 10 + ..., the subtree
        # ("bin","+",("num",V),("num",100)) sits at body[2][2][2].
        inner = body[2][2][2]
        assert inner[0] == "bin" and inner[1] == "+" \
            and inner[2][0] == "num" and inner[3] == ("num", 100), \
            f"{f}: body shape is not the pack_mem family shape"
        val = inner[2][1]
        out[idx] = {"id": f.stem, "file": f, "text": text,
                    "value": val, "tokens": len(distill.tokenize(text))}
    return out


def next_index(fam):
    return max(fam) + 1


def construct(n, name, value, fam, today):
    """Build the candidate source from mem_0 by surgery on exactly
    the positions that vary within the family."""
    src = fam[0]["text"]
    code_at = src.index("#[strict]")
    header, code = src[:code_at], src[code_at:]

    # Title line: substitute id (twice) and the quoted name.
    # The replacement goes through a callable, so the new title is
    # literal text: as a replacement STRING, re.subn would interpret
    # backslash escapes in the name (\1 -> a group reference, which
    # crashes; \g<0> -> the whole match, which silently corrupts
    # the provenance-bearing header — attack wave 1, F7).
    title = re.compile(r'^// MEM_0 — Omni-Mind store memory 0 '
                       r'\(".*"\) \(Phase 1 prototype\)$', re.M)
    new_title = (f'// MEM_{n} — Omni-Mind store memory {n} '
                 f'("{name}") (Phase 1 prototype)')
    header, cnt = title.subn(lambda _m: new_title, header)
    if cnt != 1:
        raise ValueError("construct: title line not found in mem_0")

    # Formation note, inserted before the header's closing rule —
    # mem_3's precedent: a member's header documents its own
    # circumstance. The shared family documentation stays verbatim.
    note = (
        "//\n"
        f"// Formed {today} by store/form.py — the learn -> ADOPT ->\n"
        "// store formation path completed host-side (the storage\n"
        "// intrinsics kv_put / db_get still do not work via `run`).\n"
        "// Verified before write (format, compile, golden run) and\n"
        "// over the store after write (golden_walk regression);\n"
        f"// recorded in store/records/formation-mem_{n}-{today}.json\n"
        "// and in store/provenance.json. Deliberately NOT linked\n"
        "// into the graph (no edges in links.txt), like mem_3, so\n"
        "// the v0.1 golden_walk cases are unaffected.\n")
    lines = header.splitlines(keepends=True)
    sep = max(i for i, ln in enumerate(lines)
              if ln.startswith("// =="))
    header = "".join(lines[:sep]) + note + "".join(lines[sep:])

    # Code: the body comment and the value literal are the only
    # varying positions (machine-proven by the format leg below).
    code = code.replace('// Memory 0 ("greeting"): value 42,',
                        f'// Memory {n} ("{name}"): value {value},')
    code = code.replace("return (42 + 100) * 10",
                        f"return ({value} + 100) * 10")
    return header + code


def format_leg(candidate_text, fam):
    """Anti-unify the candidate body against mem_0's: exactly one
    hole, whose substitutions are the two value literals; token
    count is the family's."""
    cand = distill.parse_program(candidate_text)
    ref = distill.parse_program(fam[0]["text"])
    cf, rf = cand["fns"][0], ref["fns"][0]
    if cf["attrs"] != rf["attrs"] or cf["params"] != rf["params"] \
            or cf["ret"] != rf["ret"] or cf["name"] != rf["name"]:
        return {"pass": False, "why": "signature/attrs differ from mem_0"}
    state = {"holes": {}}
    distill.anti_unify(cf["body"], rf["body"], state)
    holes = state["holes"]
    if len(holes) != 1:
        return {"pass": False,
                "why": f"body differs from mem_0 in {len(holes)} "
                       f"positions, not 1"}
    (a, b), = holes.keys()
    if a[0] != "num" or b[0] != "num":
        return {"pass": False, "why": "the differing subtree is not "
                                      "a numeric literal"}
    toks = len(distill.tokenize(candidate_text))
    return {"pass": toks == FAMILY_TOKENS,
            "candidate_value": a[1], "reference_value": b[1],
            "tokens": toks,
            "why": None if toks == FAMILY_TOKENS else
                   f"token count {toks} != family {FAMILY_TOKENS}"}


def run_golden_walk(omnic, store_dir):
    env = dict(os.environ, OMNIC=omnic.bin, OMNI_DIR=omnic.dir)
    cases = []
    for start, fuel, want in GOLDEN_WALK:
        r = subprocess.run(["bash", str(store_dir / "run_store.sh"),
                            start, fuel],
                           capture_output=True, text=True, env=env)
        got = int(r.stdout.strip()) if r.stdout.strip().lstrip("-") \
            .isdigit() else None
        cases.append({"start": start, "fuel": fuel, "expected": want,
                      "got": got, "pass": got == want})
    return {"cases": cases, "all_pass": all(c["pass"] for c in cases)}


def activate(omnic, store_dir, node, fuel="0"):
    env = dict(os.environ, OMNIC=omnic.bin, OMNI_DIR=omnic.dir)
    r = subprocess.run(["bash", str(store_dir / "run_store.sh"),
                        str(node), fuel],
                       capture_output=True, text=True, env=env)
    out = r.stdout.strip()
    return int(out) if out.lstrip("-").isdigit() else None


def provenance_verify():
    r = subprocess.run([sys.executable,
                        str(STORE_DIR / "provenance.py"), "verify"],
                       capture_output=True, text=True)
    return r.returncode == 0, r.stdout.strip().splitlines()[-1] \
        if r.stdout.strip() else r.stderr.strip()


def form(value, name, dry_run=False, formation_date=None,
         important=False):
    # The formation date is an explicit input (see module
    # docstring): None means the production default — the real
    # current date; a supplied value is the recorded context a
    # reproduction replays, validated as an ISO calendar date so
    # nothing unparseable is ever stamped into provenance.
    if formation_date is None:
        today = _date.today().isoformat()
    else:
        try:
            today = _date.fromisoformat(formation_date).isoformat()
        except ValueError:
            print(json.dumps(
                {"tool": "store/form.py",
                 "kind": "memory-formation",
                 "verdict": f"ABORT: formation_date "
                            f"{formation_date!r} is not an ISO "
                            f"calendar date"}, indent=1))
            return 2
    omnic = distill.Omnic()
    fam = family()
    record = {"tool": "store/form.py", "date": today,
              "kind": "memory-formation",
              "designed_path": "learn -> ADOPT -> store, completed "
                               "host-side (kv_put/db_get do not work "
                               "via run: M3_CODE_9)"}

    # Preconditions: the DAG verifies; the value is formable.
    ok, msg = provenance_verify()
    record["precondition_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not verify"
        print(json.dumps(record, indent=1))
        return 2
    if value <= 0:
        record["verdict"] = "ABORT: value must be positive (0 is " \
                            "the unknown answer; negatives break " \
                            "the runner's unpack)"
        print(json.dumps(record, indent=1))
        return 2
    if value in {m["value"] for m in fam.values()}:
        record["verdict"] = "ABORT: value already in the family"
        print(json.dumps(record, indent=1))
        return 2
    if value > FAMILY_VALUE_MAX:
        record["verdict"] = f"ABORT: value {value} exceeds the " \
                            f"family ceiling {FAMILY_VALUE_MAX} " \
                            f"(its literal takes a second compiled " \
                            f"word; the family compiles to " \
                            f"{FAMILY_WORDS} words)"
        print(json.dumps(record, indent=1))
        return 2
    # The name is stamped into the candidate's quoted title and
    # body comment: it must be a plain display name — no quote, no
    # newline, and no backslash (the substitution-escape character;
    # construct() now substitutes literally as well, so the grammar
    # and the mechanism agree — attack wave 1, F7).
    if not name or '"' in name or "\n" in name or "\\" in name:
        record["verdict"] = "ABORT: bad name"
        print(json.dumps(record, indent=1))
        return 2

    n = next_index(fam)
    mem_id = f"mem_{n}"
    record["candidate"] = {"id": mem_id, "value": value, "name": name,
                           "index_basis": "max existing index + 1 "
                                          "(mem_3 precedent; node 2 "
                                          "stays unknown)"}
    text = construct(n, name, value, fam, today)
    record["candidate"]["sha256"] = sha256(text.encode())
    record["candidate"]["source"] = text
    # Never-forget (BL-27 F-2): explicit marking at formation
    # time. The marker rides the formation record and lands on
    # the memory's provenance node in the same transaction as
    # the formation itself (below), so the memory is protected
    # from the moment it exists.
    marker = importance.explicit_marker(today, at_formation=True) \
        if important else None
    if marker is not None:
        record["important"] = marker

    # -- Pre-write legs (scratch) ------------------------------------
    scratch = Path(f"/tmp/form-{os.getpid()}")
    scratch.mkdir(parents=True, exist_ok=True)
    cand_file = scratch / f"{mem_id}.omni"
    cand_file.write_text(text)

    leg = format_leg(text, fam)
    record["leg_format"] = leg
    if not leg["pass"] or leg["candidate_value"] != value:
        record["verdict"] = f"REJECT (format): {leg.get('why')}"
        print(json.dumps(record, indent=1))
        return 1

    comp = omnic.compile(cand_file, scratch / f"{mem_id}.omni_bc")
    record["leg_compile"] = comp
    if comp["exit"] != 0 or comp["bc_words"] != FAMILY_WORDS:
        record["verdict"] = "REJECT (compile): exit/words mismatch"
        print(json.dumps(record, indent=1))
        return 1

    golden = packed_golden(value)
    runs = {ctx: omnic.run(cand_file, ctx) for ctx in (0, 5)}
    record["leg_golden"] = {"expected_packed": golden, "runs":
                            {str(k): v for k, v in runs.items()}}
    if any(r["value"] != golden or r["exit"] != 0
           for r in runs.values()):
        record["verdict"] = "REJECT (golden): run does not " \
                            "reproduce the packed golden"
        print(json.dumps(record, indent=1))
        return 1

    if dry_run:
        record["verdict"] = "DRY-RUN: all pre-write legs pass; " \
                            "nothing written"
        print(json.dumps(record, indent=1))
        return 0

    # -- Write + post-write legs, with rollback -----------------------
    target = MEM_DIR / f"{mem_id}.omni"
    if target.exists():
        record["verdict"] = "ABORT: target file already exists"
        print(json.dumps(record, indent=1))
        return 2
    rec_file = RECORDS_DIR / f"formation-{mem_id}-{today}.json"
    own_ids = []

    def rollback():
        if target.exists():
            target.unlink()
        # Surgical DAG rollback (BL-33 M-B): remove only the
        # nodes this transaction appended — never restore
        # snapshot bytes, which would erase anything appended
        # since (an importance marking is Grok's example).
        provenance.remove_artifacts(STORE_DIR, own_ids)
        if rec_file.exists():
            rec_file.unlink()

    # Rung 4 (BL-35 F-A2 Tier C): the formed memory file is
    # created through provenance.verified_create_bytes —
    # under the store lock, any entry already at the target
    # path (a planted symlink included, even a dangling
    # one) refuses the create rather than being followed,
    # and the written bytes are re-hashed. The exists()
    # pre-check above stays as the early, friendly abort;
    # this is the atomic enforcement.
    try:
        provenance.verified_create_bytes(
            STORE_DIR, target, text.encode())
    except provenance.WriteConflict as e:
        record["verdict"] = f"ABORT: {e}"
        print(json.dumps(record, indent=1))
        return 2
    comp2 = omnic.compile(target, scratch / f"written_{mem_id}.omni_bc")
    run2 = omnic.run(target, 0)
    record["leg_written_file"] = {"compile": comp2, "run": run2}
    if comp2["exit"] != 0 or comp2["bc_words"] != FAMILY_WORDS \
            or run2["value"] != golden:
        rollback()
        record["verdict"] = "REJECT (written file): rolled back"
        print(json.dumps(record, indent=1))
        return 1

    reg = run_golden_walk(omnic, STORE_DIR)
    act = activate(omnic, STORE_DIR, n)
    record["leg_regression"] = {"golden_walk": reg,
                                "direct_activation": act}
    if not reg["all_pass"] or act != value:
        rollback()
        record["verdict"] = "REJECT (regression): rolled back"
        print(json.dumps(record, indent=1))
        return 1

    record["verdict"] = "FORMED"
    # Rung 4: the formation record lands fresh relative to
    # an anchored records/ descriptor (the Tier B shape).
    rec_fd = distill.anchor_dir(rec_file.parent)
    try:
        distill.fresh_write_text(
            rec_file, json.dumps(record, indent=1),
            dir_fd=rec_fd)
    finally:
        os.close(rec_fd)

    # Provenance: the formation record node, then the memory
    # node — appended as one locked merge (BL-33 M-B).
    parents_family = [fam[i]["id"] for i in sorted(fam)]
    new_nodes = []
    new_nodes.append({
        "artifact": {"file": f"store/records/{rec_file.name}"},
        "id": f"formation-{mem_id}",
        "kind": "formation-record",
        "parents": parents_family,
        "produced_by": {"date": today, "run": "memory-formation",
                        "tool": "store/form.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": "FORMED", "value": value,
                    "golden_packed": golden}})
    mem_node = {
        "artifact": {"file": f"store/memories/{mem_id}.omni"},
        "id": mem_id,
        "kind": "memory",
        "parents": [f"formation-{mem_id}"] + parents_family,
        "produced_by": {"date": today, "run": "memory-formation",
                        "tool": "store/form.py"},
        "sha256": sha256(target.read_bytes())}
    if marker is not None:
        mem_node["important"] = marker
    new_nodes.append(mem_node)
    # own_ids is the append's RETURN VALUE (BL-34 F-4):
    # rollback removes only ids this call proves it
    # appended — never an id another writer landed first.
    own_ids = provenance.append_artifacts(STORE_DIR, new_nodes)

    ok, msg = provenance_verify()
    record["leg_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        rollback()
        # The record file was rolled back with the write; re-emit
        # the evidence to stdout only.
        record["verdict"] = "REJECT (provenance): rolled back"
        print(json.dumps(record, indent=1))
        return 1

    print(f"form: {mem_id} FORMED (value {value}, golden {golden}); "
          f"record {rec_file}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("form")
    f.add_argument("--value", type=int, required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--dry-run", action="store_true")
    f.add_argument("--date", default=None,
                   help="formation date (ISO) to stamp, replaying "
                        "a recorded context; default: today")
    f.add_argument("--important", action="store_true",
                   help="mark the formed memory important at "
                        "formation: the never-forget marker lands "
                        "on its provenance node in the formation "
                        "transaction (store/importance.py)")
    args = ap.parse_args()
    if args.cmd == "form":
        return form(args.value, args.name, args.dry_run, args.date,
                    important=args.important)
    return 2


if __name__ == "__main__":
    sys.exit(main())
