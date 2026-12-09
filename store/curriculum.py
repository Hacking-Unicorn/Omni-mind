#!/usr/bin/env python3
"""Curriculum adoption — verified knowledge intake for the store.

Curriculum batch 1 (numerics + algebra foundations), pre-registered
in store/curriculum/REGISTRATION.md (committed before any lesson
result existed). Lessons enter as verified programs: nothing is
believed, everything is checked. Each lesson program is verified
against an INDEPENDENT oracle (python-int: CPython arbitrary-
precision integers, math.gcd, math.isqrt, floor // and %, and
fractions.Fraction) over its full golden set on the three sound
omnic routes — rust-wasm, rust-rustflag, pure-run — following the
formation discipline of form.py / the construction-adoption
registration: precondition DAG verify -> compile -> goldens ->
write record -> provenance append -> written-file re-verify ->
regression -> final DAG verify, with rollback on any post-write
failure. A lesson that fails any leg stays out of the DAG as a
citizen; its attempt is still recorded (the record node is
registered either way; only adopted programs gain a lesson node).

Result convention (the whole batch): every lesson returns
payload * 4 + status — 0 ok, 1 refused (input outside the
lesson definition), 2 no solution (linear_solve), 3 infinitely
many solutions (linear_solve). See REGISTRATION.md for domains
and packings.

Usage:
  python3 curriculum.py gen-goldens          # (re)write golden files from the oracle
  python3 curriculum.py adopt <program>      # run the gate for one program
  python3 curriculum.py adopt-all            # the whole batch, in order
  python3 curriculum.py verify               # re-run goldens for every ADOPTED lesson

Environment: the route binaries are the established ones
(~/workspace/omnic-main for the Rust routes, the pure omnic elf
under ~/workspace/omni-w2-judge for pure-run; compile via
distill.Omnic, the store's own convention).
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import date as _date
from fractions import Fraction
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
CURR_DIR = STORE_DIR / "curriculum"
RECORDS_DIR = STORE_DIR / "records"

sys.path.insert(0, str(STORE_DIR))
import distill  # the store's omnic compile route + lexer
import provenance  # the DAG lock + merge helpers (BL-33 M-B)

BATCH_ID = "curriculum-numerics-batch-1"
BATCH_LABEL = "curriculum/numerics-batch-1"
TEACHER_CHANNEL = "authored-by-Nova's-builders"
ORACLE_NAME = "python-int"

OMNIC_RUST = Path.home() / "workspace" / "omnic-main"
OMNI_DIR = Path.home() / "workspace" / "omni-main"
PURE_BIN = (Path.home() / "workspace" / "omni-w2-judge" / "build"
            / "pure-bin" / "omnic_pure.elf")
PURE_DIR = Path.home() / "workspace" / "omni-w2-judge"
ROUTES = ("rust-wasm", "rust-rustflag", "pure-run")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def run_route(route, src, args):
    sargs = [str(a) for a in args]
    if route == "rust-wasm":
        cmd = [str(OMNIC_RUST), "run-wasm", str(src)] + sargs
        cwd = OMNI_DIR
    elif route == "rust-rustflag":
        cmd = [str(OMNIC_RUST), "run", "--rust", str(src)] + sargs
        cwd = OMNI_DIR
    elif route == "pure-run":
        cmd = [str(PURE_BIN), "run", str(src)] + sargs
        cwd = PURE_DIR
    else:
        raise ValueError(route)
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True,
                       text=True, timeout=300)
    value = None
    m = re.search(r"Int\((-?[0-9]+)\)", r.stdout)
    if m:
        value = int(m.group(1))
    else:
        m2 = re.search(r"^\s*(-?[0-9]+)\s*$", r.stdout, re.M)
        if m2:
            value = int(m2.group(1))
    return {"exit": r.returncode, "value": value,
            "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}


def run_goldens(src, cases):
    """Run every case on every sound route; return per-route
    mismatch lists (a case mismatches on exit != 0 or value !=
    expected)."""
    out = {}
    for route in ROUTES:
        mism = []
        for i, case in enumerate(cases):
            r = run_route(route, src, case["args"])
            if r["exit"] != 0 or r["value"] != case["expected"]:
                mism.append({"case": i, "args": case["args"],
                             "expected": case["expected"],
                             "got": r["value"], "exit": r["exit"],
                             "stderr": r["stderr"][:200]})
        out[route] = {"cases": len(cases), "mismatches": mism}
    return out


def routes_pass(rep):
    return all(not rep[rt]["mismatches"] for rt in ROUTES)


# ---------------------------------------------------------------------------
# The oracle (python-int) and the golden case sets.
# Expected values are computed HERE, from the mathematical
# definitions, by CPython's own arithmetic — never by reading the
# Omni programs.
# ---------------------------------------------------------------------------

def pack_frac(n, d, D):
    """Normalize (n, d) via fractions.Fraction and pack with
    bound D: n' * (2D + 1) + (d' + D)."""
    f = Fraction(n, d)
    return f.numerator * (2 * D + 1) + (f.denominator + D)


def oracle_divmod(a, b):
    if b == 0:
        return 1  # refused
    q = a // b            # floor
    r = a - q * b
    payload = q * (2 * abs(b)) + (r + abs(b))
    return payload * 4


def oracle_gcd(a, b):
    return math.gcd(a, b) * 4


def oracle_pow(a, e):
    if e < 0:
        return 1  # refused
    return (a ** e) * 4


def oracle_isqrt(n):
    if n < 0:
        return 1  # refused
    return math.isqrt(n) * 4


def oracle_frac_norm(n, d):
    if d == 0:
        return 1
    return pack_frac(n, d, 10 ** 6) * 4


def oracle_frac_add(n1, d1, n2, d2):
    if d1 == 0 or d2 == 0:
        return 1
    f = Fraction(n1, d1) + Fraction(n2, d2)
    return (f.numerator * (2 * 10 ** 8 + 1)
            + (f.denominator + 10 ** 8)) * 4


def oracle_frac_mul(n1, d1, n2, d2):
    if d1 == 0 or d2 == 0:
        return 1
    f = Fraction(n1, d1) * Fraction(n2, d2)
    return (f.numerator * (2 * 10 ** 8 + 1)
            + (f.denominator + 10 ** 8)) * 4


def oracle_linear_solve(a, b, c):
    if a == 0:
        return 3 if b == c else 2
    f = Fraction(c - b, a)
    return (f.numerator * (2 * 10 ** 6 + 1)
            + (f.denominator + 10 ** 6)) * 4


def oracle_quad_eval(a, b, c, x):
    return (a * x * x + b * x + c) * 4


def oracle_quad_disc(a, b, c):
    return (b * b - 4 * a * c) * 4


# Golden case sets: (args, note). Edge cases per REGISTRATION.md:
# zeros, negatives where defined, domain-boundary larges, refusals.
CASES = {
    "divmod": [
        ((7, 2), "basic"), ((-7, 2), "floor, neg dividend"),
        ((7, -2), "floor, neg divisor"), ((-7, -2), "both neg"),
        ((0, 5), "zero dividend"), ((5, 1), "divisor 1"),
        ((-5, 1), "divisor 1, neg"), ((5, -1), "divisor -1"),
        ((1, 3), "q = 0, r = 1"), ((-1, 3), "q = -1, r = 2"),
        ((100, 7), "two-digit"), ((-100, 7), "neg two-digit"),
        ((999999999999999, 999999937), "near domain top"),
        ((10 ** 15, 10 ** 9 + 7), "a at domain top"),
        ((-10 ** 15, 999983), "a at domain bottom"),
        ((10 ** 15, 1), "max a, unit divisor"),
        ((10 ** 15, -1), "max a, -1 divisor"),
        ((123456789, 123456789), "a == b"), ((-123456789, 123456789), "a == -b"),
        ((5, 0), "REFUSAL: divide by zero"),
        ((0, 0), "REFUSAL: zero by zero"),
        ((-5, 0), "REFUSAL: neg by zero"),
    ],
    "gcd": [
        ((0, 0), "gcd(0,0) := 0"), ((0, 5), "zero left"),
        ((5, 0), "zero right"), ((0, -5), "zero and neg"),
        ((12, 18), "classic"), ((18, 12), "commuted"),
        ((-12, 18), "neg left"), ((12, -18), "neg right"),
        ((-12, -18), "both neg"), ((7, 13), "coprime primes"),
        ((100, 10), "divides"), ((1071, 462), "textbook 21"),
        ((270, 192), "textbook 6"),
        ((1099511627776, 1073741824), "2^40 vs 2^30 -> 2^30"),
        ((806515533049393, 498454011879264), "consecutive Fibonacci (worst case)"),
        ((10 ** 15, 999999999999989), "domain top, coprime"),
        ((999999999999999, 3), "digit-sum divisible by 3"),
        ((1, 10 ** 15), "unit"),
    ],
    "pow": [
        ((2, 10), "basic"), ((-2, 10), "neg base, even e"),
        ((-2, 11), "neg base, odd e"), ((2, 0), "e = 0"),
        ((0, 0), "0^0 := 1 (recorded choice)"),
        ((0, 5), "0^positive"), ((5, 0), "a^0"),
        ((1, 999999), "unit base, huge e"),
        ((-1, 999999), "-1 odd e"), ((-1, 1000000), "-1 even e"),
        ((3, 20), "3^20"), ((10, 18), "10^18 within 2^60"),
        ((2, 60), "2^60 = exactness ceiling"),
        ((-2, 59), "-2^59"), ((7, 21), "7^21"),
        ((12345, 3), "five-digit cube"), ((-10, 17), "-10^17"),
        ((2, -1), "REFUSAL: negative exponent"),
        ((-3, -2), "REFUSAL: neg base, neg e"),
    ],
    "isqrt": [
        ((0,), "zero"), ((1,), "one"), ((2,), "floor 1"),
        ((3,), "floor 1"), ((4,), "exact 2"), ((8,), "floor 2"),
        ((9,), "exact 3"), ((15,), "floor 3"), ((16,), "exact 4"),
        ((17,), "floor 4"), ((24,), "floor 4"), ((25,), "exact 5"),
        ((26,), "floor 5"), ((99,), "floor 9"), ((100,), "exact 10"),
        ((101,), "floor 10"),
        ((10 ** 18, ), "10^18 -> 10^9 (value domain, arg only)"),
        ((10 ** 18 - 1,), "10^18 - 1 -> 999999999"),
        ((999999998000000001,), "(10^9 - 1)^2 exact"),
        ((15241578750190521,), "123456789^2 exact"),
        ((15241578750190520,), "123456789^2 - 1"),
        ((15241578750190522,), "123456789^2 + 1"),
        ((2 ** 60,), "2^60 -> 2^30 (domain ceiling)"),
        ((2 ** 60 - 1,), "2^60 - 1 -> 2^30 - 1"),
        ((-1,), "REFUSAL: negative"),
        ((-(10 ** 18),), "REFUSAL: large negative"),
    ],
    "frac_norm": [
        ((2, 4), "reduce"), ((-2, 4), "neg num"),
        ((2, -4), "neg den -> sign moves up"),
        ((-2, -4), "both neg -> positive"),
        ((0, 5), "zero -> (0, 1)"), ((0, -5), "zero, neg den -> (0, 1)"),
        ((7, 1), "integer"), ((-7, 1), "neg integer"),
        ((7, -1), "neg unit den"), ((1000000, 999983), "coprime at domain top"),
        ((999999, 999999), "equal -> (1, 1)"),
        ((1000000, 1000000), "equal at top -> (1, 1)"),
        ((123456, 789012), "gcd 12"),
        ((-999999, 333333), "-> (-3, 1)"),
        ((524288, 1048576), "powers of two -> (1, 2)"),
        ((5, 0), "REFUSAL: zero denominator"),
        ((0, 0), "REFUSAL: zero over zero"),
        ((-5, 0), "REFUSAL: neg over zero"),
    ],
    "frac_add": [
        ((1, 2, 1, 3), "1/2 + 1/3 = 5/6"),
        ((1, 2, -1, 2), "cancels to (0, 1)"),
        ((-3, 4, 1, 4), "-3/4 + 1/4 = -1/2"),
        ((5, 6, 7, 6), "5/6 + 7/6 = (2, 1)"),
        ((0, 7, 3, 5), "zero addend"),
        ((1, -2, 1, 3), "neg den: -1/2 + 1/3 = -1/6"),
        ((-1, -2, -1, 3), "1/2 - 1/3 = 1/6"),
        ((9999, 10000, 9999, 10000), "near domain top, doubles"),
        ((1, 10000, -1, 9999), "tiny difference"),
        ((10000, 9999, -10000, 9999), "cancels at top"),
        ((7, 9999, 13, 10000), "mixed denominators"),
        ((1, 0, 1, 2), "REFUSAL: first den zero"),
        ((1, 2, 1, 0), "REFUSAL: second den zero"),
        ((0, 0, 0, 0), "REFUSAL: both zero"),
    ],
    "frac_mul": [
        ((2, 3, 3, 4), "2/3 * 3/4 = 1/2"),
        ((-2, 3, 3, -4), "signs -> 1/2"),
        ((-2, 3, -3, 4), "neg * neg num -> 1/2"),
        ((0, 5, 7, 9), "zero factor -> (0, 1)"),
        ((9999, 10000, 10000, 9999), "reciprocals -> (1, 1)"),
        ((-10000, 9999, 9999, 10000), "-> (-1, 1)"),
        ((7, 9999, 9999, 10000), "cross-cancel"),
        ((3, 7, 14, 9), "3/7 * 14/9 = 2/3"),
        ((1, 0, 1, 2), "REFUSAL: first den zero"),
        ((1, 2, 1, 0), "REFUSAL: second den zero"),
    ],
    "linear_solve": [
        ((2, 3, 7), "x = 2"), ((2, 3, 8), "x = 5/2"),
        ((-4, 2, 6), "x = -1"), ((3, -5, -5), "x = 0 -> (0, 1)"),
        ((6, 4, 10), "x = 1"), ((5, -3, -3), "x = 0 again"),
        ((1000000, -1000000, 1000000), "x = 2 at domain top"),
        ((7, 1000000, -1000000), "x = -2000000/7"),
        ((-999999, 999999, -999999), "x = 2, signs"),
        ((12, 100, 28), "x = -6"),
        ((0, 3, 3), "a = 0, b = c: infinitely many (status 3)"),
        ((0, 3, 4), "a = 0, b != c: no solution (status 2)"),
        ((0, 0, 0), "0 = 0: infinitely many (status 3)"),
        ((0, 0, 5), "0 = 5: no solution (status 2)"),
        ((0, -7, -7), "a = 0, equal negs: status 3"),
    ],
    "quad_eval": [
        ((1, 0, 0, 5), "x^2 at 5"), ((1, -3, 2, 2), "root point -> 0"),
        ((1, -3, 2, 1), "other root -> 0"),
        ((2, 4, 2, -1), "-> 0"), ((0, 0, 0, 999), "zero polynomial"),
        ((0, 0, 7, 123), "constant"), ((3, -2, 1, 0), "at x = 0 -> c"),
        ((5, 5, 5, -2), "20 - 10 + 5 = 15"),
        ((-1, 0, 0, 10), "-100"),
        ((1000000, 1000000, 1000000, 1000), "domain corner: 1001001000000"),
        ((-1000000, 0, 0, -1000), "-10^12, neg x"),
        ((999999, -999999, 999999, -999), "alternating at bounds"),
        ((1, 0, -1, 1000), "x^2 - 1 at 1000"),
    ],
    "quad_disc": [
        ((1, -3, 2), "9 - 8 = 1"), ((1, 2, 1), "double root -> 0"),
        ((1, 0, 1), "-4"), ((2, 4, 2), "0"),
        ((0, 5, 3), "degenerate a = 0 -> 25"),
        ((0, 0, 7), "0"), ((-1, 0, -1), "-4"),
        ((3, 7, 2), "49 - 24 = 25"),
        ((1000000, 1000000, 1000000), "10^12 - 4*10^12 = -3*10^12"),
        ((-1000000, 1000000, -1000000), "10^12 - 4*10^12 (signs)"),
        ((999999, 0, 999999), "-4 * 999999^2"),
        ((5, 0, 0), "0"),
    ],
}

ORACLES = {
    "divmod": oracle_divmod, "gcd": oracle_gcd, "pow": oracle_pow,
    "isqrt": oracle_isqrt, "frac_norm": oracle_frac_norm,
    "frac_add": oracle_frac_add, "frac_mul": oracle_frac_mul,
    "linear_solve": oracle_linear_solve,
    "quad_eval": oracle_quad_eval, "quad_disc": oracle_quad_disc,
}

LESSON_OF = {  # program -> (lesson number, lesson title)
    "divmod": (1, "divmod (floor division)"),
    "gcd": (2, "gcd (Euclid)"),
    "pow": (3, "pow (by squaring)"),
    "isqrt": (4, "isqrt (integer floor sqrt)"),
    "frac_norm": (5, "fractions: normalize"),
    "frac_add": (5, "fractions: add"),
    "frac_mul": (5, "fractions: multiply"),
    "linear_solve": (6, "linear solve over the rationals"),
    "quad_eval": (7, "quadratic evaluation"),
    "quad_disc": (7, "quadratic discriminant (evaluation only)"),
}
PROGRAM_ORDER = ["divmod", "gcd", "pow", "isqrt", "frac_norm",
                 "frac_add", "frac_mul", "linear_solve",
                 "quad_eval", "quad_disc"]


def golden_path(prog):
    return CURR_DIR / f"{prog}.goldens.json"


def _fresh_write(path, text):
    """Write one of this tool's fixed-path store artifacts
    (a golden file under curriculum/, a batch or adoption
    record under records/) through the write guard (race
    rung 4, BL-35 F-A2 Tier B): the artifact's parent
    directory is anchored and the file is written fresh
    relative to the descriptor, so a planted entry at the
    artifact's name is unlinked and replaced, never
    followed into a memory."""
    fd = distill.anchor_dir(path.parent)
    try:
        distill.fresh_write_text(path, text, dir_fd=fd)
    finally:
        os.close(fd)


def gen_goldens():
    CURR_DIR.mkdir(parents=True, exist_ok=True)
    for prog in PROGRAM_ORDER:
        cases = [{"args": list(args), "note": note,
                  "expected": ORACLES[prog](*args)}
                 for args, note in CASES[prog]]
        doc = {"program": prog, "lesson": LESSON_OF[prog][1],
               "batch": BATCH_LABEL, "oracle": ORACLE_NAME,
               "oracle_detail": "CPython integers; math.gcd; "
                                "math.isqrt; floor // and %; "
                                "fractions.Fraction",
               "convention": "result = payload * 4 + status "
                             "(0 ok, 1 refused, 2 no solution, "
                             "3 infinitely many)",
               "cases": cases}
        _fresh_write(golden_path(prog),
                     json.dumps(doc, indent=1) + "\n")
        print(f"gen-goldens: {prog}: {len(cases)} cases")


def load_goldens(prog):
    return json.loads(golden_path(prog).read_text())["cases"]


def provenance_verify():
    r = subprocess.run([sys.executable,
                        str(STORE_DIR / "provenance.py"), "verify"],
                       capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() \
        else r.stderr.strip()
    return r.returncode == 0, tail


def store_fingerprint():
    """SHA-256 of every store file the batch must not change:
    memories, links, and all pre-existing records. provenance.json
    is append-only and checked separately (old nodes unchanged)."""
    out = {}
    for p in sorted((STORE_DIR / "memories").glob("*")):
        out[f"store/memories/{p.name}"] = sha256(p.read_bytes())
    out["store/links.txt"] = sha256((STORE_DIR / "links.txt").read_bytes())
    for p in sorted(RECORDS_DIR.glob("*.json")):
        out[f"store/records/{p.name}"] = sha256(p.read_bytes())
    return out


def batch_file():
    """The batch record file: written once, static content (the
    registration summary); per-lesson outcomes live in the
    per-lesson records, never in this file, so its hash is stable
    from the first registration."""
    existing = sorted(RECORDS_DIR.glob("curriculum-numerics-batch-1-*.json"))
    if existing:
        return existing[0]
    today = _date.today().isoformat()
    doc = {"tool": "store/curriculum.py", "date": today,
           "kind": "curriculum-batch",
           "batch": BATCH_LABEL,
           "registration": "store/curriculum/REGISTRATION.md "
                           "(committed before any lesson result)",
           "gate": "adopt iff compile exit 0 AND 0 mismatches vs "
                   "the python-int oracle over the full golden set "
                   "on rust-wasm + rust-rustflag + pure-run, AND "
                   "the written file re-verifies identically",
           "teacher_channel": TEACHER_CHANNEL, "oracle": ORACLE_NAME,
           "programs": PROGRAM_ORDER,
           "lessons": {str(n): t for n, t in sorted(
               {v[0]: v[1] for v in LESSON_OF.values()}.items())}}
    p = RECORDS_DIR / f"curriculum-numerics-batch-1-{today}.json"
    _fresh_write(p, json.dumps(doc, indent=1) + "\n")
    return p


def adopt(prog, omnic):
    today = _date.today().isoformat()
    src = CURR_DIR / f"{prog}.omni"
    cases = load_goldens(prog)
    lesson_no, lesson_title = LESSON_OF[prog]
    record = {"tool": "store/curriculum.py", "date": today,
              "kind": "curriculum-lesson-adoption",
              "batch": BATCH_LABEL, "lesson": lesson_no,
              "lesson_title": lesson_title, "program": prog,
              "teacher_channel": TEACHER_CHANNEL,
              "oracle": ORACLE_NAME,
              "source_file": f"store/curriculum/{prog}.omni",
              "source_sha256": sha256(src.read_bytes()),
              "golden_file": f"store/curriculum/{prog}.goldens.json",
              "golden_cases": len(cases)}

    ok, msg = provenance_verify()
    record["precondition_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not verify"
        print(json.dumps(record, indent=1))
        return 2

    # Advisory read only (BL-33 M-B): the already-adopted and
    # attempt-numbering checks below read the DAG here, but
    # nothing in this run ever restores these bytes — the
    # write at the end is a locked merge of this run's own
    # nodes into the CURRENT DAG (see the write section), so
    # an append that lands during the legs (an importance
    # marking is Grok's example) survives both the write and
    # any rollback.
    dag = json.loads((STORE_DIR / "provenance.json").read_text())
    ids = {a["id"] for a in dag["artifacts"]}
    lesson_id = f"lesson-{prog}"
    if lesson_id in ids:
        record["verdict"] = "ABORT: already adopted"
        print(json.dumps(record, indent=1))
        return 2
    # Attempts are numbered and every attempt is registered
    # (frac_norm's attempt 1 is the precedent: a rejected attempt
    # stays on the record; a retry is a new record node, never an
    # overwrite).
    base_rec_id = f"curriculum-{prog}-record"
    attempt = 1
    rec_id = base_rec_id
    while rec_id in ids:
        attempt += 1
        rec_id = f"{base_rec_id}-a{attempt}"
    record["attempt"] = attempt

    comp = omnic.compile(src, Path(f"/tmp/curr-{prog}-{os.getpid()}.omni_bc"))
    record["leg_compile"] = comp
    verdict = None
    if comp["exit"] != 0:
        verdict = "REJECT (compile)"
    else:
        rep = run_goldens(src, cases)
        record["leg_goldens"] = rep
        if not routes_pass(rep):
            verdict = "REJECT (goldens): route mismatches " \
                      "(see leg_goldens)"
    adopted = verdict is None
    record["verdict"] = "ADOPTED" if adopted else verdict

    # -- Write the record, append the DAG nodes. ------------------
    # The record filename is attempt-scoped: attempt 2 must never
    # overwrite attempt 1's registered record (frac_norm attempt
    # 2's first run did exactly that and the post-write DAG
    # verify caught it — the collision is recorded in the batch
    # report).
    bfile = batch_file()
    suffix = "" if attempt == 1 else f"-a{attempt}"
    rec_file = RECORDS_DIR / f"curriculum-{prog}-{today}{suffix}.json"
    _fresh_write(rec_file, json.dumps(record, indent=1) + "\n")

    new_nodes = []
    if BATCH_ID not in ids:
        new_nodes.append({
            "artifact": {"file": f"store/records/{bfile.name}"},
            "id": BATCH_ID, "kind": "curriculum-batch-record",
            "parents": [],
            "produced_by": {"date": today,
                            "run": "curriculum-numerics-batch-1",
                            "tool": "store/curriculum.py"},
            "sha256": sha256(bfile.read_bytes())})
    new_nodes.append({
        "artifact": {"file": f"store/records/{rec_file.name}"},
        "id": rec_id, "kind": "curriculum-record",
        "parents": [BATCH_ID],
        "produced_by": {"date": today,
                        "run": "curriculum-numerics-batch-1",
                        "tool": "store/curriculum.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": record["verdict"],
                    "golden_cases": len(cases),
                    "routes": list(ROUTES)}})
    if adopted:
        new_nodes.append({
            "artifact": {"file": f"store/curriculum/{prog}.omni"},
            "id": lesson_id, "kind": "lesson",
            "parents": [rec_id],
            "produced_by": {"date": today,
                            "run": "curriculum-numerics-batch-1",
                            "tool": "store/curriculum.py"},
            "sha256": sha256(src.read_bytes()),
            "lesson": {"batch": BATCH_LABEL, "lesson": lesson_no,
                       "title": lesson_title,
                       "teacher_channel": TEACHER_CHANNEL,
                       "oracle": ORACLE_NAME}})
    # The DAG write is a LOCKED MERGE (BL-33 M-B): the nodes
    # land in the current DAG under the store's provenance
    # lock. The pre-BL-33 code wrote back its in-memory DAG
    # and, on a post-write failure, restored the snapshot
    # bytes it had read before the legs — erasing anything
    # appended in between, an importance marking included.
    # own_ids is the append's RETURN VALUE (BL-34 F-4):
    # rollback below removes only ids this call proves it
    # appended — never an id another writer landed first.
    own_ids = provenance.append_artifacts(STORE_DIR, new_nodes)

    def rollback():
        # Surgical (BL-33 M-B): remove exactly this run's
        # nodes from the current DAG, under the lock. Nothing
        # anyone else appended is touched.
        provenance.remove_artifacts(STORE_DIR, own_ids)
        if rec_file.exists():
            rec_file.unlink()

    if adopted:
        # Post-write legs: the written file re-verifies on all
        # routes, and the DAG verifies at its new count. Their
        # evidence rides this run's stdout (the registered record
        # holds the pre-write legs — the form.py split).
        rep2 = run_goldens(src, cases)
        ok2, msg2 = provenance_verify()
        print(f"adopt: {prog}: leg_written_file "
              f"{'PASS' if routes_pass(rep2) else 'FAIL'}; "
              f"leg_provenance {'PASS' if ok2 else 'FAIL'} ({msg2})")
        if not routes_pass(rep2) or not ok2:
            rollback()
            print(f"adopt: {prog}: REJECT (post-write): rolled back")
            return 1
        print(f"adopt: {prog} ADOPTED ({len(cases)} goldens x "
              f"{len(ROUTES)} routes, 0 mismatches)")
        return 0

    ok2, msg2 = provenance_verify()
    if not ok2:
        provenance.remove_artifacts(STORE_DIR, own_ids)
        print(f"adopt: {prog}: ABORT: DAG verify failed after "
              f"registering a rejection ({msg2}); this run's "
              f"nodes removed, record file kept as "
              f"unregistered evidence")
        return 2
    print(f"adopt: {prog}: {verdict}; attempt registered "
          f"(record node only, no lesson node)")
    return 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gen-goldens")
    sub.add_parser("fingerprint")
    a = sub.add_parser("adopt")
    a.add_argument("program")
    sub.add_parser("adopt-all")
    sub.add_parser("verify")
    args = ap.parse_args()

    if args.cmd == "gen-goldens":
        gen_goldens()
        return 0
    if args.cmd == "fingerprint":
        print(json.dumps(store_fingerprint(), indent=1))
        return 0
    if args.cmd == "adopt":
        return adopt(args.program, distill.Omnic())
    if args.cmd == "adopt-all":
        omnic = distill.Omnic()
        rc = 0
        for prog in PROGRAM_ORDER:
            r = adopt(prog, omnic)
            if r != 0:
                rc = 1
        return rc
    if args.cmd == "verify":
        dag = json.loads((STORE_DIR / "provenance.json").read_text())
        adopted = [a["id"][len("lesson-"):] for a in dag["artifacts"]
                   if a["kind"] == "lesson"
                   and a["id"].startswith("lesson-")]
        bad = 0
        for prog in sorted(adopted):
            if prog not in CASES:
                continue
            cases = load_goldens(prog)
            rep = run_goldens(CURR_DIR / f"{prog}.omni", cases)
            stat = "PASS" if routes_pass(rep) else "FAIL"
            if stat == "FAIL":
                bad += 1
            print(f"verify {prog}: {stat} "
                  f"({len(cases)} cases x {len(ROUTES)} routes)")
        return 1 if bad else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
