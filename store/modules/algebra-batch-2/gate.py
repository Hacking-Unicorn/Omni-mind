#!/usr/bin/env python3
"""Curriculum batch 2 (algebra & functions) — the module gate.

The batch lands as a MODULE under store/modules/algebra-batch-2/
per Caleb's modularity doctrine (roadmap 2026-12-04): this
directory holds the programs, their goldens, this gate tool, and
the adoption records, and MANIFEST.json states what the module
provides, what it depends on, its provenance, and its gate
status. Pre-registered in REGISTRATION.md (committed before any
lesson result existed).

The adoption gate is batch 1's (store/curriculum.py), unchanged
in shape: precondition DAG verify -> compile -> goldens vs an
INDEPENDENT oracle (python-int/Fraction) on the three sound
routes (rust-wasm, rust-rustflag, pure-run), 0 mismatches ->
write record -> provenance append -> written-file re-verify,
rollback on any post-write failure. A lesson that fails any leg
stays out of the DAG as a citizen; its attempt is still
registered. The module legs (injection / pull) are exercised by
the batch report's harness runs against scratch copies of the
store, using this same tool from inside the copy — the module
is self-locating (all paths derive from this file's location).

Result convention (the whole batch): payload * 8 + status —
0 ok / proven, 1 REFUSED, 2 NO EXACT ANSWER, 3 DOUBLE ROOT,
4 NOT REPRESENTABLE, 5 TWO IRRATIONAL ROOTS, 6 DECIDED-
NEGATIVE (checkers), 7 reserved. See REGISTRATION.md.

Usage:
  python3 gate.py gen-goldens
  python3 gate.py adopt <program>
  python3 gate.py adopt-all
  python3 gate.py verify        # re-run goldens for adopted lessons
  python3 gate.py fingerprint   # hash every non-module store file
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

MODULE_DIR = Path(__file__).resolve().parent
STORE_DIR = MODULE_DIR.parents[1]
REPO = MODULE_DIR.parents[2]
GOLDENS_DIR = MODULE_DIR / "goldens"
RECORDS_DIR = MODULE_DIR / "records"

sys.path.insert(0, str(STORE_DIR))
import distill  # the store's omnic compile route + lexer

BATCH_ID = "curriculum-algebra-batch-2"
BATCH_LABEL = "curriculum/algebra-batch-2"
TEACHER_CHANNEL = "authored-by-Nova's-builders"
ORACLE_NAME = "python-int/Fraction"
DEPENDS_ON = ["curriculum-numerics-batch-1", "lesson-gcd",
              "lesson-pow", "lesson-isqrt", "lesson-frac_norm",
              "lesson-frac_add", "lesson-frac_mul",
              "lesson-linear_solve", "lesson-quad_eval",
              "lesson-quad_disc"]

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
# The oracle (python-int/Fraction) and the golden case sets.
# Expected values are computed HERE, from the mathematical
# definitions in REGISTRATION.md, by CPython's own arithmetic —
# never by reading the Omni programs.
# ---------------------------------------------------------------------------

def R(payload, status):
    return payload * 8 + status


def pack3(a0, a1, a2):
    return (a0 + 25) + 51 * ((a1 + 25) + 51 * (a2 + 25))


def unpack3(p):
    if not (0 <= p < 132651):
        return None
    return (p % 51 - 25, (p // 51) % 51 - 25, p // 51 // 51 - 25)


def pack_frac(n, d, D):
    f = Fraction(n, d)
    return f.numerator * (2 * D + 1) + (f.denominator + D)


def pair_pack(f1, f2, D):
    p1 = pack_frac(f1.numerator, f1.denominator, D)
    p2 = pack_frac(f2.numerator, f2.denominator, D)
    pmin = -D * (2 * D + 1) + (1 + D)
    pmax = D * (2 * D + 1) + 2 * D
    w = pmax - pmin + 1
    return (p1 - pmin) * w + (p2 - pmin)


def oracle_poly_eval(p, x):
    u = unpack3(p)
    if u is None or abs(x) > 10 ** 4:
        return R(0, 1)
    return R(u[0] + u[1] * x + u[2] * x * x, 0)


def oracle_poly_add(p, q):
    u, v = unpack3(p), unpack3(q)
    if u is None or v is None:
        return R(0, 1)
    s = [u[i] + v[i] for i in range(3)]
    return R((s[0] + 50) + 101 * ((s[1] + 50) + 101 * (s[2] + 50)), 0)


def oracle_poly_mul(p, q):
    u, v = unpack3(p), unpack3(q)
    if u is None or v is None:
        return R(0, 1)
    e = [u[0] * v[0], u[0] * v[1] + u[1] * v[0],
         u[0] * v[2] + u[1] * v[1] + u[2] * v[0],
         u[1] * v[2] + u[2] * v[1], u[2] * v[2]]
    payload = 0
    for c in reversed(e):
        payload = payload * 3751 + (c + 1875)
    return R(payload, 0)


def oracle_quad_solve(a, b, c):
    if a == 0 or abs(a) > 1000 or abs(b) > 1000 or abs(c) > 1000:
        return R(0, 1)
    d = b * b - 4 * a * c
    if d < 0:
        return R(d, 2)
    if d == 0:
        return R(pack_frac(-b, 2 * a, 3236), 3)
    s = math.isqrt(d)
    if s * s != d:
        return R(d, 5)
    r1, r2 = Fraction(-b - s, 2 * a), Fraction(-b + s, 2 * a)
    return R(pair_pack(min(r1, r2), max(r1, r2), 3236), 0)


def oracle_compose_eval(p, q, x):
    u, v = unpack3(p), unpack3(q)
    if u is None or v is None or abs(x) > 100:
        return R(0, 1)
    y = v[0] + v[1] * x + v[2] * x * x
    return R(u[0] + u[1] * y + u[2] * y * y, 0)


def oracle_compose_lin(p, m, t):
    u = unpack3(p)
    if u is None or abs(m) > 25 or abs(t) > 25:
        return R(0, 1)
    c2 = u[2] * m * m
    c1 = 2 * u[2] * m * t + u[1] * m
    c0 = u[2] * t * t + u[1] * t + u[0]
    return R((c0 + 31875) + 63751 * ((c1 + 31875)
                                     + 63751 * (c2 + 31875)), 0)


def oracle_lin_inverse(m, t):
    if m == 0 or abs(m) > 1000 or abs(t) > 1000:
        return R(0, 1)
    return R(pair_pack(Fraction(1, m), Fraction(-t, m), 1000), 0)


def oracle_rat_pow(n, d, e):
    if abs(n) > 100 or d == 0 or abs(d) > 100 or abs(e) > 6:
        return R(0, 1)
    if n == 0 and e < 0:
        return R(0, 1)
    f = Fraction(n, d) ** e
    if abs(f.numerator) > 10 ** 6 or f.denominator > 10 ** 6:
        return R(0, 4)
    return R(pack_frac(f.numerator, f.denominator, 10 ** 6), 0)


def oracle_log_exact(v, b):
    if v < 1 or v > 10 ** 15 or b < 2 or b > 10 ** 6:
        return R(0, 1)
    acc, e = 1, 0
    while acc < v:
        acc *= b
        e += 1
    return R(e, 0) if acc == v else R(0, 2)


def oracle_abs_val(x):
    if abs(x) > 10 ** 15:
        return R(0, 1)
    return R(abs(x), 0)


def oracle_sign_trit(x):
    if abs(x) > 10 ** 15:
        return R(0, 1)
    return R((x > 0) - (x < 0), 0)


def oracle_piecewise_eval(x):
    if abs(x) > 10 ** 6:
        return R(0, 1)
    if x < -5:
        return R(-2 * x + 3, 0)
    if x <= 5:
        return R(x * x + 1, 0)
    return R(3 * x - 40, 0)


def oracle_arith_nth(a1, d, n):
    if abs(a1) > 10 ** 6 or abs(d) > 10 ** 6 \
            or not (1 <= n <= 10 ** 6):
        return R(0, 1)
    return R(a1 + (n - 1) * d, 0)


def oracle_arith_sum(a1, d, n):
    if abs(a1) > 10 ** 6 or abs(d) > 10 ** 6 \
            or not (1 <= n <= 10 ** 6):
        return R(0, 1)
    return R(n * (2 * a1 + (n - 1) * d) // 2, 0)


GEO_LIM = 10 ** 18


def oracle_geo_nth(a1, r, n):
    if abs(a1) > 10 ** 6 or abs(r) > 10 ** 3 or not (1 <= n <= 64):
        return R(0, 1)
    v = a1 * r ** (n - 1)
    return R(0, 4) if abs(v) > GEO_LIM else R(v, 0)


def oracle_geo_sum(a1, r, n):
    if abs(a1) > 10 ** 6 or abs(r) > 10 ** 3 or not (1 <= n <= 64):
        return R(0, 1)
    s = 0
    for k in range(n):
        t = a1 * r ** k
        if abs(t) > GEO_LIM:
            return R(0, 4)
        s += t
        if abs(s) > GEO_LIM:
            return R(0, 4)
    return R(s, 0)


def oracle_factor_check(p, c, r1, r2):
    u = unpack3(p)
    if u is None or abs(c) > 100 or abs(r1) > 100 or abs(r2) > 100:
        return R(0, 1)
    e = [c * r1 * r2, -c * (r1 + r2), c]
    for i in range(3):
        if u[i] != e[i]:
            return R(i, 6)
    return R(1, 0)


def oracle_poly_identical(p, q):
    u, v = unpack3(p), unpack3(q)
    if u is None or v is None:
        return R(0, 1)
    for x in (0, 1, 2):
        if sum(u[i] * x ** i for i in range(3)) \
                != sum(v[i] * x ** i for i in range(3)):
            return R(x, 6)
    return R(1, 0)


# Golden case sets: (args, note). Packings in args are produced by
# the oracle's own pack3 (part of the registered definitions).
CASES = {
    "poly_eval": [
        ((pack3(0, 0, 1), 2), "x^2 at 2"),
        ((pack3(0, 0, 0), 5), "zero polynomial"),
        ((pack3(-25, -25, -25), 5), "packing 0: all -25"),
        ((pack3(25, 25, 25), 10000), "max coeffs, max x"),
        ((pack3(25, -25, 25), -10000), "alternating, min x"),
        ((pack3(1, -3, 2), 1), "at a root"),
        ((pack3(1, -3, 2), 2), "at the other root"),
        ((pack3(-7, 0, 0), 9999), "constant"),
        ((pack3(0, 1, 0), -10000), "identity at min x"),
        ((pack3(3, -2, 5), 0), "at x = 0 -> a0"),
        ((pack3(-25, 25, -25), -9999), "near bounds"),
        ((pack3(25, 25, 25), -10000), "max coeffs, min x"),
        ((-1, 2), "REFUSAL: packing -1"),
        ((132651, 2), "REFUSAL: packing 132651"),
        ((pack3(1, 1, 1), 10001), "REFUSAL: x too large"),
        ((pack3(1, 1, 1), -10001), "REFUSAL: x too small"),
    ],
    "poly_add": [
        ((pack3(0, 0, 1), pack3(0, 0, 1)), "x^2 + x^2"),
        ((pack3(0, 0, 0), pack3(0, 0, 0)), "zero + zero"),
        ((pack3(25, 25, 25), pack3(25, 25, 25)), "max + max"),
        ((pack3(-25, -25, -25), pack3(-25, -25, -25)), "min + min"),
        ((pack3(25, -25, 25), pack3(-25, 25, -25)), "cancels to zero"),
        ((pack3(1, 2, 3), pack3(-1, -2, -3)), "cancels, mixed"),
        ((pack3(25, 0, -25), pack3(-25, 0, 25)), "extremes cancel"),
        ((pack3(13, -7, 9), pack3(-4, 7, -9)), "mixed signs"),
        ((-1, pack3(0, 0, 0)), "REFUSAL: first packing"),
        ((pack3(0, 0, 0), 132651), "REFUSAL: second packing"),
        ((200000, 200000), "REFUSAL: both packings"),
    ],
    "poly_mul": [
        ((pack3(1, 1, 0), pack3(1, -1, 0)), "(1+x)(1-x) = 1 - x^2"),
        ((pack3(0, 0, 1), pack3(0, 0, 1)), "x^2 * x^2 = x^4"),
        ((pack3(0, 0, 0), pack3(25, 25, 25)), "zero factor"),
        ((pack3(25, 25, 25), pack3(25, 25, 25)), "max * max"),
        ((pack3(-25, -25, -25), pack3(25, 25, 25)), "min * max"),
        ((pack3(1, 0, 0), pack3(5, -7, 11)), "unit constant"),
        ((pack3(-1, 0, 0), pack3(-1, 0, 0)), "(-1)*(-1)"),
        ((pack3(2, -3, 1), pack3(1, 1, -1)), "mixed quadratics"),
        ((pack3(0, 1, 0), pack3(0, 1, 0)), "x * x"),
        ((pack3(-25, 0, 25), pack3(25, 0, -25)), "sparse extremes"),
        ((-1, pack3(1, 1, 1)), "REFUSAL: first packing"),
        ((pack3(1, 1, 1), 132651), "REFUSAL: second packing"),
    ],
    "quad_solve": [
        ((1, -3, 2), "roots 1 and 2"),
        ((1, 2, 1), "double root -1"),
        ((1, 0, 1), "no real roots, D = -4"),
        ((1, 0, -2), "two irrational roots, D = 8"),
        ((0, 1, 1), "REFUSAL: a = 0 (linear_solve's theorem)"),
        ((2, 4, 2), "double root -1, scaled"),
        ((4, -4, 1), "double root 1/2"),
        ((1, -1, -1), "D = 5, irrational"),
        ((2, -7, 3), "roots 3 and 1/2 (fraction ordering)"),
        ((-1, 3, -2), "negative a, roots 1 and 2"),
        ((3, 0, -27), "roots -3 and 3"),
        ((1000, 1000, 1000), "D < 0 at domain corner"),
        ((1000, -1000, 0), "roots 0 and 1 at corner"),
        ((1, 0, 0), "double root 0"),
        ((1, -1000, 999), "D = 998^2, roots 1 and 999"),
        ((-1000, -1000, -1000), "D < 0, all negative corner"),
        ((5, 3, -2), "roots -1 and 2/5"),
        ((1001, 0, 0), "REFUSAL: a out of domain"),
        ((1, 0, -1001), "REFUSAL: c out of domain"),
    ],
    "compose_eval": [
        ((pack3(0, 0, 1), pack3(1, 1, 0), 3), "P = x^2, Q = x + 1"),
        ((pack3(0, 0, 0), pack3(25, 25, 25), 100), "zero outer"),
        ((pack3(25, 25, 25), pack3(-25, -25, -25), 100),
         "extremes: the intermediate bound case"),
        ((pack3(25, 25, 25), pack3(-25, -25, -25), -100),
         "extremes, negative x"),
        ((pack3(1, 0, 0), pack3(5, 5, 5), -100), "constant outer"),
        ((pack3(0, 1, 0), pack3(0, 0, 1), 10), "identity outer, x^2"),
        ((pack3(0, 0, 1), pack3(0, 1, 0), -7), "x^2 of identity"),
        ((pack3(-3, 2, -1), pack3(4, -5, 6), 0), "at x = 0"),
        ((pack3(2, 0, -1), pack3(-1, 0, 1), 99), "near bound"),
        ((-1, pack3(1, 1, 1), 0), "REFUSAL: P packing"),
        ((pack3(1, 1, 1), 132651, 0), "REFUSAL: Q packing"),
        ((pack3(1, 1, 1), pack3(1, 1, 1), 101), "REFUSAL: x"),
    ],
    "compose_lin": [
        ((pack3(0, 0, 1), 2, 1), "(2x + 1)^2"),
        ((pack3(0, 0, 1), 0, 5), "constant inner: P(5) = 25"),
        ((pack3(25, 25, 25), 25, 25), "extremes"),
        ((pack3(25, 25, 25), -25, -25), "extremes, negative"),
        ((pack3(-25, -25, -25), 25, -25), "mixed extremes"),
        ((pack3(1, 2, 3), -1, 0), "inner -x"),
        ((pack3(1, 2, 3), 1, -25), "shift by -25"),
        ((pack3(0, 1, 0), 25, 25), "identity outer at bound"),
        ((pack3(7, 0, 0), -25, 25), "constant outer"),
        ((-1, 1, 1), "REFUSAL: packing"),
        ((pack3(1, 1, 1), 26, 0), "REFUSAL: m"),
        ((pack3(1, 1, 1), 0, -26), "REFUSAL: t"),
    ],
    "lin_inverse": [
        ((2, 3), "alpha 1/2, beta -3/2"),
        ((0, 5), "REFUSAL: constant function"),
        ((-4, 0), "alpha -1/4, beta 0"),
        ((1, 0), "identity"),
        ((-1, 1000), "alpha -1, beta 1000"),
        ((1000, -1000), "corner"),
        ((7, 3), "alpha 1/7, beta -3/7"),
        ((-7, -3), "alpha -1/7, beta -3/7"),
        ((1000, 1000), "corner, beta -1"),
        ((-1000, 0), "alpha -1/1000"),
        ((1001, 0), "REFUSAL: m out of domain"),
        ((1, 1001), "REFUSAL: t out of domain"),
    ],
    "rat_pow": [
        ((2, 3, 2), "(2/3)^2 = 4/9"),
        ((2, 3, -2), "(2/3)^-2 = 9/4"),
        ((100, 1, 6), "NOT REPRESENTABLE: 10^12"),
        ((0, 5, 0), "0^0 := 1"),
        ((0, 5, -1), "REFUSAL: reciprocal of zero"),
        ((0, 5, 3), "0^3 = 0"),
        ((-2, 3, 3), "-8/27"),
        ((-2, 3, -3), "-27/8"),
        ((5, -5, 2), "(-1)^2 = 1, sign in denominator"),
        ((100, 100, 6), "reduces to 1 (reduction before the bound)"),
        ((99, 100, 6), "NOT REPRESENTABLE after reduction"),
        ((1, 100, 6), "NOT REPRESENTABLE: 1/10^12"),
        ((10, 10, -6), "1 either way"),
        ((-100, -100, -6), "1, both negative"),
        ((3, 7, 0), "e = 0 -> 1"),
        ((1, 1, 6), "1^6"),
        ((50, 100, 3), "(1/2)^3 after reduction of the power"),
        ((5, 0, 2), "REFUSAL: d = 0"),
        ((2, 3, 7), "REFUSAL: e out of domain"),
        ((101, 1, 1), "REFUSAL: n out of domain"),
    ],
    "log_exact": [
        ((1024, 2), "2^10"),
        ((1000, 10), "not a power of 10"),
        ((1, 7), "log = 0"),
        ((10, 1), "REFUSAL: base 1"),
        ((10 ** 15, 10), "10^15 at domain top"),
        ((10 ** 15 - 1, 10), "just under 10^15: no exact log"),
        ((2 ** 49, 2), "2^49"),
        ((999983, 999983), "prime base, e = 1"),
        ((10 ** 6, 10 ** 6), "e = 1 at base bound"),
        ((5, 10 ** 6), "base larger than value: no exact log"),
        ((3 ** 30, 3), "3^30"),
        ((2, 2), "e = 1"),
        ((999999999999999, 999983), "near top, no exact log"),
        ((64, 4), "4^3"),
        ((64, 8), "8^2"),
        ((0, 2), "REFUSAL: v < 1"),
        ((100, 10 ** 6 + 1), "REFUSAL: base out of domain"),
    ],
    "abs_val": [
        ((-10 ** 15,), "domain bottom"),
        ((10 ** 15,), "domain top"),
        ((0,), "zero"),
        ((-1,), "-1"),
        ((123456789012345,), "mid-range"),
        ((10 ** 15 + 1,), "REFUSAL: above domain"),
        ((-(10 ** 15) - 1,), "REFUSAL: below domain"),
    ],
    "sign_trit": [
        ((-7,), "negative"),
        ((0,), "zero"),
        ((42,), "positive"),
        ((-10 ** 15,), "domain bottom"),
        ((10 ** 15,), "domain top"),
        ((10 ** 15 + 1,), "REFUSAL: above domain"),
    ],
    "piecewise_eval": [
        ((-6,), "left branch, just outside the seam"),
        ((-5,), "seam: middle branch"),
        ((-4,), "middle, just inside"),
        ((4,), "middle, just inside"),
        ((5,), "seam: middle branch"),
        ((6,), "right branch, just outside"),
        ((0,), "middle at 0"),
        ((-1000000,), "left at domain bound"),
        ((1000000,), "right at domain bound"),
        ((-100,), "left branch"),
        ((100,), "right branch"),
        ((1000001,), "REFUSAL: above domain"),
        ((-1000001,), "REFUSAL: below domain"),
    ],
    "arith_nth": [
        ((3, 5, 10), "basic"),
        ((7, 0, 999), "constant sequence"),
        ((3, 5, 0), "REFUSAL: n < 1"),
        ((-1000000, -1000000, 1000000), "domain corner, ~-10^12"),
        ((1000000, 1000000, 1), "n = 1 -> a1"),
        ((0, -999999, 1000000), "large negative drift"),
        ((5, -5, 3), "crossing zero"),
        ((1, 1, 1000001), "REFUSAL: n out of domain"),
        ((1000001, 0, 1), "REFUSAL: a1 out of domain"),
    ],
    "arith_sum": [
        ((3, 5, 10), "basic, even n"),
        ((1, 1, 100), "the schoolroom sum 5050"),
        ((1, 1, 99), "odd n"),
        ((3, 5, 0), "REFUSAL: n < 1"),
        ((1000000, 1000000, 1000000), "domain corner"),
        ((-1000000, 1000000, 999999), "odd n, cancelling drift"),
        ((5, -5, 3), "small odd"),
        ((0, 0, 1000000), "all zeros"),
        ((-7, 13, 1000000), "even n, mixed signs"),
        ((1, 0, 1000001), "REFUSAL: n out of domain"),
    ],
    "geo_nth": [
        ((2, 3, 5), "basic"),
        ((1, 10, 20), "NOT REPRESENTABLE: 10^19"),
        ((9, 0, 2), "r = 0: later terms are 0"),
        ((2, 3, 65), "REFUSAL: n > 64"),
        ((1, -2, 64), "NOT REPRESENTABLE: 2^63"),
        ((1000000, 1000, 3), "10^12"),
        ((1000000, 1000, 6), "NOT REPRESENTABLE at term 6"),
        ((5, -1, 64), "alternating, term -5"),
        ((5, -1, 63), "alternating, term +5"),
        ((0, 999, 64), "a1 = 0"),
        ((1000000, 1, 64), "r = 1"),
        ((-1000000, -1000, 2), "signs: +10^9"),
        ((1, 10, 19), "10^18 exactly: representable"),
        ((7, 3, 1), "n = 1 -> a1"),
    ],
    "geo_sum": [
        ((1, 2, 10), "1023"),
        ((5, 1, 64), "r = 1 case: 320"),
        ((1, 10, 20), "NOT REPRESENTABLE: a term passes"),
        ((1, 2, 0), "REFUSAL: n < 1"),
        ((3, -2, 6), "alternating sum -63"),
        ((1000000, 1000, 5), "terms fit, partial sum passes"),
        ((1000000, 1000, 4), "fits: sum 1001001001000000"),
        ((1, -1, 64), "alternating to 0"),
        ((1, -1, 63), "alternating to 1"),
        ((2, 0, 5), "r = 0: sum is a1"),
        ((0, 1000, 64), "a1 = 0"),
        ((-3, 3, 7), "negative ratio growth"),
        ((999999, -1000, 3), "mixed extremes"),
    ],
    "factor_check": [
        ((pack3(2, -3, 1), 1, 1, 2), "PROVEN: x^2 - 3x + 2"),
        ((pack3(3, -3, 1), 1, 1, 2), "witness 0: constant 3 vs 2"),
        ((pack3(2, -2, 1), 1, 1, 2), "witness 1: -2 vs -3"),
        ((pack3(2, -3, 2), 1, 1, 2), "witness 2: 2 vs 1"),
        ((pack3(0, 0, 0), 0, 5, 7), "PROVEN: 0 = 0*(x-5)(x-7)"),
        ((pack3(-4, 6, -2), -2, 1, 2), "PROVEN with c = -2"),
        ((pack3(-25, -25, -25), 100, 100, 100),
         "witness 0: huge claim vs small P"),
        ((pack3(25, 0, 0), 5, 0, -5),
         "witness 0: expansion constant 0 vs 25"),
        ((pack3(0, 25, 5), 5, 0, -5), "PROVEN: 5x^2 + 25x"),
        ((pack3(2, -3, 1), 1, 2, 1), "PROVEN: roots commuted"),
        ((pack3(2, -3, 1), -1, -1, -2),
         "witness 0: c = -1 flips the constant"),
        ((-1, 1, 1, 2), "REFUSAL: packing"),
        ((pack3(2, -3, 1), 101, 1, 2), "REFUSAL: c out of domain"),
        ((pack3(2, -3, 1), 1, 1, 101), "REFUSAL: r2 out of domain"),
    ],
    "poly_identical": [
        ((pack3(2, -3, 1), pack3(2, -3, 1)), "PROVEN: same"),
        ((pack3(0, 0, 0), pack3(0, -1, 1)),
         "witness 2: agree at 0 and 1, differ at 2"),
        ((pack3(1, -25, -25), pack3(-25, -25, -25)),
         "witness 0: constants differ"),
        ((pack3(0, 1, 0), pack3(0, 0, 0)), "witness 1: x vs 0"),
        ((pack3(25, 25, 25), pack3(25, 25, 25)), "PROVEN: extremes"),
        ((pack3(-25, 0, 25), pack3(-25, 0, 25)), "PROVEN: sparse"),
        ((pack3(0, 0, 1), pack3(0, 1, 0)), "witness 1: x^2 vs x"),
        ((-1, pack3(0, 0, 0)), "REFUSAL: first packing"),
        ((pack3(0, 0, 0), 132651), "REFUSAL: second packing"),
    ],
}

ORACLES = {
    "poly_eval": oracle_poly_eval, "poly_add": oracle_poly_add,
    "poly_mul": oracle_poly_mul, "quad_solve": oracle_quad_solve,
    "compose_eval": oracle_compose_eval,
    "compose_lin": oracle_compose_lin,
    "lin_inverse": oracle_lin_inverse, "rat_pow": oracle_rat_pow,
    "log_exact": oracle_log_exact, "abs_val": oracle_abs_val,
    "sign_trit": oracle_sign_trit,
    "piecewise_eval": oracle_piecewise_eval,
    "arith_nth": oracle_arith_nth, "arith_sum": oracle_arith_sum,
    "geo_nth": oracle_geo_nth, "geo_sum": oracle_geo_sum,
    "factor_check": oracle_factor_check,
    "poly_identical": oracle_poly_identical,
}

LESSON_OF = {  # program -> (lesson number, lesson title)
    "poly_eval": (1, "polynomials: evaluation"),
    "poly_add": (1, "polynomials: addition"),
    "poly_mul": (1, "polynomials: multiplication"),
    "quad_solve": (2, "quadratic solving (discriminant cases)"),
    "compose_eval": (3, "composition: evaluation"),
    "compose_lin": (3, "composition: with a linear inner function"),
    "lin_inverse": (3, "inverse of a linear function"),
    "rat_pow": (4, "exact rational powers"),
    "log_exact": (4, "exact integer logarithm"),
    "abs_val": (5, "absolute value"),
    "sign_trit": (5, "sign as a trit"),
    "piecewise_eval": (5, "piecewise evaluation"),
    "arith_nth": (6, "arithmetic sequences: nth term"),
    "arith_sum": (6, "arithmetic sequences: partial sums"),
    "geo_nth": (6, "geometric sequences: nth term"),
    "geo_sum": (6, "geometric sequences: partial sums"),
    "factor_check": (7, "factorization checking"),
    "poly_identical": (7, "polynomial identity checking"),
}
PROGRAM_ORDER = ["poly_eval", "poly_add", "poly_mul", "quad_solve",
                 "compose_eval", "compose_lin", "lin_inverse",
                 "rat_pow", "log_exact", "abs_val", "sign_trit",
                 "piecewise_eval", "arith_nth", "arith_sum",
                 "geo_nth", "geo_sum", "factor_check",
                 "poly_identical"]


def golden_path(prog):
    return GOLDENS_DIR / f"{prog}.goldens.json"


def gen_goldens():
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    for prog in PROGRAM_ORDER:
        cases = [{"args": list(args), "note": note,
                  "expected": ORACLES[prog](*args)}
                 for args, note in CASES[prog]]
        doc = {"program": prog, "lesson": LESSON_OF[prog][1],
               "batch": BATCH_LABEL, "oracle": ORACLE_NAME,
               "oracle_detail": "CPython integers; math.isqrt; "
                                "fractions.Fraction",
               "convention": "result = payload * 8 + status "
                             "(0 ok/proven, 1 refused, 2 no exact "
                             "answer, 3 double root, 4 not "
                             "representable, 5 two irrational "
                             "roots, 6 decided-negative)",
               "cases": cases}
        golden_path(prog).write_text(json.dumps(doc, indent=1) + "\n")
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
    """SHA-256 of every store file outside this module (and
    outside provenance.json, which is append-only and checked
    separately: pre-existing nodes must be unchanged). The
    batch must leave every one of these byte-identical.
    __pycache__ directories are interpreter debris, excluded."""
    out = {}
    for p in sorted(STORE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO).as_posix()
        if rel.startswith("store/modules/algebra-batch-2/"):
            continue
        if rel == "store/provenance.json":
            continue
        if "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        out[rel] = sha256(p.read_bytes())
    return out


def batch_file():
    """The batch record file: written once, static content (the
    registration summary); per-lesson outcomes live in the
    per-lesson records, never in this file, so its hash is
    stable from the first registration. Its DAG node carries
    the module's depends_on as parents — the dependency edges
    are in the graph, not just in the manifest."""
    existing = sorted(RECORDS_DIR.glob("curriculum-algebra-batch-2-*.json"))
    if existing:
        return existing[0]
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    today = _date.today().isoformat()
    doc = {"tool": "store/modules/algebra-batch-2/gate.py",
           "date": today, "kind": "curriculum-batch",
           "batch": BATCH_LABEL,
           "module": "store/modules/algebra-batch-2",
           "manifest": "store/modules/algebra-batch-2/MANIFEST.json",
           "registration": "store/modules/algebra-batch-2/"
                           "REGISTRATION.md (committed before any "
                           "lesson result)",
           "gate": "adopt iff compile exit 0 AND 0 mismatches vs "
                   "the python-int/Fraction oracle over the full "
                   "golden set on rust-wasm + rust-rustflag + "
                   "pure-run, AND the written file re-verifies "
                   "identically; module legs: injection and pull "
                   "(REGISTRATION.md)",
           "teacher_channel": TEACHER_CHANNEL, "oracle": ORACLE_NAME,
           "depends_on": DEPENDS_ON,
           "programs": PROGRAM_ORDER,
           "lessons": {str(n): t for n, t in sorted(
               {v[0]: v[1] for v in LESSON_OF.values()}.items())}}
    p = RECORDS_DIR / f"curriculum-algebra-batch-2-{today}.json"
    p.write_text(json.dumps(doc, indent=1) + "\n")
    return p


def adopt(prog, omnic):
    today = _date.today().isoformat()
    src = MODULE_DIR / f"{prog}.omni"
    cases = load_goldens(prog)
    lesson_no, lesson_title = LESSON_OF[prog]
    record = {"tool": "store/modules/algebra-batch-2/gate.py",
              "date": today, "kind": "curriculum-lesson-adoption",
              "batch": BATCH_LABEL, "lesson": lesson_no,
              "lesson_title": lesson_title, "program": prog,
              "teacher_channel": TEACHER_CHANNEL,
              "oracle": ORACLE_NAME,
              "source_file": f"store/modules/algebra-batch-2/{prog}.omni",
              "source_sha256": sha256(src.read_bytes()),
              "golden_file": f"store/modules/algebra-batch-2/"
                             f"goldens/{prog}.goldens.json",
              "golden_cases": len(cases)}

    ok, msg = provenance_verify()
    record["precondition_provenance"] = {"pass": ok, "summary": msg}
    if not ok:
        record["verdict"] = "ABORT: provenance DAG does not verify"
        print(json.dumps(record, indent=1))
        return 2

    dag_path = STORE_DIR / "provenance.json"
    dag_before = dag_path.read_bytes()
    dag = json.loads(dag_before)
    ids = {a["id"] for a in dag["artifacts"]}
    lesson_id = f"lesson-{prog}"
    if lesson_id in ids:
        record["verdict"] = "ABORT: already adopted"
        print(json.dumps(record, indent=1))
        return 2
    missing = [d for d in DEPENDS_ON if d not in ids]
    if missing:
        record["verdict"] = f"ABORT: depends_on nodes missing: {missing}"
        print(json.dumps(record, indent=1))
        return 2
    # Attempts are numbered and every attempt is registered
    # (batch 1's frac_norm precedent).
    base_rec_id = f"curriculum-{prog}-record"
    attempt = 1
    rec_id = base_rec_id
    while rec_id in ids:
        attempt += 1
        rec_id = f"{base_rec_id}-a{attempt}"
    record["attempt"] = attempt

    comp = omnic.compile(src, Path(f"/tmp/curr2-{prog}-{os.getpid()}.omni_bc"))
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

    # -- Write the record, append the DAG nodes. ----------------
    bfile = batch_file()
    suffix = "" if attempt == 1 else f"-a{attempt}"
    rec_file = RECORDS_DIR / f"curriculum-{prog}-{today}{suffix}.json"
    rec_file.write_text(json.dumps(record, indent=1) + "\n")

    if BATCH_ID not in ids:
        dag["artifacts"].append({
            "artifact": {"file": "store/modules/algebra-batch-2/"
                                 f"records/{bfile.name}"},
            "id": BATCH_ID, "kind": "curriculum-batch-record",
            "parents": list(DEPENDS_ON),
            "produced_by": {"date": today, "run": BATCH_LABEL,
                            "tool": "store/modules/algebra-batch-2/"
                                    "gate.py"},
            "sha256": sha256(bfile.read_bytes())})
    dag["artifacts"].append({
        "artifact": {"file": "store/modules/algebra-batch-2/"
                             f"records/{rec_file.name}"},
        "id": rec_id, "kind": "curriculum-record",
        "parents": [BATCH_ID],
        "produced_by": {"date": today, "run": BATCH_LABEL,
                        "tool": "store/modules/algebra-batch-2/"
                                "gate.py"},
        "sha256": sha256(rec_file.read_bytes()),
        "verdict": {"reading": record["verdict"],
                    "golden_cases": len(cases),
                    "routes": list(ROUTES)}})
    if adopted:
        dag["artifacts"].append({
            "artifact": {"file": "store/modules/algebra-batch-2/"
                                 f"{prog}.omni"},
            "id": lesson_id, "kind": "lesson",
            "parents": [rec_id],
            "produced_by": {"date": today, "run": BATCH_LABEL,
                            "tool": "store/modules/algebra-batch-2/"
                                    "gate.py"},
            "sha256": sha256(src.read_bytes()),
            "lesson": {"batch": BATCH_LABEL, "lesson": lesson_no,
                       "title": lesson_title,
                       "teacher_channel": TEACHER_CHANNEL,
                       "oracle": ORACLE_NAME}})
    dag_path.write_text(json.dumps(dag, indent=1) + "\n")

    def rollback():
        dag_path.write_bytes(dag_before)
        if rec_file.exists():
            rec_file.unlink()

    if adopted:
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
        dag_path.write_bytes(dag_before)
        print(f"adopt: {prog}: ABORT: DAG verify failed after "
              f"registering a rejection ({msg2}); DAG restored, "
              f"record file kept as unregistered evidence")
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
        adopted = []
        for a in dag["artifacts"]:
            if a["kind"] == "lesson" and a["id"].startswith("lesson-") \
                    and a["artifact"].get("file", "").startswith(
                        "store/modules/algebra-batch-2/"):
                adopted.append(a["id"][len("lesson-"):])
        bad = 0
        for prog in sorted(adopted):
            cases = load_goldens(prog)
            rep = run_goldens(MODULE_DIR / f"{prog}.omni", cases)
            stat = "PASS" if routes_pass(rep) else "FAIL"
            if stat == "FAIL":
                bad += 1
            print(f"verify {prog}: {stat} "
                  f"({len(cases)} cases x {len(ROUTES)} routes)")
        return 1 if bad else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
