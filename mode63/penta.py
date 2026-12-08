#!/usr/bin/env python3
"""PENTA — the five-sensor capability task (Omni Mind, 2026-12-03).

One size up from QUAD (neuron growth, 2026-12-03), under the same
discipline: the task, the control's obstruction, the candidate's
construction, and the adoption gate are all frozen in a
pre-registration (penta-run-2026-12-03/PREREGISTRATION.md)
committed before any suite or route verification ran. This module
is the experiment harness. It defines:

  * PENTA — a 5-sensor classification task (262 cases, generated
    deterministically below), in QUAD's exact idiom and grammar:
    label +1 (fault) iff at least two sensors read >= 8.
  * Exact Python simulations of the two topologies under test:
    the CONTROL — the adopted mlp7 topology (six pair hinges over
    (x0..x3) plus a global hinge; x4 unseen) — and MLP11, the
    full-coverage candidate (all ten pair hinges over five
    sensors plus a global hinge; programs/mlp11.omni).
  * The standing v5 tuner, via neurongrowth.run_v5_general — the
    port whose fidelity to population.run_population_v5 was
    proven in the neuron-growth increment (population.py itself
    is not modified; nothing in this module touches the tuner).
  * Omnic route verification for a program variant at a theta:
    the three sound routes (rust-wasm / rust-rustflag / pure-run)
    must reproduce the simulation exactly on every case; the
    defective default rust `run` route — which silently zeroes
    every CLI argument beyond the third (isolated in the
    neuron-growth increment) — must match the simulation with
    x3 := 0 AND x4 := 0 on every case. PENTA takes five
    arguments, so two of them fall under the defect.

Usage:
  python3 penta.py --design-checks   # disclosed design-time
                                     # validations (sim only)
  python3 penta.py --fidelity        # v5 port spot control
  python3 penta.py --suite ARCH --out DIR   # v5 seeds 1..30
                                     # (ARCH: control5 | mlp11)
  python3 penta.py --verify-witness  # 4-route omnic check of the
                                     # constructed mlp11 witness
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import neurongrowth as ng
import tuner as _tuner_mod

RUN_DIR = ROOT / "penta-run-2026-12-03"


# =======================================================================
# The PENTA task (pre-registered; see PREREGISTRATION.md)
# =======================================================================
#
# Five sensors x0..x4, each in [-10, 10]. Label +1 (fault) iff at
# least two sensors read >= 8, else -1 — QUAD's rule with one more
# sensor. 262 cases in ten pattern families, generated
# deterministically. Grammar inherited from QUAD (and from the
# 18-case task before it): off-diagonal companions of a high
# sensor are 0, -10, or other highs; mid values (5/6/7) appear
# only on the full diagonal or in pairs/triples among themselves
# with 0 companions — never mixed with a high sensor off-diagonal
# (a lone 10 beside a 7 manufactures pair sums of 17 and breaks
# the pair-hinge physics; that was QUAD v1's fatal defect). In
# this grammar a pair sum >= 15 implies both members >= 8, which
# is what makes the task representable by pair-hinge sums at all;
# the implication is verified exhaustively by pair_sum_fact().

def penta_label(x):
    return 1 if sum(1 for v in x if v >= 8) >= 2 else -1


PAIRS5 = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4),
          (2, 3), (2, 4), (3, 4)]


def gen_penta():
    cases = []

    def add(x, fam):
        cases.append((tuple(x), penta_label(x), fam))

    # P1 — full diagonal (mid values live here).
    for v in (-10, -9, -8, -7, -6, 0, 5, 6, 7, 8, 9, 10):
        add((v, v, v, v, v), "P1-diagonal")
    # P2 — isolated pair at h, others 0.
    for (i, j) in PAIRS5:
        for h in (8, 9, 10):
            x = [0, 0, 0, 0, 0]
            x[i] = h
            x[j] = h
            add(x, "P2-isolated-pair")
    # P3 — single at h, others 0.
    for i in range(5):
        for h in (8, 9, 10):
            x = [0, 0, 0, 0, 0]
            x[i] = h
            add(x, "P3-single")
    # P4 — four at h, one at 0.
    for z in range(5):
        for h in (8, 9, 10):
            x = [h, h, h, h, h]
            x[z] = 0
            add(x, "P4-four-high")
    # P5 — mixed pair, others 0.
    for (i, j) in PAIRS5:
        for (lo, hi) in ((8, 9), (9, 10), (10, 8)):
            x = [0, 0, 0, 0, 0]
            x[i] = lo
            x[j] = hi
            add(x, "P5-mixed-pair")
    # P6 — two-pair patterns (distinct permutations).
    for pat in ((8, 8, 9, 9, 0), (10, 10, -10, -10, 0)):
        for x in sorted(set(itertools.permutations(pat))):
            add(x, "P6-two-pair")
    # P7 — single-vs-negative (distinct permutations).
    for x in sorted(set(itertools.permutations((10, -10, 0, 0, 0)))):
        add(x, "P7-single-vs-negative")
    # P8 — exactly three at h, others 0.
    for keep in itertools.combinations(range(5), 3):
        for h in (8, 9, 10):
            x = [0, 0, 0, 0, 0]
            for i in keep:
                x[i] = h
            add(x, "P8-triple")
    # P9 — pair with a negative companion (distinct permutations).
    for x in sorted(set(itertools.permutations((8, 8, -10, 0, 0)))):
        add(x, "P9-pair-plus-negative")
    # P10 — sub-threshold pairs/triples of 7s (distinct
    # permutations); label -1, pair sums exactly 14.
    for pat in ((7, 7, 0, 0, 0), (7, 7, 7, 0, 0)):
        for x in sorted(set(itertools.permutations(pat))):
            add(x, "P10-subthreshold-sevens")
    return cases


PENTA = gen_penta()
assert len(PENTA) == 262, len(PENTA)
assert len({x for (x, _l, _f) in PENTA}) == 262, "duplicate cases"
DATASET5 = [(x, lab) for (x, lab, _fam) in PENTA]


def control_lower_bound5():
    """Exact error floor for ANY function of (x0, x1, x2, x3)
    alone (the mlp7 topology's visible set; x4 unseen): group
    cases by the visible 4-tuple; a group carrying both labels
    forces min(#pos, #neg) errors."""
    groups = defaultdict(list)
    for (x, lab, _fam) in PENTA:
        groups[x[:4]].append(lab)
    lb = 0
    mixed = 0
    for labs in groups.values():
        p, n = labs.count(1), labs.count(-1)
        if p and n:
            lb += min(p, n)
            mixed += 1
    return lb, mixed


def pair_sum_fact():
    """The pair-hinge lemma over PENTA's grammar, verified
    exhaustively: for every case and every pair, (xi + xj >= 15)
    iff (xi >= 8 and xj >= 8). Returns the violation count."""
    bad = 0
    for (x, _lab, _fam) in PENTA:
        for (i, j) in PAIRS5:
            if (x[i] + x[j] >= 15) != (x[i] >= 8 and x[j] >= 8):
                bad += 1
    return bad


# =======================================================================
# Architecture simulations (mirror the .omni programs exactly)
# =======================================================================

def sim_mlp11(x, th):
    a = [ng._clamp(v) for v in x]
    bs, bq, t = th[:10], th[10], th[11]
    score = sum(ng._relu(a[i] + a[j] + b)
                for (i, j), b in zip(PAIRS5, bs))
    score += ng._relu(sum(a) + bq) + t
    return ng._sign(score), score


def sim_control5(x, th):
    """The adopted mlp7 topology on the visible 4-tuple; x4 is
    unseen — literally ng.sim_mlp7 over (x0, x1, x2, x3)."""
    return ng.sim_mlp7(x[:4], th)


BOUNDS_MLP11 = [(-16, 0)] * 10 + [(-40, 0)] + [(-12, 0)]
BOUNDS_CONTROL5 = list(ng.BOUNDS_MLP7)

REF_THETA_MLP11 = (-14,) * 10 + (-35, -3)
WITNESS_MLP11 = (-14,) * 10 + (-35, -1)
MLP7_ADOPTED = (-14, -14, -14, -14, -14, -14, -28, -1)

ARCHS5 = {
    "control5": {"bounds": BOUNDS_CONTROL5, "sim": sim_control5,
                 "program": None},
    "mlp11": {"bounds": BOUNDS_MLP11, "sim": sim_mlp11,
              "program": "mlp11"},
}


def _make_eval5(sim_fn):
    """make_eval over DATASET5 (ng.make_eval is bound to
    DATASET4; this is the same body over the PENTA set)."""
    def ev(theta, margin_cap=ng.MARGIN_CAP):
        errors = []
        margin = 0
        cases = []
        for (x, label) in DATASET5:
            y, score = sim_fn(x, theta)
            cases.append((x, label, y, score))
            if y != label:
                errors.append((x, label, y))
            else:
                margin += _tuner_mod._margin_contrib(
                    score, margin_cap)
        return len(errors), margin, errors, cases
    return ev


def sim_receipts5(sim_fn, theta):
    e, m, _errs, cases = _make_eval5(sim_fn)(theta)
    return {"errors": e, "margin": m,
            "min_signed_score": min(lab * s for (_x, lab, _y, s)
                                    in cases),
            "min_positive_score": min(s for (_x, lab, _y, s)
                                      in cases if lab == 1),
            "max_negative_score": max(s for (_x, lab, _y, s)
                                      in cases if lab == -1)}


# =======================================================================
# Program variant at a theta (asserted literal substitution, the
# neurongrowth.variant_text pattern)
# =======================================================================

def variant_text_mlp11(theta, base_text=None):
    # base_text: the SEED program text (see
    # neurongrowth.variant_text; BL-34 claim 1.8).
    base = base_text if base_text is not None else \
        (ROOT / "programs" / "mlp11.omni").read_text()
    th = [int(v) for v in theta]
    lines = [("h0", "a0, a1"), ("h1", "a0, a2"), ("h2", "a0, a3"),
             ("h3", "a0, a4"), ("h4", "a1, a2"), ("h5", "a1, a3"),
             ("h6", "a1, a4"), ("h7", "a2, a3"), ("h8", "a2, a4"),
             ("h9", "a3, a4")]
    for (var, args), b in zip(lines, th[:10]):
        base = ng._sub_once(
            base, f"let {var}: i64 = neuron({args}, -14);",
            f"let {var}: i64 = neuron({args}, {b});")
    base = ng._sub_once(
        base, "let hg: i64 = neuron5(a0, a1, a2, a3, a4, -35);",
        f"let hg: i64 = neuron5(a0, a1, a2, a3, a4, {th[10]});")
    base = ng._sub_once(
        base,
        "h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7 + h8 + h9 + hg + (-3)",
        f"h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7 + h8 + h9 + hg "
        f"+ ({th[11]})")
    return base


# =======================================================================
# Route verification — the construction registration's leg (b) for
# a 5-argument program: the three sound routes reproduce the
# simulation (and hence the label) exactly; the defective default
# `run` route matches the simulation with x3 := 0 AND x4 := 0
# (every argument past the third is zeroed by that route).
# =======================================================================

def verify_routes5(path, theta, sim_fn=sim_mlp11):
    out = {}
    for route in ng.ROUTES:
        bad = []
        for (x, label) in DATASET5:
            r = ng.run_route(route, Path(path), list(x))
            if r["exit"] != 0 or r["value"] is None:
                bad.append({"case": list(x), "label": label,
                            "fault": "exit/value", "got": r})
                continue
            y, s = ng.unpack(r["value"])
            if route == "rust-run":
                ey, es = sim_fn((x[0], x[1], x[2], 0, 0), theta)
            else:
                ey, es = sim_fn(x, theta)
            es = max(-50, min(50, es))
            if y != ey or s != es or (route != "rust-run"
                                      and y != label):
                bad.append({"case": list(x), "label": label,
                            "got": [y, s], "expected": [ey, es]})
        out[route] = {
            "cases": len(DATASET5), "mismatches": bad,
            "basis": ("sim(x3:=0, x4:=0) — the defective route, "
                      "per the isolated argument defect"
                      if route == "rust-run" else
                      "simulation + label, exact")}
    return out


def routes_pass5(rep):
    return all(len(r["mismatches"]) == 0 for r in rep.values())


# =======================================================================
# Suite runner (standing v5 configuration, seeds 1..30, budget 1000
# — via the proven port, population.py untouched)
# =======================================================================

def run_suite5(arch, outdir, seeds=range(1, 31), max_evals=1000):
    spec = ARCHS5[arch]
    ev = _make_eval5(spec["sim"])
    dfn = ng.make_d(ev)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for s in seeds:
        rec = ng.run_v5_general(s, spec["bounds"], ev, dfn,
                                max_evals=max_evals, statekey=True)
        (out / f"seed{s:02d}.json").write_text(
            json.dumps(rec, indent=1, sort_keys=True))
        summary.append({"seed": s, "pass": rec["pass"],
                        "best_errors": rec["best_errors"],
                        "best_margin": rec["best_margin"],
                        "best_theta": rec["best_theta"],
                        "evals": rec["evals"]})
        print(f"[{arch}] seed {s}: pass={rec['pass']} "
              f"errors={rec['best_errors']} "
              f"margin={rec['best_margin']} evals={rec['evals']}",
              flush=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True))
    return summary


# =======================================================================
# Design-time validations (disclosed; simulation only — no tuner,
# no routes; they validate the task design and the derivation's
# arithmetic, exactly as QUAD's SS1.5 validations did)
# =======================================================================

def design_checks():
    fams = defaultdict(lambda: [0, 0])
    for (_x, lab, fam) in PENTA:
        fams[fam][0] += 1
        fams[fam][1] += (1 if lab == 1 else 0)
    rec = {
        "cases": len(PENTA),
        "positives": sum(1 for (_x, l, _f) in PENTA if l == 1),
        "negatives": sum(1 for (_x, l, _f) in PENTA if l == -1),
        "families": {k: {"cases": v[0], "positives": v[1]}
                     for k, v in sorted(fams.items())},
        "pair_sum_fact_violations": pair_sum_fact(),
        "control_lower_bound": control_lower_bound5(),
        "witness_theta": list(WITNESS_MLP11),
        "witness_receipts": sim_receipts5(sim_mlp11, WITNESS_MLP11),
        "reference_theta": list(REF_THETA_MLP11),
        "reference_receipts": sim_receipts5(sim_mlp11,
                                            REF_THETA_MLP11),
        "mlp7_adopted_theta_on_penta":
            sim_receipts5(sim_control5, MLP7_ADOPTED),
        "examples_at_reference": {},
    }
    for x in [(9, 9, 9, 9, 9), (0, 0, 0, 0, 0), (10, 0, 0, 0, 0),
              (5, 5, 5, 5, 5), (8, 8, 8, 8, 8)]:
        y, s = sim_mlp11(x, REF_THETA_MLP11)
        packed = (y + 1) * 200 + (max(-50, min(50, s)) + 50)
        rec["examples_at_reference"][str(x)] = {
            "packed": packed, "y": y, "score": s}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design-checks", action="store_true")
    ap.add_argument("--fidelity", nargs="*", type=int)
    ap.add_argument("--suite", choices=list(ARCHS5))
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify-witness", action="store_true")
    args = ap.parse_args()

    if args.design_checks:
        print(json.dumps(design_checks(), indent=1))
    if args.fidelity is not None:
        seeds = args.fidelity or [1, 30]
        ok = ng.fidelity(seeds)
        print("FIDELITY:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.suite:
        out = args.out or str(RUN_DIR / args.suite)
        run_suite5(args.suite, out)
    if args.verify_witness:
        import tempfile
        text = variant_text_mlp11(WITNESS_MLP11)
        with tempfile.TemporaryDirectory(
                prefix="penta-witness-") as td:
            cand = Path(td) / "mlp11.omni"
            cand.write_text(text)
            rep = verify_routes5(cand, WITNESS_MLP11)
        for route, r in rep.items():
            print(f"{route}: {r['cases']} cases, "
                  f"{len(r['mismatches'])} mismatches")
            for bad in r["mismatches"][:5]:
                print("   ", bad)
        print("WITNESS ROUTES:", "PASS" if routes_pass5(rep)
              else "FAIL")


if __name__ == "__main__":
    main()
