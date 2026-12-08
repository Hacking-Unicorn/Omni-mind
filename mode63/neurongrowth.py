#!/usr/bin/env python3
"""Neuron growth for Omni Mind (2026-12-03) — wider/deeper programs.

Caleb's directive: grow Mind's neural repertoire beyond the adopted
3-neuron MLP (programs/mlp.omni). This module is the experiment
harness. It defines:

  * QUAD — a harder 4-sensor classification task (80 cases,
    generated deterministically below), pre-registered in
    ~/workspace/omni-mind-neuron-growth-results-2026-12-03.md
    before any tuning ran.
  * Exact Python simulations of the four architectures under test
    (the 3-neuron control topology and the three new programs
    programs/mlp5.omni, programs/mlp7.omni, programs/mlp2l.omni),
    mirroring the .omni semantics line for line (input clamp
    [-10, 10], ReLU pair detectors, summed score, sign output).
  * run_v5_general — a parameterized port of the STANDING tuner,
    population.run_population_v5 (population v5, adopted
    2026-12-03, configuration frozen). population.py itself is not
    modified; the port takes (bounds, eval_fn, d_fn) as parameters
    and is otherwise the v5 body verbatim. Its fidelity is proven
    by the --fidelity control: on the original mlp task it must
    reproduce the stored v5 campaign records exactly.
  * Omnic verification helpers: a program variant at a given theta
    is run over a full case set on the same four routes mlp3 was
    verified on (Rust run / Rust run-wasm / Rust run --rust /
    Pure run), requiring exact agreement with the simulation.

Usage:
  python3 neurongrowth.py --fidelity [seeds...]   # port control
  python3 neurongrowth.py --probe ARCH            # design-time
                                                  # representability
                                                  # probe (NOT the
                                                  # v5 tuner)
  python3 neurongrowth.py --suite ARCH --out DIR  # v5 seeds 1..30
  python3 neurongrowth.py --verify ARCH THETA...  # 4-route omnic
                                                  # check on QUAD
  python3 neurongrowth.py --verify-mlp3           # non-regression:
                                                  # mlp.omni 0/18
                                                  # on four routes
"""
import argparse
import itertools
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from tuner import (CMAESWithMargin, eval_mlp_sim, latin_hypercube,
                   simulate_mlp)
import population as pop
from population import (PopulationCMAES, MU, LAM, WARM_K, SIGMA0,
                        ALPHA, MARGIN_CAP, RESTART_G, RESTART_W,
                        RESTART_F, RESTART_MIN_REMAINING,
                        V4_SIGMA_MULT, V4_POP_MULT, _v4_regime,
                        CENSUS_STALLS, DEEP_RIM)

import tuner as _tuner_mod


# =======================================================================
# The QUAD task (pre-registered; see the results report)
# =======================================================================
#
# Four sensors x0..x3. Label +1 (fault) iff at least two sensors
# read >= 8, else -1 — the mlp3 task's rule with one more sensor.
# 96 cases in seven pattern families, generated deterministically.
# The mlp3 architecture sees only (x0, x1, x2): some case pairs are
# identical on the visible triple with opposite labels, so NO
# 3-neuron theta can reach 0 errors on QUAD (control_lower_bound).
#
# Grammar (inherited from the 18-case task): off-diagonal
# companions of a high sensor are 0 or other highs; mid values
# (5/6/7) appear only on the full diagonal. DESIGN HISTORY: QUAD
# v1 (80 cases) additionally had three mid-companion families —
# pair+5, one-high+three-5s, and split (8,8,5,5)/(8,5,5,5)
# patterns. The design-time probe plus an averaging argument
# (summed over rotations, an isolated pair-at-8 can outscore a
# lone-10-with-5s pattern by at most 6 evidence units where 12
# are needed) showed v1 is IMPOSSIBLE for the pair-hinge family —
# a lone sensor at 10 paired with 5s manufactures three pair
# sums of 15, out-evidencing genuine pairs. v1 was softened ONCE,
# before any tuning, to the in-grammar families below; the full
# account is in the results report's pre-registration section.

def quad_label(x):
    return 1 if sum(1 for v in x if v >= 8) >= 2 else -1


PAIRS_ALL = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
PAIRS_MLP5 = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]


def gen_quad():
    cases = []

    def add(x, fam):
        cases.append((tuple(x), quad_label(x), fam))

    for v in (-10, -9, -8, -7, -6, 0, 5, 6, 7, 8, 9, 10):
        add((v, v, v, v), "D1-diagonal")
    for (i, j) in PAIRS_ALL:
        for h in (8, 9, 10):
            x = [0, 0, 0, 0]
            x[i] = h
            x[j] = h
            add(x, "D2-isolated-pair")
    for i in range(4):
        for h in (8, 9, 10):
            x = [0, 0, 0, 0]
            x[i] = h
            add(x, "D3-single")
    for z in range(4):
        for h in (8, 9, 10):
            x = [h, h, h, h]
            x[z] = 0
            add(x, "D4-triple")
    for (i, j) in PAIRS_ALL:
        for (lo, hi) in ((8, 9), (9, 10), (10, 8)):
            x = [0, 0, 0, 0]
            x[i] = lo
            x[j] = hi
            add(x, "D5-mixed-pair")
    for pat in ((8, 8, 9, 9), (10, 10, -10, -10)):
        for x in sorted(set(itertools.permutations(pat))):
            add(x, "D6-two-pair")
    for x in sorted(set(itertools.permutations((10, -10, 0, 0)))):
        add(x, "D7-single-vs-negative")
    return cases


QUAD = gen_quad()
assert len(QUAD) == 96, len(QUAD)
DATASET4 = [(x, lab) for (x, lab, _fam) in QUAD]


def control_lower_bound():
    """Exact error floor for ANY function of (x0, x1, x2) alone:
    group cases by the visible triple; a group carrying both
    labels forces min(#pos, #neg) errors."""
    groups = defaultdict(list)
    for (x, lab, _fam) in QUAD:
        groups[x[:3]].append(lab)
    lb = 0
    mixed = 0
    for labs in groups.values():
        p, n = labs.count(1), labs.count(-1)
        if p and n:
            lb += min(p, n)
            mixed += 1
    return lb, mixed


# =======================================================================
# Architecture simulations (mirror the .omni programs exactly)
# =======================================================================

def _clamp(v):
    return max(-10, min(10, v))


def _sign(s):
    return 1 if s > 0 else (-1 if s < 0 else 0)


def _relu(v):
    return v if v > 0 else 0


def sim_control(x, th):
    """The mlp3 topology on the visible triple; x3 is unseen."""
    return simulate_mlp(x[0], x[1], x[2], *th)


def sim_mlp5(x, th):
    a = [_clamp(v) for v in x]
    bs, t = th[:5], th[5]
    score = sum(_relu(a[i] + a[j] + b)
                for (i, j), b in zip(PAIRS_MLP5, bs)) + t
    return _sign(score), score


def sim_mlp7(x, th):
    a = [_clamp(v) for v in x]
    bs, bq, t = th[:6], th[6], th[7]
    score = sum(_relu(a[i] + a[j] + b)
                for (i, j), b in zip(PAIRS_ALL, bs))
    score += _relu(sum(a) + bq) + t
    return _sign(score), score


def sim_mlp2l(x, th):
    a = [_clamp(v) for v in x]
    b, c, t = th[:6], th[6:9], th[9]
    h = {p: _relu(a[p[0]] + a[p[1]] + bb)
         for p, bb in zip(PAIRS_ALL, b)}
    g0 = _relu(h[(0, 1)] + h[(2, 3)] + c[0])
    g1 = _relu(h[(0, 2)] + h[(1, 3)] + c[1])
    g2 = _relu(h[(0, 3)] + h[(1, 2)] + c[2])
    score = g0 + g1 + g2 + t
    return _sign(score), score


def make_eval(sim_fn):
    def ev(theta, margin_cap=MARGIN_CAP):
        errors = []
        margin = 0
        cases = []
        for (x, label) in DATASET4:
            y, score = sim_fn(x, theta)
            cases.append((x, label, y, score))
            if y != label:
                errors.append((x, label, y))
            else:
                margin += _tuner_mod._margin_contrib(score, margin_cap)
        return len(errors), margin, errors, cases
    return ev


def make_d(eval_fn):
    """Tier-3 depth, generalized: at exactly 1 error, D = 1 -
    label * score of the missed case (population._tier3_d's
    definition, with the architecture's own evaluator)."""
    def d_fn(theta):
        e, _m, _errs, cases = eval_fn(theta)
        if e != 1:
            return None
        for (_x, label, y, score) in cases:
            if y != label:
                return 1 - label * score
        return None
    return d_fn


BOUNDS_CONTROL = list(pop.BOUNDS)
BOUNDS_MLP5 = [(-16, 0)] * 5 + [(-12, 0)]
BOUNDS_MLP7 = [(-16, 0)] * 6 + [(-32, 0)] + [(-12, 0)]
BOUNDS_MLP2L = [(-16, 0)] * 6 + [(-32, 0)] * 3 + [(-12, 0)]

REF_THETA = {
    "mlp5": (-14, -14, -14, -14, -14, -3),
    "mlp7": (-14, -14, -14, -14, -14, -14, -28, -3),
    "mlp2l": (-14, -14, -14, -14, -14, -14, -8, -8, -8, -3),
}

ARCHS = {
    "control": {"bounds": BOUNDS_CONTROL, "sim": sim_control,
                "program": None},
    "mlp5": {"bounds": BOUNDS_MLP5, "sim": sim_mlp5,
             "program": "mlp5"},
    "mlp7": {"bounds": BOUNDS_MLP7, "sim": sim_mlp7,
             "program": "mlp7"},
    "mlp2l": {"bounds": BOUNDS_MLP2L, "sim": sim_mlp2l,
              "program": "mlp2l"},
}


def arch_eval_fn(arch):
    if arch == "control":
        return eval_control
    return make_eval(ARCHS[arch]["sim"])


def eval_control(theta, margin_cap=MARGIN_CAP):
    """mlp3's topology on QUAD (x3 unseen), same return shape as
    eval_mlp_sim."""
    errors = []
    margin = 0
    cases = []
    for (x, label) in DATASET4:
        y, score = sim_control(x, theta)
        cases.append((x, label, y, score))
        if y != label:
            errors.append((x, label, y))
        else:
            margin += _tuner_mod._margin_contrib(score, margin_cap)
    return len(errors), margin, errors, cases


def arch_d_fn(arch):
    if arch == "control":
        return make_d(eval_control)
    return make_d(make_eval(ARCHS[arch]["sim"]))


# =======================================================================
# run_v5_general — population v5, parameterized
# =======================================================================
#
# A line-for-line port of population.run_population_v5 with exactly
# three substitutions: the module BOUNDS become the `bounds`
# parameter (two call sites: latin_hypercube and PopulationCMAES),
# the module-level evaluate() becomes a shim over `eval_fn` (same
# contract: theta -> (errors, margin)), and population._tier3_d
# becomes `d_fn` (same contract: D at exactly 1 error, else None).
# Every constant, threshold, regime rule, and the statekey attempt-2
# keying are the standing v5 configuration, unmodified;
# population.py itself is not touched. Fidelity is not asserted
# here — it is proven by the --fidelity control against the stored
# v5 campaign records before any new-task result is trusted.

def run_v5_general(seed, bounds, eval_fn, d_fn, max_evals=1000,
                   statekey=True):
    def evaluate(theta):
        e, m = eval_fn(tuple(int(v) for v in theta))[:2]
        return e, m

    rng = np.random.default_rng(seed)
    cache = {}
    n_evals = 0

    def fitness(theta):
        # Baseline accounting: every evaluation REQUEST counts 1,
        # cache hits included (identical to v1/v2/v3).
        nonlocal n_evals
        n_evals += 1
        if theta not in cache:
            e, m = evaluate(theta)
            cache[theta] = (e, -m)  # lower is better
        return cache[theta]

    def dkey(theta, fit):
        # Tier-3 sort tier: D at exactly 1 error, constant 0
        # elsewhere (silent) — v3 verbatim (tier-3 is always on
        # in v4).
        if fit[0] != 1:
            return 0
        d = d_fn(theta)
        return d if d is not None else 0

    # Instrumentation (v3's, verbatim): per-selection comparison
    # of the ordered mu-list under the v3 key vs the v2 key.
    t3_counts = {"warm_set": 0, "warm_order": 0,
                 "generation_set": 0, "generation_order": 0}
    t3_events = []

    def note_selection(pool, active_sel, v2_sel, attempt, gen,
                       phase):
        """pool: the sorted-under-active-key records as (fit,
        theta) pairs in active order; active_sel / v2_sel: the
        ordered selected theta lists under each key."""
        from collections import Counter
        if Counter(active_sel) != Counter(v2_sel):
            cls = "set"
        elif list(active_sel) != list(v2_sel):
            cls = "order"
        else:
            return
        t3_counts[f"{phase}_{cls}"] += 1
        boundary_fit = None
        for (f, t) in pool:
            if t == active_sel[-1]:
                boundary_fit = f
                break
        tied = {}
        for (f, t) in pool:
            if f == boundary_fit or t in active_sel or t in v2_sel:
                dv = d_fn(t) if f[0] == 1 else None
                tied[str(t)] = dv
        t3_events.append({
            "attempt": attempt, "generation": gen, "phase": phase,
            "class": cls,
            "fitness": [boundary_fit[0], -boundary_fit[1]],
            "selected_active": [list(t) for t in active_sel],
            "selected_v2key": [list(t) for t in v2_sel],
            "d_values": tied,
        })

    # Run-level eval log: (attempt, gen_in_attempt, theta, fitness,
    # selected_flag).
    eval_log = []

    # Best-ever archive (the run's reported answer). Plain
    # (errors, -margin) comparison — v2/v3 verbatim.
    arch_fit = None
    arch_theta = None
    winner_attempt = None
    winner_gen = None
    winner_founders = set()
    winner_pedigree = set()

    def note_eval(theta, f, attempt, gen, founders, pedigree):
        nonlocal arch_fit, arch_theta, winner_attempt, winner_gen
        nonlocal winner_founders, winner_pedigree
        if arch_fit is None or f < arch_fit:
            arch_fit, arch_theta = f, theta
            winner_attempt, winner_gen = attempt, gen
            winner_founders, winner_pedigree = founders, pedigree

    restarts = []
    attempts = []
    total_gens = 0
    final_parents = []
    attempt_no = 0
    run_done = False

    while not run_done:
        attempt_no += 1
        if statekey and attempt_no == 2:
            # State-keyed attempt (v5 SS2): both candidate
            # regimes share mu/lam; sigma0 is deferred until
            # the warm best is read (below).
            regime_name, mu_a, lam_a = "state-keyed", MU, LAM
            sigma0_a = None
            regime_basis = "pending warm draw"
        else:
            regime_name, mu_a, lam_a, sigma0_a = _v4_regime(
                attempt_no, True)
            regime_basis = "v4 schedule (attempt number)"
        att = {"attempt": attempt_no, "generations_completed": 0,
               "mean_path": [], "regime": regime_name,
               "mu": mu_a, "lam": lam_a, "sigma0": sigma0_a,
               "regime_basis": regime_basis}
        att_start_evals = n_evals

        # --- Warm phase: a fresh 32-point LHS draw (gen 0). ---
        warm = []
        for pt in latin_hypercube(bounds, WARM_K, rng):
            if n_evals >= max_evals:
                break
            tpt = tuple(int(v) for v in pt)
            f = fitness(tpt)
            warm.append((f, tpt))
            eval_log.append([attempt_no, 0, tpt, f, False])
            note_eval(tpt, f, attempt_no, 0, {tpt}, {tpt})
        if not warm:
            break
        v2_order = sorted(warm)  # (fitness, theta): v2's key
        warm.sort(key=lambda ft: (ft[0], dkey(ft[1], ft[0]),
                                  ft[1]))
        note_selection(warm, [t for (_f, t) in warm[:mu_a]],
                       [t for (_f, t) in v2_order[:mu_a]],
                       attempt_no, 0, "warm")
        att_best_fit, att_best_theta = warm[0]
        att_last_improve_gen = 0
        parents = [(tpt, {tpt}, {tpt}) for (f, tpt) in warm[:mu_a]]
        for i, (f, tpt) in enumerate(warm):
            if i < mu_a:
                for ent in eval_log:
                    if (ent[0] == attempt_no and ent[1] == 0
                            and ent[2] == tpt and ent[3] == f
                            and not ent[4]):
                        ent[4] = True
                        break
        final_parents = sorted({p[0] for p in parents})
        att["warm_best"] = [att_best_fit[0], -att_best_fit[1]]
        if sigma0_a is None:
            # The v5 key (SS2): deal attempt 2's regime from
            # the warm best's error count.
            if att_best_fit[0] >= 2:
                regime_name = "inflated-sigma"
                sigma0_a = SIGMA0 * V4_SIGMA_MULT
            else:
                regime_name = "standard"
                sigma0_a = SIGMA0
            att["regime"] = regime_name
            att["sigma0"] = sigma0_a
            att["regime_basis"] = (
                f"warm-best state: {att_best_fit[0]} errors "
                f"-> {regime_name}")

        if arch_fit[0] == 0 or n_evals >= max_evals:
            att["evals_spent"] = n_evals - att_start_evals
            attempts.append(att)
            break

        # --- Fresh ES, under this attempt's regime. ---
        m0 = np.mean([np.array(p[0], dtype=float) for p in parents],
                     axis=0)
        sub_seed = int(rng.integers(0, 2**31 - 1))
        es = PopulationCMAES(bounds, m0, mu_a, lam_a,
                             sigma0=sigma0_a, seed=sub_seed)

        gen_theta_lists = []  # offspring thetas per completed gen
        fired = False
        while not run_done:
            gen = att["generations_completed"] + 1
            offspring = []
            founder_union = set().union(*[p[1] for p in parents])
            pedigree_union = set().union(*[p[2] for p in parents]) \
                | {p[0] for p in parents}
            hit_zero = False
            for _ in range(lam_a):
                if n_evals >= max_evals:
                    break
                x, xd = es.sample()
                txd = tuple(int(v) for v in xd)
                f = fitness(txd)
                offspring.append((f, txd, x, founder_union,
                                    pedigree_union))
                eval_log.append([attempt_no, gen, txd, f, False])
                note_eval(txd, f, attempt_no, gen, founder_union,
                          pedigree_union)
                if f < att_best_fit:
                    att_best_fit, att_best_theta = f, txd
                    att_last_improve_gen = gen
                if f[0] == 0:
                    hit_zero = True
                    break
            if hit_zero or n_evals >= max_evals:
                # Run ends mid-generation: no selection/update from
                # a partial generation (v1/v2/v3 semantics).
                run_done = True
                break
            # Truncation selection: fitness, then tier-3, then
            # theta lexicographic (v3 verbatim).
            v2_order = sorted(
                offspring, key=lambda rec: (rec[0], rec[1]))
            offspring.sort(key=lambda rec: (rec[0],
                                            dkey(rec[1],
                                                 rec[0]),
                                            rec[1]))
            selected = offspring[:mu_a]
            note_selection(
                [(rec[0], rec[1]) for rec in offspring],
                [rec[1] for rec in selected],
                [rec[1] for rec in v2_order[:mu_a]],
                attempt_no, gen, "generation")
            for rec in selected:
                for ent in eval_log:
                    if (ent[0] == attempt_no and ent[1] == gen
                            and ent[2] == rec[1] and ent[3] == rec[0]
                            and not ent[4]):
                        ent[4] = True
                        break
            parents = [(rec[1], rec[3], rec[4] | {rec[1]})
                       for rec in selected]
            es.generation_update([rec[2] for rec in selected])
            att["generations_completed"] = gen
            total_gens += 1
            att["mean_path"].append(
                tuple(int(v) for v in es.discretize(es.m)))
            final_parents = sorted({p[0] for p in parents})
            gen_theta_lists.append([rec[1] for rec in offspring])

            # --- The v2 trigger (end of completed generation),
            # verbatim: definition, constants, and inputs (all
            # computed under the plain fitness). ---
            stag = gen - att_last_improve_gen
            dsel = len({p[0] for p in parents})
            window = gen_theta_lists[-RESTART_W:]
            windist = len({t for lst in window for t in lst})
            if (att_best_fit[0] >= 2
                    and stag >= RESTART_G
                    and dsel <= 1
                    and len(gen_theta_lists) >= RESTART_W
                    and windist <= RESTART_F
                    and max_evals - n_evals >= RESTART_MIN_REMAINING):
                restarts.append({
                    "after_attempt": attempt_no,
                    "at_eval": n_evals,
                    "at_total_generation": total_gens,
                    "attempt_generations": gen,
                    "trigger": {"stag": stag, "dsel": dsel,
                                "windist": windist,
                                "best_errors": att_best_fit[0],
                                "best_margin": -att_best_fit[1]},
                    "opens_regime": (
                        "state-keyed"
                        if (statekey and attempt_no + 1 == 2)
                        else _v4_regime(attempt_no + 1,
                                        True)[0]),
                })
                fired = True
                break
        att["evals_spent"] = n_evals - att_start_evals
        attempts.append(att)
        if not fired:
            run_done = True

    evaluated = [ent[2] for ent in eval_log]
    selected_thetas = {ent[2] for ent in eval_log if ent[4]}
    win_att = attempts[winner_attempt - 1] if winner_attempt else att
    rec = {
        "seed": seed,
        "pass": arch_fit[0] == 0,
        "best_theta": list(arch_theta),
        "best_errors": arch_fit[0],
        "best_margin": -arch_fit[1],
        "evals": n_evals,
        "unique": len(cache),
        "generations_completed": total_gens,
        "final_parents": [list(t) for t in final_parents],
        "winner_attempt": winner_attempt,
        "winner_generation": winner_gen,
        "winner_founders": sorted(list(t) for t in winner_founders),
        "winner_pedigree": sorted(list(t) for t in winner_pedigree),
        "mean_path": [list(t) for t in win_att["mean_path"]],
        "attempts": [{"attempt": a["attempt"],
                      "generations_completed":
                          a["generations_completed"],
                      "warm_best": a["warm_best"],
                      "mean_path": [list(t) for t in a["mean_path"]],
                      "regime": a["regime"],
                      "mu": a["mu"],
                      "lam": a["lam"],
                      "sigma0": a["sigma0"],
                      "regime_basis": a["regime_basis"],
                      "evals_spent": a["evals_spent"]}
                     for a in attempts],
        "restarts": restarts,
        "evaluated_stalls": sorted(
            list(t) for t in set(evaluated) & CENSUS_STALLS),
        "evaluated_deep_rim": sorted(
            list(t) for t in set(evaluated) & DEEP_RIM),
        "selected_stalls": sorted(
            list(t) for t in selected_thetas & CENSUS_STALLS),
        "selected_deep_rim": sorted(
            list(t) for t in selected_thetas & DEEP_RIM),
        "tier3_enabled": True,
        "tier3_counts": t3_counts,
        "tier3_events": t3_events,
        "regimes_enabled": True,
        "statekey_enabled": bool(statekey),
        "eval_log": [(a, g, list(t), [f[0], -f[1]], s)
                     for (a, g, t, f, s) in eval_log],
    }
    return rec


# =======================================================================
# Program variants at a theta (asserted literal substitution, the
# tuner.mlp_variant_text pattern)
# =======================================================================

def _sub_once(text, old, new):
    n = text.count(old)
    assert n == 1, f"pattern occurs {n}x (expected 1): {old!r}"
    return text.replace(old, new)


def variant_text(arch, theta, base_text=None):
    # base_text: the SEED program text to substitute into.
    # The default reads the working-tree file — the shape the
    # growth experiments used, when the file WAS the seed.
    # After a construction adoption the working file carries
    # the ADOPTED theta, the seed literals occur 0 times, and
    # _sub_once asserts (BL-34 claim 1.8); callers forming an
    # adopted arch pass the seed from its pinned git blob
    # (store/construct.py's NEURON_GROWTH_HEAD).
    base = base_text if base_text is not None else \
        (ROOT / "programs" / f"{arch}.omni").read_text()
    th = [int(v) for v in theta]
    if arch == "mlp5":
        lines = [("h0", "a0, a1"), ("h1", "a1, a2"), ("h2", "a2, a3"),
                 ("h3", "a0, a2"), ("h4", "a1, a3")]
        for (var, args), b in zip(lines, th[:5]):
            base = _sub_once(
                base, f"let {var}: i64 = neuron({args}, -14);",
                f"let {var}: i64 = neuron({args}, {b});")
        base = _sub_once(
            base, "h0 + h1 + h2 + h3 + h4 + (-3)",
            f"h0 + h1 + h2 + h3 + h4 + ({th[5]})")
    elif arch == "mlp7":
        lines = [("h0", "a0, a1"), ("h1", "a0, a2"), ("h2", "a0, a3"),
                 ("h3", "a1, a2"), ("h4", "a1, a3"), ("h5", "a2, a3")]
        for (var, args), b in zip(lines, th[:6]):
            base = _sub_once(
                base, f"let {var}: i64 = neuron({args}, -14);",
                f"let {var}: i64 = neuron({args}, {b});")
        base = _sub_once(
            base, "let h6: i64 = neuron4(a0, a1, a2, a3, -28);",
            f"let h6: i64 = neuron4(a0, a1, a2, a3, {th[6]});")
        base = _sub_once(
            base, "h0 + h1 + h2 + h3 + h4 + h5 + h6 + (-3)",
            f"h0 + h1 + h2 + h3 + h4 + h5 + h6 + ({th[7]})")
    elif arch == "mlp2l":
        lines = [("h01", "a0, a1"), ("h02", "a0, a2"),
                 ("h03", "a0, a3"), ("h12", "a1, a2"),
                 ("h13", "a1, a3"), ("h23", "a2, a3")]
        for (var, args), b in zip(lines, th[:6]):
            base = _sub_once(
                base, f"let {var}: i64 = neuron({args}, -14);",
                f"let {var}: i64 = neuron({args}, {b});")
        glines = [("g0", "h01, h23"), ("g1", "h02, h13"),
                  ("g2", "h03, h12")]
        for (var, args), c in zip(glines, th[6:9]):
            base = _sub_once(
                base, f"let {var}: i64 = neuron({args}, -8);",
                f"let {var}: i64 = neuron({args}, {c});")
        base = _sub_once(base, "g0 + g1 + g2 + (-3)",
                         f"g0 + g1 + g2 + ({th[9]})")
    else:
        raise ValueError(arch)
    return base


# =======================================================================
# Omnic routes (the four routes mlp3 was verified on)
# =======================================================================

OMNIC_RUST = Path.home() / "workspace" / "omnic-main"
OMNI_DIR = Path.home() / "workspace" / "omni-main"
PURE_BIN = (Path.home() / "workspace" / "omni-w2-judge" / "build"
            / "pure-bin" / "omnic_pure.elf")
PURE_DIR = Path.home() / "workspace" / "omni-w2-judge"
ROUTES = ("rust-run", "rust-wasm", "rust-rustflag", "pure-run")


def run_route(route, src, args):
    sargs = [str(a) for a in args]
    if route == "rust-run":
        cmd = [str(OMNIC_RUST), "run", str(src)] + sargs
        cwd = OMNI_DIR
    elif route == "rust-wasm":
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


def unpack(packed):
    """(y+1)*200 + (clamp(score)+50) -> (y, score)."""
    return packed // 200 - 1, packed % 200 - 50


def verify_program(src_text, cases, sim_fn, theta, routes=ROUTES,
                   tmpdir=None):
    """Run a program source over `cases` (list of (x, label)) on
    every route; require exit 0, y == label, and exact agreement
    with the simulation's (y, clamped score) on every case.
    Returns a per-route report."""
    tmp = Path(tmpdir) if tmpdir else Path("/tmp")
    # Unique path per process AND per source text: a fixed name
    # here once let two concurrent verification processes swap
    # files mid-batch (see the results report §4 disclosure).
    import hashlib
    import os as _os
    tag = hashlib.sha256(src_text.encode()).hexdigest()[:10]
    src = tmp / f"neurongrowth_verify_{_os.getpid()}_{tag}.omni"
    src.write_text(src_text)
    report = {}
    for route in routes:
        bad = []
        for (x, label) in cases:
            r = run_route(route, src, list(x))
            if r["exit"] != 0 or r["value"] is None:
                bad.append((x, label, "exit/value", r))
                continue
            y, s = unpack(r["value"])
            sy, ss = sim_fn(x, theta)
            ss = max(-50, min(50, ss))
            if y != label or y != sy or s != ss:
                bad.append((x, label, (y, s), (sy, ss)))
        report[route] = {"cases": len(cases), "mismatches": bad}
    return report


# =======================================================================
# Design-time representability probe (NOT the v5 tuner)
# =======================================================================
#
# Before the task was frozen, a disclosed random search checked
# that 0-error thetas plausibly exist for the new architectures.
# This is design validation of the task, not tuning: no probe
# result feeds any suite or adoption decision.

def probe(arch, n_samples=200000, seed=777):
    spec = ARCHS[arch]
    ev = make_eval(spec["sim"]) if arch != "control" else eval_control
    rng = np.random.default_rng(seed)
    bounds = spec["bounds"]
    best = None
    hits = 0
    for _ in range(n_samples):
        th = tuple(int(rng.integers(lo, hi + 1)) for (lo, hi) in bounds)
        e, m, _errs, _c = ev(th)
        if best is None or (e, -m) < (best[1], -best[2]):
            best = (th, e, m)
        if e == 0:
            hits += 1
    return {"arch": arch, "samples": n_samples, "zero_error_hits": hits,
            "best_theta": list(best[0]), "best_errors": best[1],
            "best_margin": best[2]}


# =======================================================================
# Suite runner (standing v5 configuration, seeds 1..30, budget 1000)
# =======================================================================

def run_suite(arch, outdir, seeds=range(1, 31), max_evals=1000):
    spec = ARCHS[arch]
    ev = arch_eval_fn(arch)
    dfn = arch_d_fn(arch)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for s in seeds:
        rec = run_v5_general(s, spec["bounds"], ev, dfn,
                             max_evals=max_evals, statekey=True)
        (out / f"seed{s:02d}.json").write_text(
            json.dumps(rec, indent=1, sort_keys=True))
        summary.append({"seed": s, "pass": rec["pass"],
                        "best_errors": rec["best_errors"],
                        "best_margin": rec["best_margin"],
                        "best_theta": rec["best_theta"],
                        "evals": rec["evals"]})
        print(f"[{arch}] seed {s}: pass={rec['pass']} "
              f"errors={rec['best_errors']} margin={rec['best_margin']} "
              f"evals={rec['evals']}", flush=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True))
    return summary


# =======================================================================
# Fidelity control: the port on the ORIGINAL mlp task must
# reproduce the stored v5 campaign records exactly.
# =======================================================================

def fidelity(seeds):
    def mlp_ev(theta, margin_cap=MARGIN_CAP):
        return eval_mlp_sim(*theta, margin_cap=margin_cap)
    stored_dir = ROOT / "population-v5-run-2026-12-03"
    ok = True
    for s in seeds:
        stored = json.loads(
            (stored_dir / f"seed{s:02d}.json").read_text())
        rec = run_v5_general(s, list(pop.BOUNDS), mlp_ev,
                             pop._tier3_d, max_evals=1000,
                             statekey=True)
        mine = json.loads(json.dumps(rec))
        same = mine == stored
        ok = ok and same
        print(f"fidelity seed {s}: {'IDENTICAL' if same else 'DIFFERS'}"
              f" (stored pass={stored['pass']}, "
              f"evals={stored['evals']}; mine pass={rec['pass']}, "
              f"evals={rec['evals']})", flush=True)
        if not same:
            for k in sorted(set(mine) | set(stored)):
                if mine.get(k) != stored.get(k):
                    print(f"  field differs: {k}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fidelity", nargs="*", type=int)
    ap.add_argument("--probe", choices=["mlp5", "mlp7", "mlp2l"])
    ap.add_argument("--probe-samples", type=int, default=200000)
    ap.add_argument("--suite", choices=list(ARCHS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", nargs="+", default=None,
                    help="ARCH THETA... : 4-route omnic check on QUAD")
    ap.add_argument("--verify-mlp3", action="store_true")
    ap.add_argument("--lower-bound", action="store_true")
    args = ap.parse_args()

    if args.lower_bound:
        lb, mixed = control_lower_bound()
        print(f"control lower bound on QUAD: {lb} errors "
              f"({mixed} contradictory visible patterns)")
    if args.fidelity is not None:
        seeds = args.fidelity or [1, 2, 9, 16, 30]
        ok = fidelity(seeds)
        print("FIDELITY:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.probe:
        print(json.dumps(probe(args.probe,
                               n_samples=args.probe_samples),
                         indent=1))
    if args.suite:
        out = args.out or f"neuron-growth-run-2026-12-03/{args.suite}"
        run_suite(args.suite, out)
    if args.verify:
        arch = args.verify[0]
        theta = tuple(int(v) for v in args.verify[1:])
        text = variant_text(arch, theta)
        rep = verify_program(text, DATASET4, ARCHS[arch]["sim"], theta)
        for route, r in rep.items():
            print(f"{route}: {r['cases']} cases, "
                  f"{len(r['mismatches'])} mismatches")
            for bad in r["mismatches"][:5]:
                print("   ", bad)
    if args.verify_mlp3:
        text = (ROOT / "programs" / "mlp.omni").read_text()
        from tuner import DATASET
        rep = verify_program(text, DATASET, sim_control,
                             (-12, -14, -14, -3))
        for route, r in rep.items():
            print(f"mlp3 {route}: {r['cases']} cases, "
                  f"{len(r['mismatches'])} mismatches")


if __name__ == "__main__":
    main()
