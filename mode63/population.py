#!/usr/bin/env python3
"""(mu,lambda)-CMA-ES with Margin — the population experiment (2026-12-03).

NEW code for the architecture brief's decisive experiment
(~/workspace/omni-mind-architecture-brief-2026-12-03.md SS2a/SS3).
The existing (1+1) searcher in tuner.py is NOT modified or called as a
searcher; this module imports only tuner's fitness machinery
(eval_mlp_sim), its Latin Hypercube, and its CMAESWithMargin base
class (for the discretization and the per-dimension margin floor,
reused verbatim). The baseline remains reproducible from the same
tree via tuner.py, byte-untouched.

Specification (brief SS3, implemented exactly):
  mu = 4 parents, lambda = 16 offspring per generation, full
  covariance update; generation 0 = the same 32 LHS warm points the
  baseline uses (drawn with the same rng stream, so per-seed warm
  points are identical to the baseline's); fitness (errors, then
  per-case margin capped at 2), bounds, dataset and answer key
  unchanged; budget 1000 evals/seed with the baseline's accounting
  (every candidate evaluation request counts 1, warm points and
  cache hits included); stop at 0 errors.

Readings fixed before the run (recorded in the results file):
  - Single shared search distribution (canonical (mu,lambda)-CMA-ES):
    one mean, one covariance, one sigma for the whole population.
    No per-lineage sigma, no per-parent offspring allocation: the mu
    parents act through the weighted recombination mean and the
    rank-mu covariance update.
  - Covariance/step-size constants are the standard Hansen (mu,lambda)
    values (log weights; c_sigma, d_sigma, cc, c1, c_mu from mu_eff),
    because the in-tree class's constants are (1+1)-specific. The
    margin floor (alpha = 0.25, Hamano-style per-dimension variance
    floor) and the discretization are the in-tree machinery, reused
    verbatim via the CMAESWithMargin base class.
  - Step-size adaptation is CSA via the evolution path ps (canonical),
    not the (1+1)'s 1/5 rule.
  - Truncation-selection ties are broken by theta lexicographic order
    (mirroring the baseline's warm-sort tuple ordering); generation-0
    parents are the mu best warm points under the same ordering.
  - No restarts and no stagnation rule: those are (1+1) policy knobs;
    the only change against the campaign is the searcher.
  - Budget exhaustion mid-generation ends the run with best-so-far;
    the partial generation performs no selection/update (mirrors the
    baseline stopping mid-climb). A 0-error evaluation stops the run
    immediately, as in the baseline.
  - Selection is plain fitness-rank truncation only (the brief
    amendment's transit constraint): no culling of rim-sitting
    members beyond what their fitness rank does.

Usage:
  python3 population.py --seed N [--max-evals 1000] [--out DIR]
Simulation only (eval_mlp_sim); no omnic path exists in this module.

Adoption (2026-12-03): population v5 is the tuner's STANDING
searcher configuration — the bare invocation above runs
run_population_v5 (state-keying on). Its measured record:
30/30 on campaign seeds 1-30 and 28/30 on the unretuned
certification holdout (seeds 31-60), 58/60 combined against
the (1+1) baseline's 45/60
(~/workspace/omni-mind-population-v5-results-2026-12-03.md).
The v1-v4 population configurations remain reachable and
byte-untouched via their flags (--no-restart,
--restart-on-collapse, --population-v3, --population-v4),
and the (1+1) searcher itself remains in tuner.py,
byte-identical, as the baseline of record.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import tuner
from tuner import CMAESWithMargin, eval_mlp_sim, latin_hypercube

BOUNDS = [(-16, 0), (-16, 0), (-16, 0), (-12, 0)]
MU = 4
LAM = 16
WARM_K = 32
SIGMA0 = 2.0
ALPHA = 0.25
MARGIN_CAP = 2

# The landscape audit's stall census (23 points,
# ~/workspace/omni-mind-landscape-audit-2026-12-03.md SS6).
CENSUS_STALLS = {
    (-3, -12, -12, -10), (-6, -12, -12, -7), (-5, -12, -12, -8),
    (-4, -12, -12, -9), (-7, -12, -12, -6), (-2, -12, -12, -11),
    (-1, -12, -12, -12), (-8, -12, -12, -5),
    (-12, -12, -12, -2), (-12, -12, -13, -2), (-12, -12, -14, -2),
    (-12, -13, -14, -2), (-12, -14, -13, -2), (-12, -14, -12, -2),
    (-12, -13, -13, -2), (-11, -13, -13, -3), (-11, -13, -12, -3),
    (-11, -12, -13, -3), (-11, -12, -12, -3), (-10, -12, -12, -4),
    (-12, -13, -11, -2), (-10, -11, -12, -4), (-2, -12, -13, -11),
}
# The 8 points the audit found dead under every geometry (audit SS6).
DEEP_RIM = {
    (-3, -12, -12, -10), (-6, -12, -12, -7), (-5, -12, -12, -8),
    (-4, -12, -12, -9), (-7, -12, -12, -6), (-2, -12, -12, -11),
    (-1, -12, -12, -12), (-8, -12, -12, -5),
}


class PopulationCMAES(CMAESWithMargin):
    """(mu,lambda)-CMA-ES reusing the base class's discretize() and
    enforce_margin() verbatim; sampling uses the base class's
    sample() against the shared (m, sigma, C) state."""

    def __init__(self, bounds, x0, mu, lam, sigma0=SIGMA0, alpha=ALPHA,
                 seed=None):
        super().__init__(bounds, x0, sigma0=sigma0, alpha=alpha,
                         seed=seed)
        self.mu = mu
        self.lam = lam
        n = self.n
        # Standard log weights for truncation selection.
        w_raw = np.array([math.log(mu + 0.5) - math.log(i + 1)
                          for i in range(mu)])
        self.w = w_raw / w_raw.sum()
        self.mu_eff = 1.0 / float(np.sum(self.w ** 2))
        me = self.mu_eff
        self.c_sigma = (me + 2.0) / (n + me + 5.0)
        self.d_sigma = (1.0 + 2.0 * max(0.0, math.sqrt((me - 1.0)
                                                       / (n + 1.0)) - 1.0)
                        + self.c_sigma)
        self.cc_p = (4.0 + me / n) / (n + 4.0 + 2.0 * me / n)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + me)
        self.c_mu = min(1.0 - self.c1,
                        2.0 * (me - 2.0 + 1.0 / me) / ((n + 2.0) ** 2 + me))
        self.ps = np.zeros(n)
        self.e_norm = math.sqrt(2.0) * math.gamma((n + 1) / 2.0) \
            / math.gamma(n / 2.0)  # E||N(0, I_n)||
        self.gen = 0

    def _c_inv_sqrt(self):
        c_sym = (self.C + self.C.T) / 2.0
        d, b = np.linalg.eigh(c_sym)
        d = np.clip(d, 1e-20, None)
        return b @ np.diag(1.0 / np.sqrt(d)) @ b.T

    def generation_update(self, selected_x):
        """One (mu,lambda) update from the mu selected CONTINUOUS
        offspring samples, in rank order."""
        self.gen += 1
        m_old = self.m.copy()
        sigma_old = self.sigma
        m_new = np.sum(self.w[:, None] * np.array(selected_x), axis=0)
        dm = (m_new - m_old) / sigma_old
        # CSA step-size adaptation.
        self.ps = ((1 - self.c_sigma) * self.ps
                   + math.sqrt(self.c_sigma * (2 - self.c_sigma)
                               * self.mu_eff)
                   * (self._c_inv_sqrt() @ dm))
        ps_norm = float(np.linalg.norm(self.ps))
        self.sigma = float(np.clip(
            sigma_old * math.exp((self.c_sigma / self.d_sigma)
                                 * (ps_norm / self.e_norm - 1.0)),
            self.sigma_min, self.sigma_max))
        # Rank-one evolution path (with h_sigma stall correction).
        denom = math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * self.gen))
        h_sigma = 1.0 if ps_norm / denom < (1.4 + 2.0 / (self.n + 1.0)) \
            * self.e_norm else 0.0
        self.pc = ((1 - self.cc_p) * self.pc
                   + h_sigma * math.sqrt(self.cc_p * (2 - self.cc_p)
                                         * self.mu_eff) * dm)
        # Rank-mu + rank-one covariance update.
        ys = (np.array(selected_x) - m_old) / sigma_old
        rank_mu = sum(self.w[i] * np.outer(ys[i], ys[i])
                      for i in range(self.mu))
        self.C = ((1 - self.c1 - self.c_mu) * self.C
                  + self.c1 * np.outer(self.pc, self.pc)
                  + self.c_mu * rank_mu)
        self.C = (self.C + self.C.T) / 2.0
        self.m = m_new
        self.enforce_margin()


def evaluate(theta):
    e, m, _, _ = eval_mlp_sim(*theta, margin_cap=MARGIN_CAP)
    return e, m


def run_population(seed, max_evals=1000):
    """One seed's (mu,lambda) run. Returns a record dict."""
    rng = np.random.default_rng(seed)
    cache = {}
    n_evals = 0

    def fitness(theta):
        # Baseline accounting: every evaluation REQUEST counts 1,
        # cache hits included; the cache only avoids recomputation.
        nonlocal n_evals
        n_evals += 1
        if theta not in cache:
            e, m = evaluate(theta)
            cache[theta] = (e, -m)  # lower is better
        return cache[theta]

    eval_log = []  # (generation, theta, fitness, selected_flag)

    # --- Generation 0: the baseline's 32 LHS warm points. ---
    warm = []
    for pt in latin_hypercube(BOUNDS, WARM_K, rng):
        tpt = tuple(int(v) for v in pt)
        f = fitness(tpt)
        warm.append((f, tpt))
        eval_log.append((0, tpt, f, False))
    warm.sort()  # (fitness, theta) — the baseline's warm ordering
    best_fit, best_theta = warm[0]
    parents = [(tpt, {tpt}, {tpt}) for (f, tpt) in warm[:MU]]
    # parents: (theta, founder_set, pedigree_set_of_selected_thetas)
    for i, (f, tpt) in enumerate(warm):
        if i < MU:
            eval_log[eval_log.index((0, tpt, f, False))] = (0, tpt, f, True)

    mean_path = []  # discretized mean per completed generation
    generations_completed = 0
    winner_gen = 0 if best_fit[0] == 0 else None
    stopped = best_fit[0] == 0 or n_evals >= max_evals

    if not stopped:
        m0 = np.mean([np.array(p[0], dtype=float) for p in parents],
                     axis=0)
        sub_seed = int(rng.integers(0, 2**31 - 1))
        es = PopulationCMAES(BOUNDS, m0, MU, LAM, seed=sub_seed)
        while not stopped:
            gen = generations_completed + 1
            offspring = []  # (fitness, theta, continuous_x, founder, pedigree)
            founder_union = set().union(*[p[1] for p in parents])
            pedigree_union = set().union(*[p[2] for p in parents]) \
                | {p[0] for p in parents}
            hit_zero = False
            for _ in range(LAM):
                if n_evals >= max_evals:
                    break
                x, xd = es.sample()
                txd = tuple(int(v) for v in xd)
                f = fitness(txd)
                offspring.append((f, txd, x, founder_union,
                                    pedigree_union))
                eval_log.append((gen, txd, f, False))
                if f < best_fit:
                    best_fit, best_theta = f, txd
                    winner_gen = gen
                    winner_founders = founder_union
                    winner_pedigree = pedigree_union
                if f[0] == 0:
                    hit_zero = True
                    break
            if hit_zero or n_evals >= max_evals:
                # Run ends mid-generation: no selection/update from a
                # partial generation (baseline mid-climb semantics).
                stopped = True
                break
            # Truncation selection: fitness, then theta lexicographic.
            offspring.sort(key=lambda rec: (rec[0], rec[1]))
            selected = offspring[:MU]
            sel_set = {(rec[1], id(rec)) for rec in selected}
            for rec in selected:
                idx = eval_log.index((gen, rec[1], rec[0], False))
                eval_log[idx] = (gen, rec[1], rec[0], True)
            parents = [(rec[1], rec[3], rec[4] | {rec[1]})
                       for rec in selected]
            es.generation_update([rec[2] for rec in selected])
            generations_completed = gen
            mean_path.append(tuple(int(v) for v in es.discretize(es.m)))

    if winner_gen == 0:
        winner_founders = {best_theta}
        winner_pedigree = {best_theta}
    elif winner_gen is None:
        # No improvement over warm best ever recorded: winner is the
        # warm best (winner_gen stays None -> normalize to 0).
        winner_gen = 0
        winner_founders = {best_theta}
        winner_pedigree = {best_theta}

    final_parents = sorted({p[0] for p in parents})
    evaluated = [t for (_, t, _, _) in eval_log]
    selected_thetas = {t for (_, t, _, s) in eval_log if s}
    rec = {
        "seed": seed,
        "pass": best_fit[0] == 0,
        "best_theta": list(best_theta),
        "best_errors": best_fit[0],
        "best_margin": -best_fit[1],
        "evals": n_evals,
        "unique": len(cache),
        "generations_completed": generations_completed,
        "final_parents": [list(t) for t in final_parents],
        "winner_generation": winner_gen,
        "winner_founders": sorted(list(t) for t in winner_founders),
        "winner_pedigree": sorted(list(t) for t in winner_pedigree),
        "mean_path": [list(t) for t in mean_path],
        "evaluated_stalls": sorted(
            list(t) for t in set(evaluated) & CENSUS_STALLS),
        "evaluated_deep_rim": sorted(
            list(t) for t in set(evaluated) & DEEP_RIM),
        "selected_stalls": sorted(
            list(t) for t in selected_thetas & CENSUS_STALLS),
        "selected_deep_rim": sorted(
            list(t) for t in selected_thetas & DEEP_RIM),
        "eval_log": [(g, list(t), [f[0], -f[1]], s)
                     for (g, t, f, s) in eval_log],
    }
    return rec


# ---------------------------------------------------------------------------
# POPULATION v2 — RESTART-ON-COLLAPSE (2026-12-03, delimited addition)
#
# Everything above this block is v1, byte-untouched: run_population()
# above remains the v1 configuration and is exactly reproducible via
# `population.py --seed N --no-restart` (or by omitting the v2 flag).
# The single change against v1 is the mechanism specified in
# ~/workspace/omni-mind-population-v2-results-2026-12-03.md SS2:
# a mechanical trigger (attempt best-ever >= 2 errors AND >= 10
# consecutive completed generations without attempt-best improvement
# AND <= 1 distinct theta among the generation's selected parents
# AND <= 32 distinct thetas among the offspring of the trailing 8
# completed generations), checked at the end of each completed
# generation, subject to a >= 48-eval remaining-budget guard; on
# firing, the attempt ends and a fresh attempt begins exactly as
# generation 0 does (new LHS draw + fresh ES sub-seed from the
# continued master rng stream). Only the eval counter, the fitness
# cache, and the best-ever archive carry over a restart.
# ---------------------------------------------------------------------------

RESTART_G = 10          # stagnation window (completed generations)
RESTART_W = 8           # trailing window (completed generations)
RESTART_F = 32          # distinct-theta floor over the window
RESTART_MIN_REMAINING = WARM_K + LAM  # budget guard: warm + 1 generation


def run_population_v2(seed, max_evals=1000):
    """One seed's (mu,lambda) run WITH restart-on-collapse (v2).
    Attempt 1 consumes the master rng stream identically to v1, so
    a run in which the trigger never fires is trajectory-identical
    to v1. Returns a record dict (v1 fields plus attempts/restarts).
    """
    rng = np.random.default_rng(seed)
    cache = {}
    n_evals = 0

    def fitness(theta):
        # Baseline accounting: every evaluation REQUEST counts 1,
        # cache hits included (identical to v1).
        nonlocal n_evals
        n_evals += 1
        if theta not in cache:
            e, m = evaluate(theta)
            cache[theta] = (e, -m)  # lower is better
        return cache[theta]

    # Run-level eval log: (attempt, gen_in_attempt, theta, fitness,
    # selected_flag).
    eval_log = []

    # Best-ever archive (the run's reported answer).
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
        att = {"attempt": attempt_no, "generations_completed": 0,
               "mean_path": []}

        # --- Warm phase: a fresh 32-point LHS draw (gen 0). ---
        warm = []
        for pt in latin_hypercube(BOUNDS, WARM_K, rng):
            if n_evals >= max_evals:
                break
            tpt = tuple(int(v) for v in pt)
            f = fitness(tpt)
            warm.append((f, tpt))
            eval_log.append([attempt_no, 0, tpt, f, False])
            note_eval(tpt, f, attempt_no, 0, {tpt}, {tpt})
        if not warm:
            break
        warm.sort()  # (fitness, theta) — the baseline's warm ordering
        att_best_fit, att_best_theta = warm[0]
        att_last_improve_gen = 0
        parents = [(tpt, {tpt}, {tpt}) for (f, tpt) in warm[:MU]]
        for i, (f, tpt) in enumerate(warm):
            if i < MU:
                for ent in eval_log:
                    if (ent[0] == attempt_no and ent[1] == 0
                            and ent[2] == tpt and ent[3] == f
                            and not ent[4]):
                        ent[4] = True
                        break
        final_parents = sorted({p[0] for p in parents})
        att["warm_best"] = [att_best_fit[0], -att_best_fit[1]]

        if arch_fit[0] == 0 or n_evals >= max_evals:
            attempts.append(att)
            break

        # --- Fresh ES, exactly as v1 constructs it. ---
        m0 = np.mean([np.array(p[0], dtype=float) for p in parents],
                     axis=0)
        sub_seed = int(rng.integers(0, 2**31 - 1))
        es = PopulationCMAES(BOUNDS, m0, MU, LAM, seed=sub_seed)

        gen_theta_lists = []  # offspring thetas per completed gen
        fired = False
        while not run_done:
            gen = att["generations_completed"] + 1
            offspring = []
            founder_union = set().union(*[p[1] for p in parents])
            pedigree_union = set().union(*[p[2] for p in parents]) \
                | {p[0] for p in parents}
            hit_zero = False
            for _ in range(LAM):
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
                # a partial generation (v1 semantics).
                run_done = True
                break
            # Truncation selection: fitness, then theta lexicographic.
            offspring.sort(key=lambda rec: (rec[0], rec[1]))
            selected = offspring[:MU]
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

            # --- The v2 trigger (end of completed generation). ---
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
                })
                fired = True
                break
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
                      "mean_path": [list(t) for t in a["mean_path"]]}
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
        "eval_log": [(a, g, list(t), [f[0], -f[1]], s)
                     for (a, g, t, f, s) in eval_log],
    }
    return rec


# ---------------------------------------------------------------------------
# POPULATION v3 — v2 + THE TIER-3 TIE-BREAK (2026-12-03, delimited
# addition)
#
# Everything above this block is v1 + v2, byte-untouched:
# run_population() remains v1 and run_population_v2() remains v2,
# each exactly reproducible via its own flag. The single change
# against v2 is specified in
# ~/workspace/omni-mind-population-v3-results-2026-12-03.md SS2-SS3:
# in the selection ranking (the warm-phase sort and the
# per-generation truncation sort), exact ties on (errors,
# -capped_margin) are broken FIRST by the tier-3 statistic
# D = 1 - label * score of the single missed case (the landscape
# audit's definition; smaller is better), and only then by the
# theta-lexicographic rule. Tier-3 is SILENT outside exactly
# 1 error (constant key), so >= 2-error and 0-error comparisons
# are v2's bit for bit. The best-ever archive and every
# restart-trigger input keep the plain (errors, -margin)
# comparison, verbatim v2. D is a pure function of theta,
# computed from eval_mlp_sim's per-case records through a
# separate cache: it consumes no rng and no evaluation budget.
# With --no-tier3, every sort uses v2's exact key expression and
# no D is computed (the control path).
# ---------------------------------------------------------------------------

def _tier3_d(theta, _cache={}):
    """The audit's D for a theta with exactly one misclassified
    case; None otherwise. Pure; cached; outside the accounting
    fitness() path."""
    if theta in _cache:
        return _cache[theta]
    e, _m, _errs, cases = eval_mlp_sim(*theta, margin_cap=MARGIN_CAP)
    d = None
    if e == 1:
        for (_x, label, y, score) in cases:
            if y != label:
                d = 1 - label * score
                break
    _cache[theta] = d
    return d


def run_population_v3(seed, max_evals=1000, tier3=True):
    """One seed's (mu,lambda) run: v2 (restart-on-collapse) plus,
    iff tier3, the tier-3 tie-break in the selection ranking.
    A line-for-line port of run_population_v2 except the two sort
    keys and the (read-only) tier-3 instrumentation; with
    tier3=False it reproduces v2 exactly (control SS5.1 of the
    v3 results file)."""
    rng = np.random.default_rng(seed)
    cache = {}
    n_evals = 0

    def fitness(theta):
        # Baseline accounting: every evaluation REQUEST counts 1,
        # cache hits included (identical to v1/v2).
        nonlocal n_evals
        n_evals += 1
        if theta not in cache:
            e, m = evaluate(theta)
            cache[theta] = (e, -m)  # lower is better
        return cache[theta]

    def dkey(theta, fit):
        # Tier-3 sort tier: D at exactly 1 error, constant 0
        # elsewhere (silent), and constant 0 everywhere when the
        # tie-break is disabled (control path).
        if not tier3 or fit[0] != 1:
            return 0
        d = _tier3_d(theta)
        return d if d is not None else 0

    # Instrumentation (active only when tier3): per-selection
    # comparison of the ordered mu-list under the v3 key vs the
    # v2 key.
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
                dv = _tier3_d(t) if f[0] == 1 else None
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
    # (errors, -margin) comparison — v2 verbatim (reading (c).3).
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
        att = {"attempt": attempt_no, "generations_completed": 0,
               "mean_path": []}

        # --- Warm phase: a fresh 32-point LHS draw (gen 0). ---
        warm = []
        for pt in latin_hypercube(BOUNDS, WARM_K, rng):
            if n_evals >= max_evals:
                break
            tpt = tuple(int(v) for v in pt)
            f = fitness(tpt)
            warm.append((f, tpt))
            eval_log.append([attempt_no, 0, tpt, f, False])
            note_eval(tpt, f, attempt_no, 0, {tpt}, {tpt})
        if not warm:
            break
        if tier3:
            v2_order = sorted(warm)  # (fitness, theta): v2's key
            warm.sort(key=lambda ft: (ft[0], dkey(ft[1], ft[0]),
                                      ft[1]))
            note_selection(warm, [t for (_f, t) in warm[:MU]],
                           [t for (_f, t) in v2_order[:MU]],
                           attempt_no, 0, "warm")
        else:
            warm.sort()  # (fitness, theta) — v2 verbatim
        att_best_fit, att_best_theta = warm[0]
        att_last_improve_gen = 0
        parents = [(tpt, {tpt}, {tpt}) for (f, tpt) in warm[:MU]]
        for i, (f, tpt) in enumerate(warm):
            if i < MU:
                for ent in eval_log:
                    if (ent[0] == attempt_no and ent[1] == 0
                            and ent[2] == tpt and ent[3] == f
                            and not ent[4]):
                        ent[4] = True
                        break
        final_parents = sorted({p[0] for p in parents})
        att["warm_best"] = [att_best_fit[0], -att_best_fit[1]]

        if arch_fit[0] == 0 or n_evals >= max_evals:
            attempts.append(att)
            break

        # --- Fresh ES, exactly as v1/v2 construct it. ---
        m0 = np.mean([np.array(p[0], dtype=float) for p in parents],
                     axis=0)
        sub_seed = int(rng.integers(0, 2**31 - 1))
        es = PopulationCMAES(BOUNDS, m0, MU, LAM, seed=sub_seed)

        gen_theta_lists = []  # offspring thetas per completed gen
        fired = False
        while not run_done:
            gen = att["generations_completed"] + 1
            offspring = []
            founder_union = set().union(*[p[1] for p in parents])
            pedigree_union = set().union(*[p[2] for p in parents]) \
                | {p[0] for p in parents}
            hit_zero = False
            for _ in range(LAM):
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
                # a partial generation (v1/v2 semantics).
                run_done = True
                break
            # Truncation selection: fitness, then (v3: tier-3),
            # then theta lexicographic.
            if tier3:
                v2_order = sorted(
                    offspring, key=lambda rec: (rec[0], rec[1]))
                offspring.sort(key=lambda rec: (rec[0],
                                                dkey(rec[1],
                                                     rec[0]),
                                                rec[1]))
                selected = offspring[:MU]
                note_selection(
                    [(rec[0], rec[1]) for rec in offspring],
                    [rec[1] for rec in selected],
                    [rec[1] for rec in v2_order[:MU]],
                    attempt_no, gen, "generation")
            else:
                offspring.sort(key=lambda rec: (rec[0], rec[1]))
                selected = offspring[:MU]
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
            # computed under the plain fitness — reading (c).4).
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
                })
                fired = True
                break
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
                      "mean_path": [list(t) for t in a["mean_path"]]}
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
        "tier3_enabled": bool(tier3),
        "tier3_counts": t3_counts,
        "tier3_events": t3_events,
        "eval_log": [(a, g, list(t), [f[0], -f[1]], s)
                     for (a, g, t, f, s) in eval_log],
    }
    return rec


# ---------------------------------------------------------------------------
# POPULATION v4 — v3 + BIPOP-STYLE RESTART REGIMES (2026-12-03,
# delimited addition)
#
# Everything above this block is v1 + v2 + v3, byte-untouched:
# run_population(), run_population_v2() and run_population_v3()
# remain exactly reproducible via their own flags. The single
# change against v3 is specified in
# ~/workspace/omni-mind-population-v4-results-2026-12-03.md
# SS2-SS4: the restart TRIGGER is v2's verbatim (all four legs,
# all constants — it decides WHEN a restart fires); what changes
# is what the restart DOES. Attempt 1 is the standard regime
# (mu=4, lam=16, sigma0=2.0 — v3's attempt 1 exactly). Later
# attempts alternate regimes by attempt number: even attempts
# run INFLATED-SIGMA (mu=4, lam=16, sigma0=4.0 = 2 x SIGMA0);
# odd attempts >= 3 run DOUBLED-POPULATION (mu=8, lam=32,
# sigma0=2.0). The alternation adapts Auger & Hansen's
# BIPOP-CMA-ES two-regime restart idea to this campaign's
# sequential, trigger-driven, shared-1000-eval structure (the
# adaptation, including where it departs from BIPOP, is stated
# in the results file SS3). Tier-3 is always on in v4 (v4 is
# v3 + regimes). With regimes disabled (--no-regimes), every
# attempt is standard and v4 reproduces v3 bit-for-bit (the
# control, results file SS6).
# ---------------------------------------------------------------------------

V4_SIGMA_MULT = 2.0   # inflated-sigma regime: sigma0 multiplier
V4_POP_MULT = 2       # doubled-population regime: mu/lam multiplier


def _v4_regime(attempt_no, regimes):
    """(name, mu, lam, sigma0) for an attempt under the v4
    regime schedule. With regimes off, or for attempt 1, this
    is always the standard regime."""
    if not regimes or attempt_no == 1:
        return ("standard", MU, LAM, SIGMA0)
    if attempt_no % 2 == 0:
        return ("inflated-sigma", MU, LAM, SIGMA0 * V4_SIGMA_MULT)
    return ("doubled-population", MU * V4_POP_MULT,
            LAM * V4_POP_MULT, SIGMA0)


def run_population_v4(seed, max_evals=1000, regimes=True):
    """One seed's (mu,lambda) run: v3 (restart-on-collapse +
    tier-3 tie-break) plus, iff regimes, the BIPOP-style
    restart-regime schedule of SS2. A line-for-line port of
    run_population_v3 except the per-attempt (mu, lam, sigma0)
    and the regime bookkeeping; with regimes=False every
    attempt is standard and it reproduces v3 exactly (control
    SS6.1 of the v4 results file)."""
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
        d = _tier3_d(theta)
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
                dv = _tier3_d(t) if f[0] == 1 else None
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
        regime_name, mu_a, lam_a, sigma0_a = _v4_regime(
            attempt_no, regimes)
        att = {"attempt": attempt_no, "generations_completed": 0,
               "mean_path": [], "regime": regime_name,
               "mu": mu_a, "lam": lam_a, "sigma0": sigma0_a}
        att_start_evals = n_evals

        # --- Warm phase: a fresh 32-point LHS draw (gen 0). ---
        warm = []
        for pt in latin_hypercube(BOUNDS, WARM_K, rng):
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

        if arch_fit[0] == 0 or n_evals >= max_evals:
            att["evals_spent"] = n_evals - att_start_evals
            attempts.append(att)
            break

        # --- Fresh ES, under this attempt's regime. ---
        m0 = np.mean([np.array(p[0], dtype=float) for p in parents],
                     axis=0)
        sub_seed = int(rng.integers(0, 2**31 - 1))
        es = PopulationCMAES(BOUNDS, m0, mu_a, lam_a,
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
                    "opens_regime": _v4_regime(attempt_no + 1,
                                               regimes)[0],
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
        "regimes_enabled": bool(regimes),
        "eval_log": [(a, g, list(t), [f[0], -f[1]], s)
                     for (a, g, t, f, s) in eval_log],
    }
    return rec



# ---------------------------------------------------------------------------
# POPULATION v5 — v4 + STATE-KEYED ATTEMPT-2 REGIME (2026-12-03,
# delimited addition)
#
# Everything above this block is v1 + v2 + v3 + v4, byte-untouched:
# run_population(), run_population_v2(), run_population_v3() and
# run_population_v4() remain exactly reproducible via their own
# flags. The single change against v4 is specified in
# ~/workspace/omni-mind-population-v5-results-2026-12-03.md SS2:
# attempt 2's restart regime is chosen by the NEW attempt's
# warm-best state instead of by attempt number — after the
# attempt's generation-0 LHS draw is evaluated, warm best
# >= 2 errors deals INFLATED-SIGMA (mu=4, lam=16, sigma0=4.0,
# v4's attempt-2 settings exactly) and warm best <= 1 error
# deals STANDARD (mu=4, lam=16, sigma0=2.0, v1-v3's sigma0
# exactly). Attempts >= 3 keep v4's _v4_regime schedule
# untouched (the doubled-population rule is not redesigned).
# Tier-3 and the v2 trigger are v4's verbatim. With state-keying
# disabled (--no-statekey), every regime comes from _v4_regime
# and v5 reproduces v4 bit-for-bit (the control, results
# file SS5).
# ---------------------------------------------------------------------------

def run_population_v5(seed, max_evals=1000, statekey=True):
    """One seed's (mu,lambda) run: v4 (restart-on-collapse +
    tier-3 tie-break + BIPOP-style restart regimes) with ONE
    change, SS2 of the v5 results file: attempt 2's regime is
    keyed to the new attempt's warm-best state instead of its
    attempt number (warm best >= 2 errors -> inflated-sigma,
    sigma0 = 4.0; <= 1 error -> standard, sigma0 = 2.0; both
    at mu=4, lam=16, so only the ES birth sigma0 is deferred
    until after the warm draw). Attempts >= 3 keep the v4
    schedule verbatim via _v4_regime. A line-for-line port of
    run_population_v4 except the attempt-2 regime choice and
    its bookkeeping; with statekey=False every attempt's
    regime comes from _v4_regime and it reproduces v4 exactly
    (control SS5.1 of the v5 results file)."""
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
        d = _tier3_d(theta)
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
                dv = _tier3_d(t) if f[0] == 1 else None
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
        for pt in latin_hypercube(BOUNDS, WARM_K, rng):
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
        es = PopulationCMAES(BOUNDS, m0, mu_a, lam_a,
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


# ---------------------------------------------------------------------------
# POPULATION v6 — v5 + THE RIM TRIGGER (2026-12-03, delimited
# addition)
#
# Everything above this block is v1 + v2 + v3 + v4 + v5,
# byte-untouched: run_population(), run_population_v2(),
# run_population_v3(), run_population_v4() and
# run_population_v5() remain exactly reproducible via their
# own flags, and the standing default still runs v5. The
# single change against v5 is specified in
# ~/workspace/omni-mind-population-v6-results-2026-12-03.md
# SS2/SS4: a SECOND trigger family for the rim state, in the
# v2 trigger's exact style and with its exact constants
# (RESTART_G / RESTART_W / RESTART_F / RESTART_MIN_REMAINING)
# -- the attempt's best-ever has EXACTLY 1 error AND has not
# improved for >= RESTART_G consecutive completed generations
# AND <= 1 distinct theta among the generation's selected
# parents AND <= RESTART_F distinct thetas among the trailing
# RESTART_W completed generations' offspring, subject to the
# >= RESTART_MIN_REMAINING budget guard. The two families are
# disjoint by construction (the attempt best-ever is monotone:
# >= 2 band or == 1 band, never both). An attempt opened by a
# rim restart is state-keyed (sigma0 deferred to its warm
# best: >= 2 errors -> inflated-sigma 4.0, <= 1 error ->
# standard 2.0, mu=4/lam=16) whatever its attempt number;
# attempts opened by the collapse trigger keep v5's rules
# verbatim. With the rim leg disabled (--no-rim) no rim
# restart can occur, no attempt is rim-opened, and v6
# reproduces v5 bit-for-bit on every v5-schema field (the
# control, results file SS9).
# ---------------------------------------------------------------------------

def run_population_v6(seed, max_evals=1000, rim=True):
    """One seed's (mu,lambda) run: v5 (restart-on-collapse +
    tier-3 tie-break + BIPOP-style restart regimes + the
    attempt-2 warm-best state key) with ONE change, SS2/SS4
    of the v6 results file: a second trigger family for the
    rim state (attempt best-ever == 1 error, v2's stagnation
    / parent-collapse / sampler-collapse legs and constants
    verbatim), and the state key extended to any attempt a
    rim restart opens. A line-for-line port of
    run_population_v5 except the rim check, the keying
    condition, and their bookkeeping; with rim=False it
    reproduces v5 exactly (control SS9.1 of the v6 results
    file)."""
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
        d = _tier3_d(theta)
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
                dv = _tier3_d(t) if f[0] == 1 else None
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
    next_opened_by = "initial"

    while not run_done:
        attempt_no += 1
        opened_by = next_opened_by
        # v6 SS4: the state key deals this attempt iff v5's key
        # would (attempt 2) or a rim restart opened it (any
        # number). Both candidate regimes share mu/lam; sigma0
        # is deferred until the warm best is read (below).
        keyed = (attempt_no == 2) or (opened_by == "rim")
        if keyed:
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
               "regime_basis": regime_basis,
               "opened_by": opened_by}
        att_start_evals = n_evals

        # --- Warm phase: a fresh 32-point LHS draw (gen 0). ---
        warm = []
        for pt in latin_hypercube(BOUNDS, WARM_K, rng):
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
            # The state key (v5 SS2, extended by v6 SS4): deal
            # the keyed attempt's regime from the warm best's
            # error count.
            if att_best_fit[0] >= 2:
                regime_name = "inflated-sigma"
                sigma0_a = SIGMA0 * V4_SIGMA_MULT
            else:
                regime_name = "standard"
                sigma0_a = SIGMA0
            att["regime"] = regime_name
            att["sigma0"] = sigma0_a
            if opened_by == "rim" and attempt_no != 2:
                att["regime_basis"] = (
                    f"rim-opened attempt: warm-best state: "
                    f"{att_best_fit[0]} errors -> {regime_name}")
            else:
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
        es = PopulationCMAES(BOUNDS, m0, mu_a, lam_a,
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
                        if attempt_no + 1 == 2
                        else _v4_regime(attempt_no + 1,
                                        True)[0]),
                    "family": "collapse",
                })
                next_opened_by = "collapse"
                fired = True
                break
            # --- The v6 rim trigger (SS2): the same legs and
            # constants, the level leg re-aimed at exactly
            # 1 error. Disjoint from the collapse trigger by
            # construction (monotone attempt best-ever). ---
            if (rim
                    and att_best_fit[0] == 1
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
                    "opens_regime": "state-keyed",
                    "family": "rim",
                })
                next_opened_by = "rim"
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
                      "opened_by": a["opened_by"],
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
        "statekey_enabled": True,
        "rim_enabled": bool(rim),
        "eval_log": [(a, g, list(t), [f[0], -f[1]], s)
                     for (a, g, t, f, s) in eval_log],
    }
    return rec


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-evals", type=int, default=1000)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--restart-on-collapse", action="store_true",
                    help="population v2: enable the restart-on-"
                         "collapse mechanism (run_population_v2)")
    ap.add_argument("--no-restart", action="store_true",
                    help="population v1 configuration, explicitly "
                         "(run_population, untouched)")
    ap.add_argument("--population-v3", action="store_true",
                    help="population v3: v2 + the tier-3 tie-break "
                         "in the selection ranking "
                         "(run_population_v3)")
    ap.add_argument("--no-tier3", action="store_true",
                    help="with --population-v3: disable the tier-3 "
                         "tie-break (the v3 control path; must "
                         "reproduce v2 exactly)")
    ap.add_argument("--population-v4", action="store_true",
                    help="population v4: v3 + BIPOP-style restart "
                         "regimes (run_population_v4)")
    ap.add_argument("--no-regimes", action="store_true",
                    help="with --population-v4: disable the "
                         "restart-regime schedule (the v4 control "
                         "path; must reproduce v3 exactly)")
    ap.add_argument("--population-v5", action="store_true",
                    help="population v5: v4 + the attempt-2 regime "
                         "keyed to the new attempt's warm-best "
                         "state (run_population_v5). The standing "
                         "configuration (adopted 2026-12-03): a "
                         "bare invocation runs this too")
    ap.add_argument("--no-statekey", action="store_true",
                    help="with --population-v5 (or the standing "
                         "default): disable the warm-best state "
                         "keying (the v5 control path; must "
                         "reproduce v4 exactly)")
    ap.add_argument("--population-v6", action="store_true",
                    help="population v6: v5 + the rim trigger "
                         "(a second trigger family for the "
                         "1-error rim state) and the state key "
                         "extended to rim-opened attempts "
                         "(run_population_v6). A candidate under "
                         "test, NOT the standing configuration")
    ap.add_argument("--no-rim", action="store_true",
                    help="with --population-v6: disable the rim "
                         "trigger (the v6 control path; must "
                         "reproduce v5 exactly)")
    args = ap.parse_args()
    if args.restart_on_collapse and args.no_restart:
        ap.error("--restart-on-collapse and --no-restart conflict")
    if args.no_tier3 and not args.population_v3:
        ap.error("--no-tier3 is only meaningful with "
                 "--population-v3")
    if args.no_regimes and not args.population_v4:
        ap.error("--no-regimes is only meaningful with "
                 "--population-v4")
    if args.no_statekey and (args.no_restart
                             or args.restart_on_collapse
                             or args.population_v3
                             or args.population_v4
                             or args.population_v6):
        ap.error("--no-statekey is only meaningful with "
                 "--population-v5 (the standing configuration)")
    if args.no_rim and not args.population_v6:
        ap.error("--no-rim is only meaningful with "
                 "--population-v6")
    if args.population_v6 and (args.restart_on_collapse
                               or args.no_restart
                               or args.population_v3
                               or args.no_tier3
                               or args.population_v4
                               or args.no_regimes
                               or args.population_v5
                               or args.no_statekey):
        ap.error("--population-v6 already includes the v2 "
                 "restart mechanism, the v3 tier-3 tie-break, "
                 "the v4 regime machinery and the v5 state "
                 "key; do not combine it with "
                 "--restart-on-collapse / --no-restart / "
                 "--population-v3 / --no-tier3 / "
                 "--population-v4 / --no-regimes / "
                 "--population-v5 / --no-statekey")
    if args.population_v3 and (args.restart_on_collapse
                               or args.no_restart):
        ap.error("--population-v3 already includes the v2 "
                 "restart mechanism; do not combine it with "
                 "--restart-on-collapse / --no-restart")
    if args.population_v4 and (args.restart_on_collapse
                               or args.no_restart
                               or args.population_v3
                               or args.no_tier3):
        ap.error("--population-v4 already includes the v2 "
                 "restart mechanism and the v3 tier-3 tie-break; "
                 "do not combine it with --restart-on-collapse / "
                 "--no-restart / --population-v3 / --no-tier3")
    if args.population_v5 and (args.restart_on_collapse
                               or args.no_restart
                               or args.population_v3
                               or args.no_tier3
                               or args.population_v4
                               or args.no_regimes):
        ap.error("--population-v5 already includes the v2 "
                 "restart mechanism, the v3 tier-3 tie-break and "
                 "the v4 regime machinery; do not combine it "
                 "with --restart-on-collapse / --no-restart / "
                 "--population-v3 / --no-tier3 / --population-v4 "
                 "/ --no-regimes")
    standing = not (args.no_restart or args.restart_on_collapse
                    or args.population_v3 or args.population_v4
                    or args.population_v5 or args.population_v6)
    if args.population_v6:
        rec = run_population_v6(args.seed, args.max_evals,
                                rim=not args.no_rim)
        tc = rec["tier3_counts"]
        line = (f"seed {args.seed}: {'PASS' if rec['pass'] else 'FAIL'} "
                f"theta={tuple(rec['best_theta'])} "
                f"errors={rec['best_errors']} margin={rec['best_margin']} "
                f"evals={rec['evals']} unique={rec['unique']} "
                f"gens={rec['generations_completed']} "
                f"restarts={len(rec['restarts'])} "
                f"attempts={len(rec['attempts'])} "
                f"rim={'off' if args.no_rim else 'on'} "
                f"t3decisions={sum(tc.values())}")
    elif args.population_v5 or standing:
        # Standing configuration (adopted 2026-12-03): with no
        # version selector, the run IS population v5.
        rec = run_population_v5(args.seed, args.max_evals,
                                statekey=not args.no_statekey)
        tc = rec["tier3_counts"]
        line = (f"seed {args.seed}: {'PASS' if rec['pass'] else 'FAIL'} "
                f"theta={tuple(rec['best_theta'])} "
                f"errors={rec['best_errors']} margin={rec['best_margin']} "
                f"evals={rec['evals']} unique={rec['unique']} "
                f"gens={rec['generations_completed']} "
                f"restarts={len(rec['restarts'])} "
                f"attempts={len(rec['attempts'])} "
                f"statekey={'off' if args.no_statekey else 'on'} "
                f"t3decisions={sum(tc.values())}")
    elif args.population_v4:
        rec = run_population_v4(args.seed, args.max_evals,
                                regimes=not args.no_regimes)
        tc = rec["tier3_counts"]
        line = (f"seed {args.seed}: {'PASS' if rec['pass'] else 'FAIL'} "
                f"theta={tuple(rec['best_theta'])} "
                f"errors={rec['best_errors']} margin={rec['best_margin']} "
                f"evals={rec['evals']} unique={rec['unique']} "
                f"gens={rec['generations_completed']} "
                f"restarts={len(rec['restarts'])} "
                f"attempts={len(rec['attempts'])} "
                f"regimes={'off' if args.no_regimes else 'on'} "
                f"t3decisions={sum(tc.values())}")
    elif args.population_v3:
        rec = run_population_v3(args.seed, args.max_evals,
                                tier3=not args.no_tier3)
        tc = rec["tier3_counts"]
        line = (f"seed {args.seed}: {'PASS' if rec['pass'] else 'FAIL'} "
                f"theta={tuple(rec['best_theta'])} "
                f"errors={rec['best_errors']} margin={rec['best_margin']} "
                f"evals={rec['evals']} unique={rec['unique']} "
                f"gens={rec['generations_completed']} "
                f"restarts={len(rec['restarts'])} "
                f"attempts={len(rec['attempts'])} "
                f"tier3={'off' if args.no_tier3 else 'on'} "
                f"t3decisions={sum(tc.values())}")
    elif args.restart_on_collapse:
        rec = run_population_v2(args.seed, args.max_evals)
        line = (f"seed {args.seed}: {'PASS' if rec['pass'] else 'FAIL'} "
                f"theta={tuple(rec['best_theta'])} "
                f"errors={rec['best_errors']} margin={rec['best_margin']} "
                f"evals={rec['evals']} unique={rec['unique']} "
                f"gens={rec['generations_completed']} "
                f"restarts={len(rec['restarts'])} "
                f"attempts={len(rec['attempts'])}")
    else:
        rec = run_population(args.seed, args.max_evals)
        line = (f"seed {args.seed}: {'PASS' if rec['pass'] else 'FAIL'} "
                f"theta={tuple(rec['best_theta'])} "
                f"errors={rec['best_errors']} margin={rec['best_margin']} "
                f"evals={rec['evals']} unique={rec['unique']} "
                f"gens={rec['generations_completed']}")
    print(line)
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1))
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
