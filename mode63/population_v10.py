#!/usr/bin/env python3
"""Population v10 CANDIDATE — the scoped key (2026-12-03).

ONE single-variable change against the population v9
candidate (REJECTED on the mlp hard bar by one seed and on
the QUAD bar; see
~/workspace/omni-mind-population-v9-results-2026-12-03.md):
in the champion-profile key, the DEEP-MISS leg (cm <=
DEEP_MISS) may fire ONLY when the probed champion's error
count is >= DEEP_MISS_MIN_ERRORS (= 2). At 1 error the leg
never fires; the read falls through to the thin leg,
exactly as a cm > DEEP_MISS champion does in v9. The
evidence (v9 S5/S6): the deep-miss leg fired 8 times at 1
error — all 8 on mlp, all 8 false positives (v5 passes
every one of those runs unkeyed; seed 30's firing was
fatal) — while its genuine evidence base is QUAD's
fat-basin champions at 2-7 errors. The thin leg (all 31
SUM firings) is untouched by the scoping and is the key's
entire productive output. Everything else — the key's
other leg, the probe, the constants (KEY_STAG = 5,
DEEP_MISS = -5, CONF_THIN = 1.85), the read timing, the
latch semantics, v9's key-as-restart dealing, the budget
guard and budget accounting, the v5 substrate — is v9
verbatim.

IMPLEMENTATION: run_v10_general is a line-for-line port of
population_v9.run_v9_general with exactly four registered
differences (W1-W4, in
~/workspace/omni-mind-population-v10-results-2026-12-03.md
S1): W1 names/docstring/CLI and the record fields (the
three carried-over fields plus "scope_rule"); W2 the
scope parameter ("scoped" = the candidate, "unscoped" =
v9 verbatim) recorded on every record; W3 THE CHANGE —
the deep-miss leg's error-count gate inside key_reading;
W4 the fidelity harness (keying="v5" spot controls against
the stored v5 records — the same 12 controls v9 used —
plus keying="keyed"/scope="unscoped" spot controls
against the stored v9 keyed records). With keying="v5"
the port must reproduce the stored v5 records exactly,
and with scope="unscoped" it must reproduce v9's keyed
records bit-for-bit — both measured before any treatment
run. population.py, tuner.py, neurongrowth.py, task2.py,
population_v7.py, population_v8.py and population_v9.py
are NOT modified.

CLI (one task per process — population._tier3_d caches by
theta across a process, so datasets are never swapped
mid-process, the task2.py discipline):
  python3 population_v10.py fidelity-mlp [seeds...]
  python3 population_v10.py fidelity-quad ARCH [seeds...]
  python3 population_v10.py fidelity-sum24 [seeds...]
  python3 population_v10.py fidelity-v9 SUITE [seeds...]
  python3 population_v10.py suite-quad ARCH KEYING SCOPE OUTDIR
  python3 population_v10.py suite-mlp KEYING SCOPE OUTDIR
  python3 population_v10.py suite-sum24 KEYING SCOPE OUTDIR
  python3 population_v10.py suite-sum14 KEYING SCOPE OUTDIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from tuner import eval_mlp_sim, latin_hypercube
import population as pop
from population import (PopulationCMAES, MU, LAM, WARM_K, SIGMA0,
                        RESTART_G, RESTART_W, RESTART_F,
                        RESTART_MIN_REMAINING, V4_SIGMA_MULT,
                        CENSUS_STALLS, DEEP_RIM, _v4_regime)
import neurongrowth as ng

# SUM14's frozen dataset, verbatim from the v6 experiment's
# mode63/task3.py (minted and frozen in
# ~/workspace/omni-mind-population-v6-results-2026-12-03.md S8;
# that file does not exist in this work copy). Label +1 iff
# x0 + x1 + x2 >= 14.
SUM14_DATASET = [
    ((-5, 9, 10), 1), ((-5, 10, 9), 1), ((0, 5, 9), 1),
    ((0, 6, 8), 1), ((-5, 10, 10), 1), ((0, 5, 10), 1),
    ((0, 6, 9), 1), ((10, 10, 10), 1), ((0, 7, 10), 1),
    ((-5, 8, 10), -1), ((-5, 9, 9), -1), ((-5, 10, 8), -1),
    ((0, 3, 10), -1), ((-5, 7, 10), -1), ((-5, 8, 9), -1),
    ((-5, 9, 8), -1), ((-10, -10, -10), -1), ((-10, 10, 10), -1),
]

# The thin-basin signature (pre-registered): the adopted QUAD
# witnesses sit at margin 153 (0 errors); the design-time probe's
# thin 1-error candidate sat at 156; v5's absorbing near-miss
# basins sit at 180-190. THIN := margin <= 165 at errors <= 2.
THIN_MARGIN = 165
THIN_MAX_ERRORS = 2

V10_FIELDS = ("keying_rule", "keying_trace", "margin_profile",
              "scope_rule")

# The champion-profile key (registered constants; evidence in
# the v8 results report S1.2, frozen into v9's S1 verbatim).
# KEY_STAG is a chosen constant; DEEP_MISS / CONF_THIN are
# the midpoints of the gaps observed in the stored champions.
# DEEP_MISS_MIN_ERRORS is v10's one change (W3): the
# deep-miss leg's evidence base (v9 S5) sits at >= 2 errors;
# its 1-error firings were 8/8 false positives.
KEY_STAG = 5
DEEP_MISS = -5
CONF_THIN = 1.85
DEEP_MISS_MIN_ERRORS = 2


# =======================================================================
# Margin-distribution instrumentation (read-only; S4)
# =======================================================================

def _level_stats(margins):
    ms = sorted(margins)
    n = len(ms)

    def pct(p):
        # Nearest-rank percentile on the sorted margins.
        k = max(1, int(np.ceil(p * n)))
        return ms[min(k, n) - 1]

    return {"n": n, "min": ms[0], "p25": pct(0.25),
            "median": pct(0.5), "max": ms[-1]}


def margin_profile(eval_log):
    """Margin distribution over the DISTINCT thetas a run
    evaluated, per error level — computed identically for live
    v7 records and for stored v5 records (the paired control).
    eval_log entries: (attempt, gen, theta, [errors, margin],
    selected)."""
    seen = {}
    selected = {}
    for ent in eval_log:
        _a, _g, theta, fit, sel = ent
        key = tuple(theta)
        seen[key] = (fit[0], fit[1])
        if sel:
            selected[key] = (fit[0], fit[1])
    levels = {}
    for (e, m) in seen.values():
        levels.setdefault(e, []).append(m)
    sel_levels = {}
    for (e, m) in selected.values():
        sel_levels.setdefault(e, []).append(m)
    thin = sum(1 for (e, m) in seen.values()
               if e <= THIN_MAX_ERRORS and m <= THIN_MARGIN)
    return {
        "levels": {str(e): _level_stats(ms)
                   for e, ms in sorted(levels.items())},
        "selected_levels": {str(e): _level_stats(ms)
                            for e, ms in sorted(sel_levels.items())},
        "thin_visit": thin > 0,
        "thin_count": thin,
        "thin_rule": (f"errors <= {THIN_MAX_ERRORS} and "
                      f"margin <= {THIN_MARGIN}"),
    }


# =======================================================================
# run_v10_general — run_v9_general + the scoped key (W1-W4)
# =======================================================================

def run_v10_general(seed, bounds, eval_fn, d_fn, max_evals=1000,
                    statekey=True, keying="keyed", scope="scoped"):
    def evaluate(theta):
        e, m = eval_fn(tuple(int(v) for v in theta))[:2]
        return e, m

    # The champion probe (v8's T5, verbatim). One evaluator
    # call, uncounted (the tier-3 d_fn precedent); a pure
    # function of theta — no rng, no budget, no cache
    # interaction.
    def probe(theta):
        e, m, _errs, cases = eval_fn(tuple(int(v) for v in theta))
        misses = [lab * sc for (_x, lab, y, sc) in cases
                  if y != lab]
        cm = max(misses) if misses else None
        conf = m / (len(cases) - e) if len(cases) > e else None
        return e, m, cm, conf

    def key_reading(cm, conf, errors):
        # The registered key (v8 S1.2, v9 verbatim) with the
        # ONE v10 change (W3): the deep-miss leg is scoped —
        # it fires only when the champion's error count is
        # >= DEEP_MISS_MIN_ERRORS. At 1 error the leg never
        # fires and the read falls through to the thin leg,
        # exactly as a cm > DEEP_MISS champion does in v9.
        # Under scope="unscoped" the leg is v9-verbatim.
        if (cm is not None and cm <= DEEP_MISS
                and (scope != "scoped"
                     or errors >= DEEP_MISS_MIN_ERRORS)):
            return "invert"
        if conf is not None and conf < CONF_THIN:
            return "invert"
        return "v5"

    # U2/U4: keying state. The direction flag is per attempt:
    # an undealt attempt is born unlatched (v8 verbatim); an
    # attempt dealt by a key-restart is born latched (its
    # direction was dealt, not flipped into). The trace, the
    # key-restart list and the sort counters are run-level.
    latch = {"invert": False}
    pending_dealt_invert = False
    keying_reads = []
    key_restarts = []
    dealt_attempts = []
    inv_sorts = {"warm": 0, "generation": 0}

    def sel_fit(fit):
        # The selection ranking's view of fitness (v8's T2,
        # verbatim). v5 ranks (errors, -margin): among equal
        # errors the HIGHER margin is selected. Latched (in
        # v9: born latched, in a dealt attempt), the ranking
        # is v7's (errors, +margin): among equal errors the
        # LOWER margin is selected — the candidate closest to
        # the decision boundary. The error tier dominates
        # identically under both.
        if latch["invert"]:
            return (fit[0], -fit[1])
        return fit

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
    # (errors, -margin) comparison — v2/v3 verbatim, NOT the
    # lever key (the v3 scoping precedent).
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
        # U2: a key-dealt attempt is born latched under the
        # dealt direction (from its warm sort); every other
        # attempt starts v5-directed (v8 verbatim).
        latch["invert"] = pending_dealt_invert
        pending_dealt_invert = False
        if latch["invert"]:
            dealt_attempts.append({
                "attempt": attempt_no, "direction": "invert",
                "via": "key-restart"})
        att_best_err = None      # T5: error-tier stagnation tracking
        att_err_improve_gen = 0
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
        warm.sort(key=lambda ft: (sel_fit(ft[0]),
                                  dkey(ft[1], ft[0]), ft[1]))
        if latch["invert"]:
            inv_sorts["warm"] += 1
        note_selection(warm, [t for (_f, t) in warm[:mu_a]],
                       [t for (_f, t) in v2_order[:mu_a]],
                       attempt_no, 0, "warm")
        # T3 (v7's S3): the attempt-best tracker reads the
        # PLAIN-key minimum (v5 semantics), never the sorted
        # head — the restart trigger's inputs are v5's
        # verbatim.
        att_best_fit, att_best_theta = min(
            warm, key=lambda ft: (ft[0], ft[1]))
        att_last_improve_gen = 0
        att_best_err = att_best_fit[0]  # T5: warm best is the
        att_err_improve_gen = 0         # generation-0 baseline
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
        key_fired = False  # U3/U5: this attempt was ended by the key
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
                    if f[0] < att_best_err:
                        att_best_err = f[0]
                        att_err_improve_gen = gen
                if f[0] == 0:
                    hit_zero = True
                    break
            if hit_zero or n_evals >= max_evals:
                # Run ends mid-generation: no selection/update from
                # a partial generation (v1/v2/v3 semantics).
                run_done = True
                break
            # Truncation selection: fitness (under the keyed
            # plateau direction), then tier-3, then theta
            # lexicographic.
            v2_order = sorted(
                offspring, key=lambda rec: (rec[0], rec[1]))
            offspring.sort(key=lambda rec: (sel_fit(rec[0]),
                                            dkey(rec[1],
                                                 rec[0]),
                                            rec[1]))
            if latch["invert"]:
                inv_sorts["generation"] += 1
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

            # --- U3: the champion-profile key read (v8's key:
            # same timing — end of a completed generation,
            # before the trigger — same probe, same stagnation
            # condition; v10's W3 scopes the deep-miss leg
            # inside key_reading, nothing here changes). The
            # ACT differs: an INVERT reading no longer flips
            # this attempt's direction. Subject to the restart
            # machinery's own budget guard
            # (RESTART_MIN_REMAINING, the v2 trigger's guard),
            # it ENDS the attempt at this generation boundary
            # and deals a fresh attempt under the latched
            # direction from its warm sort (U2). If the guard
            # fails, the read is traced with acted=False and
            # the attempt continues under v5 (v9 has no flip).
            # The probe consumes no budget and no rng; under
            # keying="v5" no read ever happens. ---
            if (keying == "keyed" and not latch["invert"]
                    and att_best_fit[0] >= 1
                    and gen - att_err_improve_gen >= KEY_STAG):
                _pe, _pm, cm, conf = probe(att_best_theta)
                reading = key_reading(cm, conf, _pe)
                acted = (reading == "invert"
                         and max_evals - n_evals
                         >= RESTART_MIN_REMAINING)
                keying_reads.append({
                    "attempt": attempt_no, "generation": gen,
                    "at_eval": n_evals,
                    "stag_e": gen - att_err_improve_gen,
                    "champion_theta": list(att_best_theta),
                    "champion_errors": _pe,
                    "champion_margin": _pm,
                    "closest_miss": cm, "confidence": conf,
                    "reading": reading,
                    "acted": acted})
                if acted:
                    key_restarts.append({
                        "after_attempt": attempt_no,
                        "at_eval": n_evals,
                        "at_total_generation": total_gens,
                        "attempt_generations": gen,
                        "champion_theta": list(att_best_theta),
                        "champion_errors": _pe,
                        "champion_margin": _pm,
                        "closest_miss": cm, "confidence": conf,
                        "stag_e": gen - att_err_improve_gen,
                        "opens_attempt": attempt_no + 1,
                        "opens_direction": "invert"})
                    pending_dealt_invert = True
                    key_fired = True
                    break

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
        if not fired and not key_fired:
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
        "keying_rule": keying,
        "scope_rule": scope,
        "keying_trace": {
            "reads": keying_reads,
            "key_restarts": key_restarts,
            "dealt_attempts": dealt_attempts,
            "chosen_direction": (
                "invert" if dealt_attempts else "v5"),
            "inverted_sorts": inv_sorts},
        "eval_log": [(a, g, list(t), [f[0], -f[1]], s)
                     for (a, g, t, f, s) in eval_log],
    }
    rec["margin_profile"] = margin_profile(rec["eval_log"])
    return rec


# =======================================================================
# Task wiring (one task per process)
# =======================================================================

def mlp_ev(theta, margin_cap=pop.MARGIN_CAP):
    return eval_mlp_sim(*theta, margin_cap=margin_cap)


V9_FIELDS = ("keying_rule", "keying_trace", "margin_profile")


def strip_v10(rec):
    rec = dict(rec)
    for k in V10_FIELDS:
        rec.pop(k, None)
    return rec


def strip_v9(rec):
    rec = dict(rec)
    for k in V9_FIELDS:
        rec.pop(k, None)
    return rec


def check_fidelity(rec, stored, label, strip_mine=strip_v10,
                   strip_stored=None):
    mine = json.loads(json.dumps(strip_mine(rec)))
    if strip_stored is not None:
        stored = strip_stored(stored)
    same = mine == stored
    print(f"fidelity {label}: "
          f"{'IDENTICAL' if same else 'DIFFERS'}"
          f" (stored pass={stored['pass']}, evals={stored['evals']};"
          f" mine pass={rec['pass']}, evals={rec['evals']})",
          flush=True)
    if not same:
        for k in sorted(set(mine) | set(stored)):
            if mine.get(k) != stored.get(k):
                print(f"  field differs: {k}")
    return same


def fidelity_mlp(seeds):
    stored_dir = ROOT / "population-v5-run-2026-12-03"
    ok = True
    for s in seeds:
        stored = json.loads(
            (stored_dir / f"seed{s:02d}.json").read_text())
        rec = run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                              pop._tier3_d, max_evals=1000,
                              statekey=True, keying="v5",
                              scope="unscoped")
        ok = check_fidelity(rec, stored, f"mlp seed {s}") and ok
    print("FIDELITY-MLP:", "PASS" if ok else "FAIL")
    return ok


def fidelity_quad(arch, seeds):
    stored_dir = ROOT / "neuron-growth-run-2026-12-03" / arch
    spec = ng.ARCHS[arch]
    ev = ng.arch_eval_fn(arch)
    dfn = ng.arch_d_fn(arch)
    ok = True
    for s in seeds:
        stored = json.loads(
            (stored_dir / f"seed{s:02d}.json").read_text())
        rec = run_v10_general(s, spec["bounds"], ev, dfn,
                              max_evals=1000, statekey=True,
                              keying="v5", scope="unscoped")
        ok = check_fidelity(rec, stored, f"{arch} seed {s}") and ok
    print(f"FIDELITY-QUAD-{arch}:", "PASS" if ok else "FAIL")
    return ok


def fidelity_sum24(seeds):
    stored_dir = ROOT / "task2-run-2026-12-03"
    import tuner
    tuner.DATASET = ng_task2_dataset()
    ok = True
    for s in seeds:
        stored = json.loads(
            (stored_dir / f"seed{s:02d}.json").read_text())
        rec = run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                              pop._tier3_d, max_evals=1000,
                              statekey=True, keying="v5",
                              scope="unscoped")
        ok = check_fidelity(rec, stored, f"sum24 seed {s}") and ok
    print("FIDELITY-SUM24:", "PASS" if ok else "FAIL")
    return ok


# W4, second layer: with keying="keyed" and scope="unscoped"
# the port must reproduce v9's stored KEYED records
# bit-for-bit — the direct lever-off reproduction of the
# parent candidate. Spot controls chosen to cover every
# firing type in v9's traces (see the results report S1).
V9_KEYED_CONTROLS = {
    "mlp": [3, 4, 12, 30],
    "sum24": [10],
    "sum14": [5],
    "quad-mlp7": [1],
    "quad-mlp2l": [4],
}


def fidelity_v9(suite, seeds):
    stored_dir = (ROOT / "population-v9-run-2026-12-03"
                  / f"{suite}-keyed")
    ok = True
    for s in seeds:
        stored = json.loads(
            (stored_dir / f"seed{s:02d}.json").read_text())
        if suite == "mlp":
            rec = run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                                  pop._tier3_d, max_evals=1000,
                                  statekey=True, keying="keyed",
                                  scope="unscoped")
        elif suite == "sum24":
            import tuner
            tuner.DATASET = ng_task2_dataset()
            rec = run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                                  pop._tier3_d, max_evals=1000,
                                  statekey=True, keying="keyed",
                                  scope="unscoped")
        elif suite == "sum14":
            import tuner
            tuner.DATASET = SUM14_DATASET
            rec = run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                                  pop._tier3_d, max_evals=1000,
                                  statekey=True, keying="keyed",
                                  scope="unscoped")
        elif suite in ("quad-mlp7", "quad-mlp2l"):
            arch = suite.split("-", 1)[1]
            spec = ng.ARCHS[arch]
            rec = run_v10_general(s, spec["bounds"],
                                  ng.arch_eval_fn(arch),
                                  ng.arch_d_fn(arch),
                                  max_evals=1000, statekey=True,
                                  keying="keyed", scope="unscoped")
        else:
            raise SystemExit(f"unknown suite {suite}")
        ok = check_fidelity(rec, stored, f"v9-{suite} seed {s}",
                            strip_stored=strip_v9) and ok
    print(f"FIDELITY-V9-{suite}:", "PASS" if ok else "FAIL")
    return ok


def ng_task2_dataset():
    import task2
    return task2.TASK2_DATASET


def write_suite(recs, outdir, label):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for rec in recs:
        (out / f"seed{rec['seed']:02d}.json").write_text(
            json.dumps(rec, indent=1, sort_keys=True))
        summary.append({
            "seed": rec["seed"], "pass": rec["pass"],
            "best_errors": rec["best_errors"],
            "best_margin": rec["best_margin"],
            "best_theta": rec["best_theta"],
            "evals": rec["evals"],
            "scope_rule": rec["scope_rule"],
            "thin_visit": rec["margin_profile"]["thin_visit"],
            "thin_count": rec["margin_profile"]["thin_count"],
            "chosen_direction":
                rec["keying_trace"]["chosen_direction"],
            "n_reads": len(rec["keying_trace"]["reads"]),
            "n_key_restarts":
                len(rec["keying_trace"]["key_restarts"]),
            "dealt_attempts":
                [d["attempt"]
                 for d in rec["keying_trace"]["dealt_attempts"]],
            "inverted_generations":
                rec["keying_trace"]["inverted_sorts"]["generation"],
        })
        print(f"[{label}] seed {rec['seed']}: pass={rec['pass']} "
              f"errors={rec['best_errors']} "
              f"margin={rec['best_margin']} evals={rec['evals']} "
              f"thin={rec['margin_profile']['thin_count']}",
              flush=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True))
    passes = sum(1 for r in recs if r["pass"])
    print(f"[{label}] suite: {passes}/{len(recs)} pass")
    return summary


def suite_quad(arch, keying, scope, outdir):
    spec = ng.ARCHS[arch]
    ev = ng.arch_eval_fn(arch)
    dfn = ng.arch_d_fn(arch)
    recs = [run_v10_general(s, spec["bounds"], ev, dfn,
                            max_evals=1000, statekey=True,
                            keying=keying, scope=scope)
            for s in range(1, 31)]
    return write_suite(recs, outdir, f"{arch}-{keying}")


def suite_mlp(keying, scope, outdir):
    recs = [run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                            pop._tier3_d, max_evals=1000,
                            statekey=True, keying=keying,
                            scope=scope)
            for s in range(1, 31)]
    return write_suite(recs, outdir, f"mlp-{keying}")


def suite_sum24(keying, scope, outdir):
    import tuner
    tuner.DATASET = ng_task2_dataset()
    recs = [run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                            pop._tier3_d, max_evals=1000,
                            statekey=True, keying=keying,
                            scope=scope)
            for s in range(1, 31)]
    return write_suite(recs, outdir, f"sum24-{keying}")


def suite_sum14(keying, scope, outdir):
    import tuner
    tuner.DATASET = SUM14_DATASET
    recs = [run_v10_general(s, list(pop.BOUNDS), mlp_ev,
                            pop._tier3_d, max_evals=1000,
                            statekey=True, keying=keying,
                            scope=scope)
            for s in range(1, 31)]
    return write_suite(recs, outdir, f"sum14-{keying}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=[
        "fidelity-mlp", "fidelity-quad", "fidelity-sum24",
        "fidelity-v9",
        "suite-quad", "suite-mlp", "suite-sum24", "suite-sum14"])
    ap.add_argument("rest", nargs="*")
    args = ap.parse_args()
    ok = True
    if args.mode == "fidelity-mlp":
        seeds = [int(v) for v in args.rest] or [1, 2, 9, 16, 30]
        ok = fidelity_mlp(seeds)
    elif args.mode == "fidelity-quad":
        arch = args.rest[0]
        seeds = [int(v) for v in args.rest[1:]] or [1, 10]
        ok = fidelity_quad(arch, seeds)
    elif args.mode == "fidelity-sum24":
        seeds = [int(v) for v in args.rest] or [1, 9, 16]
        ok = fidelity_sum24(seeds)
    elif args.mode == "fidelity-v9":
        suite = args.rest[0]
        seeds = ([int(v) for v in args.rest[1:]]
                 or V9_KEYED_CONTROLS[suite])
        ok = fidelity_v9(suite, seeds)
    elif args.mode == "suite-quad":
        suite_quad(args.rest[0], args.rest[1], args.rest[2],
                   args.rest[3])
    elif args.mode == "suite-mlp":
        suite_mlp(args.rest[0], args.rest[1], args.rest[2])
    elif args.mode == "suite-sum24":
        suite_sum24(args.rest[0], args.rest[1], args.rest[2])
    elif args.mode == "suite-sum14":
        suite_sum14(args.rest[0], args.rest[1], args.rest[2])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
