#!/usr/bin/env python3
"""Single-seed v10 suite driver (2026-12-03).

Runs ONE seed of one suite under run_v10_general and prints
the full record as one compact JSON line on stdout; a human
digest goes to stderr. Mirrors mode63/run_v9_seed.py (the
per-seed discipline: each record lands on disk the moment
its run finishes, so a suite is never lost whole).

Usage:
  python3 run_v10_seed.py SUITE SEED KEYING SCOPE
  SUITE in {mlp, sum24, sum14, quad-mlp7, quad-mlp2l}
  KEYING in {keyed, v5}; SCOPE in {scoped, unscoped}
One task per process (the task2.py discipline).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import population as pop
import population_v10 as v10
import neurongrowth as ng


def main():
    suite, seed = sys.argv[1], int(sys.argv[2])
    keying, scope = sys.argv[3], sys.argv[4]
    if suite == "mlp":
        rec = v10.run_v10_general(seed, list(pop.BOUNDS), v10.mlp_ev,
                                  pop._tier3_d, max_evals=1000,
                                  statekey=True, keying=keying,
                                  scope=scope)
    elif suite == "sum24":
        import tuner
        tuner.DATASET = v10.ng_task2_dataset()
        rec = v10.run_v10_general(seed, list(pop.BOUNDS), v10.mlp_ev,
                                  pop._tier3_d, max_evals=1000,
                                  statekey=True, keying=keying,
                                  scope=scope)
    elif suite == "sum14":
        import tuner
        tuner.DATASET = v10.SUM14_DATASET
        rec = v10.run_v10_general(seed, list(pop.BOUNDS), v10.mlp_ev,
                                  pop._tier3_d, max_evals=1000,
                                  statekey=True, keying=keying,
                                  scope=scope)
    elif suite in ("quad-mlp7", "quad-mlp2l"):
        arch = suite.split("-", 1)[1]
        spec = ng.ARCHS[arch]
        rec = v10.run_v10_general(seed, spec["bounds"],
                                  ng.arch_eval_fn(arch),
                                  ng.arch_d_fn(arch),
                                  max_evals=1000, statekey=True,
                                  keying=keying, scope=scope)
    else:
        raise SystemExit(f"unknown suite {suite}")
    tr = rec["keying_trace"]
    print(f"[{suite}] seed {seed}: pass={rec['pass']} "
          f"errors={rec['best_errors']} margin={rec['best_margin']} "
          f"evals={rec['evals']} reads={len(tr['reads'])} "
          f"key_restarts={len(tr['key_restarts'])} "
          f"dealt={[d['attempt'] for d in tr['dealt_attempts']]} "
          f"chosen={tr['chosen_direction']}",
          file=sys.stderr, flush=True)
    print(json.dumps(rec, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
