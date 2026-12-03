#!/usr/bin/env python3
"""Task 2 — second-task proof for the adopted v5 tuner (2026-12-03).

Runs the ADOPTED population v5 searcher (mode63/population.py,
run_population_v5, byte-untouched) cold on a second judgment task:
SUM24 — label +1 iff x0 + x1 + x2 >= 24, over the 18 cases below.
A different function class from the mlp task's pairwise majority
(>= 2 of 3 sensors >= 8), different inputs, different labels.

How the task is swapped without touching the searcher: every v5
fitness evaluation routes through tuner.eval_mlp_sim, which reads
the module-global tuner.DATASET at call time. This harness sets
that global to TASK2_DATASET before running. population.py is not
modified, and no v5 configuration (trigger, tier-3, regimes,
budget, bounds) is changed. (The record fields evaluated_stalls /
selected_stalls intersect run thetas with the MLP census list —
instrumentation only; on task 2 they merely report overlaps with
mlp census points and feed nothing.)

Landscape (full enumeration of the 63,869-point box, numpy mirror
of tuner.simulate_mlp cross-checked against eval_mlp_sim):
  SUM24: 50 zero-error thetas, 51 one-error thetas, max capped
         margin 23 at 1 error; baseline theta (-8,-8,-8,-5) has
         8 errors.
  mlp:   14 zero-error thetas, 312 one-error thetas, max capped
         margin 34 at 1 error; baseline theta has 3 errors.
SUM24's island is larger but its guidance shell is far thinner —
a pass cannot be attributed to a fatter island.

Modes (separate processes per mode: _tier3_d caches by theta
across the process, so the dataset is never swapped mid-process):
  python3 task2.py --control   # seeds 1, 9, 16 on the ORIGINAL
                               # dataset; records must equal the
                               # stored v5 records exactly.
  python3 task2.py --suite --out DIR
                               # seeds 1-30 on TASK2_DATASET,
                               # one seedNN.json per seed.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tuner  # noqa: E402

TASK2_DATASET = [
    ((10, 10, 10), 1), ((10, 10, 4), 1), ((9, 9, 6), 1),
    ((8, 8, 8), 1), ((10, 9, 5), 1), ((10, 10, 9), 1),
    ((7, 7, 10), 1), ((10, 7, 7), 1), ((9, 8, 7), 1),
    ((10, 10, 3), -1), ((9, 9, 5), -1), ((8, 8, 7), -1),
    ((10, 9, 4), -1), ((7, 7, 9), -1), ((10, 7, 6), -1),
    ((0, 10, 10), -1), ((5, 5, 5), -1), ((-10, -10, -10), -1),
]

V5_RECORDS = (Path(__file__).resolve().parent.parent /
              "population-v5-run-2026-12-03")


def normalized(rec):
    return json.loads(json.dumps(rec))


def control():
    import population
    ok = True
    for seed in (1, 9, 16):
        rec = normalized(population.run_population_v5(seed))
        stored = json.loads(
            (V5_RECORDS / f"seed{seed:02d}.json").read_text())
        same = rec == stored
        ok &= same
        print(f"control seed {seed}: {'IDENTICAL' if same else 'DIFFERS'}"
              f" (pass={rec['pass']}, evals={rec['evals']})")
    print("control:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def suite(out_dir):
    tuner.DATASET = TASK2_DATASET
    import population
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    passes = 0
    total_evals = 0
    for seed in range(1, 31):
        rec = normalized(population.run_population_v5(seed))
        (out / f"seed{seed:02d}.json").write_text(
            json.dumps(rec, indent=1) + "\n")
        passes += bool(rec["pass"])
        total_evals += rec["evals"]
        print(f"seed {seed:2d}: {'PASS' if rec['pass'] else 'FAIL'} "
              f"evals={rec['evals']:4d} best={rec['best_theta']} "
              f"errors={rec['best_errors']} margin={rec['best_margin']} "
              f"restarts={len(rec['restarts'])}")
    print(f"task2 suite: {passes}/30, total evals {total_evals}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.control:
        return control()
    if args.suite:
        if not args.out:
            ap.error("--suite needs --out DIR")
        return suite(args.out)
    ap.error("one of --control / --suite is required")


if __name__ == "__main__":
    sys.exit(main())
