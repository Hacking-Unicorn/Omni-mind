#!/usr/bin/env python3
"""Task 3 — the generality-certification task of the v6
experiment (2026-12-03). MINTED AND FROZEN in
~/workspace/omni-mind-population-v6-results-2026-12-03.md SS8
before any v6 run; NOT run until the v6 configuration was
frozen after the mlp and SUM24 suites.

The task: SUM14 — label +1 iff x0 + x1 + x2 >= 14, over the
18 cases below (9 positive / 9 negative, boundary-adjacent,
inputs in [-10, 10]; every label verified against the rule).
Selected by Stage 4's island-band method (full-box
enumeration, numpy mirror of tuner.eval_mlp_sim, cross-
checked against the recorded mlp and SUM24 censuses):
33 zero-error thetas (band [5, 60]), 59 one-error thetas,
max capped margin 29 at 1 error, baseline theta
(-8, -8, -8, -5) at 8 errors, shell D distribution
{1: 27, 2: 16, 3: 16}. Landscape comparison: mlp 14 / 312 /
34 / D {1..6}; SUM24 50 / 51 / 23 / D {1, 2} only.

The dataset swap works exactly as in task2.py: every
fitness evaluation routes through tuner.eval_mlp_sim, which
reads the module-global tuner.DATASET at call time. Neither
population.py nor tuner.py is modified by this harness.

Modes (separate processes per mode: _tier3_d caches by theta
across the process, so the dataset is never swapped
mid-process):
  python3 task3.py --control   # seeds 1, 9, 16 on the
                               # ORIGINAL dataset under
                               # run_population_v5; records must
                               # equal the stored v5 records
                               # exactly (proves the frozen v5
                               # path intact and the swap
                               # mechanism inert).
  python3 task3.py --suite --out DIR
                               # seeds 1-30 on TASK3_DATASET
                               # under run_population_v6. Run
                               # exactly once, last.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tuner  # noqa: E402

TASK3_DATASET = [
    ((-5, 9, 10), 1), ((-5, 10, 9), 1), ((0, 5, 9), 1),
    ((0, 6, 8), 1), ((-5, 10, 10), 1), ((0, 5, 10), 1),
    ((0, 6, 9), 1), ((10, 10, 10), 1), ((0, 7, 10), 1),
    ((-5, 8, 10), -1), ((-5, 9, 9), -1), ((-5, 10, 8), -1),
    ((0, 3, 10), -1), ((-5, 7, 10), -1), ((-5, 8, 9), -1),
    ((-5, 9, 8), -1), ((-10, -10, -10), -1), ((-10, 10, 10), -1),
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
    tuner.DATASET = TASK3_DATASET
    import population
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    passes = 0
    total_evals = 0
    for seed in range(1, 31):
        rec = normalized(population.run_population_v6(seed))
        (out / f"seed{seed:02d}.json").write_text(
            json.dumps(rec, indent=1) + "\n")
        passes += bool(rec["pass"])
        total_evals += rec["evals"]
        fams = [r["family"] for r in rec["restarts"]]
        print(f"seed {seed:2d}: {'PASS' if rec['pass'] else 'FAIL'} "
              f"evals={rec['evals']:4d} best={rec['best_theta']} "
              f"errors={rec['best_errors']} margin={rec['best_margin']} "
              f"restarts={len(rec['restarts'])} {fams}")
    print(f"task3 suite: {passes}/30, total evals {total_evals}")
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
