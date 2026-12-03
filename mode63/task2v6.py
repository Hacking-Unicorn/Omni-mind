#!/usr/bin/env python3
"""Task 2 under population v6 — the SUM24 suite of the v6
experiment (2026-12-03).

Runs run_population_v6 (mode63/population.py, the rim-trigger
candidate) cold on Stage 4's second task: SUM24 — label +1 iff
x0 + x1 + x2 >= 24, over the 18 cases in task2.py (imported
verbatim; this file does not redefine them). The dataset swap
works exactly as in task2.py: every fitness evaluation routes
through tuner.eval_mlp_sim, which reads the module-global
tuner.DATASET at call time. The v6 mechanism and constants are
population.py's; nothing about them is changed here.

Modes (separate processes per mode: _tier3_d caches by theta
across the process, so the dataset is never swapped
mid-process):
  python3 task2v6.py --control   # SUM24 seed 9 with the rim
                               # leg OFF; the record must equal
                               # task2's stored v5 record on
                               # every v5-schema field (full
                               # eval log included).
  python3 task2v6.py --suite --out DIR
                               # seeds 1-30 on TASK2_DATASET
                               # under run_population_v6.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tuner  # noqa: E402
from task2 import TASK2_DATASET  # noqa: E402

TASK2_RECORDS = (Path(__file__).resolve().parent.parent /
                 "task2-run-2026-12-03")

# Fields v6 adds on top of the v5 record schema (bookkeeping);
# the control compares every v5-schema field exactly.
V6_TOP = {"rim_enabled"}
V6_ATTEMPT = {"opened_by"}
V6_RESTART = {"family"}


def strip_v6(rec):
    rec = {k: v for (k, v) in rec.items() if k not in V6_TOP}
    rec["attempts"] = [
        {k: v for (k, v) in a.items() if k not in V6_ATTEMPT}
        for a in rec["attempts"]]
    rec["restarts"] = [
        {k: v for (k, v) in r.items() if k not in V6_RESTART}
        for r in rec["restarts"]]
    return rec


def normalized(rec):
    return json.loads(json.dumps(rec))


def control():
    tuner.DATASET = TASK2_DATASET
    import population
    rec = strip_v6(normalized(population.run_population_v6(
        9, rim=False)))
    stored = json.loads(
        (TASK2_RECORDS / "seed09.json").read_text())
    same = rec == stored
    print(f"control SUM24 seed 9 (rim off): "
          f"{'IDENTICAL on all v5-schema fields' if same else 'DIFFERS'}"
          f" (pass={rec['pass']}, evals={rec['evals']})")
    print("control:", "PASS" if same else "FAIL")
    return 0 if same else 1


def suite(out_dir):
    tuner.DATASET = TASK2_DATASET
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
    print(f"task2-v6 suite: {passes}/30, total evals {total_evals}")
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
