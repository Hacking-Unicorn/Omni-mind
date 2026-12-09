#!/usr/bin/env python3
"""Contradiction objects for the Omni-Mind store.

Two stored sources judge the same relation — the trit weight of
every directed edge between store nodes:

  A. the stored program: mind/graph.omni's edge_weight(from, to),
     evaluated by running a generated driver through omnic;
  B. the store's own record: store/links.txt ("from to weight";
     an absent pair is weight 0, unknown).

The shared case surface is every ordered pair (from, to) over the
store's node set (ids with a memory file, plus ids named in the
links file). A CONFLICT exists exactly when the two sources return
opposite non-unknown trits on the same case (+1 vs -1). Kleene
semantics: 0 is unknown, and unknown never conflicts — a case one
source has no judgment on cannot contradict the other.

Each conflict mints a first-class conflict record (format
omni-mind-conflict/1) in the record area (default
store/records/conflicts/). Every run also writes a run record
(store/records/conflict-check-<date>.json) with the full per-case
table, conflict or not — the zero-conflict state is a result, and
it is recorded, not assumed.

Usage:
  python3 conflicts.py [--links FILE] [--out-dir DIR]
                       [--scratch DIR]

Environment (same convention as distill.py / run_store.sh):
  OMNIC    : omnic binary. Default: the Pure build at
             ~/workspace/omni-w2-judge/build/pure-bin/omnic_pure.elf
  OMNI_DIR : Omni checkout containing pure/. Default:
             ~/workspace/omni-w2-judge
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
MEM_DIR = STORE_DIR / "memories"

sys.path.insert(0, str(STORE_DIR))
import distill  # noqa: E402  (the write guard; rung 4)
GRAPH_OMNI = REPO / "mind" / "graph.omni"

DEFAULT_OMNIC = str(Path.home() / "workspace" / "omni-w2-judge" /
                    "build" / "pure-bin" / "omnic_pure.elf")
DEFAULT_OMNI_DIR = str(Path.home() / "workspace" / "omni-w2-judge")

DRIVER = """include "std/math.omni";
include "std/trit.omni";
include "{graph}";

#[strict]
#[cap(AI)]
#[step_budget(100000)]
#[mem_budget(8192)]
fn main(ctx: i64) -> i64 {{
    return edge_weight({f}, {t}) + ctx * 0;
}}
"""


def node_ids(links_path):
    ids = set()
    for f in MEM_DIR.glob("mem_*.omni"):
        ids.add(int(f.name[4:-5]))
    for line in Path(links_path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        a, b, _w = line.split()
        ids.add(int(a))
        ids.add(int(b))
    return sorted(ids)


def links_weights(links_path):
    w = {}
    for line in Path(links_path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        a, b, weight = line.split()
        w[(int(a), int(b))] = int(weight)
    return w


def program_trit(omnic, omni_dir, scratch, f, t):
    src = scratch / f"edge_{f}_{t}.omni"
    src.write_text(DRIVER.format(graph=str(GRAPH_OMNI), f=f, t=t))
    r = subprocess.run([omnic, "run", str(src), "0"],
                       cwd=omni_dir, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"omnic run failed for edge ({f},{t}): "
                           f"{r.stdout} {r.stderr}")
    m = re.search(r"Int\((-?\d+)\)", r.stdout)
    if not m:
        raise RuntimeError(f"unexpected omnic output for edge "
                           f"({f},{t}): {r.stdout!r}")
    return int(m.group(1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", default=str(STORE_DIR / "links.txt"))
    ap.add_argument("--out-dir", default=str(STORE_DIR / "records"))
    ap.add_argument("--scratch", default=None)
    args = ap.parse_args(argv)

    omnic = os.environ.get("OMNIC", DEFAULT_OMNIC)
    omni_dir = os.environ.get("OMNI_DIR", DEFAULT_OMNI_DIR)
    links_path = Path(args.links)
    out_dir = Path(args.out_dir)
    today = datetime.date.today().isoformat()

    ids = node_ids(links_path)
    weights = links_weights(links_path)

    scratch_ctx = (tempfile.TemporaryDirectory(prefix="conflicts-")
                   if args.scratch is None else None)
    scratch = Path(args.scratch) if args.scratch else Path(scratch_ctx.name)
    scratch.mkdir(parents=True, exist_ok=True)

    cases = []
    conflicts = []
    for f in ids:
        for t in ids:
            a = program_trit(omnic, omni_dir, scratch, f, t)
            b = weights.get((f, t), 0)
            conflict = (a != 0 and b != 0 and a != b)
            cases.append({"from": f, "to": t,
                          "program_trit": a, "store_trit": b,
                          "conflict": conflict})
            if conflict:
                conflicts.append({
                    "format": "omni-mind-conflict/1",
                    "case": {"from": f, "to": t},
                    "sources": {
                        "program": {"artifact": "mind/graph.omni",
                                    "fn": "edge_weight", "trit": a},
                        "store_record": {"artifact": str(links_path),
                                         "trit": b},
                    },
                    "semantics": "opposite non-unknown trits on the "
                                 "same case (Kleene: 0 never conflicts)",
                    "minted": today,
                })

    # -- Guarded record writes (race rung 4, BL-35 F-A1) ----
    # This tool's --out-dir was user-steerable and its writes
    # were bare .write_text: a symlinked --out-dir, or a
    # symlink planted at the run-record or a child-record
    # name, overwrote a never-forget-marked memory, rc 0
    # (Red's F-A1, reproduced firsthand). The whole output
    # set — the run record and every minted child — is
    # computed first, then written through
    # distill.guarded_write_records: targets resolving under
    # the store's records/ tree are sanctioned by exact path;
    # anything resolving anywhere else (a memory, a tracked
    # artifact) is refused by name before any write, rc 2.
    writes = []
    minted_files = []
    if conflicts:
        cdir = out_dir / "conflicts"
        for c in conflicts:
            name = f"conflict-{c['case']['from']}-{c['case']['to']}.json"
            writes.append((cdir / name,
                           json.dumps(c, indent=1) + "\n"))
            minted_files.append(str(cdir / name))

    record = {
        "format": "omni-mind-conflict-check/1",
        "date": today,
        "case_surface": {"nodes": ids,
                         "cases": len(cases),
                         "definition": "ordered pairs (from, to) over "
                                       "the store node set"},
        "sources": {
            "program": {"artifact": "mind/graph.omni",
                        "fn": "edge_weight",
                        "evaluated_via": f"{omnic} run (cwd {omni_dir})"},
            "store_record": {"artifact": str(links_path)},
        },
        "cases": cases,
        "conflicts": len(conflicts),
        "minted": minted_files,
    }
    rec_name = f"conflict-check-{today}.json"
    writes.append((out_dir / rec_name,
                   json.dumps(record, indent=1) + "\n"))
    refusal = distill.guarded_write_records(writes,
                                            store_dir=STORE_DIR)
    if refusal is not None:
        print(f"conflicts: {refusal}; refused before any "
              f"write", file=sys.stderr)
        if scratch_ctx is not None:
            scratch_ctx.cleanup()
        return 2
    if scratch_ctx is not None:
        scratch_ctx.cleanup()

    print(f"conflict check: {len(cases)} cases over nodes {ids}; "
          f"{len(conflicts)} conflict(s)")
    for c in conflicts:
        print(f"  CONFLICT ({c['case']['from']},{c['case']['to']}): "
              f"program {c['sources']['program']['trit']:+d} vs "
              f"store {c['sources']['store_record']['trit']:+d}")
    print(f"run record: {out_dir / rec_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
