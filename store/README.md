# Omni-Mind store (Phase 1 prototype)

The v0.1 foundation (`mind/`) is in-memory only: `kv_put` / `db_get` do not
work via `run` (M3_CODE_9), so memories do not survive a single process.
This store is the persistence prototype — Grok's suggested next step, and
the path rated high-confidence: **one `.omni` file per memory, a link list
for the edges, and a script that runs each memory through `omnic run` and
reads back the answer.** No compiler changes, no intrinsics fix.

## Layout

```
store/
  README.md            — this file
  run_store.sh         — the runner (bash)
  links.txt            — one edge per line: "from to weight"
  memories/
    mem_0.omni         — memory 0 ("greeting"): value 42, conf +1 -> 1422
    mem_1.omni         — memory 1 ("farewell"): value 99, conf +1 -> 1992
    mem_3.omni         — memory 3 ("persistence proof"): value 7, conf +1 -> 1072
    mem_4.omni         — memory 4 ("formation proof"): value 50, conf +1 -> 1502
    mem_5.omni         — memory 5 ("formation proof (2)"): value 10, conf +1 -> 1102
    mem_6.omni         — memory 6 ("formation proof (3)"): value 20, conf +1 -> 1202
    mem_7.omni         — memory 7 ("formation proof (4)"): value 30, conf +1 -> 1302
    mem_8.omni         — memory 8 ("formation proof (5)"): value 40, conf +1 -> 1402
```

Each `mem_<id>.omni` is a standalone program. Its `main(ctx)` returns the
packed result `(value + 100) * 10 + (confidence + 1)` — the same packing
`mem_activate` returns in `mind/memory.omni`. The runner unpacks the value
as `(packed / 10) - 100`.

`links.txt` holds the v0.1 edges from `mind/graph.omni`: `0 1 +1` and
`1 0 -1`. All other pairs are weight 0 (no edge / unknown).

## Usage

```sh
./run_store.sh <start> <fuel>
```

Walks from `<start>` with `<fuel>` steps, following +1 edges only
(exactly like `walk` in `mind/graph.omni`), then activates the final
node and prints its value. Unknown node (no mem file) -> 0.

If the executable bit is lost on checkout, run `chmod +x run_store.sh`
first, or invoke it as `bash run_store.sh <start> <fuel>`.

```sh
./run_store.sh 0 10   # 99  (walk 0 -> 1, activate 1)
./run_store.sh 1 10   # 99  (no +1 edge from 1, stay, activate 1)
./run_store.sh 0 0    # 42  (fuel 0, stay at 0, activate 0)
./run_store.sh 0 1    # 99  (one step 0 -> 1, activate 1)
./run_store.sh 2 10   # 0   (unknown node 2, no mem file)
./run_store.sh 3 0    # 7   (persistence proof: mem_3, direct)
```

The first five are the v0.1 `golden_walk` cases, reproduced through the
store. The sixth is the persistence proof: `mem_3` exists only as a file
in this store — it was created after v0.1 and is not in `mind/` — and a
fresh process activates it by running the file.

## Configuration

- `OMNIC`: path to the `omnic` binary. Default: `omnic` on PATH, else
  `$HOME/workspace/omnic-fix`.
- `OMNI_DIR`: Omni checkout containing a `pure/` tree (`omnic run` must
  be invoked from a directory containing `pure/`). Default:
  `$HOME/workspace/omni-fix-m3builtins`.

## Constraints

- **Default `run` path only, NOT `--rust`.** Each mem file is
  single-function, and `run --rust` fails a memory-budget check on any
  single-function file (Grok's third bug). The `--rust` differential
  cross-check is unavailable for the store until that bug is fixed.
- **At most 1 arg to `main`.** The `run` arg bug (args past the third
  arrive as 0) never bites.
- **No `kv_put` / `db_get`, no pack5.** The store is files + a script.
  The intrinsics route stays a separate track.
- **The walk loop lives in the shell**, so the 64-frame call-depth cap
  is irrelevant.

## Regression tests

The v0.1 `golden_walk` cases (above) are the regression: they must keep
passing through the runner. Grok's two hands-on test programs (a
preference memory and a one-hop weighted graph walk) were not in the repo
as files, so the golden_walk cases — which cover the same behavior
(activating a preference memory, and a one-hop +1 walk) — are the
regression in their place.

## Phase 3 — the distill gate (`distill.py`)

Phase 3 opened on 2026-12-03. `distill.py` is the admission gate
for consolidation over this store: corpus snapshot by SHA-256,
Stitch anti-unification of a memory pair, ΔMDL measurement on the
stored token stream (1 token = 1 word = 16 bits), verifier
re-check (`omnic compile`) and golden re-run of every rewritten
program, and the `golden_walk` set above as the regression. A
candidate is generated and measured in a scratch directory; the
store is modified only on an ADOPT verdict, which this script
records but never performs itself.

First run (2026-12-03, `distill-run-2026-12-03.json`):
anti-unifying `mem_0` + `mem_1` (+ `mem_3` as instance) gives
`pack_mem(value, ctx)`; soundness passed in full, but
**ΔMDL = −388.16 nats** (165 → 200 tokens) — **REJECTED**; the
memories above are the pre-distill originals, unchanged.

Second run (2026-12-03, `distill-run-2026-12-03-grown.json`):
the same gate, unchanged, over the grown 8-instance corpus
(`mem_0` + `mem_1`, instances `mem_3`–`mem_8`). **ΔMDL =
+55.45 nats** (440 → 435 tokens), soundness passed in full,
golden_walk regression 0-diff — **ADOPTED (+1)**. The gate's
measured decomposition: the abstraction costs 59 tokens fixed
and each instance saves 8 (55 → 47), so breakeven is 8
instances — at 7 the same run measures −33.27 nats (rejected).
The compiled-words secondary accounting still grows
(496 → 752: the include compiles the abstraction into every
program); the gate's Test 1 is the token-stream ΔMDL by design.
Per the gate's own discipline the verdict is recorded, not
landed: the store still holds the eight originals, and rewriting
them onto `pack_mem` is a separate act.

## Formation (`form.py`)

The learn → ADOPT → store path, completed host-side. `learn.omni`
judges candidates but never stored them — its header defers storing
to the `kv_put` / `db_get` intrinsics, which still do not work via
`run` (M3_CODE_9) — and until 2026-12-03 the only formation event
in the store's history was the implementer hand-authoring the three
Phase 1 files. `form.py` is the missing leg, in the repo's host-side
pattern: it constructs a candidate in exactly the family's format
(surgery on `mem_0` at the positions that vary — title, body
comment, value literal — machine-proven by anti-unification:
exactly one hole), then verifies **before** writing (format,
`omnic compile` at the family's 62 words, golden run at ctx 0 and
ctx 5), writes, re-verifies in place, appends the provenance
nodes, and runs the golden_walk regression over the store. Any
failure rolls the write back. Indices continue above the highest
existing index (node 2 stays the golden set's unknown); new
memories are unlinked and store-only, like `mem_3`. First run
(2026-12-03): mem_4–mem_8 formed (values 50, 10, 20, 30, 40),
each recorded in `records/formation-mem_<n>-2026-12-03.json`.

## Provenance (`provenance.json` + `provenance.py`)

Every artifact the system produces records its derivation:
`provenance.json` (format `omni-mind-provenance/1`) is a DAG whose
nodes carry a SHA-256 content hash, parent node ids, and the
producing run — the three memories (roots, Phase 1 prototype), the
2026-12-03 distill candidate and its verdict record (parents: the
three memories), and the tuner adoptions (mlp3, population v5).
`provenance.py ancestry <id>` walks a node to its roots;
`provenance.py verify` recomputes every content hash (working-tree
files, git blobs, and the candidate source embedded in the distill
record) and checks the graph's structure.

## Contradiction objects (`conflicts.py`)

Two stored sources judge the same relation — the trit weight of
every directed edge between store nodes: the program
`mind/graph.omni` (`edge_weight`, evaluated through omnic) and
this store's own record (`links.txt`). `conflicts.py` evaluates
both over the shared case surface (all ordered pairs over the
node set) and mints a first-class conflict record
(`records/conflicts/`, format `omni-mind-conflict/1`) exactly
when the two return opposite non-unknown trits on a case.
Kleene semantics: 0 is unknown, and unknown never conflicts.
Every run writes its full per-case table to
`records/conflict-check-<date>.json`. First run (2026-12-03):
9 cases, **0 conflicts** — the sources agree wherever either is
opinionated; the checker's firing was proven on a scratch
fixture (a flipped `1 0` sign mints exactly one conflict record).

## Out of scope

The ledger as a persistent log, Mode 6.3, pack5, and any change
to core Omni or to the v0.1 `mind/` files. This prototype adds
`store/` only.
