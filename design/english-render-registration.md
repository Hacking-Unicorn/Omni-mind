# English skill v1 — the renderer: REGISTRATION

Registered 2026-12-03 (build session; store records carry the
store's `date.today()` per the established convention). This
file is committed BEFORE any renderer result exists. The gate
below may not be edited after results are seen; any amendment
is a new commit that says it is one.

Governing spec: `design/english-skill-brief.md`, §4 (outbound
rendering) and §1 (scope law). Nova's rulings, binding:

- Relation vocabulary = the brief's proposed six, governed —
  carried in `store/english-parameters.json`; no parser exists
  in this increment to consume them yet, and none is built.
- **Rendering ships before reading.** This increment is the
  outbound transducer ONLY. No parser, no ingestion path.
- Hedged/uncertain state renders with its qualifiers intact,
  never smoothed. A leaning renders as a leaning; a contested
  slot renders as contested; trit 0 renders as unknown.
- Subject string-identity is an accepted v1 limitation
  (recorded; it binds the future parser increment, and no
  rendering in this increment performs entity resolution).

## What is built

`store/english.py` — renderer only, stdlib-only, deterministic,
read-only over store state. It renders three views from the
real current records, and writes exactly one artifact of its
own: the companion render record
(`store/records/english-render-<date>.json`, format
`omni-mind-english-render/1`), registered in the provenance
DAG. Templates live in `store/english-parameters.json`
(format `omni-mind-english-parameters/1`, DAG-registered as
node `english-parameters-v1`) — template text is governed
data, not code discretion.

- **Verdict view** — `eve-fact-conflict-check-2026-12-03`
  (slots + attributions), with quotes from the minted per-slot
  conflict records (`store/records/fact-conflicts/`) and the
  Eve fixture (`eve-facts-fixture`) for the agreed slot.
- **Trust view** — `source-trust-run-2026-12-03` (the nine
  source ledgers) and `trust-adjudication-run-2026-12-03`
  (the six advisory leanings, margins numeric).
- **Filing view** — `subtree-consolidation-schedule-2026-12-03`
  (program citizens' subtree memberships + token savings) and
  `distill-run-2026-12-03-grown` (the pack_mem family). Nats
  for token savings use the store's own recorded encoding
  (distill record: DL(nats) = tokens × 16 × ln 2), declared in
  the parameters file and carried in each sentence's trace.

## Governed surface rules (parameters file, frozen here)

- **Numbers:** 6 decimal places, trailing zeros trimmed
  (`0.727108`, `2`, `55.451774`). A display form of a recorded
  number, produced by this one rule only; the companion record
  carries the exact recorded value beside every formatted one.
- **Attributes:** underscores render as spaces (`eye_color` →
  "eye color"). Mechanical display only; traces carry the key.
- **Quote anchors:** a quote longer than 120 chars is shortened
  to the longest prefix ≤ 120 chars ending at a space, with
  "…" appended by the template frame. The anchor text remains
  a verbatim substring of the recorded quote; the gate checks
  this mechanically for 100% of rendered anchors.
- **Templates:** fixed text with named slots; the renderer may
  only fill slots. Possessive-free phrasing ("the {attribute}
  of {subject}") is used uniformly — a template decision,
  recorded here.

## The gate (verbatim, binding)

> (a) **Traceability.** Every sentence in the three views over
> the REAL current store state traces to its nodes — 100%,
> machine-checked: the test re-derives each sentence from its
> traced fills and compares byte-for-byte, checks every filled
> value against the traced source records, and checks every
> quote anchor is a verbatim substring of its recorded quote.
> A sentence with no trace is a build error.
>
> (b) **Qualifier fidelity.** The golden fragments below render
> with the required qualifiers present and the forbidden
> smoothings absent (string-level assertions, frozen here):
>
> - **G-a, contested slot** (Eve's mother × ancestry, live):
>   required — "The sources disagree about the ancestry of
>   Eve's mother", "The slot is unresolved (trit 0)";
>   forbidden anywhere in the verdict view — "leans toward".
> - **G-b, advisory leaning** (L5, live): required —
>   "Advisory leaning", "not a verdict", "leans toward",
>   "French & Czech", "0.578956", "remains contested and
>   unresolved"; forbidden — "Mind has determined",
>   "is the answer", "settled".
> - **G-c, trit-0 membership** (synthetic citizen, measured
>   saving 0): NO membership sentence is emitted for it; it
>   appears in the record's not-rendered list with the ≈0
>   reason. A measured-zero membership rendered as a
>   membership fails this leg.
> - **G-d, scarred ledger** (Master Index, live): required —
>   "scarred", "repair impedance Ω is 2", "2 damage events";
>   the Ω and damage count are the record's, not roundings of
>   convenience.
> - **G-e, no-lean fragment** (synthetic leaning, margin
>   0.05 ≤ dead zone 0.125): required — "does not lean",
>   "not a verdict", "at or below the dead zone";
>   forbidden — "leans toward".
> - **G-f, agreed slot** (Eve's father × ancestry, live):
>   required — "The sources agree on the ancestry of Eve's
>   father", "Japanese & Thai"; forbidden — "disagree",
>   "unresolved".
>
> (c) **Determinism.** The same state renders byte-identical
> companion records across runs (same supplied date).
>
> (d) **Separation-of-powers ablation.** (i) In a copied store
> tree, running the renderer leaves every pre-existing file
> byte-identical except the append-only `provenance.json`
> (whose pre-existing nodes are unchanged) and the renderer's
> own new record. (ii) No judgment module (`fact_conflicts`,
> `trust`, `adjudicate`, `distill`, `conflicts`) imports the
> renderer. (iii) The render record offered to
> `fact_conflicts.py` as a fixture is refused (it is not a
> claims fixture; the record carries `source_eligible: false`)
> and produces no check record — a rendering cannot enter the
> store as a source for the claims it renders.
>
> (e) **No regressions.** Store citizens byte-identical apart
> from this increment's own additions (module, parameters,
> tests, registration, render record, appended DAG nodes);
> the DAG verifies at its new count; every existing suite
> stands at or above its pre-build baseline measured this
> session (test_affect's disclosed baseline is 5/6, its
> provenance case — that is the baseline, not a failure of
> this increment).

**Failure rule.** Any leg failing = the increment reports
FAILED with the leg named. No template may be softened to
pass leg (b): if a qualifier cannot be carried honestly, that
view does not ship and the report says why.
