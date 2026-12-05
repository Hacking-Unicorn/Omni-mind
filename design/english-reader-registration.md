# English skill — the READER (inbound): REGISTRATION

Registered 2026-12-05 (build session; store records carry the
store's `date.today()` per the established convention). This
file, the reader parameters file, and both corpus fixtures are
committed BEFORE any reader result exists. The gate below may
not be edited after results are seen; any amendment is a new
commit that says it is one.

Governing spec: `design/english-skill-brief.md` — §1 (scope
law), §2 (inbound grammar), §3 (source discipline), §5 (the
frozen 20-example corpus), §6 (the gate the build inherits).
The renderer increment (design/english-render-registration.md)
shipped first, per Nova's ruling; this increment is the parser
that consumes the governed relation table the renderer carried
unused. The brief's open rulings stand as previously answered
by the renderer registration (relations = the proposed six;
rendering before reading) or are inherited unchanged (hedged
claims are stored as trit-0 annotations, §2.4; subject identity
is string identity, a named v1 limitation).

Vocabulary law (brief §1, restated because it binds every
report this increment produces): the reader **transcribes**; it
does not understand, comprehend, or judge. It emits claims and
refusals. `fact_conflicts` judges; `trust` scores tellers. The
reader has no write path to any verdict.

## What is built

`store/english.py` gains the inbound transducer beside the
renderer (the brief's §6 build shape: one module, both
directions), stdlib-only, deterministic:

- **Claims surface** — text → claims in the
  `omni-mind-fact-claims/2` shape (the /1 field shape extended
  with `polarity`, `modality`, `tense`, `target`, per brief
  §3), each claim quote-anchored to a verbatim span of its
  source document (character offsets recorded), each
  normalization logged per claim (J-precedent). Refusals are
  logged with reason classes; nothing is partially extracted
  (all-or-nothing per sentence, brief §1).
- **View surface** — the renderer's own generated sentences
  (the committed render record,
  `store/records/english-render-2026-12-04.json`, 36 sentences)
  parsed back to the structures they render. This is the
  round-trip leg, and it is **structure recovery, not
  ingestion**: recovered view structures are marked
  `source_eligible: false`, are never emitted as claims, and
  never enter `fact_conflicts`. A rendering remains a view,
  never a source (brief §1) — the recover run's output is a
  conformance artifact about the transducer pair.
- **Dispatch law (declared here, binding):** in every reader
  entry point, a sentence that matches a governed view template
  is a view sentence and is never claim-parsed. View-template
  match takes precedence over claim shapes. (This kills the one
  real collision by rule, stated in advance: the filing view's
  "X is an instance of pack_mem." is G1-shaped.) A document
  offered in the render-record format itself is refused
  wholesale as a claims source (class
  `rendering-not-a-source`).

## Governed data

- Relations are consumed from `store/english-parameters.json`
  (the renderer's governed table) — never duplicated, never
  extended here.
- Reader grammar data lives in a sibling governed file,
  `store/english-reader-parameters.json` (format
  `omni-mind-english-reader-parameters/1`, DAG-registered as
  node `english-reader-parameters-v1`): hedge markers, refused
  modals, quantifier/pronoun/contraction sets, refusal classes
  with the precedence order below, the ambiguity lexicon, and
  the canonical re-rendering templates. A sibling file, rather
  than an amendment, because `english-parameters.json` is
  hash-pinned in the DAG by the renderer increment; the
  reader's data lands by addition, not by mutating a pinned
  artifact.

## Scope declaration (bounded, honest)

**In scope — claims surface (brief §2, verbatim):** shapes G1
(kind), G2 (attribute, both surface forms), G3 (relation, the
six governed relations, present and past surfaces), G5
(attribution, both surface forms), G6 (count); copula negation
as polarity −1; listed hedges as `modality: hedged`; tense as
annotation; slots tense-blind. Attributes verbatim-only, ≤3
tokens, no alias table. No inverse inference. No coreference.

**In scope — view surface:** the nine governed template
families of the render record (verdict_agreed,
verdict_contested with its clause templates,
attribution_verified, attribution_misattribution, trust_ledger,
trust_leaning, trust_no_lean, filing_program, filing_memory).

**Declared extensions beyond the brief's letter** (itemized
here, each mechanical, each logged when it fires):

1. Value/object noun phrases strip one leading article
   (a/an/the) — the brief's own expected mappings require it
   (§5 ex. 19: "the bank" → value `bank`; ex. 11: target
   `Family History` from "the Family History"), but the rule
   is stated nowhere in the brief, so it is declared here.
2. Subjects strip one leading "The " (the brief's ex. 12
   mapping: subject `Eve Companion Knowledge Base`).
3. The blend rule is generalized from values to G3 objects
   ("and" → "&" inside a noun phrase), J5-style.
4. G6 singularization is the single mechanical rule: strip one
   trailing "s" (files → file, subfolders → subfolder). A
   plural not ending in "s" refuses.
5. The ambiguity flag of §5 ex. 19 is driven by a governed
   ambiguity lexicon in the reader parameters (initially the
   brief's own entry: `bank` → [financial institution, river
   edge]). The flag is an annotation object on the claim; the
   reader never resolves it.

**Named limitations (out of scope, refused, never guessed):**
the `is said to` hedge frame (marker recognized, construction
refused `out-of-grammar`); do-support negation ("does not
live in" — refuses whole, never salvaged); hedged negation;
nested attribution; questions (`question-form`); exclamations
and fragments (`out-of-grammar`); contractions
(`unexpanded-contraction`); unlisted modals
(`unlisted-modal`); quantifiers (`quantified-claim`);
pronouns (`pronoun-subject`; first person and existential
"there" → `unparseable-subject`); meta-claims about an index's
correctness (`meta-claim`); multi-clause sentences
(`multi-clause` — commas/semicolons joining clauses; commas
inside parentheses do not fire this class).

**Refusal precedence (deterministic, declared):** G5 prefix
strip → `question-form` → `unexpanded-contraction` →
`meta-claim` → `multi-clause` → `quantified-claim` →
subject classes (`unparseable-subject`, `pronoun-subject`) →
`unlisted-modal` → hedge handling → shape parse (failure:
`out-of-grammar`). A hedged sentence that fails to parse with
its hedge removed refuses with the underlying failure class
(brief §5 ex. 16 is the type case).

## Equivalence definitions (written before the gate runs)

- **Claim equality.** Two claims are equal iff the tuples
  (subject, attribute, value, kind, polarity, modality, tense,
  target) are identical, target absent == target absent.
- **View round-trip.** A rendered sentence's structure x is
  represented canonically by its render-record entry: view,
  kind, identity fields, and every fill (including clause,
  carry, and kind-clause fills). Recovery is exact iff (i)
  every fill's recovered string equals the fill's recorded
  `rendered` string, and (ii) every fill satisfies its
  per-kind raw-consistency relation against the recorded
  `raw`: recorded → recovered == str(raw); display → the
  governed display of raw; number → fmt_num(raw) == recovered
  (the sentence carries the governed 6-decimal display; the
  recorded raw may carry more precision, and recovery claims
  exactly what the sentence carries — no more); trit →
  int(recovered) == raw; quote_anchor → recovered anchor ==
  rendered, the recovered ellipsis flag == the record's, and
  the anchor is a verbatim substring of raw; derived (nats) →
  fmt_num(tokens × 16 × ln 2) == recovered, tokens recovered
  exactly; template fills carrying a raw (counts, plurality
  words) → the recovered word/count is the one the raw
  determines. A repeated template slot (about_document,
  family) must recover identically at both occurrences.
- **Held-out meaning preservation.** A held-out claim's
  meaning is preserved iff (i) it parses to the registered
  expected tuple, (ii) its canonical re-rendering (the reader
  parameters' declared surface templates) re-parses to the
  identical tuple, and (iii) the /1 projection of the held-out
  + appendix assertion claims (denials and hedges excluded —
  /1 has no polarity or modality, declared here) judged by
  `fact_conflicts`' own `slot_table`/`judge_slot` yields the
  registered slot outcomes.

## The gate (verbatim, binding)

> (a) **Appendix precision.** All 20 examples of brief §5,
> frozen as `store/fixtures/english-corpus-v1.json`: the 12
> in-grammar examples map exactly (tuple-for-tuple, including
> ex. 4's and ex. 5's polarity and ex. 9's modality), ex. 19
> maps with its ambiguity annotation, the 7 refusals refuse
> with the brief's named classes. Ex. 8 emits exactly one
> claim (no inverse). Proposition bookkeeping in the ingest
> record (brief §2.3, transcription layer's own summary, not a
> verdict): (Eve, kind, cartographer) carries an assertion and
> a denial (negation_fork shape, standing 0); (Eve's mother,
> ancestry, Czech & Russian) is denial-only (standing −1);
> (Eve, eye_color, hazel-green) is hedged-only (standing 0).
>
> (b) **Zero silent negation drops.** No emitted claim's
> sentence contains a copula negation the claim does not
> carry as polarity −1; ex. 13 and ex. 17 are named
> individually and refuse whole.
>
> (c) **Anchoring.** 100% of emitted claims: quote ==
> source_text[start:end] at the recorded offsets, a verbatim
> substring of the source document — mechanical check, no
> sampling. 100% of refusals likewise carry their spans.
>
> (d) **View round-trip.** All 36 sentences of the committed
> render record recover exactly under the equivalence above.
> Bar: 0 unexplained mismatches. The claims surface run over
> the same 36 texts emits 0 claims (dispatch law).
>
> (e) **Held-out corpus.** `store/fixtures/english-heldout-v1.json`,
> frozen in the pre-registration commit, before the parser ran
> on any of it: H1 — 10 sentences verbatim from
> `eve-companion-review-2026-12-03.md` (a real document not in
> §5): 9 refusing with their registered classes and 1 mapping
> exactly (item 8, as corrected by Amendment 1 below); H2 — 12
> in-scope sentences over Eve-corpus content, none of them in
> §5, mapping exactly, re-rendering to identical tuples, and
> satisfying the projection outcomes registered in the fixture.
>
> (f) **Determinism.** The same documents ingested twice yield
> byte-identical claims fixture and ingest record payloads
> (same supplied date); the recover build is likewise
> byte-identical across runs.
>
> (g) **Separation.** (i) In a copied store tree, a reader run
> leaves every pre-existing file byte-identical except the
> append-only `provenance.json` (pre-existing nodes unchanged)
> and the reader's own new artifacts. (ii) No judgment module
> imports `english`. (iii) The render record offered to the
> reader as a claims source is refused wholesale
> (`rendering-not-a-source`), 0 claims. (iv) The ingest record
> contains no slot verdicts — claims and refusals only, plus
> the §2.3 proposition bookkeeping labeled as such.
>
> (h) **No regressions.** The Eve /1 fixture runs through
> `fact_conflicts.py` record-identical to the committed check
> record (date fields normalized — the CLI stamps its run
> date; everything else byte-compared). The full ten-suite
> census stands at 126/126. The DAG verifies at its new count:
> 209 + 6 registered reader artifacts (reader parameters,
> corpus fixture, held-out fixture, claims fixture, ingest
> record, recover record) = 215. The one derived expectation
> that moves is formation_traces leg5's scratch count,
> re-registered 212 → 218 (= 215 + 3) in the test with its
> derivation, by the same mechanism as the batch-2
> re-registration (172 → 212).

**Failure rule.** Any leg failing = the increment reports
FAILED with the leg named. No expectation in the fixtures may
be edited after the pre-registration commit to make a leg
pass; a wrong expectation is corrected by an amendment commit
that says it is one, with the reason — or the leg stands red.

## Registered prediction

Appendix: 13 claims emitted (12 mappings + ex. 19), 7
refusals. Held-out: H1 1 claim / 9 refusals (as amended); H2
12 claims / 0 refusals. Combined claims fixture: 26 claims.
View round-trip: 36/36 exact. DAG 209 → 215. Census 126/126
with the leg5 derived re-registration above.

## Amendment 2 (2026-12-05, before any parser result)

Shape precedence, declared: the brief's grammar leaves one
ambiguity — a possessive chain before the copula with an
indefinite-article value after it ("Eve's mother is a
cartographer") matches both G1 (subject "Eve's mother", kind
value) and a G2-possessive reading (subject "Eve", attribute
"mother"). The build resolves it by precedence: **G1 is tried
before G2-possessive; a post-copula noun phrase opening with
a|an is a kind value, and G2-possessive values never open
with a|an in v1.** This is the only reading under which the
frozen H2 item 9 ("Eve's mother may be a cartographer" →
(Eve's mother, kind, cartographer, hedged)) maps as
registered, and it contradicts no other frozen expectation.
Full shape order as built: G2-of → G5-gives → G6 → G1 →
G2-possessive → G3.

## Amendment 1 (2026-12-05, before any parser result)

H1 item 8 — "Mind's provenance DAG is the direct answer." —
was registered as refusing `out-of-grammar`. That expectation
was wrong, caught on design review during implementation,
before the parser existed: the sentence is G2-shaped under the
brief's own grammar (`SUBJ's ATTR is VALUE.` — subject `Mind`,
attribute `provenance DAG`, value `the direct answer`), and
the registration had misapplied G1's indefinite-article
requirement to the G2 shape. The fixture now registers the
mapping (Mind, provenance_dag, "direct answer"), the
projection expectations gain that slot (agreed), gate leg (e)
and the registered prediction are corrected above (26 claims,
16 refusals), and the H1 coverage claim is restated honestly:
real prose refused 9 of 10 — and the tenth it *transcribed*,
because the grammar, not the prose's intent, decides.
