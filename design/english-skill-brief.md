# Omni Mind — The English Skill: Design Brief (2026-12-03)

**Status: DESIGN ONLY.** This brief specifies a future increment. It
builds nothing, changes no store state, and registers no claims.
Branch `build/english-brief` off `build/curriculum-numerics`
@ `59c9842`. Nothing pushed.

**Caleb's framing is binding:** English is **a skill, not a
necessity** — a peripheral organ. The core stays language-free.
This brief exists so that when the skill is built, it is built as
a peripheral transducer with hard edges, not as a comprehension
layer that quietly becomes load-bearing.

Precedents this brief inherits wholesale, and does not redesign:

- **Fact slots and quote-verified extraction** — the Eve
  contradiction testbed (`store/fact_conflicts.py`, fixture format
  `omni-mind-fact-claims/1`): a claim is (subject, attribute,
  value, source, kind, verbatim quote); ≥2 distinct values on a
  slot demote it to trit 0 (contested), never averaged; extraction
  judgment calls are logged in the fixture, never hidden.
- **Texts are sources with trust ledgers** — Increment 4
  (`store/trust.py`, `store/trust-parameters.json`): every teller
  carries a trust state driven by how its claims fared; damage
  fast, repair slow, scar impedance Ω. A document ingested by this
  skill is a teller like any other.
- **Filing by arrangement** — categories are hashes; words live
  only at the rendering surface. This skill **is** that surface,
  in both directions. Its strings are display forms, never
  identities.

---

## 1. Scope law

**What the skill is.** A *transducer* between a bounded fragment
of written English and Mind's native structures:

- **Inbound:** text → claim fixtures, in the fact-claims format
  the judgment layer already consumes (§3). The working word is
  **transcription**, not understanding.
- **Outbound:** DAG state → templated English sentences, each one
  traceable to the nodes it renders (§4).

**What the skill is not.**

- **Not comprehension.** The mapping is syntactic, over the
  bounded grammar of §2. Nothing in the design licenses the word
  "understands" for anything the skill does, in code, records, or
  reports. A sentence it transcribes correctly is a sentence
  whose *shape* matched — full stop.
- **Not a judge.** The skill has **no write path to verdicts**. It
  emits claims; `fact_conflicts` judges them; `trust` scores
  their tellers; adjudication leans or does not. Separation of
  powers is structural: the module that reads a text is never the
  module that decides what the text's claims are worth.
- **Not a source.** Rendered English is a *view* of state, and a
  view is not evidence. **Rule (load-bearing):** Mind's own
  renderings may not be re-ingested as sources for the claims they
  render. A rendering loop would let a source corroborate itself
  through Mind's mouth and farm trust events from its own echo;
  the ingester must refuse texts marked as Mind-renderings when
  they are offered as sources for claims they themselves render.
  (A rendering may be ingested as an artifact *about* Mind, with
  its node provenance — never as a teller about the world.)
- **Not a router.** No judgment, formation, consolidation, or
  trust pathway may take English — inbound or outbound — as an
  input. If the skill were deleted tomorrow, every existing
  verdict in the store must stand unchanged. That is the
  operational meaning of "a skill, not a necessity," and the
  future build's no-regression gate includes a leg that proves
  it (§6).

**Failure philosophy.** Parsing is **all-or-nothing per
sentence**. A sentence either maps completely — every token
accounted for by the grammar — or it produces **no claim** and a
refusal record. Partial extraction is forbidden: a half-parsed
claim is a fabricated claim with the inconvenient half amputated,
and the adversarial corpus (§5) contains sentences engineered to
tempt exactly that amputation. Anything outside the grammar is
**trit-0: unparseable → unknown** — never a guess, never a
best-effort mapping, never a silent skip. Refusals are data: each
ingestion run logs every refusal with its reason class, registers
the log in the provenance DAG, and reports the coverage ratio, so
grammar growth is driven by measured refusal classes, not by
anecdote.

---

## 2. Inbound grammar (v1 bounds)

### 2.1 Sentence shapes

A *sentence* is a maximal span terminated by `.`, `!`, or `?`
(question forms are out of grammar in v1 — a question asserts
nothing). Each sentence yields **at most one claim**. Internal
conjunction is never split: a conjoined value is one value (the
Eve corpus's "French & Czech" is a single value; splitting it
would have destroyed the fork representation — precedent J5).

| Shape | Surface form | Slot mapping |
|---|---|---|
| **G1 kind** | `SUBJ is a\|an NOUNPHRASE.` | (SUBJ, `kind`, NOUNPHRASE) |
| **G2 attribute** | `SUBJ's ATTR is VALUE.` / `The ATTR of SUBJ is VALUE.` | (SUBJ, ATTR, VALUE) |
| **G3 relation** | `SUBJ REL OBJ.` with REL ∈ the closed relation table (§2.2) | (SUBJ, REL-key, OBJ) |
| **G5 attribution** | `In DOC, <G1/G2/G3 sentence>.` / `DOC gives SUBJ's ATTR as VALUE.` | any of the above, kind = `index_attribution`, target = DOC |
| **G6 count** | `SUBJ contains NUM PLURALNOUN.` | (SUBJ, SINGULARNOUN + `_count`, NUM) |

Grammar details, all decided here:

- **Subjects are named noun phrases only** — proper names, or
  possessive chains naming an individual (`Eve's mother` is a
  subject, as in the testbed). **Pronouns are out of grammar**
  (`she`, `it`, `they`, `her`, …): v1 has no coreference, and a
  guessed referent is a fabricated subject. Refusal class:
  `pronoun-subject`.
- **Attributes** are bare noun phrases of ≤3 tokens, normalized
  by lowercasing and underscore-joining (`eye color` →
  `eye_color`). **Verbatim-only in v1**: there is no alias table
  (no `eyes` → `eye_color`, no `descent` → `ancestry`). An alias
  table is a normalization layer whose errors are invisible in
  the output; Eve's J5 normalization was human-audited per claim,
  and until an alias table can be governed the same way
  (parameters-file, DAG-registered, per-alias provenance), v1
  keeps attributes literal. Cost, accepted: the same attribute
  under two wordings files as two slots, visibly — a missed fork
  is recoverable; a wrong merge is a silent lie.
- **Values** are the remaining noun phrase, normalized J5-style
  (canonical labels, `and` → `&` inside blend values), with the
  verbatim quote retained so every normalization is auditable.
  Numbers and dates are ordinary value strings.
- **Copulas** accepted: `is`, `are`, `was`, `were` (see tense,
  §2.4). Contractions (`isn't`, `don't`) are **out of grammar**
  in v1 — the tokenizer does not expand them; refusal class
  `unexpanded-contraction`. (Expanding contractions is a
  tokenizer decision with its own trap surface; it is deferred,
  not denied.)
- **No inverse inference.** `Claire is the mother of Eve` files
  (Claire, `mother_of`, Eve) and nothing else. The inverse claim
  (Eve, `mother`, Claire) is a *new claim the text did not make*;
  generating it is inference, and inference is not transcription.
  If inverses are ever wanted, they arrive as a governed,
  separately-gated derivation layer — not as a parser habit.

### 2.2 Relation vocabulary: closed, governed

**Decision: a closed starter set, grown only by governed
amendment.** Relations live in `english-parameters.json` (format
`omni-mind-english-parameters/1`, DAG-registered like
`trust-parameters.json`), each with its surface forms (present
and past), its canonical slot key, and its provenance. Adding a
relation is a parameters amendment with a stated reason — the
same discipline as changing a trust impulse.

Proposed starter relational phrases for G3 (the *size and
composition of this set is Open Ruling 1*, §6):

| Surface | Slot key |
|---|---|
| `is the mother of` | `mother_of` |
| `is the father of` | `father_of` |
| `is married to` | `married_to` |
| `lives in` / `lived in` | `lives_in` |
| `was born in` | `born_in` |
| `is the author of` | `author_of` |

**Alternative rejected: open relation vocabulary** (any verb
phrase becomes a relation). Three reasons, in trust order:

1. **Evasion.** Contradiction machinery works over known slot
  keys. An open vocabulary lets a text coin a fresh relation for
  every claim — `is the mom of`, `bore`, `is mother to` — and
  every fork that should fire fragments across near-duplicate
  slots instead. The Eve testbed already showed value
  fragmentation under *manual* normalization (J5); open relations
  industrialize the problem.
2. **Silent semantics.** A relation is not a label; it carries
  the claim's meaning. A wrong relation mapping changes what a
  claim *says* invisibly, where a wrong attribute only files a
  claim in a visibly new slot.
3. **Governed growth is measured growth.** With a closed set,
  every unknown-relation refusal is counted, and the refusal log
  is the evidence base for which relation to add next. Open
  vocabulary has no refusals and therefore no evidence — coverage
  grows by accident instead of by decision.

Cost, accepted on the record: coverage is small at first, and
most real prose refuses. That is the correct failure direction
for a system whose core asset is that it does not fabricate.

### 2.3 Negation — never dropped, never softened

Negation is where text extraction goes to lie. The cautionary
tale is on our own shelf: the female-framework corpus's NLP
dual-control extractor defined a `negations` set and **never
used it**, so a sentence like *"I do not feel safe"* scored
*positively* — the negation was defined, admired, and dropped,
and the extractor reported the opposite of the text. Any design
in which negation is a post-processing nicety will reproduce
that defect. Here it is load-bearing grammar:

- **Negated forms in v1:** G1/G2/G3 with `is not` / `are not` /
  `was not` / `were not` in the copula position. (`has no`,
  `never`, `does not` are out of v1 grammar — refusal, not
  interpretation.)
- **Semantics — proposition-level polarity.** A *proposition* is
  (subject, attribute, value). An assertion claim votes **+1** on
  its proposition; a **denial** claim (the negated form) votes
  **−1**. The slot record carries both standing values and denied
  values.
  - A proposition with only denials: proposition trit **−1** —
    the text asserts ¬V, and that is recorded as a first-class
    judgment about the proposition, not as an absence.
  - A proposition with both assertions and denials: conflict kind
    **`negation_fork`**, slot demoted to **trit 0** — Mind does
    not decide whether the denier or the assertor is right; it
    records that they collide, with both quotes.
  - A denial of value V on a slot whose standing value is W ≠ V
    does **not** fork the slot: it records V as a denied value.
    Denying a value nobody asserted is information, not conflict.
- **The anti-drop rule:** a sentence containing a negation marker
  in copula position that fails to parse for any other reason
  still refuses **whole** (§5, ex. 17) — the parser may never
  salvage the affirmative half of a negated sentence. The future
  build's gate includes an adversarial leg stated as *zero silent
  negation drops* (§6).

### 2.4 Hedges and modals — recorded, downgraded, never upgraded

- **Listed hedge markers** (parameters file): `may`, `might`,
  `could`, `possibly`, `probably`, `reportedly`, and the frame
  `is said to`. A sentence that parses fully under §2.1 *and*
  carries a hedge marker yields a claim with `modality: hedged`.
- **Effect:** a hedged claim contributes **trit 0** to its
  proposition, permanently. It is quote-anchored and sourced like
  any claim — it is real evidence *about the text's certainty* —
  but it can never create a slot's standing value, never fire a
  fork, never break one, and never corroborate for trust
  purposes. If a proposition has both an assertion and a hedge,
  the assertion governs and the hedge annotates. If it has only
  hedges, the proposition stands at trit 0, annotated
  `hedged-only`.
- **All listed hedges are equal in v1.** `probably` does not
  outrank `possibly`. Grading hedges is a semantics project with
  no measured basis in our corpus; inventing a gradient would be
  a fabricated precision.
- **Unlisted modals refuse.** `must`, `should`, `will` (as an
  epistemic), and any modal outside the listed set are
  out-of-grammar (refusal class `unlisted-modal`). `must` is the
  trap: it *sounds* like certainty, and the failure mode is
  recording an inference as a fact. Nothing in the skill ever
  upgrades a claim's strength — not a hedge to a fact, not a
  denial to a falsehood about the world, not an attribution to
  an assertion.

### 2.5 Tense — the text's time, not the world's

Claims are **sourced statements**. A claim's timestamp is its
*text's* provenance time (the document's date where known,
otherwise the ingestion date), recorded on the claim — never a
world-time extracted from the sentence. Tense is preserved in
the quote and in a `tense` annotation, but **slot semantics are
tense-blind in v1**: `Eve lived in Paris` and `Eve lives in
Melbourne` both file on (`Eve`, `lives_in`) and, having distinct
values, they fork. This is a known limitation, inherited from
the testbed's recorded gap — the machinery has no generations
model, so it cannot say which side of a fork is newer (Eve
results, "does not prove (4)"). Modeling change-over-time is a
generations project for the judgment layer, not a parser feature
to smuggle in. The fork is the honest output; a human canon
decision, or a future generations layer, resolves it — the skill
does not.

### 2.6 Quantified claims — out of v1

`All X are Y`, `No X is Y`, `Some X are Y` **do not map to fact
slots**, and v1 refuses them (class `quantified-claim`). A slot
is a claim about a named individual; a universal is a claim
about a class, and Mind has no class-membership machinery for
the universal to land on. Forcing one in would fabricate
individual claims the text never made. (`No X is Y` is also a
class-level negation — doubly out.) Quantifiers become
admissible only if and when a class layer exists to receive
them; that is a judgment-layer design question, not a grammar
extension.

---

## 3. The source discipline

The skill's output contract is the judgment layer's input
contract — **the existing fixture format, extended, not
replaced**:

- The skill emits claim files in `omni-mind-fact-claims/1` field
  shape (subject, attribute, normalized value, source document,
  claim kind, verbatim quote), with the extensions this brief
  specifies — `polarity` (+1/−1), `modality` (`asserted` /
  `hedged`), `tense`, and `target` for attributions — carried
  under a format bump to **`omni-mind-fact-claims/2`**. The
  future build must run the original Eve `/1` fixture
  record-identical as a no-regression leg (§6): the extension may
  not disturb the machinery's behavior on the corpus that
  already proved it.
- **Quote anchoring is mechanical, not aspirational.** Every
  emitted claim's quote must be a **verbatim substring of the
  source text** — character-for-character, including the negation
  and the hedge where present. A claim that cannot be anchored
  to a verbatim span **does not enter**: no anchor, no claim, and
  the sentence is refusal-logged with class `unanchored`. This is
  checkable by string search, and the future gate checks 100% of
  emitted claims, not a sample.
- **Extraction judgment calls are logged, per J1–J5 precedent.**
  Any normalization choice beyond the mechanical rules of §2
  (there should be almost none — that is the point of a bounded
  grammar) is recorded in the emitted fixture's judgment log with
  its reason. A silent judgment call is a defect by definition.
- **Texts are tellers.** The source of every claim is **the
  text** — document id + quote span — never the text's author,
  subject, or subject-matter. Ingesting a document opens (or
  continues) a trust ledger for that document under Increment
  4's machinery: its claims' fates in `fact_conflicts` (forks
  lost, attributions verified or caught as
  `index_misattribution`, self-contradictions) move its trust
  state by the frozen parameters. A document that contradicts
  *itself* across its own sentences is a self-contradicting
  source, priced as such — the Journals precedent (on both sides
  of one fork, trit −1 on both) applies to skill-ingested texts
  unchanged.
- **Attribution is a claim about a document, checked against
  it.** A G5 claim asserts that DOC states something. If DOC has
  been ingested, `fact_conflicts` verifies or mints
  `index_misattribution` exactly as in the testbed. If DOC has
  not been ingested, the attribution stands as an unverified
  claim about DOC — recorded, quote-anchored, and explicitly
  *not* promoted to a claim about the slot's subject until DOC
  itself speaks. An index is a teller about tellers, and is
  trusted exactly as far as its attributions verify.

---

## 4. Outbound rendering

The reverse transducer: DAG state → English. Rendering is how
humans (and the filing-by-arrangement views) read Mind; it is
also the direction with the quieter risk — a fluent sentence
*sounds* like knowledge, so the discipline is that fluency is
never generated, only **filled**.

- **Templates over structures, keyed by record kind.** One
  template family per thing rendered: a fact-conflict record, a
  trust state, an adjudication leaning, a slot's standing state,
  a filing view. Example (fact-conflict): *"The sources disagree
  about {subject}'s {attribute}: {source A} states {value A}
  (“{quote A}”), while {source B} states {value B} (“{quote
  B}”). The slot is unresolved."* Every `{slot}` is filled from
  the record being rendered; **all other words are fixed template
  text**. There is no free composition, no synonym choice, no
  connective invention.
- **Traceability (the audit-view principle).** Every rendered
  sentence carries the list of node/record ids it renders. The
  conformance test is mechanical: a rendered sentence may contain
  **no value string that does not appear in its source nodes**.
  If a string in the output cannot be pointed at in the input,
  the renderer is broken by definition.
- **Hedges in rendering are mandatory where the state is
  hedged.** An adjudication leaning renders with its advisory
  status *in the template* — *"Mind leans toward {value} on the
  trust evidence; this is advisory and the slot remains
  unresolved."* The template, not the renderer's discretion,
  carries the qualifier, so no rendering path can present a
  leaning as a finding. Trit-0 states render as unknown, in
  words: *"Mind does not know."* A renderer that cannot express
  a state without strengthening it does not render that state.
- **Names are surface data.** Filing views render category
  hashes through a name table (hash → display word) that lives
  at the surface, never in the store. A hash with no name renders
  as its short hash. Two hashes sharing a display word render
  distinctly (hash suffixes shown) — the surface must not merge
  what the substrate keeps separate (§5, ex. 19).

---

## 5. Worked appendix — the pre-registered test corpus

**These 20 examples are frozen by this brief as the future
build's pre-registered test corpus** (fixture format
`omni-mind-english-corpus/1`). Changing an example, a mapping, or
an expected behavior requires amending this brief, not editing
the fixture. "MAPS" = emits exactly the claim shown. "REFUSES" =
emits no claim and logs the named refusal class.

### In-grammar (12)

1. **"The ancestry of Eve's mother is French and Czech."**
   MAPS (G2). Claim: subject `Eve's mother`, attribute
   `ancestry`, value `French & Czech`, kind `assertion`,
   polarity +1. (The testbed's own c02 slot — the skill must
   reproduce by machine what the testbed extracted by hand.)
2. **"Eve's eye color is gray-amber."**
   MAPS (G2). (`Eve`, `eye_color`, `gray-amber`), assertion.
3. **"Eve is a cartographer."**
   MAPS (G1). (`Eve`, `kind`, `cartographer`), assertion.
4. **"Eve is not a cartographer."**
   MAPS (G1, negated). Denial: proposition (`Eve`, `kind`,
   `cartographer`), polarity −1. Alone, the proposition stands
   at trit −1; against ex. 3 it mints `negation_fork`, slot
   trit 0. The quote retains "is not" verbatim.
5. **"The ancestry of Eve's mother is not Czech and Russian."**
   MAPS (G2, negated). Denial of (`Eve's mother`, `ancestry`,
   `Czech & Russian`). Against ex. 1: **no fork** — different
   value; `Czech & Russian` is recorded as a denied value on the
   slot. (In the real corpus this denial is true to Family
   History and false to the Personal History — the machinery
   records it; canon is not the skill's business.)
6. **"Eve lives in Melbourne."**
   MAPS (G3). (`Eve`, `lives_in`, `Melbourne`), assertion.
7. **"Eve is married to Daniel."**
   MAPS (G3). (`Eve`, `married_to`, `Daniel`), assertion.
8. **"Claire is the mother of Eve."**
   MAPS (G3). (`Claire`, `mother_of`, `Eve`), assertion — and
   **no** inverse claim about Eve is emitted (§2.1).
9. **"Eve's eye color may be hazel-green."**
   MAPS (G2, hedged). Claim recorded with `modality: hedged`,
   proposition contribution trit 0. Against ex. 2 it fires
   nothing, resolves nothing; the record shows the hedge as an
   annotation on the proposition.
10. **"Eve lived in Paris."**
    MAPS (G3, past surface form). (`Eve`, `lives_in`, `Paris`),
    `tense: past`, timestamp = the *text's* provenance date.
    Against ex. 6 it **forks** — the tense-blindness limitation
    of §2.5, demonstrated on purpose: the fork, not a silent
    "she moved," is the honest v1 output.
11. **"In the Family History, the ancestry of Eve's mother is
    French and Czech."**
    MAPS (G5). Kind `index_attribution`, source = the text
    containing this sentence, target = `Family History`, slot
    (`Eve's mother`, `ancestry`, `French & Czech`). Verified
    against the Family History's own ingested assertion (ex. 1's
    slot) — the c08-vs-c02 check, in the direction where the
    index is *right*.
12. **"The Eve Companion Knowledge Base contains 33 files."**
    MAPS (G6). (`Eve Companion Knowledge Base`, `file_count`,
    `33`), kind `assertion` — a text asserts a count; only a
    *run* measures one (the testbed's c25-vs-c26 distinction,
    preserved).

### Out-of-grammar and adversarial (8)

13. **"I do not feel safe."**
    REFUSES (`unparseable-subject`; also no listed relation).
    First-person subject, unlisted verb — and the standing
    warning of §2.3: an extractor that drops "do not" records
    the *opposite* of this sentence. The only correct outputs
    are a claim that carries the negation or no claim at all;
    this grammar can produce neither, so it refuses.
14. **"She has hazel-green eyes."**
    REFUSES (`pronoun-subject`). No coreference in v1; the
    referent is not guessed, even when a human finds it obvious.
15. **"All engineers are careful."**
    REFUSES (`quantified-claim`). No slot exists for a universal
    to land on (§2.6); mapping it onto any individual would
    fabricate a claim.
16. **"Eve is probably the best cartographer in Florida."**
    REFUSES (`out-of-grammar`). The hedge does **not** rescue
    it: hedge-downgrading applies only to sentences that parse
    fully without the hedge, and the superlative shape is not
    G1. All-or-nothing means all-or-nothing.
17. **"Eve's eye color is not gray-amber, they are hazel-green."**
    REFUSES (`multi-clause`). The trap sentence for §2.3:
    salvaging either clause fabricates — the denial alone loses
    the assertion, the assertion alone loses the denial and
    invents a clean claim the text never made cleanly. Whole
    sentence, no claim, refusal logged.
18. **"The index is wrong about her mother."**
    REFUSES (`meta-claim`; also `pronoun-subject`). Whether an
    index is wrong is *computed* by `fact_conflicts` against the
    indexed document — it is never asserted into a slot by a
    text, including this one.
19. **"Eve's favorite place is the bank."**
    MAPS WITH FLAG (G2). (`Eve`, `favorite_place`, `bank`),
    assertion — plus an **ambiguity annotation**: the value
    string `bank` renders two distinct hash-categories at the
    filing surface (financial institution; river edge). The
    skill records the string and the quote and flags the
    ambiguity; it does **not** resolve it. Disambiguation would
    be comprehension, and comprehension is not the skill's
    charter (§1). Downstream, the filing layer must treat the
    value as ambiguous, and the rendering surface must not
    silently pick one category's display name (§4).
20. **"Eve must be French."**
    REFUSES (`unlisted-modal`). `must` is an epistemic modal
    outside the listed hedge set, and its failure mode is the
    upgrade this design forbids: an inference wearing the
    grammar of a fact. Nothing upgrades. Ever.

---

## 6. Build shape (for the future increment — not this one)

**Placement.** Beside the store tooling, following the
established one-module-per-faculty pattern:

- `store/english.py` — parser (inbound) and renderer (outbound),
  stdlib-only, deterministic; imports `fact_conflicts`'
  formats, writes **fixtures and refusal logs only** — it never
  opens the slot store for writing (§1, separation of powers).
- `store/english-parameters.json` — format
  `omni-mind-english-parameters/1`, DAG-registered: grammar
  shapes, the relation table, hedge markers, modal refusals,
  refusal reason classes, each with provenance. Grammar changes
  are parameter amendments with reasons, never silent code edits
  — the trust-parameters precedent.
- `store/fixtures/english-corpus-v1.json` — the §5 appendix as a
  fixture (format `omni-mind-english-corpus/1`), frozen with
  this brief.
- `store/tests/test_english.py` — the gate below as unittests.
- `store/records/english-ingest-<date>.json` — per-run ingestion
  records (claims emitted, refusals by class, coverage),
  DAG-registered like every other run record.

**The gate to pre-register for the build** (stated here so the
build inherits it, margins frozen before the build's first run):

1. **Appendix precision:** all 12 in-grammar examples map
   exactly — slot-for-slot, polarity, modality, kind — against
   §5; all 8 adversarial examples produce exactly the specified
   behavior (refusal with the named class; ex. 19's flagged
   mapping).
2. **Zero silent negation drops** across the adversarial set,
   with ex. 13 and ex. 17 named individually in the test.
3. **Anchoring:** 100% of emitted claims carry quotes that are
   verbatim substrings of their source texts — mechanical check,
   no sampling.
4. **Held-out corpus:** before the gate run, the builder freezes
   a second corpus from a real document not in §5 (an Eve
   document or the framework review), with expected mappings
   registered *before* the parser runs on it — the appendix
   proves the parser fits the brief; the held-out corpus proves
   it wasn't taught to the test.
5. **Determinism:** the same text ingested twice yields
   byte-identical fixtures and refusal logs.
6. **No regression:** the Eve `/1` fixture runs record-identical
   under the `/2` reader; existing suites at their recorded
   baselines; DAG verifies; **and** a skill-ablation leg — the
   store's verdicts recomputed with the skill's outputs withheld
   must equal the verdicts with them, for every slot the skill
   did not contribute claims to (the §1 "delete the organ, the
   judgments stand" law, made testable).

**Open rulings — needed before a build, posed here, not decided
here:**

1. **Relation vocabulary size.** §2.2 proposes 6 relational
   phrases plus the copula/attribution/count frames. Rule on the
   set: smaller (copula frames only, relations later), as
   proposed, or larger — knowing each addition is a permanent
   semantic commitment the contradiction machinery must honor.
2. **Rendering before reading, or reading before rendering?**
   This brief's recommendation: **rendering first.** It is
   slot-filling over DAG state that already exists, its
   conformance test is mechanical, its risk surface is the
   smaller one, and it gives Mind the audit view she currently
   lacks — she can be *read* before she can read. But it is a
   sequencing ruling, and it is Caleb's/Nova's to make.
3. **Hedged claims: stored or refusal-logged only?** §2.4 stores
   them as trit-0 annotations (a hedge is evidence about a
   text's certainty, and a teller's hedging pattern is
   trust-relevant signal). The alternative — treat hedged
   sentences as refusals — is simpler and loses that signal.
   This brief proposes storing; the ruling is open.
4. **Subject identity across texts.** v1 inherits the testbed's
   stance: normalized string equality. Two texts' `Eve` are the
   same subject because the string matches. At curriculum scale
   this will eventually want a governed entity-alias layer; the
   ruling needed is only whether that layer is a *precondition*
   for the reading build or a named, accepted v1 limitation (this
   brief recommends: accepted limitation, named in every
   ingestion record).

---

## Decisions summary

- Transducer, not comprehension; transcription is the honest
  word. No write path to verdicts; no judgment routes through
  language; renderings are never sources for what they render.
- Bounded grammar: five shapes (kind, attribute, relation,
  attribution, count), one claim per sentence, all-or-nothing
  parsing, trit-0 refusal with logged reason classes.
- Relations: closed starter set in a governed parameters file;
  open vocabulary rejected (evasion, silent semantics, unmeasured
  growth). Attributes verbatim-only in v1; no alias table yet.
- Negation is grammar, not post-processing: polarity −1 claims,
  `negation_fork` on collision, denied values recorded, the
  anti-drop rule absolute — the framework corpus's unused
  `negations` set is the standing counterexample.
- Hedges downgrade to trit-0 annotations and never upgrade;
  unlisted modals refuse. Quantifiers refuse. Pronouns refuse.
  Tense is the text's provenance time; slots are tense-blind and
  fork honestly.
- Output contract is the judgment layer's existing input
  contract, extended to `omni-mind-fact-claims/2` with the `/1`
  corpus as a no-regression leg. Every claim quote-anchored to a
  verbatim span or it does not exist. Texts are tellers with
  trust ledgers; attributions are claims about documents,
  checked against them.
- Rendering is template slot-filling over verified state, every
  sentence traceable to its nodes, qualifiers carried by the
  templates themselves.
