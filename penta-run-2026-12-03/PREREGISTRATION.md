# PENTA — pre-registration (frozen before any suite or route run)

*This document, the task definition (`mode63/penta.py`), and the
candidate program (`programs/mlp11.omni` at its reference theta)
are committed before a single tuner suite or omnic route
verification for this increment has run. The only computations
that precede the freeze are the disclosed design-time validations
in §6 (simulation only — no tuner, no routes), which stand in
exactly the position of QUAD's §1.5 validations in the
neuron-growth pre-registration.*

## 1. The task: PENTA

Five sensors `x0..x4`, each in [−10, 10]. Label **+1 (fault) iff
at least two sensors read ≥ 8**, else **−1** — QUAD's rule with
one more sensor. **262 cases**, generated deterministically by
`mode63/penta.py::gen_penta` in ten families:

| Family | Pattern | Cases | Labels |
|---|---|---|---|
| P1 diagonal | (v,v,v,v,v), v ∈ {−10,−9,−8,−7,−6,0,5,6,7,8,9,10} | 12 | +1 iff v ≥ 8 (3 pos / 9 neg) |
| P2 isolated pair | one pair at h ∈ {8,9,10}, others 0 — all 10 pairs | 30 | +1 |
| P3 single | one sensor at h ∈ {8,9,10}, others 0 | 15 | −1 |
| P4 four-high | four sensors at h ∈ {8,9,10}, one at 0 | 15 | +1 |
| P5 mixed pair | one pair at heights (8,9), (9,10), (10,8), others 0 | 30 | +1 |
| P6 two-pair | distinct permutations of (8,8,9,9,0) and of (10,10,−10,−10,0) | 60 | +1 |
| P7 single-vs-negative | distinct permutations of (10,−10,0,0,0) | 20 | −1 |
| P8 triple | exactly three sensors at h ∈ {8,9,10}, others 0 | 30 | +1 |
| P9 pair-plus-negative | distinct permutations of (8,8,−10,0,0) | 30 | +1 |
| P10 sub-threshold sevens | distinct permutations of (7,7,0,0,0) and (7,7,7,0,0) | 20 | −1 |

Totals: **198 positive / 64 negative**, no duplicates (asserted
in the generator).

Grammar inherited from QUAD: off-diagonal companions of a high
sensor are 0, −10, or other highs; mid values (5/6/7) appear only
on the full diagonal (P1) or among themselves with 0 companions
(P10) — never mixed with a high sensor off-diagonal. A lone 10
beside a 7 manufactures pair sums of 17 and breaks the pair-hinge
physics; that was QUAD v1's fatal defect, and this grammar is
what avoids it. In this grammar a pair sum ≥ 15 implies both
members ≥ 8 (verified exhaustively, §6), which is what makes the
task representable by pair-hinge sums at all.

## 2. The control: the adopted mlp7 topology

The control is mlp7's topology — six pair hinges over
(x0, x1, x2, x3) plus one global hinge over the same four, theta
dimension 8, bounds `BOUNDS_MLP7` — run on PENTA with **x4
unseen** (simulation: `ng.sim_mlp7` over the visible 4-tuple).

**Expected obstruction, derived before any measurement:** mlp7's
hinge set covers only the 6 pairs among the first four sensors.
Every pair involving x4 — (0,4), (1,4), (2,4), (3,4) — is
invisible to it, and cases that differ only in x4 can carry
opposite labels: the visible 4-tuple (0,0,8,0) is a lone single
(−1) when x4 = 0 but half of a fault pair (−1 → +1) when
x4 = 8. Grouping the 262 cases by their visible 4-tuple, every
group carrying both labels forces min(#pos, #neg) errors on ANY
function of the visible 4-tuple. The exact floor is computed by
`penta.control_lower_bound5()` (§6: **16 errors**, 12
contradictory visible patterns). The control suite is still run
in full (standing v5, seeds 1–30, budget 1000): the gate
requires the measured control result, not just the bound. As a
reference point, mlp7's adopted theta (−14×6, −28, −1) scores
48 errors on PENTA in simulation (§6).

## 3. The candidate: mlp11, full coverage

`programs/mlp11.omni`: all **ten** pair hinges (lexicographic
over five sensors) plus one global hinge over the full sum, in
mlp7's exact idiom. Theta (b0..b9, bq, t), dimension 12. Bounds,
by the family's declared rule (a pair bias's range is (−16, 0);
the global bias's range is wider because its input sum ranges
over [0, 50] where a pair sum ranges over [0, 20]; the threshold
range is (−12, 0)):

- pair biases (−16, 0) × 10; global bias (−40, 0); t (−12, 0).

Reference theta in the program file: (−14×10, −35, −3) — the
symmetric construction with the family's customary untuned
threshold; it scores 50 errors in simulation (§6) and is a
reference, not a solution.

## 4. Construction first: the derivation

Attempted before the tuner channel runs, exactly as the QUAD
witnesses were derived:

1. **Pair hinge at bias −14** pays ReLU(xi + xj − 14), positive
   iff the pair sum reaches 15. Over PENTA's grammar (§1) a pair
   sum reaches 15 exactly when both members read ≥ 8 — verified
   exhaustively over all 262 cases × 10 pairs, zero violations
   (§6). So each of the ten pair hinges is a hot-pair detector,
   paying (sum − 14) ≥ 2 on a genuine hot pair and exactly 0
   otherwise. Any fault input contains a hot pair, so pair
   evidence ≥ 2.
2. **Global hinge at bias −35** pays ReLU(total − 35). The
   strongest negative input, (7,7,7,7,7), totals exactly 35 —
   the maximum over all negative cases (a negative has at most
   one sensor ≥ 8; the case census confirms no negative totals
   more) — so the global hinge pays 0 on every negative and is
   pure bonus on faults.
3. **Threshold t = −1**: every positive scores ≥ 2 − 1 = +1 > 0;
   every negative scores exactly 0 + 0 − 1 = −1 < 0. Knife
   edges: the isolated (8,8) pair at exactly +1, (7,7,7,7,7) at
   exactly −1.

**Witness: (−14, −14, −14, −14, −14, −14, −14, −14, −14, −14,
−35, −1).** Design-time simulation receipts (§6): **0 errors,
margin 420, min signed score +1** (min positive +1, max
negative −1).

## 5. The tuner channel and the adoption gate

**Tuner channel:** the standing v5 tuner, unmodified, via the
proven port `neurongrowth.run_v5_general` (fidelity re-spotted
for this increment, §6), seeds 1–30 × 1000 eval requests, on
(a) the control topology and (b) mlp11. Pass rates and best
errors are reported as the search channel's record, whatever it
finds.

**Adoption gate — the construction registration, verbatim in
force** (from `store/construct.py`, the registration under which
mlp7 and mlp2l were adopted):

> a solution discovered by construction is adoptable if (a) its
> construction rationale is recorded (the derivation, not just
> the numbers), (b) it verifies 0 errors on the full QUAD case
> set on all three sound routes, with the defective route shown
> to match sim(x3:=0) exactly, and (c) it enters the store
> through the existing formation discipline (compile, goldens,
> re-verify, provenance) — the surprise gate's role for
> constructed solutions: record the candidate's surprise score
> and the construction provenance; construction is a distinct,
> labeled discovery channel, not a bypass.

Instantiated for PENTA, with the two task-specific substitutions
named on its face: in (b), the case set is **PENTA's 262 cases**,
and the defective route must match **sim(x3:=0, x4:=0)** — the
default `run` route zeroes *every* argument past the third, and
PENTA's main takes five arguments, so two fall under the defect.
In (c), the golden set is PENTA itself (the program-memory
analogue of form.py's packed golden, as registered for QUAD),
and the compile leg records `bc_words` without comparing it to
`form.FAMILY_WORDS`.

A **tuner-found** 0-error theta, if the search channel produces
one, is adopted only under the same verification (all sound
routes, the defective-route basis, the formation discipline),
with its provenance labeled tuner-found; among a topology's
0-error seeds the adopted theta is the one found at the fewest
evals (tie → lowest seed), per the neuron-growth registration.
If neither channel produces a verified 0-error solution for
mlp11, this increment closes as an honest non-adoption with
both channels' measured records.

**Non-regression requirements:** at the end, (i) mlp3
(`programs/mlp.omni`, untouched) verifies 0/18 on its four
routes in this copy; (ii) the adopted mlp7 and mlp2l thetas
re-verify 0/96 on QUAD under the construction registration's
route discipline; (iii) `mode63/tuner.py` and
`mode63/population.py` are byte-identical to their pre-work
md5s; (iv) QUAD's control floor still computes to 12 over the
unchanged case set; (v) the store's prior contents are
byte-identical apart from any adoption this increment earns
(the sanctioned changes being the new formation record,
`store/provenance.json` appends, and — only on adoption —
`programs/mlp11.omni` itself, a file this increment creates).

## 6. Design-time validations (disclosed; not tuning)

Simulation only, run before the freeze; none feeds any suite or
adoption decision. Record: `design-checks.json` in this
directory.

1. **Case census:** 262 cases, 198 positive / 64 negative,
   family counts exactly as tabled in §1; no duplicate cases.
2. **Pair-sum fact:** (xi + xj ≥ 15) ⟺ (xi ≥ 8 ∧ xj ≥ 8) over
   all 262 cases × 10 pairs — **0 violations**.
3. **Control floor:** `control_lower_bound5()` = **16 errors**
   (12 contradictory visible 4-tuples) — the mlp7 topology
   provably cannot represent PENTA.
4. **Witness receipts:** (−14×10, −35, −1) scores **0 errors**,
   margin 420, min signed score +1 (min positive +1, max
   negative −1) in simulation.
5. **Reference points:** mlp11's reference theta (−14×10, −35,
   −3) scores 50 errors; mlp7's adopted theta scores 48 errors
   on PENTA (visible-4-tuple simulation).
6. **Program examples:** the five examples in
   `programs/mlp11.omni`'s header were recomputed from the
   simulation at the reference theta and match (497 / 47 / 47 /
   47 / 472; scores 47 / −3 / −3 / −3 / 22).
7. **Tuner-port fidelity spot check:** `run_v5_general` on the
   original mlp task reproduces the stored v5 campaign records
   exactly for seeds 1 and 30 (full record equality) —
   FIDELITY: PASS. (The port's full five-seed proof stands from
   the neuron-growth increment; this is a spot re-check that the
   shipped port is the proven one.)
