# Curriculum batch 2 — algebra & functions: REGISTRATION

Registered 2026-12-04 (build session; store records carry the
store's `date.today()` per the established convention). This
file is committed BEFORE any lesson result exists. The gate
below may not be edited after results are seen; any amendment
is a new commit that says it is one.

This batch is the FIRST curriculum batch landed as a **module**
under Caleb's modularity doctrine (roadmap, 2026-12-04): the
whole batch — programs, goldens, gate tool, records, manifest —
lives in `store/modules/algebra-batch-2/`, carries a manifest
(`MANIFEST.json`: provides / depends-on / provenance / gate
status), and must pass an injection test and a pull test in
addition to the adoption gate (below).

## The gate (verbatim, binding)

> A lesson is ADOPTED if and only if (a) its program compiles
> clean (`omnic compile`, exit 0), (b) it scores **0 mismatches
> against the independent oracle over its full golden set on all
> three sound routes** — rust-wasm (`omnic-main run-wasm`),
> rust-rustflag (`omnic-main run --rust`), pure-run
> (`omnic_pure.elf run`) — and (c) after registration the written
> file re-verifies identically on the same three routes. A lesson
> failing any leg STAYS OUT of the DAG as a citizen and is
> reported with its failing cases; it is never forced and never
> quietly dropped. The batch record registers every lesson's
> attempt (adopted or not); only adopted programs gain a
> `lesson` node.
>
> No regressions: after the batch, the provenance DAG verifies
> at its new count with every pre-existing node unchanged; all
> prior store files are byte-identical apart from this batch's
> additions and the append-only `provenance.json`; the full
> store test census (126 tests, ten suites) stays green.
>
> Module legs: (d) INJECTION — a scratch store at the pre-batch
> state, given only this module directory added, resolves every
> reference in the manifest (files present with matching
> SHA-256; every depends-on DAG node present), verifies its
> provenance DAG, and re-runs every adopted lesson's goldens at
> 0 mismatches on the three sound routes from the scratch copy.
> (e) PULL — removing the module (its directory and exactly its
> DAG nodes) from a scratch copy of the post-batch store leaves
> every remaining file byte-identical to the pre-batch store,
> `provenance.json` included.

## The oracle

Expected outputs are computed by **python-int/Fraction**:
CPython 3 arbitrary-precision integers and `fractions.Fraction`
— an implementation independent of the Omni programs under
test. The oracle code lives in this module's `gate.py` and the
golden files it produces are committed with the lessons.

## The result convention (batch 2)

Every lesson returns `payload * 8 + status`:

- status 0 — ok / decided-affirmative (payload is the value;
  for the checker lessons, payload = +1: the identity is
  PROVEN).
- status 1 — REFUSED: the input is outside the lesson's
  definition (invalid packing, zero denominator, degenerate
  base, index out of range). Payload is 0 unless the lesson's
  face says otherwise. A refusal is an explicit result, never
  a crash and never a silent zero. For the checker lessons
  status 1 is the trit-0: *cannot decide here*.
- status 2 — NO EXACT ANSWER of the requested kind: no real
  roots (payload = the discriminant), no exact logarithm
  (payload 0). The honest negative, never a silent 0.
- status 3 — DOUBLE ROOT (quad_solve only; payload = the
  packed root fraction).
- status 4 — NOT REPRESENTABLE within the lesson's stated
  exact bound (payload 0). The exact value exists; this
  lesson's register cannot hold it, and says so.
- status 5 — TWO IRRATIONAL ROOTS (quad_solve only;
  payload = the discriminant: the roots are (−b ± √D)/(2a)
  symbolically, exactly).
- status 6 — DECIDED-NEGATIVE (checker lessons only): the
  identity is REFUTED; payload = the witness (first
  mismatching coefficient index, or the evaluation point
  where the two sides disagree).
- status 7 — reserved.

Decode: `status = result mod 8` (floor), `payload = (result -
status) / 8`. Domains below keep `|payload| < 2^60`, so the
packing is exact in i64.

## Shared packings

**POLY3** — a polynomial a0 + a1·x + a2·x² with each
coefficient in [−25, 25], packed as
`(a0 + 25) + 51·((a1 + 25) + 51·(a2 + 25))`, an integer in
[0, 132651). Any program taking a packed polynomial REFUSES
(status 1) an integer outside [0, 132651): it names no
polynomial in this lesson set.

**Fraction packing** (as batch 1): a normalized fraction
(n′, d′) — d′ > 0, gcd(|n′|, d′) = 1, zero is (0, 1) — packs
as `n′·(2D + 1) + (d′ + D)` for the lesson's bound D, sound
when |n′| ≤ D and d′ ≤ D (reduction only shrinks components,
so input bounds prove output bounds).

**Pair packing** (two fractions with the same D): with
PMIN/PMAX the extreme values of the single-fraction packing
over its full component range and W = PMAX − PMIN + 1, the
pair packs as `(p1 − PMIN)·W + (p2 − PMIN)`, a bijection onto
[0, W²).

## Language facts relied on (established by batch 1's probes)

Truncating `/` and `%`; division by zero silently returns 0
(every lesson guards its denominators BEFORE dividing);
source literals |literal| ≤ 2,147,483,647 (all lesson
constants are small; large values enter as CLI arguments);
arithmetic wraps modulo 2^64 (domains keep every intermediate
inside i64 — each lesson's face proves its bound); the M3
frontend rejects reassignment of function parameters inside a
`while` body (helpers copy parameters to let-bound locals);
the default `run` route is defective past the third argument
and is NOT used anywhere in this batch.

## The lessons (7 lessons, 18 programs)

1. **Polynomials over a coefficient list** — the POLY3
   representation.
   - `poly_eval` main(P, x): P(x). |x| ≤ 10⁴, so
     |P(x)| ≤ 25·10⁸ + 25·10⁴ + 25 = 2,500,250,025.
   - `poly_add` main(P, Q): coefficient-wise sum; output
     coefficients in [−50, 50] packed base 101 offset 50
     (stated on the face: the sum's packing is its own).
   - `poly_mul` main(P, Q): the product, degree ≤ 4; its
     coefficients are bounded by 625 / 1250 / 1875 / 1250 /
     625 (each a sum of ≤ 3 products of two [−25, 25]
     coefficients), packed base 3751 offset 1875, five
     digits: payload < 3751⁵ < 2⁶⁰.
2. **Quadratic solving** (extends batch 1's evaluation-only
   quad_eval / quad_disc to actual solving).
   - `quad_solve` main(a, b, c): |a|, |b|, |c| ≤ 1000.
     a = 0 → status 1 (not a quadratic; batch 1's
     linear_solve owns that theorem). D = b² − 4ac ∈
     [−5·10⁶, 5·10⁶]. D < 0 → status 2, payload D (the
     discriminant trit is −1: no real roots). D = 0 →
     status 3, payload = pack of the double root −b/(2a)
     with D_frac = 3236 (|−b| ≤ 1000, |2a| ≤ 2000 before
     reduction). D > 0 a perfect square → status 0,
     payload = the pair packing (D_frac = 3236) of the two
     rational roots, smaller first (root numerators
     |−b ± √D| ≤ 1000 + 2236 = 3236, denominators ≤ 2000).
     D > 0 not a perfect square → status 5, payload D
     (two irrational roots, given symbolically exactly).
3. **Function composition & inverse.**
   - `compose_eval` main(P, Q, x): P(Q(x)) for POLY3 P, Q;
     |x| ≤ 100, so |Q(x)| ≤ 252,525 and
     |P(Q(x))| ≤ 25·252525² + 25·252525 + 25 < 2⁴¹.
   - `compose_lin` main(P, m, t): the polynomial P(m·x + t)
     for POLY3 P and |m|, |t| ≤ 25; output coefficients
     bounded by 15625 / 31875 / 16275, packed base 63751
     offset 31875, three digits.
   - `lin_inverse` main(m, t): the inverse of f(x) = m·x + t
     as the coefficient pair (1/m, −t/m), each a normalized
     fraction, pair-packed with D_frac = 1000.
     |m|, |t| ≤ 1000; m = 0 → status 1 (a constant function
     has no inverse — stated, not fudged).
4. **Exponent & logarithm, exact.**
   - `rat_pow` main(n, d, e): the exact rational (n/d)^e,
     |n| ≤ 100, 1 ≤ |d| ≤ 100, |e| ≤ 6. Powers reach at
     most 100⁶ = 10¹² in absolute value (no wrap). The
     result is reduced; representable iff the reduced
     components satisfy |n′| ≤ 10⁶ and d′ ≤ 10⁶, packed
     with D = 10⁶ (batch 1's fraction packing); otherwise
     status 4. 0⁰ := 1 (batch 1's recorded convention);
     0 to a negative power → status 1.
   - `log_exact` main(v, b): the exact integer logarithm —
     the e ≥ 0 with b^e = v, for 1 ≤ v ≤ 10¹⁵ and
     2 ≤ b ≤ 10⁶. No such e → status 2 (the true logarithm
     is not an integer; the lesson answers trit-0, never an
     approximation).
5. **Absolute value & piecewise evaluation.**
   - `abs_val` main(x): |x|, |x| ≤ 10¹⁵.
   - `sign_trit` main(x): the sign itself as a trit payload
     (−1 / 0 / +1), |x| ≤ 10¹⁵.
   - `piecewise_eval` main(x): f(x) = −2x + 3 for x < −5;
     x² + 1 for −5 ≤ x ≤ 5; 3x − 40 for x > 5. |x| ≤ 10⁶.
     Total on its domain; the goldens crowd the two seams.
6. **Sequences, exact.**
   - `arith_nth` main(a1, d, n): a1 + (n−1)·d.
   - `arith_sum` main(a1, d, n): n·(2·a1 + (n−1)·d)/2,
     computed by dividing the provably-even factor first
     (if n is odd, (n−1)·d is even, so 2·a1 + (n−1)·d is
     even; if n is even, n/2 is exact) — no truncating
     division ever touches an odd numerator.
     |a1|, |d| ≤ 10⁶, 1 ≤ n ≤ 10⁶; |sum| ≤ 5.01·10¹⁷.
   - `geo_nth` main(a1, r, n): a1·r^(n−1).
   - `geo_sum` main(a1, r, n): Σ_{k<n} a1·r^k.
     |a1| ≤ 10⁶, |r| ≤ 10³, 1 ≤ n ≤ 64. EXACT BOUND:
     LIMIT = 10¹⁸ — status 4 iff any term |a1·r^k| or any
     partial sum exceeds LIMIT in absolute value (the
     mathematical definition; both the program's guarded
     iteration and the oracle's bignum evaluation implement
     exactly this rule).
7. **Symbolic identity checking** — prove or refute, never
   assert.
   - `factor_check` main(P, c, r1, r2): the claim
     c·(x − r1)(x − r2) = P(x) as formal polynomials,
     |c|, |r1|, |r2| ≤ 100. Expansion: c·x² − c(r1+r2)·x +
     c·r1·r2, compared against P's coefficients from the
     constant term up (index 0, 1, 2). All equal → status 0,
     payload +1 (proven). First mismatch at index i →
     status 6, payload i (refuted, witness named).
   - `poly_identical` main(P, Q): identity of two POLY3
     polynomials by the polynomial identity theorem — two
     polynomials of degree ≤ 2 agreeing at 3 distinct
     points are the same polynomial. Evaluated at x = 0, 1,
     2 in order: all agree → status 0, payload +1 (proven,
     not sampled — three points decide degree ≤ 2). First
     disagreement at x → status 6, payload x (refuted, the
     witness point named). Outside the packing domain →
     status 1 (cannot decide here: the checkers' trit-0).

## Provenance shape

Per lesson: a derivation note in the program's header (inside
its content hash, summarized in its record) — why the
algorithm is correct. Labels on every record:
`curriculum/algebra-batch-2`, teacher-channel
`authored-by-Nova's-builders`, oracle `python-int/Fraction`.
DAG: one batch node (`curriculum-algebra-batch-2`), one
record node per lesson attempt, one `lesson` node per adopted
program (parents: its record node). Records live in this
module's `records/` directory — the module carries its own
paper trail, so pulling the module pulls exactly its nodes,
its records, and its files.

Depends-on (manifest): batch 1's batch node
`curriculum-numerics-batch-1` and its lesson nodes — gcd
(reduction in quad_solve / rat_pow / lin_inverse), pow and
isqrt (rat_pow / geo_nth / quad_solve), frac_norm (the
fraction packing and canonical form), linear_solve
(quad_solve's a = 0 case defers to it), quad_eval and
quad_disc (quad_solve is their extension to solving).

## Prediction (registered)

All 18 programs adopt; DAG 169 → 169 + 1 + 18 + 18 = 206
nodes. Any deviation is reported as measured, with failing
cases named.
