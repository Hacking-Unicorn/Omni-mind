# Curriculum batch 1 — numerics + algebra foundations: REGISTRATION

Registered 2026-12-03 (build session; store records carry the
store's `date.today()`, 2026-12-04, per the established
convention). This file is committed BEFORE any lesson result
exists. The gate below may not be edited after results are seen;
any amendment is a new commit that says it is one.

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
> additions and the append-only `provenance.json`; `golden_walk`
> passes in full; `store/tests/test_affect.py` stands at its
> known disclosed baseline (5/6, the provenance case); the
> canonical `programs/mlp.omni` header examples re-verify on the
> three sound routes (mlp7 / mlp2l live in the neurons copy, not
> this store, and are out of this leg's scope — stated, not
> skipped silently).

## The oracle

Expected outputs are computed by **python-int**: CPython 3
arbitrary-precision integers, `math.gcd`, `math.isqrt`, `//`/`%`
(floor semantics), and `fractions.Fraction` for the rational
lessons — an implementation independent of the Omni programs
under test. The oracle code lives in `store/curriculum.py` and
the golden files it produces are committed with the lessons.

## The result convention (one for the whole batch)

Every lesson returns `payload * 4 + status`:

- status 0 — ok; payload is the lesson's value (packing below).
- status 1 — REFUSED: the input is outside the lesson's
  definition (divide by zero, zero denominator, negative
  exponent, negative isqrt input). Payload is 0. A refusal is an
  explicit result, never a crash and never a silent zero.
- status 2 — no solution (linear_solve only, a = 0, b ≠ c).
- status 3 — infinitely many solutions (linear_solve only,
  a = 0, b = c).

Decode: `status = result mod 4` (floor), `payload = (result -
status) / 4`. Domains below keep `|payload| < 2^60`, so the
packing is exact in i64.

Fraction payload packing (frac_norm, frac_add, frac_mul,
linear_solve): a normalized fraction (n′, d′) — d′ > 0,
gcd(|n′|, d′) = 1, zero is (0, 1) — packs as
`n′ * (2D + 1) + (d′ + D)`, where D is the lesson's proven
bound on d′. After reduction the components only shrink, so
the input bounds below prove the output bounds.

## Language facts established by probe BEFORE design (2026-12-03)

Measured on all three sound routes with throwaway programs:

1. `/` and `%` **truncate toward zero** (−7/2 = −3, −7%2 = −1).
   Floor semantics are the lesson's definition; the divmod
   program applies the standard correction.
2. **Division by zero silently returns 0** (exit 0) on every
   route. Hence every lesson guards its denominators BEFORE
   dividing and answers status 1 instead.
3. **Source literals must satisfy |literal| ≤ 2,147,483,647**
   (i32) or the two Rust routes reject the program ("number too
   large to fit in target type"); pure-run accepts more. All
   lesson constants are ≤ 200,000,001 by construction; large
   values enter only as CLI arguments (i64, probed to 10^15)
   or are built arithmetically.
4. Arithmetic **wraps modulo 2^64** on overflow, identically on
   all routes. Lesson domains keep every intermediate inside
   i64, so wrap never occurs in-domain; each lesson's face
   states its exactness domain.
5. The default `run` route is defective (arguments past the
   third arrive as 0) and is NOT used anywhere in this batch.

## The lessons (7 lessons, 10 programs)

1. **divmod** — `divmod.omni`, main(a, b). Floor division:
   q = floor(a/b), r = a − q·b, so r has b's sign or is 0.
   Payload = q·(2|b|) + (r + |b|) (decodable given b; |payload|
   ≲ 2|a| + 2|b|). Domain |a| ≤ 10^15, |b| ≤ 10^15. b = 0 →
   status 1.
2. **gcd** — `gcd.omni`, main(a, b) → gcd(|a|, |b|) ≥ 0;
   gcd(0, 0) := 0. Domain |a|, |b| ≤ 10^15. No refusals.
3. **pow** — `pow.omni`, main(a, e) → a^e by squaring.
   e ≥ 0; **0^0 := 1** (the algebraic convention; also
   Python's). Exact while |a^e| ≤ 2^60. e < 0 → status 1.
4. **isqrt** — `isqrt.omni`, main(n) → floor(√n), binary
   search. Domain 0 ≤ n ≤ 2^60 (so mid² ≤ 2^60 in the search).
   n < 0 → status 1.
5. **fractions** — three programs. `frac_norm.omni`
   main(n, d): normalize (sign canonicalization + reduction);
   |n|, |d| ≤ 10^6, D = 10^6. `frac_add.omni` and
   `frac_mul.omni`, main(n1, d1, n2, d2): exact sum / product,
   normalized; |nᵢ|, |dᵢ| ≤ 10^4, D = 10^8 (unnormalized
   numerator ≤ 2·10^8, denominator ≤ 10^8; reduction only
   shrinks). Any zero denominator → status 1.
6. **linear_solve** — `linear_solve.omni`, main(a, b, c):
   solve a·x + b = c over the rationals; x = (c − b)/a
   normalized, D = 10^6. |a|, |b|, |c| ≤ 10^6. a = 0 → status
   3 if b = c, else status 2.
7. **quadratic** — two programs, EVALUATION ONLY (no
   root-solving in this batch; stated on both faces).
   `quad_eval.omni` main(a, b, c, x) → a·x² + b·x + c;
   |a|, |b|, |c| ≤ 10^6, |x| ≤ 10^3. `quad_disc.omni`
   main(a, b, c) → b² − 4ac; |a|, |b|, |c| ≤ 10^6.

## Provenance shape

Per lesson: a derivation note (in the program's header, hence
inside its content hash, and summarized in its record) — why
the algorithm is correct. Labels on every record:
`curriculum/numerics-batch-1`, teacher-channel
`authored-by-Nova's-builders`, oracle `python-int`. DAG: one
batch node (`curriculum-numerics-batch-1`), one record node
per lesson (registered for attempts, adopted or not), one
`lesson` node per adopted program (parents: its record node).

## Prediction (registered)

All 10 programs adopt; DAG 126 → 147 nodes. Any deviation is
reported as measured, with failing cases named.
