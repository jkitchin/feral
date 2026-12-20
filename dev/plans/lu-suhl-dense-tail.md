# Plan: dense tail for the MarkowitzSuhl kernel (issue #232)

## Why

QPLIB_1157 (m = 3,937): the in-place `MarkowitzSuhl` refactor spends
3.37 of ~4.3 ms in the kernel (HiGHS `HFactor::build`: ~3.6 ms total).
The kernel has 611 rows and starts at 2.5% density, but past step 420 the
remaining 191 x 191 block runs from 19% to 100% dense (instrumented
count, journal 2026-12-20 18:40). On a dense block the count lists,
pattern lists and column searches cost several times a plain dense
update. Switching to dense elimination once the active submatrix is dense
is the standard remedy in sparse unsymmetric codes (MA48 switches to a
dense kernel at a density threshold; UMFPACK/MA38 frontal matrices).
`MarkowitzSuhl`'s pivot order carries no compatibility promise
(decisions.md 2026-12-20), so this is allowed; `Markowitz` is untouched.

## Design

- Track the live nonzero count of the kernel incrementally (pivot column,
  pivot row entries, fill, cancellations), so sparse kernels pay nothing.
- At the top of a kernel step, switch when the remaining dimension `d`
  satisfies `DENSE_MIN <= d <= DENSE_MAX` and `nnz >= DENSE_FRAC * d^2`.
- Gather the live block into a column-major `d x d` buffer (reused in
  `SuhlWork`). Right-looking LU, partial pivoting by rows: the pivot is
  the column maximum, so it always passes the threshold test
  `|a_ij| >= u max_k |a_kj|` for any `u <= 1`.
- Column choice: the first remaining column whose max exceeds `ztol`
  (swapped into place). If every remaining column is at or below `ztol`,
  the sparse kernel's singular rule applies unchanged: `Fail` reports the
  smallest original column; `PerturbToEps` pivots on that column at the
  live row with the smallest kernel index, set to `+-abs_floor` (sign of
  the existing entry, + if zero).
- Output per step exactly as the sparse kernel writes it (original
  indices, L column scaled by `1/pivot`, U row pivot first), exact zeros
  not stored.

## Tests (oracle: reconstruction `P A Q = L U` against `A`, solves
against a known `x`, and the `Markowitz` factor as reference)

- dense blocks that take the dense path from the start, sizes around the
  switch bounds: residual, `|L| <= 1`, fill = dense count;
- a sparse kernel that fills in and switches mid-way;
- singular in the dense phase: two equal columns (Fail errors with one of
  them; PerturbToEps gives a finite factor);
- in place == fresh (tests/lu_refactor_inplace.rs already runs Suhl);
- real bases: residual and fill vs the reference (existing test).

## Measure

QPLIB_1157, piperout-d27, QPLIB_3852, bchoco06, 40 synthetic seeds:
time (interleaved) and fill; tune `DENSE_FRAC` / `DENSE_MIN` on these.
