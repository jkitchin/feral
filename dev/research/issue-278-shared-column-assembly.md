# Issue #278: assembly when many small fronts share a few columns

## Problem

In a portfolio problem every asset is a front of 4 columns with 61 rows below
it, all in one parent of 64 rows. The arithmetic per leaf is small, so moving its
61 x 61 block to the parent decides the time. `EarlyAssembly::WideParents` already
avoids holding the blocks. Two costs were left:

1. `extend_add` and `Accumulators::absorb` test every entry for zero, which keeps
   the compiler from vectorizing the addition.
2. The block is packed out of the front first and added to the accumulator after.

## Change

1. Where the rows of a block land on consecutive rows of the parent, a column is
   added as a whole. The test for zero has an effect only on the sign of a zero:
   `-0.0 + 0.0` is `0.0`. Adding `-0.0` for a zero is exact and leaves every value
   alone, so the bits stay the same and there is no branch.
2. If the accumulator that takes a front's block is open when the front is
   factored, the block stays in the front and is added from there
   (`ContribLayout::InFront`, `Accumulators::absorb_front`). A front with delayed
   columns extracts its block as before. The task-graph driver has no accumulators
   and is not affected by this part.

Whether the rows are consecutive is decided once per block. Deciding it for each
column cost 0.4% more instructions on case300.

## Evidence

One thread, 4-core VM. "Before" is `c6433d2`.

**Same factors.** 71 matrices (test fixtures, case300, case2869pegase, a
shared-column matrix), `Off` and `WideParents`: digests of rows, pivots, `L` and `D`
are the same before and after in all 142 factorizations, 30 of them with delayed
columns. Statuses are the same.

**Shared columns.** `n` pivots of 1x1, all coupled to the same `w` columns. Median of
the ratios of 8 alternating pairs, each the best of 9 warm factorizations:

| n | w | `Off` before / after, ms | ratio | `WideParents` before / after, ms | ratio |
|---:|---:|---:|---:|---:|---:|
| 300 | 40 | 0.67 / 0.51 | 0.75 | 0.60 / 0.38 | 0.63 |
| 1000 | 60 | 4.31 / 3.11 | 0.71 | 3.90 / 2.22 | 0.57 |
| 3000 | 60 | 22.4 / 18.6 | 0.84 | 12.6 / 6.9 | 0.55 |
| 3000 | 120 | 77.3 / 71.7 | 0.94 | 40.2 / 22.4 | 0.56 |
| 10000 | 60 | 81.5 / 72.6 | 0.89 | 45.6 / 27.3 | 0.60 |

**AC-OPF grids.** No change. case300: 0.999 (`Off`) and 0.997 (`WideParents`), 32 pairs,
quartiles within 0.6%; instructions 35.31 M before, 35.30 M after. case2869pegase:
1.007 and 1.011, 29 pairs, quartiles 0.98 to 1.04. case13659pegase: 1.011 and 0.984,
9 pairs, quartiles 0.78 to 1.04, too noisy to say more.

**POUNCE.** Portfolio problems of the `pounce-portfolio` crate, whole solve, median of
7, ms. Costs are the same to the last digit.

| | 300 assets | 1000 | 3000 |
|---|---:|---:|---:|
| before, `Off` | 192 | 394 | 1316 |
| before, `WideParents` | 98 | 268 | 983 |
| after, `Off` | 124 | 366 | 1278 |
| after, `WideParents` | 79 | 231 | 824 |
| Clarabel | 18 | 89 | 562 |

The first entry is noisy: an earlier run had 125 before and 101 after.
Most of the gain needs `WideParents`, which stays opt-in.

## Not done

- Adding a leaf's update to the accumulator without forming the block: see
  `dev/tried-and-rejected.md`.
- Choosing `WideParents` automatically. #278 stays open for it.
- The parallel driver was not timed.
