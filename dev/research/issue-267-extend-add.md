# Contribution-block row lists and child-to-parent maps (issue #267)

The issue names two per-front costs, from code reading only: a fresh
`row_indices` `Vec` per contribution block, and an extend-add that looks up
`row_map[row_indices[i]]` and tests it for every entry, with no precomputed
child-to-parent map (relative indices: Schreiber 1982; Liu 1992).

## Facts used

- Trailing rows are never pivoted. A block's rows are therefore its delayed
  columns, then exactly the trailing part of its supernode's static rows
  (#125), which the analysis already holds. Only the delayed columns are news.
- Trailing rows ascend in the block and in every parent layout (`[own |
  delayed | trailing]`, or the Schur swap). Only a delayed column can land to
  the right of a row below it in the block, so only those columns need the
  lower-triangle mirroring.
- Every row of a child's block is a row of its parent's front. The test for a
  missing row was needed only for the delayed rows an accumulator leaves out,
  and those columns come first.

## Candidates

- **V1.** The block stores its delayed columns only (an empty `Vec`, no
  allocation, for most fronts). Each child's rows go through `row_map` once,
  into a scratch list, and the kernel reads that list. Delayed and trailing
  columns get separate loops, the second without mirroring or row test.
- **V2.** V1, with the child-to-parent positions stored in the analysis
  (4 bytes per block row) and used directly when no delay is involved.

`use_static_row_indices = false` keeps blocks that carry all their rows, so it
stays an independent reference.

## Measurements

x86_64, 4 cores, 2026-12-25, `diag_extend_add` (warm `Solver::factor`). The
`case` matrices are AC-OPF KKTs from `scripts/gen_opf_kkt.py`: real grids,
made-up values, not POUNCE dumps. `lattice350` is a 350 x 350 5-point lattice.
Ratios are medians over interleaved process pairs, new / old, with the number of
pairs in brackets. Instructions are per warm sequential factor (callgrind).

| matrix | n | supernodes | rows per block | instructions | sequential | 4 threads |
|---|---:|---:|---:|---:|---:|---:|
| case300 | 7,093 | 1,244 | 4.5 | 0.991 | 1.005 (40) | |
| case2869pegase | 76,645 | 13,930 | 4.7 | 0.988 | 0.971 (24) | 0.994 (24) |
| case13659pegase | 349,359 | 61,030 | 4.5 | | 0.981 (20) | 0.985 (20) |
| case_ACTIVSg25k | 560,889 | 97,565 | 5.1 | | 0.977 (10) | |
| lattice350 | 122,500 | 21,721 | 10.7 | 0.968 | 0.979 (16) | 0.986 (20) |

These are from the final code, which also checks each child's rows against the
parent (0.1 to 0.25% more instructions than without). A first round with 4 to 8
pairs per matrix read 0.955 to 0.977 sequential, 0.974 on case300: too
optimistic. This VM switches between two clock speeds about 25% apart, so a few
pairs can be off by 2-3%.

Extend-add's share of the factor time (clock reads included, about 50 ns per
front): 3.7 -> 3.1% on case13659pegase, 5.3 -> 4.0% on case_ACTIVSg25k,
7.2 -> 4.8% on lattice350. On case2869pegase its time did not change
measurably (1.85 vs 1.90 ms).

**V2 against V1**: 1.011, 1.008 and 1.014 on the first three grids (6 pairs
each, so read it as "not faster"), and the same extend-add time. `row_map` was filled for this very front just before, so
the lookups hit the cache, and with four or five rows per block there are few
of them. V2 would cost memory for nothing. Dropped.

Factors are bit-identical to the previous code on 67 matrices (four grids, the
lattice, 62 checked-in matrices), 18 of which delay pivots.

## Not done

`row_map` itself is still filled and cleared per front, because the original
entries are scattered through it. Removing it needs a stored position per
matrix entry.
