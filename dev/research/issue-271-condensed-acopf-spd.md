# Issue #271: where a condensed AC-OPF refactorization spends its time

Session 2026-12-25-02. The issue reports a 2x gap to CHOLMOD on an SPD
matrix (n = 674k, 81,653 fronts) that was dumped and not attached.

## Reproducing without the dump

`crates/feral-diagnostics/src/bin/bench_271_condensed_acopf.rs` builds the
matrix from `pglib_opf_case78484_epigrids.m` (public, CC-BY 4.0, not
vendored). The variables are `(va, vm, 4 flows per branch, pg, qg)` and
`K = Sigma + J^T D J`, scaled to a unit diagonal. The values are synthetic.

|                    | issue        | rebuilt      |
|--------------------|--------------|--------------|
| n                  | 674,142      | 674,574      |
| nnz, lower         | about 4.3M   | 4,305,500    |
| supernodes         | 81,653       | 81,321       |
| largest front      | 442          | 408          |
| `sum (r-j)^2`      | 1.29G        | 1.260G       |
| share over 128 rows| 64.0% flops  | 62.7% flops  |

CHOLMOD 5.2.0 (Ubuntu 24.04, OpenBLAS, one thread) called as in the issue:
permuted once, natural ordering, int32, lower `stype`.

Host: Xeon at 2.3 GHz with AVX-512, 4 vCPU, noisy. FERAL refactor
medians 550-622 ms (main at c03ec8e, which already has #266), CHOLMOD 392-481 ms. The gap here is 1.2-1.5x, not 2x.

## Profile

`phases` mode, ms per refactor. The timers inflate the total to about 660.

| phase                                   | ms  |
|-----------------------------------------|-----|
| trailing update (`apply_blocked_schur`) | 222 |
| scalar loop of fronts with < 8 pivots   | ~100 (by difference) |
| panel (`lblt_panel_frontal`)            | 72  |
| extend-add                              | 50  |
| L extraction                            | 37  |
| scalar tail                             | 32  |
| contribution copy                       | 26  |
| scatter of A                            | 26  |

Outside the loop: tolerance norm 19 ms, value permutation 15 ms.

Fronts have few pivots, at every size:

| rows     | fronts | flops % | mean rows | mean pivots | p90 pivots |
|----------|--------|---------|-----------|-------------|------------|
| up to 16 | 50,472 | 2.2     | 12        | 5           | 8          |
| 17-32    | 21,949 | 8.0     | 24        | 13          | 16         |
| 33-64    | 6,617  | 11.1    | 42        | 16          | 17         |
| 65-128   | 1,606  | 16.0    | 89        | 18          | 22         |
| 129-256  | 600    | 33.9    | 172       | 25          | 40         |
| over 256 | 77     | 28.8    | 300       | 63          | 106        |

## Causes, from reading the kernels

1. **Tile entry and exit.** `PackedTiles` copies every 8x4 tile in and out
   with a scalar loop that tests `i < nrow && i >= j` per element. At 16
   pivots the tile's arithmetic is 128 cycles (AVX2, `mul` then `sub`), and
   the 64 guarded copies cost about as much. Only tiles on the diagonal or
   at the bottom edge need the tests.
2. **One dispatch per pivot and column.** The panel's peek-ahead applies
   each earlier pivot with its own axpy, so column `c` is loaded and stored
   `c` times. The scalar step does the same for each trailing column. Fronts
   with fewer than 8 pivots (44k of 81k) take that path throughout.
3. **Baseline codegen.** Loops outside `schur_kernel` compile for SSE2: the
   column-maximum scan, the scaling by `1/d`, packing, and the copies.
4. **Double writes.** `L` is zero-filled and then overwritten entry by entry.
5. **Extend-add** looks the row map up for every entry (about 18M per
   refactor, 2.8 ns each). The map is increasing unless a pivot was delayed.

6. **Bunch-Kaufman leaves the diagonal.** Found after the plan was written, with
   the panel counters. The matrix is positive definite, yet 32,881 of 58,802
   panels end early because `|d| >= 0.64 * max` fails, 7,760 of them for a swap.
   Every such pivot paid a rank-1 pass over the whole trailing block. CHOLMOD
   never does. It also explains why the issue saw no gain from `sqd_mode`: that
   mode skips the search but ran an unblocked loop.

## What the reference codes do

CHOLMOD's supernodal code assembles into a dense column block and calls
`dsyrk`/`dgemm`, `dpotrf` and `dtrsm` (Chen, Davis, Hager and Rajamanickam,
2008). It has no pivot search. SSIDS separates a positive definite path
(`cholesky.cxx`) from the indefinite one, chosen by the caller.

FERAL does not need a separate mode to get this. On a run of plain 1x1
accepts the Bunch-Kaufman code only counts the sign, scales the column and
defers the update. A kernel can run that case for a whole panel and return at
the first column where any other branch would be taken.

## Constraint: no change of result

The default kernels round `mul` and then `sub` per element, in ascending
pivot order, and that is pinned by `tests/golden_bits.rs`. Every change
considered here only reorders work between elements. So AVX-512 gives the
same bits as AVX2, and FMA does not. FMA was slower in the issue's runs and
is left alone.

AVX-512 intrinsics are stable from Rust 1.89. FERAL's MSRV is 1.85, so an
AVX-512 path cannot be on by default without raising it. A prototype gained 4%
(`dev/tried-and-rejected.md`, 2026-12-25).

## Earlier entries that bear on this

- 2026-08-09, "explicit pulp SIMD for the eager rank-1 pivot update" (flat).
  That kept one pass per pivot and widened the lanes. The change here removes
  the passes: all pivots of a panel are applied to a column in one visit.
- 2026-06-30 "B-1a panel packing" rejected packing the source for strided
  kernels. The packed tiles stay; this changes their entry and exit.
- 2026-08-09 `nemin` retune: not touched.

## Outcome

Every factor bit is as before on 69 in-repo matrices with eight option sets, on
the condensed matrix (default and `sqd_mode`), and on two indefinite AC-OPF
KKTs. ms per refactor on the condensed matrix, one thread. The VM's speed drifts
by up to 1.7x within minutes, so the minimum is the better guide:

|                       | median of runs | min |
|-----------------------|----------------|-----|
| FERAL before          | 538-827        | 521 |
| FERAL after           | 322-442        | 317 |
| `sqd_mode` before     | 500-645        | 470 |
| `sqd_mode` after      | 280-638        | 275 |
| CHOLMOD 5.2.0         | 362-488        | 360 |

Single dense SPD fronts, best of repeated runs, microseconds:

| front     | before | after  |
|-----------|--------|--------|
| 12x5      | 0.5    | 0.4    |
| 24x13     | 1.9    | 0.9    |
| 90x18     | 16.7   | 7.4    |
| 300x63    | 410    | 222    |
| 1024x1024 | 43,946 | 15,827 |
| 2048x256  | 120,786| 38,213 |

The indefinite KKTs of case1354 and case9241 did not change beyond noise (10.4
to 10.2 ms and 95.9 to 90.8 ms, min of five runs of nine): their fronts are
small and full of 2x2 pivots.

The packing threshold (4096 entries of the pivot block) was measured. Never
packing costs about 20% on fronts of 1024 rows, always packing about 25% on
24x13. The condensed matrix does not tell the difference.

What is left in a refactor of about 370 ms: trailing updates 62, panels 38,
narrow fronts 30, extend-add 30, L copy 26, contribution copy 21, scatter 19,
value permutation about 15 and the tolerance norm. No single item stands out.
The solve was not touched (FERAL 95-105 ms, CHOLMOD 68-72).

## AVX-512, second look (session 2026-12-25-03)

The first prototype kept the 8x4 tile. With 8 lanes that is one vector per column:
four additions in flight, at a latency of 4 cycles and one addition per cycle,
so the unit idles at the slightest delay. The panel, which updates one column four
vectors at a time, has the same limit.

Best of interleaved runs, time relative to AVX2 with the old kernels:

| front     | AVX2 (us) | AVX-512, 8 rows | 16 rows | 24 rows | 24 rows, panel 8 vectors |
|-----------|-----------|-----------------|---------|---------|--------------------------|
| 90x18     | 7.8       | 0.92            | 0.91    | 0.94    | 0.84                     |
| 300x63    | 279       | 0.85            | 0.82    | 0.79    | 0.66                     |
| 512x512   | 2,571     | 0.92            | 0.89    | 0.84    | 0.72                     |
| 1024x1024 | 18,112    | 0.91            | 0.87    | 0.78    | 0.73                     |
| 2048x256  | 42,950    | 1.03            | 0.88    | 0.76    | 0.75                     |

The eight-vector panel also helps AVX2: 0.92 on 90x18, 0.79 on 300x63, 0.87 on
512x512, no change above. AVX-512 costs about 25 ns per front below 32 rows, so
fronts of less than 64 rows stay on AVX2.

Alternating AVX2 and AVX-512 between refactorizations in one process, median of
the paired ratios: 0.950 on the condensed KKT (58 each), 0.922 on the
uncondensed one (20 each). One Xeon with two 512-bit units; CPUs that lower their
clock for AVX-512 were not measured.

Some processes stay slow for all their refactorizations (best run above 390 ms
instead of 290-365). First samples pointed at AVX-512: 8 of 21 processes against
0 of 21 with AVX2. Strictly alternating processes did not: 3 of 22 with
AVX-512, 8 of 22 with AVX2 (11 and 8 of 43 in all). Core clock (a chain of
dependent multiplications between refactorizations) and memory bandwidth are the
same in slow and fast processes, and no huge pages are in use. It is not the
vector width. Median of the best runs of 14 processes each: 314 ms with AVX-512,
328 with AVX2.

It is not this change either (asked in the review of PR 273). Of 28 processes
each, alternating, 5 were slow on main at 7aa254e and 7 on the branch. Best runs
have a gap on both: 483-532 and 567-782 ms on main, 284-322 and 343-461 ms on the
branch. The branch loses more in relative terms (five processes above 1.3 times
the median, one on main), and its slowest are still faster than main's fastest.
In a steadily slow process the block kernels take 1.4 times as long and the memory-bound
copies 1.15 times. A register-only loop that keeps both vector units busy, timed
between refactorizations, slows down in the same runs (correlation 0.6 on main,
0.4 on the branch, 120 runs each). That points to load on the host's shared
cores, but does not prove it.
