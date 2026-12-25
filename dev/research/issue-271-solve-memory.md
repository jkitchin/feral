# Where a sparse solve spends its time (issue #271)

Session 2026-12-25-03. Matrix: the condensed 78,484-bus AC-OPF KKT of
`issue-271-condensed-acopf-spd.md`: n = 674,574, 81,321 fronts, 171 MB of stored
L, 1.66M front rows. One thread, Xeon 2.3 GHz (2 MB L2 per core), 4 vCPU VM with
drifting speed.

## Measurements

ms, minimum / median, `solve_into` 106-133 / 107-153, CHOLMOD 5.2.0 68-82:

| step                                         | min   | median |
|----------------------------------------------|-------|--------|
| forward sweep                                | 45-58 | 48-61  |
| backward sweep                               | 53-81 | 56-84  |
| reading L once                               | 24-31 | 25-33  |
| gathering every front's rows once            | 13-18 | 17-19  |
| both permutations                            | 2     | 2      |

Reading L alone runs at 5.5-7 GB/s, and a solve reads it twice. The sweeps
are bound by memory latency, not arithmetic: AVX-512 kernels gain nothing over
AVX2 in either sweep.

L is one allocation per front, 2.1 KB on average, so the hardware prefetcher
starts over at each front. The backward sweep is slower because it visits the
fronts in descending address order and each front in ascending order, which no
stream prefetcher follows.

## Options tried in a prototype

ms, minimum of 15-25 runs, forward / backward:

| variant                                         | forward | backward |
|-------------------------------------------------|---------|----------|
| as is                                           | 46-54   | 56-81    |
| four columns at a time (backward: 8-lane sums)  | 36-43   | 54-69    |
| same, L in one contiguous copy                  | 30-33   | 45-48    |
| same, copy without the dead upper triangle      | 30-32   | 45-50    |
| four columns at a time, software prefetch       | 25-30   | 30-38    |

- Software prefetch on the existing layout beats a contiguous copy, which
  also costs 85-93 ms per factorization.
- The prefetch distance (1 to 6 fronts) and the cap per front (16 KB to
  none) do not matter within noise. 4 KB per front is too little.
- With prefetch, the ordered scalar sums of today's backward sweep take as long
  as 8-lane sums (40-41 against 40-41 ms). So the summation order, and with it
  every bit of the solution, can stay.

## When the factor fits in the cache

Prefetching everywhere slows down small factors. Best time relative to the
solver before the change, single right-hand side / nine right-hand sides:

| matrix          | L (KB) | no prefetch | always prefetch |
|-----------------|--------|-------------|-----------------|
| MUONSINE_0027   | 47     | 1.15 / 1.00 | 1.59 / 1.26     |
| 5-point 60x60   | 880    | 0.72 / 0.91 | 1.07 / 1.57     |
| 150x150         | 6,954  | 0.81 / 1.27 | 0.97 / 1.61     |
| 180x180         | 10,313 | 0.84 / 1.22 | 0.92 / 1.58     |
| 220x220         | 16,226 | 0.97 / 1.19 | 0.55 / 1.45     |
| 270x270         | 25,579 | 0.95 / 1.11 | 0.65 / 1.38     |

From 10 MB on, repeated runs scatter by 20-30%. In a second set of five interleaved
rounds the nine-column solve with prefetch took 0.86-0.94 above 16 MB and
0.96-1.00 below. L1 or L2 as the target, 16 KB per front, or one front ahead
instead of three made no consistent difference.

## Tiny fronts

Without prefetch, matrices made of fronts of a few entries were still 11-20%
slower (MUONSINE_0027, CHWIRUT1_0000). Removing one piece at a time showed the
new forward kernel to be the cause. A plain loop over columns inlined into the
sweep did not fix it. A plain loop over rows, which keeps the running value in a
register, did (0.96-0.98), for fronts of less than 32 entries of L.

## Consequence

- Forward sweep: four columns at a time with vectors, each entry taking the same
  operations in the same order; row by row on tiny fronts.
- Backward sweep: ordered sums as before; write back only the eliminated rows.
- Prefetch the fronts ahead in every solve core if L has at least 16 MB.
- No arithmetic changes, so no solution bit does.

Not pursued: vectorized sums in the backward sweep. They would help factors with
large fronts that fit in cache, at the price of different solution bits.
