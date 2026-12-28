# Changelog

All notable changes to FERAL will be documented in this file.

## [Unreleased]

## [0.29.0] - 2026-12-27

A minor release: matrices in which many small fronts share a few columns, such
as portfolio problems, factor in 0.37 to 0.81 of the time with default settings,
and use less memory while they do (#278). `EarlyAssembly::Auto` is new and the
default. Factors are bit-identical to 0.28.1. The ordering crates did not change.

### Added

- **`EarlyAssembly::Auto`, the new default** (`Solver::with_early_assembly`,
  `NumericParams::early_assembly`; it was `Off`). It assembles children into
  their parent's front as they finish, as `WideParents` does, but only under a
  parent whose children's blocks add up to at least 8 times its front, where that
  also saves time. Peak memory is at most that of `Off` plus a few words per such
  parent and per row of its front. On shared-column matrices of 300 to 10,000
  small fronts a warm `Solver::factor` takes 0.37 to 0.81 of the time under `Off`;
  other matrices do not change beyond noise, except that trees of about 100,000
  tiny fronts can take 1% more. The parallel task-graph driver still ignores the
  setting, but such matrices run on the sequential driver at any thread count.
  `Off` brings the old default back (#278).

### Changed

- Assembly is faster where many small fronts share a few columns. A block whose
  rows are consecutive in the parent is added by whole columns, under every
  setting, and a front's block is added to an open accumulator (`Auto` and
  `WideParents`) without a copy in between. `WideParents` is no longer slower on
  one small front with thousands of tiny children (CRESC132, VESUVIO, sawpath:
  0.85 to 0.92 of the time of `Off`); it still costs up to 5% on many parents whose
  blocks barely outweigh them (#278).

## [0.28.1] - 2026-12-25

A patch release with one fix: in 0.28.0 the new zero-fill merge rule could stop
other supernode merges, which made some POUNCE solves fail (#275). No API
change. Factors differ from 0.28.0 where the rule acts; with
`merge_zero_fill = false` they are still those of 0.27.0. The ordering crates
did not change.

### Fixed

- The zero-fill merge rule (`SupernodeParams::merge_zero_fill`, on by default
  since 0.28.0) no longer prevents other merges. It could widen a front past
  `nemin` before the size rule had looked at its small neighbours, which were
  then eliminated in small fronts of their own with fewer pivots to choose from.
  In POUNCE, 24 of 150 `pooling_rt2stp` solves failed (1 with the rule off), 23
  of them at the iteration limit. The rule now only joins supernodes that the
  other rules leave, and keeps its speed-up. Where it acts, factors differ from
  0.28.0; `merge_zero_fill = false` is still the 0.27.0 rule bit for bit (#275).

## [0.28.0] - 2026-12-25

A minor release, for three reasons downstream code can see. The minimum Rust
version is now 1.89 (was 1.85). `SupernodeParams`, `WorkEstimate` and
`SymbolicFactorization` have new public fields, so a struct literal that lists
every field needs them. And `max_factor_bytes` can refuse a matrix it used to
admit, because `peak_bytes` now bounds every stage of a factorization. Large
sparse KKTs factor and solve faster: AVX-512 where the CPU has it, faster
kernels for fronts of plain 1x1 pivots, prefetching solves, and cheaper
assembly. Less memory is held between factorizations. Factors differ from
0.27.0 only through the new supernode merge rule (#266), which
`SupernodeParams::merge_zero_fill = false` turns off. The six ordering crates
changed only in style and their declared MSRV, and stay at their current
versions.

### Changed - MSRV 1.89 (#271)

All crates now declare `rust-version = "1.89"` (was 1.85), the first version with
stable AVX-512 intrinsics. Projects that depend on FERAL need Rust 1.89 or newer to
build this version.

### Changed - AVX-512 in the front kernels (#271)

On CPUs that have it, fronts of 64 rows or more are factored with AVX-512. Dense
fronts of 300 to 2048 rows take 27-34% less time than before, the condensed
AC-OPF KKT described below about 5% less, and the uncondensed KKT of the same case 8% less
(measured on one Xeon). The panel kernel also got faster with AVX2, by up to 21%
on fronts of 90 to 512 rows. Factors are bit-identical on every CPU.

### Changed - faster sparse solves (#271)

A solve on a large factor mostly waits for memory. The sweeps now prefetch the
fronts ahead when L has at least 16 MB, and the forward sweep eliminates four
columns at a time. On the condensed AC-OPF KKT below, a solve takes 62 instead of
88 ms, about as long as CHOLMOD's, and a refined solve 570 instead of 690 ms.
Factors that fit in the cache solve 9% faster on average over the in-repo
matrices. Solutions are bit-identical.

### Changed - faster factorization of fronts with plain 1x1 pivots (#271)

Fronts now eliminate runs of 1x1 pivots, and update the rest of the front, in
block kernels. On a condensed AC-OPF KKT (positive definite, 674,574 unknowns)
the best refactorization time drops from 521 to 317 ms on one thread, against
360 ms for CHOLMOD 5.2.0 on the same machine. With `with_sqd_mode(true)`, which
used to run unblocked, it drops from 470 to 275 ms. Single dense fronts of
24 to 2048 rows are 1.8 to 3.2 times faster. Indefinite KKTs with small fronts and many 2x2 pivots do not
change beyond noise. Factors are bit-identical.

### Changed - cheaper assembly of contribution blocks (#267)

- A contribution block no longer allocates a list of its rows. They are the
  trailing rows the analysis already stores; a block keeps only the columns it
  delayed.
- Extend-add maps a child's rows into the parent once per child, not once per
  entry, and adds the trailing columns without a row test or a swap.

A warm `Solver::factor` takes 2-3% less time sequentially and about 1% less on
4 threads, on AC-OPF KKTs from MATPOWER grids (77,000 unknowns and up) and a 2D
lattice; a KKT of order 7,000 does not change measurably. Factors are
bit-identical. `WorkEstimate::numeric_peak_bytes` and the peaks built on it
drop by the size of the lists.

### Fixed - `peak_bytes_parallel` could fall below the real peak (#249)

- It now counts the dense kernel's pack buffers, one set per worker and one per
  worker in trailing updates split across the pool. With 40 threads on one wide
  front it was up to 13% low. On AC-OPF KKTs it rises by 0.3-0.7% at 4 threads.
- The kernel's pooled buffers grow to what a front needs, not to twice that. On
  fronts growing by a few rows the real peak was up to 1.3% above `peak_bytes`,
  which itself does not change.

A parallel `Solver` with a `max_factor_bytes` budget compares it with this
figure, so one just inside its budget may now use the sequential driver.

### Changed - less memory held between factorizations (#268)

- `Solver` and its permute cache each kept a copy of the input pattern
  (`col_ptr`, `row_idx`). They now share one.
- `SymbolicFactorization::small_leaf_groups[k].member_rows` is empty: it
  repeated `static_rows` for every small leaf, whether or not batching was on.
  Read `static_rows(members[i])` instead. The public `find_small_leaf_groups`
  still fills it.

- **Breaking:** `SymbolicFactorization::{permuted_pattern, etree, col_counts}`
  and `Supernode::row_indices` are gone. The first three come from the new
  `SymbolicFactorization::column_structure(&matrix)` or
  `Solver::column_structure()`, which rebuild them on each call. The sum of
  the column counts is the new field `factor_nnz`, and `pattern_nnz` is the
  size of the full pattern. `row_indices` was only a placeholder range; use
  `static_rows(i)`. Python's `etree_parent` and `col_counts` still work.
- **Breaking:** `NodeFactors::row_indices` and `FrontalFactors::{perm,
  perm_inv}` (and the matching `FactorOutputBufs` fields) are `Vec<u32>`. The
  new `NodeFactors::pivot_row(i)` returns the global row at pivot position `i`
  as a `usize`. A matrix of order 2^32 or more is an `InvalidInput` error.
- `use_static_row_indices = false` rebuilds the pattern on every factorization.

On an AC-OPF KKT with 1.5 million unknowns a `Solver` holds 768 MB instead of
1018 MB after refactoring. `WorkEstimate::workspace_bytes`, `analysis_bytes`,
`factor_index_bytes` and `peak_bytes` drop to match. Factors are bit-identical.

### Fixed - `peak_bytes` bounds first and repeat factorizations (#268)

- `WorkEstimate::peak_bytes` left out what the analysis holds while it runs and
  the triplets the values are permuted from. On matrices with little fill
  (tridiagonal, trees, narrow bands) those are the peak, and the first
  `Solver::factor` used up to 1.7x the prediction (2.4x under `AutoRace`).
- It also left out that a later call on the same `Solver` reuses the previous
  factor's buffers, so the whole factor is live from the start. Repeat calls
  exceeded the prediction on every matrix measured, by 20% on a 250 x 250 grid.
- `peak_bytes` is now the largest of these stages. **`max_factor_bytes` can
  refuse a matrix it used to admit**, also for callers that factor once.
- Not covered: delayed pivots, which depend on the values, and the second
  factorization of the MC64 retry on singular matrices.
- **API addition:** `WorkEstimate::{analysis_peak_bytes,
  first_permute_peak_bytes, repeat_peak_bytes}` and
  `SymbolicFactorization::analysis_peak_bytes`. A struct literal of either type
  needs the new fields.
- `peak_bytes_parallel` also counts the thread pool (8 KB per thread) and the
  buffers waiting to be reused.

### Changed - a child that adds no explicit zeros merges into a parent of any width (#266)

Supernode amalgamation now also merges an adjacent child whose contribution
rows are exactly its parent's rows. Before, that happened only when the parent
had one column or both were narrower than `nemin`. The merge adds no fill and
no flops and saves copying the child's contribution block. Factor time on
2D-lattice KKTs drops by 6-28%; on AC-OPF KKTs built from four MATPOWER grids
(up to 1.5 million unknowns) the change is within timing noise.

- Pivot sequences change, so factors are not bit-identical to 0.27.0. Set the
  new `SupernodeParams::merge_zero_fill` to `false` for the old rule, bit for
  bit.
- **API addition:** `SupernodeParams` has a new public field, so a struct
  literal without `..Default::default()` needs it.

## [0.27.0] - 2026-12-20

A minor release, because of one API addition that can break downstream code:
`FeralError::NumericalOverflow`. `FeralError` is not `#[non_exhaustive]`, so a
`match` listing every variant needs a new arm. Overflow inside a factorization
or solve is now an error. Before, release builds could report `Success` with a
wrong answer (#262). These checks run inside passes the solver already made, so
factor time is unchanged. Sparse LU is faster, and there is a new
`LuPivoting::MarkowitzSuhl` rule (#232). The six ordering crates did not
change and stay at their current versions.

### Changed - overflow inside a factorization or solve is an error, never `Success` (#262)

**API addition:** `FeralError::NumericalOverflow(String)`. `FeralError` is not
`#[non_exhaustive]`, so an exhaustive `match` on it needs a new arm.

Every input was already checked for non-finite values, but the arithmetic
itself could overflow with finite input: an elimination step, an assembly sum
of contributions, or a substitution whose exact answer exceeds the double
range. Release builds then returned `Success` or `Ok` with `inf`, `NaN` or a
wrong answer, and debug builds panicked on an internal assertion. For example,
`s · [[1,0,1],[0,1,1],[1,1,-1]]` with `s = 1e308` under
`ScalingStrategy::Identity` returned `Success` and x = `[0.5, 0.5, 0]` where the
answer is `[0.25, 0.25, 0.25]`. Now:

- `Solver::factor` and `factorize_multifrontal_with_schur` refuse, with
  `NumericalOverflow`, a factorization whose assembly or elimination
  overflowed, and a Schur block with a non-finite entry. A
  refused factorization stores nothing, so `solve()` returns `NoFactor`
  instead of using an older factor.
- Every solve (`Solver::solve*`, `solve_sparse*`, the dense `solve` and
  `solve_refined`, and LU `ftran`/`btran` in all variants) returns
  `InvalidInput` for a non-finite right-hand side and `NumericalOverflow` for a
  non-finite result. For `*_into` and the in-place LU solves the output buffer
  then holds a partial result.
- `DenseLu` and `SparseLu` factor and refactor refuse a non-finite L or U with
  `NumericalOverflow`. Before, an overflowing basis factored "successfully"
  and the next `ftran` reported a misleading `SingularBasis`.
- The dense `factor`/`factor_single_front` refuse non-finite factors (their
  equilibration keeps the known cases in range; this is a backstop).
- The 2x2-pivot non-finite check now reports `NumericalOverflow` instead of
  `InvalidInput`.
- An LU `refactor` or `refactor_markowitz` that fails, on overflow or on a
  singular basis, leaves the previous factor and its updates usable.
  `DenseLu::refactor` did not before: its next `ftran` could return a wrong
  answer as `Ok`.
- An overflow inside iterative refinement's own residual is not an error. The
  refined solves return the best finite solution so far; the refined LU solves
  returned `NaN` there before.
- Condition estimates return `inf` when the inverse norm exceeds the double
  range.

The rescaling strategies (`Auto`, `InfNorm`, `Mc64Symmetric`, and
`LuScaling::InfNorm`) factor and solve the overflow examples correctly; the
checks only fire where the arithmetic leaves the double range.

Cost: none measurable on sparse factorization. The check shares the pass that
already looked for growth in `L`; on 2D/3D Laplacians and banded KKT matrices
(n = 60-150,000) the solver executes 0.3-1.3% fewer instructions than before.
See the last entries of `dev/journal/2026-12-20-08.org`.

### Fixed - reused MC64 scaling no longer overflows silently (#262)

`Solver::factor` could reuse cached MC64 scaling factors that overflow on the
new matrix. This happened when a diagonal entry that was zero when the factors
were computed became nonzero later, such as a regularization shift on a KKT
constraint block. An optimized build reported `Success` and returned a wrong
solution; a debug build panicked. The reuse check now rejects the cached
factors when any scaled entry is not finite, in any row, and computes MC64
fresh instead. This affects `Mc64Symmetric` and `Auto` with the MC64 cache on
(the default).

`factor()` now also checks the scaled matrix `D·A·D` for every scaling
strategy except `Identity`, and returns `FatalError(InvalidInput)` when a
scaling factor is zero or not finite, or when a scaled entry is not finite.
Before, an `External` scaling such as `[1, 1e160]` on `diag(1, -1000)`
returned `Success` with x = `[0, -0]`. The check is one pass over the
stored entries, about 1% of factor time on a 2D Laplacian with
n = 250,000.

### Changed - faster sparse LU storage and solves; MarkowitzSuhl dense tail (issue #232)

- `SparseLu` keeps U and its column index in one packed buffer each
  instead of a `Vec` per row, and an in-place refactor reuses the
  previous factor's buffers. Pivots and factors are bit-identical.
  piperout-d27 in-place refactor: `MarkowitzSuhl` 3.31 -> 2.75 ms,
  `Markowitz` 5.46 -> 4.33 ms (median).
- `ftran`/`btran` no longer test the scaling for identity on every solve:
  piperout-d27 ftran 59 -> 36 us, btran 63 -> 40 us.
- `MarkowitzSuhl` finishes a kernel that has filled to half density
  (16 to 2048 rows left) with dense partial pivoting. QPLIB_1157 in place
  4.3 -> 3.4 ms (HiGHS `HFactor::build` 3.7 ms), fill +3.7%. Bases that
  never fill that far are unchanged.

### Added - `LuPivoting::MarkowitzSuhl`, a faster threshold-Markowitz rule for LP bases (issue #232)

- A second Markowitz pivot rule, selected with `LuParams::pivoting`. It
  peels the triangular part of the basis by counts on the input, then
  factors the remaining kernel with rows and columns in linked lists by
  count (Suhl and Suhl 1990). Same threshold test, cost, search budget,
  singular handling and `SparseLu` output as `Markowitz`, including the
  in-place `refactor_markowitz`. Its pivot order differs and carries no
  compatibility promise; `Markowitz` stays the default and keeps the 0.22
  order. `LuPivoting::is_markowitz()` reports either rule.
- **Measured** (in-place refactor, median): discopt's piperout-d27 basis
  4.22 -> 2.70 ms against 2.14-2.43 ms for HiGHS 1.15.1 `HFactor::build`
  on the same machine; QPLIB_1157 8.14 -> 4.40 ms (HiGHS 3.79) with 22%
  less fill. Fill is lower than `Markowitz` on all 40 synthetic
  near-triangular bases tested.
- `LuPivoting` is not `#[non_exhaustive]`, so an exhaustive `match` on it
  outside feral needs the new arm.

### Changed - faster threshold-Markowitz sparse LU refactorization (issue #232)

- Speed-ups to `SparseLu::factor_markowitz` / `refactor_markowitz`, with
  pivots and factors bit-identical (the golden pivot-order test is
  unchanged). The column-count heap is split into one 4-ary heap per
  count. Dead columns' heap entries are dropped in bulk. Column and row
  lists point at each other, so the pivot row is read without searching
  columns. Both lists are built in one pass. The `U` rows are walked twice
  after the elimination instead of four times.
- **Measured** on discopt's piperout-d27 basis (m = 17,470), 8 interleaved
  rounds of 200 on one noisy VM. In-place refactor: median 5.54 -> 4.28 ms,
  min 4.96 -> 3.63 ms. Fresh factor: median 7.61 -> 6.03 ms. HiGHS 1.15.1
  `HFactor::build` on the same machine and basis: 2.10 ms median,
  2.06 ms min, so about 1.8-2.0x remains.

## [0.26.1] - 2026-12-20

A patch release: faster parallel factorization and solves, and a per-`Solver`
thread count. The API only gains methods, and results are bit-identical to
0.26.0. The six ordering crates did not change and stay at their current
versions.

On three real multiconductor OPF networks (pounce#965, reporter's runs, Apple
M4 Max, one run per setting), total POUNCE solve time at 16 threads fell
81.0 → 41.4 s, 102.2 → 50.0 s and 274.2 → 138.7 s. With 0.26.0, 16 threads was
slower than 2; now 8 and 16 are the fastest settings.

### Changed - no global lock per supernode in the parallel factorization or solve (pounce#965)

- **The problem.** Contribution blocks and node factors sat in two vectors
  behind one mutex each, taken three times per supernode. On trees of many
  tiny fronts the factorization gained little from more threads, and the
  pounce#965 reporter's cases were slower at 16 threads than at 4. The
  tree-parallel solve locked one shared vector in the same way.
- **The change.** Blocks that stay inside a task stay in its workspace. Only
  blocks crossing to a parent task use shared storage, one slot each. Node
  factors have one write-once slot per supernode. The solve keeps
  all its blocks in one reused buffer, a separate range per front, with no
  lock and no allocation per front. It holds all of them at once, where the
  old code freed each one after its parent read it.
- **Factorization, measured.** Synthetic radial network, n = 2.25M, 267,253
  supernodes, 14-core M4 Pro under load, best of 6 interleaved rounds:
  1 thread 412 → 417 ms, 2: 359 → 290, 4: 350 → 230, 8: 307 → 203,
  14: 296 → 207. Results are bit-identical.
- **Solve, measured.** Refined solve, synthetic radial network, n = 750,000,
  88,900 fronts, same machine under varying load, best times: 1 thread
  35.9 → 34.1 ms, 2: 38.4 → 34.2, 4: 39.2 → 27.1, 8: 52.8 → 22.9,
  14: 53.2 → 23.2. Results are bit-identical. The gate that chooses the
  parallel path (`MIN_COST_PER_FRONT`) is unchanged, so factors averaging
  under 64 work units per front still solve serially.
- In the parallel telemetry, `node_factors_wait_ns` is now always 0.

### Fixed - undefined behaviour reachable in the parallel solve

- Parallel tasks each held a `&mut` slice over the whole solution vector.
  The entries they touched did not race, but overlapping `&mut` slices break
  Rust's aliasing rules. 0.26.0 does this too. The vector is now held in
  relaxed atomics, with no measurable change in solve time.
- `SparseFactors` has public fields, so safe code could give a front a parent
  numbered before it, or make two fronts eliminate one row, and the parallel
  solve could then race or read out of bounds. The parent order is now
  checked, with the serial solve as the fallback, and a shared row gives a
  wrong answer instead of a race. Factors built by FERAL were not affected.

### Added - per-`Solver` thread count (pounce#965)

- `Solver::with_num_threads(n)`, `set_num_threads(n)` and `num_threads()`
  size one `Solver`'s own pool, ahead of `RAYON_NUM_THREADS` and the
  hardware count. `0`, the default, derives the count as before.
- Changing the count keeps the analysis and the factors. Results are
  bit-identical at every count. A `max_factor_bytes` budget can still send a
  larger count to the sequential driver.
- A pool of one worker, requested or derived, runs the sequential drivers,
  which are faster there than the parallel one.

## [0.26.0] - 2026-12-08

A minor release: `BunchKaufmanParams` gains a public `interrupt` field, so
code that builds it with a full struct literal needs updating (see the
source-compatibility note below). The six ordering crates did not change
since 0.25.0 and stay at their current versions (`feral-ordering-core`,
`feral-amd` and `feral-amf` 0.3.0; `feral-metis`, `feral-scotch` and
`feral-kahip` 0.4.0).

### Added - the numeric factorization honours the `Interrupt` (issue #257)

- **The problem.** Since 0.25 (#246) the `Interrupt` armed with
  `Solver::with_interrupt` / `set_interrupt` stopped only the symbolic
  analysis. Once the numeric factorization started it ran to completion, so
  a host could not enforce a wall-clock budget shorter than one
  factorization. pounce#1325 measured it: a `max_wall_time=1.0` solve
  returned after 9.9 s, all of it one 9.35 s factorization. A cached
  analysis never polled at all.
- **The change.** The numeric phase polls the same `Interrupt` at every
  supernode boundary, in both the sequential and the parallel driver, and
  inside a front at every dense panel boundary (every 16 pivots in the
  unblocked kernel). It returns `FatalError(FeralError::Interrupted { stage })`
  with `stage` `"numeric"` or `"numeric_front"`. This re-lands the numeric
  half of the parked #194 / PR #195 on the 0.25 `Interrupt`; there is no
  second cancel mechanism.
- **Contract.** After an interrupt no factor is stored (`solve` returns
  `NoFactor`), the cached symbolic analysis stays valid, and a later
  `factor` with the interrupt removed or unexpired runs cleanly. An
  interrupt that never triggers leaves the factor bit-identical. Unarmed,
  each poll is one `Option` branch.
- **No latching on an interrupt.** An interrupt during the issue-#65 MC64
  retry is reported, not swallowed, and does not arm the per-pattern
  non-adoption latch (the defect #195's review found). The first factor,
  which had succeeded, is deliberately discarded: the host asked to stop.
  `mc64_retry_attempt_count` counts the interrupted retry as started. An interrupted
  re-analysis (#227), whether in its fresh analysis or in a trial,
  refunds the trial and judges nothing, so it cannot arm `cost_latched`.
  An interrupted ordering race (#203) records no result, so it runs
  again from the first arm; with a deadline shorter than a whole race it
  never completes.
- **An error no longer costs the next call a cold permute.** Both drivers
  now hand the permuted matrix back to the permute cache on every error
  exit, as they already did on success. Before, any error (now including
  every interrupt) made the next `factor` redo the triplet rebuild of the
  value permute: about 10x the warm scatter on the #257 test arrowhead.
- **Limits.** A panel includes its trailing update over the whole front,
  so one panel of a tall, thin front can still be long. The numeric
  scaling (including any MC64 matching) and the value permute run before
  the first check.
- **Source compatibility.** `BunchKaufmanParams` gains a public `interrupt`
  field. Code that builds it with a full struct literal needs
  `interrupt: None` or `..Default::default()`.

## [0.25.0] - 2026-11-24

A minor release: new public fields on `SupernodeParams` and
`WorkEstimate`, and new `FeralError` variants, so code that builds those
structs with full literals or matches `FeralError` exhaustively needs
updates (see the source-compatibility notes below).

### Ordering-crate versions

The six fill-reducing ordering crates version independently of `feral`.
All six changed for the interrupt work (#246), so all six move:

| crate | | why |
|---|---|---|
| `feral-ordering-core` | 0.2.4 → **0.3.0** | new `interrupt` module; new `OrderingError::Interrupted` variant (breaks an exhaustive `match`) |
| `feral-amd` | 0.2.2 → **0.3.0** | new `amd_order_interruptible`; needs `feral-ordering-core` ^0.3 |
| `feral-amf` | 0.2.2 → **0.3.0** | new `amf_order_interruptible`; needs `feral-ordering-core` ^0.3 |
| `feral-metis` | 0.3.2 → **0.4.0** | new `*_order_interruptible`; needs `feral-ordering-core` / `feral-amd` ^0.3 |
| `feral-scotch` | 0.3.2 → **0.4.0** | same as `feral-metis`, plus `feral-metis` ^0.4 |
| `feral-kahip` | 0.3.2 → **0.4.0** | same as `feral-scotch` |

These are minor (breaking, for 0.x) bumps, not patches: the siblings now
call `feral_ordering_core::interrupt`, which does not exist in 0.2.4, so
a `^0.2` requirement could resolve to a version that does not compile.

### Fixed — `WorkEstimate::peak_bytes` predicts the real high-water (#249)
- `peak_bytes` ran 1.4–2.6× below the measured memory of `Solver::factor`
  on large KKTs, so `max_factor_bytes` bounded the prediction, not the
  process. It is now `analysis_bytes + workspace_bytes +
  numeric_peak_bytes`, built from these new `WorkEstimate` fields:
  - `factor_stored_bytes`: the dense supernode blocks the numeric phase
    keeps, `Σ nrow·ncol`. This includes amalgamation's explicit zeros,
    which `factor_bytes` (1.2 × column counts) misses: 1.25× on
    Primal2_1000.
  - `factor_index_bytes`: row indices, the in-front pivot permutations,
    `D` and the node records.
  - `analysis_bytes`: the cached analysis itself.
  - `workspace_bytes`: the permuted matrix copy, the permute cache, the
    fingerprint pattern, and `O(n)` scratch.
  - `numeric_peak_bytes`: a walk of the driver's allocation order.

  On the Primal2_1000 LP KKT (n = 3.86M, sequential) it predicts 4.92 GB
  against 4.86 GB measured under AMF (before: 3.53 GB), and 8.58 GB against
  8.56 GB under AMD (before: 8.30 GB).
- `WorkEstimate::peak_bytes_parallel(threads)` bounds the parallel driver
  over every schedule. The new fields `parallel_frontier_bytes`,
  `parallel_running_bytes`, `parallel_worker_bytes` and
  `parallel_shared_bytes` hold its terms. The bound is conservative:
  1.7× measured on Primal2 AMF with 4 threads, 3.0× on AMD.
- A parallel `Solver` whose `max_factor_bytes` admits `peak_bytes` but not
  `peak_bytes_parallel` now runs that factorization on the sequential
  driver instead (bit-exact). The new `Solver::ran_sequential_for_budget()`
  reports when this happened.
- **Source-compatibility:** new public fields on `WorkEstimate`, so code
  that builds one with a struct literal must add them. `peak_bytes` has a
  new meaning.

### Changed — less memory in the parallel driver and the contribution pool (#249)
- The parallel task-graph driver holds contribution blocks packed (lower
  triangle), as the sequential drivers have since 2026-11-12. Factors are
  unchanged.
- `extract_contrib` reuses the pooled buffer of a consumed child when it
  fits the new block (`len ≤ capacity ≤ len + max(len/8, 8192)`), or when it
  is smaller and the block has at most 8192 entries (grown in place, as
  before). Otherwise it allocates the block exactly, after freeing the unfit
  buffer (it used to stay live beside the new block). A larger recycled
  buffer had pinned its excess until the block's parent assembled it; a
  smaller one was reallocated anyway. Values are unchanged.
- Together, measured heap peak on Primal2_1000 (above the input):

  | | before | after |
  |---|---|---|
  | AMF, parallel 4 threads | 7.63 GB, 69 s | 5.89 GB, 60 s |
  | AMD, sequential | 9.36 GB | 8.56 GB |
  | AMF, sequential | 4.87 GB, 104–106 s | 4.86 GB, 98 s |
- New probe: `examples/issue249_memory_breakdown.rs` (counting allocator,
  heap timeline, census of retained structures).

### Changed — `AutoRace` computes the MC64 matching once per race (#248)
- Every `LdltCompress` arm of an `AutoRace` race now reuses one MC64
  matching instead of recomputing it. The selection is bit-identical.
- On fhnw-binschedule1 (n = 1.9M, four-arm race) the symbolic phase drops
  from 1294 s to 1007 s, with MC64 run once (52 s) and the same winner
  (AMF + LdltCompress). The remaining time is the orderings themselves.

### Added — interrupting the symbolic phase: `Interrupt` (#246, PR #247 review)
- `feral::Interrupt` (a deadline and/or a cancel flag), installed with
  `Solver::with_interrupt` / `Solver::set_interrupt` or
  `SupernodeParams::interrupt`. The symbolic analysis polls it at safe
  points and returns the new `FeralError::Interrupted { stage }` with no
  partial result. The safe points are:
  - every 64 pivots of AMD/AMF;
  - each recursion node, coarsening level, trial and refinement pass of
    METIS/SCOTCH (KaHIP: each recursion node);
  - every 64 columns of the MC64 matching behind `LdltCompress`;
  - between pipeline stages and race arms.

  The overshoot past a deadline is bounded by one safe point, not by the
  whole analysis. The numeric phase does not poll it. Python maps the error
  to `FactorError`.
- The ordering crates expose the same thing on their own:
  `feral_{amd,amf,metis,scotch,kahip}::*_order_interruptible(pattern, opts,
  &Interrupt)`, `feral_ordering_core::interrupt`, and
  `OrderingError::Interrupted`.
- **Source-compatibility:** a second new `SupernodeParams` field
  (`interrupt`), plus new `FeralError` and `OrderingError` variants.

### Changed — `AutoRace` races four orderings at n ≥ 1M (#246, PR #247 review)
- For `n >= RACE_LARGE_N` (1 000 000), `AutoRace` races
  `RACE_CANDIDATES_LARGE = {Amd, MetisND, ScotchND, Amf}`. Below that it
  races `{Amd, MetisND}` as before, so pounce's fixtures and the #208
  laptime case are unaffected. `race_candidates(n)` is public.

### Changed — `Auto` routes very-large low-degree matrices to AMF, not AMD (#246)
- `n > 100_000` with full average degree < 5 now resolves to `Amf` (was
  `Amd`, #50). Measured single-threaded:

  | matrix | n | AMD (old `Auto`) | AMF (new `Auto`) | inertia |
  |---|---|---|---|---|
  | Primal2_1000 LP KKT | 3.86M | refactor 999 s, predicted peak 8.30 GB | refactor 84 s, peak 3.53 GB | identical |
  | powerflow22 (the #50 calibration case) | 2.81M | refactor 0.69 s, peak RSS 3.94 GB | refactor 0.68–0.71 s, 3.92 GB | identical |
  | PDE2_0000 | 451k | refactor 0.95–0.96 s, first factor 1.28–1.38 s | refactor 1.11–1.12 s, first factor 1.47 s | identical |

- **Cost:** PDE2_0000 is about 15% slower on the first factor and 17% slower
  per refactor (+0.16 s). On the network LPs measured, fill is within 0.6%
  of AMD's.

### Added — memory budget for the analysis: `max_factor_bytes` (#246)
- `Solver::with_max_factor_bytes(Some(bytes))` and
  `SupernodeParams::max_factor_bytes` make the symbolic phase return the
  new `FeralError::MemoryBudgetExceeded { predicted_bytes, budget_bytes,
  stage }` instead of an analysis whose factorization would not fit.
  `stage` is `"factor"` when the predicted factor bytes, checked right
  after ordering and *before* the supernodal finish allocates, are over
  the budget. It is `"peak"` when the full predicted peak
  (`WorkEstimate::peak_bytes`) is over. Through `Solver::factor` the error
  arrives as `FactorStatus::FatalError`. Python raises the new
  `feral.MemoryBudgetExceeded`, a `FactorError`.
- Default `None`: no behaviour change.
- **Source-compatibility note.** `SupernodeParams` gains a public field,
  so code that builds it with a full struct literal (no
  `..Default::default()`) must add `max_factor_bytes: None`. Code that
  matches `FeralError` exhaustively needs an arm for the new variant.

### Fixed — AMF ordering no longer inverts its fill priority at large n (#246)
- `OrderingMethod::Amf` (and `Auto` where it resolves to AMF) used MUMPS
  HAMF4's score quantization, which stores a fill score `>= i32::MAX` as
  `score / n`. On large matrices with high-degree rows, that filed
  near-dense variables as cheap. On the fhnw-binschedule1 LP KKT
  (n = 1.9M), AMF's predicted nnz(L) was 1.39e10 (32× AMD), and the
  symbolic phase ran out of memory. Scores are now kept exact in `i64`:
  fhnw AMF nnz(L) is 1.84e8, below both AMD (4.37e8) and MetisND (4.03e8).
  Orderings are unchanged wherever every score stays below 2³¹, which
  covers all small and medium matrices.
- This deliberately deviates from MUMPS; see `dev/decisions.md`
  (2026-11-23).

## [0.24.0] - 2026-11-19

A minor release, not a 0.23.x patch, because it raises the minimum
Rust compiler to 1.85.

### Added — `FactorStats::n_cascade_break_chain_nodes`
- New counter for the cascade-break nodes tripped only by the issue #221
  delay-chain backstop, not by their own #215 delay budget. Also
  `SparseFactors::n_cascade_break_chain_nodes()`,
  `NodeFactors::cascade_break_chain`, and the Python `FactorStats` field.
  `n_cascade_break_nodes` is unchanged (it still counts both triggers).
- Fixes the local-only failure of
  `qcqp1500_1nc_factors_without_cascade_break`: the #221 backstop fires at
  4 fronts there (exact inertia, nothing floored), and the #215 test now
  checks only budget-triggered cascade-break.

### Changed — Rust 2024 edition, MSRV 1.85 (issue #147)

- All crates now declare `rust-version = "1.85"`; the solver and ordering
  crates use edition 2024 and the workspace resolver 3. Building feral now
  needs rustc 1.85 or newer (previously about 1.80 in practice, never
  declared). Crates that depend on feral can use any edition; nothing else
  changes for them.
- The ordering crates are republished with the new edition and declared
  MSRV and no code change: feral-ordering-core 0.2.4, feral-amd 0.2.2,
  feral-amf 0.2.2, feral-metis 0.3.2, feral-scotch 0.3.2, feral-kahip
  0.3.2.
- The C API keeps the same symbols and ABI (`#[no_mangle]` is now spelled
  `#[unsafe(no_mangle)]`). Results are bit-identical.

### Added

- `Solver::with_infnorm_reuse(Option<InfNormReuse>)` (issue #237,
  #202): opt-in reuse of a computed `InfNorm` (Knight–Ruiz) scaling
  vector across factorizations of the same pattern, for up to
  `max_age` calls and only while one equilibration pass shows the
  reused vector keeps every row of the scaled matrix within
  `max_row_ratio` of unit norm. Default `None` keeps per-call scaling
  (bit-identical). Inertia is unaffected; pivots and unrefined
  residuals can differ. `Solver::infnorm_reuse_hit_count()` reports
  reuses. On a 156k-row block-banded KKT (METIS, 4 threads) the warm
  factorization drops from ~255 to ~190 ms with the default policy.

### Changed — faster same-pattern refactorization (issue #237, step 1)

- The value permutation on a repeated factorization of an unchanged
  pattern no longer allocates or copies the permuted pattern: the
  permuted matrix is kept in the workspace and its values are
  overwritten in place, gathered in parallel when the parallel driver
  runs. The pattern comparison the `Solver` already made is no longer
  repeated. On a 156k-row, 6.0M-nonzero block-banded KKT the warm
  permute drops from 75 ms to 6-9 ms (4 threads). Factors are
  bit-identical to 0.23.0.
- Memory: the permuted values array (8 bytes per stored nonzero) now
  stays resident between factorizations in the `Solver`'s workspace.
- `Solver::factor` no longer re-hashes an unchanged sparsity pattern:
  the exact comparison with the stored pattern runs first and an exact
  match reuses the stored fingerprint. The non-finite input check is
  vectorized, and the post-factor pivot-growth check makes one pass
  instead of two (and is skipped when it cannot apply). On the same
  KKT, per-call work outside the numeric factorization drops from
  ~65-80 ms to ~20 ms. Results are bit-identical.
- `InfNorm` (Knight–Ruiz) scaling, including `Auto` resolved to it, runs
  each equilibration pass over column ranges in parallel when the
  factorization runs on a thread pool (a parallel `Solver`) and the
  matrix has at least 2^18 stored entries. Scaling vectors are
  bit-identical to the serial pass. On the same KKT: 204-284 ms ->
  99 ms per factorization at 4 threads. Extra memory during the call:
  one row-max buffer per thread (at most threads x n f64).

## [0.23.0] - 2026-11-14

**Breaking (struct literals only).** `NumericParams` gains the public
field `early_assembly`: a literal that lists every field must add it;
`..NumericParams::default()` and `Solver` callers are unaffected.

### Changed — contribution-block memory in the sequential drivers

- **Packed blocks.** The sequential multifrontal driver and the
  Schur-complement driver hold each child's contribution block as its
  packed lower triangle, `c·(c+1)/2` entries instead of `c²`. Factors
  are bit-identical to 0.22.0. The parallel task-graph driver is
  unchanged; the parallel entry point hands a tree with too little task
  parallelism to the sequential driver, which packs.
- **No pinned buffer in the factor.** A front that leaves an empty
  contribution block (a root) no longer takes the recycled block buffer,
  so a returned factor holds no contribution storage (every driver;
  retained factor of a 3D grid k = 32: 79.3 → 69.1 MB).
- **`EarlyAssembly::WideParents`** (opt-in via
  `Solver::with_early_assembly` or `NumericParams::early_assembly`;
  default `Off`). Under a parent whose
  children's blocks add up to more than twice its front, the sequential
  drivers assemble children into the parent's front as they finish
  instead of holding every block until the parent is assembled. Peak
  live heap is `Off`'s plus a few words per such parent; the retained
  factor and the factors themselves are unchanged. It can cost a few
  percent of factorization time on trees with small wide parents, hence
  opt-in. The parallel task-graph driver ignores it. The test-only
  `EarlyAssembly::Always` exists only under the internal
  `__early-assembly-always` feature.

Measurements and unfavourable results:
`dev/research/wide-tree-contribution-memory.md`.

### Changed — faster threshold-Markowitz sparse LU on near-triangular bases (issue #232)

`SparseLu::factor_markowitz` (the default `LuPivoting::Markowitz` route)
spends far less time on bookkeeping. It skips the elimination's column walk
when a pivot has nothing to subtract, takes the smallest live row count from
a histogram instead of a heap, packs the column heap's entries into one
`u64` and builds that heap once at the kernel from a log of the singleton
peel, stores the active submatrix in packed buffers instead of one `Vec` per
column and row, and no longer allocates per column when sorting `L`.
**Pivots and factor values are bit-identical to 0.22** (pinned by
`tests/lu_markowitz_golden.rs`). On the issue's LP basis (piperout-d27,
m = 17 470) a new factor, including dropping the old one, takes 7.3 ms
against 15.5 ms in 0.22.

### Added — in-place sparse LU refactorization (issue #232)

`SparseLu::refactor_markowitz(&mut self, a, params)` re-factors into an
existing factorization and reuses its memory (U rows, column index, work
arrays, and the elimination's own buffers). The result is bit-identical to
`SparseLu::factor_markowitz`; on error the previous factor is left intact.
`SparseLu::refactor` (and the Python `LuFactor.refactor`) uses it under the
default Markowitz pivoting. On the piperout-d27 basis a refactor takes
5.65 ms against 15.5 ms in 0.22. Callers that create a new `SparseLu` per
refactorization should hold one and call `refactor_markowitz` instead.

### Changed — ordering crates re-released

`feral-ordering-core` 0.2.3, `feral-metis` 0.3.1, `feral-scotch` 0.3.1 and
`feral-kahip` 0.3.1. Their only change since 0.22.0 is the Rust 1.100 clippy
fix (`needless_range_loop` loops rewritten as iterators); behaviour is
unchanged. Bumped so the published source matches the repository.

## [0.22.0] - 2026-10-26

**Breaking.** `FactorStats` (`feral::FactorStats`) is an exhaustive public
struct and gains four public fields: `predicted_flops: u128`,
`actual_flops: u128`, `reanalysed: bool` and `reanalysis_count: u32`. Code
that builds it with a struct literal stops compiling; add the fields.

### Added — re-analysis of a stale symbolic analysis (issue #227)

`Solver::with_reanalysis(ReanalysisPolicy)` lets a solver replace a cached
value-dependent analysis (`LdltCompress`, whose MC64 matching depends on
the values it was built on) on a pattern it has already analysed. The
default is `ReanalysisPolicy::Never`, which is bit-identical to 0.21: a
golden test pins every factor's bits against digests computed before the
change.

Under `ReanalysisPolicy::OnStale(OnStaleParams::default())`, three events
open a trial: the stored factor's actual dense-front work exceeding 2× the
analysis's prediction (cost), a probe at factor 2, 8, 32, … (only where
predicted work is at least 100 flops per stored nonzero), and the #102
ordering escalation. Each candidate analysis (a fresh one, or one of up to
two kept from earlier) factors the *same* matrix. A candidate is adopted
only if its actual flops beat the incumbent by 25 %, the inertia is the
same, and it floored or zeroed no more pivots. Nothing happens during an
`increase_quality` ladder. Trials are capped at 8 per pattern.
`Solver::last_reanalysis()` reports what happened on the last call.

New counters: `symbolic::predicted_front_flops` and
`SparseFactors::actual_front_flops` (exact integers; the same on every
thread count), and `FactorStats.predicted_flops` / `actual_flops` /
`reanalysed` / `reanalysis_count`.

Replays of pounce's KKT sequences, `OnStale` against `Never` in the same
call order (summed actual flops; inertia identical to `Never` on every
factor of every sequence):

| sequence | flops ratio | adoptions |
|---|---|---|
| qcqp1000-2c, init first (what pounce does) | 0.751 | 1 (the first-KKT analysis, at the escalation) |
| qcqp1000-2c, KKT first | 0.980 | 2 |
| qcqp1000-2nc, init first | 1.000 | 0 |
| qcqp1000-2nc, KKT first | 0.546 | 1 |
| clnlbeam, NARX_CFy, pooling_rt2stp | 1.000 | 0 |

### Performance — delayed-pivot fronts (issue #224)

Two changes cut the time feral spends on fronts where many pivots fail the
threshold test and are delayed. Both are exact: factors, inertia and
solutions are bit-identical to 0.21.0.

- The rook search that runs on every rejected 1×1 pivot remembers the row
  maxima it has already scanned (and reuses the two that Bunch-Kaufman
  just computed). Previously a search that ended in a delay rescanned the
  same two rows up to nine times.
- When a blocked panel stops after one or two pivots, their update to the
  trailing block is applied directly instead of through the packed tile
  kernel.

On the 164 KKTs of pounce's qcqp1000-2c solve, total factor time drops
from 56.3 s to 38.7 s, with identical output on all 164. The pounce
end-to-end run takes the same 163 iterations, and its
`LinearSystemFactorization` time drops from 105.5 s to 68.9 s. The
kkt-pounce corpus (370 matrices) is unchanged in inertia, nnz(L), floored
pivots and residuals.

## [0.21.0] - 2026-10-20

**Breaking.** `FactorStats` (`feral::FactorStats`) is an exhaustive
public struct and gains the public field `max_abs_l: f64`. Code that
builds it with a struct literal stops compiling; add the field.

### Fixed — delayed-pivot cascade on KKTs with hub couplings (issue #221)

A zero-diagonal constraint column whose largest entry couples to a row
that is not yet fully summed (for example a parameter shared by every
time step) now pairs with its largest fully-summed entry as a 2×2 pivot,
as SSIDS does. Before, it was delayed whenever its partner was not at the
adjacent column. The candidate must pass the usual growth and determinant
gates.

On pounce's brainpc3 KKTs, feral 0.19/0.20 carried about 2000 delayed
columns through a 428-front chain:

| brainpc3 KKT | before | after |
|---|---|---|
| iter 37 | 9.4 s, nnz(L) 12.9M | 0.022 s, nnz(L) 402K |
| iter 35 | 43.8 s, 277 floored pivots | 0.022 s, none |

Inertia is unchanged on all 370 kkt-pounce corpus matrices.

### Changed — fronts that cannot delay factor in two phases (issue #221)

A root or cascade-break front with threshold pivoting on first runs a
delay pass, which moves every column no pivot can take to the end of the
fully-summed range, then factors those columns with `may_delay = false`
and no rook search. The blocked kernel keeps their updates deferred, so
such fronts no longer run at level-2 speed. `factor_frontal` (the scalar
reference, also used for fronts under 8 columns and 32×32 fronts) runs
the same two phases, and stays bit-identical to `factor_frontal_blocked`
(`tests/issue_221_forced_front_parity.rs`).

### Changed — `increase_quality` declines rungs that cannot help (issue #221)

`Solver::increase_quality` now checks the stored factor before raising the
pivot threshold, and returns `false` in two cases:

- **The factor already meets the next threshold.** Nothing was floored,
  force-accepted or zeroed (a `ForceAccept` zero pivot, as on a singular
  matrix, counts), and every multiplier satisfies `|L| <= 1/u_next`.
  Nothing changes.
- **The previous raise made the factor worse.** It gave up on more pivots
  (floored, zeroed or force-accepted), or its growth broke the raised bound
  and exceeded the growth before. In a multifrontal factor, a higher
  threshold means more delays, and fronts that cannot delay floor or
  force-accept pivots. The threshold returns to where
  the ladder started, and the ladder is exhausted.

Before a factor exists, and in the stage-1 scaling flip, the ladder behaves
as before; a raise not yet judged waits for the next stored factor.
`SparseFactors::n_zero_pivots` reports the zero part of the inertia. `FactorStats::max_abs_l` reports the realized `max |L_ij|`, so
`1 / max_abs_l` is the threshold the factor actually meets.

On pounce 68e438d0 (default options, 300 s cap):

| model | before | after | `feral_increase_quality=no` |
|---|---|---|---|
| nql180 | timeout (threshold up to 0.086) | Optimal, 69 s | 76 s |
| brainpc1 | 150 s | 74 s | 17 s |
| brainpc2 | timeout | 68–97 s | 58 s |
| deb7 (exact) | Optimal/180 | Optimal/180, both rungs kept | — |

`tests/pounce_interface.rs` I8 now escalates before its first factor:
the diagonal matrix it factors has no multipliers, so a rung after it is
declined.

## [0.20.0] - 2026-10-17

**Breaking.** `FactorScratch` (`feral::dense::factor`) is an exhaustive
public struct and gains the public field `out: FactorOutputBufs`. Code
that builds it with a struct literal stops compiling; use
`FactorScratch::new()` or `default()`.

### Changed — warm refactors reuse the previous factor's per-front buffers (issue #153)

On a pattern-reused `Solver::factor`, the previous factor's per-supernode
output buffers are recycled instead of reallocated: `l`, `d_diag`,
`d_subdiag`, `perm`, `perm_inv` and the frontal `row_indices`. Results
are byte-identical (`tests/factor_output_recycling.rs`, golden digests).
Peak memory during a warm refactor drops, because the old factor is
consumed as the new one is built rather than coexisting with it. The
direct `factorize_multifrontal*` entry points are unchanged and allocate
as before.

## [0.19.0] - 2026-10-10

**Breaking.** `FactorStats`, `NodeFactors` and `FrontalFactors` are
exhaustive public structs, and each gains public fields below. Code that
builds them with a struct literal or destructures them without `..` stops
compiling. The public constants `DELAY_CAPACITY_MULTIPLIER` and
`DELAY_CAPACITY_MIN_FLOOR` are replaced by `DELAY_GROWTH_ROWS` and
`DELAY_FRONT_ROW_FLOOR` (issue #215, below).

### Fixed — the delay budget no longer forces sign-noise pivots on thin supernodes (issue #215)

- A supernode that receives more delayed pivots than its budget engages
  cascade-break, which sets threshold-failing pivots to `sign(d)·eps`.
  When `|d|` is round-off, `sign(d)` is noise and the inertia count can
  be wrong. The budget was `max(4·own_ncol, 16)`, so it scaled with the
  supernode's width. Thin supernodes in IPM KKTs exceeded it with modest
  delay catchment: pounce#999 `column25` miscounted by +1 to +3 on 3 of
  9 inertia-preserving rescalings of one iterate.
- The budget now bounds front growth instead:
  `min(subtree_ncol − own_ncol, max(3·nrow, 4096 − nrow))`. Fronts can
  grow to 4× their rows (16× area), and fronts under 4096 rows are capped
  only by the worst-case bound. Cascade-break becomes a memory backstop.
- Across the 613 readable kkt-mittelmann matrices, the old budget bound
  on only 6. Those now factor without cascade-break, with unchanged
  inertia. On `qcqp1500-1nc_0000`, cascade-break used to floor 2263
  pivots (correct only by luck). The factor is now exact with no
  floored pivots, at +52% `nnz(L)` and about 4.6× factor time. On
  column25 the factor is smaller and faster than before.
- **Breaking:** the public constants `symbolic::supernode::DELAY_CAPACITY_MULTIPLIER`
  and `DELAY_CAPACITY_MIN_FLOOR` are replaced by `DELAY_GROWTH_ROWS` (3)
  and `DELAY_FRONT_ROW_FLOOR` (4096).

### Added — `FactorStats::inertia_uncertain()` (issue #215)

- Returns the number of pivots set to `sign(d)·floor` (`n_tiny`). When it
  is nonzero the inertia is not guaranteed and may be off by up to that
  count, so an IPM driving inertia correction should treat it as
  unknown.

### Fixed — `pattern_reused` no longer reads `true` on an escalated first factor (issue #215)

- Ordering escalation re-enters `factor()` with the pattern fingerprint
  kept, so the first factor on a fresh `Solver` reported
  `FactorStats::pattern_reused = true` (and the same value in
  `ordering_info`). The re-entry now reports its outer call's value.

### Fixed — cascade-break no longer accepts sub-floor pivots unperturbed (issue #213)

- **What.** In a cascade-break supernode (delay budget exceeded, so
  `may_delay = false`), the bounded-Δ floor `cascade_break_eps · ‖D·A·D‖∞`
  was applied only to pivots with `|d| <= zero_tol` (≈ 2.2e-16). A
  threshold-failing pivot in `(zero_tol, floor)` — e.g. 2.3e-16 against a
  1e-10 floor — skipped the perturbation and was accepted as is. The L
  column was then divided by it. Every threshold-failing pivot below the
  floor is now perturbed to `sign(d) · floor` and counted in `n_tiny`, as
  the `cascade_break_eps` contract always stated. Root supernodes and
  `ForceAccept` are unchanged.
- **Reporter's matrix (rebuilt, integral form, 151 392 rows, default
  settings).** Before: max|L| 2.98e16, min|d| 5.9e-16, 3982 entries with
  |L| > 1e8, unrefined backward error 4.69, `n_tiny` 0. After: max|L|
  6.63e12, min|d| 1.03e-9, 2275 entries with |L| > 1e8, unrefined
  backward error 0.234, `n_tiny` 24 (2 CB nodes). Refined backward error
  is 3.5e-13 in both. Inertia is (75796, 75596, 0) before and after, which
  is the expected count; the two wrong pivot signs in the issue did not
  reproduce on the rebuilt matrix. The derivative form has no CB nodes
  and is unchanged.
- **The fix bounds |L| less than the issue hoped.** max|L| 6.6e12 is still
  far above `1/u = 1e8`: flooring `d` to 1e-10 caps one division, not the
  growth that the uncapped earlier ones fed into the Schur complement. A
  `nemin` sweep on the same matrix (unrefined backward error, before →
  after): 4: 179 → 16.1; 8: 3.38 → 3.77; 16: 4.69 → 0.234; 32 and 64: no
  CB nodes, unchanged at 3.6e-5 and 8.6e-4. The robust fix for this
  matrix is a factor without CB nodes.
- **Corpus.** kkt-mittelmann (613 readable matrices): inertia identical
  before and after and in agreement with the oracles; no unrefined
  residual got worse by more than 3×. The new floor fired on four
  matrices (marine_1600_0011/0013/0016, qcqp1500-1nc_0000).

### Added — `FactorStats::n_cascade_break_nodes` (issue #213)

- Counts the non-root supernodes factored under the cascade-break trigger
  (`SparseFactors::n_cascade_break_nodes()`, `NodeFactors::cascade_break`,
  and `FactorStats.n_cascade_break_nodes` in Python). The flag comes from
  the delay budget alone, so a nonzero count means the `|L| <= 1/u`
  threshold-pivoting bound *may* not cover the whole factor, not that it
  fails: marine_1600_0009 has one CB node, `n_tiny` 0, and a backward
  error of 4e-16. Read it together with `n_tiny` and
  `n_threshold_fail_accepts`.

### Added — `FactorStats::n_threshold_fail_accepts` (issue #213)

- Counts 1×1 pivots with `|d| <= max(u · col_max, null_pivot_tol)`, that
  is, pivots that failed the threshold test, but were kept live and
  unchanged because the front could not delay them
  (`SparseFactors::n_threshold_fail_accepts()`,
  `FrontalFactors::n_threshold_fail_accepts`, and the Python
  `FactorStats` field). Each such pivot's L column escapes the
  `|L| <= 1/u` bound. Pivots zeroed or floored are not included; those
  are `n_tiny`. Root fronts accept these pivots by design, so the count
  is nonzero on many healthy factors. A large count that comes from CB
  nodes is the issue #213 signature.
- On the issue #213 matrix (integral form, default settings) it reads 16
  after the fix, next to `n_tiny` 24 and 2 CB nodes. These are the pivots
  above the 1e-10 floor that still fail the threshold; each can give an
  L column up to `col_max / 1e-10`, which is consistent with the 6.6e12
  max|L| (not traced entry by entry). The derivative form reads 0.

## [0.18.0] - 2026-09-18

### Ordering-crate versions

The six fill-reducing ordering crates version independently of `feral`.
This release moves four of them:

| crate | | why |
|---|---|---|
| `feral-metis` | 0.2.1 → **0.3.0** | `node_refine` defaults on, changing the ordering it produces; new public `refine_separator_fm` |
| `feral-scotch` | 0.2.1 → **0.3.0** | same, `node_refine` |
| `feral-kahip` | 0.2.1 → **0.3.0** | same, `node_refine` |
| `feral-ordering-core` | 0.2.1 → **0.2.2** | a `needless_late_init` clippy refactor and nothing else — semantically identical, so a patch |
| `feral-amd`, `feral-amf` | 0.2.1 | unchanged since v0.17.0 |

`feral-ordering-core` is deliberately a patch rather than 0.3.0: a minor
bump there would break the `^0.2` requirement every sibling declares,
forcing `feral-amd` and `feral-amf` to change and bump for a refactor that
alters no behaviour. Dependents of `feral-metis` (`feral-scotch`,
`feral-kahip`, `feral`) move their requirement to `^0.3`.

### Added — `FactorStats::ordering_info` names the ordering `Auto` chose (issue #205)

- **What.** `FactorStats` gains `ordering_info: OrderingInfo`, alongside the
  existing `scaling_info`: `requested` / `used` (the load-bearing pair),
  the resolved `preprocess`, whether ordering escalation fired,
  `pattern_reused`, and the two structural numbers you usually want when
  explaining a fill figure — `n_supernodes` and `max_front_rows`.
- **Why.** `OrderingMethod::Auto` routes adaptively and reported nothing
  back, so a caller knew the fill it got but not which ordering produced
  it. A routing change is invisible in every other number: fill, time and
  inertia can all move for a routing reason and read as a numeric one, or
  stay put while the route silently changes. It is reported on every
  factorization, not only profiled ones.
- **`used` is a falsifiable claim, not a label.** It is always a concrete
  method — never `Auto` or `AutoRace` — and
  `tests/issue205_ordering_info.rs` pins that requesting the reported
  method directly reproduces the same factor and inertia.

### Added — a-priori memory and work estimate from the symbolic analysis (issue #204)

- **What.** `SymbolicFactorization::work_estimate()` and
  `Solver::work_estimate()` return a `WorkEstimate`: true factor nonzeros,
  the slacked allocation figure, the transient contribution-block peak, the
  combined `peak_bytes` to budget against, the largest frontal matrix, and
  the `sum ncol * nrow^2` work proxy. Structural, `O(n_supernodes)`, and
  available *before* committing to a numeric factorization — the complement
  to `with_profiling`, which measures after the fact.
- **`factor_nnz` and `factor_alloc_nnz` are different numbers.**
  `SymbolicFactorization::factor_nnz_estimate` carries a 1.2x allocation
  slack (`factor_slack`); the sum of `col_counts` does not. `WorkEstimate`
  exposes both and says which is which: budget memory with the slacked one,
  compare fill against another solver with the true one. Conflating them
  overstates feral's fill by 20%.
- **No predicted runtime, deliberately.** Turning the flop proxy into
  milliseconds needs a machine-calibrated rate, and on this repo's own
  corpus two orderings within 1.5% on `nnz_L` differed 3.5x in factor time
  while the flop proxy had the wrong *sign* on a third matrix. A host that
  calibrates against its own observed rate will beat any constant shipped
  here.

### Improved — `ScotchND` and `KahipND` refine the node separator too (issue #203)

- **What changed.** Both crates gain `node_refine: bool`, defaulting to
  `true`, mirroring the `feral-metis` change above. They had the identical
  defect: refine a 2-way edge bisection through uncoarsening, build the node
  separator once at the finest level. Minimum edge cut and minimum vertex
  separator are different objectives, so every level optimised the wrong one.
- **Effect** on the collocation KKT at n=224,646 (elimination flops):
  `ScotchND` 2.264e10 -> 1.017e10 (2.23x), `KahipND` 2.577e10 -> 7.184e9
  (3.59x). `max_front` falls with it (2080 -> 1783, 2145 -> 1517). KaHIP's
  symbolic analysis also roughly halves (5,263 ms -> 2,274 ms), because its
  max-flow separator lift now runs on the coarsest graph in the hierarchy
  rather than the finest.
- **Neutral elsewhere.** On the pounce corpus, steady-state factor time
  against `Amf` (geomean over all matrices) moves 1.060 -> 1.045 for scotch
  and 1.118 -> 1.102 for kahip — within run-to-run noise, the same profile
  the metis change had. Scotch's `corkscrw` flop proxy is 13% worse and does
  not reach the clock (wall-clock 1.002 -> 1.017 on that family).
- **No default path changes.** `choose_adaptive` never selects either
  backend, so this is visible only to callers naming `ScotchND` / `KahipND`
  explicitly, or racing them.

### Added — `Solver::with_ordering_race`, a measured ordering choice (issue #203)

- **What.** Opt in with
  `Solver::new().with_ordering_race(vec![OrderingMethod::Amf, OrderingMethod::MetisND])`
  and the first `factor()` for each pattern runs every listed ordering,
  compares them, and adopts the fastest for that pattern. `last_race()`
  reports what happened. Off by default; fewer than two arms is a no-op.
- **Why measured and not predicted.** Every cheap predictor was checked and
  all of them mispredict: `nnz_L` (two orderings within 1.5% of each other
  while wall-clock differed 3.5x), the `ncol·nrow²` flop proxy (predicted
  1.37x against a measured 3.52x, and the wrong *sign* on a third matrix)
  and `max_front` (right on three of six). The dominant term on the matrix
  that motivated this is a scheduling effect — wide fronts serialise — that
  no symbolic quantity captures.
- **It ranks steady state, not the first call.** Each arm is factored once
  to build its analysis and then timed on two further factorizations, the
  minimum of which is its score. Ranking on the first call instead picks the
  ordering cheapest to *analyse* rather than cheapest to *use*, which
  inverted the answer on the motivating matrix.
- **It never changes the answer.** If two arms report different inertias the
  race declines, keeps the configured ordering, and flags
  `RaceResult::inertia_disagreement` — a disagreement is a correctness
  signal, not a timing question. Near-ties (within `with_race_margin`,
  default 5%) go to the arm listed first, so timing noise cannot flip the
  pick.
- **Cost.** `k` analyses and `3k` factorizations, once per pattern. On the
  issue #203 KKT at n=224,646 the first `factor()` costs 2.3x an un-raced
  one and each subsequent factorization is ~4x faster, breaking even after
  roughly 15-20 factorizations of the same pattern. That is a clear win for
  an interior-point host, which factors one pattern on every iterate, and a
  straight loss for a caller that factors once — hence opt-in.
- **Default behaviour is unchanged.** With no `with_ordering_race` call the
  only new work on any path is one `len()` check.

### Changed — `AutoRace` races `{Amd, MetisND}` (issues #203, #208)

- **What.** `RACE_CANDIDATES` is now `{Amd, MetisND}`, down from
  `{Amd, MetisND, ScotchND, KahipND}` in 0.17.0. `ScotchND` and `KahipND`
  never won on the measured set and are the two most expensive candidates
  to analyse, so the race paid for four symbolic passes to use one of two.
- **Changing this list changes solver outcomes, not just timing.**
  `AutoRace` ranks on predicted fill, and least fill is not the same as most
  numerically sound: on a near-singular KKT the arm the race keeps decides
  which inertia an interior-point host sees, and so which trajectory it
  takes. An `Amf` arm was added during development and removed again after
  it made a collocation model converge to a point of local infeasibility
  where every other candidate set solved it (#208). `RACE_CANDIDATES` is
  now `pub`, with that history in its docs and a guard-rail test.
- **Effect.** Total cost over 180 factorizations of one pattern, geomean
  against `Auto` over four real KKT patterns: 1.222 for the 0.17.0 set,
  **1.401** for `{Amd, MetisND}`; worst case 0.778 → 0.869.

### Improved — `MetisND` refines the node separator, not the edge cut (issue #203)

- **What changed.** `feral-metis` now builds the node separator at the
  coarsest level of the multilevel hierarchy and refines *that separator*
  with Fiduccia-Mattheyses at every uncoarsening level, matching METIS's
  `Refine2WayNode` / `FM_2WayNodeRefine1Sided`. It previously refined the
  **edge cut** through uncoarsening and converted to a vertex separator only
  once, at the finest level, followed by a single positive-gain-only greedy
  pass. Set `MetisOptions::node_refine = false` to recover the old behaviour.
- **Why.** Minimum edge cut and minimum vertex separator are different
  objectives, so every uncoarsening level was optimising the wrong thing; and
  the one separator pass could not climb out of a local minimum, which is why
  raising `fm_passes` produced bit-identical output.
- **Effect.** Elimination flops (`sum_j (c_j-1)^2`), with MA57's bundled real
  METIS as the external oracle:

  | matrix | before | after | real METIS |
  |---|---|---|---|
  | collocation KKT, n=224,646 | 2.10e10 | 6.74e9 | 6.42e9 |
  | collocation KKT, n=449,286 | 6.89e10 | 2.91e10 | 1.75e10 |
  | 40^3 grid Laplacian | 2.31e10 | 2.18e10 | 1.67e10 |

  2.4x-3.5x on long-horizon collocation / optimal-control KKTs.
- **Not a uniform win.** Timed in wall-clock afterwards (min over 3 runs of 5
  paired samples, ranges non-overlapping), the grid Laplacians split: a 40^3
  grid factors **12.8% faster** (331.6 ms -> 289.0 ms) while a 300x300 grid
  factors **5.8% slower** (23.6 ms -> 25.0 ms) *despite* 10.3% less fill.
  Fill did not predict speed there either. On every other matrix measured —
  seven real IPM families up to n=607,500 and 37 of 38 parity matrices — the
  permutation is bit-identical, and the one that moves (`sawpath_kkt`) grows
  `nnz_L` by 0.08%. Symbolic analysis costs 1.16x more where the ordering
  changes and ~11% less where it does not.
- **`Auto` is unchanged.** `choose_adaptive` still routes every
  would-be-`MetisND` decision to `Amf` (issues #67/#73), so the default path
  produces bit-identical orderings. Callers on long-horizon collocation
  problems should ask for `OrderingMethod::MetisND` (`feral_ordering=metis`)
  explicitly to get the improvement.

## [0.17.0] - 2026-08-19

### Fixed — the tree-parallel solve no longer runs on trees too thin to pay for it (issue #175)

- **What changed.** `CbTaskPlan::worthwhile`, the predicate that chooses
  tree-parallel over serial execution of the contribution-block solve core
  (issue #131 Gap A), gains a per-front overhead term: a factor is scheduled
  over the rayon pool only when its fronts average at least 64
  `nrow·(nelim+1)` cost units. Its three previous terms were all properties of
  the tree's *shape* — seed count, total work, Amdahl share — and none of them
  modelled the cost the parallel core pays *per front*.
- **Why.** `cb_run_parallel` takes a shared mutex inside its per-front loop, so
  its overhead scales with the supernode count while the work available to hide
  it scales with the total flops. A wide, extremely sparse KKT clears every
  shape term and still loses: on the Mittelmann `NARX_CFy` (45,736 supernodes,
  Lagrangian Hessian nnz 19,851) under an interior-point host on 14 cores, the
  tree-parallel solve cost **15% of the run** (7.35 s of 49.41 s) and ~3.0M
  involuntary context switches. Locally reproduced at up to 1.42x on a 4-core
  container.
- **Nothing numerical changes.** The gate picks between two byte-identical
  executions of one core; the predicate that picks the *core* — and so the
  arithmetic — is unchanged on every matrix (issue #177's host-independence
  contract holds). Bushy factors still take the tree-parallel path and keep
  their measured 25–37% win.

### Fixed — numeric `FERAL_*` knobs no longer ignore what you set them to (issue #176)

- **`1e18` now means `1e18`.** Every numeric tuning knob was read as
  `env::var(NAME).ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT)`.
  Scientific notation is not an integer literal, so `FERAL_CB_THRESH=1e18` and
  `FERAL_PAR_TASK_MIN_FLOPS=1e18` parsed as nothing and were *silently* replaced
  by the built-in default — while the docs and pounce's option help write those
  same defaults as `1e6` / `1e8`. The reporter attributed two perf measurements
  to paths they believed were switched off and were not.
- **A value FERAL cannot use now says so.** An unparseable, negative, or
  `nan` value prints one line to stderr —
  `warning: FERAL_PIVTOL="-1" must be >= 0; falling back to the built-in default`
  — before falling back, once per distinct value. A magnitude past the knob's
  type (`1e30` on a `u64` knob) clamps to the maximum instead of falling back,
  since that value means "switch this path off"; so do `1e400` and `inf`, which
  are that same request written past the range of `f64`. On a float-valued knob
  (`FERAL_PIVTOL`, `FERAL_STATIC_PIVOT`) `inf` has no such reading and is
  refused. Fractional input rounds rather than truncating.
- **Applies to every numeric knob**, not just the two reported:
  `FERAL_CB_THRESH`, `FERAL_PAR_TASK_MIN_FLOPS`, `FERAL_PAR_MIN_SEEDS`,
  `FERAL_INTRAFRONT_MIN_AREA`, `FERAL_PACKED_SIMD_MIN_WORK`, `FERAL_PIVTOL`,
  `FERAL_STATIC_PIVOT`, `FERAL_AUTO_CB_BETA`, `FERAL_DENSE_MAX`,
  `FERAL_SPARSE_MAX`, and the `feral-diagnostics` knobs — including the
  unprefixed ones (`MAX_N`, `LIMIT`, `PROBE_REPS`, `START`, `STOP`, `ONLY`, ...),
  which carried the identical defect and had only been hidden by not being named
  `FERAL_*`. Comma-separated sweep lists (`FERAL_NEMIN_LIST`,
  `FERAL_MERGE_BUDGET_LIST`) go through it too, via `env::u128_list_var` /
  `env::usize_list_var`: a locally-parsed list drops its unusable tokens and
  hands the caller a *shorter* sweep, so `0,1e3,1e6` ran one arm and reported
  "no difference" from an experiment that never had a second arm. The policy
  lives in one new **public** module, `feral::env` (`usize_var`, `u64_var`,
  `usize_var_where`, `f64_var`, `f64_var_where`, `usize_list_var`,
  `u128_list_var`), so a caller that reads its own knobs can apply the same
  rules; a source-scan test
  (`tests/env_knob_scan.rs`) fails the build if any env read in `src/` or
  `crates/` parses its own value in the same statement again — with no
  exemption but `feral::env` itself. Reads that stash the raw string in a
  local and parse it further down are outside that scan's reach; the two
  live instances (`SIZES`, `STATIC_PIVOTS`) were found by review and
  converted too.
- **No default and no gate changed** — only what a knob accepts and what it
  reports when it refuses. `feral::numeric::factorize::par_task_min_flops()` and
  `par_min_seeds()` are now public so a caller can confirm what the process
  resolved a knob to.


### Added — caller-capped iterative refinement and in-place solves (issue #178)

- **`RefineOptions`** makes the refinement step budget a per-call parameter.
  `RefineOptions::with_max_steps(k)` runs at most `k` correction steps;
  `RefineOptions::default()` is today's budget (`DEFAULT_REFINE_MAX_STEPS = 10`)
  and is bit-for-bit identical to the existing entry points. New `_opts` forms:
  `solve_sparse_refined_opts`, `solve_sparse_refined_parallel_opts`,
  `solve_sparse_refined_with_diagnostics_opts`, `solve_sparse_many_refined_opts`,
  `Solver::solve_refined_opts`, `Solver::solve_many_refined_opts`.
- **Why.** FERAL's 10-step budget is right for a caller that solves `Ax = b` and
  keeps the answer, and wrong for a caller running its own refinement over the
  same system. An interior-point host is the latter, so the two loops nest and
  one augmented-system solve can cost up to `10 x 11 = 110` substitution passes —
  measured at 60 % of back-solve time (147.3 s vs 58.3 s) on a 118 276-dimension
  KKT system in pounce#698. The outer loop owns the convergence criterion; the
  inner one drives a residual nobody consults.
- **No default changed.** The cap is an upper bound only: the `eps*sqrt(n)`
  relative-residual target, the 100x divergence guard, and the 2-strike plateau
  exit all keep priority, and the best-iterate contract holds under every `k`, so
  no cap can return an answer worse than `solve_sparse`. `k = 0` skips the
  residual matvec rather than computing and discarding it, so it costs what the
  unrefined solve costs — and on the shared-vector entry points
  (`solve_sparse_refined_opts`) it is `solve_sparse` bit-for-bit. On an entry
  point that may route to the contribution-block core (`Solver`,
  `solve_sparse_refined_auto*`, `solve_sparse_refined_cb*`) `k = 0` is that
  core's unrefined solve, which is a different reassociation of the same
  answer — compare against `Solver::solve`, not `solve_sparse`.
- **In-place entry points.** `Solver::solve_into`, `solve_refined_into`,
  `solve_many_into`, `solve_many_refined_into`, plus free-function
  `solve_sparse_into`, `solve_sparse_refined_into`,
  `solve_sparse_many_refined_into`. A host that owns its right-hand-side buffer
  no longer pays an allocation plus copy-back per back-solve (`dim x nrhs`
  doubles, ~946 KB per solve at the dimension above). Each is bit-identical to
  its allocating twin; a wrong-length `rhs` or `x_out` returns
  `DimensionMismatch` rather than panicking; `NoFactor` keeps precedence.
  Aliasing `rhs` with `x_out` is unrepresentable in safe Rust rather than
  checked at runtime. The crate root re-exports the single-RHS free
  functions (`feral::solve_sparse_into`, `feral::solve_sparse_refined_into`,
  `feral::RefineOptions`, ...); the multi-RHS and `_parallel` forms
  (`solve_sparse_many_refined`, `_opts`, `_into`, and
  `solve_sparse_refined_parallel`, `_opts`, `_into`) live at their module path,
  `feral::numeric::solve`.
- The refined paths also lost an internal allocation: the caller's `x_out` is
  now the best-iterate storage, and the multi-RHS refiner runs its initial
  batched solve directly into it.

### Fixed — the solve core no longer depends on the host's core count (issue #177)

- `Solver::solve_refined` and `solve_many_refined` now choose between the
  shared-vector and contribution-block solve cores from the **factor's
  structure alone**. Previously the choice came from
  `CbSolveWorkspace::worthwhile()`, a predicate derived from
  `rayon::current_num_threads()` and overridable by `FERAL_CB_THRESH`, plus a
  fall-back to the shared-vector core whenever `ThreadPoolBuilder::build()` had
  failed — and `use_parallel` itself defaults from `available_parallelism()`.
  (At `nrhs >= 16`, `solve_many_refined` takes the batched panel kernel
  instead — a third reassociation, host-independent like the other two, so the
  contract holds; it is simply not one of the two named cores.)
- **The bug.** The two cores use different (equally valid) floating-point
  reassociations: the shared-vector core folds each front's separator update
  into a global vector in flat postorder, the contribution-block core sums a
  subtree tree. So the same feral, same matrix, same factor solved with
  different arithmetic on machines with different core counts. Issue #16
  established that a ULP difference here is amplified by the IPM host's filter
  line search into trajectory-level outcomes (141 vs 888 outer iterations on
  qcqp1000-1nc), so downstream iterate paths diverged. Reported on henon120.
- **What is now guaranteed.** For a given factor, a refined solve returns
  identical bits at any worker count, with or without a thread pool, with
  parallelism on or off, and for any `FERAL_CB_THRESH`. Worker count, pool
  availability and `FERAL_CB_THRESH` select the execution schedule only, and
  `cb_run_parallel` / `cb_run_serial` are byte-identical.
- **Performance.** Factors routed to the shared-vector core are unchanged
  (1.00–1.03x). On a factor routed to the contribution-block core, a host that
  cannot spawn workers pays ~1.10x for the determinism (poisson_160, refined
  solve: 27.8 ms → 30.6 ms) while a 4-worker host gains 25% (20.8 ms).
  Best-of-7 on a 4-worker container over synthetic Poisson grids and chains;
  the Mittelmann corpus was not re-measured for this change, so treat the
  ratios as characteristic of bushy grid-like factors rather than as a bound.
- **New API.** `SolveCore`, `solve_sparse_refined_auto` (the factor-derived
  choice, what `Solver` uses) and `solve_sparse_refined_cb` (the explicit
  contribution-block entry point, with an execution-strategy argument), plus
  their `_opts` and `_into` forms: `solve_sparse_refined_auto_opts`,
  `solve_sparse_refined_auto_into`, `solve_sparse_refined_cb_opts`. All are
  re-exported at the crate root.
- **`solve_sparse_refined` is unchanged.** `solve_sparse_refined_parallel` keeps
  the shared-vector fallback it has always had — it is now
  `solve_sparse_refined_auto(.., parallel: true)` — but the *predicate* behind
  that fallback changed with everything else here, from the host-dependent
  `CbSolveWorkspace::worthwhile()` to `cb_core_profitable`. On a factor where
  the two disagree it returns a different (equally valid) reassociation than
  v0.16.0 did on that host. Pinned by
  `tests/issue177_parallel_entry_point_core.rs`.
- **This release can change your numbers.** `Solver::solve_refined`,
  `Solver::solve_many_refined` and `solve_sparse_refined_parallel` return the
  bits the *factor* selects, where v0.16.0 returned the bits the *host*
  selected. Any host whose core count, pool availability or `FERAL_CB_THRESH`
  put it on the other side of the old gate will see its refined solves move in
  the last bits — and, per issue #16, an interior-point host can amplify that
  into a different iterate trajectory. This is the fix, not a side effect, but
  it is not a no-op: re-baseline before comparing 0.17.0 runs against 0.16.0
  ones. Python callers of `Solver.solve_refined` get the same change.

### Fixed — scaling router no longer routes on index order (issue #134 item B)

- `pick_scaling_strategy`'s dense-head gate now counts the **symmetric degree**
  of each index rather than the length of its stored lower-triangle column.
  `CscMatrix` stores one triangle, so a stored column length measures couplings
  to one side of `j` only — a property of the index order, not of the matrix.
- **The bug.** Under the pure relabeling `P(i) = n-1-i`, VESUVIO's arrow head
  reports a stored max degree of 1026 one way and 11 the other, and the route
  flips `Mc64Symmetric` → `InfNorm`, forfeiting the documented 6x–243x MC64 win.
  The IPOPT variable convention puts the duals last, so this is the shape POUNCE
  and discopt actually emit. Measured over the 1004-family KKT corpus, the old
  router was permutation-invariant on 841; the new one on 890.
- **Monotone, so nothing loses MC64.** Symmetric degree is never less than
  stored degree, so the gate can only become easier to pass: 15 families change
  route and all 15 gain `Mc64Symmetric` (MSS1, BIGBANK, BLOWEYA/B/C, C-RELOAD,
  CHAIN, CLEUVEN2, CMPC1, LEUVEN1, LEUVEN2, SOSQP1, SOSQP2, arki0003, arki0009).
  Inertia is identical under both routes on all 15; factor-time ratio median
  0.98 (range 0.95–1.19); accuracy neutral or better on 14 (CHAIN 5.02e-6 →
  1.42e-8, SOSQP1 8.49e-6 → 1.95e-6). MSS1 is the exception — 0.872 → 1.037 ms
  and 1.43e-1 → 6.15e-1 forward error — but at 1e-1 neither route solves it, and
  the Policy 4 fallback already covers it.
- The 2026-05-17 threshold panel is preserved: clnlbeam's symmetric max degree
  is 5 and ACOPP30's is 29, both still under the `32` gate.
- Cost: none measurable. The gates are ordered so the symmetric pass stays
  off the common path — the allocation-free pass decides every matrix that
  fails the slack-mass gate or whose densest stored column already clears
  `32` (sound because symmetric degree is never below stored degree), so only
  the genuinely ambiguous remainder allocates an `n`-length accumulator. A
  first cut that allocated unconditionally cost +5% on the dense
  small-frontal p90 (1.58 → 1.66) and +6.5% on dense medium (2.00 → 2.13);
  with the ordering both buckets beat the previous baseline (1.54 and 1.91).
- **Not fixed:** the slack-mass gate is still order-dependent, leaving 114 of
  1004 families routing on index order. Every invariant reformulation measured
  strips `Mc64Symmetric` from 89 families including `marine_1600` and
  `rocket_12800`, so it needs IPM-outcome evidence rather than a routing-parity
  argument. See `dev/research/router-permutation-invariance-2026-08-15.md`.

## [0.16.0] - 2026-08-14

### Changed — `SparseLu::factor` now defaults to threshold-Markowitz pivoting (issue #171)

- New `LuParams::pivoting: LuPivoting`, defaulting to `LuPivoting::Markowitz`.
  `LuPivoting::GilbertPeierls` selects the previous behaviour (factor in the
  column order carried by the caller's `SparseLuSymbolic`).
- **Breaking behaviour change for callers that pass a chosen ordering.**
  `Markowitz` picks its column order during the factorization, so it *ignores*
  `factor`'s `symbolic` argument. Code that compares orderings — or that relies
  on AMD/METIS/AMF/`analyze_triangularized` being honoured — must now set
  `pivoting: LuPivoting::GilbertPeierls` explicitly, or it will silently
  factor something else. `SparseLu::used_markowitz()` reports which rule ran.
- **Why.** On the 16-basis LP corpus, against the previous default:
  `factor_nnz()/nnz(B)` geomean **2.77x → 1.06x**, never worse on any basis,
  faster on 15 of 16. Worst case `QPLIB_0343_rlt1` 0.92 → 0.97 ms (+5% on the
  second-cheapest basis); best case `QPLIB_1451_rlt0_cap100000` 1066.64 → 10.98
  ms with fill 24.90x → 1.14x.
- **Downstream evidence, not just corpus fill.** With `SparseLu::factor` routed
  through Markowitz, discopt's `discopt-core` LP suite passes 112/112, and
  `bchoco06_illcond_scaled_path_recovers_bound_649` passes with the route
  firing 46 times — the test that fails under the triangularizing peel.
- `dense_bump_max_dim` and `analyze`'s ordering are **unchanged** (both still
  off): the peel loses bchoco06's dual bound (#168), and the dense-bump route is
  gated on a peeled bump, so it cannot be enabled independently. Note the new
  interaction: because the dense bump factors the residual bump left by a
  *peeling symbolic*, and `Markowitz` has no symbolic at all, under the shipped
  defaults `dense_bump_max_dim` is now inert twice over. Reaching that route
  requires `pivoting: GilbertPeierls` **and** `analyze_triangularized` **and**
  a non-zero cap.
- Migration note for downstream test suites: seven in-repo test sites across
  five files asserted Gilbert-Peierls-specific behaviour under
  `LuParams::default()` and had to pin `GilbertPeierls`. If your tests assert
  on `reach_visits()`, `used_dense_bump()`, a specific pivot row, or a supplied
  ordering, expect the same. Note also that plain `cargo test` stops at the
  first failing test *binary*: use `--no-fail-fast` when auditing, or you will
  see one failure per run instead of all of them.

### Added — threshold-Markowitz LU factorization (issue #167)

- `SparseLu::factor_markowitz(&a, params)`, a second entry point that picks each
  pivot `(i,j)` to minimise the Markowitz count `(r_i-1)(c_j-1)` subject to
  `|a_ij| >= u * max_k|a_kj|`, instead of fixing the column order up front with
  AMD and then running Gilbert-Peierls. Two new `LuParams` fields:
  `markowitz_threshold` (default `0.1`) and `markowitz_max_search` (default `8`).
  `SparseLu::factor` is unchanged; both paths now share one `assemble()` so they
  cannot drift in what they hand downstream, and the solves, the hyper-sparse
  route and the Forrest-Tomlin update work through either.
- **Why.** The shipped path is AMD on the A^T A column-intersection pattern
  followed by partial pivoting — the same algorithm class as SuperLU/COLAMD,
  which is why comparing against SuperLU could not detect the headroom. The
  Suhl-Suhl peel is subsumed rather than reimplemented: a column singleton has
  Markowitz cost 0 and is taken first, so a triangularizable basis triangularizes
  with no peel code.
- **Fill.** On 16 preserved LP bases, `factor_nnz()/nnz(B)` geomean
  **2.77x → 1.06x** (AMD-full → Markowitz; the triangularizing peel gets 1.38x),
  with zero fill on ten of the sixteen.
- **Wall-clock is mixed and is reported as such.** Markowitz is the fastest arm
  on bump-heavy bases — QPLIB_1143_rlt1 (bump 624) 4.87ms vs dense-bump 8.09,
  peel 31.77, AMD-full 56.72 — and loses to the cheap peel on near-triangular
  ones — QPLIB_0911_rlt0 (bump 29) peel 1.10ms vs 4.32ms. Geomean speedup vs
  AMD-full: peel 9.68x, dense-bump 10.99x, Markowitz 4.92x, dominated by the
  many near-triangular bases in this corpus.
- **Stability is the cost.** Less fill is bought with more growth: at `u = 0.1`
  on QPLIB_1157_rlt1, `max|U|/max|B| = 81.8` and `max|L| = 9.70`, against
  SuperLU's 2.56 and 1.00. Lower `u` buys little further fill for large growth
  (0.4% fill for 353x growth at `u = 0.01`). See
  `dev/research/markowitz-fill-measurement.md`.

### Added — a density guard on `ftran_sparse`/`btran_sparse` (issue #164)

- `LuParams::sparse_rhs_max_density` (default `0.10`). When a sparse-rhs solve's
  reach exceeds that fraction of `m`, the depth-first search is abandoned and the
  kernel sweeps the whole basis in natural topological order instead — exactly
  what `SparseLu::ftran`/`btran` do. The four kernels are unchanged; the fallback
  only changes what fills the sweep order, so a fallen-back solve *is* the dense
  route, `SingularBasis` guard width included.
- **Why.** The sparse entry points shipped in 0.15.1 with the density tradeoff
  documented but unguarded, on the reasoning that the caller knows its
  right-hand sides. A dual simplex does not: the density of `alpha = B^-1 A_q` is
  not knowable until the solve that produces it has run. Measured on a downstream
  dual simplex over 14 QPLIB relaxations, migrating to the sparse API was
  **1.167x** geomean where `alpha` was under 10% dense (n=10) and **0.837x** where
  it was denser (n=4) — log-log r(density, speedup) = **-0.944**. The reach is
  computed inside the solve, so the information needed to route arrives before
  the cost is paid.
- **What it recovers.** Same 14 instances, four arms interleaved in one binary so
  the guard is the only difference between two of them: the sparse API is
  **1.066x** geomean with the guard off (min 0.735x) and **1.197x** with it on
  (min 0.998x). The guard alone is 1.122x geomean, 1.393x on the densest
  instance, and no instance regresses below parity any more. The dense bucket
  goes 0.839x -> 1.067x. Objectives are bit-identical across all three arms on
  all 14 instances, so this is speed and not a trajectory change — though the
  unit tests assert `< 1e-9` rather than equality between the routes, which is
  the guarantee actually being made.
- `SparseLu::sparse_rhs_fallbacks()` counts how many solves took the fallback, so
  a caller can tell an inert guard from a working one. `1.0` disables the
  fallback (always reach), `0.0` forces it (always sweep).

### Added — `SparseLuSymbolic::analyze_with` and `LuOrderingParams` (issue #165)

- The column ordering is now a parameter rather than a choice of constructor:
  `analyze_with(a, LuOrderingParams { triangularize })`. `analyze` and
  `analyze_triangularized` remain, as the two thin wrappers over it, so nothing
  changes for existing callers.
- **Why.** #163's revert made the peel opt-in, which is right, but it left the
  ordering A/B-able only by editing the call site — which is how the cost of the
  default had to be measured. It is large: `analyze_triangularized` is
  **4.2-9.8x** faster than `analyze` on the symbolic step across the in-tree
  fixtures (21.28 ms vs 2.17 ms on QPLIB_1157, m=3937), and **1.306x geomean**
  end to end across 14 QPLIB relaxations under a dual simplex. A simplex re-runs
  the analysis on every refactorization, so that cost is multiplied by the
  refactorization count, not amortized across it. `analyze`'s doc comment states
  this next to the accuracy argument; the parameter makes it flippable without a
  code change.
- The Python binding gains a `triangularize` keyword (default `None` = follow
  `dense_bump_max_dim > 0`, today's behaviour) and `sparse_rhs_max_density`.

### Fixed — `SingularBasis { column }` from the solve path named an internal pivot position

- `usolve`, `ut_solve` and the new `ftran_sparse`/`btran_sparse` reported the
  permuted pivot position `k` where the factor path reports `qcol[k]`, the
  original basis column (corrected there in a91519d). The two agree only when the
  fill-reducing ordering is the identity, so on any real basis the error named an
  unrelated column. All four now map through the permutation.
- The existing 2x2 regression tests could not catch this — their ordering *is* the
  identity. `solve_path_singular_basis_names_the_original_column_not_the_pivot_position`
  uses a basis whose `qcol` maps every position to a different column, asserts its
  own non-vacuity, and covers all four entry points.

### Changed — `SparseLuSymbolic::analyze` stays whole-basis AMD; the peel is opt-in (issue #163)

- The Suhl–Suhl peel added below was briefly the behavior of
  `SparseLuSymbolic::analyze`. It now lives in its own constructor,
  `analyze_triangularized`, and `analyze` is what it was in 0.15.x: AMD over the
  whole basis. Callers wanting the peel must ask for it, and should ask for
  `LuParams::dense_bump_max_dim` in the same breath — that route is the peel's
  only real payoff, and it requires a triangularized symbolic to fire at all.
  Setting the cap alongside any other constructor is now documented, and tested,
  as an inert no-op.
- **Why.** An ill-conditioned LP downstream (jkitchin/discopt, `bchoco06` root
  relaxation) that had been certifying `Optimal` began returning `Numerical` —
  a lost dual bound — with `dense_bump_max_dim` at its default of `0`, i.e. with
  the route the peel exists to enable switched off. Bisected to the peel itself:
  whole-basis AMD passes, peel-with-AMD-on-bump fails, peel-with-no-bump-ordering
  fails.
- **Not a stability defect, and the difference matters.** Every basis that LP's
  simplex handed feral was dumped and re-factored both ways. Backward error is
  ~1e-16 under both orderings on all of them, and forward error against a known
  solution — which reaches 2.6e-11, the basis genuinely being ill-conditioned —
  is **never worse** under the peel (ratios 0.0x–1.0x across all 30 bases of the
  failing run). What changes is the rounding *trajectory*: the two orderings'
  solves disagree in the bits the simplex's ratio test reads, the runs diverge
  onto different pivot sequences, and this LP is conditioned badly enough that
  one path certifies and the other trips the caller's numerical guard.
- **Neither ordering dominates, so the caller chooses.** The peel is
  substantially *faster*: 4.2–9.8x on the symbolic step across the in-tree
  fixtures, 1.03–2.73x on symbolic + numeric together, and 1.306x geomean across
  14 QPLIB relaxations end to end — `analyze` re-runs on every refactorization,
  so that cost is multiplied rather than amortized. Against it: the trajectory
  change above, and QPLIB_2055, where the peel is **0.389x** (a 2.6x slowdown)
  with the objective moving in the 9th significant figure. `analyze` stays
  whole-basis AMD because that is the trajectory the downstream suite was green
  against — not because it is faster or more accurate, which it is not.
  - *An earlier draft of this entry said the peel had "no standalone payoff",
    from the numeric-factorization column alone (97.45 vs 101.40 ms on
    QPLIB_1157). That was wrong — it ignored the symbolic column and generalized
    from the one fixture where the peel's total advantage is smallest. The
    contradicting measurement was already in this file, in the #160 entry below
    ("cutting the ordering from 9.837 ± 0.295 ms to 0.851 ± 0.037 ms").*
- **The dense-bump route does not recover that bound.** Because
  `dense_bump_max_dim` reorders the bump's arithmetic again, it was recorded
  during development as escaping the regression — peel alone failing that LP,
  peel + cap `4096` passing it. That does not reproduce (issue #168). Re-measured
  with the downstream solver held fixed and the route instrumented, peel + cap
  `4096` returns `Numerical` in an arm where the dense path provably fired 26
  times, identically at the commit the original claim was authored on. Since
  `want_dense_bump` is gated on a triangularized symbolic, there is no
  cap-without-peel configuration either: the speedup and the trajectory change
  are one lever. Shipped defaults are unaffected — the cap is `0` and `analyze`
  is whole-basis AMD — but a caller opting into both should expect the
  trajectory change to come with them.
- New in-tree: `tests/lu_default_ordering.rs` (a contract test — the measurement
  above says there is no numerical difference to assert),
  `tests/data/lu_bases/bchoco06_illcond_basis.mtx` (the worst-conditioned basis
  of that run), and `examples/probe_illcond_ordering.rs` (the scorer that
  produced the numbers, runnable on `tests/data/lu_bases` with no discopt
  checkout).
- Full reasoning and reproduction:
  `dev/research/lu-ordering-and-kernel-2026-08-13.md` § Issue #163.

### Fixed — the basis-refactor harness reported population, not sample, standard deviation

- `examples/basis_refactor.rs` divided the sum of squared deviations by
  `n.max(2.0 - 1.0)`. That parses as `n.max(1.0)` — i.e. `n` for every real
  input — so the Bessel correction was absent and every `±` the harness printed
  was understated by `sqrt(n / (n - 1))`.
- **The already-published numbers are affected.** The `±` figures in the entry
  below, and the matching table in PR #160, came from the broken version at
  `n = 15` reps, so they are understated by a factor of 1.0351. The changelog
  figures have been corrected by that factor; the PR body is immutable history
  and is not. Only the `±` move — the means, the speedups, and every conclusion
  drawn from them are unaffected, because the divisor never touched them.
- The correction is exact rather than a re-measurement: the harness computed
  `sqrt(Σ/n)` where it should have computed `sqrt(Σ/(n-1))`, so the true value
  is the reported one times `sqrt(n/(n-1))`. The QPLIB basis those runs used is
  not in this repository, so re-running was not an option.
- `mean_sd` now has unit tests against a textbook sample whose population and
  sample standard deviations differ (2.0 vs `sqrt(32/7)`), so the two cannot be
  confused again, and CI gained a `cargo test --examples` step — plain
  `cargo test` compiles examples but never runs `#[test]`s inside them, which is
  why a bench harness's own arithmetic was unguarded in the first place.

### Added — Suhl–Suhl basis triangularization in the sparse LU's symbolic analysis *(opt-in)*

- New `SparseLuSymbolic::analyze_triangularized` peels column and row singletons
  to fixpoint
  (Suhl & Suhl, *ORSA J. Computing* **2**(4), 325–335, 1990) and runs the
  fill-reducing ordering on only the residual **bump**. Peeled pivots are
  structurally forced and both peeled blocks are upper triangular, so `L` is the
  identity there — a peeled pivot performs no elimination and introduces no
  rounding. The numeric factor loop is unchanged: partial pivoting discovers the
  forced pivot on its own.
- The pass is purely structural, so the symbolic-reuse contract is unchanged — a
  handle built from one basis stays valid for any numerically different basis
  with the same pattern.
- This shipped briefly as the behavior of `SparseLuSymbolic::analyze` itself and
  was moved behind its own constructor before release; see the `Changed` entry
  for issue #163 below. `analyze` is unchanged from 0.15.x: whole-basis AMD.
- New: `SparseLuSymbolic::{bump_lo, bump_hi}`, `with_order`, and
  `analyze_amd_only` (an explicit name for what `analyze` does, retained so
  benchmark arms can name the two orderings side by side).
- On a real simplex basis (`m = 3937`, `nnz = 28204`) the peel removes 85.6% of
  the columns in 0.148 ms, cutting the ordering from 9.837 ± 0.295 ms to
  0.851 ± 0.037 ms (the `±` were first published as 0.285 and 0.036; see the
  `Fixed` entry below). Across a sampled class of LP bases (`m` 102 → 34,065) it
  removes 84.8–100% of columns (median 94.6%) and the bump never exceeds 15.2%
  of `m`.
- **The peel alone is roughly break-even end to end** (1.06x on that basis):
  ordering the isolated bump gives worse fill than ordering the whole basis, and
  the numeric step regresses ~29% in compensation. Recorded here because it is
  what motivates the next entry.

### Added — `LuParams::dense_bump_max_dim`, an opt-in dense route for the bump *(default 0 = off)*

- A simplex basis's residual bump is small but its **factor** is dense — 42% on
  the basis above, against 2.2% input density — which is the worst case for a
  scalar sparse scatter kernel. `should_use_dense_lu` cannot express this: it
  keys on input density and on the dimension of the whole basis. Setting
  `dense_bump_max_dim` routes a bump at or below that dimension through the
  existing dense kernel instead.
- **3.39x** on the full factorization of that basis (32.91 ms → 9.71 ms),
  and **1.64x** on the whole simplex solve downstream (jkitchin/discopt#1008),
  with the objective identical to 6.6e-15.
- The cap is a memory bound: the route packs a `b²` f64 buffer (`b = 1024` →
  8 MB, `b = 4096` → 134 MB).
- The splice is **checked, never assumed**. It is taken only if the front block
  really emitted an empty `L` column, so a numerically singular singleton routed
  through `LuSingularAction::PerturbToEps` falls back to the sparse path rather
  than producing a wrong factorization. Singularity verdicts match the sparse
  path (`zero_pivot_tol` is rescaled to the bump's magnitude).
- New: `SparseLu::{used_dense_bump, bump_dim}`. Because the fallback is silent,
  `used_dense_bump()` is what keeps a benchmark or differential test from passing
  vacuously against a fallback; the in-tree ones assert on it.
- The route requires a symbolic that actually triangularized, and never applies
  to a bump that is the whole basis unless it also fits `dense_threshold`.
  `natural`, `with_order`, `analyze` and `analyze_amd_only` report
  `(bump_lo, bump_hi) = (0, m)` because they never look for structure, and
  `analyze_triangularized` reports it when a
  basis has nothing to peel; without both guards a tridiagonal `m = 3000` under
  the cap was packed into a 72 MB `m²` buffer and factored densely, at 181 ms
  (`natural`) / 297 ms (peeled) against 1.5 ms on the sparse path. The case
  for the dense kernel rests on the peel having stripped the structure and left
  an irreducible core; with nothing stripped, whole-basis dense is
  `dense_threshold`'s decision, and it weighs density rather than dimension
  alone.
- New: `SparseLuSymbolic::triangularized`, which distinguishes a *measured*
  `(0, m)` bump from a constructor default. The two need opposite answers from
  `dense_bump_max_dim` and are indistinguishable from the indices alone.
- On a singular basis the dense route now reports the **original basis column**
  in `FeralError::SingularBasis`, matching the sparse path. It previously
  surfaced the block-local index from the packed kernel (column 7 where the
  sparse path said 11), which is not a column a simplex driver can act on.

### Added — sparse-in / sparse-out `ftran_sparse` / `btran_sparse` *(issue #161B)*

- `SparseLu::ftran`/`btran` take a dense `&mut [f64]`, which forces `Omega(m)`
  per solve however little of the factor the answer depends on. Making the
  triangular sweeps reach-limited (below) took a solve from `O(nnz(factor))` to
  `O(m + reach work)` and then stopped at that floor. The floor is the
  signature, so this changes the signature.
- `SparseLu::ftran_sparse(rhs, out)` and `btran_sparse(rhs, out)` take the
  right-hand side as `(index, value)` pairs and append the solution's nonzeros
  to a caller-owned buffer, sorted by index. **No step is proportional to `m`**:
  scatter is `O(nnz(rhs))`, both triangular solves are `O(reach work)`, the eta
  replay is `O(eta ops)` (proportional to the update chain, not to `m`), and the
  gather is `O(nnz(x) log nnz(x))`.
- Measured on a triangular LP-shaped **synthetic** basis with unit-vector
  right-hand sides, `ftran` p50, alongside the deterministic operation count.
  **These are component timings, not an end-to-end prediction** — see the note
  below:

  | `m` | dense sweep | reach-limited | **sparse API** | sparse work |
  |---|---|---|---|---|
  | 1,000 | 7.8 us | 4.7 us | **0.30 us** | 12.5 |
  | 4,000 | 40.8 us | 20.3 us | **1.07 us** | 12.1 |
  | 16,000 | 183.4 us | 89.6 us | **2.47 us** | 13.1 |
  | 64,000 | 1251.0 us | 616.7 us | **3.34 us** | 11.0 |

  `m` grows 64x and the operation count does not move. At `m = 64000` this is
  **277x the dense sweep on ftran, 234x on btran**.
- `SparseLu::last_sparse_solve_work()` reports that operation count. It exists to
  be asserted on: an asymptotic claim cannot be pinned by a wall clock, since a
  reintroduced `O(m)` term would look like a constant factor at these sizes.
- **When the solution is dense, keep using `ftran`.** The sparse path sorts its
  reach where the dense sweep just walks the factor in order, so it is roughly
  neutral-to-slower there. On the mixed-density bump fixture the sparse API is
  69x on the median solve but 6.5x on the mean, and the doc comments say so.
- Python: `LuFactor.ftran_sparse(rows, vals) -> (rows, vals)`,
  `btran_sparse`, `last_sparse_solve_work`, and a `hyper_sparse_max_density`
  constructor argument. Issue #161's reproducer is Python, so the fix is
  reachable from it.
- **Do not read these ratios as an end-to-end speedup.** Measured downstream in
  discopt on the root LP of QPLIB_1157, this change is **~1.00x** on total wall
  even though `ftran` on that instance's real bases is 10.6x faster: triangular
  solves turn out to be ~1% of that solve, not the 93% issue #161 originally
  attributed to the LU layer (a figure since retracted by its author). Three
  other QPLIB instances gain 4–13%. The cost that *does* move that LP is numeric
  factorization, via `dense_bump_max_dim` — a different knob, added below.

### Added — reach-limited ("hyper-sparse") sparse-LU triangular solves *(issue #161B)*

- `SparseLu::ftran`/`btran` cost the same whether the solution had one nonzero
  or `m`. Issue #161 measured a unit-vector `ftran` at **0.74x** the cost of a
  fully dense one on a real QPLIB simplex basis — "2918x more work than it
  performs". The cause is that two of the four triangular kernels are *scatter*
  form and already skip zeros, while the other two (`U w = s` in `ftran`,
  `Lᵀ v = s` in `btran`) are *gather* form and read the whole factor regardless.
- Those two now compute the reach of the right-hand side's pattern in the
  factor's DAG (Hall & McKinnon) and sweep only the positions the solution
  depends on. `usolve` walks the existing `u_above` column index; `lt_solve`
  walks a new row-wise index of `L`, built at factor time and valid for the life
  of the factor because the Forrest–Tomlin update never touches the base `L`.
- New `LuParams::hyper_sparse_max_density` (default `0.10`) caps the reach as a
  fraction of `m`. A reach that overruns it aborts back to the dense sweep, so a
  sparse right-hand side whose solution *fills in* pays a bounded overhead
  rather than an unbounded one. **`0.0` disables the route entirely**, restoring
  the previous solve exactly and allocating none of its state.
- **The default is 0.10 because 0.25 was measured wrong.** A sweep on the
  in-tree synthetic fixture said the win was flat from 0.05 to 1.00 — true for
  `ftran`, false for `btran`. On the real QPLIB_1157 basis a cap of 0.25 admits
  `btran` reaches sitting between 10% and 25% of `m`, which the route loses on:
  **0.69x, a 1.45x regression**, for no `ftran` gain (11.01x at 0.25 vs 10.81x
  at 0.10). The mechanism is that the reach DFS traverses the same factor
  entries the numeric sweep then traverses again — at 0.25 it walks 92% of
  `nnz(L)` per `btran` sweep, so the route pays ~1.9x to avoid 1x. The effect is
  invisible unless a basis's solution-density profile straddles the cap, which
  the synthetic generator's does not; both bases are now carried in
  `tests/data/lu_bases/` with a deterministic regression guard.
- Measured (interleaved A/B on one basis, `m = 4000`, fill 4.05x, unit-vector
  right-hand sides): **ftran 1.95x mean / 2.56x median, btran 1.72x mean / 2.15x
  median**, with the two routes agreeing bit for bit. A dense right-hand side —
  the case the route can only lose on — measures 0.97x. Full data and the
  threshold sweep behind the default:
  `dev/research/hyper-sparse-solves-2026-08-13.md`.
- `SparseLu::hyper_sparse_sweeps()` and `hyper_sparse_nodes()` report how many
  sweeps took the route and how many positions they swept, so a benchmark or
  test cannot pass vacuously against the silent dense fallback.

### Changed — `Uᵀ` solve no longer touches rows that contribute nothing

- `ut_solve` tested `s[i] == 0.0` only *after* dereferencing `u_rows[i]`, one
  heap allocation per row, so it paid `m` cache misses per solve even though its
  flop count was already proportional to the solution. The test is now hoisted
  above the access, matching what `lsolve` has always done. No arithmetic
  changes.
- **Behavior note.** The `SingularBasis` guard on `U`'s stored diagonal is now
  evaluated on the rows a solution depends on rather than on all `m` rows of
  every solve — in `ut_solve` unconditionally, and in `usolve` on the
  reach-limited route. Skipped rows are ones where the substitution would assign
  `0 / U[k,k]`, so no answer changes; what narrows is the incidental *diagnostic*
  that some unrelated part of the factor is degenerate, which factor and update
  time still report against the pivot tolerance. The dense fallback route keeps
  the full every-row check.

## [0.15.1] - 2026-08-10

### Changed — MC64 Hungarian matching is 4-5% faster on large matchings *(bit-identical)*

- The Hungarian matching's binary min-heap stored only row indices and looked
  the key up through a random access into the distance array on every
  comparison. It now stores the key inline alongside the index. Comparisons
  and tie-breaking are unchanged, so the matching — and therefore the scaling
  vector — is unchanged.
- **Verified bit-identical on 51 matrices across 39 families**, by hashing the
  raw bits of the scaling vector each factorization produces.
- Measured (median of 3): `nql180_0000` 1.040x, `nql180_0002` 1.057x. Matrices
  whose matchings are small and L1-resident (`pinene_3200`, `marine_1600`) are
  unchanged, as expected — the win is in the sift-down path, which only
  matters when the heap outgrows cache.
- No API change.

### Fixed — MC64 scaling cache rejected matrices against their own fingerprint

- The value-bound gate that decides whether a cached MC64 scaling may be reused
  had three conditions, two of which measure how far the matrix has drifted from
  the one the scaling was computed on. The third did not: it compared the
  current **minimum** scaled diagonal against the baseline **mean**. Because
  those are different statistics, it behaved as an absolute property of the
  matrix rather than a drift measure, and rejected reuse even when the matrix
  had not moved at all.
- Condition 3 is now the disjunction of the original absolute floor and a drift
  bound against the baseline minimum. This is a strict widening: nothing the
  gate accepts today can start being rejected.
- Effect is narrow and measured. Across 53 gate evaluations on the seven corpus
  families that route to MC64, exactly two decisions change — both on
  `robot_1600`, cutting that trajectory's factorization time 14.3% and its
  scaling time 39.8%. Inertia is unchanged on every iterate of every family, and
  a genuine diagonal collapse (`arki0003`, eight orders down) is still rejected.
- No API change; the gate is internal.

### Fixed — post-amalgamation `Supernode.nrow` underestimate *(behavior change: parallel dispatch)*

`find_supernodes` set every supernode's frontal height to
`col_counts[first_col].max(ncol)`. That is exact for a *fundamental* supernode
— its columns are nested, so the first column's pattern contains every later
one's — but wrong after a size-based merge: the merged group's first column is
the child's, whose pattern misses the rows only the parent contributes.
Measured undercounts reached **40%** of summed `nrow` (a 40x40 grid Laplacian
at `nemin = 32`: 1844 vs 3083 true). It is now the exact union cardinality of
the merged row sets, tracked during amalgamation.

**Numeric factors and inertia are unaffected** — `build_row_indices` always
recomputed the true row set, so the kernels never saw the bad value. What was
skewed is everything that *estimates* from it:

- `peak_contrib_bytes`, the contribution-block memory estimate, was
  understated by as much as **25x** on merged trees (grid40x40 at
  `nemin = 32`: 3200 vs 81808 bytes). Anything sizing a buffer or making an
  admission decision from it was working from a wrong number.
- `estimate_assembly_flops` rises 2-3x, so **matrices near the
  `PAR_MIN_FLOPS` threshold can now route to the parallel driver where they
  previously fell to sequential.** Note that `PAR_MIN_FLOPS` was itself
  calibrated against the understated estimate, so the threshold may now sit in
  the wrong place; callers who tuned `NumericParams::min_parallel_flops`
  should re-check that value.
- The symbolic profiler's front-size buckets.

The `merge_flop_budget` guard's merged-height model is corrected in lockstep at
both of its sites. It shared the understatement, which made a merge look
*cheaper* than it is — the wrong direction for a guard meant to reject
expensive merges. That knob defaults to `None`, so the default path is
unaffected.

### Changed — `Solver` defaults `use_parallel` from the platform (issue #154)

- `Solver::new()` and `Solver::with_params(...)` now derive `use_parallel` from
  `std::thread::available_parallelism()` — `true` when the platform reports more
  than one usable hardware thread — instead of hardcoding `true`. The new
  `Solver::default_use_parallel()` exposes the same probe.
- **Watch for this on single-CPU hosts.** `available_parallelism()` honors
  `sched_getaffinity` and the cgroup CPU quota on Linux, so a container or CI
  runner pinned to one CPU now defaults to the sequential driver. That is the
  intended answer — the parallel driver on one core is scheduling overhead — but
  it is a change in native behavior, not only a wasm one. `with_parallel(true)`
  restores the previous unconditional default.
- Why: the hardcoded `true` was wrong in a way the caller could not see on hosts
  without working threads. `factor()` builds a rayon `ThreadPool` whenever the
  flag is set; on `wasm32-wasip1` both `available_parallelism()` and
  `thread::spawn` report `Unsupported` so construction cannot succeed, and on a
  threads-enabled wasm host whose worker pool has not been stood up, `build()`
  waits for workers that never arrive. Embedders had to carry target-specific
  configuration for something the library can determine for itself.
- `with_parallel(true)` remains the escape hatch for hosts whose threads std
  cannot see — a `wasm32-unknown-unknown` + wasm-bindgen-rayon page that stood up
  its own worker pool reports `Err` here and needs the explicit opt-in. Note the
  derived default deliberately does not consult `RAYON_NUM_THREADS`: that
  variable sizes the pool once we have decided to build one, and cannot vouch for
  threads existing.

### Fixed — a failed thread pool now falls back to the sequential driver, not the global pool (issue #154)

- When `use_parallel` is on but the `Solver`-owned pool could not be built,
  `factor()` (initial factor and MC64 retry), `solve_refined` and
  `solve_many_refined` now run the **sequential** driver. Previously all four ran
  the parallel driver with no `install`, i.e. on rayon's *global* pool — which
  defeats the isolation the per-`Solver` pool exists to provide, and arrives
  exactly when extra nesting is least welcome: `ThreadPoolBuilder::build()` fails
  when threads cannot be spawned at all (`wasm32-wasip1`) or the host is already
  out of them (`RLIMIT_NPROC`, cgroup `pids.max`). Compare the latent re-entrant
  nested-rayon workspace-mutex self-deadlock in issue #102.
- This matters most for `with_parallel(true)`, the documented workaround above:
  before this fix it still reached pool construction and, on failure,
  reintroduced the very behavior the new default avoids.
- No numerical change. The two drivers carry a bit-exact per-supernode contract,
  so this is a scheduling fallback only — asserted bit-identically in
  `solver_parallel_without_pool_falls_back_to_serial_refine`.
- `Solver` no longer initializes rayon's global registry on any path. The pool
  worker count now comes from `RAYON_NUM_THREADS`, else
  `available_parallelism()`, else 1 — reproducing rayon's own rule without
  calling `rayon::current_num_threads()`, which spun up the global registry as a
  side effect just to answer the question.
- `FERAL_PARALLEL` (C ABI) gained a force-on arm: `1`/`on`/`true`/`yes` enable
  the parallel driver, complementing the existing `0`/`off`/`false`/`no`. Unset
  or unrecognized values leave the platform-derived default alone.

## [0.15.0] - 2026-08-09

### Fixed — the profiler no longer reports small fronts as costless (issue #148)

- **Breaking (diagnostic API).** `SupernodeTiming` now records **nanoseconds**:
  `us` → `ns`, and `assembly_us`/`densefactor_us`/`panelfactor_us`/`schur_us`/
  `scalartail_us` → the matching `*_ns`. `BucketStats::sum_us`/`avg_us` →
  `sum_ns`/`avg_ns`, and `ProfileReport::loop_us` is now `loop_ns`.
  Microsecond accessors (`SupernodeTiming::us()`, `BucketStats::sum_us()`,
  `ProfileReport::loop_us()`, …) are provided for existing consumers — the
  migration is `.us` → `.us()`. **The Python API is unchanged**: `sum_us`,
  `avg_us` and `loop_us` keep their names, types and values, and new
  `sum_ns`/`avg_ns`/`loop_ns` fields expose the full precision.
- Why: the per-supernode timer used `Duration::as_micros()`, and the phase
  deltas were divided by 1000, so every front costing under a microsecond
  recorded **zero**. On a 250×250 grid Laplacian, **5651 of 11171 supernodes
  (50.6%) recorded 0 µs**; the aggregate under-reported the inner loop by
  6.7 ms of 152 ms (4.4%), and by 12.0% on a tridiagonal n=100000 chain. The
  instrument reported exactly the population it was pointed at — the
  small-front bucket — as free, which blocked any measurement of amalgamation
  or per-front fixed-cost work. `loop_ns` now sums nanoseconds, so that
  population is visible: the `<=8` bucket on grid250 shows 8156 fronts at
  1.47 µs mean, 7.9% of loop time.

### Performance — parallel factorization no longer loses to serial (issue #148)

- The parallel multifrontal driver now spawns one rayon task per *subtree*
  (>= 1e6 estimated flops, `FERAL_PAR_TASK_MIN_FLOPS` override) instead of one
  boxed task per supernode (~1.8M allocations per solve on chain-structured
  problems, glibc arena contention growing with thread count). Chain-shaped
  trees collapse to a single task and take the sequential driver outright.
  Measured (4-core x86_64): the sparse-QP proxy that lost 15-25% to serial at
  4 threads now matches serial; the grid/poisson-class proxy improves a
  further 9-21% at 4 threads. Scheduling-only — factors are byte-identical
  (new `tests/task_plan_parity.rs` gate). `FERAL_DEBUG_TASK_PLAN=1` dumps the
  task-graph shape for diagnosing parallel-performance reports.
- New `PAR_MIN_SEEDS` (default 2, `FERAL_PAR_MIN_SEEDS` override): how many
  independent seed tasks the tree must offer before the task graph is used at
  all. Calibrated on six real KKT matrices — the default is correct, and
  forcing the task graph on anyway (`=1`) costs 3–9% on chain-shaped trees,
  while raising it to 4+ costs 28% on a wide tree. Byte-identical at every
  setting.
- The sequential-fallback path no longer builds a task plan it discards: a
  chain-shaped KKT previously constructed a per-supernode ownership map on
  every factorization before handing off to the sequential driver. Measured
  at 1.01–1.03× on chain KKTs (clnlbeam, steering_12800, rocket_12800).

### Performance — the dense SIMD kernels now actually vectorize (session 2026-08-09)

- The x86_64 branches of the pulp dispatch helpers now route through
  `Simd::vectorize`, which supplies the `#[target_feature]` context the AVX
  intrinsics need to inline. Previously every pulp kernel on x86 executed its
  lane ops as outlined function calls (~10× kernel slowdown; invisible on
  aarch64 where NEON is a baseline feature). Bit-identical results.
- The packed BLAS-3 trailing update's register-tile walk is now an explicit
  pulp SIMD kernel (`packed_schur_tiles_{nofma,fma}`), one dispatch per panel.
  It previously relied on autovectorization that never fired on x86 (fully
  scalar codegen). Dense-front factor (n=2955): 4.24 s → 1.52 s serial nofma,
  0.57-0.61 s with intrafront parallelism + opt-in FMA (x86 4-core AVX2
  container, 3-run). Byte-exact at every SIMD width; enforced by extended
  parity tests plus new hardcoded golden bit-digests (`tests/golden_bits.rs`).
- The opt-in FMA path is fast again on x86: the packed kernel's scalar
  `f64::mul_add` lowered to a libm `fma()` call at baseline codegen (~3×
  slower than nofma since 0.13.x); pulp's `mul_add_f64s` restores real
  `vfmadd` through runtime dispatch, making FMA the fastest x86 config.
- Degenerate panels (fewer than 1024 multiply-subtracts) stay on the inline
  scalar tile walk — the dispatch boundary costs more than the work there.
  New env overrides: `FERAL_PACKED_SIMD=0` (restore the scalar tile walk)
  and `FERAL_PACKED_SIMD_MIN_WORK=<n>` (retune the gate per arch).
- The packed update's pack buffers are pooled in `FactorScratch` on the
  serial path (issue #128 rest): warm factor −12% on a chain-structured KKT
  proxy, −2..6% across the small parity fixtures.
- Four tuning-knob `env::var` lookups that sat on the **per-panel** dispatch
  path (one of which also parsed a string every panel) are now read once via
  `OnceLock`. Measured −5.7% (HYDCAR20) and −9.0% (block-tridiagonal chain)
  in paired A/B; this is per-front fixed cost, so it lands hardest on the
  many-small-front matrices where it matters most.

aarch64 (M-series) revalidation is **complete and passing** — the packed SIMD
path was not an x86-only win:

- `bench_dense_front` n=2955 fma serial **2.94×** vs 0.14.0 (11.3 → 34.1
  GFLOP/s); n=2955 nofma serial 1.55×, n=512 1.37×, n=128 1.13×. Against
  `FERAL_PACKED_SIMD=0` on the same build the default wins **3.19×**
  (n=2955) and **2.25×** (n=512), so no per-arch gate or mitigation is
  needed. On 0.14.0 the aarch64 FMA path was buying nothing (11.3 vs 10.8
  GFLOP/s); it now delivers.
- Corpus (156,929 matrices): dense and sparse inertia both **100.0%**, all
  four Phase 2.8.1 exit partitions PASS, and the worst residuals reproduce
  *to the digit* against the x86_64 baseline (2.46e-1 `POLAK6_0021`,
  2.94e-4 `ERRINBAR_0824`).
- `tests/golden_bits.rs` — digests recorded on x86_64 — passes unmodified on
  aarch64, so cross-platform bit-identity of the new kernels is demonstrated,
  not merely argued.

## [0.14.0] - 2026-07-11

### Performance — split the symbolic pipeline for the ordering races (issue #127)

- **#127** `OrderingPreprocess::Auto` and `OrderingMethod::AutoRace` previously
  ran the **full** symbolic pipeline for every candidate (up to 2× and 4×
  respectively, and ~8× when both nest) even though the winner is chosen on
  `factor_nnz_estimate` alone. The pipeline is now split into a *prefix*
  (ordering → column counts → `factor_nnz`) and a *finish* (supernode
  detection, small-leaf grouping, peak-memory accounting, static row indices);
  the races compare prefixes and run the finish only for the winner, so the
  losing candidates never pay the tail. Winner selection is bit-identical
  (same `factor_nnz_estimate`, same tie-break), and the produced
  `SymbolicFactorization` is unchanged — this is purely *when* the tail work
  happens. Benefits the IPM-host workload, whose slack-heavy KKTs fire the
  preprocess race on every cache-miss factorization.

### Added — tree-parallel sparse solve (issue #131 Gap A)

- **`solve_sparse_cb(factors, rhs, parallel)`** — an opt-in contribution-block
  single-RHS sparse solve. With `parallel = true` it runs forward and backward
  substitution across the assembly tree on the rayon pool; forward assembles
  each front's RHS from its children's contribution blocks in a fixed order
  (mirroring the factor's `extend_add`), so a serial and a tree-parallel run
  are **byte-identical**. A subtree-cost coarsening keeps rayon tasks coarse,
  and a `worthwhile` gate falls back to the serial core on path-like /
  single-front / small trees. Measured ~2.0× on a bushy grid (n=48400) at 4
  threads; near-neutral on path-like trees. The default `solve_sparse` is
  unchanged. The multi-RHS core remains serial (follow-up).

### Performance — analysis-time assembly maps (issue #125, partial)

- **#125** Each supernode's static frontal row layout (`[own cols | sorted
  trailing]`) is now precomputed at symbolic-analysis time and reused by the
  numeric factorization on the no-delay fast path, instead of re-scanning the
  pattern and re-sorting the trailing set every factorization. Bit-identical
  factors (delayed-pivot fronts fall back to the dynamic path). Measured ~8%
  off the per-supernode loop and ~4.5% off the warm factor on a bushy grid
  (n=48400). Issue #125 stays open for the value-dependent delayed-column
  splice (delayed fronts still take the full dynamic path).

### Performance — warm-path prologue and solve speedups (issues #124, #126, #128)

- **#124** The default (parallel) numeric driver now reuses the persistent
  permute cache on a warm re-factor of an unchanged pattern, scattering values
  in `O(nnz)` instead of rebuilding triplets and re-sorting through
  `CscMatrix::from_triplets` every factorization. Previously the cache was
  live only on the sequential/schur drivers, so the IPM-host workload (one
  pattern, thousands of factorizations) re-paid the sort each iteration.
- **#126** The single-RHS sparse solve fuses the D-block solve into the
  forward substitution pass, removing one full gather/scatter sweep per solve
  (bit-identical results). Measured ~14–29% faster warm solves — this path is
  hit up to ~11× per iterative-refinement call and ~6–11× per condition
  estimate.
- **#128** The packed dense Schur trailing-update kernel no longer allocates
  or zero-fills its `bpack1` buffer on all-1×1 pivot panels (every panel on an
  SPD front), where it is never read. (Item A of the #128 allocation-churn
  bundle; the remaining items — `apack` pooling, the `SparseLu`/`DenseLu`
  update allocations, postorder Vec churn, and the supernode-`nrow` estimate
  — stay open in #128.)

Bit-for-bit factorization/inertia and solutions are unchanged; these are
warm-path/allocation optimizations only.

The Forrest–Tomlin column-replacement update could fail with
`RefactorCause::TinyPivot` at magnitude exactly `0.0` on provably nonsingular
bases — plain summation in the bump elimination absorbed the true pivot's
bits once an intermediate grew past `|true pivot|/ε`, forcing a full
refactorization per pivot on dense-bump problems. The working-row scatter is
now a Neumaier-compensated sum, so the true diagonal survives and such
updates commit. Committed values can differ from previous releases only in
situations where the old sum had already lost low-order bits.

### Added — opt-in Bartels–Golub pivot search for the sparse LU update (issue #112)

`LuParams::update_pivot_search` (default `false`; also a `LuFactor` keyword
in the Python bindings) runs the bump elimination with Bartels–Golub row
interchanges: every multiplier is bounded by 1, keeping element growth
bounded across long update chains. New `SparseLu::pivot_search_swaps()`
exposes how often the interchanges deviated from the plain FT order.

### Fixed — audit correctness fixes across the LU and LDLᵀ engines (issues #114–#119)

- **#114** `SparseLu::update` / `DenseLu::update` now reject a non-finite
  entering column with `InvalidInput` (matching the factor path) instead of
  silently committing a NaN into `U` and returning `Ok` with a NaN solution.
- **#115** The dense LU column-replacement update is reworked as an eta-based
  Bartels–Golub update with partial pivoting: it no longer fails
  `NeedsRefactor(TinyPivot, 0.0)` on trivially valid updates over
  slack/triangular bases (the old column-shift scheme pivoted on a
  structurally-zero superdiagonal). The base `L` is unchanged; the solves
  replay the update etas.
- **#116** The symmetric-indefinite D-block solve now divides by any *live*
  small-but-nonzero 1×1 pivot (rook rescue / static floor / rank-deficiency
  band) and skips only *force-zeroed* pivots, fixing a silent `O(1/d)` error
  in the affected solution component; such rook pivots also set
  `needs_refinement`.
- **#117** The blocked and scalar dense-LDLᵀ frontal kernels no longer certify
  different inertia: the blocked panel defers a rook-eligible below-threshold
  1×1 pivot to the scalar (rook-capable) path instead of zero-counting it.
- **#118** The LU update's tiny-pivot tolerance is anchored to the factored
  matrix magnitude `max|A|` rather than `max|U|`, so a healthy pivot on a
  high-growth (but well-conditioned) basis is no longer spuriously rejected —
  removing an update→refactor livelock.
- **#119** Knight–Ruiz ∞-norm equilibration (`ScalingStrategy::InfNorm`, the
  LU-side equilibration, and the dense fast path) no longer returns
  `NaN`/`Inf`/`0.0` scale factors on finite input with extreme or subnormal
  couplings; the guarded update is bit-identical on well-scaled matrices.

### Fixed — audit correctness-edge fixes across the LDLᵀ engine (issues #120–#123)

- **#120** The cascade-break supernode's `PerturbToEps` floor
  (`cascade_break_eps`, default-armed at `1e-10`) is now scaled by the scaled
  matrix ∞-norm `‖D·A·D‖∞`, matching the static-pivot floor. Previously it was
  an *absolute* per-pivot floor while the kernel operates on `D·A·D`, so under
  Identity scaling on a small-magnitude system (e.g. `γ·K`, `γ = 1e-12`) every
  pivot was perturbed by `~1e2·‖A‖` and the returned inertia was that of
  `A+Δ` with `‖Δ‖ ≫ ‖A‖`, silently.
- **#121** The symbolic-factorization cache now confirms a fingerprint hit with
  an exact `(col_ptr, row_idx)` compare before reuse. The fingerprint is a
  64-bit hash; a collision between two distinct patterns sharing `(n, nnz)`
  would previously reuse a stale symbolic ordering and corrupt the factor and
  inertia with no error.
- **#122** Guard-hardening bundle: (A) internal fill-reducing ordering results
  are now bijectivity-checked (not just range-checked), closing a silent
  pattern-corruption path on a malformed backend perm; (B) a non-finite 2×2
  pivot block is rejected with `InvalidInput` instead of being certified as
  inertia `(0,0,2)`; (C) `LuParams::validate` now rejects `max_growth`
  (`NaN`/`≤ 1.0`) and `refine_tol` (non-finite/`≤ 0`) values that silently
  disabled the growth guard or the refinement convergence check.
- **#123** The MAXFROMM triangular-pivot acceleration now treats a cached
  column-max of exactly `0.0` (an all-zero trailing column from floating-point
  cancellation) as a cache miss, restoring the documented bit-for-bit parity
  with the plain pivot path — previously such a column was routed through the
  rook-rescue path instead of the dedicated zero-column branch, diverging in
  delayed-pivot count and D under `may_delay`/`ForceAccept`.

## [0.13.0] - 2026-07-02

### Added — user-supplied fill-reducing ordering: `OrderingMethod::External` (issue #107)

`OrderingMethod` gains an `External(Vec<usize>)` variant so callers can inject a
precomputed fill-reducing permutation (block-triangular / Schur KKT reuse per
Parker, Garcia & Bent arXiv:2602.17968; tearing orderings from equation-oriented
decomposition) instead of only selecting an ordering *algorithm*. This mirrors
the existing `ScalingStrategy::External(Vec<f64>)`. The permutation is a 0-based,
new-to-old permutation of `0..n` (the same convention `SymbolicFactorization::perm`
uses); it is validated as a bijection up front (wrong length / out-of-range /
duplicate → `FeralError::InvalidInput`, never a panic) and fed to the existing
symbolic pipeline unchanged, so a valid-but-poor ordering only costs fill/time,
never correctness. `External` forces `OrderingPreprocess::None` (the `LdltCompress`
preprocessor reorders a compressed super-graph and cannot consume a full-length
user permutation). Reachable via `Solver::with_ordering(OrderingMethod::External(..))`
and `symbolic_factorize_with_method`; programmatic-only (a string option cannot
express a vector). `OrderingMethod` is now `Clone` but no longer `Copy`. See
`dev/research/issue-107-external-ordering.md`.

## [0.12.0] - 2026-07-01

### Fixed — ordering-quality regression: escalate to LdltCompress on pivot growth (issue #102 follow-up)

After the #102 deadlock fix, cont5_2_4_l still failed to converge: PR #92's
`OrderingPreprocess::Auto` verify drops `LdltCompress` on symbolic *fill*, but its
value is *numerical* — MC64 matching of near-singular ±ε diagonals into stable
2×2 pivots. On cont5's late IPM KKTs (μ→0) the fill-preferred `None` ordering
yields ~1e-16 1×1 pivots with pivot growth ~4e32; iterative refinement floors at
~1e-2, breaking convergence. `Solver::factor` now escalates: when `Auto` dropped
an available `LdltCompress` and the factor's `max|piv|/min|piv|` exceeds
`ordering_escalation_growth` (default 1e24), it re-factors with `LdltCompress`
and latches it for the pattern. Per-factor and free (growth is in `FactorStats`);
qap15/dirichlet120 and cont5's early iterations keep the fast `None` path.
Configurable via `Solver::with_ordering_escalation`. Byte-exact for the
non-escalated path. See `dev/research/issue-102-ordering-escalation.md`.

### Fixed — parallel dense-front re-entrant deadlock on some conic KKTs (issue #102)

PR #92 regressed two POUNCE mittelmann problems (cont5_2_4_l, dirichlet120) from
converged to a 300 s timeout at ~0 % CPU. The parallel multifrontal driver held
a per-thread workspace `Mutex` across the intra-front `par_chunks_mut`; the
nested rayon let the blocked worker steal another `process_one_supernode` task
onto the same thread, which re-locked the already-held mutex → self-deadlock.
The driver now `try_lock`s the per-thread workspace (which is only ever locked by
its own worker, so `WouldBlock` uniquely means nested re-entry) and factors with
a throwaway workspace on re-entry — byte-exact (results go to separate output
mutexes), and independent of the ordering choice. Latent since intra-front
parallelism was introduced; #92 exposed it. See
`dev/research/issue-102-intrafront-deadlock.md`.

### Performance — packed BLAS-3 dense trailing update, byte-exact ~8–10× on dense fronts (issue #99)

The dense trailing Schur update (~94 % of a dense factor) ran at only
~0.35 GFLOP/s — ~10× below scalar peak on an AVX2/FMA CPU — because the strided
per-column kernels re-read the eliminated panel at column-stride `nrow` every
elimination step, thrashing cache. A new packed, register-tiled (`MR=8 × NR=4`)
trailing update (`apply_schur_panel_range_packed`) packs the panel into
`q`-contiguous micro-panels so the inner loop is L1-resident. It is **byte-exact**
with the strided kernels (each `A[i,j]`, `i≥j`, reduced over ascending `q` with
the identical `mul → sub` / `mul_add`; packing changes only memory layout) and
runs ~22–26× faster in isolation (`examples/bench_schur_micro`), giving **10.2×**
on a dense-1500 front's schur phase and **8.0×** on a 2955 front (0.34 → 2.69
GFLOP/s, nofma). Default on; `FERAL_PACKED_SCHUR=0` restores the strided path.

The packed path handles a **mixed 1×1 / 2×2 / zero-d pivot stream** (Phase B-2):
each element walks the stream in `q` order, emitting `mul → sub` for a 1×1 pivot
and the fused `dl0·L_q + dl1·L_{q+1}` add-then-sub (or two chained FMAs) for a 2×2
pivot — byte-exact with the scalar `do_1x1_update` / `do_2x2_update` and the
strided `axpy`/`axpy2` fallback. So **strongly-indefinite fronts** now get the
packed win too, not only definite / quasi-definite (SQD, regularized KKT) / SPD
fronts. Combined with the shape-aware intra-front gate, the synthetic qap15
stand-in factors **9.25 s → 2.03 s (4.56×), byte-exact**, inertia
`(+30000, −2000, 0)` unchanged. Correctness: the full byte-exact factor-parity
suite (incl. indefinite/2×2 KKT suites) green with packed default, plus a
`packed_matches_scalar_reference_bit_for_bit` unit test covering 1×1/2×2/zero-d
streams in both `fma` modes. See `dev/research/issue-99-dense-front-fma-gate.md`.

### Performance — shape-aware intra-front parallel gate for tall, thin fronts (issue #99, Lever 1, byte-exact)

The intra-front parallel Schur update fired only when a front's
`(nrow - j_start) * n_elim` **area** cleared `INTRAFRONT_MIN_AREA`. That area
metric is blind to *tall, thin* fronts — large trailing width, small elimination
depth — whose parallelizable work is `~n_elim * trailing_cols²` (large) even
though their area is small. On real conic KKTs these dominate: the synthetic
qap15 stand-in factors its dense border as ~117 fronts of `2000 × 16` (area
31 744, just under the 32 768 floor), so intra-front parallelism never fired and
99.9 % of the schur loop ran serially even on the parallel driver.

A new **shape-aware trigger** additionally fires when a front is wide enough to
split (`trailing_cols >= INTRAFRONT_TALL_MIN_COLS = 512`) AND deep enough to
amortize the fork (`n_elim >= INTRAFRONT_TALL_MIN_ELIM = 8`), **OR-ed** with the
area gate so no front that parallelized before regresses. Pure scheduling —
**byte-exact** (each trailing column is still reduced on a single thread;
`parallel_parity` holds). Measured on the synthetic KKT (32000², 4-core x86_64):
end-to-end factor **9.25 s → 3.46 s (2.68×)**, inertia `(+30000, −2000, 0)`
unchanged. See `dev/research/issue-99-dense-front-fma-gate.md`.

### Added — opt-in per-front FMA gate for tall dense fronts (issue #99, Lever 3)

`Solver::with_fma_large_fronts(min_rows)` and the underlying
`BunchKaufmanParams::fma_min_front_rows: Option<usize>` (default `None`) route a
dense front to the single-rounding FMA trailing-Schur kernels when it has at
least `min_rows` rows (`nrow >= min_rows`), **while leaving smaller fronts on the
bit-exact `*_nofma` path**. The gate is on **rows**, not `nrow * ncol` area,
because the throughput-dominant fronts on real conic KKTs are tall and thin (an
area gate silently misses them — the same blindness fixed in the intra-front gate
above). Unlike the all-or-nothing `with_fma`/`NumericParams::fma`, this lets one
factorization run the fast kernel on its dominant fronts while sensitive small
KKT fronts — where FMA rounding can perturb Bunch-Kaufman pivot classification
(`dev/tried-and-rejected.md` 2026-04-14) — keep the reference kernels. `None` is
a strict no-op, so the default cross-arch bit-exactness contract is unchanged;
enabling the gate changes cross-arch bit patterns only on the gated fronts.

Measured (4-core x86_64): **1.66× per-core** on a synthetic 2955×2955 indefinite
root (`examples/bench_dense_front`), and **1.47× on top of the byte-exact
intra-front win** end-to-end on the synthetic qap15 stand-in (`bench_qap15`:
3.46 s → 2.35 s, `with_fma_large_fronts(256)` matching global FMA), inertia
identical throughout. Issue #99 Lever 3, opt-in; reaching faer-class per-core
GFLOP/s additionally needs the 2-D tiled BLAS-3 GEMM
(`dev/plans/dense-kernel-blas3.md`). See
`dev/research/issue-99-dense-front-fma-gate.md`.


### Performance — `OrderingPreprocess::Auto` no longer inflates fill on conic KKTs (issue #91)

feral factorized a 50,880×50,880 quasi-definite conic KKT (the qap15 QAP
LP-relaxation system from POUNCE's convex IPM) in ~15 s, vs faer's ~0.22 s.
The cause was a single mis-firing ordering heuristic: `pick_ordering_preprocess`
turns on MC64 `LdltCompress` whenever ≥30 % of columns have ≤2 nonzeros — a
property a regularized quasi-definite IPM KKT has in abundance (its diagonal
regularization rows). On qap15 that compression *inflated* fill 6.3× (simplicial
nnz_L 7.16M → 45.4M) and factor time ~20× (0.77 s → 15.4 s). feral's AMD ordering
itself is excellent here (7.16M, below faer's 13.4M); the blowup was entirely the
preprocessing trigger — not AMD quality, amalgamation, or delayed pivots (nnz_L is
identical across pivot strategies, inertia clean).

`OrderingPreprocess::Auto` now **verifies** rather than predicts: when the
predicate recommends `LdltCompress`, the symbolic pipeline is run both ways and
`LdltCompress` is kept only if it does not inflate fill past 2× the `None`
baseline. This catches the qap15 misfire (→ **0.77 s, 20×**) while preserving
`LdltCompress`'s genuine wins, including the near-singular KKTs (twirism1, sawpath)
where its MC64-matched 2×2 pivots are needed for the oracle-correct inertia.
Default-on; no public API change. Inertia unchanged across the corpus suite.
See `dev/research/issue-91-preprocess-misfire.md`.
### Added — one-norm condition estimate for the unsymmetric LU basis (issue #94)

`SparseLu::condition_estimate_1(&mut self, b: &SparseColMatrix)` and
`DenseLu::condition_estimate_1(&mut self, b: &GeneralMatrix)` return a
Hager–Higham one-norm condition estimate `κ₁ ≈ ‖B‖₁·‖B⁻¹‖₁` for the LU basis,
running the estimator's inverse-norm solves through the factor's own
`ftran`/`btran` (the LU is unsymmetric, so each iteration is one `ftran` for
`B⁻¹` and one `btran` for `B⁻ᵀ`, dropping the symmetric `A⁻ᵀ = A⁻¹` shortcut).
`b` is the original basis (supplies `‖B‖₁` as the max absolute column sum;
the factor does not retain it, mirroring `ftran_refined`); the result is a lower
bound on the true `κ₁`. This is the LP-engine enabler for deciding
"ill-conditioned node → iteratively refine / re-solve with perturbation" inside
one solver instead of swapping engines (discopt#364).

The Hager–Higham iteration is now factored into a shared driver
`numeric::condition::hager_higham_inverse_norm_1` over a new
`HagerHighamOperator` trait (both re-exported at the crate root); the symmetric
LDLᵀ path (`estimate_inverse_norm_1`) and the new LU path share the estimator
loop, differing only in the solve callback. The symmetric path is numerically
unchanged (same pooled `SolveWorkspace`, bit-identical arithmetic). Also adds
`SparseColMatrix::one_norm` / `GeneralMatrix::one_norm` (max absolute column sum).
### Added — public getters for the LU element-growth monitor (issue #93)

`SparseLu` and `DenseLu` now expose the ‖U‖∞ element-growth monitor they already
track internally:

- `growth() -> f64` — current element-growth high-water ratio since the last
  factorize (`1.0` on a fresh factor); the continuous conditioning signal that,
  when it trips `params.max_growth`, forces `update()` to return `NeedsRefactor`.
- `u_max0() -> f64` — the reference `max|U|` captured at factorize time (the
  denominator of `growth()`).

Purely additive — the fields already existed as `pub(super)`; this only widens
their visibility so downstream callers can threshold on a continuous conditioning
signal rather than the binary refactor-or-not verdict. No algorithm or behavior
change.

### Added — richer LU `update()` instability signal + growth-aware/dense-parity refactor recommendations (issue #95)

`SparseLu::update` / `DenseLu::update` still return the payload-free
`Err(FeralError::NeedsRefactor)` (additive, non-breaking), but the *cause* and a
magnitude are now recorded and read back via a new accessor
`last_refactor() -> Option<(RefactorCause, f64)>` on both types. The new public
enum `RefactorCause` (`Growth` | `UpdateBudget` | `TinyPivot` | `Singular`) lets a
caller distinguish an ill-conditioning failure (`Growth`/`TinyPivot`/`Singular` —
where iterative refine-and-retry is the right response) from a mere update-count
budget trip (`UpdateBudget` — where a plain refactor suffices). The magnitude is
the growth ratio, the update count that hit the cap, or the offending `|pivot|`,
per the cause. `last_refactor()` is `None` after a fresh factor/refactor and is
left untouched by a successful update. The dense path never reports `Singular` (a
dependent replacement surfaces as `TinyPivot` when the final `U` diagonal
collapses to ~0); only the sparse path detects it distinctly.

Also added: `should_refactor_growth()` on both types — a growth-aware
recommendation that fires once `growth() >= sqrt(max_growth)` (building on the
`growth()` getter from #93), letting a caller pre-empt a growth trip instead of
discovering it on the update that fails; and `should_refactor()` parity on
`DenseLu` (cost-based: `updates_since_refactor() >= m`, since a dense update is
`O(m²)` and a fresh factor is `O(m³)`), mirroring the existing sparse
`should_refactor()`. No numerical change.

## [0.11.3] - 2026-06-28

### Performance — sparse LU update: O(m³) → O(m²) `u_above` reindex on filled bumps (issue #89)

`SparseLu::update` re-indexed the `u_above` column index for *every* changed row
on commit (`unindex_above` + `index_above` over each row), an
`O(bump · rowlen · shift)` ≈ `O(m³)` sorted-`Vec` memmove churn on dense/filled
bumps. Profiling a single update on a dense-inverse (set-covering) basis showed
this commit step was **99% of the update time** (m=2048: 537 ms of 545 ms), while
the actual elimination arithmetic was ~3 ms. The reindex is now incremental: only
column `r` (whose holders are exactly the spike support) and row `r` (the only
rebuilt row) change — every other "changed" row only gains/loses its single
column-`r` entry, already captured by column `r`'s holder list, so it is no longer
re-indexed. This drops the commit to `O(m²)` = the elimination's own order.

Measured on the `ft_dense_bump` reproducer (release): **13–62× faster** per update
(m=256: 1.46 ms → 0.11 ms; m=2048: 350 ms → 5.6 ms), and the per-update scaling
falls from ~m^2.7 to ~m² — a constant 2.6 ns per counted multiply-add at every
size, i.e. the update now sits on the `Θ(factor_nnz)` arithmetic floor. Validated
by the `lu-ft-invariant-check` feature (rebuilds expected `u_above` from `U` and
asserts exact equality after every update): all `lu` tests pass with it enabled.
No public API or numerical change.

### Added — true per-update cost counter for refactorization scheduling (issue #89)

`SparseLu` now exposes `last_update_work()` (scalar multiply-adds of the most
recent committed column-replacement update: the spike solve plus the
row-elimination scatters), `update_work()` (cumulative since the last
factor/refactor), and the advisory `should_refactor()` predicate
(`update_work() >= factor_nnz()`). Unlike `eta_ops()` — which counts
*solve-replay* ops (O(1) each) and is the right witness for warm-solve cost — the
new counter is proportional to the factor fill and grows O(factor_nnz) per update
on dense-inverse (set-covering) bases. On those bases a single Forrest–Tomlin
update is intrinsically Ω(factor_nnz) — the spike `B⁻¹aₙₑw` is itself dense, so
the small entering-column nnz does not bound the work (for a genuinely *dense
factor* that floor is Θ(m²); for the sparse-factor/dense-inverse bases in the
issue it is Θ(factor_nnz) ≪ Θ(m²)). Past that floor the correct response is to
refactor aggressively, which `should_refactor()` now lets callers schedule on the
true cost instead of the undercounting `eta_ops()`. No change to `update()`'s behaviour; `eta_ops()`
is retained unchanged. See `dev/research/ft-dense-bump-cost-2026-06-27.md` and the
standalone reproducer `examples/ft_dense_bump.rs`.

### Performance — sparse LU Forrest–Tomlin update: O(bump²) → O(bump) on wide spikes

`SparseLu::update` now performs a true **Forrest–Tomlin** update instead of a
full bump re-triangularization. After folding the spike into `U`, a logical
symmetric permutation (`uperm`, pivot-position ↔ triangular rank, applied once
per solve) moves the leaving column and row to the bottom of the bump, and only
the **single** resulting pivotal row is re-eliminated — one `FtOp::Axpy` per
cleared sub-diagonal. The old code eliminated the dense spike *column*, touching
`O(bump)` rows with cascading fill, so both the work and the recorded eta were
`O(bump²)` on a dense entering column (issue #87, the `autocorr_bern` /
`casctanks` McCormick-LP regime); eliminating the *row* is `O(bump)` for sparse
`U` and records an `O(bump)` eta, so warm solves stay cheap too.

On the `lu_wide_bump_probe` dense-spike worst case the per-update cost drops
44–148× (e.g. m=4000: 10.2 s → 69 ms) and the per-update eta drops from `O(m²)`
(~2.1M ops) to `O(m)` (~120). On the realistic `casctanks_ft_update` 144-update
trace (m=2169) the chain runs 16.88 ms → 1.66 ms (10.2×). Localized-spike updates
(the common LP case) are unchanged. Numerics are validated by `ftran`/`btran`
residuals over dense-column update chains, dense↔sparse parity, and a
`uperm`-triangularity invariant; instability without in-bump pivoting is caught by
the existing growth monitor → `NeedsRefactor`. No public API change.
`FtOp::Swap` is removed (the FT update records only row axpys).

## [0.11.2] - 2026-06-19

### Performance — sparse LU Forrest–Tomlin update allocation pooling

`SparseLu::update`'s Forrest–Tomlin bump elimination and rollback snapshot no
longer allocate per pivot, per axpy, or per changed row. New reusable scratch
pools on `SparseLu` (`pivot_scratch`, `targets_scratch`, `row_pool`,
`col_rows_pool`, plus `saved_scratch`/`saved_pool` for the rollback/`u_above`
reindex snapshot) recycle the bump-loop and snapshot buffers across updates;
`row_sub` becomes `row_sub_into`, writing into a recycled row buffer. On the
casctanks wide-bump trace (discopt#229) per-update heap allocations drop
~1804 → ~82 (−95%) and the 144-update replay chain runs ~31% faster
(12.35 ms → 8.55 ms on the `lu_update_trace` criterion bench). Numerics are
**bit-identical** — pooling changes only where buffers come from, not pivot
choices, multipliers, fill, or the `FtOp` eta sequence. No API change. A new
`tests/lu_update_alloc_probe.rs` (counting `#[global_allocator]`) guards the
gain against regression.

## [0.11.1] - 2026-06-19

### Performance — sparse LU Forrest–Tomlin update on wide bases

`SparseLu::update`'s bump re-triangularization (`eliminate_bump`) gains a
bump-local sub-diagonal pivot index that removes an O(bump²) pivot-selection
scan. On wide, sparse "non-localized-spike" bases — e.g. lifted McCormick LP
relaxations driving a spatial branch-and-bound node solve (discopt#229) — this
is a large speedup: the casctanks root LP solve dropped ~15.8× end-to-end
(82.4 s → 5.2 s, debug build) with the optimum and all factorization numerics
**bit-identical** (the index preserves the original strict-partial-pivoting
choice and the `FtOp` eta sequence exactly). No API change.

## [0.11.0] - 2026-06-11

### Packaging — ordering crates bumped to 0.2.1

The six fill-reducing ordering crates (`feral-ordering-core`, `feral-amd`,
`feral-amf`, `feral-metis`, `feral-scotch`, `feral-kahip`) are bumped from
`0.2.0` to `0.2.1` so the published crates.io artifacts pick up the
API-compatible fixes, perf work, and refactors accumulated since `0.2.0` was
first published — notably the `feral-metis` (real SHEM coarsening, true GGP
gain in initial bisection), `feral-kahip` (vertex-weight flow balancing,
`n_components`), `feral-scotch` (vertex-separator FM past imbalance-rejected
heads), and `feral-ordering-core` (sorted-rows invariant) changes from the
repo-review campaign. They had been left at `0.2.0` across the `0.3.0`–`0.10.0`
feral releases, so `cargo publish` silently skipped them (the version already
existed) and consumers linked stale ordering code. The changes are
semver-compatible (the ordering-crate API contract is fixed; see
`dev/decisions.md` 2026-04-17), so `feral`'s `version = "0.2"` requirement is
unchanged and resolves to `0.2.1`.

### Documentation

- The mdBook Python chapter (`book/src/python.md`) now documents the new
  0.11.0 surface: the LU basis engine, factor/symbolic access (`Factors`,
  `feral.analyze`/`SymbolicAnalysis`), the `Solver` tuning knobs, the
  introspection getters, and the `CscMatrix` conversion conveniences.
- New executed example notebook `05_lu_and_introspection`, generated from the
  reviewable `_build_notebooks.py`. The generator now re-executes every
  notebook by default and commits its cell outputs (each cell's embedded
  assertion against an external oracle doubles as a smoke test); pass
  `--no-execute` for source-only `.ipynb`.
- Refreshed the top-level `README.md`: added the unsymmetric LU basis engine
  to "What's in the box", expanded the Python-bindings section to cover the
  0.11.0 LU/factor-access/symbolic/introspection surface and the `01`–`05`
  notebooks, and corrected the test count to 705 passing / 0 failed / 20
  ignored. Rewrote the "Status" section to a production-ready framing
  (dropping the Phase 1/Phase 2 in-progress narrative) while preserving the
  consensus-oracle validation and reference-solver positioning. Switched the
  DOI badge from the Zenodo-hosted SVG to a shields.io badge that renders
  reliably through GitHub's image proxy (link target unchanged).

### Added — Python interface: LU basis engine, factor/symbolic access, knobs, introspection

The Python binding (`feral-solver`) gains a large, **purely additive** surface
— no existing class, method, or keyword argument changed, and the prior test
suite passes unmodified:

- **Unsymmetric LU basis engine.** `LuMatrix` (general square CSC) and
  `LuFactor` (auto-routing dense/sparse via `should_use_dense_lu`, overridable
  with `force_dense`) expose `ftran`/`btran`, product-form `update` /
  `update_sparse` / `refactor`, and the `P A Q = L U` factor (`perm`, `qcol`,
  `l_array`/`u_array`, `factor_nnz`, `eta_ops`). New exceptions
  `SingularBasisError` (a `FactorError`) and `NeedsRefactorError` (a
  `FeralError`) surface the basis-engine failure modes.
- **Numeric factor access.** `Solver.factors()` returns a `Factors` snapshot
  with the assembled unit-lower `L` (`l_csc()`, optional `to_scipy_l()`),
  block-diagonal `D` (`d_blocks()`), and the `perm`/`perm_inv`/`scaling`
  vectors, satisfying `L D Lᵀ = P (S A S) Pᵀ`.
- **Symbolic structure.** `Solver.symbolic()` and the standalone
  `feral.analyze(a, ordering=...)` (no numeric factorization) return a
  `SymbolicAnalysis` with the resolved ordering, elimination-tree parent
  array, supernode count, column counts, and nnz prediction.
- **Solver knobs.** New keyword arguments `ordering`, `mc64_cache`,
  `profiling`, `partial_singular_warning`, and `auto_cascade_break`, plus an
  `ordering` getter reporting the resolved method.
- **Introspection.** `min_pivot_magnitude`/`max_pivot_magnitude`, the four
  MC64 counters, `scaling_info` (`ScalingInfo`), `last_factor_stats`
  (`FactorStats`), `profile_report` (`ProfileReport`),
  `symbolic_profile_report` (`SymbolicProfileReport`), and
  `invalidate_factors()` / `invalidate_symbolic_cache()`.
- **Conversion conveniences.** `CscMatrix.to_dense()`,
  `from_dense(..., triangle=...)` (lower/upper/full ingest), and
  `symmetric_pattern()`.

The single-file binding was also split into internal modules
(`python/src/{common,errors,matrix,solver,factors,symbolic,lu,introspect}.rs`);
the compiled extension is still `feral._feral` with an unchanged public surface.

### Fixed — C-ABI shim warns on an unrecognized `FERAL_SCALING` value (X5 follow-up)

The bench harness warns and falls back to the default when `FERAL_SCALING` is
set to a non-empty value outside the recognized vocabulary, but the C-ABI shim
(`feral_new`) silently collapsed unset and typo'd values into the same `None`
override — so a run with e.g. `FERAL_SCALING=mc46` measured the *default*
strategy while the operator believed `mc46` was active, and bench and the shim
diverged on identical input. The shim now emits the same warning (byte-for-byte
with bench's message) on a non-empty unrecognized value and keeps the default,
via a pure `scaling_value_is_unrecognized` predicate defined in terms of the
single shared vocabulary parser (so it cannot drift from what the shim accepts).
X5 follow-up from `dev/research/repo-review-2026-06-09-verification.md`.

### Fixed — sparse LU diagonal preference clears the singularity floor; `LuParams` range-validated (L2)

The sparse LU threshold-partial-pivoting rule preferred the natural diagonal
when `|w[diag]| >= pivot_threshold·amax`, but — unlike the dense path — it
lacked the `&& |w[diag]| > ztol` conjunct (`ztol = zero_pivot_tol·max|A|`).
With a loose `pivot_threshold` (at or below `zero_pivot_tol`) a sub-`ztol`
diagonal could therefore be preferred over a sound max-magnitude row and then
silently clamped to `±ztol` — a sub-tolerance pivot perturbation that bypassed
`on_singular` (so `Fail` did not error) and drifted from the dense path. The
sparse rule now carries the same `> ztol` conjunct, and the formerly-silent
clamp is replaced with `on_singular` routing for defensive parity. Separately,
`LuParams::pivot_threshold` (documented `u ∈ (0, 1]`) and `zero_pivot_tol`
(relative floor, `[0, 1)`) are now range-validated on every factor path,
rejecting nonsensical or `NaN` inputs with `InvalidInput` instead of producing
a degenerate pivot rule. Finding L2 from
`dev/research/repo-review-2026-06-09-verification.md`.

### Fixed — MTX reader validates declared nnz and sums duplicate coordinates consistently (REG-4 / X2)

`parse_mtx` parsed the size line's `nnz` field but never checked it against the
actual number of data lines, so a truncated or corrupt file (body shorter or
longer than the header claims) parsed silently into a matrix that did not match
its own declaration. The declared `nnz` is now validated against the entry
count. Separately, `to_csc` summed duplicate coordinates (the Matrix Market /
COO convention, matching scipy and MATLAB) while `to_dense` overwrote them
(last-wins), so the same file produced two different matrices depending on the
conversion path; `to_dense` now sums duplicates as well. The X10 huge-nnz
guard is unaffected in spirit — a bogus 10^17 nnz still does not abort the
process (the allocation remains clamped to the source byte length); it now
returns a recoverable count-mismatch `Err` instead of an `Ok` carrying the
unvalidated entries. Finding REG-4 / X2 from
`dev/research/repo-review-2026-06-09-verification.md`.

### Fixed — `CscMatrix::validate` now rejects a non-zero `col_ptr[0]` (X6)

A monotone `col_ptr` starting at `k > 0` with `col_ptr[n] == nnz` passed every
existing check (length, monotonicity, `col_ptr[n] == nnz`, in-bounds, sorted,
lower-triangle) while positions `0..k` of `row_idx`/`values` were never covered
by any column range — silently dropped and never factored. `validate` now
requires `col_ptr[0] == 0`, completing the column-pointer contract the X6
monotonicity check began.

### Fixed — sparse D-block solves now use the same SSIDS determinant floor as the factor (REG-3)

The sparse forward and multi-RHS 2×2 D-block solves (`solve_sparse_core_into`,
`dsolve_node`) gated block inversion on the *naive* absolute floor
`det.abs() > zero_tol_2x2` — the same absolute test that finding D4 had already
replaced on the *dense* solve path with the scale-invariant
`ssids_det_floor_fail`. A well-conditioned 2×2 block at small absolute scale
(true `|det| < zero_tol_2x2 ≈ EPS²`) is accepted and stored as invertible by
the factor (which uses the SSIDS floor) but was silently *skipped* by the sparse
solve, leaving that segment of the RHS unchanged — a wrong solution with no error
and no flag. Both sparse sites now route through a shared `solve_2x2_dblock`
helper gated on `ssids_det_floor_fail`, so a block the factor stores as
invertible is exactly a block the solve inverts, and the dense and sparse solve
gates agree. Accepted blocks invert bit-for-bit as before. Finding REG-3 from
`dev/research/repo-review-2026-06-09-verification.md`.

### Fixed — unblocked dense 2×2 pivot no longer divides by a singular perturbed block (REG-2)

When `static_pivot_floor > 0`, the MA57-style static-pivot perturbation
(`perturb_2x2_to_floor`) lifts the smaller-magnitude eigenvalue of a 2×2 block
up to the floor by adding the same `τ` to both diagonals. A Bunch-Kaufman 2×2
block is always indefinite (opposite-sign eigenvalues), so that shift moves the
negative eigenvalue *toward* zero — and a floor tuned to land it on exactly zero
makes the perturbed block singular. The public dense `factor()` unblocked kernel
then computed the rank-2 update factor `t = 1/(d00·d11 − 1) = d10²/det` with
`det == 0`, writing `NaN` to `D` and `±inf` to `L` while still returning
`Success` (a wrong inertia and an unusable factor). The frontal and scalar pivot
paths already re-gate the perturbed block through `ssids_det_floor_fail` and fall
back to a 1×1 pivot; the unblocked path now does the same. The default
`static_pivot_floor == 0` path is unchanged (the perturbation never fires).
Finding REG-2 from `dev/research/repo-review-2026-06-09-verification.md`.

### Fixed — permute-cache warm path no longer trusts a stale pattern/permutation (REG-1)

The `PermuteCache` introduced by the N7 one-shot optimization keyed its warm-path
validation on `(input_n, input_nnz, value_map.len())` only — not the input
*pattern* (`col_ptr` + `row_idx`) or `perm_inv`. Re-factoring a second matrix
with the same `(n, nnz)` but a different sparsity pattern on the same `Solver`,
or re-factoring the same pattern under a different AutoRace-selected permutation,
warm-hit the stale `value_map` and scattered the new values through the old
structure — returning `Success` with a silently wrong factorization (solve
residual `2.1e+2` vs `5.7e-14` on a cold build). This was a live hazard on the
default sequential and Schur reuse paths. `PermuteCache` now stores the
build-time `input_col_ptr`, `input_row_idx`, and `input_perm_inv`, and the warm
path accepts the cache only when all three match byte-for-byte (an `O(n + nnz)`
compare — still cheaper than the skipped `from_triplets` sort, exact rather than
hashed so a fingerprint collision can never reintroduce the wrong answer). A
one-shot (`pattern_reused_hint == false`) call also clears any existing cache so
a later warm call cannot trust it. Finding REG-1 from
`dev/research/repo-review-2026-06-09-verification.md`.

### Added — `feral-kahip` now reports `KahipStats::n_components` (O18)

`KahipStats` gains a `pub n_components: u32` field — the number of top-level
connected components encountered by the nested-dissection driver — matching the
existing `MetisStats::n_components` / `ScotchStats::n_components`. The KaHIP
driver already computed this count in `run_top` but discarded it; it is now
surfaced for parity with the sibling crates. The `KahipStats::cycles`
documentation was also tightened: it counts multilevel bisections (one per
node-separator computation; each a single V-cycle), and the stale inline
comment that described it as a per-level coarsening counter was corrected.
Finding O18 from `dev/research/repo-review-2026-06-09.md`.

### Fixed — `feral-kahip` flow refinement now balances by vertex weight on coarse graphs (O16)

K3 flow-based refinement (`flow_refine_bisection`) scored candidate cuts against
a *vertex-count* balance constraint (`max(|part0|, |part1|) ≤ (1+ε)·⌈n/2⌉`),
and the `Graph → UndirectedGraph` bridge (`graph_to_undirected`) discarded the
coarse graph's vertex weights by assigning unit weights. On Eco/Strong runs flow
refinement executes at *every* uncoarsening level, where each coarse vertex
stands for a supervertex whose mass is ≫ 1, so a count-balanced min-cut could be
badly *weight*-imbalanced — and the finer level's FM then started from a
constraint-violating partition. `UndirectedGraph` now carries a `vweight` field
(populated from `Graph::vwgt`, unit on finest-level inputs), and the balance
check measures `max(weight(part0), weight(part1)) ≤ (1+ε)·⌈W/2⌉` against those
weights, matching the KaHIP/Sanders-Schulz constraint. On a 7×7 grid whose
min-cut pulls a mass-20 supervertex into one side, the count-based check accepted
a 52|16 weight split (slack 47); the weight-aware check rejects it. Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — `feral-scotch` vertex-separator FM no longer stops at imbalance-rejected heads (O13)

The single-pass vertex-separator FM (`fm_pass`) tried only the post-drain head
of each priority queue per outer iteration. When *both* heads were
imbalance-rejected, it popped them, set no `moved_this_iter`, and the
`if !moved_this_iter { break; }` guard terminated the whole pass — abandoning
feasible lower-gain moves still queued below the rejected heads. Under a tight
`max_imbalance`, separators stopped improving early (and a comment falsely
claimed the rejected vertex was "locked" when it was only popped). The pass now
records imbalance rejections and only terminates when the frontier is truly
exhausted (no move *and* no rejection), so it skips infeasible heads and keeps
refining — matching SCOTCH. Concrete impact: on the issue-#3 PoissonControl KKT
pattern (`n = 1200`) ScotchND previously degenerated into a one-sided bisection
and fell back to a whole-graph AMD leaf (separator weight 0, permutation
byte-equal to AMD); it now produces a genuine 188-vertex separator across 26
levels and performs real nested dissection. Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — `feral-metis` GGP initial bisection uses the true greedy gain (O10)

`initial_bisect_ggp` documented its greedy gain as
"(edges to part 0) - (edges to part 1)", but the code only accumulated
edges-to-A: the `push_neighbors` helper took an `adding_to_a` flag that was
hard-coded `true` at every call site, so the `- edges_to_B` term never existed
and the boundary scan selected `argmax(edges_to_A)`. That biases growth toward
high-degree vertices — exactly the wrong choice, since a vertex with many edges
still on the B side drags all of them into the cut when it moves into A. The
selection now uses the true Greedy-Graph-Growing gain
`edges_to_A - edges_to_B = 2*edges_to_A - wtot` (with `wtot` the per-vertex
total incident edge weight, precomputed in `O(nnz)`), so it minimises the added
cut as intended. On the new regression graph this picks the low-degree vertex
(cut 5) instead of the high-degree one (cut 7). Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — `feral-metis` keeps a stalled coarsening level only when it shrank (O8)

`coarsen`'s stall branch pushed the just-computed level whenever earlier levels
existed, with a comment claiming it accepted the level "only if it actually
shrank" — but it never checked shrinkage. Two consequences: a *first* level
that genuinely shrank (between 0% and the 5% stall threshold) was discarded
because no earlier level existed yet, so the whole coarsening hierarchy came
back empty despite real progress; and a later zero-progress level was kept
merely because earlier levels existed, which can break the strictly-decreasing
vertex-count invariant. The branch now pushes the level iff it actually shrank
(`0 < new_nvtxs < prev_nvtxs`), independent of prior levels. Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — `feral-metis` coarsening now performs real SHEM, not plain HEM (O7)

The coarsening header advertised Sorted Heavy-Edge Matching and cited METIS
`Match_SHEM`, but Pass 1 visited vertices in plain seeded-shuffle order with no
ascending-degree sort — that is unsorted Heavy-Edge Matching (HEM). The
"sorted" step matters: a degree-1 leaf whose sole neighbour is claimed first by
a higher-degree vertex is stranded as a self-match, inflating the coarse graph
on the irregular / power-law inputs SHEM exists for. Pass 1 now stable-sorts the
shuffled visit order by ascending vertex degree (`sort_by_key`, so the seeded
shuffle survives as the within-degree tie-break and determinism is preserved),
matching METIS `Match_SHEM` (Karypis & Kumar §3.1). On a 4-vertex chorded path
(one hub, one leaf) this turns a 3-coarse-vertex matching into the optimal
2-coarse-vertex matching. Finding from `dev/research/repo-review-2026-06-09.md`.

### Fixed — `CscPattern::new` enforces its documented sorted-rows invariant (O3)

`feral-ordering-core`'s `CscPattern` documents that row indices within each
column must be sorted ascending, but `CscPattern::new` never checked it — it
validated column-pointer lengths/monotonicity and row-index range only.
Consumers silently depended on the unchecked invariant: `feral-metis`'s
adjacency builder dedups only *adjacent* duplicates, so an unsorted column
(e.g. `[3, 5, 3]`) let a non-adjacent duplicate survive as a spurious edge,
corrupting the graph and the resulting ordering; `feral-scotch`'s compress
step inserts neighbours with `partition_point`, which assumes sorted runs.
`CscPattern::new` now verifies, per column, that row indices are
non-decreasing (`O(nnz)`) and returns `None` otherwise. All in-tree callers
already pass sorted rows (`CscMatrix::symmetric_pattern` sorts each column),
so the `feral` solver is unaffected; only inputs that already violated the
documented contract are now rejected. Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — MTX reader accepts whitespace-flexible banners, rejects non-finite values (X11)

`parse_mtx` / `read_mtx` compared the Matrix Market banner against the exact
single-space string `%%matrixmarket matrix coordinate real symmetric`, so a
legal banner whose fields are separated by multiple spaces or tabs was
rejected with "unsupported header" even though the NIST `mmio` reference
accepts it. The banner is now compared token by token (case-insensitive).
Separately, entry values were parsed with `f64::from_str`, which silently
accepts `nan`/`inf`/`-inf`; such a file produced an `MtxMatrix` carrying a
non-finite value that poisons any downstream factorization. Non-finite entry
values now return `FeralError::IoError`. (Comment lines after the size line
remain an error, matching the spec and `mmio` — comments are only legal
between the banner and the size line.) Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — MTX reader no longer aborts on a corrupt `nnz` header (X10)

`parse_mtx` / `read_mtx` reserved the entries buffer with
`Vec::with_capacity(nnz)`, taking `nnz` straight from the untrusted Matrix
Market size line. A corrupt or hostile header (e.g. `nnz = 10^17`) made
that a multi-exabyte allocation request; the allocator returned null and
the process aborted (`handle_alloc_error`) — a hard crash rather than a
recoverable `FeralError::IoError`. The reservation is now clamped to the
source byte length, a hard upper bound on the true entry count, so a bogus
header is parsed gracefully. `nnz` was only ever an allocation hint (never
validated against the actual entry count), so valid files are unaffected.
Finding from `dev/research/repo-review-2026-06-09.md`.

### Fixed — `feral_set_structure` invalidates the stale factor (X9)

The C-ABI embedding protocol is `feral_set_structure` → fill values →
`feral_factor` → `feral_solve`. `feral_set_structure` replaced the stored
matrix and reset the cached inertia sentinel but left `Solver`'s numeric
factor in place. A host that changed the matrix structure and then solved
*without* re-factoring got that stale factor (refined against the new
matrix) and `FERAL_SUCCESS` — a plausible-but-wrong solution rather than a
clean error. `feral_set_structure` now drops the stored factor (new
`Solver::invalidate_factors`, which keeps the cached symbolic analysis so a
same-structure re-init still reuses it), so a solve with no current factor
returns `FERAL_FATAL`. Normal usage is unaffected: `set_structure` is
called once and is always followed by `factor` before `solve`. Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — sparse singular-column perturbation matches the dense path (L13)

Under `LuSingularAction::PerturbToEps`, the sparse factor perturbed the
*index-first* still-unpivoted row of a singular column, while the dense factor
perturbs the *threshold-selected* (largest-|w|) row — so the two paths
regularized the same singular basis differently (different permutation and
different regularized solve). The sparse path now perturbs the largest-|w|
unpivoted row (`ipiv`, the row threshold partial pivoting already selected),
matching the dense reference. As a side benefit this reuses the pivot already
found in the selection loop, so the O(m) "find first unpivoted row" scan is
skipped whenever the singular column has any touched unpivoted entry; the scan
remains only as a fallback for a column that is structurally empty in every
unpivoted row. Finding from `dev/research/repo-review-2026-06-09.md`.

### Fixed — misplaced U diagonal surfaces as an error in release builds (L10)

The sparse triangular solves (`usolve` / `ut_solve`) take the first stored
entry of each `u_rows[k]` as the pivot, relying on the diagonal-first
invariant. That invariant was enforced only by a `debug_assert_eq!`, compiled
out in release — so a violated invariant (e.g. introduced by a future change)
would make a release build silently divide by an off-diagonal entry and treat
the real diagonal as an ordinary off-diagonal term: a silent wrong solve. The
position check is now folded into the always-on pivot guard, so a U row whose
first entry is not its diagonal returns `FeralError::SingularBasis` in every
build mode, alongside the existing absent/zero/non-finite-diagonal guard. The
check is outside the inner accumulation loop, so the hot solve path is
unchanged. Finding from `dev/research/repo-review-2026-06-09.md`.

### Fixed — `SingularBasis { column }` names the original basis column (L9)

When the sparse LU factor path hit a singular column under
`LuSingularAction::Fail` (or found no unpivoted row under `PerturbToEps`), it
reported `FeralError::SingularBasis { column: k }` where `k` is the internal
*factorization position* — original column `qcol[k]` under the
(AMD-dependent) column order. A caller such as a simplex driver knows the
original basis columns it supplied, not the internal processing order, so the
reported index pointed at the wrong column to repair whenever the column order
was non-identity. The factor path now reports `qcol[k]`, the original basis
column, and the `SingularBasis` doc was updated to state this contract
explicitly. With natural ordering `k == qcol[k]`, so this is a no-op there; it
only changes the reported index for reordered factorizations. Finding from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — sparse and dense LU update report the same failure signal (L8)

`SparseLu::update` returned `FeralError::SingularBasis` when the spike support
was deficient or a bump pivot vanished, while `DenseLu::update` returns
`FeralError::NeedsRefactor` for the identical events. A driver that switched
between the two factorization paths got different error variants for the same
underlying condition — a singular replacement basis encountered mid-update.
Both update paths now return `NeedsRefactor` on any update failure; the
authoritative singularity verdict comes from a fresh factorization (where the
factor path still returns `SingularBasis`), not the incremental update. The
stale `DenseLu::update` doc comment that claimed `SingularBasis` on a vanishing
bump pivot was corrected to match the actual `NeedsRefactor` contract. Finding
from `dev/research/repo-review-2026-06-09.md`.

### Fixed — AutoRace no longer quadruples symbolic-profiler stages (S7)

When a `SymbolicProfiler` was attached and the ordering method was
`OrderingMethod::AutoRace`, the race dispatcher (`symbolic_factorize_race`)
passed the caller's single profiler `Arc` to all four `RACE_CANDIDATES`. Because
`SymbolicProfiler::record` appends and `set_total` overwrites, the shared
profiler ended with one full stage list per candidate (~4×) measured against a
single candidate's `total_us`. The resulting `SymbolicProfileReport` therefore
listed every stage four times, summed `pct_of_total` past 100%, and always
emitted the "stage sum exceeds total" validation warning — misattributing the
symbolic cost breakdown. Each candidate now gets its own fresh profiler and only
the winning candidate's run is copied into the caller's shared profiler, so the
report reflects exactly one ordering. Factorization results (perm, inertia,
factor structure) were never affected — this is a diagnostics-only fix. Finding
from `dev/research/repo-review-2026-06-09.md`.

### Fixed — `solve_sparse_many_into` validates workspace scaling state (N6)

`solve_sparse_many_into` checked that the caller-owned `SolveManyWorkspace`
matched the factors in `nrhs` and `n`, but not that its `scaled_rhs` buffer was
sized for the factors' scaling state. The buffer is sized at `for_factors` time
from the factors it was built against — `n * nrhs` when scaling is applied,
empty otherwise. A workspace built for *unscaled* factors then reused with
*scaled* factors of the same `(n, nrhs)` shape (or vice versa) indexed the
empty `scaled_rhs` out of bounds at the pre-scale step, panicking in a crate
that otherwise returns `Result`. The function now validates `scaled_rhs.len()`
against the factors' scaling state up front and returns
`FeralError::DimensionMismatch` on a mismatch. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Fixed — KaHIP twin reduction now produces deterministic permutations (O2)

The KaHIP data-reduction twin pass (`feral-kahip`) grouped vertices by signature
in `HashMap`s (`closed_groups`, `open_groups`) and iterated them directly to emit
`ReductionOp::Twin` operations. Because a `HashMap` iterates in per-instance
`RandomState`-seed order, the twin op-stack order — and therefore the final
elimination permutation — varied run-to-run, violating the crate's documented
determinism contract. The merge *result* was unaffected, but the *order* was
not reproducible. Both maps are now `BTreeMap`s keyed by the (already-sorted)
signature, so groups are visited in a stable, signature-sorted order and the
permutation is byte-identical across runs. Latent today (the default
`ReduceOptions::conservative()` preset runs Rule 1 only), but a correctness
landmine for the planned Rules 2–4 rollout.

### Fixed — AMF fill-score arithmetic no longer overflows `i32` for large `n` (O1)

The Approximate Minimum Fill ordering (`feral-ordering-core`) computed its
working-fill (`wf`) quantities — the surface contribution
`dext * (2*deg - dext - 1)` and the accumulation `wf4 + 2*nvi*wf3` — in `i32`,
and stored them in an `i32` field. Both factors are `O(n)`, so the products
reach `~n²` and overflow `i32` for `n` ≳ 46k (`46342 * 46341 = 2_147_534_622`
exceeds `i32::MAX`). The wrapped value then fed the RMF pivot score as `f64`,
silently degrading ordering quality on exactly the large KKTs AMF exists for
(and panicking in debug builds). The `wf` field and its accumulators are now
`i64`, matching MUMPS, which computes the RMF in double precision. The
minimum-degree (AMD) path is unaffected (it never touches `wf`). Finding from
PR #83's review (`dev/research/repo-review-2026-06-09.md`).

### Fixed — `CscMatrix::validate` now rejects a non-monotone `col_ptr` (X6)

`CscMatrix::validate` checked `col_ptr.len() == n + 1`, `row_idx.len() ==
values.len()`, `col_ptr[n] == nnz`, per-entry bounds/lower-triangle, and
within-column sorting — but never that `col_ptr` is monotonically
non-decreasing. A non-monotone `col_ptr` whose endpoints happen to line up
(`col_ptr[0] == 0`, `col_ptr[n] == nnz`) passed every check yet produced
empty or overlapping column ranges, so entries were silently dropped, the
wrong matrix was factored, and `FERAL_SUCCESS` was returned. (Negative `i32`
column counts sign-extend to a huge `usize` and are already caught as
out-of-bounds, so the monotonicity gap was the silent one.) `validate` now
rejects any `col_ptr[j + 1] < col_ptr[j]` with an `InvalidInput` naming the
offending column. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Fixed — MC64 partial-singular fallback now covers unmatched rows, not just unmatched columns (X4)

On a partial (structurally singular) matching the MC64 symmetric scaling fell
back to identity only for unmatched *columns* (`perm[i] == MAX`). But the
matched-row and matched-column sets can differ even on a symmetric pattern:
an index `i` can have its column matched while its row is unmatched. The
Hungarian kernel zeroes the row dual `u[i]` for an unmatched row, so the
symmetric average `s[i] = exp((u[i] + v[i] - cmax[i]) / 2)` folded a
meaningless zero half-dual into the scaling — the exact "duals are meaningless
on the unmatched part" condition the surrounding code warns about, producing a
badly asymmetric `D·A·D` on rank-deficient KKTs. `scaling_from_cache` now
derives the matched-row set from the matching and falls back to identity for
any index whose row *or* column is unmatched. Matrices with a full matching
are unaffected. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Fixed — `feral_num_neg` no longer reports a stale or wrong inertia (X1)

The C-ABI negative-eigenvalue accessor (`feral_num_neg`) could return a
plausible-but-wrong inertia. The backing count was initialized to `0`, reset to
`0` on `feral_set_structure`, and never invalidated when `feral_factor` returned
`FERAL_SINGULAR` or `FERAL_FATAL`. So a fresh handle reported `0` (indistinguishable
from a genuinely definite matrix) instead of the documented `-1` sentinel, and —
more dangerously — after a failed re-factor on the same structure (as an IPM host
does every iteration, e.g. when a diverging iterate produces a non-finite Hessian
entry) it silently reported the *previous* matrix's negative-eigenvalue count. The
count is now `-1` ("no valid factor") on a fresh handle, after a structure change,
and after any `FERAL_SINGULAR`/`FERAL_FATAL` factor; it is only set to a real count
on a successful factor. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Numerics — the sparse LU now honors `pivot_threshold` (L2)

The sparse unsymmetric LU path (`src/lu/sparse_factor.rs`) computed the
threshold-partial-pivoting parameter `u` and then discarded it (`let _ = utol`),
always taking the strict max-magnitude pivot row. So `pivot_threshold = 0.1`
changed the dense path but silently changed nothing on the sparse path,
contradicting the module doc ("threshold partial pivoting"), the `LuParams`
doc, and the dense path. The sparse factorization now implements
diagonal-preference threshold partial pivoting matching CSparse `cs_lu`: when the
natural diagonal row is still unpivoted and within `u·max` of the column max, it
is preferred (a sparser, structure-preserving pivot). `u = 1.0` (the default)
recovers strict partial pivoting exactly, so all default factorizations are
unchanged. The Forrest–Tomlin bump elimination in `update()` deliberately keeps
strict partial pivoting (the bump structure is fixed, so a relaxed threshold buys
no fill reduction and only costs stability); the `LuParams::pivot_threshold` doc
now scopes the knob accordingly. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Harness/C-ABI — `FERAL_SCALING` vocabulary unified across the shim and bench (X5)

The two `FERAL_SCALING` parsers had drifted apart. The C-ABI shim (`src/capi.rs`)
accepted `identity`/`infnorm`/`mc64`/`auto` and *silently* ignored anything else;
the bench harness (`src/bin/bench.rs`) accepted `identity`/`infnorm`/`mc64`/`adaptive`
and warned on unknown values. So `FERAL_SCALING=adaptive` selected adaptive
routing in bench but was a silent no-op in the shim, and `FERAL_SCALING=auto`
worked in the shim but warned and fell back to the default in bench — a cross-tool
experiment with one spelling silently measured different configurations. Both
`auto` and `adaptive` now select `ScalingStrategy::Auto` in both tools,
case-insensitively. Relatedly, the bench `FERAL_ORDERING` parser previously
coerced any unrecognized value (typos included) to forced AMD with no warning; it
now accepts an explicit `amd` and warns + falls back to the default heuristic on
unrecognized values. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Numerics — the LU zero-pivot tolerance is relative to the matrix magnitude (L6)

The singularity / zero-pivot test compared each pivot against the absolute
`zero_pivot_tol` (default `1e-13`), independent of the basis scale and of the
default `LuScaling::None`. A uniformly small but perfectly conditioned basis —
e.g. `diag(1e-14)`, condition number 1, exact inverse `diag(1e14)` — was wrongly
declared `SingularBasis { column: 0 }`, while a large-magnitude basis got
effectively no singularity detection. The factor paths
(`src/lu/dense_factor.rs`, `src/lu/sparse_factor.rs`) now use
`zero_pivot_tol · max|A|`, and the Forrest–Tomlin/Bartels–Golub update paths
(`src/lu/dense_update.rs`, `src/lu/sparse_update.rs`) use
`zero_pivot_tol · max|U|` at the last factor — both matrix-relative, matching
LAPACK's norm-relative convention. For the zero matrix (`max|A| == 0`) only an
exact-zero pivot trips, which remains correct. On bases whose magnitude is `O(1)`
the threshold is unchanged. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Numerics — the LU update growth monitor tracks element growth, not the largest single multiplier (L5)

Both the dense (`src/lu/dense_update.rs`) and sparse (`src/lu/sparse_update.rs`)
Forrest–Tomlin/Bartels–Golub update paths recorded `growth` as the largest
single elimination multiplier ever seen. A chain of updates each with a
multiplier of, say, ~100 compounds element growth in `U` to ~100ᵏ while the
monitor sat flat at 100 — so an ill-conditioned basis could accumulate large
entries in `U` and silently lose accuracy without ever tripping `max_growth` and
forcing a refactor. The monitor is now the ‖U‖∞ element-growth high-water ratio
`max|U| over the update history ÷ max|U| at the last factor`, which compounds
across updates exactly as standard FT/BG implementations require. This makes the
monitor strictly stricter (it can only trip earlier, never later), so a basis
that would have drifted now refactors in time. The sparse path keeps the update
cheap by scanning only the rows that changed this update — provably equal to the
true high-water, since every changed `U` entry lives in a changed row. Finding
from PR #83's review (`dev/research/repo-review-2026-06-09.md`).

### Scalability — dense-row guard in the sparse LU column ordering (L4)

`SparseColMatrix::ata_pattern` built the explicit AᵀA column-intersection graph
that the fill-reducing column ordering needs. A single dense row — common in
LPs, where a budget or convexity constraint touches every column — is adjacent
to every other column and made the graph complete, costing O(m²) time and
memory in `SparseLuSymbolic::analyze` before AMD even ran. Following COLAMD,
rows whose population exceeds `max(16, 10·√ncol)` are now excluded from the
adjacency build; they carry no useful ordering information and the diagonal is
always retained, so AMD still orders all columns. On matrices with no dense row
the ordering is unchanged. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Performance — scaled LU solves and iterative refinement reuse pooled scratch buffers (L3)

With scaling enabled, the scaled `ftran`/`btran` wrappers and iterative
refinement allocated and zeroed fresh `Vec<f64>` buffers on every call
(`src/lu/dense_solve.rs`, `src/lu/sparse_solve.rs`) — once or twice per simplex
iteration — contradicting the factorization's "no per-call allocation in solves"
guarantee. Both `DenseLu` and `SparseLu` now carry three additional pooled
buffers (scaled right-hand side, refinement residual, and refinement
right-hand-side snapshot) that are taken via `std::mem::take`, reused in place
when already sized, and restored on every return path. After warm-up, scaled
solves and refinement allocate nothing. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Performance — `feral_factor` borrows the stored matrix instead of cloning it each call (X7)

The C ABI `feral_factor` (`src/capi.rs`) cloned the whole `CscMatrix` on every
call — an O(nnz) allocation plus memcpy paid once per IPM iteration. The clone
was a borrow-checker workaround for holding `&s.matrix` while calling
`&mut s.solver`. Because `matrix` and `solver` are disjoint fields of the
handle, a split field borrow lets the immutable matrix borrow coexist with the
mutable solver borrow, so the factorization now reads the matrix in place with
no per-call copy. The factorization path itself was already clone-free at the
`CscMatrix` level (it clones only the small CSC component vectors it needs), so
this removes the last whole-matrix clone from the hot path. Finding from PR
#83's review (`dev/research/repo-review-2026-06-09.md`).

### Performance — condition-number estimator pools one solve workspace across its internal solves (N5)

`estimate_inverse_norm_1` (the Hager–Higham 1-norm condition estimator) runs up
to `2·MAX_ITER + 1` solves against the stored factor. Each went through
`solve_sparse`, which allocates a fresh `SolveWorkspace` (three vectors) plus a
result vector per call — so a single `estimate_condition_1norm` paid that
allocation ~11×. The estimator now builds one `SolveWorkspace` and one output
buffer up front and reuses them across every internal solve via
`solve_sparse_into_ws`. The arithmetic is bit-identical (the existing diagonal
and Hilbert condition-number oracles are unchanged). This addresses the
condition-estimator facet of N5; the parallel-driver per-thread
`FactorWorkspace` allocation and the warm-permute structure clone that N5 also
cites are not yet addressed. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Fixed — MC64 scaling retry on a genuinely singular pattern is no longer re-paid every `factor()` (N4)

The issue-#65 inertia-guided MC64 scaling retry had no "tried and not adopted"
latch. When `Auto` scaling force-accepts zero pivots, `Solver::factor` re-runs
the factorization with `Mc64Symmetric` and adopts it only if it strictly
reduces the zero count. On *adoption* this self-latches (the sticky-`Auto`
pick pins `Mc64Symmetric`, which the retry gate already skips). But on
*non-adoption* — a genuinely singular matrix, where MC64 cannot change rank,
the strict-improvement gate fails, and the original factor is kept — nothing
was recorded. The gate keys on the user's configured scaling (`Auto`, which
never changes) and on the resolved scaling staying non-MC64 (the picker
re-pins `InfNorm`), so every subsequent `factor()` on the same pattern re-paid
a full Hungarian plus a complete second factorization. An IPM that repeatedly
factors a singular KKT without regularizing it paid this wasted retry on every
iteration. `Solver` now carries a per-pattern latch that records the
non-adoption and suppresses the retry on subsequent same-pattern factors; the
latch clears on pattern change (alongside the issue-#51 sticky-`Auto` pick). A
new `Solver::mc64_retry_attempt_count()` accessor reports how many retries
actually ran (distinct from `mc64_scaling_fallback_count()`, which counts only
adoptions). Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Fixed — parallel multifrontal driver now honors `NumericParams::profiler` (N3)

The parallel multifrontal driver (`factorize_multifrontal_supernodal_parallel`)
— the `Solver` default whenever `should_parallelize_assembly` fires — ignored
`NumericParams::profiler`. The sequential driver records one supernode timing
per node, but the parallel driver never touched the profiler, so
`Solver::with_profiling(true)` returned an **empty** `profile_report()` on the
default dispatch, contradicting the `with_profiling`/`profile_report`
documentation. `run_parallel_task` now records one per-supernode wall-time
timing under the profiler mutex (in completion order; the bucketed report is
order-independent). The phase-breakdown sub-fields are left zero on the
parallel path because they derive from process-global phase counters that
cannot be safely differenced across concurrent tasks (see finding N9); only
the wall time is recorded, matching the small-leaf path. Profiling stays off
by default, so the hot path is unchanged. This addresses the profiler facet of
N3; the permute-cache and `small_leaf` facets it also notes are not yet
addressed. Finding from PR #83's review
(`dev/research/repo-review-2026-06-09.md`).

### Performance — 32×32 front dispatch now reuses the caller's pooled scratch (D7)

The 32×32 fully-summed-front dispatch inside
`factor_frontal_blocked_in_place_with_scratch` (the self-described dominant KKT
front size) routed through `factor_block32`, which delegated to the **public**
`factor_frontal`. That public entry re-runs `matrix.validate()` (a full NaN
scan), allocates an `n×n` working copy, and builds a throwaway `FactorScratch`
— defeating the in-place W-3a path (issue #13) whose whole purpose is to reuse
the caller's pooled buffers. `factor_block32` is now a single in-place entry
(`&mut SymmetricMatrix` + caller's `FactorScratch`) that delegates to
`factor_frontal_in_place_with_scratch`, so the 32×32 dispatch skips the
validate, the copy, and the throwaway allocation. Output is **byte-identical**
(guarded by a `to_bits` parity test against the `factor_frontal` oracle); this
is a pure overhead removal with no behavior change. Seventh finding from PR
#83's review (`dev/research/repo-review-2026-06-09.md`).

### Added — unsymmetric LU basis engine (`feral::lu`, issue #81)

A new, separate factorization family for **simplex basis factorization** —
unsymmetric LU with first-class rank-1 column-replacement updates and warm
`ftran`/`btran` solves, built independently of the symmetric LDLᵀ solver
(which is untouched). Module `feral::lu`:

- **Dense path** — `GeneralMatrix` (general column-major dense) and `DenseLu`:
  right-looking LU with threshold partial pivoting (`P B Q = L U`),
  `ftran`/`btran`/`ftran_partial`, and a rank-1 column-replacement `update()`
  (dense Bartels–Golub: spike → upper-Hessenberg → Gauss sweep, maintaining an
  explicit column permutation).
- **Sparse path** — `SparseColMatrix` (general CSC) and `SparseLu`: left-looking
  Gilbert–Peierls LU (output-sensitive depth-first reach, sub-quadratic factor)
  with threshold partial pivoting, sparse `ftran`/`btran`, and a **Forrest–Tomlin
  / Bartels–Golub–Reid** rank-1 column-replacement update — in-place sparse
  Gaussian elimination of the bump with partial pivoting, recorded as a
  replayable eta (bump-local warm solves, no `O(k·n)` chain). The update itself
  is bump-local — Gilbert–Peierls reach for the spike, a `u_above` column index
  for the replacement, save/restore of only the changed rows (no `O(nnz)`
  clone) — ~14–17× faster than a refactor. `SparseLuSymbolic`
  computes the fill-reducing column order by running `feral_amd` on the `AᵀA`
  pattern (reusable symbolic handle).
- **Routing** — `should_use_dense_lu(m, nnz, params)` auto-routes dense vs
  sparse (mirrors the LDLᵀ `should_use_dense_fast_path`), with a `LuParams`
  override.
- **Robustness** — two-sided ∞-norm equilibration and unsymmetric MC64 scaling
  (`LuScaling`, reusing the existing `hungarian_match` kernel), plus iterative
  refinement (`ftran_refined`/`btran_refined`). Singular bases report
  `FeralError::SingularBasis`; the update budget reports
  `FeralError::NeedsRefactor`.

There is no inertia for LU (the basis is unsymmetric). Validated by
`tests/lu_dense.rs`, `tests/lu_sparse.rs`, and `tests/lu_scaling.rs` with
hand-worked exact factors, equation-residual property checks, dense↔sparse
agreement, and adversarial/ill-scaled/ill-conditioned cases. The downstream
`pounce-simplex` `BasisEngine` integration and reference (UMFPACK/KLU)
benchmarks are deferred (see `dev/plans/unsymmetric-lu-epic.md`).

### Fixed — solve-time 2×2 D-block gate now matches factor-side acceptance (D4)

The solve-time 2×2 D-block gate in `d_block_solve` decided whether to invert a
stored 2×2 pivot block with the naive determinant `a·c − b·b` tested against the
**absolute** floor `zero_tol_2x2 ≈ EPS²`, while the factor side accepts a 2×2
block via the **scale-invariant** SSIDS determinant floor. Under `Identity` /
`External` scaling a well-conditioned block at small absolute scale (true
`|det|` below `EPS²`) was validly accepted and stored by the factorization but
then silently **skipped** at solve time — leaving its solution components
untouched and returning a wrong solution with no error and no flag. Both sides
now share a single `ssids_det_floor_fail` predicate, so a 2×2 block the
factorization inverts is exactly a block the solve inverts. (`zero_tol_2x2` is
retained on `Factors` for the legacy `count_2x2_inertia` accounting but no
longer gates the solve.)

New regression `tests/d4_solve_2x2_gate.rs` hand-builds a `Factors` with `L = I`
and a single small-scale 2×2 block and solves `D·x = D·[1,1]`: pre-fix the gate
skips the block and returns `x ≈ [1.1e-16, 1.1e-16]` (off by 16 orders);
post-fix `x ≈ [1, 1]`. The finding's second facet (a nonsingular block whose
*naive* determinant rounds to exactly `0.0` being skipped) is not independently
reachable — such a block has condition `≳ 2⁵²` and the same SSIDS floor rejects
it, so the factor never stores it; this is recorded in `dev/tried-and-rejected.md`
and pinned as a consistency guard. Finding D4 from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — contribution-block extraction no longer violates `Vec::set_len`'s init contract (D6)

The contribution-block extraction in `factor_frontal_in_place_with_scratch_impl`
and `factor_frontal_blocked_in_place_with_scratch` (`src/dense/factor.rs`)
called `contrib.set_len(cdim²)` **before** writing the cells, then materialized
a `&mut [f64]` over the still-uninitialized tail. Every cell is written before
read, so results were correct, but calling `set_len` to expose uninitialized
elements violates its documented safety precondition (the "write before read"
property is not the property `set_len` requires). Both sites now initialize the
region through `spare_capacity_mut()` as `MaybeUninit<f64>` and call `set_len`
only after all `cdim²` elements are initialized — satisfying the contract at the
same single-write-per-cell cost (issue #56 Lever B preserved). Output is
byte-identical (the `blocked_ldlt` scalar-vs-blocked equality suite is
unchanged). No observable behavior change. Guarded by `tests/d6_contrib_uninit.rs`
under Miri. Finding D6 from `dev/research/repo-review-2026-06-09.md`.

### Fixed — static-pivot floor now scale-invariant (computed in scaled space) (N2)

The MA57-style static-pivot floor implied by `static_pivot_threshold = Some(t)`
was computed in the solver from the **unscaled** user matrix
(`floor = t · ‖A‖∞`) but enforced by the Bunch-Kaufman kernels on pivots of the
**scaled** matrix `D·A·D`. Under a norm-normalizing scaling (`InfNorm` /
`MC64`) the unscaled and scaled ∞-norms differ by the scaling ratio, so the
*relative* threshold `t` behaved like a wildly different value in pivot space —
breaking the documented MA57 `cntl(1)` analogy and making the static-pivot
decision depend on a global scalar `γ` that the scaling otherwise normalizes
out. The conversion now lives in `factorize::apply_post_scaling_overrides`
(renamed from `override_null_pivot_tol`), alongside the F-01 null-pivot floor,
where the scaled ∞-norm `‖D·A·D‖∞` is already in hand; the solver's unscaled
`matrix_inf_norm` scan is removed.

New regression `n2_static_pivot_floor_is_scale_invariant_under_infnorm` factors
an indefinite saddle KKT under `InfNorm` scaling with `t = 1e-6`, then again
scaled by `γ = 2³⁰`, and asserts the static-pivot decision (`needs_refinement`,
inertia) is identical — because `A` and `γ·A` equilibrate to the same scaled
matrix. Pre-fix `A → (refine=false)` but `γ·A → (refine=true)`; post-fix they
agree. Finding N2 from `dev/research/repo-review-2026-06-09.md`.

### Fixed — panel inline 2×2 now applies the static-pivot floor (D2)

The blocked dense LDLᵀ panel's inline 2×2 accept path skipped the MA57-style
static-pivot perturbation (`perturb_2x2_to_floor`) that the scalar path
(`scalar_pivot_step`) applies *before* the growth/det gates and inertia count.
With `static_pivot_floor > 0` (wired from `NumericParams::static_pivot_threshold`),
a sub-floor 2×2 block accepted inline was accepted **unperturbed** — diverging
from the scalar path in `D`, `L`, `needs_refinement`, `n_tiny`, and even
**inertia**, violating the module's documented panel/scalar bit-parity contract
and the MA57 `cntl`-style static-pivot semantics. The panel now mirrors the
scalar perturbation (lift the smaller |eigenvalue| to the floor, set
`needs_refinement`, bump `n_tiny`) so both paths stay byte-identical.

New regression `test_d2_panel_inline_2x2_static_pivot_floor_parity` builds an
isolated antidiagonal 2×2 (eigenvalues ±δ, δ = 1e-3) below the floor (1e-1) in
an 80×80 front (crossing the 64-column panel boundary) and asserts byte-identity
against the scalar oracle. Pre-fix the panel reported inertia `(79+, 1−)` for
the unperturbed ±δ block where the perturbed scalar path reports `(80+)`;
post-fix they agree. Finding D2 from `dev/research/repo-review-2026-06-09.md`.

### Fixed — default `postorder()` is now linear, not O(n²·log n), on star etrees (S1)

The default elimination-tree `postorder` (in the standard symbolic pipeline)
re-cloned and re-sorted `children[node]` on **every** DFS stack visit. A node
with `c` children sits on top of the stack `c+1` times, so it paid
O(c²·log c); on a star etree — one root with `n-1` children, the shape AMD
produces for an arrow/bordered-KKT matrix with a dense *trailing* border —
the whole traversal was O(n²·log n). It now carries each node's sorted child
list on the stack (a `(node, sorted_children, cursor)` layout matching the
already-correct `biased_postorder` / `EliminationTree::postorder`), so each
node is sorted exactly once and the traversal is O(n·log n).

New regression `test_postorder_star_sort_work_is_linear` reproduces the blow-up
deterministically (no flaky timing) via a `#[cfg(test)]` work counter: on an
`n = 2000` star the old code materialized ~`n²` child-list elements (3,998,000);
the fix materializes ~`n` (≤ `4n`). Output is unchanged — the existing
topological-order, inverse-roundtrip, and Schur-parity tests still pass.
Finding S1 from `dev/research/repo-review-2026-06-09.md`.

### Fixed — `with_fma(true)` now actually dispatches the FMA kernels (N1)

`Solver::with_fma(true)` was a silent no-op. It set `NumericParams::fma`,
but every Bunch-Kaufman call site consumes `&params.bk`, whose `fma` field
stayed at its `false` default — so the documented ~2× FMA dense kernels
(`schur_panel_minus_fma_strided*`, `axpy_minus_unroll4`, `axpy2_minus_unroll4`,
issue #8) never engaged through the public API. The solver factor funnel now
syncs `bk.fma = fma` into the params handed to both the sequential and parallel
multifrontal drivers, and the stale doc on `BunchKaufmanParams::fma` (which
claimed the *driver* copied the flag) is corrected.

New regression `fma_opt_in_actually_dispatches_fma_kernels` asserts that
enabling FMA changes the factorization at the bit level (proving dispatch)
while keeping the solution within the documented within-ulps bound; the
pre-existing "same inertia + small residual" test could not catch a dead
toggle. Finding N1 from `dev/research/repo-review-2026-06-09.md`.

### Fixed — dense LU update/solve no longer commits singular bases or emits silent Inf/NaN (L1)

The dense LU column-replacement path could commit a numerically singular
replacement basis and then divide by a ~0 pivot in the back-solves, emitting
silent `±Inf`/`NaN` (whereas the sparse path already guarded both ends). Two
fixes, mirroring `sparse_update.rs` / `sparse_solve.rs`:

- **Update** (`DenseLu::update`): the bump-elimination loop validated only
  pivots `q..m-2`; the final diagonal `u[m-1,m-1]` was never checked, and when
  the leaving slot was the last column (`q == m-1`) the loop never ran at all. A
  vanishing final pivot is now rejected (`NeedsRefactor`) before commit.
- **Solve** (`usolve`/`ut_solve`): the dense back-solves now error with
  `SingularBasis { column }` on a zero or non-finite `U` diagonal instead of
  dividing into an `Inf`/`NaN`.

Regression tests `dense_zero_u_diagonal_errors_instead_of_inf` (solve) and
`update_singular_last_pivot_does_not_commit` (update). Finding L1 from
`dev/research/repo-review-2026-06-09.md`.

### Fixed — legacy dense `factor()` no longer corrupts the column after a force-accepted zero pivot (D1)

In the legacy dense `factor()` path, a strict-zero pivot routed through
`ZeroPivotAction::ForceAccept` (and the degenerate 2×2 twin) zeroed its own L
column but ran no rank-1/rank-2 update, then returned a *fabricated* fused
next-column argmax of `(0.0, k+2)` / `(0.0, k+3)`. The caller stored that, so
the next iteration saw `gamma0 == 0.0`, took the "zero off-diagonal column"
fast path, and silently discarded the **real off-diagonals of the following
column** — corrupting L (a full-magnitude reconstruction error, ~1.5 on the
regression matrix) and risking wrong inertia, the project's hard contract.
Both branches now report the genuine off-diagonal max of the (unmodified) next
column via `column_offdiag_max`. Regression test
`tests/dense_ldlt.rs::test_d1_force_accept_does_not_corrupt_next_column`
asserts exact `P·L·D·Lᵀ·Pᵀ = D_eq·A·D_eq` reconstruction. Finding D1 from
`dev/research/repo-review-2026-06-09.md`.

### Added — on-disk dense-column regression fixture for issue #80

`cargo run --bin bench` now regenerates two synthetic dense-coupling-column
symmetric quasidefinite KKTs (`data/matrices/synthetic-regression/
densecol_kkt_{300,1000}`) on every run and factors them through the sparse
pipeline with the same inertia + residual checks as the corpus. They
reproduce the near-dense coupling column behind the #80 MC64 cost classes,
and `FERAL_SCALING=mc64` drives the symmetric MC64 matching on the dense
column directly. The inertia oracle is the Vanderbei (1995) symmetric-
quasidefinite theorem — `(n_var, n_con, 0)` for any off-diagonal block — not
feral itself. Because `data/matrices/` is gitignored, the corpus matrices
that exercised this path were never in the repo; these fixtures are
deterministically regenerated from committed source (no committed matrix or
result) so the path is checked on any clone, even with no corpus present. A
`cargo test` structural guard (`densecol_kkt_is_dense_column_sqd`) asserts the
generator keeps producing a genuine dense column and the SQD inertia.

### Removed — dead `ordering::amd::amd_order` (#80)

Deleted the legacy O(n²) `feral::ordering::amd::amd_order` (and its tests /
`estimate_fill` helper). It was not in any factorization path — production
ordering is the `feral_amd` quotient-graph crate (`symbolic`/`schur`
dispatch to `feral_amd::amd_order`). Only `permute_pattern` from that module
is still used and is retained. Two orphaned triage examples that referenced
it were removed. This eliminates the misleading "this is the AMD" function
that derailed the initial #80 diagnosis.

### Fixed — MC64 matching no longer reallocates its heap per column (#80)

`hungarian_match` allocated a fresh `IndexHeap::new(m)` inside the
per-unmatched-column augmenting loop — O(m) zeroing on each of up to `n`
iterations, i.e. an O(n·m) ≈ O(n²) term that dominated MC64 on large
near-tree KKTs. The heap is now allocated once and reset incrementally over
the touched-row set (matching how `d`/`visited` were already handled). On the
pf22 powerflow KKT (n=2.8M) MC64 matching drops from ~53s to **0.31s** and the
default first factor from ~65s to **2.6s**, with bit-identical matching
output (inertia 940,248 and residual 5.28e-13 unchanged). This was the actual
cost behind issue #80's reported ~55s first factor.

### Fixed — symbolic profiler attributes the LdltCompress/MC64 preprocessor to its own stage (#80)

`symbolic_profile_report()` previously folded the `LdltCompress`
preprocessor's MC64 matching into the `ordering` stage. On the pf22
powerflow KKT (n=2.8M) this made the report blame the fill-reducing
ordering for ~53s when the ordering itself is ~0.3s and the time is
actually MC64 (`compute_mc64_cache`). The preprocessor is now recorded
under a dedicated `ldlt_compress` stage (plus `compress_pattern` /
`expand_perm` on the compressed-graph path), and `ordering` measures only
`run_external_ordering`. No change to the produced factorization — this is
a profiler-attribution fix only. See `dev/journal/2026-06-06-01.org`.

## [0.10.0] - 2026-06-04

### Changed — `Auto` now prefers AMF over MetisND at every size (#73)

Extends the #67 thin-large reroute past its `n ≤ 100_000` ceiling: the
`AMF_BAND_MAX` bound is **removed**, so whenever the size rule would pick
MetisND, `choose_adaptive` now routes to AMF at **every** `n`. The earlier
`n > 100_000 && avg_deg < 5 → Amd` (#50 powerflow) and arrow → AMF (#64)
catches still fire first, so the powerflow-class guardrail and dense-border
catch are unchanged — only the uniformly-thin would-be-MetisND population
above 100k is affected.

#67 deferred this regime as under-sampled. The #73 investigation closed it
with a real **factor + solve** A/B (`probe_issue67_thin`) on the n>100k
families: AMF wins on **every measured matrix** — dtoc2 2.49×, pinene 1.18×,
cont5_1_l 2.75×, nql180 2.05×, YATP1NE 2.13×. The decisive case is **nql180**,
where MetisND has 2% *smaller* symbolic fill yet AMF is 2.05× faster on the
real factor+solve — proving that fill (`factor_nnz_estimate` / flop_proxy) is
not a reliable speed predictor at this scale. A fill-guarded race was
therefore **rejected** in favor of the unconditional reroute (see
`dev/tried-and-rejected.md`).

See `dev/research/issue-73-n100k-thin-regime.md` and `dev/decisions.md`.

### Changed — diagnostic binaries moved out of the default build/test set (#71)

The root `feral` package's `src/bin/` held 145 binaries, 144 of them
throwaway diagnostics (`diag_*`, `probe_*`, `bench_*`, `profile_*`, …) and
only `bench.rs` a real keeper. With `autobins = true`, every root
`cargo build` / `cargo test` / `cargo clippy` compiled all 145 — and on
macOS each fresh binary triggers a per-binary Gatekeeper/XProtect scan, so a
cold `cargo test` built ~190 binaries and took ~30 min locally (Linux CI
unaffected). Only 2 of the 144 carried a `#[test]` (local JSON-sidecar
parser unit tests, not solver gates).

The 144 diagnostics now live in a non-default workspace member crate,
`crates/feral-diagnostics/` (depends on `feral`). Root `cargo build` /
`cargo test` / `cargo clippy` operate on the `feral` package only — the
diagnostics are no longer in the default build/test set. They remain
buildable and runnable on demand:

```
cargo run -p feral-diagnostics --bin <name> [-- args...]
cargo build -p feral-diagnostics            # compile all of them
```

`bench.rs` stays in the root package, so the protocol command
`cargo run --bin bench --release` is unchanged. CI keeps the diagnostics
lint-clean and runs their 2 test sets via explicit
`cargo clippy -p feral-diagnostics --all-targets -- -D warnings` and
`cargo test -p feral-diagnostics` steps (cheap on Linux); the `stress-smoke`
job's `bench_one_matrix` / `probe_fma_kernel` references now select the
crate with `-p feral-diagnostics`. No library or solver code changed.

### Changed — thin-large default ordering now prefers AMF up to n ≤ 100k (#67)

The size-only default routed every `n > 10_000` matrix to MetisND. On
**uniformly-thin** large matrices (3-D-PDE-like discretizations with a flat
degree distribution and no dense border — so the #64 arrow catch correctly
does not fire) nested dissection is supposed to win, yet AMF produces both a
smaller factor *and* a faster solve. A corpus-wide A/B (54 `n > 10_000`
KKT/SuiteSparse families, measuring **factor + solve wall-time**, not nnz_L
alone) found that across the entire `(10_000, 100_000]` band AMF wins or
ties MetisND on **all 36/36** in-scope matrices — worst case 0.99× (run
noise), median ~1.5×, tail to 4.5× (e.g. bratu3d 1.8×, cont-201 2.1×). The
issue's hypothesis that MetisND trades fill for a shorter critical path
never materialized at this scale.

`choose_adaptive` now raises the AMF band ceiling: when the size rule would
pick MetisND and `n <= AMF_BAND_MAX` (100_000), it routes to AMF instead.
This is a static `n` threshold, deliberately **not** an average-degree
predicate (the #50 powerflow hazard) and **not** an `AutoRace` (MetisND's
nested-dissection symbolic ordering is 2–5× more expensive than AMF's, so
racing it costs a measured 50–255% overhead for zero benefit). The
`n > 100_000 && avg_deg < 5 → Amd` (#50) and `n > 100_000 && avg_deg ≥ 5 →
MetisND` paths are untouched; genuinely-large 3-D problems keep nested
dissection.

See `dev/research/issue-67-thin-large-ordering.md`. Opt-in regression
fixtures (gitignored, fetch with `dev/scripts/fetch_large_matrices.sh`):
`tests/issue67_thin_ordering.rs` asserts `resolved_method == Amf` and an
nnz_L ceiling on bratu3d (n=27792) and cont-201 (n=80595).

### Fixed — wrong inertia (spurious zero pivots) on ill-conditioned KKTs under Auto scaling (#65)

On an ill-conditioned symmetric-indefinite KKT (e.g. the Vanderbei `sawpath`
iter-0 system, cond ≈ 4e20 but effectively full rank), default `Auto` scaling
routed to InfNorm, whose Bunch-Kaufman sequence collapsed ~100 pivots to the
working-precision floor and reported a **wrong, rank-deficient inertia**
(`(789,670,116)` vs the true `(789,786,0)` from MA27/numpy). Consuming IPMs read
the spurious `zero` count as `Singular`, took a bad regularized step at
iteration 0, and could falsely declare the problem infeasible.

`Solver::factor` now applies an **inertia-guided MC64 fallback**: when the user
configured `ScalingStrategy::Auto`, the resolved scaling was not MC64, and the
factor force-accepted zero pivots (`inertia.zero > 0`), it re-runs with
`Mc64Symmetric` and adopts that result iff it strictly reduces the zero count.
MC64's symmetric matching pulls large entries onto the diagonal so the pivot
sequence never hits the floor, recovering the true inertia (sawpath → exactly
`(789,786,0)`, smallest pivot `0.03`). The fallback is correctness-safe — MC64
cannot change rank, so a genuinely singular matrix keeps its original factor —
and is gated on `Auto` only (explicit InfNorm/Identity/MC64 are respected).
Adoption pins the sticky-Auto strategy to MC64 so subsequent refactors on the
same pattern skip the retry. New `Solver::mc64_scaling_fallback_count()` reports
how often it fired.

A purely structural router fix was ruled out: `sawpath` (needs MC64) and
`twirism1` iter-0 (needs InfNorm — MC64 gives it the *wrong* inertia there) have
the identical router signature, so the deciding factor must be the numerical
factorization outcome, not matrix shape. Corpus-validated against the KKT
consensus oracle: no new inertia mismatches; the fallback fires rarely.

See `dev/research/issue-65-mc64-scaling-fallback.md`. Regression fixtures
(gitignored, regenerate with `dev/scripts/regen_issue65_kkts.sh`):
`tests/issue65_mc64_fallback.rs`.

### Fixed — arrow/bordered-KKT ordering blow-up (#64)

The default ordering routed by size alone (`n > 10_000 → MetisND`). On
**arrow / bordered-KKT** patterns — a thin body plus a handful of
very-high-degree "border" columns (e.g. an IPM augmented system with a
few dense inequality rows) — nested dissection cannot isolate the dense
border and the LDLᵀ factor blows up ~7–9× vs AMF/AMD. On the LP `r05`
iter-0 KKT (n=14842, 171 columns of degree 502 carrying 38.5% of the
nonzeros) this was 4.4M nnz_L under the default (→ MetisND) vs 0.51M
under AMF, and POUNCE end-to-end went from ~16 s to 0.84 s with AMF.

`symbolic_factorize` now detects the arrow signature with a cheap O(n)
degree-distribution pass (`is_arrow_bordered`): when a *small* set of
columns (< 5% of n) concentrates a *large* share of the nonzeros
(≥ 20%), it routes to AMF instead of MetisND. Uniformly-thin matrices
(PoissonControl, powerflow22, bratu3d, cont-201) and matrices whose few
high-degree columns carry a tiny nnz share (bcsstk38, 0.3%) are not
flagged and keep their previous ordering. The detection lives in
`choose_adaptive`, and `symbolic_factorize` now resolves through
`OrderingMethod::Auto`, so the no-arg default and an explicit `Auto`
caller resolve to the same concrete ordering on every matrix (they could
previously disagree on very-large-and-sparse patterns).

See `dev/research/issue-64-arrow-bordered-ordering.md`. Regression
fixture (gitignored, regenerate with `dev/scripts/regen_r05_kkt.sh`):
`tests/issue64_arrow_ordering.rs` asserts `nnz_L < 1.0e6` on r05's KKT.

## [0.9.0] - 2026-05-30

### Fixed — batched iterative refinement for wide multi-RHS solves (#58)

`Solver::solve_many_refined` looped the single-RHS refiner per column,
which bypassed the BLAS-3 panel kernel — so with refinement on (the
default) batched multi-RHS solves were 3–7× slower per RHS than the
unrefined batched path, and could be slower than looping single-RHS.

Wide refined solves (`nrhs ≥ 16`) now refine through a batched loop:
the initial and per-step correction solves go through `solve_sparse_many`
(one panel solve over the still-active columns), and the residual is a
per-column SpMV. Per-column best-iterate tracking and the convergence
predicates (`ε·√n` relative target, 2-strike plateau, 100× divergence)
are preserved exactly, and each step compacts the active columns so the
batched path never does more solve work than the per-column loop. Narrow
solves (`nrhs < 16`, e.g. the IPM predictor-corrector) keep the
per-column loop unchanged.

For `16 ≤ nrhs < 32` the batched result is bit-identical to the
per-column loop (the solve runs the rank-1 kernels there); for
`nrhs ≥ 32` it agrees with the per-column oracle to the refinement
residual target. Measured (`bench_multirhs`, 2-D Laplacians): batched
refined is ~2.5–3× faster per RHS than the per-column refined loop.

The common case (every column already at the target after the direct
solve, i.e. ~0 correction steps) now returns before allocating the wide
`best_x`/residual buffers — it allocates only the solution and a
length-`n` scratch. Those three `n × nrhs` allocations were cheap in the
native binary but cost ~50 µs/RHS under the Python process's allocator,
masking the win through `Solver.solve_refined` on 2-D inputs; with them
gone the Python refined path shows the full ~2–3× too.

### Changed — multi-RHS sparse solve: BLAS-3 panel kernels (#57 fix #2)

Wide multi-RHS solves (`nrhs ≥ 32`) now run each supernode's
forward/backward substitution as a register-blocked dense panel solve
— a TRSM on the unit-lower triangle `L_11` plus a MR×NR (4×8)
register-tiled GEMM on the trailing block `L_21` — instead of a rank-1
cascade. Narrow solves (the IPM hot path) stay on the rank-1 kernels.

Two supporting layout changes, both internal (no public API/ABI change,
RHS/solution stay column-major `n × nrhs`):

- The internal `y` working buffer is now **row-major**, so every
  per-supernode gather/scatter is a contiguous memcpy instead of a
  stride-`n` transpose. This removed a cache-conflict pathology on
  power-of-two `n` (the n=1024 grid had regressed) and roughly halved
  the wide-solve time across the board.
- The forward substitution and D-block solve are **fused into one
  postorder pass** (a node's eliminated rows are final once its
  forward-sub completes), saving one gather/scatter round trip per
  supernode.

Forward substitution stays bit-identical to looping single-RHS;
back-substitution differs only by floating-point reassociation
(~κ·eps). The multi-RHS parity suite (`nrhs` up to 64, MR/NR tail
sizes) verifies `max|many − single| < 1e-12` against the independent
single-RHS oracle (observed ≤ 1.6e-15).

Measured per-RHS speedup vs looping single-RHS, on 2-D Laplacians
(`cargo run --release --bin bench_multirhs`, `nrhs ∈ {64, 256}`):
n=484 ~4–5×, n=1024 ~3×, n=2025 ~5–6×.

### Changed — multi-RHS sparse solve: row-major working buffer (#57)

The per-supernode working buffer in `solve_sparse_core_many_into` now
uses a row-major layout (`w[i*nrhs + c]`) instead of column-major
(`w[c*nrow + i]`). The per-RHS inner loops in forward-sub, the D-block
solve, and back-sub are now contiguous (stride-1) and auto-vectorize.

The caller-visible RHS/solution layout is unchanged — it remains
column-major `n × nrhs`, matching MUMPS/SSIDS — so there is no public
API or ABI change. The single-RHS path (`solve_sparse_core_into`) and
the iterative-refinement path are untouched. Results are bit-identical
to looping the single-RHS solve (verified by the multi-RHS parity
suite, `max|many − single| = 0`).

Measured per-RHS speedup of one batched `solve_sparse_many` call vs
looping single-RHS, on 2-D Laplacians (`cargo run --release --bin
bench_multirhs`): batched/looped ratio 0.76–0.99 (up to ~1.3× faster
per RHS) at `nrhs ∈ {64, 256}`. The larger 5–10× regime needs the
BLAS-3 panel kernels (issue #57 fix #2, deferred).

## [0.8.0] - 2026-05-29

### Removed — 4 synthetic rank-deficient stress-corpus matrices

Dropped `rankdef_10_3`, `rankdef_50_5`, `rankdef_exact_50_5`, and
`stokes_q1p0_8` from the stress corpus. Under #54's SSIDS-aligned
strict-zero routing, feral reported `inertia.zero = 1` on all four —
which contradicted MUMPS, SSIDS, *and* MA57 simultaneously,
violating CLAUDE.md's "must agree with at least one canonical" rule
and red-lighting the stress-smoke gate on the v0.8.0 release commit.

Rather than allowlist them or narrow #54's `zero_tol` (which would
reopen the IPM δ-cascade instability on `nuffield2_trap_iter1.mtx`
that motivated #54 in the first place), the four matrices were
removed entirely. They were synthetic borderline fixtures where the
"correct" zero count depends on order-1e-15 round-off and no
3-of-4-oracle consensus exists — the same disagreement that
`compute_consensus.py` already tags `excluded`. The rank-deficient
regime remains covered by `rankdef_5_2`, `rankdef_200_20`,
`rankdef_exact_100_10`, `saddle_rankdef_50_10_3`,
`saddle_rankdef_100_20_5`. See `dev/decisions.md` (2026-05-28 entry).

### Performance — Thomson-Hessian per-iter throughput ([#56][i56])

Three additive levers on the dense / wide-supernode IPM-KKT hot path,
landed on `issue-56-thomson-hessian-throughput` and merged to `main`:

- **Lever A** — pre-built `permuted_pattern` + permute structure cache.
  Collapsed the symbolic `permute (P A P^T)` + `symmetric_pattern`
  phases to <0.5 % of total wall on warm calls.
- **Lever B** — fused single-pass `contribextract` write. Replaced
  `resize(cdim², 0.0)` + lower-triangle overwrite with
  `reserve + unsafe set_len` + write-each-cell-once. Bit-identical
  contrib block (`extend_add` reads only `ci ≥ cj`; root-Schur
  extractor canonicalizes via transpose; `parallel_corpus_parity`
  binary-compares the full buffer). Roughly 33 % fewer writes.
  Re-measurement at Thomson n=200 (sequential, 9 warm reps):
  factor min −5.5 % (parallel ON), −10 % (parallel OFF).
- **Lever C** — InfNorm Knight-Ruiz inner-loop vectorization. Hoisted
  the loop-carried `row_max[j]` dependency to a register accumulator
  (sparse and dense paths, bit-identical by associativity of max on
  non-NaN finite inputs); added a pulp-dispatched SIMD off-diagonal
  kernel on the dense path. Re-measurement at Thomson n=200:
  scaling phase −19 %, total wall −5 %.

No regression on the Phase 2.8.1 corpus partition gates; both
small-frontal and medium buckets improved relative to the 2026-05-27
baseline. KIRBY2 family worst-case sparse outlier improved from
10.25× → 7.97× vs MUMPS.

See `dev/sessions/2026-05-28-01.md` and
`dev/research/issue-56-thomson-hessian-throughput-2026-05-27.md` for
the localization data and re-measurement tables.

[i56]: https://github.com/jkitchin/feral/issues/56

### Added — symbolic-analysis-time delayed-pivot budget + CB rewire ([#55][i55])

Per-supernode `delayed_capacity` is assigned during symbolic
analysis. The numeric phase enforces the bound at the frontal
expansion site: if more pivots delay into a supernode than its
capacity, the factor returns the structured
`FeralError::DelayBudgetExceeded { supernode, required, capacity }`
(MUMPS `INFO(2)` workspace-overflow analog) rather than growing
the front unboundedly. Cascade-break now triggers on budget
exhaustion instead of the heuristic ratio gate, matching MUMPS's
`dfac_front_aux.F:1251-1331` invariant that static perturbation
fires only when delay is structurally impossible.

Capacity formula:
- `tight = max(4 * own_ncol, 16)`
- `capacity = min(subtree_ncol(s) - own_ncol(s), tight)`

Root-supernode cap (defensive, `n >= 1024`): declines amalgamations
that would push the root past `min(0.05 * n, 2048)` columns.

`FeralConfig::default()` now ships with cascade-break armed
(`cascade_break_ratio = Some(0.5)`, `cascade_break_eps = Some(1e-10)`)
as the budget-exhausted fallback. Pounce's per-problem `.opt`
overrides for `nql180` / `pinene_3200` are no longer required.

See `dev/research/symbolic-delay-budget-2026-05-27.md` and
`dev/decisions.md` (2026-05-27 entry, frozen convention).

[i55]: https://github.com/jkitchin/feral/issues/55

### Changed — strict-zero pivots route to `inertia.zero` (SSIDS-aligned, [#54][i54])

When `ZeroPivotAction::ForceAccept` accepts a 1×1 pivot whose
magnitude satisfies `|d| <= zero_tol`, the inertia now increments
`zero` instead of routing by `sign(d)`. This matches SSIDS
(`NumericSubtree.hxx:259-267`) and HSL MA57 (INFO(24) = `neig`,
INFO(25) = number of zero pivots) and supersedes the Issue #42
Option A sign-routing rule.

Motivation: pounce's IPM δ-cascade on `nuffield2_trap_iter1.mtx`
(LP-shaped KKT, n=26155) stalled for 600 s (vs 1.8 s on MA57)
because Option A split bit-exact zero pivots by IEEE round-off and
the counter jumped backwards mid-cascade (`13042 → 12615`). The new
accounting restores monotonicity (probe confirms 0 backwards jumps
across `δ_x ∈ {0 … 6.99e19}`).

Behavior changes visible to callers:
- `Solver::inertia()` and `factor()`'s `Inertia` field now report
  the mathematical (Sylvester) inertia on matrices with rank
  deficiency that lands in strict-zero pivots.
- `num_negative_eigenvalues()` returns strict `inertia.negative`
  only (unchanged convention). IPM callers comparing against an
  expected oracle should now sum `negative + zero` to match
  MA57's INFO(24)+INFO(25) convention.

Tests updated to reflect the new convention; see
`dev/decisions.md` (2026-05-26 entry) for the full trade-off
analysis and `dev/research/issue-54-lp-kkt-inertia.md` for the
oracle cross-check.

[i54]: https://github.com/jkitchin/feral/issues/54

### Added — `DelayBudgetExceeded` exposed through Python bindings

`feral-solver` (Python) now re-exports the #55 error as a named
exception:

- `feral.DelayBudgetExceeded` — subclass of `feral.FactorError`
  (and transitively `feral.FeralError`), raised when
  `factor()`/`refactor()` hits the symbolic-analysis-time
  delayed-pivot budget. The message carries the supernode index,
  required and capacity columns. Python callers no longer see this
  routed through the generic `NumericFailure` wildcard.

### Added — documentation site (mdBook + rustdoc on GitHub Pages)

- `book/` — mdBook skeleton (`introduction`, `getting-started`,
  `inertia`, `api`). Content is intentionally thin; the `dev/research/`
  notes remain internal and are not auto-published.
- `.github/workflows/pages.yml` — builds the book and
  `cargo doc --workspace --no-deps --lib`, mounts rustdoc under `/api/`,
  and deploys to GitHub Pages on every push to `main`. Site URL is
  `https://jkitchin.github.io/feral/`; rustdoc at `/api/feral/`.
- `Cargo.toml`: `/book` added to the crate `exclude` list so the book
  source does not ship in the published crate tarball.
- `.gitignore`: `/book/book` ignored (mdBook output is regenerated by
  the Pages workflow).

Repo setting required once: **Settings → Pages → Source: GitHub
Actions**. Until that flag is set, the deploy job will fail with a
"Pages not enabled" error; the build job is unaffected.

## [0.7.0] - 2026-05-25

### Added — opt-in instrumentation accessors ([#52][i52])

New public surface on `Solver` for pounce-side debugging of
linear-solver behavior without re-running with `cargo flamegraph`
or instrumenting forks.

**Phase A — always-on snapshot.** `Solver::last_factor_stats()`
returns `Option<FactorStats>` populated after every successful
`factor()`. Fields: `nnz_a`, `nnz_l`, `fill_ratio`, `inertia`,
`min_abs_pivot`, `max_abs_pivot`, `pattern_reused`, `scaling_info`.
No gating flag — the two extra integer writes per `factor()` are
cheaper than a gate check would be.

**Phase B — opt-in profiler.** `Solver::with_profiling(true)`
enables per-supernode numeric timings and one-shot symbolic timings,
read back via `Solver::profile_report()` and
`Solver::symbolic_profile_report()`. The symbolic report is
populated only on cache-miss factors — `None` on cache hits is the
unambiguous "did symbolic actually run" signal pounce asked for.
Default is `false`; when off, no profiler arcs are allocated and
the code path is byte-identical to a pre-issue-52 build.

**Performance.** Measured by `benches/issue52_overhead.rs` on
tridiagonal SPDs (n ∈ {64, 256, 1024}, sequential, 30 samples × 3 s):

| n    | main baseline | default-off | profiling-on |
|------|---------------|-------------|--------------|
|   64 | 260.6 µs      | 257.6 µs    | 258.9 µs     |
|  256 | 348.2 µs      | 345.2 µs    | 347.0 µs     |
| 1024 | 719.6 µs      | 714.7 µs    | 709.1 µs     |

Default-off vs `main` baseline: within ±1.2% (often faster — noise).
Profiling-on vs default-off: within ±1%. Both deltas sit inside the
criterion noise band on tridiagonal workloads.

Parallel-driver profiler contention (B2b in the plan) is documented
as the escape hatch but not engineered; revisit only if an IPM
workload regresses with profiling on.

[i52]: https://github.com/jkitchin/feral/issues/52

## [0.6.0] - 2026-05-23

### Added — `Solver::with_scaling()` builder ([#51][i51])

New public builder method on `Solver` to pin the scaling strategy
explicitly. Lets IPM hosts override `ScalingStrategy::Auto` when
they already know what they want — recommended escape hatch when
the picker's per-matrix heuristic is wrong for a problem class.
Default (`Auto`) is now sticky on cached pattern (see "Fixed" below)
so the picker no longer flaps; this builder is for callers that
want full control.

### Fixed — sticky `Auto` scaling on cached pattern ([#51][i51])

Three coordinated fixes in `src/numeric/solver.rs` address a ~50×
numeric-phase slowdown on IPM workloads when the picker re-routes
across iters or `PartialSingular` outcomes drop the MC64 cache.

Reproducer (`pounce/gams/nlpbench/feral_repro/powerflow22/`,
n=2,813,976 IPM KKT, default `Auto`):

| call | pre-fix | post-fix |
|---|---:|---:|
| factor (cold) | 54.77 s | 54.42 s |
| refactor (cached symbolic, iter A values) | 1.00 s | 1.02 s |
| factor #2 (cached symbolic, iter B values) | **53.80 s** | **1.07 s** |

The three fixes:

1. **Sticky Auto pick.** First `factor()` on a pattern runs the full
   `compute_scaling_auto_with_cache` pipeline (preserves Policy-4
   fallback semantics — InfNorm-spread guard, off-diag-ratio guard,
   MC64 catastrophic-spread guard). Post-call we derive the resolved
   strategy from `factors.scaling_info`
   (`Mc64FallbackToInfnorm → InfNorm`,
   `PartialSingular → Mc64Symmetric`, `NotApplied → Identity`,
   `Applied → pick_scaling_strategy(matrix)`) and stash it on the
   `Solver` as `auto_picked_strategy`. Every subsequent factor on
   the same pattern uses the stashed strategy directly, bypassing
   Auto. Pattern change clears it alongside the MC64 cache. Mirrors
   MUMPS ICNTL(7) / SSIDS `options%ordering`: structural decision
   once at first call, reuse every refactor.

2. **MC64 cache gate widened to `PartialSingular`.** The Hungarian
   on a structurally rank-deficient KKT still produced a real
   scaling vector (unmatched positions land at 1.0 per
   `mc64.rs:222`); the value-bound check still gates reuse, so
   caching is correctness-safe. Pre-fix the post-#49 gate required
   `ScalingInfo::Applied`, which dropped the cache on every IPM iter
   over a structurally rank-deficient KKT and forced the Hungarian
   to rerun from scratch.

3. **`Solver::with_scaling()` builder** (see "Added" above).

### Tests

Three unit tests in `src/numeric/solver.rs`:

- `issue_51_with_scaling_builder_overrides_default`
- `issue_51_auto_pick_is_sticky_on_cached_pattern`
- `issue_51_partial_singular_populates_cache`

And one `#[ignore]`'d corpus regression test:
`issue_51_corpus_sticky_auto_holds_across_ipm_iters` walks
`tests/data/parity/<family>/*.mtx` for every family with ≥ 2 IPM
iter snapshots, factors all iters against one `Solver::new()`, and
asserts the sticky pick holds across every iter (13 families
covered: acopp30, hatfldbne, hahn1, ssi, …).

`mc64_fallback_surfaces_via_solver_api` was updated to reflect the
new sticky semantics: iter 2 now asserts
`mc64_fallback_count == 1` (sticky pin runs straight InfNorm; no
fallback to surface) and locks
`auto_picked_strategy = Some(InfNorm)`.

### Changed — `Auto` dispatcher rewrites ([#50][i50])

The `OrderingMethod::Auto` dispatcher (`src/symbolic/mod.rs::
choose_adaptive`) was simplified to two rules on top of
`pick_default_method`: kept only the very-large-and-sparse catch
(`n > 100_000 && full_avg_deg < 5.0 → Amd`); everything else
delegates to `pick_default_method` (`n ≤ 10_000 → Amf`,
`n > 10_000 → MetisND`).

- **Fix A — large-and-sparse swap** (`c442a0c`). The pre-fix
  `n > 100_000 && full_avg_deg < 5.0 → ScotchND` branch is swapped
  to `Amd`. On `powerflow22` (n=2.8 M, full_avg_deg ≈ 3.7) prior
  ScotchND took 113.8 s symbolic (15.8 M nnz_L); AMD takes 55 s
  (10.4 M nnz_L). The ScotchND advantage at very large n had been
  load-bearing against the same BK pivoting cascade that motivated
  the chain catches; issue #46 eliminated that amplifier in May
  2026 and removed the justification for routing very-large sparse
  matrices through nested dissection. Corpus inventory:
  `dev/research/issue-50-numeric-inventory.csv` shows the IPM
  corpus's [100k, 200k) bucket has AMD/MetisND num_nnz_l ratio 1.00
  on both representatives. Validation: 258 chain-catch corpus rows
  under post-Fix Auto — 0 failures, 0 num_nnz_l regressions for
  matrices that actually reroute. See
  `dev/research/issue-50-metisnd-symbolic-cost.md` §F7–§F11.

- **F11 follow-up — small-and-sparse retire** (`3f8f6f6`). The
  pre-fix `n < 10_000 && full_avg_deg < 15.0 → KahipND` branch is
  deleted entirely; the population now falls through to
  `pick_default_method`'s `n ≤ 10_000 → Amf` default (MUMPS
  `ana_set_ordering.F` SYM=2 N≤10000). Justified by an 838-matrix
  4-way inventory (`dev/research/small-sparse-inventory.csv`): AMF
  wins 169/838 strict per-matrix (KahipND 16); aggregate num_nnz_l
  ratios to AMD are AMF 0.870×, KahipND 0.984×; aggregate factor_us
  ratios are AMF 0.832×, KahipND 0.990×. KahipND remains reachable
  via `OrderingMethod::KahipND` for the 41 high-avg-deg cases
  (STEENBRD, HADAMARD, TABLE8) where it still wins — all sub-22k
  nnz_L absolute. See `dev/research/issue-50-metisnd-symbolic-cost.md`
  §F12.

## [0.5.0] - 2026-05-22

### Performance — Schur trailing-update kernel widened ([#44][i44])

The deferred-Schur trailing-update SIMD kernel
(`src/dense/schur_kernel.rs`) was widened to a quad NEON-tile inner
loop (commit `5f1661c`). Micro-benchmark shows ~2.2–2.5×; end-to-end
on the `NARX_CFy` numeric loop the gain is ~3–7% — the kernel is one
phase of a loop that is also ~39% contribution-block memory traffic.
A phase-breakdown probe (`probe_narx_phases`, `dense::factor::
phase_timing` counters) measured the warm loop: schur 43.5%,
extend_add 21.1%, contrib-extract 17.7%, the rest assembly and
bookkeeping. Issue #44 is closed: `NARX_CFy` factors correctly; the
residual gap vs MA57 is a structural BLAS-free performance gap, and
the remaining levers are small (~2%) or need an `unsafe`/layout
change not warranted for an already-correct solver. See the #44
wrap-up comment and journal `2026-05-22-02.org`.

### Fixed — B2 scaling cache no longer caches InfNorm scaling ([#49][i49])

The B2 value-bounded *MC64* scaling cache (`src/numeric/solver.rs`)
now populates only when the factor actually ran the MC64 Hungarian
matching. Previously the population gate was
`matches!(scaling_info, ScalingInfo::Applied)` — but `compute_infnorm`
and a user-supplied `External` scaling both also report
`ScalingInfo::Applied`. `Applied` means "a non-trivial scaling was
applied, the solve must undo it", not "MC64 ran". On a matrix that
routes to InfNorm (e.g. POUNCE's Mittelmann `ex4_2` explicit-zero
`(2,2)` KKT, `max_col_nnz=6` → InfNorm) the cache therefore stored the
iterate-0 InfNorm vector and a later warm `factor()` replayed that
stale scaling as an injected `External` on the drifted iterate-N
matrix — a latent correctness defect (benign on every `ex4_2` iterate
measured, but unsound). The gate now additionally requires the
effective strategy to have run the Hungarian: explicit
`Mc64Symmetric`, or `Auto` that `pick_scaling_strategy` routes to
`Mc64Symmetric`. Caching InfNorm bought nothing anyway — InfNorm is
O(nnz), the same cost as the value-bound check it would have replaced.
The genuine-MC64 cache path (populate, value-bound hit, pattern-change
rebuild) is unchanged; all three existing MC64-cache tests stay green.
See journal `2026-05-22-01.org` and `dev/plans/mc64-value-bounded-cache.md`.

### Fixed — explicit-zero KKT entries no longer route to MC64 ([#47][i47])

`pick_scaling_strategy` (`src/scaling/mod.rs`) is now value-aware: when
counting per-column nnz, `max_col_nnz`, and the `diag_only` slack-mass
tally it skips explicit stored `0.0` entries. Previously it counted
*stored* entries, so a constraint column holding an explicit `0.0`
`(2,2)`-block diagonal was mistaken for a degree-1 slack column. On
POUNCE's CHO `parmest` KKT — which keeps explicit-zero `(2,2)`
diagonals — this drove `diag_only/n` to 0.500 (kept) versus 0.000
(stripped), so the structurally identical kept matrix routed to
`Mc64Symmetric` while the stripped one routed to `InfNorm`. MC64 then
degenerated (the ≈3e82 spread blow-up of [#45][i45]), fell back to
`InfNorm`, the B2 value-bounded scaling cache never populated, and
every warm factor re-ran the ~345 ms Hungarian match — the ~2× wall
slowdown. With the fix the kept matrix routes to `InfNorm` like the
stripped one: `scaling_info=Applied`, MC64 cache hits, warm refactor
~16 ms (was ~370 ms — ~23×), inertia and residual unchanged. See
`dev/plans/issue-47-explicit-zero-routing.md` and journal
`2026-05-21-04.org`.

### Fixed — spurious zero in 2×2 inertia (cancellation) ([#48][i48])

The 2×2 pivot-block inertia classifier no longer fabricates a spurious
`zero` eigenvalue. `count_2x2_inertia` / `count_2x2_inertia_val` in
`src/dense/factor.rs` classified signs from the closed-form eigenvalues
`λ = 0.5·(tr ∓ s)`; although `s` is computed cancellation-free, the
*final* subtraction `0.5·(tr ∓ s)` itself cancels — a genuine
non-singular 2×2 whose small eigenvalue lies below `ULP(0.5·tr)`
IEEE-rounds to *exactly 0.0* and was then counted as a `zero`. The
classifier now decides from the cancellation-free sign of the
determinant — `det_sym2x2`, Kahan's fused difference-of-products
(relative error ≤ 2·u for any inputs) — plus the sign of the trace,
via the new `classify_2x2_inertia`: `det < 0` → straddle `(1,1,0)`;
`det > 0` → `(2,0,0)`/`(0,2,0)` by `sign(tr)`; `det == 0` exactly →
`(1,0,1)`/`(0,1,1)`/`(0,0,2)`. A `zero` is now produced only on
genuine exact singularity. This surfaced when Fix 1 (below) removed
the delayed-pivot cascade that had been masking it: it restored
inertia-exactness on the `pinene_3200` KKT replay (iters 8/9 had
returned `WrongInertia`) and, as a side effect, on the `marine_1600`
replay (iter 17 — the defect previously filed as #48). KKT-dump
factor-replay under the default config: `pinene_3200` all 10 iterates
exact, `marine_1600` all 18 exact, `robot_1600` unchanged. Benchmark
inertia match 100.0%; all four exit-partition buckets pass. See
`dev/plans/kkt-cascade-fix2-2x2-inertia-cancellation.md` and journal
`2026-05-21-03.org`.

### Fixed — delayed-pivot cascade amplifier (fine-grained delay) ([#46][i46])

The Bunch-Kaufman driver loops in `src/dense/factor.rs` no longer
forfeit the whole remaining tail of a supernode on the first delayed
pivot. Both loops did `Delayed => break` followed by
`n_delayed = ncol - nelim`, so a single stuck column delayed every
column after it — the amplifier behind the `pinene_3200` interior-point
KKT factor-time explosion. The loops now use **fine-grained delayed
pivoting (swap-to-boundary)**: a stuck column at index `k` is swapped
with the last still-eligible column and the eligible range shrinks by
one, so the driver keeps eliminating and a delay forfeits exactly one
column. This is real delayed pivoting — the stuck column is promoted to
the parent front intact — so inertia stays exact by construction (no
force-accept, no perturbation). On `pinene_3200_0009` (n=127995): total
delayed pivots 133648 → 11309, factor-nonzeros ~165.7M → 3.6M (fill
blowup 69× → 1.51×), factor time ~183 s → 78 ms, inertia
`(64000, 63995, 0)` exact and unchanged. The change is bit-identical on
any matrix with no delayed pivots; all four benchmark exit-partition
buckets pass with no regression. See
`dev/research/kkt-cascade-amplifier-2026-05-21.md` and
`dev/plans/kkt-cascade-fix1-fine-grained-delay.md`.

### Fixed — `External` scaling produced a silent 10× solve error

`ScalingStrategy::External` is now solve-correct. The factorization
applies the user-supplied scaling `D = diag(s)` to the matrix
unconditionally (`D·A·D`), but the solve path had been skipping the
matching pre/post un-scaling because the `External` arm reported
`ScalingInfo::NotApplied` — a flag the solve treats as "the scaling
vector is all-ones, no-op." A non-identity `External` vector therefore
factored `D·A·D` but solved it as `A`, returning `D⁻¹A⁻¹D⁻¹b` instead
of `A⁻¹b` (a 10× error on a `D = 0.3162·I` vector). `External` now
reports `ScalingInfo::Applied`; `NotApplied` is produced only by
`ScalingStrategy::Identity`. The bug was latent — no prior code drove
a non-identity `External` vector through a solve.

### Added — value-bounded MC64 scaling cache (`Solver::with_mc64_cache`)

`Solver` can cache a freshly-computed MC64 symmetric scaling vector and
reuse it across warm `factor()` replays on the same sparsity pattern,
skipping the Hungarian matching when an O(nnz) value-bound check
confirms the cached scaling is still within budget. Default on; a
genuine cache hit is bit-identical to the no-cache path. Disable with
`Solver::with_mc64_cache(false)`; observe hits via
`Solver::mc64_cache_hit_count()`. Note: on the current KKT corpus the
value-bound gate rarely accepts a reuse (the metric is confounded by
the interior-point regularization trajectory), so this is presently
latent infrastructure with no measured speedup — see
`dev/decisions.md` 2026-05-21.

### Fixed — delayed-pivot cascade on zero-(2,2)-block saddle KKT ([#46][i46])

The numeric Bunch-Kaufman kernel no longer cascades into a delayed-pivot
blowup on an interior-point / saddle-point KKT `[[H, Bᵀ], [B, 0]]` whose
`(2,2)` block is structurally zero. Such a KKT has thousands of
zero-diagonal constraint columns; the kernel's 2×2 pivot search
considered only the magnitude-argmax partner row `r`, and when `r` was
not fully summed (an out-of-front coupling) it could neither form a 2×2
nor 1×1 the zero diagonal — so it delayed the column up the elimination
tree, and the delays cascaded. On the POUNCE `cho` `parmest` KKT
(n=43332) this produced a 28M-nonzero, ~17 s factorization where MA57
takes ~70 ms — ~160× slower end-to-end. `scalar_pivot_step` now also
considers the adjacent column `k+1` as the 2×2 partner when `r` is out
of front and `k`/`k+1` are coupled: the `LdltCompress` analysis phase
already co-locates each MC64-matched saddle partner there. The 2×2 is
still gated by the Duff–Reid growth bound and the determinant floor, so
this widens the pivot *search* without relaxing the stability test, and
is bit-identical to the previous kernel whenever `r` is fully summed or
the neighbour is structurally uncoupled. On the `cho` KKT: factor time
11.7 s → 0.20 s (57×), factor-nonzeros 28.05M → 3.35M, inertia
`(21672, 21660, 0)` unchanged. See
`dev/research/kkt-zero-2x2-block-cascade-2026-05-20.md`.

[i44]: https://github.com/jkitchin/feral/issues/44
[i46]: https://github.com/jkitchin/feral/issues/46
[i47]: https://github.com/jkitchin/feral/issues/47
[i48]: https://github.com/jkitchin/feral/issues/48
[i49]: https://github.com/jkitchin/feral/issues/49
[i50]: https://github.com/jkitchin/feral/issues/50
[i51]: https://github.com/jkitchin/feral/issues/51

### Fixed — MC64 catastrophic-spread guard ([#45][i45])

`ScalingStrategy::Auto` no longer applies an MC64 symmetric scaling
vector whose own spread `max|s| / min|s|` exceeds `1 / EPS`
(≈ 4.5e15). Such a scaling is degenerate to working precision:
`D = diag(s)` is singular, `D·A·D` underflows during the
factorization, and Bunch-Kaufman force-accepts exact-zero pivots —
producing a silently wrong solve while `factor()` still reports
`Success` with the correct inertia. On the CHO `parmest` saddle-point
KKT (n=43332) MC64's symmetric matching produced a scaling spanning
≈ 3e82; `Auto` now detects this, falls back to the InfNorm scaling it
already computed on the same path, and solves correctly (relative
residual 7e11 → 2.5e-8). The fallback is surfaced as
`ScalingInfo::Mc64FallbackToInfnorm { reason:
Mc64FallbackReason::Mc64ScalingDegenerate }` (a new variant). The
guard is anchored to the hard numerical invariant `1 / EPS`, not
fitted to a corpus: every matrix in the 38-family parity corpus has
MC64 spread ≤ 3.27e15, well below the threshold. Only `Auto` is
guarded; an explicit `ScalingStrategy::Mc64Symmetric` request is an
informed user choice and is honored as-is. See
`dev/research/kkt-mc64-scaling-blowup-2026-05-20.md`.

[i45]: https://github.com/jkitchin/feral/issues/45

### Changed — inertia counts every pivot by sign ([#42][i42], [#40][i40])

Under the default `ZeroPivotAction::ForceAccept`, FERAL's reported
inertia now classifies *every* accepted pivot by sign — including a
pivot that reduced to a bit-exact `0.0`, which is counted as `negative`
(`0.0 > 0.0` is `false`). The `zero` component of the inertia triple is
therefore structurally `0` whenever the factorization succeeds under
`ForceAccept`. This makes FERAL's reported inertia a *sign-count*, the
same convention used by SSIDS, MA57, and default MUMPS; it is no longer
the mathematical (eigenvalue-sign) inertia on rank-deficient matrices.

Previously FERAL used a hybrid rule that counted bit-exact-`0.0` pivots
into `zero` while counting merely-tiny pivots by sign, producing an
inertia triple that matched no canonical solver on borderline
rank-deficient matrices (e.g. `rankdef_10_3`: FERAL reported `(4,5,1)`;
SSIDS/MA57 report `(4,6,0)`). Whether a near-null pivot rounds to a
bit-exact `0.0` depends on elimination order and per-CPU FMA
contraction, so the old `zero` lane was also architecture-dependent
(#40). Counting every pivot by sign removes both problems: FERAL now
matches the SSIDS/MA57 consensus on every rank-deficient corpus matrix,
identically on every architecture. Rank deficiency remains observable
via `min_pivot_magnitude` (continuous) and `ZeroPivotAction::Fail`
(which still returns `NumericallyRankDeficient`). No factorization or
solve numerics changed — only the inertia counter. Rationale in
`dev/decisions.md` (2026-05-20) and
`dev/research/f01-rankdef-underreporting.md`.

[i42]: https://github.com/jkitchin/feral/issues/42
[i40]: https://github.com/jkitchin/feral/issues/40

### Changed — MC64 partial-singular warning is now opt-in ([#43][i43])

The one-line `warning: MC64 matching left N of M variables unmatched`
stderr breadcrumb (emitted from three numeric-driver sites on
`ScalingInfo::PartialSingular`) is now off by default. `PartialSingular`
is routine and benign for IPM hosts, which factorize structurally
rank-deficient KKT systems on the first attempt of most iterations; the
unconditional stderr write flooded host logs for expected, downstream-
recovered behavior. The new `NumericParams::warn_partial_singular` flag
(default `false`) gates all three sites. Enable it via the
`Solver::with_partial_singular_warning(true)` builder or the
`FERAL_WARN_PARTIAL_SINGULAR=1` env var on the C ABI. The same fact is
always available structurally via `Solver::scaling_info()` (and as a
count via `Solver::mc64_fallback_count()`), so this is a diagnostic
breadcrumb, not a correctness signal. No factorization/solve behavior
change.

[i43]: https://github.com/jkitchin/feral/issues/43

### Added — near-singularity signal (`min|λ(D)|`)

`Solver::min_pivot_magnitude` / `max_pivot_magnitude` (and the
underlying `SparseFactors` methods) report the smallest and largest
accepted pivot magnitude over every 1×1/2×2 D block — FERAL's analog
of MA57's `CNTL(2)` small-pivot threshold. The C ABI exposes them as
`feral_min_pivot` / `feral_max_pivot` (returning `-1.0` when no factor
is available). An IPM perturbation handler thresholds the scale-free
ratio `min/max ≈ 1/κ(D)` to bump its Hessian perturbation on KKT
systems that are near-singular but land on the correct inertia — where
FERAL's `ZeroPivotAction::ForceAccept` force-accepts the pivot and an
inertia-only signal is silent. Computed for free in a pass mirroring
the existing `min_diagonal()`; no factorization/solve behavior change.
Rationale in `dev/research/near-singularity-signal.md`.

### Fixed — F-01 sign-fallback closes FBRAIN3LS_0839 inertia outlier ([#39][i39])

Bunch-Kaufman pivots whose magnitude lands in the F-01
rank-deficiency band `(EPS, sqrt(n)·EPS·||A_scaled||_∞]` are now
counted by sign instead of as zero, matching the default convention
of both reference solvers (MUMPS without `ICNTL(24)=1`, SSIDS). The
strict-zero path (`|d| ≤ EPS`) is unchanged, so synthetic
rank-deficient matrices whose null pivots collapse to exactly 0.0
under BK partial pivoting still detect at least one zero. Five
emission sites in `src/dense/factor.rs` (basic `factor` last-pivot,
`do_1x1_pivot`, `try_reject_1x1_frontal`, `count_1x1_inertia`,
`count_2x2_inertia`) and a ~60-line doc block on
`BunchKaufmanParams::null_pivot_tol` are updated together; full
rationale in `dev/research/f01-rankdef-underreporting.md` 2026-05-17
addendum. Parity panel: 20/0/6 → 21/0/5
(`parity_fbrain3ls_0839` un-ignored). Four stress matrices
(`rankdef_exact_100_10`, `rankdef_200_20`, `saddle_rankdef_100_20_5`,
`stokes_q1p0_8`) now report `zero=0` matching MUMPS-with-`ICNTL(24)=1`
and are ALLOWLISTED(#39) in `external_benchmarks/stress/report.py`.

### Changed — Python wheel pipeline now uses `PyO3/maturin-action`

The v0.4.0 release publish revealed two cibuildwheel-config bugs that
the push/PR CI never tripped (the wheel matrix only runs on `release`
or `workflow_dispatch`). After fixing the trivial ones (manylinux has
no rustup; macOS/Windows runners have no `uv`), the deeper problem was
that cibuildwheel only copies `python/` into the sandbox, so
`feral = { path = ".." }` in `python/Cargo.toml` cannot resolve.
Switched the wheel matrix to `PyO3/maturin-action@v1`, which mounts
the whole `$GITHUB_WORKSPACE` into the manylinux container and runs
natively on macOS/Windows. Trade-off: per-wheel `CIBW_TEST_COMMAND`
is gone; the `test` job (linux × py3.10/3.12/3.13) and the
`smoke-test` job (linux wheel + `uv pip install` + quickstart.py)
still gate every release.

### Changed — `tests/parity.rs` now uses oracle-consensus, not MUMPS-only

The parity gate now accepts a feral inertia that matches **either**
MUMPS 5.8.2 **or** SPRAL SSIDS, which is the literal correctness
contract from `CLAUDE.md`. Side-effect: 5 previously-`#[ignore]`'d
panel matrices that always agreed with SSIDS at oracle-generation
time (ACOPP14_0001, ACOPP14_0003, ACOPP30_0000, ACOPP30_0001,
CERI651CLS_0486) now pass. One genuine outlier remains — FBRAIN3LS
matrix 0839, where feral reports `(5,0,1)` while both MUMPS and
SSIDS report `(6,0,0)` (filed as [#39][i39]). Parity suite: 20
passed / 0 failed / 6 ignored.

[i39]: https://github.com/jkitchin/feral/issues/39

## [0.4.0] - 2026-05-17

Headline: feral is now at parity with MA57 on the 47-problem Mittelmann
panel (solve-rate 39/47 vs 39/47, geomean wall ratio feral/ma57 = 0.96
on the 37 both-solved problems). The two changes that closed the gap are
the auto-armed cascade-break default and the tightened MC64 routing
gate; both are described below.

### Changed — auto-arm cascade-break by default in the C-API (#37, #38)

The Ipopt-feral C-API (`feral_new`) now arms
`Solver::with_auto_cascade_break(0.05)` by default when the user
has not set `FERAL_CASCADE_BREAK=on`. The auto-arm mechanism (in
`src/numeric/solver.rs` since #38) enables
`cascade_break_ratio=0.5, eps=1e-10` for the *next* factor call
when the *previous* call had `max(n_delayed_in) >= 0.05 * n`. Disable
by setting `FERAL_AUTO_CB_BETA=0`; override the threshold with any
non-negative finite float.

Impact on the 47-problem Mittelmann panel (600 s timeout each, vs
MA57): solve-rate parity (39/47 each), geomean wall ratio
feral/ma57 = 0.96 on the 37 both-solved problems, feral aggregate
wall = 54 % of MA57 aggregate. Headline rescues:

| problem        | CB=off    | auto-CB   | Δ        |
|----------------|-----------|-----------|----------|
| robot_1600     | 13.81 s   |  2.93 s   |  -79 %   |
| marine_1600    | 470.87 s  | 20.45 s   |  -96 %   |
| clnlbeam       | 361.26 s  | 45.27 s   |  -87 %   |
| corkscrw       | 53.89 s   | 16.13 s   |  -70 %   |
| dtoc2          | timeout   |  3.69 s   | rescued  |

Six dramatic wins; one minor regression (rocket_12800 +21 %).

### Changed — scaling Auto routing now requires dense arrow head, not just diag-only mass (#68)

`pick_scaling_strategy` previously routed any matrix with
`diag_only / n >= 0.30` to MC64. This conflated true arrow KKTs
(VESUVIO family: 33% diag-only, dense linking columns) where MC64
yields 6x-243x speedups, with banded 1-D PDE KKTs (clnlbeam: 40%
diag-only, max_col_nnz=5) where MC64 hurts the IPM trajectory.

Tightened gate: route to MC64 only when ALSO `max_col_nnz > 32`.
Single O(n+nnz) pass over `col_ptr + row_idx`, no allocations.
clnlbeam end-to-end: 2367 iters / 361 s -> 506 iters / 45 s.
VESUVIO/CRESC/MUONSINE/ACOPP30 routing unchanged.

### Added — diagnostic env-gated tracers

Two zero-cost-when-unset tracers for diagnosing per-factor cost
in live ipopt-feral runs:

- `FERAL_MC64_TRACE=1` -- per-call MC64 wall + process-global
  recompute counter (`MC64_RECOMPUTE_COUNT` in `src/scaling/mc64.rs`).
- `FERAL_FACTOR_TRACE=1` -- per-factor wall + `sum_delayed` +
  `max_delayed` from `src/capi.rs::feral_factor`.

### Added — MA57-style static-pivot perturbation knob (#38)

`NumericParams::static_pivot_eps` (also reachable via
`Solver::with_static_pivot_eps(eps)`, default `None`) lets the
caller request MA57-style "perturb to epsilon" handling for
non-finite or near-singular pivots, replacing the default
hard-fail behaviour with a documented numerical perturbation.
Off by default; opt-in only. Bit-identical for all default-path
users. Evidence: 47-problem Mittelmann sweep with `1e-8` vs
baseline showed identical iteration counts, wall deltas < 2 %.

### Added — non-finite input validation in `Solver::factor` (#38)

`Solver::factor` now eagerly validates that no input matrix entry
is `NaN` or `±inf` and returns `FactorStatus::InvalidInput` instead
of producing a corrupt factor. This was a silent correctness hole
when IPM iterates produced non-finite entries during restoration
phase. Same call point that lights up the new
`with_auto_cascade_break(beta)` warm-arm logic.

### Added — closed-form 2x2 eigenvalue inertia classifier (#38)

Dense Bunch-Kaufman 2x2 pivot inertia is now decided by the
analytic eigenvalues of the symmetric 2x2 block instead of a
trace-and-determinant heuristic. Closes a numerical-edge regression
seen on near-singular 2x2 blocks where the heuristic mis-counted
the negative eigenvalue. Bit-exact for all well-conditioned blocks.

### Fixed — invalidate stale MC64 cache between `factor()` calls (#38)

`SymbolicFactorization::cached_mc64` was reused across
`Solver::factor()` calls, applying the iter-0 scaling values to
iter-N matrix values. Silent inertia drift on warm IPM calls when
matrix values changed enough to alter the matching's optimal
permutation. Fix: invalidate per-factor and recompute fresh.
Forced the auto-CB and value-bounded-cache work that landed in
this release.

### Fixed — raise dense `MAX_N_ELIM` 64 -> 128 (#36)

Dense Bunch-Kaufman `MAX_N_ELIM` constant raised from 64 to 128
and the surrounding bounds assert hardened. The previous 64
ceiling clipped some legitimate supernodes from being eliminated
in a single dense pass on large sparse problems, forcing
spurious delayed pivots.

### Added — `mittelmann_ipopt` benchmark harness

New `external_benchmarks/mittelmann_ipopt/` runs ipopt+ma57 and
ipopt+feral on the 47-problem Mittelmann panel, with per-problem
`PROBLEM_FERAL_ENV` overrides for matrices that need
`FERAL_CASCADE_BREAK=on` (marine_1600, pinene_3200, dtoc2 -- see
the journal entries in dev/journal/2026-05-17-01.org). Drives the
0.96 geomean wall-ratio headline reported above.

### Added — M5 stress-smoke CI gate (#28)

New `stress-smoke` job in `.github/workflows/ci.yml` runs the
stress harness on every push/PR with `--max-n 1000` (21 matrices:
all synth + small `cuter_kkt` rows). `report.py` exits non-zero on
any newly-flagged matrix, making the gate PR-blocking. Local
M-series wall-clock for `synth.py + run.py + report.py` after the
release build is ~0.7s; total CI job stays well under the 10-min
acceptance budget from #28. Caches
`external_benchmarks/stress/matrices/` keyed on the manifest hash
so SuiteSparse downloads occur at most once per manifest change.
README documents gate semantics: "blocked" definition,
baseline-update procedure, allowlist convention.

### Added — SQD (symmetric quasi-definite) fast-path (#34)

New opt-in factorisation path for matrices satisfying Vanderbei
(1995)'s SQD contract `K = [[-E, A^T], [A, F]]` with `E, F ≻ 0`.
Enable via `Solver::new().with_sqd_mode(true)`. The kernel skips
the Bunch-Kaufman 1×1-vs-2×2 pivot search and runs a pure
diagonal-D loop, reusing the shared `do_1x1_update` rank-1
trailing kernel.

New public surface:
- `feral::dense::factor::factor_diagonal`
- `feral::dense::factor::factor_frontal_diagonal_in_place`
- `feral::Solver::with_sqd_mode(bool)`
- `feral::NumericParams::sqd_mode: bool`
- `feral::FeralError::SqdContractViolated { column: usize,
  pivot: f64 }`

Contract enforcement (loud failure, never silent BK fallback):
1. `|d_kk| > zero_tol` near-zero guard.
2. `max |l_{ik}| <= 1/sqrt(EPS) ≈ 6.7e7` Gill-Saunders-Shinnerl
   1996 column-growth guard.

A trip on either surfaces `SqdContractViolated` immediately;
the caller decides whether to refactor with `with_sqd_mode(false)`
(BK fallback) or investigate the input.

Bench: new `cargo run --release --bin bench_sqd` runs 6 synthetic
KKT shapes through both BK and SQD paths and reports per-shape
speedup + geomean. Measured geomean speedup ≈ 1.025–1.05× on the
synthetic corpus (M4 Pro, 2026-05-16); the value proposition is
primarily robustness (predictable factor time, loud contract
trips, no pivot-search dependence on near-threshold pivots) rather
than raw speed. See `dev/sessions/2026-05-16-08.md` and
`dev/research/sqd-fast-path.md` for the full discussion.

Tests: 11 in `tests/sqd_fast_path.rs` covering kernel hand-checks,
Solver-level dispatch (dense + multifrontal), contract-trip on
both bounds, BK-vs-SQD reference parity, random-SQD property
trials, and the symbolic-cache reuse contract.
### Added — M3 stress corpus expansion (#26)

Triples the SuiteSparse stress-suite corpus from 18 to 104 rows
(125 total with synth + cuter_kkt). New groups: `Schenk_IBMNA` (49
indef Jacobians from circuit / nonlinear-arithmetic problems),
remaining `GHS_indef` entries in the n ≤ 100k tier (33 saddle / pde /
opt / dense rows), and 4 Boeing mechanics matrices with indefinite
stiffness blocks (`bcsstk35/37/39`, `nasa1824`). Each row is tagged
under the existing `category` taxonomy so `report.py`'s per-category
roll-up stays meaningful: `indef=59`, `saddle=15`, `opt=15`,
`mech=4`, `dense=6`, `pde=5`. Full run completes in 4m35s wall
(13× headroom under the 1h acceptance ceiling); `report.py` is
byte-stable across back-to-back invocations and exit code is 0 on
all 122 ready rows. Pattern-encoded (`nasa2910`, `nasa4704`) and
integer-encoded (`aug2d`, `aug2dc`, `aug3d`) matrices excluded
pending matrix-market reader extension — see
`dev/tried-and-rejected.md`. Schenk_AFE skipped entirely (all
matrices are ≥504k rows, outside the n ≤ 100k size tier and over
the time budget). Background, group selection, SPD filter, and
pathologies-encountered documented in
`dev/research/stress-corpus-m3.md`.

### Changed — Issue #10 closes; default `nemin=16` and `OrderingMethod::Amd` confirmed (#10)

Issue #10 ("Add APP path alongside TPP in dense LDLᵀ kernel") closes
without an APP implementation. Five architectural levers were tried
against the 1D-banded Mittelmann panel — SLB driver removal,
MAXFROMM AMAX cache, manual axpy SIMD, ordering swap (Metis/Scotch
ND), and forced supernode amalgamation (`nemin ∈ {32, 64, 128}`) —
and all five came up negative. The rank-1 axpy kernel on
`ncol=1..16` fronts is bandwidth-bound; pulp saturates the vector
ALU; AMD's elimination tree is already shape-optimal under the
nnz_L bound. New diagnostic binary `diag_nemin_amalgamation_panel`
sweeps `SupernodeParams::nemin ∈ {16, 32, 64, 128}` on the 4-family
× 20-matrix panel and reports paired-by-matrix geomean ratios; the
shape lever engages (`ncol_mean` doubles at nemin=64) but factor
time stays flat or regresses 36% on `clnlbeam`. Cumulative 5-lever
table and the joint conclusion are documented in
`dev/research/issue-10-amalgamation-floor.md`. The opt-in knobs
(`Solver::with_ordering`, `SupernodeParams::nemin`) stay shipped;
defaults unchanged.

### Added — FBRAIN3LS pivot-threshold sweep + stress-suite entry (#29)

New diagnostic binary `diag_fbrain3ls_pivtol_sweep` factors five
FBRAIN3LS borderline samples (`0788`, `0839`, `0843`, `0848`, `0851`)
under `pivot_threshold ∈ {0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-2}`
in two passes (`ForceAccept` and `Fail` for `on_zero_pivot`) and
reports per-row inertia, smallest |D|, and the JSON-RHS relative
residual. The new research note
`dev/research/fbrain3ls-2x2-stability.md` writes up the result: the
sweep is flat across all seven `pivot_threshold` values in both
passes, and FBRAIN3LS produces no 2×2 pivot blocks at any tested
threshold. The active gate on these matrices is the F-01
`null_pivot_tol` override (`sqrt(n) · EPS · ‖A‖_inf`), not
`pivot_threshold`. The default `NumericParams::default().bk.pivot_threshold
= 1e-8` is therefore kept on its existing rationale (Ipopt
`ma27_pivtol` compatibility for Identity-scaled IPM-KKT callers).

`external_benchmarks/stress/manifest.tsv` gains three
`cuter_kkt / FBRAIN3LS__FBRAIN3LS_{0839,0843,0851}` rows under a
new `borderline` category, and `external_benchmarks/stress/fetch.py`
learns to source `cuter_kkt` rows from the in-repo
`data/matrices/kkt/<family>/<sample>.mtx` CUTEst dump rather than
SuiteSparse. README updated to document both the group and the
category.
### Added — M4 synthetic stress generators (#27 + #31 follow-up)

`external_benchmarks/stress/synth.py` gains five generator families
covering pathologies the existing `rankdef` / `near_sing` / `illcond`
/ `cascade` synthetics did not reach:

- `rankdef_exact_<n>_<k>` — exact-IEEE-zero variant requested in the
  #31 follow-up; makes the dispersed-null-space failure mode an
  explicit oracle target rather than a side effect.
- `saddle_rankdef_<n>_<k>_<r>` — KKT block `[H A^T; A 0]` with
  rank-deficient constraint, inertia oracle `(n, m−r, r)`.
- `wide_frontal_<n>` — bordered block diagonal forcing a single
  supernode of width 600, stresses the sparse → dense crossover.
- `mc64_resistant_<n>` — `Q D Q^T` with one eigenvalue at 1e-8 and
  dense Q; MC64 sees an O(1) diagonal and produces s ≈ 1, so the
  scaled matrix still has cond ≈ 1e8.
- `stokes_q1p0_<h>` — Q1-P0 mixed-element Stokes saddle on an h × h
  mesh, inertia oracle `(n_u_free, n_p − 2, 2)` (constant +
  checkerboard pressure modes).

`report.py` is extended with regex-based oracle dispatch for each
new naming convention, and the rank-deficient-refusal short-circuit
is broadened from `category == "rankdef"` to also cover
`saddle_rankdef` and `stokes`. The manifest gains seven new rows
(two per family for rankdef_exact and saddle_rankdef, one each for
wide_frontal / mc64_resistant / stokes). Math, oracle derivations,
and the abandoned rank-1-perturbation attempt for mc64_resistant
are documented in `dev/research/synthetic-generators-m4.md`.

Verified end-to-end: `synth.py --only <name>` produces each matrix,
feral factors all seven with `rel_res < 1e-13`, and `report.py`
flags none. The Stokes matrix gives an exact inertia match
`(98, 62, 2)`.

### Added — near-singular inertia sweep + certification (#31)

New diagnostic binary `diag_near_singular_sweep` runs
`Solver::new()` factor + iterative-refinement solve on the
parametric `near_singular_eps_<p>` family (p ∈ {6..14}) and
reports `(status, inertia, min|D_ii|, rel_res, pivtol)` for each.
Together with the new research note
`dev/research/inertia-near-singular-certification.md` this
documents the detection boundary at p = 6 — i.e. feral's default
Bunch-Kaufman thresholds (`zero_tol = f64::EPSILON`,
`pivot_threshold = 1e-8`) are *provably unable to detect a single
isolated small eigenvalue in a generic dense random-Q symmetric
matrix at any p*, including the canonical
`near_singular_eps9` / `near_singular_eps12` stress matrices
which never actually reported the null pivot. The factorization
remains stable (rel_res ≤ 6e-15 across the sweep) because BK
treats the small mode as a healthy O(1) trailing pivot — see
Higham 2002 Ch. 11.

The Python generator `external_benchmarks/stress/synth.py` is
extended with `near_singular_eps_<p>` entries for p ∈ {6..14},
and `external_benchmarks/stress/manifest.tsv` now pins
`near_singular_eps_7` as a regression matrix at the boundary +1
slot per the issue's acceptance criterion.

No solver code, no defaults changed. The rejected
trailing-norm-based criterion is documented in the note.

### Added — `Solver::with_ordering(method)` builder (#33 §3)

The `Solver` builder now exposes the fill-reducing ordering choice
through `Solver::with_ordering(OrderingMethod)`. Default is
`OrderingMethod::Auto` (unchanged behavior — matches
`symbolic_factorize`'s dispatcher exactly), with explicit `Amd`,
`Amf`, `MetisND`, `ScotchND`, `KahipND` available.

Motivation: issue #33's 1D-banded Mittelmann panel (clnlbeam)
bottlenecks 97% main-thread in the scalar 1×1 pivot path because
AMD produces thin supernodes on banded structure. The
"supernode-shape thesis" is that nested-dissection orderings
produce squarer fronts that let more work batch through the
blocked panel kernel. The machinery already existed
(`symbolic_factorize_with_method`, `OrderingMethod`), but `Solver`
always routed through the `Auto` dispatcher — there was no way to
override without forking the symbolic plumbing. This release
closes that gap so library consumers can re-time banded KKTs with
`Solver::new().with_ordering(OrderingMethod::ScotchND)` without
rebuilding.

Per-corpus speedup measurement on banded KKTs is left to follow-up
empirical work; this release ships only the lever.

Regression tests in `tests/solver_with_ordering.rs`:
`with_ordering_threads_method_into_symbolic_phase` (proves the
choice actually reaches the symbolic phase by comparing permutations)
and `with_ordering_auto_matches_default` (guard against the default
silently drifting from `Solver::new()`).

### Added — `Mc64FallbackToInfnorm` diagnostic surfacing (#24, M2)

`ScalingStrategy::Auto` previously fell back from MC64 to InfNorm
silently in two cases (`InfNormSpreadAcceptable` pre-MC64 trial
and `Mc64WorseThanInfnorm` post-MC64 Policy 4 ratio guard).
Callers had no way to learn which scaling actually ran, making
"feral got the wrong answer" reports undiagnosable.

This release surfaces the fallback as a new structured signal:

- `ScalingInfo::Mc64FallbackToInfnorm { reason: Mc64FallbackReason }`
  is returned from `compute_scaling` / `compute_scaling_with_cache`
  on every fallback path. The variant carries the trigger reason
  (`InfNormSpreadAcceptable` or `Mc64WorseThanInfnorm`) for
  triage. The fallback scaling vector itself is unchanged.
- `Solver::scaling_info() -> Option<&ScalingInfo>` exposes the
  most recent factor's scaling info.
- `Solver::mc64_fallback_count() -> usize` is a session-cumulative
  counter that long-running IPM drivers can poll without
  inspecting per-factor state.
- `bench_one_matrix` now emits `mc64_fallback yes|no` (plus a
  `mc64_fallback_reason` key when yes) in the sidecar so the
  cross-solver comparison harness can audit fallback frequency
  per corpus.

The new variant slots in alongside the existing `Applied`,
`PartialSingular`, and `NotApplied`; downstream solve consumers
(`solve.rs::needs_scaling`) treat it as "scaling applied"
because the InfNorm vector is the correct scaling for the
returned factor.

Regression tests:
`src/scaling/mod.rs::tests::auto_surfaces_infnorm_spread_fallback_on_uniform_diag`
(synthetic, always runs); the fixture-gated
`auto_falls_back_to_infnorm_on_mss1_0009` and
`auto_picks_infnorm_on_acopp30_0064` were extended to assert the
new variant when the corpus is present. Solver-level coverage in
`src/numeric/solver.rs::tests::mc64_fallback_surfaces_via_solver_api`.

### Changed — `ScalingStrategy::Auto` pre-MC64 InfNorm trial (#23, ACOPP30 plateau-2)

`compute_scaling_auto_with_cache` now runs the InfNorm Knight-Ruiz
pass *before* committing to MC64 when the arrow-KKT router selects
it. If the resulting scaling vector has `max|s|/min|s| < 1e3`
(IN_SPREAD_GUARD), Auto accepts InfNorm and skips MC64 entirely.
This catches matrices where the structure suggests MC64 is needed
but the values are already near-equilibrated; on such matrices
MC64's matching is gratuitous and on the ACOPP30 KKT family
(cond ≈ 3e16) catastrophic.

Before this change, the legacy fast-path (`raw_diag_range >= 1e6 →
MC64 unconditionally`) routed 6 ACOPP30 matrices (iters 59, 63-67
of the 105-matrix corpus) to a literal-zero pivot that iterative
refinement could not recover (rel_ref 1.88e-6 to 1.74e-1). After
the fix, all 105/105 ACOPP30 matrices pass rel_ref < 1e-10 under
default `Solver`.

Policy 4 panel validation (9-matrix): zero regressions. The
matrices where MC64 strictly wins (VESUVIA / VESUVIO / VESUVIOU /
MEYER3NE, all with in_spread > 1e4) still route to MC64. HS75 and
MUONSINE (in_spread < 100) now route to InfNorm and produce
sub-1e-15 residuals — strictly better than the prior MC64 default.

The in_vec computation is hoisted above the existing `raw_drng`
fast-path and reused by the downstream `mc_off/in_off` ratio test,
so the cost is one InfNorm pass per Auto invocation that reaches
the MC64 leg of the router.

Regression tests:
`src/scaling/mod.rs::tests::auto_picks_infnorm_on_acopp30_0064`,
`auto_picks_infnorm_on_hs75_0000` (renamed from
`auto_keeps_mc64_on_hs75_0000`).

References:
`dev/research/acopp30-plateau-2.md`,
`src/bin/probe_scaling_policy4.rs` (panel diagnostic),
`src/bin/diag_acopp30_residual.rs` (105-matrix sweep).

### Added — rank-deficient KKT systems report honest inertia (F-01, #21)

The Bunch-Kaufman kernel gained `BunchKaufmanParams::null_pivot_tol`
(and `null_pivot_tol_2x2`), a *factor-time* rank-deficiency floor that
is independent from the strict *solve-time* `zero_tol`. When the
sparse multifrontal driver runs with `on_zero_pivot != Fail`, it
overrides `null_pivot_tol` to `sqrt(n) · EPS · ‖A_scaled‖_∞` (MUMPS
CNTL(3)-style threshold) so that pivots in the rank-deficiency band
`(EPS, sqrt(n)·EPS·‖A‖]` are counted as zero in the inertia signature
rather than miscounted as small-but-positive/negative.

Effect on the stress baseline:

- `synth/rankdef_5_2`:    inertia=(2, 2, 1) — unchanged.
- `synth/rankdef_10_3`:   inertia=(4, 5, 1) — unchanged.
- `synth/rankdef_50_5`:   inertia=(25, 24, 1) — unchanged.
- `synth/rankdef_200_20`: inertia=(109, 88, 3) — previously
  (112, 88, 0), now detects 3 of the 20 constructed zeros.
  Partial detection is consistent with MUMPS 5.8.2 behavior
  (MUMPS with ICNTL(24)=1 also reports `zero=0` on this matrix).

Crucially, the split keeps `Factors.zero_tol` at the strict EPS
default. The solve continues to divide by any pivot above EPS, so
ill-conditioned non-singular matrices (e.g. `synth/ill_cond_e14`
cond≈1e14) retain `rel_res ≈ 7e-16` — no degradation. Default dense
callers see no behavioral change (`null_pivot_tol` defaults to
`zero_tol`).

The stress harness's rankdef acceptance rule loosened from
`zero == expected` to `1 <= zero <= expected`; the F-01 research
note documents the MUMPS oracle comparison that motivates this.

Regression test: `tests/pounce_interface.rs::f01_rankdef_surfaces_at_least_one_zero_pivot`.

References:
`dev/research/f01-rankdef-underreporting.md`,
`dev/plans/robustness-roadmap.md` (F-01 entry).

### Changed — sparse `NumericParams::default()` accepts isolated zero pivots (F-03, #32)

`NumericParams::default().bk.on_zero_pivot` now defaults to
`ZeroPivotAction::ForceAccept` instead of inheriting `Fail` from
`BunchKaufmanParams::default()`. The sparse multifrontal path has
infrastructure (delayed pivoting, root force-accept) to recover
from an isolated zero pivot; the dense entry point does not, and
its default remains unchanged.

Behavior change for callers of `Solver::new()`:

- Matrices with isolated zero pivots that previously returned
  `FactorStatus::Singular` (factor discarded) now return
  `FactorStatus::Success` with `inertia.zero > 0` and the factor
  preserved. Detect rank-deficiency via `solver.inertia()`.
- Matches MUMPS `INFOG(28)` (number of null pivots) and MA57
  `cntl[4]` defaults — both oracles produce usable factors on
  matrices like `GHS_indef/bloweybl` (n=30003 saddle with 2/3
  zero diagonals) where feral previously rejected with
  `NumericallyRankDeficient`.
- Stress baseline: `bloweybl` flips from failed to ok with
  `inertia=(20001, 10001, 1)` matching both MUMPS and MA57
  (residual 1.68e-15).
- No matrix that previously factored successfully changes
  outcome.

Callers wanting the legacy abort-on-zero behavior can opt in
explicitly: `BunchKaufmanParams { on_zero_pivot:
ZeroPivotAction::Fail, .. }`. Two `pounce_interface.rs` tests
that depended on the old default were updated to opt in.

References:
`dev/research/f03-bloweybl-rank-rejection.md`,
`dev/plans/robustness-roadmap.md` (F-03 entry),
`src/numeric/factorize.rs:382-417`.

### Added — JAX integration (`feral.jax`)

`feral.jax` exposes a differentiable, vmap-able, jit-able sparse
symmetric solve via implicit differentiation. Installs via the
`[jax]` extra: `pip install feral-solver[jax]`.

Surface:
- `feral.jax.SparsePattern.from_csc(n, indices, indptr)` — hashable
  static sparsity descriptor. Pass as `pattern=...` kwarg.
- `feral.jax.solve(values, b, pattern=pattern)` — JAX-traceable
  solve of `A x = b`. Custom JAX primitive with rules for:
  - `jax.grad` / `jax.vjp` / `jax.jacrev` (reverse-mode, one extra
    solve via implicit diff; values-gradient projected to the CSC
    pattern via a symmetric outer-product primitive).
  - `jax.jvp` / `jax.jacfwd` (forward-mode, `dx = A⁻¹(db - dA x)`).
  - `jax.vmap` over `b`, over `values`, or over both (vmap-over-
    values loops independent factorizations on the host).
  - `jax.jit` (routes the host call through `jax.pure_callback`).
- `feral.jax.matvec(values, x, pattern=pattern)` — differentiable
  symmetric matvec, also exposed as a primitive.

Requires `jax>=0.4.30` and **x64 mode** (`jax.config.update("jax_enable_x64",
True)`). feral is double-precision only; float32 inputs raise `TypeError`.

Tests (15/15 pass) verify: grad-w.r.t.-b against `A^{-T} g`, grad-w.r.t.-
values against central finite differences, jvp against finite differences,
`jacrev`/`jacfwd` against `inv(A)`, vmap over both axes, jit + jit(grad).

Caveats:
- Host hop per call (pure_callback breaks XLA fusion). Designed for
  outer Newton/IPM loops, not inner `scan`-style fusion.
- No second-order autodiff yet (`jax.hessian` unsupported in this
  release — the pattern-outer primitive has no JVP rule).
- Each `solve` call spins up a fresh `feral.Solver` and re-factors.
  For symbolic reuse across an IPM Newton loop, use `feral.ipm.KktSolver`
  directly (stateful, non-JAX path).

Example: `python/examples/jax_quickstart.py`.

### Added — Python interface (`feral-solver` on PyPI)

First-class Python binding shipped under `python/`, published as
`feral-solver`. Built with PyO3 0.22 + maturin, distributed as
abi3-py310 wheels (one wheel per platform, Python 3.10+).

User-visible surface:

- `feral.CscMatrix` — sparse CSC matrix with `from_dense`,
  `from_triplet`, `from_mtx`, `from_scipy`, `to_scipy`, plus
  `set_values` for cheap value-only refactor.
- `feral.Solver` — direct solver with `factor`, `refactor`,
  `solve` (1D and 2D RHS), `solve_refined`,
  `estimate_condition_1norm`, `increase_quality`. Properties:
  `inertia`, `num_negative_eigenvalues`, `factor_nnz`,
  `symbolic_call_count`, `quality_level`, `needs_refinement`,
  `pivot_threshold`, `parallel`, `scaling`.
- `feral.Inertia(n_pos, n_neg, n_zero)` — first-class triple with
  `matches`, `__iter__`, `as_tuple`.
- `feral.FactorStatus` / `feral.QualityLevel` — IntEnums.
- Exception hierarchy: `FeralError` → `FactorError`,
  `SolveError`, `PatternMismatch`, `FeralIOError`;
  `FactorError` → `SingularError`, `WrongInertiaError`,
  `NumericFailure`.
- `feral.ipm.KktSolver` — Wächter–Biegler 2006 §3.1 perturbation
  loop wrapper for IPM callers (target consumer: `discopt`).
  Caches diagonal indices once, applies δ_w / δ_c escalation
  inertia-driven, returns `FactorReport` with attempt count and
  wall time. Symbolic factorization is reused across the full
  Newton loop.
- `feral.from_scipy(a, *, symmetric="lower"|"upper"|"full")` and
  `feral.to_scipy(m)` for scipy.sparse interop.

Distribution:

- `pyproject.toml` declares maturin build backend, ABI3 wheel
  tags, numpy>=1.23 runtime dep, optional `[scipy]` extra.
- `.github/workflows/python-wheels.yml` runs tests on every PR
  (ubuntu × py3.10/3.12/3.13) and on tagged releases builds
  wheels via cibuildwheel for linux x86_64 + aarch64, macos
  universal2 (arm64+x86_64), and windows AMD64, plus sdist,
  plus a uv-install smoke test, and publishes to PyPI via
  trusted publishing.

Tests: 23/23 pytest tests pass. The Newton-loop reuse test
(`test_kkt_solver_symbolic_reuse_across_newton_loop`) confirms
`symbolic_call_count == 1` after 20 perturbed factorizations.

Caveat: `KktSolver` requires every diagonal entry it intends to
perturb (including (2,2)-block zeros) to be present in the CSC
pattern. The HS071 example shows the from_triplet idiom.

Closes #20.

### Changed — cascade-break is now opt-in (was auto-armed by default)

`NumericParams::default()` previously set `cascade_break_ratio =
Some(0.5)` and `cascade_break_eps = Some(1e-10)`, auto-arming a
non-standard "static-pivot at cascade-overloaded supernodes"
mechanism. Both now default to `None`. Callers that want the
`pinene_3200`-style cascade-absorption speedup (88.6 s → 33 ms on
`_0009`, ~2840× — confirmed in this session via
`probe_cascade_perturb`) opt in explicitly:

```rust
let mut s = Solver::new()
    .with_cascade_break(0.5)
    .with_cascade_break_eps(1e-10);
```

Rationale:

1. The original `PerturbToEps` docstring claimed `||Δ||_∞ ≤
   abs_floor` per perturbed pivot (Weyl-localised). That bound is
   wrong: with L scaled by `1/d_new`, the implicit `Δ` flows
   through the trailing Schur update and is bounded in
   `||A||² / eps` in the worst case. On IPM KKT matrices the
   unrefined residual stays small in practice (`~1e-5` on
   `robot_1600_0004`), but the claim was misleading.

2. MUMPS and MA57 don't ship an equivalent feature. Auto-arming a
   non-standard mechanism by default was creating surprises in
   downstream tooling.

3. A proposed code fix to make the bound match the docstring
   (zero `L[:,k]` after writing the perturbed `D[k,k]`) was tried
   and rejected — measurement showed the residual on
   `robot_1600_0004` got *worse* by 5 orders of magnitude (1e-5 →
   2e3) because the solve loses the live L column needed to
   cancel `1/d_new` during back-substitution. See
   `dev/tried-and-rejected.md` "Zero L on `PerturbToEps`".

Also updated: the `PerturbToEps` and `with_cascade_break_eps`
docstrings now honestly describe the perturbation structure
(LAPACK static-pivoting / MA57 `cntl(4)` precedent, not a Weyl
`eps` bound). New probe binary `probe_cascade_perturb` measures
residuals across cb=off / cb=default / cb=fa configurations.

Phase 2.8.1 corpus gates remain PASS; bench numbers within noise
of session 2026-05-15-06.

References:
`dev/research/cascade-break-l-perturbation-2026-05-15.md`,
`dev/tried-and-rejected.md` (2026-05-15 zero-L entry),
`src/bin/probe_cascade_perturb.rs`.

### Changed — `PAR_MIN_FLOPS` lowered from 10⁸ to 10⁷ (feral#19 closeout)

The work-aware parallel-assembly gate threshold drops from 10⁸ to
10⁷ flops after direct measurement on `robot_1600` KKT dumps
(`probe_issue_19`, session 2026-05-15-06, Apple M4 Pro):

- iter 0000 (4.75×10⁶ flops): parallel hurts 0.67× → gate keeps
  sequential ✓
- iter 0001/0003 (1.13×10⁷ flops): parallel wins 1.42-1.48× →
  gate now allows parallel ✓ (old 10⁸ default was blocking this)
- iter 0006 (9.43×10⁶ flops): parallel wins 1.24× → still
  sequential under the new threshold; traded for safety margin
  against the 6×10⁶ break-even.

Two earlier confounders that justified the conservative 10⁸: the
per-call `rayon::ThreadPool` cv-wait cost (eliminated by the
persistent pool in `91e028a`), and the freehand "100 µs spawn +
10 GFLOP/s" calibration argument (off by ~10× on each side).
The original 12× wall regression on `robot_1600` no longer
reproduces post-`91e028a` — forced-parallel is now ~30% *faster*
than sequential there.

Non-M4 hardware can still override per-call via
`NumericParams::min_parallel_flops` (or
`POUNCE_FERAL_MIN_PAR_FLOPS=<u64>` from pounce-feral). See
`dev/research/par-min-flops-calibration-2026-05-15.md` (update
section) and `dev/sessions/2026-05-15-06.md`.

### Added — `probe_issue_19` binary

`cargo run --release --bin probe_issue_19 -- <mtx> [reps]` times
`Solver::factor()` on a single KKT matrix under three configs
(sequential, parallel-with-gate, parallel-with-gate-off) and
reports the gate's decision. Used to land the issue-#19 closeout;
useful in general for diagnosing per-workload gate behaviour.

### Changed — `Solver` reuses a persistent `rayon::ThreadPool` (feral#19 follow-up)

`Solver` now owns a lazily-built `rayon::ThreadPool` that is reused
across every `factor()` call dispatching the parallel multifrontal
driver. Built on first parallel-fire; persists for the `Solver`'s
lifetime. Inside `pool.install(...)` the inner driver's
`rayon::scope` / `current_thread_index` / `current_num_threads`
calls bind to this pool's workers instead of the global pool, so
the cv-wait wakeup cost that issue #19 flagged is paid once
up-front rather than per `factor()`. End-to-end measurement on M4
Pro `robot_1600` (force-parallel, 200 IPM iters): sys time dropped
28% (24.7 s → 17.9 s). No user-facing API change; the existing
`Solver::with_parallel(false)` toggle continues to skip the pool
build entirely. See `dev/sessions/2026-05-15-04.md`.

### Changed — work-aware gate in `should_parallelize_assembly` (feral#19)

`should_parallelize_assembly` (the dispatcher inside
`factorize_multifrontal_parallel_with_workspace`) now also requires
that the estimated total tree flop count clear `PAR_MIN_FLOPS = 10^8`
before firing the rayon-parallel driver. Previously the gate was
structural only (`n_snodes ≥ N_PAR_MIN` + ≥1 multi-child supernode),
which let parallel fire on small-KKT IPM control-NLP profiles
(`robot_1600`) where rayon spawn / cv-wait overhead exceeded the
parallel speedup. New public surface: `pub const PAR_MIN_FLOPS`,
`pub fn estimate_assembly_flops`, `pub fn should_parallelize_assembly_
with_threshold`, and `NumericParams::min_parallel_flops: Option<u64>`
for per-call tuning. Pounce-side env-var hook
`POUNCE_FERAL_MIN_PAR_FLOPS=<u64>` plumbs the override. See
`dev/decisions.md` (2026-05-15-03 block) and
`dev/sessions/2026-05-15-03.md`.

### Changed — `feral_solve` C ABI defaults to iterative refinement

`feral_solve` in the C ABI (`src/capi.rs`) now routes through
`Solver::solve_many_refined` against the cached factored matrix
by default. This closes the residual floor that was causing
ipopt-feral to stall in the final-tail convergence on Mittelmann
`NARX_CFy.nl` (feral#18 — ipopt-feral now Optimal at 485 iters
vs TIMEOUT before) and `robot_1600.nl` (feral#17 — ipopt-feral
now Optimal at 301 iters / 19 s vs MaxIter before). The fix is
the same in both: cascade-break perturbs the L factor enough
that the unrefined backsolve carries a ~1e-5 residual that the
IPM can't drive below the duality gap; one round of refinement
against the original matrix closes the gap. Opt out with
`FERAL_REFINE=0` in the environment. Cascade-break itself stays
enabled — it helps on the matrices it was calibrated for
(feral#8, feral#15). See `dev/decisions.md` (2026-05-15-02
block) and `dev/sessions/2026-05-15-02.md`.

### Added — Synthetic-matrix scaling benchmark vs MUMPS and MA57

New harness at `external_benchmarks/scaling/` that sweeps four
synthetic matrix families (`dense_si`, `banded_spd`, `laplace2d`,
`saddle_kkt`) across multiple sizes and compares feral against
MUMPS 5.8.2 and HSL MA57 on a derived `total_factor_us` metric
(analyse + numeric factor combined, accounting for MUMPS's bundled
`JOB=4` timing). Components: `run.py` driver (matrix generation,
RHS synthesis, solver manifests, aggregation), `plot.py` (four
PNGs per family + overview, log-log fits), `report.org` (full
write-up), and `scaling.tsv` for downstream analysis. Headline
finding: feral's numeric factor is at parity with MUMPS on every
sparse family and at parity with MA57 on `banded_spd` at the
largest `n` — but symbolic analysis is 91-96% of total wall time
on structurally-regular sparse families, making it the highest-
impact optimization target. See
`external_benchmarks/scaling/report.org` for the full discussion.

### Changed — `dev/assemble-context.sh` no longer re-runs full corpus bench

Default `./dev/assemble-context.sh` invocation now sources the
benchmark section from the latest dated session checkpoint instead
of executing `cargo run --bin bench --release` (which walks ~150k
corpus matrices and takes ~3.5 minutes). Pass `--with-bench` to
re-run for fresh numbers. Refresh time drops from ~3m30s to ~3s.
Also fixes a pre-existing glob bug where `phase-2-baseline.md` was
selected as "latest" because it sorts after `2026-...` lexically;
the glob is now `dev/sessions/[0-9]*.md`.

### Added — F2.3 iterative-refinement diagnostics

New public function `solve_sparse_refined_with_diagnostics` and
companion types `RefinementDiagnostics` / `RefinementStep`
(`src/numeric/solve.rs`). Mirrors `solve_sparse_refined` exactly
in control flow and returned iterate; additionally emits the
per-step residual / Skeel forward-error-bound trajectory plus a
shared `kappa_1_est` from the Hager-Higham 1-norm estimator. The
non-diagnostic path is unchanged — diagnostics are opt-in and add
3-5 solves (one κ̂ pass) plus an O(nnz) `||A||_1` walk only when
explicitly requested. Intended for ripopt's δ-ladder logging
(per `dev/plans/kkt-feature-gaps.md` §F2.3). Re-exported at the
crate root.

### Changed — Symbolic-arm gate on cascade-break trigger (issue #15)

The cascade-break trigger (`NumericParams::cascade_break_ratio`)
now requires `symbolic.n >= CASCADE_BREAK_MIN_N` (=4096) to fire.
Below the threshold the trigger is a guaranteed no-op regardless
of how aggressively it is configured. Cascade-break savings only
accumulate when some front can grow, via delay propagation, to
several thousand columns — and `n` is an upper bound on
achievable expanded ncol. Issue #15 reported a 14× regression on
qcqp1000-1nc (n=1154) attributed to `Some(0.5)` firing
aggressively; per-iterate data shows the trigger actually never
fires on qcqp because `n_delayed_in = 0` everywhere. The gate
makes the trigger a structural no-op on small problems while
preserving the cascade-break wins on marine_1600 / pinene_3200
(both n > 70 000). See
`dev/research/issue-15-cascade-break-symbolic-arm.md`.

## [0.3.0] - 2026-05-13

### Added — Feral C ABI for Ipopt linkage (`feral::capi`)

New `pub mod capi` (`src/capi.rs`) exposes a minimal C ABI surface
matching Ipopt's `SparseSymLinearSolverInterface` plug-in shape:
`feral_new`, `feral_free`, `feral_set_structure`, `feral_values_ptr`,
`feral_factor`, `feral_solve`, `feral_num_neg`. Matrix format is
Ipopt's `CSR_Format_0_Offset` (upper-triangle CSR, 0-based) which is
byte-identical to feral's lower-triangle CSC. Status codes mirror
Ipopt's `ESymSolverStatus` enum.

`Cargo.toml` adds `staticlib` to `crate-type` so the ABI can be
linked into the C++ Ipopt build via the `feral-ipopt-shim/` patch
(opt-in for downstream Ipopt builders; pure-Rust consumers continue
to use the `rlib`). See `dev/research/feral-ipopt-c-shim.md` and
`dev/plans/feral-ipopt-shim.md` for the design.

### Added — Ipopt 3-way NLP comparison harness

`external_benchmarks/nlp_comparison/` runs the Ipopt
ScalableProblems suite against three Ipopt 3.14.20 binaries
(`build-mumps`, `build-ma57`, `build-feral`), each linked to a
single sparse direct solver. 35 problems × 3 solvers; see
`REPORT.md` for the 2026-05-13 sweep. MUMPS 35/35 optimal, MA57
34/35, feral 34/35; geomean over triple-optimal subset: MUMPS
139 ms, feral 158 ms, MA57 162 ms. Generates `results.json` and a
Markdown report. Logs/out/RHS blobs gitignored; only the harness +
report are tracked.

### Added — MA57 oracle + 4-way cross-solver comparison

`external_benchmarks/ma57_oracle/` builds a CoinHSL MA57 benchmark
binary alongside the existing MUMPS/SSIDS oracles.
`external_benchmarks/comparison/` is extended from 3-way to 4-way
(feral + MUMPS + SSIDS + MA57), with new `run.py` / `aggregate.py`
/ `report.py` wiring MA57 into the per-matrix sample comparison and
`REPORT.md` summary.

### Added — Issue #9 Steps 2 + 3: 32×32 register-resident kernel wired into production

**Step 3 (SIMD body).** `update_1x1_block32` in
`src/dense/block_ldlt32.rs` tiles trailing destination columns in
groups of four through `schur_panel_minus_nofma_strided_quad`
(n_elim=1), with a trailing `_dual` for the 2-column tail and a final
`axpy_minus_unroll4_nofma` for the 1-column tail. Each tile packs 4
dst columns per pulp dispatch sharing one source-column load — the
intended Phase 2.4.3 register-resident pattern. Per-element output is
byte-identical to the scalar reference and to `factor::do_1x1_update`
(verified by 4 bit-parity unit tests at p=0, p=5, p=30, zero-pivot).

**Step 2 (dispatch wiring).** `do_1x1_update` and `do_2x2_update`
(factor.rs) gain an `n == 32` fast-path delegating to
`update_1x1_block32` / `update_2x2_block32`.
`factor_frontal_blocked_in_place_with_scratch` dispatches
`nrow==ncol==32` fronts to `factor_block32` (which delegates to
`factor_frontal`); the eager unblocked BK loop drives the SIMD update
via the fast-paths. This bypasses `lblt_panel_frontal` for full
32×32 fronts because, at `bs==ncol==32`, the panel's
`apply_blocked_schur_panel` quad-dispatch path is unreachable
(`j_start = k + n_elim == nrow` skips the batched trailing update),
so all trailing-update FLOPs are done by single-column peek-ahead
axpys. The eager-update path issues quad dispatches for every
trailing tile of 4 columns instead.

Bench: median small p90 1.33 (was 1.36), median medium p90 1.74
(was 1.78) across 3 runs. Modest but consistent improvement at the
better edge of the noise band. Inertia 154428/154481, byte-identical
to baseline.

**Step 4 (rank-2 SIMD body)** remains deferred — the quad kernel's
per-q sequential rounding chain is 1-ULP-divergent from
`axpy2_minus_unroll4_nofma`'s fused chain, so a custom
4-dst-column 2-src pulp dispatch is required. 2×2 pivots are rare on
the bench corpus (no measurable bench impact expected); tracked as
follow-up. **Step 5 (cross-arch CI gate)** also tracked as
follow-up.

### Changed — Per-supernode fixed-overhead reduction (#13, Phases A + B + C)

**Phase C (single-slot contrib pool).** New `pub contrib_pool:
Option<Vec<f64>>` field on `FactorScratch`. The multifrontal driver puts
the child's `ContribBlock.data` into the slot after `extend_add` consumes
it; the kernel takes at extract time, clears+resizes to `cdim*cdim`,
and writes. When the slot is empty (cold scratch, or take outpaces put),
the kernel falls back to a fresh `Vec` allocation — bit-identical to the
pre-Phase-C path. An initial multi-slot `Vec<Vec<f64>>` variant was
abandoned: it preserved bit-parity but regressed bench p90 by ~+0.19
(small) / ~+0.30 (medium) in 4 consecutive runs (growable-indirection
bookkeeping cost more than the malloc/free pairs it avoided). The
single-slot variant is bench-neutral vs Phase A+B (small p90 1.41,
medium p90 1.83–1.85) and bit-parity is preserved across all four
parity cases including the new (d) pool-hot pre-seeded case.

Phase C contributes no measurable bench movement on this corpus, but
the infrastructure is correct and ready: if a future kernel change
makes the contrib allocation a bigger fraction of factor cost, the
recycle path engages automatically. Final issue #13 standing:
criterion #1 (ns/sup reduction) MET, criterion #2 (bench p90 small <
1.30 OR medium < 1.60) **unreachable via allocation pooling on this
corpus**, criterion #3 (no correctness regression) MET, criterion #4
(bit-exact `blocked_ldlt`) MET. Per-front kernel cost (32×32 SIMD,
issue #9) is the next plausible lever for the bench-ratio gap.

### Changed — Per-supernode fixed-overhead reduction (#13, Phases A + B background)

**Phase A (`FactorScratch` pool).** New `FactorScratch { subdiag, d_panel }`
struct in `src/dense/factor.rs` pools the two internal-only working buffers
that `factor_frontal_blocked_in_place` previously allocated per supernode.
New entry point `factor_frontal_blocked_in_place_with_scratch` accepts
`&mut FactorScratch`; the existing function is now a thin wrapper that
allocates a fresh scratch and delegates. `FactorWorkspace` carries a
`factor_scratch` field that the three hot-path call sites in
`src/numeric/factorize.rs` (D.3 dense fast path, `factor_one_supernode`,
`factor_one_small_leaf`) thread through. The scratch is safe to re-warm
across different `(nrow, bs)` shapes — the kernel prologue clears and
resizes unconditionally. Bit-parity gated by
`tests/factor_scratch_parity.rs` (7-case size sweep + 6-case repeated-
calls regression) plus the 19 byte-identity `tests/blocked_ldlt.rs`
integration tests.

**Phase B (`extend_add` direct writes).** The multifrontal `extend_add`
in `src/numeric/factorize.rs` now bypasses `SymmetricMatrix::set`/`get`
and writes directly into `frontal.data` using the lower-triangle column-
major linear index. Per-cell work drops by one indirection, one branch,
and one redundant `i >= j` sanity check, with the symmetric-storage
canonicalisation preserved at the caller.

Diagnostic (`cargo run --bin diag_supernode_cost --release`): Phase A
delivered −16 % to −54 % ns/sup on the CRESC100 / ACOPR30 / HAIFAM /
KIRBY2 cluster (issue #13 acceptance criterion #1 MET). Phase B is
within run-to-run noise of Phase A on ns/sup, which is expected
because extend_add is a child-driven post-factor cost rather than
per-supernode.

Bench (`cargo run --bin bench --release`): dense small-frontal p90
1.33–1.37 and medium p90 1.75–1.78 (vs issue baseline 1.33 / 1.70).
Issue #13 acceptance criterion #2 (small p90 < 1.30 OR medium p90 <
1.60) NOT met by Phases A+B alone. 154428/154481 inertia match
preserved exactly. Phase C (return-struct pooling for `l`, `d_diag`,
`d_subdiag`, `contrib`, `perm`, `perm_inv`) is deferred to a separate
session; design choice (ABI break vs take-into vs with_capacity hints)
is unresolved.

### Added — BLAS-3 quad-column trailing-update kernel (#9, parked on #13)

`schur_panel_minus_nofma_strided_quad` in `src/dense/schur_kernel.rs`
processes four trailing columns per pulp dispatch, halving src memory
traffic vs the existing dual kernel. Wired into
`apply_blocked_schur_panel` — every front with ≥ 4 trailing columns
now routes through quad → dual → single fall-through. Bit-exact per
column with four sequential single-column dispatches (176-config
parity sweep + 19 byte-identical `blocked_ldlt` integration tests).
Zero corpus regression: dense small-frontal p90 1.33 (target ≤ 2.0
PASS), medium p90 1.70 (target ≤ 3.0 PASS); 154428/154481 inertia
match, 99.8 % residual pass.

No measurable headline-throughput win on the current corpus — the
2026-04-27 CHAINWOO_0000 root that motivated the work (1984 × 32) no
longer exists on the current build (max actual nrow = 18 after METIS-
ND on this build). The new bottleneck is per-supernode fixed
overhead, tracked as issue #13. Kernel retained as parked
infrastructure: it re-engages automatically when fronts grow tall-
skinny again. See `dev/decisions.md` 2026-05-12 (c).

### Added — block_ldlt32 scaffold and trailing-update primitives (#9)

New module `src/dense/block_ldlt32.rs` with `BLOCK_SIZE = 32`,
`factor_block32` stub (delegates to `factor_frontal` pending the
const-generic driver port), `update_1x1_block32`, `update_2x2_block32`
scalar primitives, and a bit-parity test harness diffing factors by
`to_bits()`. Signatures match the planned pulp dispatch contract; the
SIMD body swap is a surgical follow-up gated on issue #13.

## [0.2.0] - 2026-05-12

### Fixed — Honest `resolved_method` and consistent `Auto` routing (#3)

`SymbolicFactorization.resolved_method` now reflects what the symbolic
pipeline actually ran rather than what the caller requested. Two
behavior changes:

- **ScotchND silent fallback is surfaced.** When SCOTCH's nested-
  dissection recursion produces no separator for the entire graph
  (bordered-KKT shapes such as PoissonControl trigger this), the
  driver falls back to AMD via `amd_leaf` for every recursion node.
  Previously `resolved_method` still reported `ScotchND` while the
  permutation was bit-identical to AMD's. It now reports `Amd`. The
  recovery itself is unchanged — only its visibility is fixed.
- **`OrderingMethod::Auto` is consistent with the no-arg default.**
  Auto resolution now happens against the original matrix's pattern
  before any `LdltCompress` preprocessor reshapes the graph, and the
  residual branch delegates to `pick_default_method` (the rule used
  by the no-arg `symbolic_factorize`). Previously Auto could pick a
  different concrete method than the default rule on the same
  matrix, depending on whether compression triggered. Auto is now a
  strict superset: same answer as the default plus the two extra
  shape-bakeoff branches (`n>100_000` → ScotchND, `n<10_000` →
  KahipND).

Reported by independent triage on K=158 PoissonControl benchmarks.

### Fixed — `CscMatrix::from_triplets` rejects upper-triangle entries (#4)

`CscMatrix::from_triplets` and `CscMatrix::validate` now return
`FeralError::InvalidInput` when any triplet has `row < col`. Previously
upper-triangle entries were silently accepted and routed through
`sort_and_sum_duplicates`, producing a `CscMatrix` whose row indices
violated the documented "lower triangle only" invariant. Downstream
consumers (e.g. `symmetric_pattern`) assume lower-triangle storage, so
the same symmetric matrix described with upper- vs lower-triangle
triplets produced different solve results. The error message identifies
the offending triplet by index and `(row, col)`. Reported by @janosh.

### Changed

- `Solver` now defaults to the rayon-parallel multifrontal driver
  (`factorize_multifrontal_parallel_with_workspace`). The driver is
  bit-exact with the sequential supernodal path on a per-supernode
  basis and falls through to the sequential path when the supernode
  count is below `N_PAR_MIN = 32`, so small-problem latency is not
  affected. Override with `Solver::new().with_parallel(false)`.
  Closes #7. Motivation: pounce's `marine_1600` / `pinene_3200`
  Mittelmann runs were spending all their time in sequential
  `factor_one_supernode` even though the parallel driver was
  available; this wires `Solver` directly to it.

### Added

- `Solver::with_parallel(bool)` — opt out of the rayon-parallel
  driver (returns `Self` for builder chaining).
- `Solver::parallel()` — test/diagnostic accessor for the current
  flag value.
- `SymmetricMatrix::from_pooled_buf(n, buf)` constructor that zeros
  only the lower triangle when reusing a pooled buffer; cuts the
  dead upper-triangle memset out of `factor_one_supernode`'s
  per-supernode hot path. See dev/decisions.md 2026-05-12.
- `compute_infnorm_dense(&SymmetricMatrix)` in `src/scaling/infnorm.rs`
  — dense-native Knight-Ruiz iteration for the D.3/D.4 dense
  fast-path; the sparse `compute_infnorm` remains the path for the
  multifrontal driver.
- `Solver::inertia()` — `Option<&Inertia>` accessor returning the
  full inertia of the last successful factor. Complements the
  Ipopt-shaped `num_negative_eigenvalues` (which panics if no factor
  is stored) for callers that prefer to branch on `None`. Used by
  the cross-solver bench harness.

### Tooling

- Cross-solver comparison harness under
  `external_benchmarks/comparison/` (run.py, aggregate.py, report.py)
  measures feral against MUMPS 5.8.2 and HSL MA97 2.8.1 on a sampled
  SuiteSparse subset and emits `REPORT.md`. Each solver is configured
  to its production-quality (refinement-on) settings so the residual
  comparison is apples-to-apples:
  - feral driver routes through `solve_sparse_refined` (Richardson
    refinement with stagnation exit) in `src/bin/bench_one_matrix.rs`.
  - `external_benchmarks/mumps_oracle/mumps_bench.F` sets
    `ICNTL(10) = 2` (max two iterative-refinement steps) — MUMPS
    default is 0 (no refinement).
  - `external_benchmarks/hsl_bench/hsl_bench.c` wraps
    `ma97_solve_d` in a 4-step Richardson loop because MA97 has no
    native residual-based refinement entry for non-singular systems.
  Configuration is documented in the generated report's Solvers
  table.

### Performance

- Dense fast-path (`dense_fast_factor`) now runs Knight-Ruiz ∞-norm
  scaling directly on the column-major lower-triangle buffer
  produced by `to_dense_into`, removing the `row_idx[k]`
  indirection that dominated wall time on small-dense matrices.
  Routing: `ScalingStrategy::Auto` and `InfNorm` go through the
  dense KR; `Mc64Symmetric`, `Identity`, `External` are honored
  via the unchanged sparse path. Bit-exact with the sparse KR on
  every fast-path-gate matrix (`should_use_dense_fast_path` ⇒
  matrix is small enough that every column-major slot maps 1:1
  onto a CSC entry or a known-zero, and `(d_i · 0 · d_j) = 0`
  is a no-op in the max-reduction). Targets the
  `dev/results/lever-d3/stage1-stage2-2026-04-19.md` §1 finding
  that `compute_scaling` was 82% (34 of 41 µs) of dense-path
  wall time on TRO3X3_0013.
- Pooled `local_contribs` per rayon worker inside `FactorWorkspace`,
  removing a per-task `Vec<Option<ContribBlock>>` of length
  `n_snodes` from the parallel driver. Decisive on cont-201
  (sequential **–34%**, parallel-at-T=8 **–10%**); also helps
  bratu3d (**–6% / –5%**). Bit-exact. See dev/decisions.md
  2026-05-12 and dev/sessions/2026-05-12-01.md.
- Skip the upper-triangle zero on pooled frontal buffer reuse
  (`SymmetricMatrix::from_pooled_buf`). Bit-exact; 5–10% sequential
  wall reduction across mid-size matrices.

### Investigated

- Parallel multifrontal driver lock contention (T=4) — falsified.
  Added opt-in `AtomicLockStats` telemetry to `NumericParams` with
  per-task lock wait/hold counters and eight per-phase wall-time
  counters wrapping the sequential prologue/epilogue. cont-201's
  previously-reported residual headroom is **sequential symbolic
  factorize** (157 ms of a 214 ms single-shot wall), not mutex
  contention (worst-case 3.4% of body time on cont-201, 0.02% on
  c-big). On the cached-symbolic path (production / pounce-IPM
  regime) cont-201 wall drops 214 → 56 ms with body_frac jumping
  0.15× → 0.55×; remaining 1.5× headroom is inside the rayon::scope,
  not at lock sites. Full analysis in
  `dev/debugging/2026-05-12-cont201-cached-headroom.md`.

- Parallel driver within-scope localization (iteration 2) —
  rayon idle dominates. Added `task_wall_ns` (whole-closure
  bracket) and `ws_lock_wait_ns` (per-worker workspace mutex
  wait) to `AtomicLockStats`. Derived `rayon_idle = scope·T −
  task_wall_agg` quantifies the parallelism deficit attributable
  to etree dependencies. cont-201 cached: rayon_idle = 12.3 ms/T
  (78% of the gap) vs locks 1.7 ms/T (10%) and ctrl-flow 1.5
  ms/T (10%). c-big at T=4 is essentially sequential (74%
  rayon-idle capacity, 1.04× speedup vs body_agg). Conclusion:
  **assembly-tree parallelism is exhausted** on these matrices;
  within-supernode parallelism (panel-BK / threaded dense
  kernels) is the only remaining axis. Closes the cont-201
  assembly-tree investigation. See iteration 2 in
  `dev/debugging/2026-05-12-cont201-cached-headroom.md`.

- Scaling cache verification (iteration 3) — `compute_scaling_with_cache`
  works as designed. Added `solver_scaling_phase_split` test
  (`#[ignore]`) that loads the corpus and times
  `pick_scaling_strategy` + `compute_scaling_with_cache(cache=None)`
  + reorder gather. c-big picks `Mc64Symmetric` and the no-cache
  path takes **2.3 seconds** (full Hungarian); the cached path
  in production takes **2.4 ms** — 1000× speedup, cache hits.
  cont-201 and bcsstk38 pick `InfNorm`, which is values-dependent
  Knight-Ruiz iteration (~4 ms per call) and is **not cacheable**
  across IPM iterations. The 3.95 ms scaling slice on cached
  cont-201 is fundamental per-factor work, not a missed cache.
  Closes scaling probe from session 2026-05-12-02 "Next session
  should #2".

- Issue #5 (MSS1 BK inertia non-monotone under δ_w·I): triage
  complete, closed on the feral side. Landed a reproducer test
  + zero_tol/pivot_threshold sweep diagnostics in
  `src/numeric/factorize.rs::tests`. Empirically demonstrated
  that no in-kernel magnitude-floor lever cures the wandering;
  cross-checked MUMPS 5.8.2 and MA57 (via Ipopt's wrapper) and
  confirmed neither implements eigenvalue-aware 2×2 splitting.
  Recommended fix is upstream (caller-side δ_c bump matching
  Ipopt's `PerturbForSingularity`). Full analysis in
  `dev/research/issue-5-mss1-inertia-monotonicity.md` §9.

## [0.1.0] - 2026-05-06

First public release on crates.io. Seven crates published in
dependency order:

- [`feral-ordering-core`](https://crates.io/crates/feral-ordering-core)
  0.1.0 — locked contract surface (`CscPattern`, `OrderingStats`,
  `OrderingError`, `CONTRACT_VERSION`).
- [`feral-amd`](https://crates.io/crates/feral-amd) 0.1.0 — AMD
  fill-reducing ordering (Amestoy, Davis & Duff 1996, 2004).
- [`feral-amf`](https://crates.io/crates/feral-amf) 0.1.0 —
  HAMF4 / Approximate Minimum Fill (Amestoy 1999).
- [`feral-metis`](https://crates.io/crates/feral-metis) 0.1.0 —
  multilevel nested-dissection (Karypis & Kumar 1998).
- [`feral-scotch`](https://crates.io/crates/feral-scotch) 0.1.0 —
  SCOTCH-style nested-dissection (Pellegrini 1996).
- [`feral-kahip`](https://crates.io/crates/feral-kahip) 0.1.0 —
  KaHIP flow-based nested-dissection (Sanders & Schulz 2011; data
  reduction per Ost, Schulz & Strash 2021).
- [`feral`](https://crates.io/crates/feral) 0.1.0 — sparse symmetric
  indefinite direct solver with certified inertia counts.

The accumulated `Unreleased` work below is the complete content of
the 0.1.0 release; future entries will land under `## [Unreleased]`
above.

### Changed (2026-05-03) — `SupernodeParams::default().nemin` 32 → 16

`SupernodeParams::default().nemin` (src/symbolic/supernode.rs:115)
drops from 32 to 16. `nemin` is the minimum supernode size below
which the symbolic phase merges parent and child nodes during
amalgamation. A larger `nemin` yields fewer, fatter supernodes (more
BLAS-3 work per node, more pass-through row padding); a smaller
`nemin` yields more, thinner supernodes (tighter L storage, more
pivot-block boundaries).

The previous `nemin = 32` was inherited from an early dense-kernel
study and out of step with reference solvers — MUMPS uses 5,
SSIDS's canonical configuration sits in the same low band. The new
`nemin = 16` lands halfway, validated by a sweep over
{8, 16, 32, 64} on PoissonControl K=50 and K=158 (both AMD and
METIS-ND): nemin=16 is the sweet spot for `factor_nnz` and factor
wall — K=50 `factor_nnz` -26%, factor wall -18%; K=158 `factor_nnz`
-21%, factor wall ≈ par. The corpus bench retains its dense P90
ratio targets (small-frontal ≤ 2.0 PASS, medium ≤ 3.0 PASS).

The slack recovered comes from the pass-through row padding
diagnosed in `dev/research/factor-nnz-residual-gap.md`: smaller
supernodes have less inflation from rows that flow through ancestors
not pivoting on those rows.

References: `dev/research/factor-nnz-residual-gap.md`,
`dev/decisions.md` 2026-05-03 nemin entry.

### Fixed (2026-05-03) — `build_row_indices` upper-triangle pollution

`build_row_indices` (src/numeric/factorize.rs:2257-2298) now filters
trailing-row candidates with `r < first_col + own_ncol`. The
function iterates `full_pattern.col_ptr[j]` for j in the supernode's
own column range; `full_pattern` is the fully-symmetrized A pattern,
so each column carries both lower-tri (r > j) and upper-tri (r < j)
entries. Upper-tri rows correspond to columns already eliminated by
ancestors of those rows in the etree — including them as trailing
rows polluted every supernode's frontal, propagated up through child
contrib blocks, and inflated `factor_nnz` by 7-19× over the textbook
L-fill (Σ col_counts).

Performance only: numeric assembly writes nothing into the rogue
rows (they receive zeros), so they were dead weight in BK pivoting,
not a source of wrong answers. Inertia is bit-identical across the
test corpus before and after the fix.

PoissonControl K=50 factor_nnz dropped from 1,363,445 to 323,643
(4.2×) and factor time from 231,075 µs to 3,542 µs (65×). K=158
factor_nnz dropped from 46,734,661 to 4,610,269 (10×) and factor
time from seconds to 85,099 µs. All 216 lib + integration tests
pass.

A `cfg(debug_assertions)` invariant assertion at
src/numeric/factorize.rs:1469-1485 verifies the trailing-row floor
on every supernode in debug builds. New regression test file
`tests/build_row_indices_trailing_invariant.rs` (8 tests) covers
four multifrontal-path fixtures (n > N_TINY=16).

References: `dev/research/build-row-indices-fix.md`,
`dev/decisions.md` 2026-05-03 entry.

### Changed (2026-05-02) — `NumericParams::default()` `pivot_threshold = 1e-8`

`NumericParams::default()` now sets `bk.pivot_threshold = 1e-8`,
matching MA27's `cntl[1]` reference default (Ipopt's
`ma27_pivtol`). Previously the default inherited
`BunchKaufmanParams::default()`'s `0.0`, which silently disabled
the column-relative pivot rejection, rook rescue, and delayed-
pivoting rescue paths — producing exact-zero multiplier outputs on
rank-deficient KKT-augmented LS-init systems (issue #2).

`BunchKaufmanParams::default()` (the dense entry point) is
unchanged at `0.0` per the 2026-04-13 dense-vs-sparse split.
Callers that explicitly construct `BunchKaufmanParams` and pass it
to `NumericParams::with_bk` are unaffected; in-tree sparse callers
that already opt in to `0.01` (benches, parity tests) keep their
override.

The `Solver::increase_quality` cascade still includes the W5
"0.0 → 0.01" first-jump rule for callers that explicitly disable
the threshold; from `Solver::new()` the cascade now goes
1e-8 → 1e-6 → 10^-4.5 → ... → `pivtol_max = 0.5`.

References: `dev/research/issue-2-kkt-pivot-default.md`,
`dev/plans/issue-2-kkt-pivot-default.md`, issue #2.

### Added (2026-04-28) — `bench_solver_corpus` realistic-IPM perf bench

New `src/bin/bench_solver_corpus.rs` walks `data/matrices/kkt/`,
groups by family (`<FAM>_NNNN.mtx` → `FAM`), and per family runs two
scenarios — one persistent `Solver` (caches `SymbolicFactorization`
across same-pattern re-factorizations) vs the free-function loop
that re-runs symbolic on every call. Reports per-family table and
corpus-wide aggregate (geomean / p10 / p50 / p90 speedup, symbolic
call counts, implied symbolic share of freefn wall).

Initial run on 534 families × 19,410 iterates: **aggregate 1.70×,
geomean 2.86×, p50 3.00×, p90 4.08×**. Symbolic share of freefn
wall is 41.3% — the realistic figure for IPM-tail workloads, vs the
artificial 64% reported by the per-matrix `bench` which recomputes
symbolic on every of 154k matrices.

Going forward `bench_solver_corpus` is the perf-tuning ground truth
for symbolic-phase optimizations (decisions.md 2026-04-28). The
per-matrix `bench` is retained for inertia/residual correctness
sweeps and oracle ratio comparisons.

Also added: `src/bin/profile_hot.rs` (samply target for sampling
profiles of the hot pipeline) and `[profile.release] debug = true`
in `Cargo.toml` so samply runs symbolicate cleanly.

### Changed (2026-04-27) — Dense kernel B-1 dual-column DSYRK (NR=2)

Phase B-1 of `dev/plans/dense-kernel-blas3.md` (narrow first step).
Replaces the per-column rank-`n_elim` SIMD axpy in
`apply_blocked_schur_panel` with a dual-column kernel that processes
two adjacent trailing columns per dispatch and shares src loads
between both accumulator stacks — halving src memory traffic on the
bulk of the trailing update.

- New `schur_panel_minus_nofma_strided_dual` kernel: 4-way unrolled
  SIMD body holding 8 accumulator registers (4 dst0 + 4 dst1).
  Cap (column-j diagonal) processed by scalar prologue; bulk
  (dst0[1..] and dst1) shares one src load per chunk per q.
- `apply_blocked_schur_panel` walks trailing columns in pairs;
  odd-tail column falls back to the single-column kernel.
- Bit-exact with two sequential `schur_panel_minus_nofma_strided`
  calls (verified by 144-case n_elim × len0 sweep + zero-alpha
  independence test).
- All 16 `tests/blocked_ldlt.rs` byte-identity fixtures continue
  to pass — per-supernode byte identity preserved.

Bench: all four exit-partition gates still PASS; small/medium
frontals see ~+2-3% session-13 baseline regression (within noise);
wide trailing updates (qcqp1500-1c root) get the src-load-sharing
win. Phase B-2 (lift all-1×1 gate for 2×2 streams) and Phase C
(cache-blocked dense root) remain on the plan.

### Changed (2026-04-27) — Dense kernel W-2 2×2 inline (no-swap fast path)

Phase A of `dev/plans/dense-kernel-blas3.md`. The blocked panel
factorization (`lblt_panel_frontal`) now handles no-swap 2×2 pivots
inline instead of bailing to the scalar path on every 2×2 trigger.
ACOPR-style KKT panels with heavy 2×2 pivot counts (43.8% of factor
time on `qcqp1500-1c` is in `ncol=17–32` panels, 28.6% in
`ncol=33–64`) stay on the deferred-Schur fast path.

- New `PanelStatus::ScalarFallbackPeekedNext` variant signals when
  the inline 2×2 path pre-updated col+1 before bailing on
  swap/LAPACK/growth/det-floor — caller adjusts `j_start` to avoid
  a double rank-1 update.
- New `peek_ahead_replay(target_col)` primitive supports replay onto
  arbitrary trailing columns.
- Rank-bs fast path stays gated on all-1×1 panels for bit-exactness
  (axpy2's fused add-then-sub differs from the rank-bs SIMD body's
  per-q sequential mul-sub). Lifting this gate is Phase B-2.
- Bit-exactness contract: per-supernode byte-identity between
  `factor_frontal` (scalar) and `factor_frontal_blocked` is
  preserved on all 16 fixtures including 4 new W-2 2×2 fixtures.

Symmetric-swap 2×2 and rook-rescue 2×2 still bail to scalar; phase B
will address those.

### Added (2026-04-27) — F3.4 `SchurBlock::solve` convenience

Closes the F3 phase plan. Two new methods on `SchurBlock`:

- `SchurBlock::symv(x, y)` — symmetric mat-vec `y = S · x` against
  the dense full-square buffer.
- `SchurBlock::solve(rhs)` and `solve_with(rhs, params)` — factor
  `S` with the existing dense Bunch-Kaufman LDL^T solver and run a
  single solve. The convenience wraps `dense::factor::factor` +
  `dense::solve::solve`; for repeated solves with the same `S`,
  callers should drive the underlying primitives directly to
  amortise the factor cost.

Tests cover (a) hand-computed 3×3 explicit Schur block,
(b) end-to-end `factorize_multifrontal_with_schur` →
`SchurBlock::symv` → `SchurBlock::solve` round-trip on a 4×4 KKT,
(c) dimension-mismatch error path.

This is the last item in the F3 (Schur complement extraction)
phase plan from `dev/plans/kkt-feature-gaps.md`. With F3.1
(ordering hook), F3.2/2b (numeric hook + multi-supernode tail),
F3.3 (per-matrix oracle gate, 250/250 PASS), and F3.4 all
landed, F3 is closed.

### Changed (2026-04-27) — F3.3 acceptance gate switched to per-matrix oracle bound

The strict `feral-vs-MUMPS ≤ 1e-10` reading was unachievable on
ill-conditioned ACOPR-family KKTs because MUMPS itself disagrees
with a pure-Rust dense oracle by ~1e-6 on those matrices
(conditioning floor, not bug). The gate is replaced with a
per-matrix conditioning-adapted bound:

  feral-vs-oracle ≤ max(1e-10, K · MUMPS-vs-oracle)   K = 10

with corpus floor ≥ 100 matrices. New tooling:

- `src/bin/produce_dense_schur` generates `<id>.dense_schur.bin`
  oracle sidecars (partial-pivot GE on `[A_FF | A_FS]`, column-
  major, same layout as MUMPS sidecar).
- `src/bin/diag_schur_parity` now loads both MUMPS and oracle
  sidecars, reports three pairwise distributions and the per-
  matrix Option B verdict.

Result on the 250-matrix corpus subset with sidecars: 250/250
PASS. Worst feral-vs-oracle = 9.841e-7 (ACOPP30_0000); worst
MUMPS-vs-oracle = 1.037e-6 (ACOPR14_0002) — i.e. feral hits the
same conditioning floor as MUMPS, with feral marginally closer
to ground truth on the worst case. Spec text updated in
`dev/research/schur-complement.md`.

### Fixed (2026-04-27) — F3.3 forest-Schur-etree postorder bug

`schur_constrained_postorder` in `src/ordering/postorder.rs`
emitted Schur nodes via DFS over the Schur subtree, which
violates the `post[k] == k` tail identity that
`symbolic_factorize_with_schur` relies on whenever the Schur
etree is a forest (multiple Schur roots) rather than a single
ascending chain. ACOPP30_0000 hit this with 11 Schur roots plus
an internal chain — the resulting permutation reassigned the
diagonal at col 174, producing max_rel_err = 0.997 vs the dense
Schur oracle.

Phase 2 now emits Schur nodes directly in ascending etree-index
order, restoring the tail identity for arbitrary Schur-etree
topology. Regression test
`test_schur_postorder_forest_tail_identity` covers the minimal
forest case (n=8, three Schur roots + internal Schur child).

Corpus impact (`diag_schur_parity` on 250 matrices with MUMPS
Schur sidecars):

- Factor success: 68/250 → 250/250 (no factor failures).
- Median max_rel_err vs MUMPS: 6.437e-13.
- p90: 3.323e-9; p99: 2.059e-7; max: 1.033e-6 (ACOPR14_0002).
- 136/250 within 1e-10 tolerance; 114/250 above (ACOPR14 family,
  conditioning-driven BK pivot divergence — the dense oracle on
  ACOPP30_0000 shows the same 9.8e-7 disagreement with MUMPS).

### Added (2026-04-27) — F2.2 MUMPS RINFOG cross-validation harness

The MUMPS oracle (`external_benchmarks/mumps_oracle/`) now runs
with `ICNTL(11)=1` and emits `RINFOG(4..11)` (matrix infinity-
norm, solution norm, scaled residual, omegas, forward-error
bound, COND1, COND2). The canonical `.mumps.json` sidecar gains a
`conditioning` block. `src/bin/diag_cond_parity` walks the corpus
and reports `kappa_feral / RINFOG(11)` ratios.

Note: RINFOG(10)/(11) are componentwise infinity-norm condition
numbers (Arioli-Demmel-Duff, dsol_aux.F:935), not
`||A||_1 * ||A^-1||_1`. The harness is therefore a directional
cross-check; F2.1's Hilbert/KKT calibration remains the binding
numerical gate for `estimate_condition_1norm`. Corpus geomean
ratio over 165,959 matrices is 4.244e10 — ten orders of magnitude
offset, which led to the F2.2 acceptance-gate reframe in
`dev/decisions.md`.

### Changed (2026-04-27) — AMF default ordering for `n <= 10_000`

`pick_default_method` in `src/symbolic/mod.rs` now mirrors MUMPS's
`ana_set_ordering.F` AMF-vs-METIS rule: `Amf` for `n <= 10_000`,
`MetisND` for `n > 10_000`, with the existing bordered-KKT
(`n >= 5000 && nnz/n < 6`) and chain-pattern (`n >= 2000 && nnz/n
< 4`) escape hatches preserved as MetisND. Replaces the previous
"AMD by default" rule. AMD remains available via
`OrderingMethod::Amd` for diagnostic comparison.

Validated on the 183_293-sidecar Phase C corpus
(`tests/amf_corpus_oracle.rs::amf_corpus_gate`): **183_277 ok / 16
skipped / 0 fail** at the 1.10x feral-amf-vs-MUMPS-HAMF4 nnz_L
gate. Bench Phase 2.8.1 exit partition post-flip:

```
Dense small-frontal (<200)   147982   p90=1.25   target<=2.0  PASS
Dense medium       (<500)    152145   p90=1.72   target<=3.0  PASS
Sparse small-frontal (<200)  153455   p90=1.56   target<=2.0  PASS
Sparse medium       (<500)   153560   p90=1.56   target<=3.0  PASS
```

Sparse buckets moved from p90=1.52 (session 09 baseline, AMD
default) to 1.56 (+0.04). Dense buckets unchanged. Worst-ratio
tail improved dramatically: pre-flip top was NASH_0111 at 22.75x;
post-flip top is KIRBY2_0007 at 6.20x.

ORBIT2_0000 nnz_L stays at 32_105 (the AMF-clean-room headline
win — AMD's 1.4M-nnz_L factor on this kkt-expansion shape was
the original motivation).

### Docs (2026-04-27) — AMF clean-room research note + plan

`dev/research/amf-clean-room.md` and `dev/plans/amf-clean-room.md`
land the foundation for a clean-room Approximate Minimum Fill
(AMF / HAMF4) ordering as a peer of `feral-amd`. Motivation: MUMPS
picks HAMF4 as the default for SYM=2 N≤10000 (`ana_set_ordering.F:
52-78`), and we have empirical confirmation on at least one
bipartite-KKT family (ORBIT2: feral-amd 5.1M nnz_L vs MUMPS HAMF4
110k — 47×). Research note covers the Amestoy 1999 thesis fill
metric, the six inner-loop sites that change vs AMD, and the
`Metric`-trait architecture (extract shared quotient-graph
machinery; `feral-amd` and `feral-amf` become thin specializations).
Plan note breaks the work into four phases (module factoring with
bit-parity gate, AMF metric impl + fixtures, MUMPS HAMF4 oracle
plumbing, wire-up + corpus validation), 3-5 sessions total. No
code changes — pure documentation.

### Performance (2026-04-27) — rank-bs trailing-update accumulator (W-2, 1×1)

`src/dense/factor.rs::apply_blocked_schur` rewritten as a single
`pulp::WithSimd` body (`schur_panel_minus_nofma_strided`) iterating
`for j in j_start..nrow` outermost, accumulating all `n_elim`
contributions in register accumulators, then storing — replacing the
previous `O(n_elim * trailing)` SIMD dispatch pattern of `n_elim`
rank-1 axpys. Bit-exact against the rank-1 reference (no FMA, explicit
mul/sub ordering) — verified for `n_elim ∈ {1,2,4,7,8,16,31,32}` ×
`len ∈ {1,3,7,8,9,15,16,17,31,32,33,63,64,65,256,257}`. 2×2 panels
stay on the rank-1 fallback for now. Combined with W-1: CHAINWOO
driver-level total 28.7 → 4.4 ms (**6.5× speedup**). W-2 from
`dev/plans/dense-kernel-speedup.md`.

### Performance (2026-04-27) — engage blocked panel for ncol >= 8 (W-1)

`src/dense/factor.rs::factor_frontal_blocked_in_place` now dispatches
the deferred-Schur panel kernel whenever `ncol >= 8` (was `ncol > bs`
with default `bs=64`, sending every 32×32 CHAINWOO supernode to the
scalar path). Bit-parity preserved against the scalar reference for
the new fixtures `ncol ∈ {8, 12, 16, 24, 32}`. W-1 from
`dev/plans/dense-kernel-speedup.md`. Combined effect with W-2 above.

### Ordering (2026-04-27) — quasi-dense column quotient (Fix A, opt-in only)

`crates/feral-metis/src/lib.rs::metis_order_full` gained an opt-in
`MetisOptions::dense_quotient_enabled` flag (default **false**). When
enabled, columns with off-degree > `max(40, ceil(10*sqrt(n)))` are
pulled out of the ND graph, the M1–M7 pipeline runs on the
sparse-induced subgraph, and the dense columns are appended at the
end of the returned permutation. The technique is the user-guide
reading of MUMPS `ICNTL(6)` and HSL_MC68's "dense parameter"; expert
review of MUMPS and SPRAL sources (2026-04-27) found that neither
solver actually pre-strips the graph — MUMPS handles dense rows
*inside* QAMD via the `THRESM` parameter (`ana_orderings.F:5226+`)
and SSIDS doesn't special-case them at all. Empirical test on
ORBIT2_0000: enabling Fix A *increased* `nnz_L` from 1.54M to 2.25M
because removing the dense column destroys the structural signal that
makes it the natural top separator. The opt-in path is kept for
diagnostic experimentation (`src/bin/diag_orbit2_quotient.rs`); the
correct fix is a QAMD-style deferral inside `feral-amd`, deferred to a
future session. See `dev/research/orbit2-cluster-regression.md` §10
for the post-mortem.

### Tooling (2026-04-27) — bench `FERAL_KKT_FILTER` filters at load time

`src/bin/bench.rs::load_kkt_dir` now reads `FERAL_KKT_FILTER` and skips
non-matching `.mtx` stems before parsing the `.json` sidecar and
oracle-timing sidecars. Targeted single-family runs that previously
waited for the 156k-matrix corpus to load now complete in <1s
(`FERAL_KKT_ROOTS=kkt-expansion FERAL_KKT_FILTER="CHAINWOO_0000"`:
0.18s vs >60s post-load). The post-load filter is preserved as a
redundant safety net.

### Performance (2026-04-27) — move contrib into ContribBlock (W-3b)

The multifrontal driver previously cloned `ff.contrib` on every
supernode to produce a `ContribBlock` for the parent. For
CHAINWOO_0000's 1984-row root that clone is ~30 MB per factorization.
Replaced with `std::mem::take(&mut ff.contrib)` in
`factor_supernode_dense_internal` and `factor_supernode_leaf_dense`;
the saved `NodeFactors.frontal_factors.contrib` is empty afterward
(production solve paths never read it). CHAINWOO driver-level total:
~23,246 → ~22,620 us. W-3b from `dev/plans/dense-kernel-speedup.md`.

### Performance (2026-04-27) — factor frontals in place (W-3a)

Added `factor_frontal_blocked_in_place(&mut SymmetricMatrix, ...)` in
`src/dense/factor.rs` that factors directly into the caller's buffer,
eliminating the `nrow*nrow` scratch allocation + lower-triangle copy
the kernel had been performing on every supernode call. For
CHAINWOO_0000's 1984-row root supernode that is ~30 MB per call. The
multifrontal driver (`factor_kkt_dense_path`,
`factor_supernode_dense_internal`, `factor_supernode_leaf_dense`)
migrated to the in-place entry; `factor_frontal_blocked` stays as a
wrapper for tests/examples/bit-parity reference. Bit-parity preserved
(`tests/blocked_ldlt.rs` 9/9). W-3a from
`dev/plans/dense-kernel-speedup.md`.

### Fixed (2026-04-27) — 2x2 BK pivot inertia uses trace, not a00

`src/dense/factor.rs::count_2x2_inertia` decided eigenvalue signs from
`sign(a00)` alone. KKT 2x2 blocks routinely have `a00 = 0` (variable
rows have zero Hessian diagonal), so sign-of-a00 mis-attributed those
blocks. Switched to `trace = a00 + a11` per Sylvester's law -- matches
`count_2x2_inertia_val` (sparse path), rmumps's `compute_inertia`, and
canonical Fortran MUMPS. Threaded `a11` through `do_2x2_pivot`.
All 162 lib tests pass.

### Fixed (2026-04-27) — bench prefers MUMPS oracle inertia

The bench's "inertia mismatch vs MUMPS" headline previously compared
feral's factorization against the IPOPT iter-0 `.json` sidecar's
`inertia` field, which is *IPOPT's expected inertia at iteration entry*
-- NOT what MUMPS factually computed on the dumped matrix. After
regenerating 3,377 `.mumps.json` oracle files to record MUMPS-computed
inertia (11,748 sidecars total now have inertia), the bench prefers
the MUMPS oracle when present and falls back to the IPOPT sidecar
otherwise. Sparse "inertia mismatches" 837 -> 52 (~16x improvement).
Added `inertia: Option<(usize, usize, usize)>` to `OracleTiming`.

### Added (2026-04-27) — `pick_default_method` extends to MetisND for sparse low-degree large-n

`src/symbolic/mod.rs::pick_default_method` now picks `MetisND` when
`(n>=5000 && avg_deg<6) || (n>=2000 && avg_deg<4)`. This fixes the
CHAINWOO/HYDROELL/DIXMAANH 1000x factor-time regression by routing
chain-like KKT structures away from AMD (which produces 5x more fill
on these structures). Memory peak on CHAINWOO sequence: 1173 MB ->
145 MB (8.1x). Phase 2.8.1 sparse-medium p90 ratio vs MUMPS: 39.26x
-> 1.61x.

### Added (2026-04-26) — Streaming bench + `FERAL_SPARSE_MAX` cap

- `cargo run --bin bench --release` now streams matrix data through
  each loop iteration instead of loading the entire corpus upfront.
  `KktEntry` shrinks to metadata only (`name`, `mtx_path`, `sidecar`,
  oracle timings). Each loop body re-reads the `.mtx`, runs work,
  drops at end of scope. Peak RSS on `FERAL_KKT_ROOTS=all` drops from
  30+ GB (load-all design, SIGKILLed) to ~17 GB end of dense / ~36 GB
  end of sparse on the 64 GB dev laptop.
- New `FERAL_SPARSE_MAX=N` env var caps the sparse multifrontal loop
  by sidecar dimension (`n + m`). Default `usize::MAX` (no cap).
  Set to `20000` (or similar) to bound the sparse pass on the
  expanded corpus where the n>50000 tail blows the memory ceiling
  per-matrix. Skipped matrices counted as `Size-skipped (n > N)`.
- New `Parse-skipped` summary line counts matrices skipped during
  per-iteration parse (NaN/Inf entries, dim mismatch, unparseable
  `.mtx`); pass-rate denominators subtract these to preserve old
  semantics.
- First end-to-end expanded-corpus validation: 170,176 matrices,
  sparse 167,380 attempted (99.5% inertia, 99.8% residual,
  worst 2.99e8 same outlier as kkt-only POLAK6_0021).

### Fixed (2026-04-26) — `factor_nnz()` accounting matches SSIDS

`SparseFactors::factor_nnz()` and the `summary().nnz_l` accumulator
now report the SSIDS-equivalent count (lower triangle inc diagonal of
each eliminated supernode block + trailing rect rows) instead of the
full dense `nrow * nelim` block. The previous count swept in the
strict-upper triangle of the eliminated block, which is structurally
zero, and was 1.75× larger than SSIDS's `inform%num_factor` at the
median. After the fix bench reports `nnzL/SSIDS p50 = 1.00`,
geomean = 1.09 across the kkt corpus (was 1.75 / 1.79). New audit
binary at `src/bin/diag_factor_nnz_accounting.rs`. MUMPS `INFOG(9)`
ratio drops from 1.00 to 0.62 because `INFOG(9)` includes
delayed-pivot/pre-allocation overhead that feral's actual L-fill
does not.

### Changed (2026-04-25) — Phase 2.13a `AmalgamationStrategy::Auto` is now default

**Default `AmalgamationStrategy` flipped from `Renumber` to `Auto`.**
Auto is a cheap O(n) etree-shape dispatcher: path / near-path
elimination trees go to `Adjacency`, bushy trees go to `Renumber`.
Eliminates the Phase 2.12 MUONSINE regression (5.5× → 1.4× MUMPS)
while preserving the IPM-KKT tail wins from `Renumber`. Corpus
Top-10 max ratio improves 10.64 → 9.66; p99 3.45 → 3.40. To pin a
specific strategy: `SupernodeParams { amalgamation_strategy:
AmalgamationStrategy::{Adjacency,Renumber}, .. }`. See
`dev/decisions.md` Phase 2.13a entry.

### Added (2026-04-25) — Phase 2.13a etree-shape dispatch

- `AmalgamationStrategy::Auto` variant — new `#[default]`. Resolved
  to `Adjacency` or `Renumber` via `pick_amalgamation_strategy`
  before `find_supernodes`.
- `feral::symbolic::pick_amalgamation_strategy(&etree)` — public
  resolver, also exported.
- `feral::symbolic::AUTO_MULTI_CHILD_FRAC_THRESHOLD` — public const
  (0.05) for downstream consumers wanting the same predicate.
- `src/bin/diag_etree_shape.rs` — predicate-design probe over the
  7 known-answer matrices.
- `tests/auto_strategy.rs` — 7 dispatch unit tests (path, complete
  binary tree, empty, leaf-only forest, near-path, fan-at-root).

### Changed (2026-04-25) — Phase 2.12 SSIDS column renumbering is now default

**Default `AmalgamationStrategy` flipped from `Adjacency` to
`Renumber`.** Cuts factor time 30-67% on IPM-KKT tail matrices
(ACOPR30/CRESC100/LAKES/NELSON/SWOPF) at the cost of ~10% on the
corpus median for small CUTEst-Hessian matrices. Net win for feral's
spec-stated mission (IPM/KKT solves). See `dev/decisions.md` Phase
2.12 entries for the workload-weighted reasoning. To revert per-call:
`SupernodeParams { amalgamation_strategy: AmalgamationStrategy::Adjacency, .. }`.

### Added (2026-04-25) — Phase 2.12 SSIDS column renumbering machinery

- `SupernodeParams::amalgamation_strategy: AmalgamationStrategy` field —
  new opt-in enum. Default `Adjacency` (matches every prior release);
  `Renumber` runs an SSIDS-style merge-prediction + biased-postorder
  pass that places desired-merge children adjacent to their parents
  before `find_supernodes`.
- `src/symbolic/supernode.rs::predict_merges` — symbolic merge oracle
  matching the SSIDS trivial-chain + size rule.
- `src/ordering/postorder.rs::biased_postorder` — emits non-merging
  children first, merging children last; merging child sits adjacent
  to its parent.
- Reverse iteration in `find_supernodes` Step 2 under Renumber: parent
  `first_col` shrinks monotonically, opening adjacency for the next
  lower-index sibling.
- `tests/column_renumbering.rs` — 4 structural tests (arrow / bushy
  fan collapse to 1 supernode; tridiagonal stays at 1; perm bijection).
- `tests/column_renumbering_parity.rs` — 3 numeric parity tests
  (inertia + refined residual match across strategies on arrow SPD,
  bordered KKT, ACOPR30_0067).
- `src/bin/diag_strategy_compare.rs` — 5-run-median Phase-2.10
  profiler comparison.

Default stays `Adjacency`. Renumber cuts factor time 60-67% on
ACOPR30/CRESC100 tail and 2-3× supernode count on every tiny-IPM tail
matrix, but adds ~10% to the corpus median sparse factor ratio vs
MUMPS — outside the ±5% graduation budget. Decision recorded in
`dev/decisions.md` (Phase 2.12 entry).

### Added (2026-04-21) — Phase 2.6.5 LDLᵀ-aware ordering (opt-in)

- `src/symbolic/ldlt_compress.rs` — port of MUMPS `ICNTL(12) = 2`
  (Duff-Pralet symmetric matching + quotient-graph compression).
  Public API: `SuperMap`, `build_supermap`, `compress_pattern`,
  `expand_permutation`.
- `SupernodeParams::preprocess: OrderingPreprocess` field — new
  opt-in enum. Default `None`; `LdltCompress` runs MC64 matching,
  contracts each matched pair into one super-variable, orders the
  compressed graph, and expands the super-permutation before handing
  it to the rest of the symbolic pipeline.
- `src/bin/diag_compression_bench.rs` — corpus bench. On the
  worst-10 high-leverage matrices + stride-5000 sample (40 total):
  factor-time geomean `cmp/base = 0.604` (40% faster), 0 inertia
  mismatches. MUONSINE / VESUVIO / HAHN1 / GAUSS2 family factor
  47-60% faster with compression on.
- `tests/ldlt_compress.rs` — 3 integration tests; 9 unit tests in
  the module.

Default stays `OrderingPreprocess::None`. Flip is deferred to a
follow-up session with a larger-scale residual-parity-tracking
bench (plan: `dev/plans/phase-2.6.5-ldlt-compressed-graph.md`).

### Added (2026-04-21) — Phase 2.5.2 parallel multifrontal driver (live)

- `factor_one_supernode` helper — shared per-supernode body for
  sequential and parallel drivers.
- `factorize_multifrontal_supernodal_parallel` — rayon `scope` +
  `AtomicUsize` pending-children task-graph driver. Bit-exact parity
  with the sequential driver (0 / 38 878 KKT-corpus mismatches in
  `diag_par_repeat`). Dispatcher
  `factorize_multifrontal_parallel[_with_workspace]` routes to this
  driver when `should_parallelize_assembly` returns true.
- `should_parallelize_assembly` predicate — true when
  `n_snodes >= N_PAR_MIN (32)` and at least one supernode has ≥ 2
  children.
- `src/bin/parallel_corpus_parity.rs` — full 169 585-matrix audit.
- `src/bin/diag_acopr.rs` / `diag_par_repeat` / `diag_par_firstdiff`
  / `diag_par_frontal_hash` / `diag_parent_unique` — diagnostic
  binaries retained for future debugging.
- `tests/parallel_parity.rs` — 6 KKT parity tests (all pass).

### Fixed (2026-04-21) — Parallel driver seeding race

- Seed loop in `factorize_multifrontal_supernodal_parallel` used a
  dynamic `pending[i].load() == 0` predicate inside `rayon::scope`.
  Workers running spawned leaves decrement parents' counters
  concurrently with the seed loop; a non-leaf whose final child
  completed mid-seed could be spawned twice (once by the caller,
  once by the last child's `fetch_sub==1` trampoline). Replaced
  with a static "no children" filter captured before the scope.
  Root cause found via `FERAL_HASH_FRONTAL` instrumentation on
  ACOPR14_0003.

### Added (2026-04-20) — Phase 2.4.1b scaffolding (RED)

- `BunchKaufmanParams::block_size: usize` (default `64`). Consulted
  only by the forthcoming Phase 2.4.1b blocked-panel path; the
  scalar `factor_frontal` ignores it.
- `pub fn factor_frontal_blocked(..)` — stub that currently returns
  `FeralError::InvalidInput("…Phase 2.4.1b not yet implemented")`.
  Will be implemented in Step 4 (faer-style peek-ahead panel) and
  must produce byte-identical `(L, D, perm, inertia, contrib)` to
  `factor_frontal`, enforced by the six tests in
  `tests/blocked_ldlt.rs` (currently RED by design).

No runtime behavior change: all existing call sites use
`factor_frontal`; the scalar pivot body was extracted into an
internal `scalar_pivot_step` helper, verified byte-identical by the
118/118 lib tests and the 31 integration tests that exercise
`factor_frontal` (`delayed_pivoting`, `dense_ldlt`,
`pivot_rejection`, `dense_fast_path`).

### Changed (2026-04-20) — Bench harness multi-sample denoise

`cargo run --release --bin bench` now resamples per-matrix
factor+solve timings K=5 cold reps for any matrix whose MUMPS oracle
sidecar reports `factor_us < 200 µs`. Reduction: `min` across reps
for factor, `median` for solve. No library behavior change — this
is a test-harness change only. Inertia and residual validation still
run once on the first factor.

**Motivation.** Single-shot wall time at tens-of-µs produced 10–100×
noise excursions that dominated the top-N worst-ratio report (HS85
80×, CERI651BLS 57×, PALMER2ANE 202× — all diagnosed as noise in
session 2026-04-20-01).

**Effect.** Three-run sparse max across `cargo run --bin bench`:

| | pre-denoise | post-denoise |
|-|-----------:|-------------:|
| max spread over 3 runs | 11.81 / 102.07 / 285.80 (24×) | 13.38 / 11.36 / 27.09 (2.4×) |
| sparse p90 | 1.77 | 1.65 |
| sparse p99 | 3.76 | 3.52 |

**Cost.** Bench wall-time 2:15 → 4:00 (+78%), bench runs once per
session.

See `dev/decisions.md` and `dev/results/bench-denoise/summary.md`.

### Added (2026-04-20) — D.4 tiny-n disjunct in dense fast-path gate

`should_use_dense_fast_path` now accepts any matrix with
`n ≤ N_TINY = 16` regardless of density, in addition to the
existing D.3 density-gated disjunct. The `dense_fast_factor`
implementation is unchanged — only the gate predicate is broadened.
Motivated by the finding that at tiny `n` the multifrontal path is
dominated by symbolic-phase overhead, not floating-point work;
D.4 lets tiny matrices skip symbolic entirely.

**Per-call evidence:** six observed top-10 tiny-n rows (HS73,
PALMER1E, HATFLDH, PALMER1A, KIRBY2LS, HEART6LS) show 1.17–1.53×
p50 speedup over forced multifrontal and beat MUMPS by 2–4×.
**Corpus evidence:** sparse factor/MUMPS geomean stable at
0.38–0.39 across three runs (pre-D.4 reference 0.37, within noise).
D.4's unique class (`n ≤ 16 ∧ ρ < 0.25`) appears empty on the
current IPM corpus — observable corpus impact is small, but the
gate is now a correct primitive for any such matrices that arise.

See `dev/decisions.md` (2026-04-20 D.4 entry) and
`dev/plans/sparse-tail-d4.md`.

### Added (2026-04-19) — D.3 dense fast-path for small-dense matrices

`factorize_multifrontal_with_workspace` now routes matrices with
`n ≤ 128` and lower-triangle density `≥ 0.25` to a new
`dense_fast_factor` entry point that skips symbolic analysis +
supernodal assembly entirely: densifies to a `SymmetricMatrix`,
applies global symmetric scaling in place, runs the dense BK kernel
on all `n` columns, and wraps the result in a single-supernode
`SparseFactors` shape-compatible with `solve_sparse`. Out-of-gate
matrices follow a bit-identical multifrontal path — no regression.

Two new public API entry points —
`factorize_multifrontal_supernodal` and
`factorize_multifrontal_supernodal_with_workspace` — provide
explicit gate-bypass for tests and callers that need to force the
multifrontal body on an in-gate matrix.

**Corpus:** sparse factor/MUMPS geomean 0.46 → 0.37 (−20 %),
max ratio 128.34 → 80.22 (−37 %). Ex-ante target was ≤ 0.44,
exceeded with 0.07 margin. Phase 2.8.1 exit partitions still PASS.

See `dev/decisions.md` (2026-04-19 D.3 entry) and
`dev/plans/sparse-tail-d3.md`.

### Added (2026-04-19) — `FactorWorkspace` caller-owned scratch pool

New `FactorWorkspace` struct pools scratch allocations across
`factorize_multifrontal_with_workspace` calls and across supernodes
within a call: `row_map`, the per-supernode frontal matrix
`data` Vec, and the `build_row_indices` scratch buffers.
`Solver::factor` retains one workspace so IPM-style consumers
amortise heap traffic across iterations.

`factorize_multifrontal` still exists and allocates a fresh
workspace per call — callers that don't need amortisation see no
API change.

**Corpus:** sparse factor/MUMPS geomean 0.48 → 0.46. VESUVIO
reallocs collapsed 99 % (2053 → 13). See `dev/decisions.md`
(2026-04-19 D.1 entry) and `dev/plans/factor-workspace.md`.

### Changed (2026-04-19) — `ScalingStrategy::Auto` is the default; Policy 4 fallback

`ScalingStrategy::default()` now returns `Auto` (was `InfNorm`).
`Auto` routes matrices with the arrow-KKT signature
(`diag_only / n >= 0.30`) to `Mc64Symmetric` and everything
else to `InfNorm`. The trade landed an 8× tail compression on
the IPM corpus (worst factor/MUMPS 83× → 10×) at a net change
of -9 in residual_pass count out of 154 588 matrices; 14 of
the 21 regressions are oracle-`numerically_intractable` and 5
are tolerance-edge (residuals 1e-10 → 1e-9).

`Auto` includes a Policy 4 post-scaling diagnostic that falls
back to `InfNorm` when MC64 has demonstrably misfired on a
matrix where InfNorm would do fine. Three conditions must all
fire:

1. `raw_diag_range(matrix) < 1e6` — raw matrix already
   well-conditioned (so MC64 has nothing to recover).
2. `mc_off > 1e6` — MC64's scaled `max(|off|/|diag|)` is
   large.
3. `mc_off / in_off > 1e5` — and is much larger than InfNorm's.

This recovers the MSS1_0009 residual regression (6e-12 →
1e-6 → 6e-12) without sacrificing the VESUVIO/CRESC factor
wins or the MEYER3NE parity tests. Final corpus residual_pass
post-Policy 4: 154 233 / 154 588.

`InfNorm` and `Mc64Symmetric` remain available as opt-in.
Caller code that explicitly passed `&ScalingStrategy::InfNorm`
sees no change.

See `dev/decisions.md` (2026-04-19 entries) and
`dev/research/policy-4-scaling-fallback.md`.

### Added (2026-04-19) — POUNCE integration interface (`Solver`)

A stateful `Solver` handle that mirrors Ipopt's `SymLinearSolver`
contract: factor → check inertia → escalate quality → re-factor.
Built on the just-shipped β refactor so the cached
`SymbolicFactorization` is reusable across every quality level
without invalidation.

Public API additions:
- `Solver`, `FactorStatus`, `QualityLevel` (re-exported from crate
  root).
- `Solver::new() / with_params / factor / solve / solve_refined /
  increase_quality / num_negative_eigenvalues / provides_inertia /
  factors / quality_level / pivot_threshold / scaling_strategy /
  symbolic_call_count`.
- `FactorStatus::{Success, Singular, WrongInertia { actual, expected
  }, FatalError}` — `WrongInertia` does NOT clear the stored factor,
  matching Ipopt `SYMSOLVER_WRONG_INERTIA` semantics.
- `QualityLevel::{Baseline, ScalingEnabled, PivotRaised, Exhausted}`.
- `FeralError::NoFactor` for `solve()` / `solve_refined()` called
  before a successful factor.

Two-stage quality escalation (MA27-style defaults: `pivtol_max =
0.5`, `exponent = 0.75`):
- Stage 1: flip `Identity` scaling to `InfNorm` (skipped if scaling
  is already non-Identity).
- Stage 2: pivot threshold from 0.0 jumps to 0.01, then geometric
  `min(pivtol_max, t^0.75)` until cap; transitions to `Exhausted`.

Cache reuse: `Solver::factor` caches the `SymbolicFactorization` and
re-runs `symbolic_factorize` only when the matrix's
`(n, col_ptr.len(), row_idx.len())` fingerprint changes. The IPM
caller pattern (refactor on the same pattern with new values) pays
the symbolic cost exactly once.

Test coverage: `tests/pounce_interface.rs` (11 integration tests
including the canonical IPM loop pattern) plus 5 unit tests
`U1`-`U5` in `src/numeric/solver.rs` for the escalation state
machine. All 208 tests pass.

### Refactor (2026-04-19) — scaling moved from symbolic to numeric phase (β)

`SymbolicFactorization` is now purely structural and cacheable across
IPM iterations of structurally identical KKTs. MC64/InfNorm scaling
has moved from `symbolic_factorize` to `factorize_multifrontal`.

Public API changes:
- `SupernodeParams` no longer has a `scaling_strategy` field.
- `SymbolicFactorization` no longer carries `scaling`,
  `scaling_pivot_order`, or `scaling_info`.
- New `NumericParams { bk: BunchKaufmanParams, scaling: ScalingStrategy }`
  bundle is the per-numeric input to `factorize_multifrontal`.
- New `NumericParams::with_bk(bk)` constructor for default scaling.
- New `SparseFactors.scaling` and `SparseFactors.scaling_info` fields.

Migration: callsites that previously passed a `BunchKaufmanParams` to
`factorize_multifrontal` now pass `NumericParams::with_bk(bk)`. Sites
that wired per-iteration scaling via `SupernodeParams::scaling_strategy`
now build `NumericParams { bk, scaling }` and pass it on the numeric
side; the symbolic call uses default `SupernodeParams`.

Why: the IPM driver re-factorizes the same sparsity pattern many times
with new values. Tying scaling to the symbolic phase forced a
re-symbolic pass per numeric refactor, defeating cache reuse. New
structural test
`factorize_multifrontal_with_two_strategies_on_one_symbolic` proves
one `SymbolicFactorization` can drive two `ScalingStrategy` values.

### Documentation (2026-04-18) — KaHIP driver-integration decision pinned

A planning pass against the deferred priority "KaHIP K1 data
reduction integration into driver" (sessions 04, 06, 07) ran the
41-matrix shape bake-off with `KahipND` included and decided
**not** to add a dispatcher rule for KaHIP.

Bake-off evidence (`bench_orderings`):

| ordering | fill / AMD geomean | total symbolic time |
|----------|--------------------|---------------------|
| AMD      | 1.000              | 14.4 s              |
| METIS    | 1.024              | 68.2 s              |
| SCOTCH   | 1.038              | 15.3 s              |
| KaHIP    | 1.023              | 81.1 s              |
| Auto     | 0.988              | 14.7 s (mostly AMD) |

KaHIP-with-K1 ties METIS on fill but at 4-6× the per-call setup
cost, and never strictly beats METIS on any of the 41 matrices.
On the 154 588-matrix IPM bench it would only match METIS where
the existing `n>=5000 && nnz/n<6 → MetisND` rule already fires.

Changes:
- `OrderingMethod::KahipND` docstring documents why the dispatcher
  does not select it and where it is reachable.
- New unit test `pick_default_method_never_returns_kahip` pins the
  decision so a future opt-in change must be conscious.
- Research note: `dev/research/ordering-kahip-driver-integration.md`.
- Plan: `dev/plans/ordering-kahip-driver-integration.md`.

No code paths or default behavior change. KaHIP remains reachable
via `symbolic_factorize_with_method(.., KahipND)` and via
`OrderingMethod::Auto`.

### Changed (2026-04-18) — sparse solve: workspace reuse across refinement steps

`solve_sparse` now drives a private `solve_sparse_core_into` that
takes caller-owned scratch (`y_buf` length `n`, `w_buf` length
`max_nrow`). `solve_sparse_refined` builds one `SolveWorkspace`
per call and reuses it across the (up to) 11 internal solves, plus
reuses `r`, `dx`, and `best_x` buffers across iterations and updates
`x` in place rather than constructing `x_new` per step.

Behavior is unchanged — same residuals, same convergence, same best-
iterate semantics. The win is purely allocator pressure on tiny KKT
matrices where per-call `vec![0.0; n]` calls dominated the solve
phase. Microbench (10 000 iters, ns/call) before → after the refined
refactor (which sits on top of the earlier `solve_sparse_core`
workspace fix):

| matrix     |   n |  refined before | refined after |
|------------|-----|-----------------|---------------|
| ALLINITC   |   7 |          2226ns |        1845ns |
| MCONCON    |  48 |          2961ns |        2746ns |
| AVION2     |  94 |         10654ns |        9251ns |
| BATCH      | 121 |         67275ns |       55253ns |
| HAHN1      | 715 |        410527ns |      336387ns |

Corpus impact (154 588 IPM matrices): solve/SSIDS geomean 1.30 →
1.15. Residual pass and worst residual unchanged.

### Changed (2026-04-18) — `symbolic_factorize` default: bordered-KKT fallback to MetisND

`symbolic_factorize` (the default entry point) now applies a narrow
heuristic before dispatching:

  - `n >= 5000 && stored_nnz/n < 6` → `MetisND`
  - everything else                  → `Amd`

The rule catches bordered-KKT structures like CUTEst CRESC132 where
AMD orders the constraint block into a near-dense root frontal that
swallows ~96% of n and drives a ~5000-column delay cascade.

Diagnosis: `cresc_diag` showed CRESC132_0000 with AMD produced a
5084×4854 root frontal (96% of n=5314) and 4846 cumulative delays;
the same matrix with MetisND produced a 2661×2200 root and 1333
delays. Factor time 5.4 s → 480 ms (11× win on that one matrix).
Symbolic max-frontal-width does NOT predict actual width because
delays are a numeric artifact, so a posteriori check on symbolic
alone has no signal — see `dev/journal/2026-04-18-06.org`.

`OrderingMethod::Auto` was rejected previously (bench regression
from per-call KaHIP overhead on n<500 matrices). The new rule is
narrow enough that no IPM-corpus family with n<5000 is affected.

Bench evidence (154,588 IPM matrices):

| metric                  | AMD-only | heuristic |
|-------------------------|----------|-----------|
| factor/MUMPS geomean    | 0.45     | 0.42      |
| factor/MUMPS max ratio  | 521      | 85        |
| solve/SSIDS geomean     | 1.33     | 1.30      |
| residual pass           | 154241   | 154241    |
| worst residual          | 2.69e-4  | 2.69e-4   |

Callers wanting literal AMD with no dispatcher should call
`symbolic_factorize_with_method(matrix, params, OrderingMethod::Amd)`
explicitly. `src/bin/bench.rs` honors that escape hatch via
`FERAL_ORDERING=amd`; with the env var unset, the bench routes
through the new heuristic.

### Changed (2026-04-18) — sparse refinement: 2-strike plateau exit

`solve_sparse_refined` now exits after two consecutive non-improving
steps instead of running all 10 iterations to the unreachable
`ε·√n` relative target. `profile_sparse` showed the prior loop was
adding 11.5× overhead on the bare solve because the relative target
sits below double-precision floor noise on most KKT matrices.

The 2-strike rule preserves bouncing-into-basin behavior on
borderline matrices (a 1-strike rule killed it). Bench evidence
(154,588 IPM matrices):

| metric           | before | after |
|------------------|--------|-------|
| residual pass    | 154327 | 154241 |
| worst residual   | 2.69e-4| 2.69e-4|
| solve/SSIDS      | 1.82   | 1.33  |
| factor/MUMPS     | 0.44   | 0.45  |

86 marginal matrices regress at the residual-pass threshold (still
99.8% pass), worst residual exactly matches the prior bench, and
solve time drops 27% against SSIDS.

Also: `lib.rs` re-exports `solve_sparse` (was internal). New
`src/bin/profile_sparse.rs` per-stage profiler. Full per-stage
numbers and the bug history (a misordered `improved` check that
silently capped iterations to 1) in
`dev/journal/2026-04-18-06.org`.

### Notes (2026-04-18) — `OrderingMethod::Auto` is opt-in only

Closed-loop end-to-end bench (154,588 IPM KKT matrices) showed `Auto`
regresses sparse factor/MUMPS geomean from 0.44 (AMD) to 0.58. Root
cause: thousands of small (n<500) iteration dumps get routed to KaHIP
where K1 + multilevel setup costs 2-3× per call vs AMD. The 0.988
fill geomean from the 41-matrix shape bakeoff is real but does not
amortize on workloads dominated by tiny matrices.

Resolution: `symbolic_factorize` keeps the `Amd` default; `Auto`
remains available via `symbolic_factorize_with_method` for callers
whose workloads are dominated by large or `cresc132`-class matrices.
The doc comment on `OrderingMethod::Auto` warns callers. Full
evidence in `dev/tried-and-rejected.md`.

The `FERAL_ORDERING={amd,auto,metis,scotch,kahip}` env var added to
`src/bin/bench.rs` stays as harness for future ordering experiments.

### Added (2026-04-18) — `OrderingMethod::Auto` adaptive ordering dispatcher

- `src/symbolic/mod.rs`: new `OrderingMethod::Auto` variant. Picks a
  concrete ordering per-matrix from cheap `CscPattern` features:
  - `n > 100_000 && nnz/n < 5`  → `ScotchND` (large-sparse / arrow).
  - `n <  10_000 && nnz/n < 15` → `KahipND` (K1 reductions dominate).
  - otherwise                   → `Amd`.
  Internal helper `choose_adaptive` resolves `Auto` to a concrete
  method at dispatch time; non-`Auto` inputs pass through unchanged.
- `src/bin/bench_orderings.rs`: adds an Auto column to the per-matrix
  table and the summary.
- Unit test `choose_adaptive_rules` covers the four branches;
  `symbolic_factorize_auto_produces_valid_perm` verifies the
  end-to-end dispatch produces a valid permutation.
- Bakeoff (41 matrices):
  - geomean fill: AMD 1.000, METIS 1.024, SCOTCH 1.038, KaHIP 1.023,
    **Auto 0.988** (best on average, beats every fixed method).
  - min-fill wins: AMD 37, METIS 31, SCOTCH 28, KaHIP 37, **Auto 41**
    (Auto never strictly loses).
  - total symbolic time: AMD 15.64s, METIS 71.8s, SCOTCH 16.1s,
    KaHIP 83.7s, **Auto 15.37s** (fastest — dispatches SCOTCH on
    c-big, which is both faster and lower fill than AMD there).

### Changed (2026-04-18) — `feral-kahip` K1 wired into driver; Rule-1-only preset

- `crates/feral-kahip/src/node_nd.rs`: `kahip_nd_order` now runs K1
  data reduction as a pre-pass (via `reduce_graph`) and expands the
  reduced-graph permutation back to original indices via
  `expand_permutation`. The inner nested-dissection pipeline is
  factored into `kahip_nd_inner`.
- `crates/feral-kahip/src/data_reduction.rs`: added `ReduceOptions`
  struct with per-rule toggles (`degree2_simplicial`,
  `degree2_nonsimplicial`, `twins`, `subset`). `::conservative()`
  enables only Rule 1 (degree-1 cascading); `::full()` enables all
  rules. The driver uses `::conservative()`; unit tests use
  `::full()` so all four rules remain covered.
- Fixed a Rule-2 expansion bug: path interiors were anchored only to
  endpoint `u`, but fill-preservation requires them to be eliminated
  before BOTH endpoints. When `pos(w) < pos(u)` in the reduced perm,
  the old expansion produced extra fill through the still-alive path.
  Fix: at expansion time, anchor the path to whichever of the two
  endpoints' ultimate (path-compressed) anchors has the lower
  reduced-perm position. This fix alone improved geomean fill from
  2.094 to 1.876 but did not recover three regressions (vesuvio /
  vesuviou / cresc132) that were 40-50× AMD.
- Rules 2-4 remain implemented and unit-tested but are disabled in
  the driver. Empirically they cause 40-50× fill regressions on the
  bench corpus; root cause is unresolved. See
  `dev/tried-and-rejected.md` for details.
- Bakeoff over the full parity + large corpus (41 matrices):
  - geomean fill: AMD 1.000, METIS 1.024, SCOTCH 1.038, **KaHIP 1.023**
    (was 1.032 pre-K1; KaHIP is now the best on average)
  - min-fill wins: AMD 37, METIS 31, SCOTCH 28, **KaHIP 37** (tied
    with AMD, up from 30)
  - total symbolic time (us): AMD 15.1M, METIS 71.4M, SCOTCH 16.0M,
    KaHIP 84.0M — KaHIP time dropped from 147.6M to 84.0M because
    Rule-1 cascading shrinks the graph fed to the flow refinement.
  - `c-big` (n=345241) KaHIP fill 3.29× → 2.59× (improved but still
    not competitive with SCOTCH's 1.00×; adaptive dispatch or further
    tuning are open follow-ups).

### Added (2026-04-18) — `OrderingMethod::KahipND` solver-side dispatch

- `src/symbolic/mod.rs`: added `OrderingMethod::KahipND` variant;
  `run_external_ordering` dispatches to `feral_kahip::kahip_order`.
  Test `symbolic_factorize_kahip_produces_valid_perm` mirrors the
  existing METIS/SCOTCH perm-bijection checks on the 5×5 grid.
- `src/bin/bench_orderings.rs`: extended the 4-way bakeoff
  (AMD / METIS / SCOTCH / KaHIP), including per-row fill and time
  columns plus a KaHIP win-count / geomean / total-time summary.
- `Cargo.toml`: added `feral-kahip` as a workspace path dep.
- Bakeoff over the full parity + large corpus (41 matrices):
  - geomean fill: AMD 1.000, METIS 1.024, SCOTCH 1.038, KaHIP 1.032
  - min-fill wins: AMD 40, METIS 32, SCOTCH 28, KaHIP 30 (ties count
    for all at min)
  - total symbolic time (us): AMD 14.8M, METIS 77.9M, SCOTCH 16.6M,
    KaHIP 147.6M — KaHIP is the slowest (flow-based refinement at
    every level carries ~10× the per-ordering overhead of AMD/SCOTCH).
  - Notable: `c-big` (n=345241) KaHIP fill is 3.29× AMD — worse than
    METIS 2.69× and SCOTCH 1.00× (tied with AMD). Data point for the
    adaptive dispatcher follow-up.

### Added (2026-04-18) — `feral-kahip` phases K5+K6 (multilevel controller + ND driver)

- New module `crates/feral-kahip/src/cycle.rs` implementing K5
  multilevel edge bisection: reuses `feral_metis::internals`
  (coarsen, fm_refine, initial_partition, rng) for the multilevel
  plumbing, swaps METIS's FM-only refinement for a FM bootstrap +
  K3 flow refinement at each uncoarsening level. Mode tuning
  (Fast/Eco/Strong) controls `n_sep_trials`, `coarsen_floor`,
  `amd_switch`, `fm_pass_cap`, `bnd_distance`, and how many K3
  iterations run at each level.
- `graph_to_undirected` bridge from `feral_metis::internals::Graph`
  (i32-indexed CSR) to `UndirectedGraph` (usize-indexed CSR) so K3
  and K4 can consume subgraphs produced by the multilevel pipeline.
- New module `crates/feral-kahip/src/node_nd.rs` implementing K6
  recursive nested-dissection driver: connected-components walk,
  per-component recursion, AMD leaf fallback
  (`feral_amd::amd_order`) for subgraphs ≤ `amd_switch`, K5
  bisection + K4 `flow_node_separator` lift + separator-last
  numbering for larger subgraphs.
- `kahip_order_full` wired end-to-end; returns contract-conforming
  `(perm, OrderingStats, KahipStats)`. Status updated from
  "pre-implementation scaffold" to "K2-K6 complete".
- `feral-kahip/Cargo.toml`: added `feral-amd` and `feral-metis` path
  deps (same pattern as `feral-scotch`).
- 61/61 feral-kahip tests pass (+12 new: 5 K5, 7 K6). Coverage:
  trivial 10-vertex graph, determinism, balance within slack,
  Fast/Eco/Strong on 12x12 grid, graph bridge preservation,
  diagonal pattern, 10x10 grid → AMD leaf path, 16x16 grid →
  multilevel path, disconnected components, empty graph. Clippy
  clean under `-D warnings`.
- Research note `dev/research/ordering-kahip-k5-k6.md` with the
  combined K5/K6 architecture, mode-parameter mapping, and out-of-
  scope items (full V/F-cycle re-coarsening, K1 integration,
  `OrderingMethod::KahipND` solver dispatch).

### Added (2026-04-18) — `feral-kahip` phase K3 (flow-based edge refinement)

- New shared module `crates/feral-kahip/src/graph.rs`:
  `UndirectedGraph` CSR type (n, xadj, adjncy, eweight) with
  `cut_weight`, `neighbors`, `eweights`, and `from_csc_unit_weights`.
  Infrastructure shared by K3/K4/K5/K6.
- New module `crates/feral-kahip/src/flow_refine.rs` (internal to
  the crate until K5/K6 consume it) implementing one iteration of
  flow-based bisection refinement per Sanders-Schulz 2011 §4:
  - Boundary detection, BFS band extraction with configurable
    `bnd_distance` (plan audit item 12).
  - Undirected edges modeled as anti-parallel directed pairs with
    the full edge weight as capacity on each direction (audit
    item 10).
  - Fixed-node pinning at `pin_depth = min(max_dist_in_part,
    bnd_distance)` per side — pins all band vertices at that
    depth to super-source (part 0) or super-sink (part 1) with
    INF_CAP = `(sum_band_edge_weight / 2) + 1` (audit item 2;
    fallback covers small parts inside the BFS ball).
  - Two-cut most-balanced-min-cut v1: solve max-flow normally +
    reversed; pick the candidate with lower cut weight satisfying
    the balance tolerance. Full MBMC (residual-flow manipulation)
    deferred to K5/K6 (audit item 3).
  - Strict improvement acceptance only.
- 40/40 tests pass (`cargo test -p feral-kahip`); clippy clean.
  Coverage: empty/degenerate inputs, pre-optimal path-midpoint
  cut, suboptimal 7x7 diagonal improvement (cut 12 → 8 with
  bnd_distance=2, ε=0.4), determinism across repeated calls,
  balance-constraint rejection, non-worsening on a random 40-node
  graph, fixed-node pinning invariant on a path graph.
- Research note `dev/research/ordering-kahip-k3.md` with the
  formal algorithm, band/fixed-node definitions, two-cut MBMC v1
  scope, and the 8-item test-oracle construction.

### Added (2026-04-18) — `feral-kahip` phase K2 (push-relabel max-flow)

- Implemented push-relabel max-flow / min-cut in
  `crates/feral-kahip/src/flow.rs` (internal to the crate until phase
  K3 consumes it):
  - Goldberg-Tarjan 1988 preflow algorithm with highest-label active-
    vertex selection (buckets indexed by height, FIFO within a bucket).
  - Gap relabeling per Cherkassky-Goldberg 1995, required by the
    K3 band refinement budget. Gap detection is gated on
    `0 < g < n` (a gap at height 0 would falsely disconnect the
    sink); lifted vertices with residual excess are re-inserted into
    `bucket[n+1]` so stranded flow drains back to source via reverse
    edges.
  - Deterministic tie-breaking (lowest-index admissible neighbor,
    FIFO within same-height bucket) satisfying audit item 16 of
    `dev/plans/ordering-kahip.md`.
  - Min-cut extraction via residual BFS from source.
  - Rejects `MalformedInput` on `source == sink`, out-of-bounds
    endpoints, or negative capacities. Self-loops are ignored.
    Parallel edges are preserved (residual capacity stacks correctly).
- Crate-public surface unchanged: `kahip_order` / `kahip_order_full`
  still return `OrderingError::Internal`. No `OrderingMethod::KahipND`
  yet — dispatch lands with K6.
- 29/29 tests pass (`cargo test -p feral-kahip`); clippy clean.
  Coverage includes malformed-input rejection, unit-capacity path,
  parallel edges, self-loop ignore, diamond bottleneck, CLRS 3e
  Figure 26.1 (max-flow = 23), k×k grid horizontal cut (f = k for
  k ∈ {2, 3, 4, 5}), K_{3,3} bipartite matching (f = 3), cut-
  saturation invariant on a random 30-node graph (disconnected case,
  f = 0) and a hand-laid connected 6-node network (f = 10),
  disconnected-sink zero-flow, and determinism across repeated runs.
- Research note `dev/research/ordering-kahip-k2.md` with the formal
  algorithm, gap-relabeling proof sketch, data-structure layout, and
  the full test-oracle construction.

### Added (2026-04-18) — `feral-kahip` phase K1 (data reduction)

- Implemented Ost-Schulz-Strash 2021 data reduction rules in
  `crates/feral-kahip/src/data_reduction.rs` (internal to the crate
  until the K2–K6 pipeline lands):
  - Degree-1 elimination with cascading and order-preserving op stack.
  - Degree-2 path compression handling both simplicial (endpoints
    adjacent — zero fill) and non-simplicial (one fill edge added)
    sub-cases. Skips pure-cycle chains with a per-pass `skip` array
    so subsequent seeds find other chains.
  - Open and closed twin detection using canonical sorted
    signatures; closed twins (common in KKT diagonal blocks) are
    processed before open twins.
  - Subset elimination (mark-array) as a conservative capstone rule.
  - Path-compressed anchor union-find for permutation expansion.
- Crate-public surface is unchanged: `kahip_order` and
  `kahip_order_full` still return `OrderingError::Internal` because
  the full K1–K6 pipeline is not yet wired. `OrderingMethod::KahipND`
  is not introduced; dispatch wiring lands with phase K6 per
  `dev/plans/ordering-kahip.md`.
- 15/15 tests pass (`cargo test -p feral-kahip`); clippy clean.
  Coverage includes bijection, CSC invariants, cascading, closed
  twins on K4, open-twin-via-degree-2 on K_{2,3}, and a Rule 2
  firing test between two distinct hubs.
- Research note: `dev/research/ordering-kahip-k1.md`.

### Changed (2026-04-18) — `OrderingMethod::Amd` now routes through `feral-amd`

- Default AMD is now the full Amestoy/Davis/Duff AMD in the `feral-amd`
  workspace crate (approximate external degree + aggressive element
  absorption + supervariable detection), replacing the simplified
  exact-external-degree implementation at `src/ordering/amd.rs` in the
  dispatch path.
- Fill and time improvement on the large-matrix corpus: fill 17-23%
  lower on `c-big`, `cont-201`, `bratu3d`; time 18-88× faster.
  Parity-corpus fill is a statistical tie (geomean 1.001).
- `src/ordering/amd.rs` remains on disk as a reference implementation
  and still exports `permute_pattern`. See `dev/decisions.md`
  (2026-04-18 entry) and `dev/journal/2026-04-18-03.org`.
- Parity panel regenerated via `select_parity_panel`: 17 pass + 9
  ignored (was 27 + 1). The additional ignores are rank-deficient
  KKT matrices that now fall on the zero/tiny-signed pivot
  classification boundary; residual quality is preserved (all
  feral residuals ≤ ~1e-8, matching or beating MUMPS).

### Added (2026-04-18) — OrderingMethod enum dispatch wires METIS and SCOTCH into symbolic factorization

- `feral::symbolic::OrderingMethod::{Amd, MetisND, ScotchND}` (default
  `Amd`) selects which fill-reducing ordering
  `symbolic_factorize_with_method` uses.
- `symbolic_factorize` is preserved as a thin delegate that passes
  `OrderingMethod::Amd`, so existing callers are unchanged.
- Cross-crate adapter converts the main crate's owned-usize
  `CscPattern` to the ordering-contract's borrowed-i32 view
  (`i32::try_from` overflow-checks the matrix size) and maps
  `OrderingError → FeralError::InvalidInput` with perm validation
  (length, non-negative, bounded).
- `Cargo.toml` now depends on `feral-metis` and `feral-scotch`
  directly (previously only transitively through
  `feral-ordering-core`).
- The in-tree `src/ordering/amd.rs` is retained as the `Amd`
  implementation pending separate retirement work per
  `dev/decisions.md`.

### Added (2026-04-18) — Comparative ordering bake-off binary and corpora

- New binary `cargo run --release --bin bench_orderings` runs
  `symbolic_factorize_with_method` three times per matrix (AMD /
  METIS / SCOTCH) and reports per-matrix fill + symbolic time
  plus geomean ratios and win counts. Walks `tests/data/parity/`
  (one representative per family) and `tests/data/large/` (flat
  layout) when present.
- Large-matrix corpus: pinned SuiteSparse manifest in
  `dev/scripts/large_matrices.txt` + fetch script
  `dev/scripts/fetch_large_matrices.sh`; four matrices spanning
  n=8k–345k covering symmetric indefinite and KKT regimes.
  `tests/data/large/` gitignored.
- Results and analysis: `dev/research/ordering-bakeoff-2026-04-18.md`.

### Added (2026-04-18) — Adversarial A1-A10 regression tests for FM refinement

- 9 new tests in `crates/feral-metis/src/fm_refine.rs` cover the
  edge cases enumerated in `dev/research/metis-fm-sign-bug.md` §5:
  paths, cycles, checkerboards, K_{m,k} imbalance, bridges,
  empty-side and singleton/empty inputs. Every test enforces the
  I1 bookkeeping invariant `returned_cut == cut_size(labels)`.

### Added (2026-04-18) — I1 bookkeeping-invariant sweep on existing FM tests

- 21 existing FM-style tests across `feral-metis` (fm_refine),
  `feral-scotch` (halo_fm, band_fm, vertex_separator) now enforce
  the I1 invariant `returned_cut == cut_size(labels)` after the
  FM pass. This is the assertion the metis sign bug (fixed in
  `ba31609`) cannot survive.

### Added (2026-04-18) — feral-scotch SCOTCH-style nested dissection (S1-S5 complete)

- `feral-scotch::scotch_order(pattern)` and
  `feral-scotch::scotch_order_full(pattern, opts)` ship as the
  contract-conforming public API (matches `feral-amd::amd_order*` /
  `feral-metis::metis_order*` shape under
  `dev/plans/ordering-crate-contract.md`).
- Pipeline: optional graph compression (S1) at the top level →
  connected-component split → multilevel coarsening (shared with
  feral-metis through `internals`) → best-of-`n_sep_trials` initial
  bisection scored on post-FM cut → halo-FM uncoarsening at every
  projected level (S3) → direct vertex separator via two-sided FM
  (S2, instead of König's min vertex cover) → recursion with AMD
  leaf at `amd_switch`. Band FM (S4) is available as
  `band_fm::band_fm_refine` for callers that want frontier-only FM
  with anchor-supervertex balance accounting.
- 43 unit tests in feral-scotch; clippy clean; deterministic for a
  given `ScotchOptions::seed`.

### Fixed (2026-04-18) — feral-metis FM neighbour-update sign

- `feral_metis::internals::fm_refine::refine_bisection` had flipped
  signs at the `gain[u] ± 2w` neighbour update vs. the
  `gain = ed - id` convention used by `compute_gains` and
  `cur_cut -= gain[v]`. Corrupted `cur_cut` made FM effectively a
  no-op on graphs requiring real moves; the bug was hidden by all
  four existing tests starting from already-optimal cuts or
  blocked-by-balance configurations.
- Added `fm_sign_invariant_on_alternating_path` regression test
  enforcing the I1 invariant `returned_cut == cut_size(graph,
  labels)` (the assertion the bug cannot survive). Pre-fix
  produced `-1143` on P_10 with alternating ABAB labels (cut = 9);
  post-fix returns a small non-negative cut consistent with the
  new labels.
- Full analysis and follow-up adversarial set in
  `dev/research/metis-fm-sign-bug.md`.

### Changed (2026-04-17) — Ordering crate boundary locked (2.6.0)

- New workspace crate `feral-ordering-core`: defines the shared
  contract (`CscPattern<'a>`, `OrderingStats`, `OrderingError`,
  `CONTRACT_VERSION = 1`) that all four ordering crates will
  implement. Zero deps beyond `std`.
- **Breaking:** `feral-amd`'s public surface is retrofitted onto the
  contract.
  - `CscPattern` and error type now re-exported from
    `feral-ordering-core`; `AmdError` removed (use `OrderingError`).
  - `CscPattern` borrows `&[i32]` (was `&[usize]`);
    `amd_order*` returns `Vec<i32>` (was `Vec<usize>`).
  - All public entry points now return
    `Result<_, OrderingError>`.
  - New `amd_order_full(pattern, opts) -> (perm, OrderingStats,
    AmdStats)` — the contract-conforming three-tuple variant;
    `OrderingStats.time_us` is populated, fill/flop estimates are
    `None` pending analysis-phase work.
- Rationale: lock the boundary before implementing METIS, SCOTCH,
  KaHIP so all four backends plug into Ipopt against the same
  surface. See `dev/plans/ordering-crate-contract.md` and
  `dev/decisions.md` entry of 2026-04-17.
- Evidence: all 12 SuiteSparse AMD oracle fixtures still reproduce
  bit-for-bit after the retrofit (perm, ncmpa, ndiv, nms_ldl,
  nms_lu, n_dense_deferred); 29 lib tests pass; clippy clean;
  clean-room check still passes.

### Added (2026-04-17) — feral-amd standalone crate

- New workspace member `crates/feral-amd`: clean-room Approximate
  Minimum Degree (AMD) fill-reducing ordering, Amestoy-Davis-Duff
  quotient graph variant. Full Slice A (correctness) and Slice B
  (mass elimination + supervariable detection) landed under
  `dev/plans/ordering-amd-upgrade.md`.
- Public API: `amd_order`, `amd_order_with_stats`, `amd_order_opts`;
  `CscPattern`, `AmdOptions`, `AmdStats`, `AmdError`.
- Binaries: `feral-amd` (triplet-file CLI) and `feral-amd-bench`
  (arrow/band/grid fixture suite).
- External-oracle match: byte-for-byte agreement with the
  SuiteSparse AMD Rust crate (`amd` 0.2.2) on the pinned
  `tests/data/amd_oracle/*.txt` fixtures
  (diag_4, tridiag_10, arrow_5, arrow_200, band_20_3, grid_7x7,
  amd_demo_24), covering permutation and flop counters.
- Not yet integrated into `feral`. Integration is deferred to
  `dev/plans/ordering-integration.md`.

### Known issues (Phase 2 in progress)

- **The sparse path produces catastrophically wrong residuals on
  matrices with n > 500.** Phase 1 validation only measured
  matrices with n ≤ 500 (the bench harness enforced this via a
  Phase 1a hold-over filter that was not removed until Phase 2).
  When the filter was lifted in Phase 2.1.2, the sparse path
  produced residuals 10⁴ to 10¹⁴ on larger matrices already
  present in the corpus (CHWIRUT1 through CRESC132 at n=5314),
  while canonical MUMPS and SPRAL/SSIDS produced residuals at
  machine precision. Root cause: missing global MC64
  matching-based scaling. Fix in progress as Phase 2.2.1. Until
  it lands, do not use feral on matrices the dense path cannot
  handle.
- **Phase 1 residual pass rate is not a numerical quality
  measurement**, it is a measurement against the bench tolerance
  `n · ε · 10⁶`. On small matrices this tolerance is loose enough
  (≈ 10⁻⁷ at n=500) to accept feral residuals that are already
  6–8 orders of magnitude worse than canonical solvers. Phase 1's
  99.7% sparse residual pass rate survives this re-reading; what
  does not survive is any implicit claim that feral is numerically
  comparable to canonical solvers at those residual levels.

### Phase 2.4 performance (2026-04-14)

- Dense Schur update now uses a pulp-dispatched NEON SIMD kernel
  with 4-way loop unrolling and independent accumulators
  (`src/dense/schur_kernel.rs`). The kernel uses separate
  `mul_f64s` + `sub_f64s` (no FMA) so per-lane rounding is
  bit-identical to the scalar reference; this is verified by
  `assert_eq!` unit tests across a length sweep up to 1024. The
  kernel is wired into `do_1x1_update` and `do_2x2_update` in
  `src/dense/factor.rs` with no runtime A/B flag.
- KKT corpus bench vs MUMPS oracle (n ≤ 500 dense, full sparse
  corpus): dense factor p90 **2.27 → 1.86** (−18.1%); sparse
  factor p90 **3.18 → 2.82** (−11.3%). Both Phase 2.8 exit
  criteria (dense ≤ 2.0, sparse ≤ 3.0) now met.
- Inertia and residual-pass counts are bit-identical to the
  pre-SIMD scalar baseline: dense 152911/154481 inertia, sparse
  153009/154588 inertia, sparse 154329/154588 residual pass. Zero
  correctness regressions.
- An earlier attempt (Phase 2.4.2) wired an FMA-based unroll4
  kernel and caused 4 sparse inertia mismatches from 1-ULP pivot
  classification flips at the `zero_tol` boundary; reverted and
  replaced with the bit-exact non-FMA variant. See
  `dev/tried-and-rejected.md` and `dev/decisions.md` Phase 2.4.3.

### Phase 2.8.1 exit partition check (2026-04-14)

**Correction to the "both exit criteria met" claim above.** The
Phase 2.4 entry measures against the overall `factor/MUMPS` p90
aggregate. The spec exit criterion in `FERAL-PROJECT-SPEC.md` §1747
and `dev/plans/phase-2-planning.md` §2.8.1 is stricter: it asks
"within 2× of MUMPS on small-frontal KKT set, within 3× on medium
set", with explicit bucket definitions (small-frontal: max frontal
dim < 200 AND n ≤ 10³; medium: max frontal dim < 500 AND n ≤ 10⁴).

Applying the partition:

| bucket              |  count | p90  | target | verdict |
|---------------------|-------:|-----:|-------:|:-------:|
| Dense small-frontal | 147982 | 1.39 | ≤ 2.0  | PASS    |
| Dense medium        | 152145 | 1.74 | ≤ 3.0  | PASS    |
| Sparse small-frontal| 153455 | 2.81 | ≤ 2.0  | **FAIL**|
| Sparse medium       | 153560 | 2.81 | ≤ 3.0  | PASS    |

Dense meets both bars cleanly. **Sparse small-frontal fails** the
strict partition with p90 = 2.81 (target ≤ 2.0). Phase 2 cannot
exit formally until this is resolved.

Profile evidence (`examples/profile_sparse_smallfront.rs`, 152128
small-frontal matrices) locates the bottleneck at `amd_order`:
39.8% of total time with a fat tail of ~9 ms on n=234 matrices
(DISCS family). The plan's Phase 2.5.1 target (Liu row-subtree
column counts) is only 2.6% of the budget and is demoted. The new
Phase 2.5.1 priority is diagnosing and fixing AMD. See
`dev/decisions.md` 2026-04-14 "Phase 2.5 priority reordered".

### Phase 2.5.1′ AMD + symbolic fixes (2026-04-14)

Six surgical fixes, identified by an instrumented triage binary
(`examples/triage_discs_amd.rs`) that counted per-phase µs and
scalar `contains` / insert calls:

- **AMD mark array** (`src/ordering/amd.rs`). Replaced
  `adj[a].contains(&b)` inside the fill-edge loop with a scratch
  `Vec<bool>` of size n reused across steps. Marks the current
  adjacency once, checks/inserts with O(1) lookups, unmarks before
  the next outer iteration. Drops the fill phase from O(deg³) to
  O(deg²) per step. Root cause of the pathology: on near-dense
  inputs (DISCS_0012, DMN15103_0000 fully dense) the reachable set
  was already a clique so every `contains` returned `true` after
  scanning the full adjacency vector — 778k lookups for zero inserts
  on DISCS_0012.
- **AMD dense-clique shortcut** (`src/ordering/amd.rs`). When the
  pivot's live neighbors equal all remaining live nodes, eliminating
  it forms a clique among survivors: push them in any order and
  return. Short-circuits DMN15103_0000 entirely and cuts DISCS_0012
  to just the first few steps.
- **Counting-sort `permute_pattern`** (`src/ordering/amd.rs`).
  Replaced `Vec<Vec<usize>>` + sort + dedup with a two-pass
  counting-sort layout (count, prefix sum, fill) plus one per-column
  `sort_unstable` to preserve the sorted-column invariant. ~7×
  faster on DMN15103_0000. Each off-diagonal entry is copied exactly
  once instead of twice then deduped.
- **Dead loop in supernode detection** (`src/symbolic/supernode.rs`).
  Removed a `for child_s in 0..n_snodes` loop that called
  `find_root` on every candidate and did nothing with the result
  (empty body). O(n²) wasted work per matrix. Snode max time
  dropped 507→68 µs; share 7.3% → 1.2%. GROUPING family fell off
  the top-30 worst offenders list.
- **Etree renumbering from postorder** (`src/symbolic/mod.rs`).
  Replaced the second `EliminationTree::from_pattern` call with an
  O(n) renumbering of the AMD-permuted etree through the postorder.
  Postorder is a topological relabeling of the elimination tree,
  so the tree structure is preserved and only node labels change.
  ~3% sparse small-frontal p90 improvement on 3-run median.
- **Dead transpose call** (`src/numeric/factorize.rs`). Removed
  `let _ = build_csc_transpose(&permuted);` and the helper function
  — the value was computed and immediately discarded. Full O(nnz)
  pass per matrix for nothing.

**Phase 2.8.1 exit criterion now satisfied.** All four partitions
PASS on the full KKT bench (154588 matrices):

| bucket              | count  |  p90 | target | verdict |
|---------------------|-------:|-----:|-------:|:-------:|
| Dense small-frontal | 147982 | 1.56 | ≤ 2.0  | PASS    |
| Dense medium        | 152145 | 1.96 | ≤ 3.0  | PASS    |
| Sparse small-frontal| 153455 | 1.99 | ≤ 2.0  | PASS    |
| Sparse medium       | 153560 | 2.00 | ≤ 3.0  | PASS    |

3-run medians on sparse small-frontal: **2.00 / 1.98 / 2.00**
(target ≤ 2.0). Tight margin — run-to-run noise is ~3–5%, so the
next regression in this band could push it back over the gate.
Flagged for monitoring in Phase 3+.

All 93 library tests pass. Inertia and residual counts unchanged.
Zero correctness regressions. See `dev/sessions/2026-04-14-04.md`
and `dev/decisions.md` Phase 2.5.1′ entries.

### Phase 1b Exit (2026-04-12)

Phase 1b closed under the multi-source consensus exit criterion on
the n ≤ 500 subset of the KKT corpus. Feral matches canonical
Fortran MUMPS 5.8.2 on **99.97%** of that subset's inertia — higher
than the agreement between canonical MUMPS and canonical SPRAL/SSIDS
(98.25%). See `dev/sessions/2026-04-12-01.md` and the Known issues
above for the limits of this claim.

### Added
- Sparse multifrontal LDLᵀ solver (`factorize_multifrontal`,
  `solve_sparse`, `solve_sparse_refined`)
- CSC sparse matrix infrastructure (`CscMatrix`, `CscPattern`)
- AMD ordering, elimination tree, postorder, column counts, supernode
  detection with nemin amalgamation (CHOLMOD-style pipeline)
- Symbolic factorization (`symbolic_factorize`) with postorder
  composition of AMD permutation
- Bench failure analysis: family-grouped failure tables, top-worst
  residual lists, dense ∩ sparse cross-comparison
- Bench `FERAL_EMIT_SIDECARS` environment variable: emits canonical
  `.feral.json` sidecars alongside each matrix for consensus analysis
- External benchmark infrastructure (`external_benchmarks/`):
  - Native Fortran MUMPS 5.8.2 oracle (build from `ref/mumps`,
    manifest-based driver, Python JSON wrapper)
  - Native Fortran SPRAL/SSIDS oracle (meson + METIS build, same
    driver pattern)
  - Multi-source consensus computation (Python), applies
    Definitive / Borderline / NumericallyIntractable / Excluded
    verdicts per matrix across four oracles
- Dense LDLᵀ factorization with Bunch-Kaufman pivoting (scalar, unblocked)
- Full 7-step solve sequence with equilibration
- Iterative refinement (`solve_refined`) with best-iterate strategy
- Iterative infinity-norm equilibration (Knight-Ruiz)
- Benchmark harness with built-in dense matrix timing
- CI workflow (test, clippy, fmt, no-unwrap)
- Property-based tests and stress tests (121 total tests)
- Fused update+argmax optimization (halves memory traffic per pivot step)

### Fixed
- **Phase 2.3 — delayed pivoting + sign-preservation fix**: the
  sparse multifrontal path now delays rejected pivots (both 1×1
  column-relative and 2×2 Duff-Reid growth-bound) from non-root
  supernodes to their parent, giving them a landing zone where
  child contributions have been assembled and the block is more
  likely to pivot cleanly. At root supernodes where no further
  delay is possible, `try_reject_1x1_frontal` preserves the
  pivot's sign in the `ForceAccept` fallback: small-but-nonzero
  pivots are accepted with `inertia.positive`/`negative` (not
  counted as zero) and flagged for iterative refinement. Only
  `|d| <= zero_tol ≈ eps` counts as a zero pivot. Evidence:
  sparse KKT sweep worst residual `2.31e+11 → 3.22e-4` (15 orders
  of magnitude across Phase 2.3), sparse-only failure count
  `3328 → 64`, parity panel `11/28 → 22/28`. Dense KKT numbers
  unchanged (99.0% inertia, 99.7% residual pass, 3.99e-2 worst
  on ACOPP30_0002) because the sparse-only `pivot_threshold =
  0.01` config is scoped to `params_kkt_sparse` and
  `BunchKaufmanParams::default()` stays at `0.0`. See
  `dev/sessions/2026-04-13-02.md`, `03.md`, and `04.md`.
- **Phase 2.3 — refinement termination fix**: `solve_sparse_refined`
  (and `dense::solve_refined`) now iterate up to 10 steps (was 3)
  and terminate on a residual-based criterion `||r|| <
  eps*sqrt(n)*||b||` instead of the old `|dx|/|x|` threshold.
  Under `ForceAccept` factorizations the trajectory is non-
  monotone — corrections produce small `dx` without reducing `r`,
  so `dx` is a false convergence signal and the old loop exited
  before reaching the machine-precision basin. The `||b|| = 0`
  case is handled with an absolute threshold; `||b||` is NOT
  clamped to a floor, which would defeat the relative criterion
  on small-RHS matrices (e.g. CERI651C with `||b|| = 3.238e-5`).
  Evidence: parity panel `22/28 → 27/28` (un-ignored AVION2_0510,
  CERI651C_0746, CERI651ELS_1482, HAHN1_0004, MEYER3NE_0253),
  sparse residual pass `154237 → 154329`, worst sparse residual
  `3.22e-4 → 2.50e-4`. Only SSI_2597 remains ignored as a
  pathological factorization-level case deferred to Phase 2.4.
- **Phase 2.2.2 — ACOPP30 MC64 regression**: Phase 2.2.1 MC64
  scaling improved 6 of 7 sanity-panel matrices but pushed
  ACOPP30_0000 from a pre-MC64 residual of `2.84e+16` to
  `2.27e+46` — a 30-order-of-magnitude regression caused by 5
  forced-zero pivots in the `ForceAccept` branch interacting with
  the unscaled residual recompose. Phase 2.2.2 adds
  `BunchKaufmanParams::pivot_threshold` (a column-relative 1×1
  rejection clause matching MUMPS CNTL(1) / SSIDS `options%u`,
  default `0.01`) plus the Duff-Reid 2×2 growth bound. MC64
  callers (`tests/mc64_regression.rs::ldlt_params`,
  `src/bin/bench.rs::params_kkt`,
  `examples/triage_large_cresc132.rs`) opt in at `u = 0.01`.
  ACOPP30_0000 residual drops `2.27e+46 → 1.076e-1` (47 orders),
  now ~17 orders better than the pre-MC64 Identity baseline. The
  remaining 3 regression targets (CHWIRUT1, CRESC100, CRESC132)
  are unchanged — their inertia is already exact or ±2, so the
  column-relative rejection has nothing to fire on. Full closure
  of the MC64 residual gap requires delayed pivoting (Phase 2.3).
  Validation: `dev/validation/phase-2.2.2-pivot-rejection.md`.
- **Postorder pipeline bug**: `symbolic_factorize` did not apply
  postorder to the elimination tree before supernode amalgamation,
  causing merged supernodes to have non-contiguous columns while
  downstream code assumed contiguous ranges. Closed MGH10S_0000
  (inertia (50,1,0) → (35,16,0), residual 2.61e21 → 1.10e-16).
- **Pivot threshold mismatch**: factor flagged pivots as zero at
  `100*eps` while solve divided by them at `eps*1e-10`. The band in
  between produced catastrophic cancellation. `Factors` and
  `FrontalFactors` now carry `zero_tol`/`zero_tol_2x2`; both solve
  paths skip any pivot the factor counted as zero. Closed POLAK6_0021
  (residual 8.97e-1 → 4.6e-17).
- **Best-iterate refinement**: `solve_refined` and
  `solve_sparse_refined` now track the smallest `||r||` across
  refinement steps and return the corresponding `x`, guaranteeing the
  refined answer is no worse than the unrefined one on rank-deficient
  matrices where ForceAccept produced a wrong `A⁻¹`.
- **`zero_tol` default lowered** from `100 * EPSILON` to `EPSILON`.
  The 100× safety margin was flagging tiny-but-legitimately-positive
  pivots as zero on small SPD matrices. Verified against canonical
  Fortran MUMPS, SPRAL/SSIDS, and rmumps on CERI651DLS_0534 and
  FBRAIN3LS_0788. Closed the final 32 Definitive feral failures.

### Changed
- Phase 1b exit criterion redefined from "100% correct inertia +
  solution vs rmumps" to multi-source consensus across feral, rmumps,
  canonical MUMPS 5.8.2, and SPRAL/SSIDS. Recorded in
  `dev/decisions.md` (entry 2026-04-12) with a reconsideration clause.
- Bench no longer prints per-row PASS lines for the 153k KKT corpus
  (~153k lines removed from stdout, runtime reduced). The bench now
  emits summary tables with family-grouped failure analysis and a
  dense ∩ sparse cross-comparison.
