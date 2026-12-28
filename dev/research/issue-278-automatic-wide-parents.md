# Issue #278: choose `WideParents` automatically

Follows `issue-278-shared-column-assembly.md` and
`wide-tree-contribution-memory.md` (the accumulators and their memory bound).

## Why it was opt-in

`WideParents` cost 2.6 to 4.1% on CRESC132, VESUVIO and sawpath: one small planned
front under 1,000 to 2,600 tiny children. Since #279 a child's update goes from its
front straight into the open accumulator, with no block allocated or packed, and no
search per row where its rows are consecutive. Those matrices are now faster:

| `WideParents` / `Off` | 2026-11-12 | now |
|---|---:|---:|
| CRESC132 | 1.041 | 0.910 |
| VESUVIO | 1.031 | 0.853 |
| sawpath | 1.026 | 0.918 |

## Where it still costs time

A planned parent pays once for its accumulator (allocate, lay out, free, and a
binary search per row of the blocks held before it opens). It gains per child added
after that. So the ratio of its children's blocks `B` (packed entries) to its front
area `A` should decide. First sweep, forests of 3 to 111 equal parents,
`WideParents` / `Off`:

| B/A of the typical planned parent | time ratio |
|---|---|
| 2.1 to 4.6 | 0.970 to 1.050 |
| 5.4, 6.5 | 0.976, 0.960 |
| 9.7 to 19 | 0.893 to 0.935 |
| 26 to 98 | 0.782 to 0.907 |

One row does not fit: 18x40x48, where only one parent is planned, reads 0.995 at 18.

## Rule

`EarlyAssembly::Auto`, the default: the plan of `WideParents`, only for parents with
`B >= 8 A`. Break-even is near 5; 8 leaves room for machines where an allocation costs
more. The child at which the accumulator opens is the same.

- **Memory.** The bound in `symbolic::accumulate_from` is argued parent by parent, so
  it holds for any subset of the plan: `Off`'s peak plus bookkeeping. Checked on the
  193 trees of `tests/wide_tree_memory.rs`: below `Off` on 83, never above it by more
  than the allowance.
- **Factors.** Bit-identical to `Off`: `tests/early_assembly_parity.rs`, pinned digests
  of the parent release included.
- **Parallel driver.** It ignores the scheme. Leaves of the kind this helps are far
  below `PAR_TASK_MIN_FLOPS`, so their tree is one task and the default `Solver` runs
  the sequential driver on it whatever the thread count.
- **`WideParents` stays** for callers who want the lowest peak whatever the time.

## Result

Time of a warm `Solver::factor` divided by that under `Off`, median of interleaved
rounds, 4-core VM (`examples/issue278_early_assembly.rs`). Two solvers that both run
`Off` differ by 0.96 to 1.04 (once 1.10, star of 30,000 leaves).

| one thread | B/A | `Auto` | `WideParents` |
|---|---:|---:|---:|
| shared columns, 300x40 to 10000x60 | 146 to 4918 | 0.37 to 0.81 | 0.37 to 0.80 |
| CRESC132, VESUVIO, sawpath | 19 to 394 | 0.85 to 0.92 | 0.85 to 0.92 |
| forest, 500 parents x 40 leaves x 6 columns | 2.2 | 1.007 | 1.052 |
| forest, 83 x 40 x 6 | 2.2 | 0.997 | 1.032 |
| forest, 64 x 100 x 8 | 11.5 | 0.949 | 0.928 |
| forest, 500 x 40 x 16 | 18.8 | 0.899 | 0.880 |
| matrices of the repository without a plan (57) | | 0.98 to 1.01 | 0.98 to 1.02 |
| 2D and 3D grid KKTs | | 0.99 to 1.00 | 1.00 to 1.01 |

| default `Solver`, 4 threads | `Auto` |
|---|---:|
| shared 300x40 | 0.747 |
| shared 1000x60 | 0.441 |
| shared 3000x60 | 0.456 |
| shared 3000x120 | 0.374 |
| shared 10000x60 | 0.440 |

**Unfavourable.**
- Working out the plan costs about 1% on trees of very many tiny fronts:
  forest of 500 x 200 x 2 (101,001 unknowns) 1.014, quartiles 1.001 to 1.029.
- `Auto` leaves some gains to `WideParents` between 3 and 8 (star of 300 x 3:
  1.008 against 0.899).

## Not done

- AC-OPF grids and POUNCE were not timed: neither is in this container. The grids
  gained nothing from `WideParents` before (`issue-278-shared-column-assembly.md`).
- The parallel driver still holds every block. It matters only for wide parents whose
  children are heavy enough to be tasks.
