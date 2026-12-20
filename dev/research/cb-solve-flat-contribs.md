# The contribution-block solve without a per-front lock

Session 2026-12-19-03. Origin: pounce#965, whose reporter saw the back-solve
get slower with more threads on a multiconductor OPF case.

## Where the time went

Refined solve of a synthetic radial network (250,000 blocks of 3x3 on a random
tree, n = 750,000, 88,900 fronts, 152 cost units per front), 14-core M4 Pro
under heavy load, 0.26.0, ms per call:

- forward sweep: serial 12.2, 2 threads 21.1, 14 threads 26.8
- backward sweep: serial 9.8, 2 threads 8.3, 14 threads 4.7
- child lists, task plan and per-worker scratch: at most about 2 each

Only the forward sweep slows down. It is also the only sweep that took a lock
and allocated per front: every contribution block was its own `Vec`, stored in
one `Mutex<Vec<Option<Vec<f64>>>>` that each worker locked once per child and
once per front. The shares of the lock and of the allocation were not measured
separately. The loss is already there at 2 threads, so it is not only
contention at high counts. This tree clears the issue-#175 floor (64 units per
front), so the gate did not protect it.

## The change

Each block has a size fixed by the factor, `nrow - nelim`. All blocks now sit
back to back in one buffer owned by the pooled workspace; front `j` owns
`offsets[j]..offsets[j + 1]`. No lock and no allocation per front, in either
schedule. The arithmetic and the child order are unchanged, so the result bits
are too.

Memory: the buffer holds every block at once (the sum of `nrow - nelim`),
where the old code freed a block once its parent had read it.

## Result

Refined solve, best ms over 3 alternating runs of 15 calls, 0.26.0 -> this
change, same machine. Load average was about 14 at the start and 100 at the
end, so the last figures are the least reliable. The hash of the solution is
the same at every thread count and in both versions.

- 3x3 blocks, n = 750,000: serial 34.6 -> 33.7; 1 thread 35.9 -> 34.1;
  2: 38.4 -> 34.2; 4: 39.2 -> 27.1; 8: 52.8 -> 22.9; 14: 53.2 -> 23.2
- 5x5 blocks, n = 750,000: serial 42.1 -> 39.9; 1 thread 42.8 -> 40.2;
  2: 40.7 -> 34.6; 4: 49.9 -> 34.6; 8: 54.3 -> 28.0; 14: 54.6 -> 27.3
- 8x8 blocks, n = 720,000: serial 46.3 -> 43.9; 1 thread 46.9 -> 44.1;
  2: 44.1 -> 40.0; 4: 43.6 -> 36.4; 8: 50.8 -> 32.6; 14: 60.0 -> 49.9

## Against per-task stores

Session 2026-12-19-02 removed the same lock another way: blocks inside a task
in the worker's store, crossing blocks in one locked slot each. That needs no
new `unsafe`, but still allocates per front. Three-way comparison, best ms,
0.26.0 / per-task stores / flat buffer, load average 46-99:

- 3x3 blocks: 4 threads 53.6 / 39.1 / 43.2; 8: 56.3 / 41.1 / 33.0;
  14: 52.1 / 35.6 / 27.2
- 5x5 blocks: 4 threads 40.1 / 31.8 / 32.3; 8: 47.3 / 31.3 / 25.6;
  14: 45.7 / 31.1 / 27.1
- 8x8 blocks: 4 threads 71.0 / 61.9 / 48.9; 8: 57.2 / 51.7 / 41.0;
  14: 80.5 / 66.9 / 45.1

The flat buffer replaced the per-task stores for its speed at 8 and 14
threads. The price is that the ordering argument below now covers the blocks
too, not only `y`.

## Why the shared access is sound

Blocks are disjoint. Front `j` belongs to exactly one task, which writes its
block once. Its only reader is its parent, which runs later in the same task,
or in the parent task, which is spawned after this task's AcqRel decrement of
the pending counter. This is the argument the shared `y` vector already used.

Checked on `cb_workspace_reuse_ignores_stale_contributions`:

- ThreadSanitizer: no report. As a control, a write to the blocks after the
  parent is spawned is reported, at the parent's read.
- Miri, 8 schedules, smaller fixtures, stacked-borrows checks off: no report.
- Neither tool reports anything when the decrement is weakened to `Relaxed`,
  so that ordering rests on the argument above, not on a test.

## The #175 floor is now conservative

`issue175_cb_gate_calibration` rerun with the change on the same loaded M4 Pro,
tree-parallel / serial time at 2, 4 and 8 workers:

- narx_w1, 25 units per front: 0.79 0.57 0.57
- narx_w2, 28 units: 0.72 0.55 0.60
- narx_w4, 53 units: 0.71 0.40 0.38
- narx_w6, 74 units: 0.61 0.45 0.41
- narx_w8, 103 units: 0.73 0.47 0.42
- narx_w3, 305 units: 0.75 0.61 0.48

The table in `issue-175-cb-solve-gate-overhead.md` (1.08 at 25 units) came from
a 4-core container, so the two sets are not a before/after pair.
`MIN_COST_PER_FRONT` is unchanged: the floor was added for an end-to-end loss
on `NARX_CFy`, and lowering it should be checked there.

## What is left

About half of the refined solve above is outside the two sweeps (the residual
and the refinement vectors) and is serial. That now limits the speedup.

## Hardening after review (session 2026-12-20-02)

This replaces "the argument the shared `y` vector already used" above. Each
task made a `&mut [f64]` over all of `y`, which is an aliasing violation even
though the entries do not race. `y` is now `[SharedF64]`, an `f64` in a relaxed
`AtomicU64`, and its access needs no `unsafe`. The blocks still use a raw
pointer. They rely on every parent being numbered after its child, which
`cb_tree_is_ordered` checks when the workspace is built.

Rejected: cells behind a raw pointer plus a check of every row index. It cost
about 11 ms per refined solve at n = 750,000 (14 threads: 20.7 -> 32.0 ms).

Best ms, refined solve, before -> atomics, serial / 2 / 4 / 8 / 14:

- 3x3 blocks, n = 750,000: 32.7 -> 33.0, 33.3 -> 32.7, 25.1 -> 25.6,
  21.6 -> 21.6, 20.8 -> 20.8
- 6x6 blocks, n = 360,000: 18.9 -> 18.9, 16.8 -> 16.8, 15.1 -> 14.8,
  13.0 -> 12.9, 12.9 -> 12.6

Checks (Miri: tree borrows, 24 schedules, smaller fixtures):

- `cb_workspace_reuse_ignores_stale_contributions`: the old code fails 24 of
  24, 22 of them located in `solve.rs`. The new code fails 3 of 24, all inside
  `rayon-core` 1.13.0 (`scope/mod.rs:285`). A program of plain safe rayon
  scopes, with no FERAL code, gives the same report.
- `cb_parallel_solve_is_race_free_when_two_fronts_share_a_row`: 0 of 24 fail.
  With the atomics swapped for plain `f64`, 24 of 24 fail.
- ThreadSanitizer, reports inside `crossbeam_deque` suppressed: 0 reports in 3
  runs; 3 reports with plain `f64`.
