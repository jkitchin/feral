# Plan: store SparseLu's U in one flat buffer (issue #232)

## Why

Phase timers on piperout-d27 (m = 17,470), one in-place `MarkowitzSuhl`
refactor, about 2.5 ms in total: setup 0.39, stage 1 0.67, kernel 0.72,
remap+sort of U rows 0.32, `u_above` build 0.19, rest about 0.3 ms. HiGHS
`HFactor::build` on the same basis in the same window: 2.1-2.3 ms.

The remap/sort and `u_above` passes walk `u_rows: Vec<Vec<(usize, f64)>>`,
one heap allocation per row, so each row costs a cache miss (about 18 ns per
row). dev/tried-and-rejected.md (2026-12-20, flat U staging buffer) showed
that a staging buffer copied back into per-row `Vec`s does not pay: the gain
needs `SparseLu` itself to hold U flat. The solves walk the same rows
(sparse_solve.rs notes the per-row allocation as a cost), so they should
gain too.

## Design

`RowStore<T>` (new, `src/lu/row_store.rs`): per row `start`, `len`, `cap`
into one `data: Vec<T>`.

- Reads: `Index<usize>` / `IndexMut<usize>` return the row slice, so every
  read site (`&self.u_rows[k]`, `.first()`, `.iter()`) is unchanged.
- Writes used by the FT update: `set(i, &[T])`, `take_into(i, &mut Vec)`
  (copy out, length 0), `insert(i, at, x)`, `remove(i, at)`. A row that
  outgrows its slot moves to the end of `data`; `compact()` reclaims space
  when the dead part exceeds the live part.
- Built at factor time from a CSR-shaped (`ptr`, entries) pair with no
  slack, reusing the old store's buffers.

Entry order inside every row is unchanged everywhere, so every
floating-point operation is the same: the 0.22 golden test
(`tests/lu_markowitz_golden.rs`) and the in-place digests must stay
bit-identical. That is the oracle for this refactor: it is a storage change
only.

`MarkowitzSuhl` writes U rows (original columns) straight into a flat
buffer in pivot order; `markowitz_into` remaps and sorts each segment in
place. The 0.22 rule and the non-Markowitz path keep producing per-row
`Vec`s and are converted (one copy). On `Err` the old factor is untouched:
the new U is built in a spare store and swapped in on success.

Second step, if the first pays: `u_above: Vec<Vec<usize>>` into the same
store.

## Tests

All existing LU tests (they exercise FT update, rollback, pivot-search
swaps, the solves and the invariant checks), plus unit tests for
`RowStore` (relocation, insert/remove order, compaction, take/set).
Digests: piperout `9faa0576dfeb71b2` (Suhl), `31399b05c1410d43`
(Markowitz), QPLIB_1157 `38793fd1e2dc6db0`, the 40-seed sweeps.

## Measure

Interleaved A/B (`ab2.sh`) on piperout and QPLIB_1157, fresh and in place,
for both rules; plus phase timers. Reject (and record) if no gain.
