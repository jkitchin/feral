# Plan: memory held between factorizations (issue #268)

Sizes on an AC-OPF KKT built from case_ACTIVSg70k (n = 1,531,112; factor values
266 MB):

| candidate | MB | status |
|---|---:|---|
| second copy of the input pattern | 52 | done 2026-12-24 |
| `member_rows` (plus its `Vec` headers) | 13 | done 2026-12-24 |
| `permuted_pattern` | 80 | done 2026-12-24: delayed fronts use `static_rows` plus the delayed columns |
| `u32` for per-front `row_indices`, `perm`, `perm_inv` | 35 | done 2026-12-24; n >= 2^32 is an error |
| `etree`, `col_counts` | 37 | done 2026-12-24: `column_structure()` rebuilds them; `factor_nnz` keeps the sum |
| `Supernode::row_indices` | 24 | done 2026-12-24: removed, nothing read its values |

Heap held by a `Solver` after 12 factorizations (counting allocator, two runs
each): 1018.0 -> 950.1 -> 803.6 -> 768.2 MB on that matrix and 223.5 -> 207.3 ->
174.0 -> 166.4 MB on case13659pegase (start, first two rows, analysis arrays,
`u32`). Refactor time is
within run-to-run noise: fastest of 30 for the second step 475 -> 466 ms and
84 -> 78 ms.

`u32` timing, serial, new/old, median of paired runs (12 on 13659pegase, 5 on
ACTIVSg70k): solve 0.98 and 0.97, four right-hand sides 0.99 and 0.99, refactor
0.96 and 0.96. Single pairs scatter from 0.54 to 1.59, so this shows no slowdown,
not a gain.

Not in the issue's list, still `usize`: `static_row_flat`, `perm`, the permute
cache. The front's `perm_inv` (12 MB as `u32` on ACTIVSg70k) is read by tests
only; removing it would be another breaking change.

POUNCE: `crates/pounce-feral/src/lib.rs` indexes `nf.row_indices` with entries of
the front's `perm`, both as `usize`. It needs `nf.pivot_row(i)` or casts when it
moves to the next feral release.
