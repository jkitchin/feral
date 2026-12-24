# Plan: memory held between factorizations (issue #268)

Sizes on an AC-OPF KKT built from case_ACTIVSg70k (n = 1,531,112; factor values
266 MB):

| candidate | MB | status |
|---|---:|---|
| second copy of the input pattern | 52 | done 2026-12-24 |
| `member_rows` (plus its `Vec` headers) | 13 | done 2026-12-24 |
| `permuted_pattern` | 80 | open: read by the delayed-pivot fallback, by fronts when static rows are off, and by the memory model for the input nnz. Needs lazy building |
| `u32` for per-front `row_indices`, `perm`, `perm_inv` | 35 | open: wide change |
| `etree`, `col_counts` | 37 | open: public; `work_estimate` sums `col_counts` |
| `Supernode::row_indices` | 24 | open: public; the Schur split checks its length |

Heap held by a `Solver` after 12 factorizations (counting allocator, two runs
each): 1018.0 -> 950.1 MB on that matrix and 223.5 -> 207.3 MB on
case13659pegase. Median refactor time 630/636 -> 634/670 ms and 117/111 ->
111/117 ms, within run-to-run noise.
