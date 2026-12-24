# Plan: memory held between factorizations (issue #268)

Sizes on an AC-OPF KKT built from case_ACTIVSg70k (n = 1,531,112; factor values
266 MB):

| candidate | MB | status |
|---|---:|---|
| second copy of the input pattern | 52 | done 2026-12-24 |
| `member_rows` (plus its `Vec` headers) | 13 | done 2026-12-24 |
| `permuted_pattern` | 80 | done 2026-12-24: delayed fronts use `static_rows` plus the delayed columns |
| `u32` for per-front `row_indices`, `perm`, `perm_inv` | 35 | open: wide change; needs solve timing and a rule for n >= 2^32 |
| `etree`, `col_counts` | 37 | done 2026-12-24: `column_structure()` rebuilds them; `factor_nnz` keeps the sum |
| `Supernode::row_indices` | 24 | done 2026-12-24: removed, nothing read its values |

Heap held by a `Solver` after 12 factorizations (counting allocator, two runs
each): 1018.0 -> 950.1 -> 803.6 MB on that matrix and 223.5 -> 207.3 -> 174.0 MB
on case13659pegase (start, first two rows, all done rows). Refactor time is
within run-to-run noise: fastest of 30 for the second step 475 -> 466 ms and
84 -> 78 ms.
