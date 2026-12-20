# A second Markowitz pivot rule for LP bases (Suhl-Suhl layout), issue #232

## Why a second rule

`LuPivoting::Markowitz` is held bit-identical to 0.22 (decisions.md
2026-11-13, PR #234): pounce's active-set QP uses it as a rank-reveal
probe, and a change to the search's duplicate-copy budget made QGFRDXPN
cycle. That budget is a property of a lazy heap over `(count, column)`
entries, so the rule cannot be served by any cheaper search structure
(an exact ordered-map walk was tried and was slower,
tried-and-rejected.md 2026-12-20).

Measured on discopt's piperout-d27 basis (m = 17,470, 50,762 nnz, 76% of
the columns single-entry slacks), callgrind per factorization:

| phase | feral `Markowitz` | HiGHS `HFactor::build` |
|---|---|---|
| triangular part + setup | ~20M Ir | 10.0M (`buildSimple`) |
| kernel search + elimination | ~8M | 2.7M (`buildKernel`) |
| post (L/U assembly) | ~8M | 3.3M (`buildFinish`) |
| total | ~43M (3.6 ms min) | 15.9M (2.06 ms min) |

The gap is in every phase and comes from representation, not one hot
spot: one active structure (column lists with row back-pointers) mutated
entry by entry through the whole triangular part, the lazy heap the 0.22
contract needs, and per-row `Vec` U.

## The method (Suhl and Suhl 1990, `suhl1990computing`)

LP bases are mostly triangular. Suhl and Suhl factor them in two stages:

1. **Triangular part, counts only.** Column singletons, then row
   singletons, found by count updates on the original matrix. No entry of
   the matrix changes in this stage:
   - a column-singleton pivot `(i, j)` has an empty L column; removing row
     `i` only lowers the counts of the columns in row `i` (no row count
     changes, so it creates column singletons only);
   - a row-singleton pivot `(i, j)` has a one-entry U row; removing column
     `j` only lowers the counts of the rows in column `j` (it creates row
     singletons only).
   So the stage needs the column-wise matrix, a row-wise pattern, two count
   arrays and two stacks; its L and U entries are read straight from `A`.
   A row singleton still has to pass the threshold test against the live
   part of its column; one that fails is left to the kernel.
2. **Kernel (nucleus), threshold Markowitz.** Only the rows and columns
   left after stage 1 are loaded into the active structure, renumbered
   densely. Rows and columns sit in doubly linked lists by count. The
   search visits counts `c = 1, 2, ...`, columns of count `c` then rows of
   count `c`; a candidate `(i, j)` needs `|a_ij| >= u max_k |a_kj|` and
   costs `(r_i - 1)(c_j - 1)`. Every candidate at level `c` or later costs
   at least `(c - 1)^2`, so the search stops when the best cost is at most
   that bound, and after `max_search` rows/columns once it has a candidate.

Moving a row or column between count lists is O(1), so no stale entries,
no heap, and no pop/re-push per candidate.

## What changes for callers

- Same threshold rule, same cost function, same `zero_pivot_tol` and
  `LuSingularAction` semantics, same `SparseLu` output (it goes through
  the same `assemble_into`). Different search order and tie-breaking, so
  a different pivot sequence and different fill.
- The new rule's pivot order is **not** part of a compatibility contract.
  pounce stays on `Markowitz`.
- discopt opts in by setting `LuParams::pivoting`.

## Expected cost on piperout-d27

Stage 1 touches each entry a small constant number of times with no list
mutation; stage 2 runs on a 1,459 x 1,459 kernel with ~20k entries. The
post phase is unchanged (it is shared). Target: the factorization without
post at or below HiGHS's `buildSimple + buildKernel` (12.7M Ir), i.e.
total around 20M Ir. Flat U storage (the post phase) is separate work.

## Risks

- Different pivots give different fill. Check fill against `Markowitz`
  on the 40 synthetic bases and the in-tree real bases; report it.
- The linked-list search can be slower than the heap on kernels with
  many columns of the same count; `max_search` bounds it.
