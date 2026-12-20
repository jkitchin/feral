# Plan: `LuPivoting::MarkowitzSuhl` (issue #232)

Research: `dev/research/lu-markowitz-suhl-2026-12-20.md`.

1. API: add `LuPivoting::MarkowitzSuhl`; `LuPivoting::is_markowitz()`
   (both Markowitz variants). Every dispatch that tests `== Markowitz`
   (factor, refactor, sparse_update refactor) uses `is_markowitz()`.
   `factor_markowitz` / `refactor_markowitz` pick the rule from
   `params.pivoting` (`GilbertPeierls` keeps meaning the 0.22 rule there,
   as today).
2. Tests first (`tests/lu_markowitz_suhl.rs`), oracles external to the new
   code: reconstruction `P A Q = L U` against the input matrix; solutions
   against the existing `Markowitz` factor (a prior-session reference
   solver); `|L| <= 1/u`; the singular column reported as `Markowitz`
   reports it on the structurally singular fixture; `PerturbToEps`
   completes; in-place refactor bit-identical to fresh; FT updates and
   solves after the factor; real-basis fixtures QPLIB_3852 / QPLIB_1157;
   default params still route to `Markowitz` (golden test untouched).
3. Implement `src/lu/markowitz_suhl.rs`: stage 1 count-only peel on the
   original CSC plus a row pattern; stage 2 kernel with dense renumbering,
   column lists `(row, val)`, row pattern lists, count linked lists,
   column-oriented rank-1 update, exact cancellations dropped.
4. Benchmark: piperout-d27 vs `Markowitz` and HiGHS (ab2.sh, callgrind);
   fill on the 40 synthetic bases and the real bases.
5. Docs: CHANGELOG, decisions.md entry (the new rule carries no
   pivot-order contract), journal.
