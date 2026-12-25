# Plan: faster sparse solve (issue #271)

Research: `dev/research/issue-271-solve-memory.md`.

1. Benchmark: `solves` (digest of the solution from every solve path) and
   `solvetime` (per-matrix solve time) in `bench_271_condensed_acopf`. Record the
   baseline with the solver as it is.
2. `src/numeric/prefetch.rs`: prefetch a slice into L1. x86-64 and aarch64; nothing
   elsewhere or under Miri.
3. Forward sweep: one shared per-front L-solve, four columns at a time.
4. Backward sweep: write back only the eliminated rows.
5. Prefetch the fronts ahead in the shared-vector, contribution-block and
   multi-RHS cores, for factors that do not fit in the cache.
6. Gates: solution digests identical on all in-repo matrices and all solve
   paths; no slowdown on small matrices.

Then, separately (approved by the maintainer): MSRV 1.89 and AVX-512 kernels in
the factorization.
