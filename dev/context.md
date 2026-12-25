# FERAL Context (auto-generated)

Generated: 2026-12-25T18:54:35Z

## Latest Session
File: dev/sessions/2026-12-25-03.md
```
# Session 2026-12-25-03

## Goal
Issue #271, second part: a faster sparse solve, and MSRV 1.89 as the maintainer
asked.

## Accomplished
- Solve: fronts are prefetched when L has at least 16 MB
  (`src/numeric/prefetch.rs`), and the forward sweep takes four columns at a time
  (`src/dense/solve_kernel.rs`).
- MSRV 1.85 -> 1.89 in every crate and in CI, with the 41 rewrites clippy then
  asked for.
- AVX-512 in the front kernels for fronts of 64 rows or more, with 24-row tiles;
  the panel kernel handles eight vectors at a time on every CPU.
- Fixed a subtraction overflow in `front_kernel.rs` that panicked in debug builds
  (831 rows and 5 pivots, for example); release results were right.
- Merged main (#267, #249) and opened
  [PR 273](https://github.com/jkitchin/feral/pull/273). Its CI passes.
- Bits unchanged: 555 factor digests and 138 solution digests over the in-repo
  matrices.
- Debug suite: 1184 passed, 0 failed, 23 ignored. `cargo +1.89 check --workspace
  --all-targets --locked` passes. Kernel, assembly, parity and solve
  tests pass on emulated aarch64 (217 tests).

- PR 273 review: processes that stay slow occur on main as well (5 of 28, against
  7 of 28 on the branch) and look like load on the host. A test now holds
  `plain_1x1_test` to the rules of `try_reject_1x1_frontal`; the front-kernel test
  fills the strict upper triangle with NaN; an `unreachable!` became an error.

## Benchmark Results
Worse than before: on matrices of a few unknowns a solve can take up to 4%
longer (a 6x6, 0.15 us), and nine right-hand sides up to 7%; the averages over
69 matrices are 9% and 3% faster.

Condensed AC-OPF KKT (n = 674k), best ms in each of three interleaved rounds. The
VM is noisy.

|                       | before the solve work | after   | CHOLMOD 5.2.0 |
|-----------------------|-----------------------|---------|---------------|
| solve                 | 91-112                | 64-72   | 74-93         |
| contribution-block    | 100-118               | 83-90   |               |
| same, parallel        | 60-66                 | 54-58   |               |
| refined               | 782-882               | 670-718 |               |
| 3 right-hand sides    | 195-229               | 171-183 |               |
| 9 right-hand sides    | 275-310               | 275-280 |               |
| refactorization       | 327-370               | 313-355 | 372-437       |

```
cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16. No
```

## Git Status
```
816648b test(dense): hold the plain-pivot test to try_reject_1x1_frontal (#271)
a8a931e docs: checkpoint for the #271 solve work and the AVX-512 check
fff92b8 Merge main into the #271 branch
7aa254e Merge pull request #272 from jkitchin/claude/nifty-bohr-um78xl
e860856 perf(dense): AVX-512 and taller tiles in the front kernels (#271)
```

## Test Status
```
test symbolic::tests::schur_symbolic_tail_invariant_reversed_user_order ... ok
test symbolic::tests::schur_symbolic_tail_invariant_user_order ... ok
test symbolic::tests::symbolic_factorize_amf_produces_valid_perm ... ok
test symbolic::tests::symbolic_factorize_auto_produces_valid_perm ... ok
test symbolic::tests::symbolic_factorize_default_uses_amf_for_small_matrices ... ok
test symbolic::tests::symbolic_factorize_external_produces_valid_perm ... ok
test symbolic::tests::symbolic_factorize_kahip_produces_valid_perm ... ok
test symbolic::tests::symbolic_factorize_metis_produces_valid_perm ... ok
test symbolic::tests::symbolic_factorize_scotch_produces_valid_perm ... ok
test symbolic::tests::test_contrib_sizes_nonnegative ... ok
test symbolic::tests::test_perm_inverse_consistency ... ok
test symbolic::tests::test_symbolic_factorize_basic ... ok
test symbolic::tests::test_symbolic_factorize_dense ... ok
test symbolic::tests::test_symbolic_factorize_kkt ... ok
test symbolic::tests::issue_3_scotchnd_on_kkt_recurses_after_o13 ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok

test result: ok. 534 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 5.77s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-25-03.md)

Worse than before: on matrices of a few unknowns a solve can take up to 4%
longer (a 6x6, 0.15 us), and nine right-hand sides up to 7%; the averages over
69 matrices are 9% and 3% faster.

Condensed AC-OPF KKT (n = 674k), best ms in each of three interleaved rounds. The
VM is noisy.

|                       | before the solve work | after   | CHOLMOD 5.2.0 |
|-----------------------|-----------------------|---------|---------------|
| solve                 | 91-112                | 64-72   | 74-93         |
| contribution-block    | 100-118               | 83-90   |               |
| same, parallel        | 60-66                 | 54-58   |               |
| refined               | 782-882               | 670-718 |               |
| 3 right-hand sides    | 195-229               | 171-183 |               |
| 9 right-hand sides    | 275-310               | 275-280 |               |
| refactorization       | 327-370               | 313-355 | 372-437       |

cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16. No
oracle timings, so no comparison with earlier sessions.

```

## Recent Decisions

- Every crate declares `rust-version = "1.89"` and the CI `msrv` job checks that
  version. Chosen by the user, to allow AVX-512 kernels without a cargo feature:
  their intrinsics are stable since 1.89. Supersedes MSRV 1.85 of 2026-11-19.
- Clippy follows the declared version, so 41 places moved to `let` chains,
  `is_multiple_of` and `as_chunks`, by its own fixes. No behavior change: factor
  digests of all in-repo matrices are unchanged.

## 2026-12-25: large factors are prefetched in the solve (#271)

- Every solve core asks for the fronts ahead when L has at least 16 MB
  (`src/numeric/prefetch.rs`). The threshold is a constant, not derived from
  the host's cache; it affects speed only, never bits.
- L stays one allocation per front. A contiguous copy sped solves up less and cost
  85-93 ms per factorization of the condensed AC-OPF KKT.
- The backward sweep keeps its ordered scalar sums, so solution bits do not
  change. Vector sums would help large fronts that fit in the cache.

## 2026-12-25: AVX-512 on by default in the front kernels (#271)

- pulp's `x86-v4` feature is always on. `front_kernel.rs` uses AVX-512, detected at
  run time, for fronts of 64 rows or more; smaller ones are up to 11% (25 ns) slower
  with it. Tiles have 24 rows with 8 lanes, 8 rows otherwise. Bits depend on
  neither.
- `schur_kernel.rs` (2x2 pivots, packed tiles) and `solve_kernel.rs` stay on AVX2.
  Their tiles hold one vector per column, which AVX-512 does not speed up, and
  they are about 5% of an indefinite refactorization.
- Supersedes the 2026-12-25 entry in `tried-and-rejected.md` on AVX-512 behind a
  cargo feature: that prototype kept the 8-row tile, and MSRV 1.89 removes the need
  for a feature.

## Recent Tried-and-Rejected
  CI job. The tile stayed 8x4, one 512-bit register per column; a larger tile was
  not tried.
- pulp 0.22.2 panics in `V4::mask_between_m64s(8, 8)` ("index out of bounds: the
  len is 544 but the index is 544"). Do not ask it for an empty mask.

## 2026-12-25: prefetching in every sparse solve, whatever its size (issue #271)

- Without a size threshold, small factors got slower: 1.55x on MUONSINE_0027 (47 KB
  of L), and 1.3-1.6x for nine right-hand sides on 5-point grids up to 97 MB in the
  first set of runs. Replaced by a threshold of 16 MB of L.
- Not better than the plain loops on fronts of a few entries: inlining a column-wise
  loop, a const-generic sweep without the prefetch test, one pass less over
  the nodes (all still 1.11-1.21x on CHWIRUT1_0000 and MUONSINE_0027). A row-wise loop
  was.

## 2026-12-25: matvec with the column sum in a register (issue #271)

- `CscMatrix::symv` is 12% of a refined solve on the condensed AC-OPF KKT. Keeping
  `y[j]` out of memory over a column left the bits alone and gained nothing:
  refined 651 and 670 ms without, 647 and 657 ms with it. Reverted.

## Source Files
```
src/bin/bench.rs
src/bin/perf_probe.rs
src/bin/probe_ft_eta.rs
src/bin/probe_lu_phases.rs
src/bin/probe_panel_frag.rs
src/capi.rs
src/dense/block_ldlt32.rs
src/dense/equilibrate.rs
src/dense/factor.rs
src/dense/front_kernel.rs
src/dense/matrix.rs
src/dense/mod.rs
src/dense/rook.rs
src/dense/schur_kernel.rs
src/dense/solve.rs
src/dense/solve_kernel.rs
src/env.rs
src/error.rs
src/inertia.rs
src/io/mod.rs
src/io/mtx.rs
src/io/sidecar.rs
src/lib.rs
src/lu/condition.rs
src/lu/dense_factor.rs
src/lu/dense_matrix.rs
src/lu/dense_solve.rs
src/lu/dense_update.rs
src/lu/markowitz.rs
src/lu/markowitz_suhl.rs
src/lu/mod.rs
src/lu/row_store.rs
src/lu/scaling.rs
src/lu/sparse_factor.rs
src/lu/sparse_hyper.rs
src/lu/sparse_matrix.rs
src/lu/sparse_solve.rs
src/lu/sparse_symbolic.rs
src/lu/sparse_triangular.rs
src/lu/sparse_update.rs
src/numeric/condition.rs
src/numeric/contrib.rs
src/numeric/factorize.rs
src/numeric/memory_model.rs
src/numeric/mod.rs
src/numeric/prefetch.rs
src/numeric/reanalysis.rs
src/numeric/solve.rs
src/numeric/solver.rs
src/ordering/amd.rs
src/ordering/elimination_tree.rs
src/ordering/mod.rs
src/ordering/postorder.rs
src/ordering/schur.rs
src/scaling/hungarian.rs
src/scaling/infnorm.rs
src/scaling/mc64.rs
src/scaling/mod.rs
src/scaling/value_bound.rs
src/sparse/csc.rs
src/sparse/mod.rs
src/symbolic/column_counts.rs
src/symbolic/ldlt_compress.rs
src/symbolic/mod.rs
src/symbolic/profiler.rs
src/symbolic/small_leaf.rs
src/symbolic/supernode.rs
```

## Test Files
```
tests/amf_corpus_oracle.rs
tests/auto_strategy.rs
tests/blocked_ldlt.rs
tests/build_row_indices_trailing_invariant.rs
tests/cb_core_choice_ignores_env.rs
tests/cb_solve_parity.rs
tests/column_renumbering.rs
tests/column_renumbering_parity.rs
tests/common227/mod.rs
tests/d4_solve_2x2_gate.rs
tests/d6_contrib_uninit.rs
tests/d7_block32_dispatch_pooled.rs
tests/delayed_pivoting.rs
tests/dense_fast_path.rs
tests/dense_ldlt.rs
tests/early_assembly_parity.rs
tests/env_knob_parsing.rs
tests/env_knob_scan.rs
tests/factor_output_recycling.rs
tests/factor_scratch_parity.rs
tests/factor_workspace_parity.rs
tests/factors_ld_export.rs
tests/fine_grained_delay.rs
tests/fma_opt_in_roundtrip.rs
tests/golden_bits.rs
tests/growth_flag.rs
tests/issue102_intrafront_deadlock.rs
tests/issue102_ordering_escalation.rs
tests/issue107_external_ordering.rs
tests/issue112_bg_update.rs
tests/issue127_pipeline_split.rs
tests/issue128_supernode_nrow.rs
tests/issue177_parallel_entry_point_core.rs
tests/issue178_refine_cap.rs
tests/issue178_solve_into.rs
tests/issue203_ordering_race.rs
tests/issue204_work_estimate.rs
tests/issue205_ordering_info.rs
tests/issue227_flops.rs
tests/issue227_never_golden.rs
tests/issue227_reanalysis.rs
tests/issue237_infnorm_reuse.rs
tests/issue246_amf_quantization.rs
tests/issue246_interrupt.rs
tests/issue246_interrupt_threads.rs
tests/issue249_memory_model.rs
tests/issue257_interrupt_during_mc64_retry.rs
tests/issue257_numeric_interrupt.rs
tests/issue262_dense_lu_schur_overflow.rs
tests/issue262_mc64_reuse_overflow.rs
tests/issue262_nonfinite_factor_solve.rs
tests/issue262_overflow_regressions.rs
tests/issue262_scaled_matrix_finite.rs
tests/issue266_zero_fill_merge.rs
tests/issue267_block_row_lists.rs
tests/issue268_retained_memory.rs
tests/issue271_front_fast_paths.rs
tests/issue52_stats.rs
tests/issue64_arrow_ordering.rs
tests/issue65_mc64_fallback.rs
tests/issue67_thin_ordering.rs
tests/issue91_preprocess_misfire.rs
tests/issue99_fma_front_gate.rs
tests/issue_15_cascade_arm_gate.rs
tests/issue_17_robot_1600_cascade_off.rs
tests/issue_18_narx_cfy_cascade_off.rs
tests/issue_215_delay_growth_cap.rs
tests/issue_221_delay_chain_backstop.rs
tests/issue_221_forced_front_parity.rs
tests/issue_221_fully_summed_2x2_partner.rs
tests/issue_221_quality_rung.rs
tests/issue_221_tpp_tail.rs
tests/issue_2_kkt_ls_init.rs
tests/issue_38_static_pivot.rs
tests/issue_46_saddle_kkt_cascade.rs
tests/issue_55_delay_budget.rs
tests/issue_55_n_tiny_counter.rs
tests/kkt_hardening.rs
tests/kkt_matrices.rs
tests/large_matrix_smoke.rs
tests/ldlt_compress.rs
tests/lu_adversarial_inputs.rs
tests/lu_default_ordering.rs
tests/lu_dense.rs
tests/lu_dense_bump.rs
tests/lu_dense_update_bg.rs
tests/lu_ft_widebump.rs
tests/lu_hyper_sparse.rs
tests/lu_markowitz.rs
tests/lu_markowitz_golden.rs
tests/lu_markowitz_suhl.rs
tests/lu_real_bases.rs
tests/lu_refactor_inplace.rs
tests/lu_scaling.rs
tests/lu_sparse.rs
tests/lu_sparse_rhs.rs
tests/lu_update_alloc_probe.rs
tests/lu_update_casctanks.rs
tests/maxfromm_parity.rs
tests/mc64_end_to_end.rs
tests/mc64_scaling.rs
tests/multi_rhs.rs
tests/n2_static_pivot_scaling.rs
tests/n3_parallel_profiler.rs

(truncated from 375 lines to 350 line budget)
