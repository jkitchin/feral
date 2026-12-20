# FERAL Context (auto-generated)

Generated: 2026-12-20T20:05:21Z

## Latest Session
File: dev/sessions/2026-12-20-08.md
```
# Session 2026-12-20-08

## Goal
Review PR #264 (issue #262), fix what the review found, and remove the
factor-time cost its overflow checks added.

## Accomplished
- Review fixes (pushed earlier): refinement and condition estimates survive an
  overflowing residual; a failed LU refactor leaves the previous factor usable.
- The #262 checks as first written cost 3-17% of factor time against main
  (minimum of 7 rounds; lap2_300 +17.0% and kkt_150000 +17.5% at 10 threads).
  Now folded into the growth scan the kernels already made, plus a check where
  a pivot column is zeroed (`erase_finite`). Instructions retired against main:
  -0.3% to -1.3% on eight Laplacian/KKT problems, n = 60 to 150,000.
- Found while removing the per-front entry scan: a column whose only nonzero
  entries are NaN was erased by the zero-column branch (2356 of 400,000 random
  corrupted fronts). Fixed by `erase_finite`; 0 of 4,000,000 after. New test
  `non_finite_value_is_never_silently_dropped`.
- Overflow planted in 20 full-solver runs (n up to 90,000, 1 and 10 threads):
  main reports Success on 10; this branch refuses all 20, no hang, no slower.
- `cargo test --workspace`: 1457 passed, 0 failed, 27 ignored, release and debug.

## Benchmark Results
Full corpus, 154,590 matrices, run twice each against main:
```
Inertia match vs MUMPS: 154531/154590 (both)
Dense failures 320, sparse failures 387 (both, same matrices)
Failure analysis identical once timing columns are ignored
Sparse p90 factor ratio vs MUMPS: 1.66-1.71 (main 1.68)
Dense  p90 factor ratio vs MUMPS: 1.48-2.04 (main 1.71-2.50)
```
Timings were taken on a loaded machine; read them as no regression, not a gain.

## Decisions Made
- Front overflow is checked where a value could be lost, not on entry
  (dev/decisions.md, 2026-12-20).

## Abandoned Approaches
- None.

## Next Session Should
- Merge #264 once CI is green.
- Pre-existing on main: 9 of 153,712 accepted LU updates gave solves with
  backward error above 1e-2 without an error.
```

## Git Status
```
3cfcb78 docs: record where overflow is checked now and what it costs (#262)
e0e10bc perf: fold the overflow checks into passes the solver already makes (#262)
ff89b4d docs: changelog, decisions and journal for the #264 review fixes (#262)
57f0523 docs: put the #262 doc comments on the items they describe
df9403e fix: an LU refactor that overflows leaves the previous factor intact (#262)
```

## Test Status
```
test symbolic::tests::test_perm_inverse_consistency ... ok
test symbolic::tests::test_symbolic_factorize_basic ... ok
test symbolic::tests::test_symbolic_factorize_dense ... ok
test symbolic::tests::test_symbolic_factorize_kkt ... ok
test symbolic::tests::issue_3_scotchnd_on_kkt_recurses_after_o13 ... ok
test symbolic::tests::autorace_shared_mc64_selection_matches_independent_arms ... ok
test numeric::solve::tests::cb_run_parallel_matches_serial_across_plans_and_workers ... ok
test dense::factor::contrib_layout_tests::packed_contribution_is_the_square_lower_triangle ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test scaling::infnorm::tests::compute_infnorm_on_worker_matches_serial_issue_237 ... ok
test numeric::solver::tests::max_factor_bytes_between_the_predictions_runs_sequential_issue_249 ... ok
test scaling::infnorm::tests::chunked_sweep_matches_serial_bitwise_issue_237 ... ok
test dense::factor::non_finite_front_tests::non_finite_value_is_never_silently_dropped ... ok
test scaling::hungarian::tests::mc64_hungarian_no_quadratic_heap_realloc_regression ... ok
test numeric::solve::tests::cb_core_profitable_matches_the_plan_gate ... ok
test numeric::solver::tests::solver_num_threads_sizes_its_own_pool ... ok
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok

test result: ok. 526 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.73s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-20-08.md)

Full corpus, 154,590 matrices, run twice each against main:
Inertia match vs MUMPS: 154531/154590 (both)
Dense failures 320, sparse failures 387 (both, same matrices)
Failure analysis identical once timing columns are ignored
Sparse p90 factor ratio vs MUMPS: 1.66-1.71 (main 1.68)
Dense  p90 factor ratio vs MUMPS: 1.48-2.04 (main 1.71-2.50)
Timings were taken on a loaded machine; read them as no regression, not a gain.

```

## Recent Decisions
- Refinement's residual. `A·x` can overflow in its partial sums although `A`,
  `b` and `x` are finite. The correction solves inside the refinement loops
  are therefore unchecked; the loops return the best finite iterate and the
  public entry point checks that. Layer 3 of the entry above applies to the
  caller's right-hand side and the returned solution, not to solves feral
  makes on the way.
- Condition estimates. A probe solve that overflows means the inverse norm is
  at or beyond the double range, so the estimate is `inf`.
- A failed LU refactor, whatever the error, leaves `self` unchanged. A new
  check in a refactor path goes before the first write to `self`.
- Numbering: this branch's session and journal 2026-12-20-03 became -07 when
  main was merged, because main's #232 sessions had taken the number.

## 2026-12-20: front overflow is checked where a value could be lost, not on entry (#262)

- Supersedes layers 1 and 2 of "overflow during factorization or solve is a
  `NumericalOverflow` error" above. Those were separate passes over every
  front and over the stored factor, and cost 3-17% of factor time.
- Now: (1) the growth scan each kernel already made over `L` at exit also
  finds non-finite values, in the same pass; (2) a pivot column is checked
  when it is about to be zeroed (`erase_finite`). Everywhere else a
  non-finite value carries into `L`, `D` or the contribution block; a column
  maximum ignores NaN, so zeroing is the one place it could vanish.
- The contribution block is not scanned: each of its rows is fully summed in
  an ancestor. Kept rows of a Schur factorization are not, so the returned
  complement is scanned.
- `D A D` is scanned entry by entry only if its infinity norm, computed
  anyway, is not finite.
- Consequence: a first factorization that overflows returns its error before
  the MC64 zero-pivot retry (#65) is considered.

## Recent Tried-and-Rejected
  key order, so live candidates are read in place instead of popped and
  re-pushed; stale keys met by the walk are removed after it. Pivots stay
  exact: piperout-d27 digest 31399b05c1410d43 and the 40-seed sweep
  unchanged.
- Slower: piperout-d27 interleaved 6 x 200, in place median 4.32 -> 6.11 ms,
  min 3.65 -> 5.37; fresh median 6.63 -> 8.42. callgrind 690M -> 911M Ir
  (5 reps). B-tree search and node inserts cost ~300 Ir per elimination
  push, more than the pops they replace. An exact in-place walk needs a
  structure whose insert is as cheap as a 4-ary heap push.

## 2026-12-20: MarkowitzSuhl dense tail in kernel column order (issue #232)

- First cut of the dense tail took columns in kernel order (the first
  remaining column with max > ztol) with partial pivoting by rows.
  QPLIB_1157 (kernel 611, dense from step ~420) fill 40,224 -> 52,630
  (+31%) switching at density 0.3, 44,702 (+11%) at 0.5, 41,722 (+3.7%)
  at 0.7; in-place time 4.45 -> 3.19-3.79 ms. Every solve walks the
  fill, so +11% to +31% was not acceptable. Replaced by taking the
  remaining column with the fewest live entries (counts kept in the
  update pass): 41,725 (+3.7%) at 0.5 with the same time gain.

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
src/dense/matrix.rs
src/dense/mod.rs
src/dense/rook.rs
src/dense/schur_kernel.rs
src/dense/solve.rs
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
src/lu/markowitz_suhl.rs
src/lu/markowitz.rs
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
tests/column_renumbering_parity.rs
tests/column_renumbering.rs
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
tests/issue_15_cascade_arm_gate.rs
tests/issue_17_robot_1600_cascade_off.rs
tests/issue_18_narx_cfy_cascade_off.rs
tests/issue_2_kkt_ls_init.rs
tests/issue_215_delay_growth_cap.rs
tests/issue_221_delay_chain_backstop.rs
tests/issue_221_forced_front_parity.rs
tests/issue_221_fully_summed_2x2_partner.rs
tests/issue_221_quality_rung.rs
tests/issue_221_tpp_tail.rs
tests/issue_38_static_pivot.rs
tests/issue_46_saddle_kkt_cascade.rs
tests/issue_55_delay_budget.rs
tests/issue_55_n_tiny_counter.rs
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
tests/issue246_interrupt_threads.rs
tests/issue246_interrupt.rs
tests/issue249_memory_model.rs
tests/issue257_interrupt_during_mc64_retry.rs
tests/issue257_numeric_interrupt.rs
tests/issue262_dense_lu_schur_overflow.rs
tests/issue262_mc64_reuse_overflow.rs
tests/issue262_nonfinite_factor_solve.rs
tests/issue262_overflow_regressions.rs
tests/issue262_scaled_matrix_finite.rs
tests/issue52_stats.rs
tests/issue64_arrow_ordering.rs
tests/issue65_mc64_fallback.rs
tests/issue67_thin_ordering.rs
tests/issue91_preprocess_misfire.rs
tests/issue99_fma_front_gate.rs
tests/kkt_hardening.rs
tests/kkt_matrices.rs
tests/large_matrix_smoke.rs
tests/ldlt_compress.rs
tests/lu_adversarial_inputs.rs
tests/lu_default_ordering.rs
tests/lu_dense_bump.rs
tests/lu_dense_update_bg.rs
tests/lu_dense.rs
tests/lu_ft_widebump.rs
tests/lu_hyper_sparse.rs
tests/lu_markowitz_golden.rs
tests/lu_markowitz_suhl.rs
tests/lu_markowitz.rs
tests/lu_real_bases.rs
tests/lu_refactor_inplace.rs
tests/lu_scaling.rs
tests/lu_sparse_rhs.rs
tests/lu_sparse.rs
tests/lu_update_alloc_probe.rs
tests/lu_update_casctanks.rs
tests/maxfromm_parity.rs
tests/mc64_end_to_end.rs
tests/mc64_scaling.rs
tests/multi_rhs.rs
tests/n2_static_pivot_scaling.rs
tests/n3_parallel_profiler.rs
tests/n4_mc64_retry_latch.rs
tests/parallel_parity.rs
tests/parity.rs
tests/pivot_rejection.rs
tests/pounce_interface.rs
tests/pounce710_refine_cap_nrhs2.rs
tests/profiler_smoke.rs
tests/property_tests.rs
tests/refined_solve_core_stability.rs
tests/rook_rescue_kkt.rs
tests/rook_rescue.rs
tests/small_leaf_parity.rs
tests/solver_with_ordering.rs
tests/sparse_postorder.rs
tests/sparse_refined.rs
tests/sqd_fast_path.rs
tests/static_assembly_maps.rs
tests/stress_tests.rs
tests/symbolic_profiler.rs
tests/task_plan_parity.rs
tests/threshold_consistency.rs
tests/tiny_fast_path.rs
tests/wide_star/mod.rs
tests/wide_tree_memory.rs
```
