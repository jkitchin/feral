# FERAL Context (auto-generated)

Generated: 2026-12-27T22:23:43Z

## Latest Session
File: dev/sessions/2026-12-27-01.md
```
# Session 2026-12-27-01

## Goal
Make assembly cheaper when many small fronts share a few columns (#278).

## Accomplished
- Blocks with consecutive rows are added by whole columns.
- Under `WideParents` a front's block goes to an open accumulator without a copy.
- Same factors bit for bit on 71 matrices, `Off` and `WideParents`.
- Three new unit tests. Full suite: 1190 passed, 0 failed, 25 ignored.

## Benchmark Results
Shared-column matrices: 0.71-0.94 of the time with `Off`, 0.55-0.63 with
`WideParents`. AC-OPF grids unchanged. POUNCE, 3000 assets, `WideParents`: 983 to
824 ms. Details: `dev/research/issue-278-shared-column-assembly.md`.

```
cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16, the same
as the previous session. No oracle timings.
```

## Decisions Made
- `ContribLayout::InFront`; `WideParents` stays opt-in (dev/decisions.md).

## Abandoned Approaches
- Leaf updates without a block (dev/tried-and-rejected.md).

## Next Session Should
- Decide whether `WideParents` can be chosen automatically (#278).
- Time the parallel driver, and the full corpus.
```

## Git Status
```
c6433d2 Merge pull request #277 from jkitchin/claude/release-0.28.1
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
test numeric::solver::tests::solver_num_threads_sizes_its_own_pool ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok

test result: ok. 537 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 4.49s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-27-01.md)

Shared-column matrices: 0.71-0.94 of the time with `Off`, 0.55-0.63 with
`WideParents`. AC-OPF grids unchanged. POUNCE, 3000 assets, `WideParents`: 983 to
824 ms. Details: `dev/research/issue-278-shared-column-assembly.md`.

cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16, the same
as the previous session. No oracle timings.

```

## Recent Decisions
  Their tiles hold one vector per column, which AVX-512 does not speed up, and
  they are about 5% of an indefinite refactorization.
- Supersedes the 2026-12-25 entry in `tried-and-rejected.md` on AVX-512 behind a
  cargo feature: that prototype kept the 8-row tile, and MSRV 1.89 removes the need
  for a feature.

## 2026-12-25: the zero-fill rule runs after the size rules, still on by default (#275)

- `find_supernodes` applies the zero-fill rule in a second pass over the groups
  that the 0.27.0 rules leave; `predict_merges` gives a size merge the place next
  to the parent. The partition with the rule on is a coarsening of the one with
  it off, and a test on the parity corpus holds it to that.
- This corrects the 2026-12-24 entry for #266: as released, the rule could
  prevent size merges, and the claim that the pivot pool only grows was wrong.
- Kept on by default. `pooling_rt2stp` is as reliable as with the rule off, no
  status changes over POUNCE's 159 fixtures, and the full lattice still factors
  in 0.64 (serial) and 0.66 (parallel) of the time.
- `eigena2` in POUNCE is not evidence against the rule: with random orderings
  it fails as often with the rule off (135 against 119 of 500). Evidence:
  `dev/research/issue-275-zero-fill-displaces-size-merges.md`.

## 2026-12-27: a front's block can stay in the front until it is assembled (#278)

- `ContribLayout::InFront` leaves the block where the kernel wrote it. The sequential
  and Schur drivers use it when the accumulator that takes the block is already open
  and no column was delayed. All other cases extract the block as before.
- Zeros are added as `-0.0` in columns whose rows are consecutive. That is exact and
  keeps the bits of the old rule, which skipped zeros.
- `WideParents` stays opt-in. Evidence:
  `dev/research/issue-278-shared-column-assembly.md`.

## Recent Tried-and-Rejected

## 2026-12-25: all merge rules in one pass (issue #275)

- The zero-fill rule of #266 as released in 0.28.0 ran in the same pass as the size
  rules. It widened parents past `nemin` before their small neighbours had their turn:
  supernode counts rose on CRESC100_0000 (230 to 231) and CERI651A_0165 (73 to 75), and
  23 of 150 POUNCE solves of `pooling_rt2stp` hit the iteration limit (0 with the rule
  off). Replaced by a second pass.
- For `eigena2`, reporting every factor whose smallest pivot is under POUNCE's floor as
  singular (tried in POUNCE, not committed): 0 of 500 solves fail instead of 119 to 135,
  but total iterations over its fixtures rise from 27,768 to 40,076, three statuses change
  and `square_flowsheet_resto` (L-BFGS) goes from 314 iterations to 14,339.

## 2026-12-27: adding a leaf's update to the accumulator without forming the block (issue #278)

- For a leaf with simple pivots, `L D L'` was added straight to the accumulator. On
  the synthetic matrix (n = 3000, w = 120) that took 12-14 ms instead of 21.
- In POUNCE it gave nothing clear: 69, 226 and 820 ms at 300, 1000 and 3000 assets,
  against 75, 212 and 793 without. 85% of its leaves of 4 columns need row swaps
  or 2x2 pivots, which the shortcut declines. Dropped.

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
tests/n4_mc64_retry_latch.rs
tests/parallel_parity.rs
tests/parity.rs
tests/pivot_rejection.rs
tests/pounce710_refine_cap_nrhs2.rs
tests/pounce_interface.rs
tests/profiler_smoke.rs
tests/property_tests.rs
tests/refined_solve_core_stability.rs
tests/rook_rescue.rs
tests/rook_rescue_kkt.rs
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
