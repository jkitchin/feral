# FERAL Context (auto-generated)

Generated: 2026-12-25T21:13:26Z

## Latest Session
File: dev/sessions/2026-12-25-04.md
```
# Session 2026-12-25-04

## Goal
Fix #275: with the zero-fill merge rule of #266 on, POUNCE solved two fixtures
less reliably.

## Accomplished
- Cause found for `pooling_rt2stp` and fixed: the rule could widen a parent past
  `nemin` before the size rule had seen its small neighbours, which then stayed
  in fronts of their own. The rule now runs in a second pass, over the groups
  the size rules leave. 149 of 150 perturbed starts solve (126 in 0.28.0, 149
  with the rule off).
- `eigena2` is **not** better: 108 of 150 of the issue's starts still end at the
  acceptable level (96 in 0.28.0, 0 with the rule off). The rule does not cause
  it: over 100 random orderings 135 of 500 solves fail with the rule off and
  119 with it on. POUNCE accepts a noise inertia count when it happens to match.
  From its default start it solves in 27 iterations, as with the rule off.
- POUNCE fixture sweep (318 lines): no status change against rule off.
- Three new tests in `tests/issue266_zero_fill_merge.rs`, all failing before.
  Two are worked by hand; the third uses the 0.27.0 partition as its oracle.
- Full suite: 1190 passed, 0 failed, 23 ignored.

## Test expectation changed (please check)
`wide_star_peak_is_far_below_the_classic_scheme` required at least 1500 children
under the shared front and now requires at least 1499. The rule merges one of the
1500 leaves into that front by design. 0.28.0 met the old bound only because the
defect split that leaf into three fronts. No numerical tolerance changed.

## Benchmark Results
No benchmark got measurably worse. Rule on / rule off, medians: lattice with all
edges 0.644 serial and 0.660 parallel (0.28.0: 0.679 and 0.596, so its parallel
gain is somewhat smaller now); sparse lattice 0.971 and 0.945; case13659pegase
0.99 and 1.01-1.02; case_ACTIVSg25k 0.996 and 0.981. Noisy VM.

```
cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16, the same
as the previous session. No oracle timings.
```

## Decisions Made
- The rule runs after the size rules and stays on by default (dev/decisions.md).

## Abandoned Approaches
- Explaining `pooling_rt2stp` as chance, or as a symmetric start that a cleaner
  factorization keeps symmetric: both refuted by measurement (journal).
- Reporting every factor with a pivot under the floor as singular in POUNCE:
  cures `eigena2` but raises total iterations over the fixtures by 44%.

## Next Session Should
```

## Git Status
```
cd4bdb1 docs: checkpoint, journal and rejected approaches for #275
1343d87 fix(symbolic): zero-fill merges no longer cost size merges (#275)
c41d8b2 Merge pull request #274 from jkitchin/claude/release-0.28.0
430fa7d release: bump feral to 0.28.0
5b305fb Merge pull request #273 from jkitchin/claude/sweet-goodall-eom84j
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

test result: ok. 534 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 6.54s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-25-04.md)

No benchmark got measurably worse. Rule on / rule off, medians: lattice with all
edges 0.644 serial and 0.660 parallel (0.28.0: 0.679 and 0.596, so its parallel
gain is somewhat smaller now); sparse lattice 0.971 and 0.945; case13659pegase
0.99 and 1.01-1.02; case_ACTIVSg25k 0.996 and 0.981. Noisy VM.

cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16, the same
as the previous session. No oracle timings.

```

## Recent Decisions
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

## Recent Tried-and-Rejected
  the nodes (all still 1.11-1.21x on CHWIRUT1_0000 and MUONSINE_0027). A row-wise loop
  was.

## 2026-12-25: matvec with the column sum in a register (issue #271)

- `CscMatrix::symv` is 12% of a refined solve on the condensed AC-OPF KKT. Keeping
  `y[j]` out of memory over a column left the bits alone and gained nothing:
  refined 651 and 670 ms without, 647 and 657 ms with it. Reverted.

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

(truncated from 363 lines to 350 line budget)
