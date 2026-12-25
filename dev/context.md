# FERAL Context (auto-generated)

Generated: 2026-12-25T17:36:39Z

## Latest Session
File: dev/sessions/2026-12-25-01.md
```
# Session 2026-12-25-01

## Goal
Measure and fix the two per-front costs in #267.

## Accomplished
- Contribution blocks store only the columns they delay; trailing rows are read
  from the analysis. No list is allocated for a block without delays (719 -> 0
  per-block lists on a 60 x 60 grid, `tests/issue267_block_row_lists.rs`, which
  fails on the old code).
- Extend-add maps a child's rows once per child and has a separate loop for
  trailing columns.
- Warm factor time, new / old, 10 to 40 pairs: 0.971-0.981 sequential on four
  matrices of order 77,000 and up, 1.005 on case300; 0.985-0.994 with 4 threads
  on three. The first commit message and the first PR text say 0.955-0.977,
  from 4 to 8 pairs, which was too optimistic.
- 67 of 67 factors bit-identical to c03ec8e, 18 of them with delayed pivots.
- PR #272 review: a child row missing from its parent is now an `InvalidInput`
  error (it panicked in the first version; the old code dropped the entry).
- `peak_bytes_parallel` fell below the measured peak, by up to 13% with 40
  threads on one wide front, and `peak_bytes` by up to 1.3% on fronts growing by
  a few rows. Both came from the dense kernel's pack buffers. Fixed; the parallel
  figure rises 0.3-0.7% at 4 threads on the grid KKTs, 3.3% on the lattice
  (`dev/research/issue-249-memory-gap.md`, addendum 2026-12-25).
- `cargo test --workspace --release`: 1471 passed, 0 failed (1467 on the base
  commit). `cargo test` (debug): 1171 passed, 0 failed.
- New: `scripts/gen_opf_kkt.py`, `diag_extend_add` in feral-diagnostics.

## Benchmark Results
```
cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16.
Not comparable with earlier sessions.
```

## Decisions Made
- Contribution blocks carry delayed columns only (dev/decisions.md).
- The parallel memory bound counts pack buffers, and pooled kernel buffers grow
  exactly (dev/decisions.md).

## Abandoned Approaches
- Child-to-parent positions stored in the analysis: not faster
  (dev/tried-and-rejected.md).
- Charging pack buffers at twice their size: broke an existing cap and loosened
  `peak_bytes` everywhere (dev/tried-and-rejected.md).

## Next Session Should
- Time this on real POUNCE dumps; the KKTs here have real grids but made-up
  values.
- Run the full corpus bench before a release.
```

## Git Status
```
8b83d4d docs: correct the #267 timings
24b68fb fix(assembly): report a child row the parent lacks (#267 review)
9026b14 docs: research note, decision, journal and checkpoint for #267
cd4ce27 tools: extend-add probe and AC-OPF KKT generator (#267)
7a8da62 perf(assembly): contribution blocks carry no row list (#267)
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
test symbolic::tests::autorace_shared_mc64_selection_matches_independent_arms ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok

test result: ok. 528 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 4.69s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-25-01.md)

cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16.
Not comparable with earlier sessions.

```

## Recent Decisions
- Remaining limits: delayed pivots (a KKT with about 1,000 delays ran 9% over),
  the MC64 retry on singular input (two factors live), and a pattern change,
  which keeps the old pattern's workspace buffers.

## 2026-12-25: contribution blocks carry delayed columns only (#267)

- `ContribBlock::row_indices` holds the block's delayed columns. Its trailing
  rows are read from the child's static rows (`static_trailing_rows`), so a
  block without delays allocates no list. With `use_static_row_indices = false`
  (or an analysis without static rows) blocks still store all their rows, which
  keeps that path an independent reference.
- `extend_add` takes a list of positions, one per block row, and a column
  range. It relies on trailing rows ascending in every parent layout, and on
  every block row being in the parent; the accumulator path skips delayed
  columns by range instead of by a "missing" marker.
- The memory model drops the lists and counts the position scratch.
- No child-to-parent maps in the analysis: measured, not faster
  (`dev/research/issue-267-extend-add.md`).

## 2026-12-25: the parallel memory bound counts pack buffers (#249, PR #272 review)

- `running_bytes` charges each task the dense kernel's scratch, and
  `peak_bytes_parallel` adds one set of pack buffers per worker when the largest
  front is wide enough for its trailing update to be split across the pool.
- The kernel's pooled buffers grow to the size asked for, not by `Vec` doubling.
  The model already charged that size, so `peak_bytes` stays the same and becomes
  a bound on fronts that grow by a few rows.
- Consequence: a parallel `Solver` just inside its `max_factor_bytes` budget may
  now run the sequential driver.
- Extends the 2026-11-24 entry on #249.

## Recent Tried-and-Rejected
- Stored each block row's position in the parent's static layout
  (`Vec<u32>`, 4 bytes per block row) and let extend-add read it directly when
  neither the child nor its siblings delayed a pivot. Factors bit-identical.
- Not faster than filling a scratch list through `row_map` once per child:
  sequential warm refactor 1.011 (case300), 1.008 (case2869pegase) and 1.014
  (case13659pegase) times that version, extend-add 8.64-8.71 against
  8.51-8.56 ms on the last. `row_map` was written for the same front just
  before, so the lookups are cached, and OPF blocks have 4-5 rows.
- Would need `row_map` gone altogether (a stored position per matrix entry
  too) to save anything. Not tried.

## 2026-12-25: charging pack buffers at twice their size (issue #249)

- First fix for buffers that `Vec` growth had doubled: charge
  `2 * (3 * 64 + 1) * nrow` values in `kernel_scratch_bytes`. It bounded the
  measured peak, but failed `peak_bytes_is_the_largest_of_its_documented_stages`
  (`tests/issue204_work_estimate.rs`: numeric peak 429044 over its cap), and
  passing it would have meant raising that cap.
- Also raised `peak_bytes` on every matrix for a case few hit (11.00 MB against
  10.18 on the one-wide-front test). Replaced by growing the buffers exactly.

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

(truncated from 354 lines to 350 line budget)
