# FERAL Context (auto-generated)

Generated: 2026-12-20T17:50:50Z

## Latest Session
File: dev/sessions/2026-12-20-03.md
```
# Session 2026-12-20-03

## Goal
Fix issue #262: a reused MC64 scaling can overflow on a diagonal entry that
was zero when it was computed, and `factor()` reports `Success` with a wrong
solution.

## Accomplished
- `scaled_dominance_stats` records whether every stored entry of `D·A·D` is
  finite, in every row; `mc64_value_bound_passes` rejects when one is not.
  Same sweep, no extra pass. `Auto` reaches the same cache and is covered.
- `tests/issue262_mc64_reuse_overflow.rs`: the issue's 2x2, hand oracle
  x = [1e-156, -1e-3]. Failed before the fix in release
  (`reuse=true: x2 = -0`), passes after in release and debug. Also checks the
  cache still hits on an unchanged matrix, and `Auto`.
- Two unit tests in `value_bound.rs`: the finiteness condition as the lone
  trigger, and a NaN scaled entry.
- `cargo test --release`: 1099 passed, 0 failed. fmt and clippy clean.
- Follow-up (user request): `compute_scaling_with_cache` refuses any
  non-Identity scaling with a zero or non-finite factor, or a non-finite
  entry of `D·A·D` (`InvalidInput`). Closes the `External` hole found by
  probing. `tests/issue262_scaled_matrix_finite.rs`: 4 failed before, 5 pass
  after. Full suite 1104 passed, 0 failed. Cost about 1% of factor time on a
  n = 250,000 Laplacian (2.55 vs 268.6 ms).

## Benchmark Results
The full corpus is not present in this container
(`data/benchmark-config.toml ... not found`), so only the built-in set ran.
Not comparable with the previous session's corpus numbers.
```
spd_10 .. kkt_100_30: 8 matrices, inertia correct
KKT summary: inertia 1/1, residual 1/1, worst 1.14e-15
Sparse: inertia vs MUMPS 2/2, residual 2/2, worst 1.26e-16
```

## Decisions Made
- A non-finite scaled matrix is refused with `InvalidInput`, not silently
  replaced by identity scaling (appended to `dev/decisions.md`).

## Abandoned Approaches
- None. (`!(v < INFINITY)` replaced by `!v.is_finite()` for clippy; same
  behaviour.)

## Follow-up 2: overflow inside the arithmetic (user request)
- New error `FeralError::NumericalOverflow` (API addition; `FeralError` is
  not `#[non_exhaustive]`, so an exhaustive `match` downstream must add an
  arm).
- Inputs: `Identity` now scans the matrix values too (other strategies
  were already covered by the D·A·D check); every solve entry point
  refuses a non-finite right-hand side (`InvalidInput`).
```

## Git Status
```
73c8f18 fix(numeric): overflow inside factorization or solve is an error (#262)
7bd4b2e session: 2026-12-20-03 follow-up (scaled-matrix finiteness check)
cd7148f fix(scaling): refuse a non-finite scaled matrix in release builds (#262)
c9759f6 session: 2026-12-20-03 checkpoint (#262 MC64 reuse overflow)
76b8304 fix(scaling): reject a reused MC64 scaling that overflows (#262)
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
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok

test result: ok. 513 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 5.04s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-20-03.md)

The full corpus is not present in this container
(`data/benchmark-config.toml ... not found`), so only the built-in set ran.
Not comparable with the previous session's corpus numbers.
spd_10 .. kkt_100_30: 8 matrices, inertia correct
KKT summary: inertia 1/1, residual 1/1, worst 1.14e-15
Sparse: inertia vs MUMPS 2/2, residual 2/2, worst 1.26e-16

```

## Recent Decisions
  caller supplied or triggered the bad scaling and should know, and the
  dense kernels' finiteness invariant already panics on it in debug builds.
  No matrix in the test suite trips it (1104 passed). Cost about 1% of
  factor time on a n = 250,000 2D Laplacian.
- The MC64 reuse check (`mc64_value_bound_passes`) rejects a non-finite
  scaled entry first, so a stale cache recomputes MC64 rather than
  erroring.

## 2026-12-20: overflow during factorization or solve is a `NumericalOverflow` error (#262)

- New variant `FeralError::NumericalOverflow(String)`, distinct from
  `InvalidInput`: the input was finite and feral's own arithmetic left the
  double range. A caller can react differently (rescale, regularize) than to
  bad input. Accepted cost: `FeralError` is not `#[non_exhaustive]`, so
  exhaustive matches downstream break; the crate is pre-1.0.
- Checks at three layers, each a vectorized exponent scan:
  1. each frontal matrix before its pivot search (replaces a `debug_assert`
     whose invariant, "fronts are finite by construction", was false: finite
     assembly sums overflow). Early refusal also keeps `inf` out of the pivot
     search, which looped on `inf` column maxima before (dtoc2, 2026-05-17);
  2. the stored factor after the driver returns (overflow inside a front's
     own elimination; one check in `Solver::factor_impl` covers every
     driver), and LU's L/U;
  3. right-hand side on entry and solution on exit of every public solve.
- A refusal, not a silent fallback (e.g. retrying with a rescaling): under
  `Identity` the caller asked for no scaling, and under the rescaling
  strategies no case is known to reach the checks. The error message names
  the fix.
- Solve outputs: an exact solution beyond the double range has no correct
  representable answer, so an error is right even then.

## Recent Tried-and-Rejected
  old `clear()+reserve(len)` reuse, a block's capacity is
  `max(pool capacity, 2·len)` by induction. That is bounded by twice the
  largest block ever seen, not by twice its own length. The 2× allowance
  also doubled the frontier term (Primal2 AMD parallel bound 45.5 GB).
  Replaced by changing the recycle rule (close fit only), which bounds
  every block by `len + max(len/8, 512)`.
- **A postorder contribution model that ignored the pool's capacities**
  (lengths only). It under-predicted Primal2 AMD sequential by 0.5%
  (9.317 vs 9.364 GB measured), because recycled buffers kept larger
  capacities.

## 2026-11-24 — issue #249: close-fit-only contribution recycling (PR #251 review)

- **Recycling a pooled block buffer only when `len ≤ cap ≤ len +
  max(len/8, 512)`.** Maintainer's A/B (61 parity KKTs, default `Solver`, 4
  cores): 1.164× geomean refactor time vs main, max 1.70× (SSI_2597), 29/61
  over 15% slower; 1.019× with main's reuse restored. Not reproduced in the
  authoring container (0.96–0.98×, identical allocation counts), but
  replaced by a rule that is main's for blocks under 64 KiB:
  `RECYCLE_SMALL = 8192` entries and in-place growth for small blocks.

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
src/lu/mod.rs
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
tests/issue262_scaled_matrix_finite.rs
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
