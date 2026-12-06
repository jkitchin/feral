# FERAL Context (auto-generated)

Generated: 2026-12-06T15:03:36Z

## Latest Session
File: dev/sessions/2026-12-06-01.md
```
# Session 2026-12-06-01

**Benchmark caveat:** no KKT corpus in this container. The bench covered
only the 2 committed fixtures. This session changed no Rust code.

## Goal
Review the four open PRs from an outside contributor (#253–#256). Then, at
the maintainer's request, remove `feral.ipm.KktSolver` in 0.26.0 instead
of merging the three PRs that fix it.

## Accomplished
- Reviewed #253, #254, #255 (KktSolver) and #256 (refinement plateau, #243).
  - Each KktSolver PR fixes a real bug. Each new test fails on 515087a and
    passes with its fix. Merged together: 71 passed, 1 skipped.
  - #256: the solve-module `cargo test` passes (69). Not mergeable yet:
    the #243 corpus residual gate has not been run, and pounce has not
    been checked.
- Checked whether anyone uses `feral.ipm`: pounce and discopt do not
  (code search of both repos).
- 6a2019b removes `feral.ipm` and updates README.md, python/README.md,
  the book, the package docstring, the CHANGELOG (Unreleased/Removed) and
  decisions.md.
  - `pytest python/tests`: 64 passed, 1 skipped (68 on main, less the 4
    KktSolver tests).
  - The replacement README pattern was run against the bindings.
- Installed the pre-commit hook in this clone. `core.hooksPath` was
  unset.
- Drafted closing replies for #253–#255. They are not posted.

## Benchmark Results
```

8 matrices benchmarked
Generated 2 issue-#80 dense-column regression fixture(s) in data/matrices/synthetic-regression

2 KKT matrices total

KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
  Inertia match: 1/1 (100.0%)
  Residual pass: 1/1 (100.0%)
  Worst residual: 1.14e-15 (densecol_kkt_300_0000)

--- Sparse solver validation ---
Sparse solver: 2/2 total
  Inertia match vs MUMPS: 2/2 (100.0%)
  Residual pass: 2/2 (100.0%)
  Worst residual: 1.26e-16 (densecol_kkt_300_0000)
```
These match the previous session's 2-fixture run. No solver code changed.

```

## Git Status
```
6a2019b python: remove feral.ipm.KktSolver
515087a Merge pull request #252 from jkitchin/claude/zen-hamilton-tra4mp
d94d217 session: 2026-11-24-04 checkpoint (release 0.25.0 prep)
afe4dc5 docs: CHANGELOG [0.25.0] section; book and README current for 0.25.0
81cc2cb release: bump feral to 0.25.0 and the six ordering crates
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
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test scaling::hungarian::tests::mc64_hungarian_no_quadratic_heap_realloc_regression ... ok
test numeric::solve::tests::cb_core_profitable_matches_the_plan_gate ... ok

test result: ok. 497 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.35s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-06-01.md)


8 matrices benchmarked
Generated 2 issue-#80 dense-column regression fixture(s) in data/matrices/synthetic-regression

2 KKT matrices total

KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
  Inertia match: 1/1 (100.0%)
  Residual pass: 1/1 (100.0%)
  Worst residual: 1.14e-15 (densecol_kkt_300_0000)

--- Sparse solver validation ---
Sparse solver: 2/2 total
  Inertia match vs MUMPS: 2/2 (100.0%)
  Residual pass: 2/2 (100.0%)
  Worst residual: 1.26e-16 (densecol_kkt_300_0000)
These match the previous session's 2-fixture run. No solver code changed.

```

## Recent Decisions

**Decision.** The Python `feral.ipm` module (`KktSolver`, `FactorReport`)
is removed in 0.26.0 without a deprecation release. feral factors the
matrix and reports the inertia (`Solver.factor` / `refactor` with
`expected_inertia`). The δ_w / δ_c correction strategy belongs to the
interior-point method that calls it. feral will not ship one.

**Why.** Three outside PRs (#253, #254, #255) showed that the loop never
worked as designed:
- perturbed retries factored the previous call's values;
- `δ_w` was added to the constraint block;
- the first `δ_w` trial was 1e-20, so 8 attempts never exceeded about 3e-14.

None of feral's known consumers used it. pounce runs its own Ipopt-style
handler over `feral::Solver`, and discopt uses the Rust crate for LP/LU
and imports neither `feral.ipm` nor `KktSolver`. Its only exercise was a
single-factor example, so fixing it would leave an untested copy of a
strategy that already lives, tested, in the IPMs. feral-solver is 0.x, so
a minor release may break the API. The human chose removal in 0.26 over a
deprecation cycle.

**Evidence.** Journal 2026-12-06-01:
- the three PRs' tests fail on 515087a and pass with their fixes;
- code search of pounce and discopt found no `KktSolver` or `feral.ipm`
  usage;
- after removal, `pytest python/tests` gives 64 passed, 1 skipped (68 on
  main, less the 4 `KktSolver` tests);
- the README replacement pattern (`set_values` + `refactor` with
  `expected_inertia`) was run against the bindings: one symbolic call, and
  `WRONG_INERTIA` reported with the found inertia.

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

(truncated from 355 lines to 350 line budget)
