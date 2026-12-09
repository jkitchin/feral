# FERAL Context (auto-generated)

Generated: 2026-12-09T02:37:11Z

## Latest Session
File: dev/sessions/2026-12-08-02.md
```
# Session 2026-12-08-02

## Goal
Review PR #258 (issue #257: the numeric factorization polls the
`Interrupt`), then prepare the feral 0.26.0 release so hosts such as pounce
can use it.

## Accomplished
- **Reviewed PR #258 twice.**
  - First review, at accf589:
    - the wide-front deadline test was flaky (24/60 failures with 12
      concurrent copies);
    - the #227 fresh re-analysis could still arm `cost_latched` on an
      interrupt;
    - a doc comment was misplaced;
    - three documentation points.
  - Re-review, at a805a95: all six addressed. The revised test failed 2/60
    at 12 concurrent copies and 0/60 at 4, which is not blocking.
  - The PR was merged as d0b275e, which auto-closed #257.
- **Release 0.26.0 prep**, on branch `claude/release-0.26.0`.
  - Version: feral, feral-python and feral-solver go 0.25.0 → 0.26.0.
    - Minor rather than patch: `BunchKaufmanParams` gained a public
      `interrupt` field, which breaks full struct literals.
    - Updated: Cargo.toml, python/Cargo.toml, python/pyproject.toml,
      CITATION.cff (version and date), the book's getting-started line,
      and both lockfiles.
  - Ordering crates: unchanged since v0.25.0 (`git diff --stat v0.25.0
    HEAD -- crates/` is empty), so they stay at 0.3.0 / 0.4.0.
  - Docs: CHANGELOG has a dated [0.26.0] section, and the README test
    count is now 1389.
- Tests: `cargo test --workspace --release` gives 1389 passed, 0 failed,
  27 ignored.

## Benchmark Results
Full local corpus (156,929 KKT matrices). Identical to the last
full-corpus checkpoint (2026-11-19-06); the dense p90 ratios moved by 0.01
(noise).
```
KKT summary: 156929 matrices (154482 dense-eligible n <= 1000, 108 skipped n > 1000, 2339 parse-skipped)
  Inertia match: 154429/154482 (100.0%)
  Residual pass: 154207/154482 (99.8%)
  Worst residual: 2.46e-1 (POLAK6_0021)
Sparse solver: 154590/156929 total
  Inertia match vs MUMPS: 154531/154590 (100.0%)
  Residual pass: 154258/154590 (99.8%)
  Worst residual: 2.94e-4 (ERRINBAR_0824)
Dense Phase 2.8.1:  small p90 1.42 (<=2.0 PASS), medium p90 1.97 (<=3.0 PASS)
Sparse Phase 2.8.1: small p90 1.58 (<=2.0 PASS), medium p90 1.58 (<=3.0 PASS)
```

```

## Git Status
```
d0b275e Merge pull request #258 from jkitchin/claude/gallant-keller-u9yctt
a805a95 fix: address PR #258 review (#257)
ac15534 fix: keep the permute cache warm after an interrupt; cover poll paths (#257)
accf589 session: 2026-12-08-01 checkpoint (issue #257 numeric interrupt)
301c246 feat: numeric factorization polls the Interrupt (#257)
```

## Test Status
```
test symbolic::tests::test_perm_inverse_consistency ... ok
test symbolic::tests::test_symbolic_factorize_basic ... ok
test symbolic::tests::test_symbolic_factorize_dense ... ok
test symbolic::tests::test_symbolic_factorize_kkt ... ok
test symbolic::tests::choose_adaptive_rules ... ok
test symbolic::tests::issue_3_scotchnd_on_kkt_recurses_after_o13 ... ok
test numeric::factorize::tests::issue_5_mss1_zero_tol_sweep_diagnostic ... ok
test symbolic::tests::autorace_shared_mc64_selection_matches_independent_arms ... ok
test numeric::factorize::tests::issue_5_mss1_pivot_threshold_sweep_diagnostic ... ok
test scaling::infnorm::tests::compute_infnorm_on_worker_matches_serial_issue_237 ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test dense::factor::contrib_layout_tests::packed_contribution_is_the_square_lower_triangle ... ok
test scaling::tests::pick_scaling_strategy_routes_clnlbeam_to_infnorm ... ok
test numeric::solver::tests::max_factor_bytes_between_the_predictions_runs_sequential_issue_249 ... ok
test scaling::infnorm::tests::chunked_sweep_matches_serial_bitwise_issue_237 ... ok
test scaling::hungarian::tests::mc64_hungarian_no_quadratic_heap_realloc_regression ... ok
test numeric::solve::tests::cb_core_profitable_matches_the_plan_gate ... ok

test result: ok. 505 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 1.83s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-08-02.md)

Full local corpus (156,929 KKT matrices). Identical to the last
full-corpus checkpoint (2026-11-19-06); the dense p90 ratios moved by 0.01
(noise).
KKT summary: 156929 matrices (154482 dense-eligible n <= 1000, 108 skipped n > 1000, 2339 parse-skipped)
  Inertia match: 154429/154482 (100.0%)
  Residual pass: 154207/154482 (99.8%)
  Worst residual: 2.46e-1 (POLAK6_0021)
Sparse solver: 154590/156929 total
  Inertia match vs MUMPS: 154531/154590 (100.0%)
  Residual pass: 154258/154590 (99.8%)
  Worst residual: 2.94e-4 (ERRINBAR_0824)
Dense Phase 2.8.1:  small p90 1.42 (<=2.0 PASS), medium p90 1.97 (<=3.0 PASS)
Sparse Phase 2.8.1: small p90 1.58 (<=2.0 PASS), medium p90 1.58 (<=3.0 PASS)

```

## Recent Decisions
`grow_pooled_front`. `peak_bytes_parallel(threads)` bounds the parallel
driver over every schedule: the task-plan frontier (max-weight antichain
of task-root blocks) plus `threads + 1` running tasks. A parallel `Solver`
whose budget admits `peak_bytes` but not the parallel bound runs the
sequential driver for that factorization; it does not refuse. Two
allocation changes make the model hold:
- the parallel driver holds packed blocks;
- `extract_contrib` recycles a pooled buffer only when
  `len ≤ cap ≤ len + max(len/8, 512)`, so every block's capacity is
  bounded. An unfit buffer is freed before the new block is allocated.

**Why.** The old `factor_bytes + peak_contrib_bytes` missed four things:
amalgamation fill (1.50× the column counts on Primal2 AMF), per-node index
data (0.78 GB), the analysis (0.77 GB) and the workspace. It ran
1.4–2.6× below the measured memory, so `max_factor_bytes` did not protect
the process. Square blocks in the parallel driver were a scoping leftover
of the 2026-11-12 packing decision, not a requirement. The pool's
`reserve` reuse let a block keep a larger buffer's capacity, which no
schedule-free bound could cover. The parallel bound is loose (1.7× on AMF,
3.0× on AMD), so refusing on it would reject jobs that fit. Falling back
to the bit-exact sequential driver costs only time.

**Evidence.** `dev/research/issue-249-memory-gap.md` and journal
2026-11-24-03. Primal2, sequential: AMF predicted 4.92 vs measured
4.86 GB (old 3.53); AMD 8.58 vs 8.56 (old 8.30). AMF parallel, 4
threads: 7.63 → 5.89 GB, wall 69 → 60 s. `tests/issue249_memory_model.rs`: the prediction bounds the
measured heap peak on grids and a KKT, within 1.03–1.08× sequential and
1.20–1.25× parallel. Stored terms equal the factors' real buffer lengths.
`peak_contrib_bytes` keeps its classic square meaning (tried-and-rejected
2026-11-12).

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

(truncated from      353 lines to 350 line budget)
