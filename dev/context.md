# FERAL Context (auto-generated)

Generated: 2026-12-19T19:28:13Z

## Latest Session
File: dev/sessions/2026-12-19-01.md
```
# Session 2026-12-19-01

**Benchmark note:** the first bench run missed a target: sparse small-front
p90 was 2.09 (target 2.0; 1.58 at the last checkpoint). Unmodified main
measured 2.02 and 1.88 on the same loaded machine, so it is not attributed
to this change. Rerun on an idle machine before the release.

## Goal
Stop the parallel driver losing time as threads are added on trees of many
tiny fronts, and let a host set the thread count per `Solver` (pounce#965).

## Accomplished
- Parallel driver: no global lock per supernode (`factorize.rs`). Blocks
  that stay in a task stay in its workspace; crossing blocks and node
  factors have their own slots.
- `Solver::with_num_threads`, `set_num_threads`, `num_threads`.
- Tests: `task_plan_parity` sweep over mixed cutoffs at 1/2/4/8 threads;
  `solver_num_threads_sizes_its_own_pool`; race-probe inheritance.
- `cargo test --workspace --release` with the corpus linked: 1390 passed,
  0 failed, 27 ignored.

## Benchmark Results
Timing of the change, best factor ms, 0.26.0 -> branch (synthetic radial
network, n = 2.25M, 14-core M4 Pro under load):
1 thread 412 -> 417, 2: 359 -> 290, 4: 350 -> 230, 8: 307 -> 203,
14: 296 -> 207. Bit-identical solutions.

Full local corpus (156,929 KKT matrices); accuracy identical to the last
checkpoint and to main:
```
Dense inertia match: 154429/154482, residual pass 154207/154482
Sparse inertia vs MUMPS: 154531/154590, residual pass 154258/154590
Worst residual: dense 2.46e-1 (POLAK6_0021), sparse 2.94e-4 (ERRINBAR_0824)
p90 vs MUMPS      branch (3 runs)       main (2 runs)
dense small       1.62 1.57 1.64        1.56 1.60
dense medium      2.22 2.13 2.22        2.12 2.17
sparse small      2.09 1.90 2.00        2.02 1.88
sparse medium     2.09 1.90 2.00        2.02 1.89
```

## Decisions Made
- The default thread count is unchanged. A size-aware default waits for
  timings of this fix on the reporter's cases.

## Abandoned Approaches
- A locked slot for every supernode: it fixed the scaling but slowed one
  thread (386 -> 411 ms), because inlined nodes still took locks.

## Next Session Should
1. Time the fix on the pounce#965 cases (Harrow, Hackham, Norwood), which
```

## Git Status
```
8f203b0 feat(solver): per-Solver thread count, with_num_threads (pounce#965)
8920fd3 perf(parallel): no global lock per supernode in the parallel driver (pounce#965)
013e2c1 Merge pull request #259 from jkitchin/claude/release-0.26.0
f1f6b1f session: 2026-12-08-02 checkpoint (PR #258 review, release 0.26.0 prep)
c8b710d release: bump feral to 0.26.0
```

## Test Status
```
test symbolic::tests::test_contrib_sizes_nonnegative ... ok
test symbolic::tests::test_perm_inverse_consistency ... ok
test symbolic::tests::test_symbolic_factorize_dense ... ok
test symbolic::tests::test_symbolic_factorize_basic ... ok
test symbolic::tests::test_symbolic_factorize_kkt ... ok
test numeric::solver::tests::warm_refactor_recycles_output_buffers_issue_153 ... ok
test symbolic::tests::choose_adaptive_rules ... ok
test symbolic::tests::issue_3_scotchnd_on_kkt_recurses_after_o13 ... ok
test numeric::solver::tests::solver_num_threads_sizes_its_own_pool ... ok
test symbolic::tests::autorace_shared_mc64_selection_matches_independent_arms ... ok
test dense::factor::contrib_layout_tests::packed_contribution_is_the_square_lower_triangle ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test numeric::solver::tests::max_factor_bytes_between_the_predictions_runs_sequential_issue_249 ... ok
test scaling::infnorm::tests::compute_infnorm_on_worker_matches_serial_issue_237 ... ok
test scaling::infnorm::tests::chunked_sweep_matches_serial_bitwise_issue_237 ... ok
test scaling::hungarian::tests::mc64_hungarian_no_quadratic_heap_realloc_regression ... ok
test numeric::solve::tests::cb_core_profitable_matches_the_plan_gate ... ok

test result: ok. 506 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.22s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-19-01.md)

Timing of the change, best factor ms, 0.26.0 -> branch (synthetic radial
network, n = 2.25M, 14-core M4 Pro under load):
1 thread 412 -> 417, 2: 359 -> 290, 4: 350 -> 230, 8: 307 -> 203,
14: 296 -> 207. Bit-identical solutions.

Full local corpus (156,929 KKT matrices); accuracy identical to the last
checkpoint and to main:
Dense inertia match: 154429/154482, residual pass 154207/154482
Sparse inertia vs MUMPS: 154531/154590, residual pass 154258/154590
Worst residual: dense 2.46e-1 (POLAK6_0021), sparse 2.94e-4 (ERRINBAR_0824)
p90 vs MUMPS      branch (3 runs)       main (2 runs)
dense small       1.62 1.57 1.64        1.56 1.60
dense medium      2.22 2.13 2.22        2.12 2.17
sparse small      2.09 1.90 2.00        2.02 1.88
sparse medium     2.09 1.90 2.00        2.02 1.89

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

(truncated from      355 lines to 350 line budget)
