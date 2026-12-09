# FERAL Context (auto-generated)

Generated: 2026-12-08T22:31:52Z

## Latest Session
File: dev/sessions/2026-12-08-01.md
```
# Session 2026-12-08-01

**Benchmark caveat (read first):** no KKT corpus in this container
(`data/matrices/` holds only the generated fixtures). The bench covered the
2 committed fixtures. The results match the last session's: 2/2 pass, worst
residual 1.26e-16. They are not comparable to corpus runs.

## Goal
Fix issue #257: make the numeric factorization poll the 0.25 `Interrupt`
by re-landing the numeric half of the parked #194 / PR #195.

## Accomplished
- 301c246, `feat: numeric factorization polls the Interrupt (#257)`.
  - The interrupt is carried on `BunchKaufmanParams::interrupt`.
    `Solver::factor` syncs it from `snode_params.interrupt`.
  - Poll sites:
    - the sequential supernode loop;
    - the parallel task loop, which unwinds through `first_error`;
    - the blocked frontal panel loop;
    - the unblocked frontal loop, every 16 steps.
  - Stages are `"numeric"` and `"numeric_front"`.
  - Places that could swallow an interrupt or latch on it, fixed:
    - #65 MC64 retry: propagated, and the latch stays disarmed. This is
      the same defect #195's review found.
    - #227 reanalysis trial: refunded, and nothing is judged.
    - #203 ordering race: no result is recorded, so it re-runs.
  - Docs: the `FeralError::Interrupted` doc, the `with_interrupt` doc,
    book/src/ordering.md, and the CHANGELOG Unreleased section.
- Tests:
  - `tests/issue257_numeric_interrupt.rs`, 5 tests. Inertia oracle:
    Gershgorin. Bit-identity is checked against the unarmed run. A
    wide-front deadline is reported at `numeric_front` on both drivers.
  - `tests/issue257_interrupt_during_mc64_retry.rs`, ported from #195.
  - RED with `src/` stashed: 5 of 7 fail. The bit-identity test and the
    first-factorization companion test pass, as expected.
  - `cargo test --workspace --release`: 1381 passed, 0 failed, 27 ignored.
    The previous count was 1374; this session added 7.
- Overhead of an armed interrupt that never triggers, on a 400x400
  indefinite grid with 28346 supernodes, median of 15 runs: 0.995x
  sequential and 0.975x parallel relative to unarmed. That is noise.

## Benchmark Results
```
2 fixtures; Residual pass: 2/2 (100.0%); worst residual 1.26e-16
(densecol_kkt_300_0000); dense subset 1/1, worst 1.14e-15.
No oracle timings.
```

## Decisions Made
- The interrupt lives on `BunchKaufmanParams`, not in the thread-local
```

## Git Status
```
301c246 feat: numeric factorization polls the Interrupt (#257)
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

test result: ok. 497 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.84s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-08-01.md)

2 fixtures; Residual pass: 2/2 (100.0%); worst residual 1.26e-16
(densecol_kkt_300_0000); dense subset 1/1, worst 1.14e-15.
No oracle timings.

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
tests/threshold_consistency.rs
tests/tiny_fast_path.rs
tests/wide_star/mod.rs
tests/wide_tree_memory.rs
```
