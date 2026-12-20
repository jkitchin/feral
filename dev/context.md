# FERAL Context (auto-generated)

Generated: 2026-12-20T17:51:17Z

## Latest Session
File: dev/sessions/2026-12-20-06.md
```
# Session 2026-12-20-06

## Goal
Issue #232, continued: close the remaining gap between
`LuPivoting::MarkowitzSuhl` refactorization and HiGHS `HFactor::build`
after 2026-12-20-05 (piperout ~1.1-1.25x, QPLIB_1157 1.16x).

## Accomplished
- 5eeb045: U rows and the column index of U (`u_rows`, `u_above`) are
  each one packed buffer (`src/lu/row_store.rs`, start/len/cap per row,
  relocation and compaction) instead of a `Vec` per row. Factor
  output is written flat (`u_ptr`/`u_ent`) and the remap pass runs over it;
  the outgoing factor's buffers are reused by the next in-place
  refactor. Pivots and factors bit-identical (all digests unchanged).
  Cache-sim (11 refactors): Suhl Ir 264.2M -> 253.3M, LL misses
  1.93M -> 1.77M; Markowitz LL misses 3.68M -> 2.69M. Piperout median /
  min ms: Suhl in place 3.31/2.41 -> 2.75/2.32, fresh 4.14/3.25 ->
  3.08/2.48; Markowitz in place 5.46/4.26 -> 4.33/3.50.
- 88348b6: scale-is-identity computed once per factor, not per solve;
  scratch vectors resized, not zeroed, at factor time. Piperout ftran
  min 58.9-59.4 -> 35.2-36.9 us, btran 63.2-63.4 -> 39.3-40.6 us.
- 66331c2: MarkowitzSuhl dense tail: once the live kernel holds
  >= 0.5 d^2 entries (16 <= d <= 2048) it is finished by dense partial
  pivoting, sparsest column first. QPLIB_1157 in place 4.21-4.38 ->
  3.30-3.46 ms (HiGHS 3.68-3.83), fill 40,224 -> 41,725. Other real
  bases do not switch (bit-identical). 3 new tests.
- Reading A's values once in setup: no gain, reverted (journal 20:10).
- Tests: `cargo test --release --workspace` 1416 passed, 0 failed,
  27 ignored.

Results, in place median, interleaved with HiGHS on the same machine:

| basis | MarkowitzSuhl (03) | MarkowitzSuhl (now) | HiGHS |
|---|---|---|---|
| piperout-d27 | 2.70 ms | 2.45-2.76 ms | 2.25-2.59 ms |
| QPLIB_1157 | 4.40 ms | 3.30-3.46 ms | 3.68-3.83 ms |

**Unfavourable:**
- piperout still 5-10% behind HiGHS. Phase split (ms): setup 0.43,
  stage1 0.66, kernel 0.74, remapU 0.30, uabove 0.24, rest ~0.3; no
  single phase carries the gap.
- QPLIB_1157 fill +3.7% from the dense tail (partial pivoting).
- `lu_update_alloc_probe` fails under `--features lu-ft-invariant-check`
  (the checker allocates); it fails identically on 1795fd7. Passes
  without the feature (10.2 allocs/update).

## Benchmark Results
Corpus not linked in this container; the bench does not exercise the LU.
```
KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
```

## Git Status
```
a08e427 dev logs: renumber this branch's 2026-12-20 sessions after main's
ee04a49 MinHeap4: iterate children over a slice (clippy 1.100 needless_range_loop)
e8a9ae4 session: 2026-12-20-04 checkpoint (#232 flat U, solve flag, dense tail)
66331c2 MarkowitzSuhl: finish a kernel that has filled in with dense elimination
88348b6 SparseLu: compute scale-is-identity once per factor, not per solve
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
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok

test result: ok. 517 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.47s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-20-06.md)

Corpus not linked in this container; the bench does not exercise the LU.
KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
  Inertia match: 1/1 (100.0%)
  Residual pass: 1/1 (100.0%)
  Worst residual: 1.14e-15 (densecol_kkt_300_0000)

Sparse solver: 2/2 total
  Inertia match vs MUMPS: 2/2 (100.0%)
  Residual pass: 2/2 (100.0%)
  Worst residual: 1.26e-16 (densecol_kkt_300_0000)
Identical to 2026-12-20-05.

```

## Recent Decisions
0.989). tests/lu_markowitz_suhl.rs; tests/lu_refactor_inplace.rs under
both rules; golden test unchanged. Journal 2026-12-20-01.

## 2026-12-20: MarkowitzSuhl dense tail; packed U storage in SparseLu

**Decision.** (1) `LuPivoting::MarkowitzSuhl` switches to dense
right-looking elimination with partial pivoting by rows once the live
kernel has d rows, 16 <= d <= 2048, and at least 0.5 d^2 live entries;
the next pivot column is the sparsest remaining one whose maximum exceeds
the zero tolerance. (2) `SparseLu` stores U rows and the column index of
U in `RowStore` (one buffer, start/len/cap per row) instead of
`Vec<Vec<_>>`.

**Why.** (1) QPLIB_1157's kernel reaches 55% density at d = 101; the
sparse kernel's list and pattern work dominated there. 0.5 was the best
of a sweep (journal 2026-12-20-01 19:30): in place 4.3 -> 3.3 ms, fill
+3.7%. Partial pivoting satisfies the threshold test for any u <= 1.
(2) Per-row allocations and scattered rows cost ~25% of LL misses on
piperout-d27; the flat layout cut in-place refactor 3.31 -> 2.75 ms
with bit-identical output.

**Consequences.** MarkowitzSuhl pivot order changes on bases that reach
the switch (it carries no order contract). `Markowitz` is unaffected in
order and output.

Note (2026-12-20, merge of main into the #232 branch): this branch's
session checkpoints 2026-12-20-01..04 were renumbered 2026-12-20-03..06
and its journal 2026-12-20-01.org became 2026-12-20-03.org, because main's
0.26.1 release sessions had taken those numbers. "Journal 2026-12-20-01"
in the two entries above means dev/journal/2026-12-20-03.org.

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
