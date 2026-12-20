# FERAL Context (auto-generated)

Generated: 2026-12-20T15:33:10Z

## Latest Session
File: dev/sessions/2026-12-20-03.md
```
# Session 2026-12-20-03

## Goal
Issue #232, continued: bring feral's sparse LU refactorization level with
HiGHS `HFactor::build` on LP bases. After 2026-12-20-02 the 0.22 rule
was still ~2x HiGHS, with the gap spread over every phase. The maintainer
chose a separate pivot rule for discopt, leaving `Markowitz` (and
pounce) on the 0.22 order.

## Accomplished
- Per-phase instruction comparison with HiGHS on piperout-d27: feral ~43M
  Ir per factorization vs 15.9M (triangular + setup ~20M vs 10.0M, kernel
  ~8M vs 2.7M, post ~8M vs 3.3M).
- Filed jkitchin/discopt#2705: discopt refactors every 48 updates; HiGHS
  uses a solve-cost clock (min 50, max 5000). discopt#1008's sweep of
  100/200/500 could not pass feral's default `max_updates = 64`. Not
  measured here.
- Research note dev/research/lu-markowitz-suhl-2026-12-20.md, plan
  dev/plans/lu-markowitz-suhl.md.
- 2173245: `LuPivoting::MarkowitzSuhl` (src/lu/markowitz_suhl.rs):
  count-only peel of column then row singletons on the input, kernel with
  count linked lists. Shares `assemble_into`. tests/lu_markowitz_suhl.rs
  (15 tests, external oracles); tests/lu_refactor_inplace.rs runs under
  both rules.
- bff05ec: kernel update walks each column as one slice, stamp array for
  seen rows. Output identical; QPLIB_1157 in place 5.16 -> 4.40 ms.
- Results, in place median (min-of-runs in the journal):

  | basis | Markowitz | MarkowitzSuhl | HiGHS |
  |---|---|---|---|
  | piperout-d27 (m 17,470) | 4.22 ms | 2.70 ms | 2.14-2.43 ms |
  | QPLIB_1157 (m 3,937) | 8.14 ms | 4.40 ms | 3.79 ms |
  | QPLIB_3852 (m 1,760) | 0.161 ms | 0.148 ms | 0.102 ms |
  | bchoco06 (m 833) | 0.097 ms | 0.061 ms | 0.053 ms |

  Fill: piperout 51,945 -> 51,783; QPLIB_1157 51,254 -> 40,224;
  bchoco06 2,459 -> 2,464; 40 synthetic bases lower on all 40 (geomean
  0.989).
- `cargo test --release --workspace`: 1409 passed, 0 failed, 27 ignored.

**Unfavourable:**
- Still not at parity: ~1.1-1.25x HiGHS on piperout median, 1.16x on
  QPLIB_1157, 1.45x on QPLIB_3852, 1.15x on bchoco06.
- The shared post phase (U-row remap/sort, L row index, Vec-per-row U)
  is ~8M Ir vs HiGHS's 3.3M on piperout and was not changed.
- bchoco06 fill +5 entries (+0.2%).
- Rejected: ordered-map (BTreeMap) walk for the 0.22 search, exact but
  in place 4.32 -> 6.11 ms (tried-and-rejected.md 2026-12-20).

## Benchmark Results
```

## Git Status
```
bff05ec MarkowitzSuhl: walk each updated column as one slice, stamp seen rows (#232)
2173245 SparseLu: add LuPivoting::MarkowitzSuhl, a faster Markowitz rule for LP bases (#232)
7278fba research+plan: second Markowitz pivot rule in the Suhl-Suhl layout (#232)
5e16d7f journal: #232 discopt refactor-policy issue and the HiGHS phase gap
7773e46 dev logs: record the rejected ordered-map column search (#232)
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

test result: ok. 510 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.76s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-20-03.md)

Corpus not linked in this container; the bench does not exercise the LU.
KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
  Inertia match: 1/1 (100.0%)
  Residual pass: 1/1 (100.0%)
  Worst residual: 1.14e-15 (densecol_kkt_300_0000)

--- Sparse solver validation ---
Sparse solver: 2/2 total
  Inertia match vs MUMPS: 2/2 (100.0%)
  Residual pass: 2/2 (100.0%)
  Worst residual: 1.26e-16 (densecol_kkt_300_0000)
Identical to 2026-12-20-02.

```

## Recent Decisions
- **Solve gate.** The tree-parallel solve no longer takes a shared lock per
  front, which is what `MIN_COST_PER_FRONT = 64` was calibrated against. The
  constant is left alone because the only new timings come from a heavily
  loaded machine. They suggest it is too high
  (`dev/research/issue-175-cb-solve-gate-overhead.md`, addendum).

## 2026-12-20 — A second Markowitz rule, `LuPivoting::MarkowitzSuhl`, with no pivot-order contract (issue #232)

**Decision.** `LuPivoting` gains `MarkowitzSuhl`: the same threshold test,
cost, search budget, zero tolerance, singular handling and `SparseLu`
output as `Markowitz`, organised as Suhl and Suhl (1990) do for LP bases
(count-only triangular peel on the input, then a kernel searched through
count linked lists). Its pivot order is explicitly not a compatibility
promise and may change between releases. `Markowitz` stays the default
and keeps its 0.22 order (2026-11-13 entry, pounce). Both share
`assemble_into`, so the in-place refactor equals a fresh factor under
either rule. `LuPivoting::is_markowitz()` is the dispatch test.

**Why.** The 0.22 order ties `Markowitz` to a lazy count heap and per-entry
list mutation; the gap to HiGHS `HFactor::build` was spread over every
phase of that layout (~43M vs 15.9M Ir per factorization on
piperout-d27). discopt's simplex needs refactorization speed, not that
order. Decided with the maintainer; the alternative, changing
`Markowitz` itself, would break pounce's contract.

**Evidence.** piperout-d27 in place median 4.22 -> 2.70 ms (HiGHS
2.14-2.43 in the same window); QPLIB_1157 8.14 -> 4.40 ms (HiGHS 3.79),
fill 51,254 -> 40,224; fill lower on all 40 synthetic bases (geomean
0.989). tests/lu_markowitz_suhl.rs; tests/lu_refactor_inplace.rs under
both rules; golden test unchanged. Journal 2026-12-20-01.

## Recent Tried-and-Rejected
  recycled `Vec` once. Digests identical (piperout-d27, 3 seeds, 40-seed
  sweep). Not faster: callgrind 690.0M -> 710.4M Ir (the extra copy);
  piperout-d27 interleaved 12 x 150: in-place median 3.89 -> 3.96 ms, min
  3.63 -> 3.67; fresh median 5.47 -> 5.79, min 4.78 -> 5.08. The per-row
  buffers are touched once either way; the gain from sequential remap did
  not cover the copy. A real gain here needs `SparseLu` itself to store U
  flat (FT update, solves), not a staging buffer.

## 2026-12-20: ordered-map walk for the Markowitz column search (issue #232)

- Replaced the per-count heaps with a `BTreeMap<key, copies>` walked in
  key order, so live candidates are read in place instead of popped and
  re-pushed; stale keys met by the walk are removed after it. Pivots stay
  exact: piperout-d27 digest 31399b05c1410d43 and the 40-seed sweep
  unchanged.
- Slower: piperout-d27 interleaved 6 x 200, in place median 4.32 -> 6.11 ms,
  min 3.65 -> 5.37; fresh median 6.63 -> 8.42. callgrind 690M -> 911M Ir
  (5 reps). B-tree search and node inserts cost ~300 Ir per elimination
  push, more than the pops they replace. An exact in-place walk needs a
  structure whose insert is as cheap as a 4-ary heap push.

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
