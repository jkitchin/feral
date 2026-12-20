# FERAL Context (auto-generated)

Generated: 2026-12-20T14:13:17Z

## Latest Session
File: dev/sessions/2026-12-20-01.md
```
# Session 2026-12-20-01

## Goal
Issue #232: threshold-Markowitz sparse LU about 2x slower than HiGHS
HFactor on discopt's near-triangular piperout-d27 basis. Pivots must stay
bit-identical (decisions.md 2026-11-13, `tests/lu_markowitz_golden.rs`).

## Accomplished
- Measured on the real basis for the first time on one machine. Basis
  from discopt commit b155b355; HiGHS 1.15.1 built here (Release, static)
  with the issue's `hfactor_bench.cpp`. discopt's branch already calls
  `refactor_markowitz`, so in-place time is the figure that matters.
- Phase split before the changes (in place, min of 300, temporary
  timers): setup 0.64 ms, singleton peel 1.43, kernel 1.69 (search ~70%
  of it: 31,844 heap pops, 22,622 stale), post-processing 0.89.
- d2adfc1: 4-ary min-heap for the column counts (same pop sequence as the
  binary heap; unit test against `std::BinaryHeap`).
- 82c425f: `u_above` counts and `max|U|` gathered in the Markowitz remap
  pass (`UStats`), so post-processing makes two passes over the U rows
  instead of four.
- babdaa1: column lists filled by straight copy (`Lists::reset_filled`;
  unit test against reset + push).
- Digests identical after every change: piperout-d27 31399b05c1410d43,
  synthetic seeds 200fc855bc09dc10 / 0c4508fb7a46a918 / 36d53d4060eb6c35.
- Final, 10 interleaved rounds x 150 reps, same window:

  | piperout-d27 | 8e12343 (base) | this branch | HiGHS HFactor::build |
  |---|---|---|---|
  | in place, median of medians | 6.25 ms | 5.31 ms | 2.35 ms |
  | in place, min | 5.35 ms | 4.67 ms | 2.08 ms |
  | fresh, median of medians | 7.84 ms | 7.96 ms | - |
  | fresh, min | 6.18 ms | 5.65 ms | - |

- `cargo test --release --workspace`: 1393 passed, 0 failed, 27 ignored.

**Unfavourable:**
- About 2.2x to HiGHS remains in place (5.31 vs 2.35 ms median).
- The fresh-path median did not move (7.84 vs 7.96 ms, within noise);
  only its min improved.
- callgrind instruction count is higher than the base (749M -> 833M Ir,
  5 reps): the 4-ary heap adds +114M Ir. The other two changes take off
  30M. The wall-clock gain is from fewer heap levels, not from less work.
- This VM's noise on a min-of-200 is about +-0.3 ms; single changes below
  that were judged by callgrind Ir plus repeated interleaved runs.

## Benchmark Results
Corpus not linked in this container (as in 2026-11-13-02); the bench does
not exercise the LU.
```
KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
```

## Git Status
```
babdaa1 Markowitz LU: fill the column lists by straight copy (#232)
82c425f SparseLu: gather U-row stats in the Markowitz remap pass (#232)
d2adfc1 Markowitz LU: 4-ary min-heap for the column counts (#232)
8e12343 Merge pull request #260 from jkitchin/parallel-slot-stores-num-threads
a187619 Merge branch 'parallel-solve-local-contribs' into parallel-slot-stores-num-threads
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
test scaling::infnorm::tests::chunked_sweep_matches_serial_bitwise_issue_237 ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok

test result: ok. 509 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 3.29s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-20-01.md)

Corpus not linked in this container (as in 2026-11-13-02); the bench does
not exercise the LU.
KKT summary: 2 matrices (1 dense-eligible n <= 1000, 1 skipped n > 1000, 0 parse-skipped)
  Inertia match: 1/1 (100.0%)
  Residual pass: 1/1 (100.0%)
  Worst residual: 1.14e-15 (densecol_kkt_300_0000)
Sparse solver: 2/2 total
  Inertia match vs MUMPS: 2/2 (100.0%)
  Residual pass: 2/2 (100.0%)
  Worst residual: 1.26e-16 (densecol_kkt_300_0000)
Identical to 2026-11-13-02.

```

## Recent Decisions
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

## 2026-12-19-02: a one-worker pool runs the sequential drivers; the solve gate constant stays at 64 (pounce#965)

- **One worker.** When a `Solver`'s pool has one worker, requested or
  derived, the factorization and the refined solve run their sequential
  drivers inside `pool.install`. Factors and solutions are bit-identical.
  Evidence: 479 vs 433 ms and 24 vs 19 ms for the parallel driver on one
  worker against the sequential one (journal 2026-12-19-01). `install` is
  kept so that the scaling sweeps see one worker when the caller is itself
  inside a larger rayon pool. `ran_sequential_for_budget` stays `false`
  there, since the budget is not the reason.
- **Solve gate.** The tree-parallel solve no longer takes a shared lock per
  front, which is what `MIN_COST_PER_FRONT = 64` was calibrated against. The
  constant is left alone because the only new timings come from a heavily
  loaded machine. They suggest it is too high
  (`dev/research/issue-175-cb-solve-gate-overhead.md`, addendum).

## Recent Tried-and-Rejected
  cores): 1.164× geomean refactor time vs main, max 1.70× (SSI_2597), 29/61
  over 15% slower; 1.019× with main's reuse restored. Not reproduced in the
  authoring container (0.96–0.98×, identical allocation counts), but
  replaced by a rule that is main's for blocks under 64 KiB:
  `RECYCLE_SMALL = 8192` entries and in-place growth for small blocks.

## 2026-12-20 — issue #232: deferred column removals in the singleton peel

- **Leaving the pivot row's removals from other columns pending during the
  singleton phase**, taking U-row values from a row-wise copy of the input,
  and replaying each column's removals (in pivot-step order, swap_remove
  semantics, via a row-to-position map) when the column is next read or
  when the heaps are built. Correct: digests identical on piperout-d27
  (31399b05c1410d43) and three synthetic seeds. Not faster: callgrind
  863M -> 902M Ir (5 reps), in-place min 4.94 -> 5.15 ms, fresh 6.00 ->
  6.10 ms (interleaved, 6 x 200 reps). The motivating count (561k column
  entries "scanned" by the gather's position search) summed full column
  lengths; the search stops at the match and reads contiguous memory, so
  it was a few percent of the peel, less than the flushes, the extra
  `row_val0` array and the per-step checks cost. Diff kept out of tree.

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

(truncated from 351 lines to 350 line budget)
