# FERAL Context (auto-generated)

Generated: 2026-12-24T15:39:01Z

## Latest Session
File: dev/sessions/2026-12-24-02.md
```
# Session 2026-12-24-02

## Goal
Implement issue #268 except 32-bit indices.

## Accomplished
- One input pattern shared by `Solver` and the permute cache; `member_rows` no
  longer stored in the analysis; memory model updated.
- Stored pattern, elimination tree, column counts and placeholder supernode rows
  removed (breaking); `column_structure()` rebuilds the first three on demand.
- Heap held by a `Solver`: 1018.0 -> 803.6 MB on a 1.5M-unknown AC-OPF KKT.
  Refactor time within noise.
- New tests: pattern sharing across refactor, analysis rebuild and pattern
  change; batched and unbatched factors bit-identical on the parity corpus;
  delayed fronts against the pattern-built layout; `column_structure()` against
  elimination by definition.
- #266 (session 01) merged as PR #269.
- `cargo test --workspace --release` and `cargo test` pass, 0 failed. Python
  tests: 72 passed, 1 skipped.

## Benchmark Results
```
cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2. Not comparable with earlier sessions.
```

## Decisions Made
- Shared `Arc<InputPattern>`; `member_rows` kept but empty; per-column arrays
  removed (dev/decisions.md).

## Abandoned Approaches
- None.

## Next Session Should
- Run the full corpus bench before a release (#266 changes factors).
- #268: 32-bit indices are the part left (`dev/plans/issue-268-retained-memory.md`).
- Bump the version as breaking at the next release.
- #267: extend-add is 3-6% after #266; fold it into #125.
```

## Git Status
```
82191ce docs: plan, decision and checkpoint for #268
88688af perf(memory): hold the input pattern once, drop small-leaf rows (#268)
bacee16 Merge pull request #269 from jkitchin/claude/adoring-fermat-ryutj6
e8398a7 docs: research note, decision and checkpoint for #266
9732c1c feat(symbolic): merge a child that adds no explicit zeros (#266)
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

test result: ok. 525 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 4.80s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-24-02.md)

cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2. Not comparable with earlier sessions.

```

## Recent Decisions
  when `nrow(child) - ncol(child) == nrow(parent)`, whatever the widths. The
  root cap and `merge_flop_budget` still apply.
- On by default although AC-OPF KKTs on real grids showed no measurable gain:
  it adds no fill or flops, was not measurably slower on any matrix tried, and gave 6-28% on
  lattice KKTs. Evidence: `dev/research/issue-266-zero-fill-merge.md`.
- `SupernodeParams::merge_zero_fill = false` keeps the 0.27.0 rule bit for bit.
  Tests pinned to digests of older releases use it, so those digests did not
  change. No digest is pinned for the new default.

## 2026-12-24: one shared input pattern, no stored small-leaf rows (#268)

- `Solver::last_pattern` is an `Arc<InputPattern>` and the permute cache holds
  the same `Arc`. It replaces the `pattern_verified` flag of #237: the warm path
  skips its comparison only when the cache was built from that very allocation,
  otherwise it compares in full and adopts the `Solver`'s copy.
- `member_rows` stays as a public field but is left empty in an analysis;
  `static_rows` is the same list. Removing the field would break callers.
- Not done: `permuted_pattern`, `Supernode::row_indices`, `etree`, `col_counts`
  and 32-bit indices. See the plan for who still reads them.

## 2026-12-24: the analysis drops its per-column arrays (#268, breaking)

- Removed `permuted_pattern`, `etree`, `col_counts` and
  `Supernode::row_indices`. No factorization or solve needs them; the first
  three are rebuilt by `column_structure()`, for diagnostics and Python.
- Fronts with delayed pivots take their rows from `static_rows` with the delayed
  columns inserted, as the accumulator path already did. `build_row_indices`
  stays as the independent reference behind `use_static_row_indices = false`,
  which now rebuilds the pattern per call.
- Supersedes the "Not done" line of the previous entry, except 32-bit indices.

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
tests/issue262_dense_lu_schur_overflow.rs
tests/issue262_mc64_reuse_overflow.rs
tests/issue262_nonfinite_factor_solve.rs
tests/issue262_overflow_regressions.rs
tests/issue262_scaled_matrix_finite.rs
tests/issue266_zero_fill_merge.rs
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
tests/tiny_fast_path.rs
tests/wide_star/mod.rs
tests/wide_tree_memory.rs
```
