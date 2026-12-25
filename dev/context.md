# FERAL Context (auto-generated)

Generated: 2026-12-25T16:34:19Z

## Latest Session
File: dev/sessions/2026-12-25-01.md
```
# Session 2026-12-25-01

## Goal
Issue #271: refactorization of a positive definite condensed AC-OPF KKT
(n = 674k) takes about twice as long as CHOLMOD.

## Accomplished
- Rebuilt the matrix from the public PGLib case78484 file
  (`bench_271_condensed_acopf`): 81,321 supernodes and 1.260G for
  sum (r-j)^2, against 81,653 and 1.29G in the issue. Values are synthetic, and
  the case file is not vendored.
- Runs of plain 1x1 pivots are eliminated, and the rest of the front updated, in
  block kernels (`src/dense/front_kernel.rs`).
- `sqd_mode` runs in blocks on the same kernels.
- Extend-add maps a child's rows once; the matrix norm no longer waits on
  its own stores.
- Factor bits are unchanged: 555 digests over 69 in-repo matrices, the condensed
  matrix in both modes, two indefinite AC-OPF KKTs.
- Debug suite: 1175 passed, 0 failed, 23 ignored. Parity, golden, blocked and SQD
  tests also pass on emulated aarch64. Rust 1.85 compiles the workspace.

## Benchmark Results
Condensed matrix, one thread, ms per refactor. The VM's speed drifts by up to
1.7x; compare minima.

|                | median of runs | min |
|----------------|----------------|-----|
| before         | 538-827        | 521 |
| after          | 322-442        | 317 |
| `sqd` before   | 500-645        | 470 |
| `sqd` after    | 280-638        | 275 |
| CHOLMOD 5.2.0  | 362-488        | 360 |

The gap to CHOLMOD was 1.2-1.5x on this machine before the change, not the 2x of
the issue.

```
cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16. No
oracle timings, so no comparison with earlier sessions.
```

## Decisions Made
- Plain 1x1 pivots run in block kernels; `front_kernel.rs` is a second pulp user
  (dev/decisions.md).

## Abandoned Approaches
- AVX-512 kernels: 4%, Rust 1.89, and a pulp panic (dev/tried-and-rejected.md).

## Next Session Should
```

## Git Status
```
0a8685d perf(dense): run sqd_mode in blocks (#271)
7df9a87 perf(dense): eliminate runs of plain 1x1 pivots in block kernels (#271)
0f1fdea perf(numeric): cheaper extend-add and matrix norm (#271)
9f9b649 test(dense): condensed AC-OPF benchmark and front parity tests (#271)
c03ec8e Merge pull request #270 from jkitchin/claude/adoring-fermat-ryutj6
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
test scaling::infnorm::tests::compute_infnorm_on_worker_matches_serial_issue_237 ... ok
test symbolic::tests::issue_3_auto_on_kkt_routes_via_pick_default_method ... ok
test numeric::solver::tests::solver_with_one_thread_runs_the_sequential_driver ... ok

test result: ok. 527 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out; finished in 5.64s

```

## Benchmark
```
(skipped: pass --with-bench to re-run; sourced from dev/sessions/2026-12-25-01.md)

Condensed matrix, one thread, ms per refactor. The VM's speed drifts by up to
1.7x; compare minima.

|                | median of runs | min |
|----------------|----------------|-----|
| before         | 538-827        | 521 |
| after          | 322-442        | 317 |
| `sqd` before   | 500-645        | 470 |
| `sqd` after    | 280-638        | 275 |
| CHOLMOD 5.2.0  | 362-488        | 360 |

The gap to CHOLMOD was 1.2-1.5x on this machine before the change, not the 2x of
the issue.

cargo run --bin bench --release: 2 matrices only (the corpus is not in this
container). Inertia 2/2, residual 2/2, worst sparse residual 1.26e-16. No
oracle timings, so no comparison with earlier sessions.

```

## Recent Decisions
- Extends the 2026-11-24 entry on #249.

## 2026-12-24: `peak_bytes` also covers repeat calls (#268 review)

- Adds `repeat_peak_bytes` to the maximum. Supersedes the "refactorization can
  exceed `peak_bytes`" limit in the previous entry.
- A repeat call reuses the previous factor's buffers node by node (#153), so the
  stored factor is live throughout. Its peak is either the numeric walk over the
  full factor, or the second call's triplet permute: the first call does not
  build the permute cache (N7), so the second one permutes from scratch.
- Consequence, accepted by the maintainer: `max_factor_bytes` is stricter for
  callers that factor once.
- Remaining limits: delayed pivots (a KKT with about 1,000 delays ran 9% over),
  the MC64 retry on singular input (two factors live), and a pattern change,
  which keeps the old pattern's workspace buffers.

## 2026-12-25: plain 1x1 pivots run in block kernels (#271)

- `src/dense/front_kernel.rs` eliminates a run of 1x1 pivots that need no swap,
  rejection or perturbation in one call, and updates the rest of the front in
  8x4 tiles. All other pivots keep their old code. Per element the operations and
  their order are unchanged, so results are bit-identical; the scalar kernel
  `factor_frontal` uses none of it and stays the oracle.
- The kernels read and write whole vectors that can cross the diagonal, so the
  strict upper triangle of a front is overwritten. It was already undefined.
- pulp is now used in two files of `src/dense`, `schur_kernel.rs` and
  `front_kernel.rs`. Extends the interface boundary of 2026-04-14: callers still
  see no pulp type.
- `sqd_mode` uses the same kernels in blocks. Its contract checks and the column
  and pivot it reports are unchanged.

## Recent Tried-and-Rejected
  remaining column with max > ztol) with partial pivoting by rows.
  QPLIB_1157 (kernel 611, dense from step ~420) fill 40,224 -> 52,630
  (+31%) switching at density 0.3, 44,702 (+11%) at 0.5, 41,722 (+3.7%)
  at 0.7; in-place time 4.45 -> 3.19-3.79 ms. Every solve walks the
  fill, so +11% to +31% was not acceptable. Replaced by taking the
  remaining column with the fewest live entries (counts kept in the
  update pass): 41,725 (+3.7%) at 0.5 with the same time gain.

## 2026-12-25: AVX-512 kernels behind a cargo feature (issue #271)

- Prototype: feature `avx512 = ["pulp/x86-v4"]`, dispatching the Schur and front
  kernels to pulp's V4. All 555 digests unchanged. Condensed 78484-bus refactor,
  three interleaved pairs, median 468/450/403 ms -> 384/541/378, best run 387 ->
  371 ms (4%). Dense phase 242 -> 223 ms in the quietest pair.
- Not kept: arithmetic is under a fifth of a refactorization now, so 4% was all
  it gave, for a public feature that needs Rust 1.89 (MSRV is 1.85) and its own
  CI job. The tile stayed 8x4, one 512-bit register per column; a larger tile was
  not tried.
- pulp 0.22.2 panics in `V4::mask_between_m64s(8, 8)` ("index out of bounds: the
  len is 544 but the index is 544"). Do not ask it for an empty mask.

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
src/dense/front_kernel.rs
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
tests/issue271_front_fast_paths.rs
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

(truncated from 369 lines to 350 line budget)
