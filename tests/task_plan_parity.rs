//! Byte-parity of the issue-#148 task-coarsened parallel driver.
//!
//! The coarsened driver spawns one rayon task per *subtree* (TaskPlan)
//! instead of one per supernode, inlines lone-child chains, and falls
//! back to the sequential driver when the task graph has fewer than two
//! seeds. All of that is scheduling-only; this test pins it by forcing
//! a tiny cutoff (`FERAL_PAR_TASK_MIN_FLOPS=1`, maximal task graph) and
//! a huge cutoff (single task per root / serial fallback), and asserting
//! the parallel factors are byte-identical to the sequential driver's
//! in every configuration.
//!
//! Lives in its own integration-test binary because it sets
//! process-global env vars: the single #[test] cannot race others in
//! the same process.

use feral::numeric::factorize::{
    factorize_multifrontal_parallel, factorize_multifrontal_supernodal, AtomicLockStats,
    NumericParams,
};
use feral::sparse::csc::CscMatrix;
use feral::symbolic::{symbolic_factorize, SupernodeParams};
use std::sync::Arc;

/// Small 2D grid Laplacian (branchy elimination tree → several seeds)
/// plus a block-tridiagonal chain welded on (chain → lone-child tasks).
fn build_matrix() -> CscMatrix {
    let g = 24usize; // 576-node grid
    let chain = 120usize; // chain tail
    let n = g * g + chain;
    let mut rows: Vec<usize> = Vec::new();
    let mut cols: Vec<usize> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    for y in 0..g {
        for x in 0..g {
            let i = y * g + x;
            rows.push(i);
            cols.push(i);
            vals.push(4.0 + 0.01 * (i % 7) as f64);
            if x + 1 < g {
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
            if y + 1 < g {
                rows.push(i + g);
                cols.push(i);
                vals.push(-1.0);
            }
        }
    }
    let base = g * g;
    for k in 0..chain {
        let i = base + k;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        rows.push(i);
        cols.push(i);
        vals.push(sign * (3.0 + 0.02 * (k % 5) as f64));
        if k > 0 {
            rows.push(i);
            cols.push(i - 1);
            vals.push(0.7);
        }
    }
    // Weld chain start to grid corner so it is one tree.
    rows.push(base);
    cols.push(g * g - 1);
    vals.push(0.3);
    CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("csc build")
}

type FactorBits = (Vec<u64>, (usize, usize, usize));

fn factor_bits(matrix: &CscMatrix, parallel: bool) -> FactorBits {
    factor_bits_with(matrix, parallel, None)
}

fn factor_bits_with(
    matrix: &CscMatrix,
    parallel: bool,
    telemetry: Option<Arc<AtomicLockStats>>,
) -> FactorBits {
    let symbolic = symbolic_factorize(matrix, &SupernodeParams::default()).expect("symbolic");
    let mut params = NumericParams {
        parallel_telemetry: telemetry,
        ..NumericParams::default()
    };
    if parallel {
        // Force the parallel tree driver past the PAR_MIN_FLOPS gate so
        // this test exercises the task machinery, not the dispatcher's
        // sequential fallthrough (N_PAR_MIN still applies and passes:
        // the fixture has well over 32 supernodes).
        params.min_parallel_flops = Some(0);
    }
    let (factors, inertia) = if parallel {
        factorize_multifrontal_parallel(matrix, &symbolic, &params).expect("parallel factor")
    } else {
        factorize_multifrontal_supernodal(matrix, &symbolic, &params).expect("serial factor")
    };
    let mut bits: Vec<u64> = Vec::new();
    for nf in &factors.node_factors {
        bits.extend(nf.frontal_factors.l.iter().map(|v| v.to_bits()));
        bits.extend(nf.frontal_factors.d_diag.iter().map(|v| v.to_bits()));
        bits.extend(nf.frontal_factors.d_subdiag.iter().map(|v| v.to_bits()));
    }
    (bits, (inertia.positive, inertia.negative, inertia.zero))
}

#[test]
fn task_coarsened_parallel_is_byte_identical_to_serial() {
    let matrix = build_matrix();
    let reference = factor_bits(&matrix, false);

    // Maximal task graph: every branching point becomes a boundary.
    // SAFETY (every set_var/remove_var in this test): `set_var` races
    // with concurrent environment reads. This binary holds a single
    // #[test] (module docs), so no other test thread exists, and the
    // environment changes only between factorizations, while rayon's
    // workers are idle; the knob is read on this thread at the next call.
    unsafe { std::env::set_var("FERAL_PAR_TASK_MIN_FLOPS", "1") };
    let fine = factor_bits(&matrix, true);
    assert_eq!(
        fine, reference,
        "fine-grained task plan diverged from the sequential driver"
    );

    // Default cutoff.
    // SAFETY: see the comment on the first set_var above.
    unsafe { std::env::remove_var("FERAL_PAR_TASK_MIN_FLOPS") };
    let default_plan = factor_bits(&matrix, true);
    assert_eq!(
        default_plan, reference,
        "default task plan diverged from the sequential driver"
    );

    // Huge cutoff: single task / serial fallback path.
    // SAFETY: see the comment on the first set_var above.
    unsafe { std::env::set_var("FERAL_PAR_TASK_MIN_FLOPS", "18446744073709551615") };
    let coarse = factor_bits(&matrix, true);
    // SAFETY: see the comment on the first set_var above.
    unsafe { std::env::remove_var("FERAL_PAR_TASK_MIN_FLOPS") };
    assert_eq!(
        coarse, reference,
        "serial-fallback path diverged from the sequential driver"
    );

    // `FERAL_PAR_MIN_SEEDS` sweep (issue #148 calibration knob): the
    // threshold decides how much initial parallelism is required before
    // the task graph is used at all. 0/1 force the task graph on; a huge
    // value forces the sequential delegation. Every setting must produce
    // identical factors — the knob is scheduling-only, so it can be
    // calibrated for speed on real hardware with no numerical risk.
    for seeds in ["0", "1", "2", "4", "64", "18446744073709551615"] {
        // SAFETY: see the comment on the first set_var above.
        unsafe { std::env::set_var("FERAL_PAR_MIN_SEEDS", seeds) };
        let swept = factor_bits(&matrix, true);
        // SAFETY: see the comment on the first set_var above.
        unsafe { std::env::remove_var("FERAL_PAR_MIN_SEEDS") };
        assert_eq!(
            swept, reference,
            "FERAL_PAR_MIN_SEEDS={seeds} diverged from the sequential driver"
        );
    }

    // A contribution block reaches its parent one of two ways: through a
    // shared slot when the child is its own task, or inside the task's
    // workspace when it is not. A mid-size cutoff gives a plan with both,
    // and the task count checks that: more than one task, fewer tasks
    // than supernodes. Run it at several worker counts, because one
    // worker never exercises the hand-off between threads.
    let n_snodes = symbolic_factorize(&matrix, &SupernodeParams::default())
        .expect("symbolic")
        .supernodes
        .len();
    for cutoff in ["2000", "20000"] {
        // SAFETY: see the comment on the first set_var above. Each pool
        // below is created after the write and dropped before the next.
        unsafe { std::env::set_var("FERAL_PAR_TASK_MIN_FLOPS", cutoff) };
        for threads in [1usize, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let stats = Arc::new(AtomicLockStats::default());
            let mixed = pool.install(|| factor_bits_with(&matrix, true, Some(stats.clone())));
            let n_tasks = stats.snapshot().n_tasks as usize;
            assert!(
                n_tasks > 1 && n_tasks < n_snodes,
                "cutoff {cutoff}: {n_tasks} tasks for {n_snodes} supernodes does not mix \
                 inline and task children"
            );
            assert_eq!(
                mixed, reference,
                "cutoff {cutoff} at {threads} threads diverged from the sequential driver"
            );
        }
    }
    // SAFETY: see the comment on the first set_var above.
    unsafe { std::env::remove_var("FERAL_PAR_TASK_MIN_FLOPS") };
}
