//! Issue #262: a reused MC64 scaling must not be accepted when it
//! overflows on a diagonal entry that was zero when the scaling was
//! computed.
//!
//! The pair of matrices shares one pattern; only the stored (2,2)
//! entry changes, from 0 to -1000. MC64 on the first matrix gives
//! row 2 a factor near 1e153, so the reused scaled diagonal is
//! -1000 · 1e306 = -inf.
//!
//! Oracle (hand calculation): A = [[1, 1e-153], [1e-153, -1000]],
//! b = [0, 1]. Eliminating x1 = -1e-153 · x2 gives
//! x2 = 1 / (-1000 - 1e-306) = -1e-3 in double precision and
//! x1 = 1e-156.

use feral::scaling::ScalingStrategy;
use feral::{CscMatrix, FactorStatus, Solver};

fn matrix(d: f64) -> CscMatrix {
    CscMatrix::from_triplets(2, &[0, 1, 1], &[0, 0, 1], &[1.0, 1e-153, d]).expect("valid CSC")
}

fn check_solution(x: &[f64], label: &str) {
    assert!(x.iter().all(|v| v.is_finite()), "{label}: x = {x:?}");
    assert!(
        (x[1] + 1e-3).abs() <= 1e-15,
        "{label}: x2 = {} (expected -1e-3)",
        x[1]
    );
    assert!(
        (x[0] - 1e-156).abs() <= 1e-168,
        "{label}: x1 = {} (expected 1e-156)",
        x[0]
    );
}

fn run(strategy: ScalingStrategy, reuse: bool) -> Solver {
    let mut s = Solver::new().with_scaling(strategy).with_mc64_cache(reuse);
    assert!(matches!(
        s.factor(&matrix(0.0), None),
        FactorStatus::Success
    ));
    assert!(matches!(
        s.factor(&matrix(-1000.0), None),
        FactorStatus::Success
    ));
    let x = s.solve(&[0.0, 1.0]).expect("solve");
    check_solution(&x, &format!("reuse={reuse}"));
    s
}

#[test]
fn mc64_reuse_rejects_scaling_that_overflows() {
    // Baseline without reuse: fresh MC64 on the second matrix.
    run(ScalingStrategy::Mc64Symmetric, false);
    // With reuse the cached scaling must be rejected, not applied.
    let s = run(ScalingStrategy::Mc64Symmetric, true);
    assert_eq!(
        s.mc64_cache_hit_count(),
        0,
        "the overflowing cached scaling must not be reused"
    );
}

/// The cache still hits when the new values fit: same pattern, the
/// (2,2) entry stays zero, so the scaled matrix is finite.
#[test]
fn mc64_reuse_still_hits_when_scaled_values_are_finite() {
    let mut s = Solver::new()
        .with_scaling(ScalingStrategy::Mc64Symmetric)
        .with_mc64_cache(true);
    assert!(matches!(
        s.factor(&matrix(0.0), None),
        FactorStatus::Success
    ));
    assert!(matches!(
        s.factor(&matrix(0.0), None),
        FactorStatus::Success
    ));
    assert_eq!(s.mc64_cache_hit_count(), 1, "identical matrix reuses");
}

/// `ScalingStrategy::Auto` pins its first choice and reaches the same
/// cache, so it must give the correct solution too.
#[test]
fn auto_strategy_solution_is_correct_with_reuse() {
    run(ScalingStrategy::Auto, true);
}
