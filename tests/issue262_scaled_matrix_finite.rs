//! Issue #262 follow-up: `factor()` must refuse a scaling vector, or a
//! scaled matrix `D·A·D`, that is not finite, instead of reporting
//! `Success` with a wrong solution. Found by probing the user-supplied
//! `ScalingStrategy::External` route after the MC64-cache fix.
//!
//! Oracle (hand calculation): A = diag(1, -1000), b = [0, 1] gives
//! x = [0, -1e-3]; under any valid scaling the solution is the same.

use feral::scaling::ScalingStrategy;
use feral::{CscMatrix, FactorStatus, FeralError, Solver};

fn diag() -> CscMatrix {
    CscMatrix::from_triplets(2, &[0, 1], &[0, 1], &[1.0, -1000.0]).expect("valid CSC")
}

fn expect_invalid(s: Vec<f64>, needle: &str) {
    let mut solver = Solver::new().with_scaling(ScalingStrategy::External(s.clone()));
    match solver.factor(&diag(), None) {
        FactorStatus::FatalError(FeralError::InvalidInput(msg)) => {
            assert!(msg.contains(needle), "scaling {s:?}: message {msg:?}");
        }
        other => panic!("scaling {s:?}: expected InvalidInput, got {other:?}"),
    }
}

/// 1e160² · 1000 overflows to inf: the scaled matrix is not finite.
#[test]
fn external_scaling_that_overflows_is_refused() {
    expect_invalid(vec![1.0, 1e160], "scaled matrix");
}

#[test]
fn external_scaling_with_nan_is_refused() {
    expect_invalid(vec![1.0, f64::NAN], "scaling factor");
}

#[test]
fn external_scaling_with_inf_is_refused() {
    expect_invalid(vec![f64::INFINITY, 1.0], "scaling factor");
}

/// A zero factor makes D singular, so D·A·D says nothing about A.
#[test]
fn external_scaling_with_zero_is_refused() {
    expect_invalid(vec![1.0, 0.0], "scaling factor");
}

/// A large but representable scaling is still accepted and gives the
/// hand-computed solution: 1e150² · 1000 = 1e303 is finite.
#[test]
fn large_finite_external_scaling_is_accepted() {
    let mut solver = Solver::new().with_scaling(ScalingStrategy::External(vec![1.0, 1e150]));
    assert!(matches!(
        solver.factor(&diag(), None),
        FactorStatus::Success
    ));
    let x = solver.solve(&[0.0, 1.0]).expect("solve");
    assert_eq!(x[0], 0.0);
    assert!((x[1] + 1e-3).abs() <= 1e-15, "x2 = {}", x[1]);
}
