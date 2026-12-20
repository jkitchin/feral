//! Issue #262, final layer: a factorization or a solve whose own
//! arithmetic overflows must fail loudly, never report `Success` or
//! `Ok` with non-finite or garbage values.
//!
//! The earlier layers refuse non-finite *input* (the matrix in
//! `factor()`, the scaled matrix `D·A·D` in `compute_scaling_with_cache`).
//! Here every input is finite and only the elimination or the solve
//! overflows.
//!
//! Oracles are hand calculations, stated with each matrix.

use feral::scaling::ScalingStrategy;
use feral::{CscMatrix, FactorStatus, FeralError, Inertia, RefineOptions, Solver};

const STRATEGIES: [ScalingStrategy; 4] = [
    ScalingStrategy::Identity,
    ScalingStrategy::Auto,
    ScalingStrategy::InfNorm,
    ScalingStrategy::Mc64Symmetric,
];

fn expect_overflow(status: FactorStatus, label: &str) {
    match status {
        FactorStatus::FatalError(FeralError::NumericalOverflow(msg)) => {
            assert!(msg.contains("non-finite"), "{label}: message {msg:?}");
        }
        other => panic!("{label}: expected NumericalOverflow, got {other:?}"),
    }
}

/// `s · M`, M = [[1, 0, 1], [0, 1, 1], [1, 1, -1]] (lower triangle).
/// Hand oracle: M's leading 2x2 block is I and its Schur complement is
/// -1 - 1 - 1 = -3, so inertia (2, 1, 0). With x = [1/4; 3],
/// M x = [1/2, 1/2, 1/4]. Eliminating rows 0 and 1 first adds
/// -s to the (2, 2) entry twice: with s = 1e308 and no scaling the
/// third pivot is -3e308, which overflows.
fn three_by_three(s: f64) -> CscMatrix {
    CscMatrix::from_triplets(3, &[0, 2, 1, 2, 2], &[0, 0, 1, 1, 2], &[s, s, s, s, -s])
        .expect("valid CSC")
}

#[test]
fn unscaled_elimination_overflow_is_refused() {
    let mut solver = Solver::new().with_scaling(ScalingStrategy::Identity);
    expect_overflow(solver.factor(&three_by_three(1e308), None), "3x3 identity");
    assert!(
        solver.inertia().is_none(),
        "no inertia from a refused factor"
    );
    assert!(
        matches!(solver.solve(&[1.0, 1.0, 1.0]), Err(FeralError::NoFactor)),
        "a refused factor must not be solvable"
    );
}

/// A refused factor must also not leave an older, valid factor behind
/// for `solve()` to use against the new matrix.
#[test]
fn refused_factor_does_not_keep_the_previous_one() {
    let mut solver = Solver::new().with_scaling(ScalingStrategy::Identity);
    assert!(matches!(
        solver.factor(&three_by_three(1.0), None),
        FactorStatus::Success
    ));
    expect_overflow(solver.factor(&three_by_three(1e308), None), "second call");
    assert!(matches!(
        solver.solve(&[1.0, 1.0, 1.0]),
        Err(FeralError::NoFactor)
    ));
}

/// The rescaling strategies keep the arithmetic in range and must
/// return the hand-computed inertia and solution.
#[test]
fn rescaling_strategies_factor_the_same_matrix_correctly() {
    let s = 1e308;
    for strategy in STRATEGIES.iter().skip(1) {
        let mut solver = Solver::new().with_scaling(strategy.clone());
        let status = solver.factor(&three_by_three(s), None);
        assert!(
            matches!(status, FactorStatus::Success),
            "{strategy:?}: {status:?}"
        );
        assert_eq!(
            solver.inertia(),
            Some(&Inertia::new(2, 1, 0)),
            "{strategy:?}"
        );
        let x = solver.solve(&[0.5 * s, 0.5 * s, 0.25 * s]).expect("solve");
        for v in &x {
            assert!((v - 0.25).abs() <= 1e-14, "{strategy:?}: x = {x:?}");
        }
    }
}

/// Star: leaves 0..k with diagonal s, each linked to hub k by s; hub
/// diagonal -s. Hand oracle: each leaf block is s·1 > 0 and the hub's
/// Schur complement is s·(-1 - k) < 0, so inertia (k, 1, 0). With
/// x = [1/4; k + 1]: leaf rows give s/2, the hub row s(k - 1)/4.
/// Unscaled, the hub sums k contributions of -s: with s = 1e306 and
/// k = 200 that is -2.01e308, which overflows during assembly.
fn star(k: usize, s: f64) -> CscMatrix {
    let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
    for i in 0..k {
        r.extend([i, k]);
        c.extend([i, i]);
        v.extend([s, s]);
    }
    r.push(k);
    c.push(k);
    v.push(-s);
    CscMatrix::from_triplets(k + 1, &r, &c, &v).expect("valid CSC")
}

#[test]
fn multifrontal_assembly_overflow_is_refused_serial_and_parallel() {
    for parallel in [false, true] {
        let mut solver = Solver::new()
            .with_scaling(ScalingStrategy::Identity)
            .with_parallel(parallel);
        expect_overflow(
            solver.factor(&star(200, 1e306), None),
            &format!("star parallel={parallel}"),
        );
    }
}

#[test]
fn star_is_correct_under_rescaling_serial_and_parallel() {
    let (k, s) = (200, 1e306);
    let mut rhs = vec![0.5 * s; k + 1];
    rhs[k] = s * ((k as f64 - 1.0) / 4.0);
    for parallel in [false, true] {
        for strategy in STRATEGIES.iter().skip(1) {
            let mut solver = Solver::new()
                .with_scaling(strategy.clone())
                .with_parallel(parallel);
            let status = solver.factor(&star(k, s), None);
            assert!(
                matches!(status, FactorStatus::Success),
                "{strategy:?} parallel={parallel}: {status:?}"
            );
            assert_eq!(solver.inertia(), Some(&Inertia::new(k, 1, 0)));
            let x = solver.solve(&rhs).expect("solve");
            for v in &x {
                assert!(
                    (v - 0.25).abs() <= 1e-12,
                    "{strategy:?} parallel={parallel}: {v}"
                );
            }
        }
    }
}

/// Dense random symmetric matrix with entries uniform in ±1.7e308:
/// the first Schur update overflows. Before this fix sizes up to 200
/// returned `Success` with non-finite factors and an inertia of
/// (1, n-1, 0); n = 600 took a different kernel path that reported the
/// same overflow as `InvalidInput`.
fn dense_huge(n: usize) -> CscMatrix {
    let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
    let mut seed = 12345u64;
    for j in 0..n {
        for i in j..n {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            r.push(i);
            c.push(j);
            v.push(1.7e308 * (2.0 * u - 1.0));
        }
    }
    CscMatrix::from_triplets(n, &r, &c, &v).expect("valid CSC")
}

#[test]
fn dense_overflow_is_refused_at_every_size() {
    for n in [10, 50, 200, 600] {
        let mut solver = Solver::new().with_scaling(ScalingStrategy::Identity);
        expect_overflow(solver.factor(&dense_huge(n), None), &format!("dense n={n}"));
    }
}

/// diag(1, 1e-10) with b = [1, 1e300]: the exact x2 = 1e310 is not a
/// double, under any scaling. Every solve entry point must refuse.
#[test]
fn solve_that_overflows_is_refused_on_every_entry_point() {
    let a = CscMatrix::from_triplets(2, &[0, 1], &[0, 1], &[1.0, 1e-10]).expect("valid CSC");
    let b = [1.0, 1e300];
    for strategy in STRATEGIES {
        let mut solver = Solver::new().with_scaling(strategy.clone());
        assert!(matches!(solver.factor(&a, None), FactorStatus::Success));
        let mut out = [0.0; 2];
        let mut out2 = [0.0; 4];
        let b2 = [b[0], b[1], b[0], b[1]];
        let results: Vec<(&str, Result<(), FeralError>)> = vec![
            ("solve", solver.solve(&b).map(|_| ())),
            ("solve_into", solver.solve_into(&b, &mut out)),
            ("solve_refined", solver.solve_refined(&a, &b).map(|_| ())),
            (
                "solve_refined_into",
                solver.solve_refined_into(&a, &b, &mut out, RefineOptions::default()),
            ),
            ("solve_many", solver.solve_many(&b2, 2).map(|_| ())),
            ("solve_many_into", solver.solve_many_into(&b2, 2, &mut out2)),
            (
                "solve_many_refined",
                solver.solve_many_refined(&a, &b2, 2).map(|_| ()),
            ),
        ];
        for (name, r) in results {
            assert!(
                matches!(r, Err(FeralError::NumericalOverflow(_))),
                "{strategy:?} {name}: {r:?}"
            );
        }
    }
}

/// A finite factor with a non-finite right-hand side is bad input.
#[test]
fn non_finite_rhs_is_refused() {
    let a = CscMatrix::from_triplets(2, &[0, 1], &[0, 1], &[2.0, 4.0]).expect("valid CSC");
    let mut solver = Solver::new();
    assert!(matches!(solver.factor(&a, None), FactorStatus::Success));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let r = solver.solve(&[1.0, bad]);
        assert!(
            matches!(r, Err(FeralError::InvalidInput(_))),
            "{bad}: {r:?}"
        );
        let r = solver.solve_refined(&a, &[bad, 1.0]);
        assert!(
            matches!(r, Err(FeralError::InvalidInput(_))),
            "{bad}: {r:?}"
        );
    }
    // Hand oracle: x = [1/2, 1/4].
    assert_eq!(solver.solve(&[1.0, 1.0]).expect("solve"), vec![0.5, 0.25]);
}
