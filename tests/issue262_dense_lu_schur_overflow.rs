//! Issue #262: the overflow checks on the public entry points outside
//! `Solver`: the dense symmetric API, the unsymmetric LU engine
//! (`DenseLu`, `SparseLu`) and `factorize_multifrontal_with_schur`.
//! Each was probed before the change and returned `Ok` with `inf` or
//! `NaN` (or a misleading `SingularBasis`) on these inputs.
//!
//! Oracles are hand calculations, stated with each case.

use feral::numeric::factorize::{factorize_multifrontal_with_schur, NumericParams};
use feral::scaling::ScalingStrategy;
use feral::symbolic::{symbolic_factorize_with_schur, SupernodeParams};
use feral::{
    BunchKaufmanParams, CscMatrix, DenseLu, FeralError, LuParams, LuPivoting, LuScaling,
    SparseColMatrix, SparseLu, SparseLuSymbolic, SymmetricMatrix,
};

fn is_overflow<T: std::fmt::Debug>(r: &Result<T, FeralError>) -> bool {
    matches!(r, Err(FeralError::NumericalOverflow(_)))
}
fn is_invalid<T: std::fmt::Debug>(r: &Result<T, FeralError>) -> bool {
    matches!(r, Err(FeralError::InvalidInput(_)))
}

// ---- dense symmetric API ----

/// diag(1, 1e-10), b = [1, 1e300]: exact x2 = 1e310 is not a double.
/// Before: `Ok([1.0, inf])`.
#[test]
fn dense_solve_overflow_and_bad_rhs_are_refused() {
    let m = SymmetricMatrix::from_lower_triangle(2, &[(0, 0, 1.0), (1, 1, 1e-10)]);
    let (f, _) = feral::factor(&m, &BunchKaufmanParams::default()).expect("factor");
    let r = feral::solve(&f, &[1.0, 1e300]);
    assert!(is_overflow(&r), "{r:?}");
    let r = feral::solve_refined(&m, &f, &[1.0, 1e300]);
    assert!(is_overflow(&r), "{r:?}");
    for bad in [f64::NAN, f64::INFINITY] {
        let r = feral::solve(&f, &[1.0, bad]);
        assert!(is_invalid(&r), "{bad}: {r:?}");
        let r = feral::solve_refined(&m, &f, &[bad, 1.0]);
        assert!(is_invalid(&r), "{bad}: {r:?}");
    }
    // Hand oracle: x = [2, 1e10] is representable and still returned.
    let x = feral::solve(&f, &[2.0, 1.0]).expect("solve");
    assert!(
        (x[0] - 2.0).abs() <= 1e-15 && (x[1] / 1e10 - 1.0).abs() <= 1e-15,
        "{x:?}"
    );
}

/// The dense factor equilibrates, so the 3x3 example from the sparse
/// tests (s · [[1,0,1],[0,1,1],[1,1,-1]], s = 1e308) factors correctly:
/// inertia (2, 1, 0) and x = [1/4; 3] for b = s · [1/2, 1/2, 1/4].
#[test]
fn dense_factor_of_huge_entries_is_correct() {
    let s = 1e308;
    let m = SymmetricMatrix::from_lower_triangle(
        3,
        &[(0, 0, s), (2, 0, s), (1, 1, s), (2, 1, s), (2, 2, -s)],
    );
    for (f, i) in [
        feral::factor(&m, &BunchKaufmanParams::default()).expect("factor"),
        feral::factor_single_front(&m, &BunchKaufmanParams::default()).expect("single front"),
    ] {
        assert_eq!(i, feral::Inertia::new(2, 1, 0));
        let x = feral::solve(&f, &[0.5 * s, 0.5 * s, 0.25 * s]).expect("solve");
        for v in &x {
            assert!((v - 0.25).abs() <= 1e-14, "{x:?}");
        }
    }
}

// ---- unsymmetric LU ----

/// Basis columns [s, s] and [s, -s], s = 1e308: unscaled elimination
/// gives U22 = -s - s, which overflows. Hand oracle with scaling:
/// B x = [s, 0] has x = [1/2, 1/2].
fn huge_basis() -> Vec<Vec<f64>> {
    let s = 1e308;
    vec![vec![s, s], vec![s, -s]]
}

fn lu_params(scaling: LuScaling, pivoting: LuPivoting) -> LuParams {
    LuParams {
        scaling,
        pivoting,
        ..LuParams::default()
    }
}

#[test]
fn lu_factor_overflow_is_refused_on_every_route() {
    let cols = huge_basis();
    let a = SparseColMatrix::from_dense_columns(2, &cols).expect("matrix");
    let sym = SparseLuSymbolic::analyze(&a).expect("symbolic");
    for pivoting in [LuPivoting::GilbertPeierls, LuPivoting::Markowitz] {
        let p = lu_params(LuScaling::None, pivoting);
        let r = DenseLu::factor(&cols, 2, p.clone());
        assert!(is_overflow(&r), "dense {pivoting:?}: {:?}", r.err());
        let r = SparseLu::factor(&a, &sym, p.clone());
        assert!(is_overflow(&r), "sparse {pivoting:?}: {:?}", r.err());
        let r = SparseLu::factor_dense_columns(2, &cols, p);
        assert!(
            is_overflow(&r),
            "sparse dense-cols {pivoting:?}: {:?}",
            r.err()
        );
    }
    let r = SparseLu::factor_markowitz(&a, lu_params(LuScaling::None, LuPivoting::Markowitz));
    assert!(is_overflow(&r), "factor_markowitz: {:?}", r.err());
}

#[test]
fn lu_refactor_overflow_is_refused() {
    let ok = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let p = lu_params(LuScaling::None, LuPivoting::GilbertPeierls);
    let mut d = DenseLu::factor(&ok, 2, p.clone()).expect("dense");
    assert!(matches!(
        d.refactor(&huge_basis()),
        Err(FeralError::NumericalOverflow(_))
    ));
    let a_ok = SparseColMatrix::from_dense_columns(2, &ok).expect("matrix");
    let mut s =
        SparseLu::factor_markowitz(&a_ok, lu_params(LuScaling::None, LuPivoting::Markowitz))
            .expect("sparse");
    let a_bad = SparseColMatrix::from_dense_columns(2, &huge_basis()).expect("matrix");
    let r = s.refactor_markowitz(&a_bad, lu_params(LuScaling::None, LuPivoting::Markowitz));
    assert!(is_overflow(&r), "{r:?}");
}

#[test]
fn lu_with_scaling_solves_the_huge_basis_correctly() {
    let cols = huge_basis();
    let a = SparseColMatrix::from_dense_columns(2, &cols).expect("matrix");
    let sym = SparseLuSymbolic::analyze(&a).expect("symbolic");
    let p = lu_params(LuScaling::InfNorm, LuPivoting::GilbertPeierls);
    let mut d = DenseLu::factor(&cols, 2, p.clone()).expect("dense");
    let mut s = SparseLu::factor(&a, &sym, p).expect("sparse");
    for (name, x) in [
        ("dense", {
            let mut x = vec![1e308, 0.0];
            d.ftran(&mut x).expect("ftran");
            x
        }),
        ("sparse", {
            let mut x = vec![1e308, 0.0];
            s.ftran(&mut x).expect("ftran");
            x
        }),
    ] {
        for v in &x {
            assert!((v - 0.5).abs() <= 1e-15, "{name}: {x:?}");
        }
    }
}

/// diag(1, 1e-10): b = [1, 1e300] has exact x2 = 1e310 (ftran and btran
/// alike, B is symmetric). Before: `Ok` with `inf`, and dense ftran also
/// turned the exact x1 = 1 into NaN.
#[test]
fn lu_solves_refuse_overflow_and_bad_rhs() {
    let cols = vec![vec![1.0, 0.0], vec![0.0, 1e-10]];
    let a = SparseColMatrix::from_dense_columns(2, &cols).expect("matrix");
    let sym = SparseLuSymbolic::analyze(&a).expect("symbolic");
    let g = feral::GeneralMatrix::from_columns(2, &cols).expect("general");
    let mut d = DenseLu::factor(&cols, 2, LuParams::default()).expect("dense");
    let mut s = SparseLu::factor(&a, &sym, LuParams::default()).expect("sparse");
    for (rhs, overflow) in [
        ([1.0, 1e300], true),
        ([1.0, f64::NAN], false),
        ([f64::INFINITY, 1.0], false),
    ] {
        let check = |name: &str, r: Result<(), FeralError>| {
            let ok = if overflow {
                is_overflow(&r)
            } else {
                is_invalid(&r)
            };
            assert!(ok, "{name} {rhs:?}: {r:?}");
        };
        let mut x = rhs;
        check("dense ftran", d.ftran(&mut x));
        let mut x = rhs;
        check("dense btran", d.btran(&mut x));
        let mut x = rhs;
        check("dense ftran_refined", d.ftran_refined(&g, &mut x));
        let mut x = rhs;
        check("dense btran_refined", d.btran_refined(&g, &mut x));
        let mut x = rhs;
        check("sparse ftran", s.ftran(&mut x));
        let mut x = rhs;
        check("sparse btran", s.btran(&mut x));
        let mut x = rhs;
        check("sparse ftran_refined", s.ftran_refined(&a, &mut x));
        let mut x = rhs;
        check("sparse btran_refined", s.btran_refined(&a, &mut x));
        let sp: Vec<(usize, f64)> = rhs.iter().copied().enumerate().collect();
        let mut out = Vec::new();
        check("ftran_sparse", s.ftran_sparse(&sp, &mut out));
        let mut out = Vec::new();
        check("btran_sparse", s.btran_sparse(&sp, &mut out));
    }
    // Hand oracle: b = [3, 1] gives x = [3, 1e10].
    let mut x = [3.0, 1.0];
    s.ftran(&mut x).expect("ftran");
    assert!(x[0] == 3.0 && (x[1] / 1e10 - 1.0).abs() <= 1e-15, "{x:?}");
}

// ---- factorize_multifrontal_with_schur ----

/// Star: leaves 0..k (diagonal s, link s to hub k), hub diagonal -s,
/// hub kept as the Schur block. Hand oracle: the Schur complement is
/// s · (-1 - k); with k = 200, s = 1e306 and no scaling it overflows.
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

fn schur_factor(a: &CscMatrix, k: usize) -> Result<f64, FeralError> {
    let symbolic = symbolic_factorize_with_schur(a, &SupernodeParams::default(), &[k])?;
    let params = NumericParams {
        scaling: ScalingStrategy::Identity,
        ..NumericParams::default()
    };
    let (_, _, block) = factorize_multifrontal_with_schur(a, &symbolic, &params)?;
    Ok(block.data[0])
}

#[test]
fn schur_overflow_and_bad_input_are_refused() {
    let k = 200;
    let r = schur_factor(&star(k, 1e306), k);
    assert!(is_overflow(&r), "{r:?}");
    // Hand oracle at s = 1: Schur complement -1 - 200 = -201.
    let v = schur_factor(&star(k, 1.0), k).expect("finite star");
    assert!((v + 201.0).abs() <= 1e-12, "{v}");
    // A NaN entry, under Identity, bypassing Solver's own input check.
    let mut bad = star(k, 1.0);
    bad.values[0] = f64::NAN;
    let r = schur_factor(&bad, k);
    assert!(is_invalid(&r), "{r:?}");
}
