//! Issue #262 follow-up: the overflow checks must not turn a solvable
//! system into an error.
//!
//! Refinement forms `A·x`, whose partial sums can overflow although `A`,
//! `b` and `x` are all finite. That is refinement's own arithmetic, not a
//! bad right-hand side: the best iterate so far is the answer.
//!
//! Oracles are hand calculations, stated with each case.

use feral::numeric::solve::{
    solve_sparse_many_refined, solve_sparse_refined, solve_sparse_refined_cb,
    solve_sparse_refined_with_diagnostics,
};
use feral::scaling::ScalingStrategy;
use feral::{
    BunchKaufmanParams, CscMatrix, DenseLu, FactorStatus, GeneralMatrix, LuParams, LuPivoting,
    LuScaling, Solver, SparseColMatrix, SparseLu, SparseLuSymbolic, SymmetricMatrix,
};

const S: f64 = 1e308;

/// s · [[1,1,-1],[1,-1,1],[-1,1,1]] with b = s · [1,1,1]. Every row sums to
/// s, so x = [1,1,1]; the running sum s + s of row 0 overflows.
const ROWS: [[f64; 3]; 3] = [[1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]];

fn assert_ones(what: &str, x: &[f64]) {
    assert!(
        x.iter().all(|v| (v - 1.0).abs() <= 1e-14),
        "{what}: expected ones, got {x:?}"
    );
}

fn lower_triplets() -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
    for (i, row) in ROWS.iter().enumerate() {
        for (j, &t) in row.iter().enumerate().take(i + 1) {
            r.push(i);
            c.push(j);
            v.push(t * S);
        }
    }
    (r, c, v)
}

fn basis_columns() -> Vec<Vec<f64>> {
    (0..3)
        .map(|j| (0..3).map(|i| ROWS[i][j] * S).collect())
        .collect()
}

#[test]
fn dense_refinement_survives_an_overflowing_residual() {
    let (r, c, v) = lower_triplets();
    let t: Vec<_> = (0..v.len()).map(|k| (r[k], c[k], v[k])).collect();
    let m = SymmetricMatrix::from_lower_triangle(3, &t);
    let (f, _) = feral::factor(&m, &BunchKaufmanParams::default()).expect("factor");
    let x = feral::solve_refined(&m, &f, &[S; 3]).expect("solve_refined");
    assert_ones("dense", &x);
}

#[test]
fn sparse_refinement_survives_an_overflowing_residual() {
    let (r, c, v) = lower_triplets();
    let a = CscMatrix::from_triplets(3, &r, &c, &v).expect("matrix");
    for scaling in [ScalingStrategy::Auto, ScalingStrategy::InfNorm] {
        let mut s = Solver::new().with_scaling(scaling.clone());
        assert!(matches!(s.factor(&a, None), FactorStatus::Success));
        let x = s.solve_refined(&a, &[S; 3]).expect("solve_refined");
        assert_ones("Solver::solve_refined", &x);
        let f = s.factors().expect("factors");
        assert_ones(
            "solve_sparse_refined",
            &solve_sparse_refined(&a, f, &[S; 3]).expect("refined"),
        );
        assert_ones(
            "solve_sparse_refined_cb",
            &solve_sparse_refined_cb(&a, f, &[S; 3], false).expect("cb"),
        );
        let (x, _) = solve_sparse_refined_with_diagnostics(&a, f, &[S; 3]).expect("diagnostics");
        assert_ones("with_diagnostics", &x);

        // Columns alternate b and b/4 (x = 1 and 1/4): one that overflows
        // must not spoil its neighbours, per column or in the panel.
        for nrhs in [1usize, 2, 16] {
            let w = |k: usize| if k % 2 == 0 { 1.0 } else { 0.25 };
            let b: Vec<f64> = (0..3 * nrhs).map(|i| S * w(i / 3)).collect();
            for (what, x) in [
                ("Solver", s.solve_many_refined(&a, &b, nrhs)),
                ("batched", solve_sparse_many_refined(&a, f, &b, nrhs)),
            ] {
                let x = x.unwrap_or_else(|e| panic!("{what} nrhs {nrhs}: {e:?}"));
                let y: Vec<f64> = (0..3 * nrhs).map(|i| x[i] / w(i / 3)).collect();
                assert_ones(what, &y);
            }
        }
    }
}

#[test]
fn lu_refinement_survives_an_overflowing_residual() {
    let cols = basis_columns();
    let a = SparseColMatrix::from_dense_columns(3, &cols).expect("matrix");
    let flat: Vec<f64> = cols.concat();
    let g = GeneralMatrix { m: 3, data: flat };
    for pivoting in [
        LuPivoting::GilbertPeierls,
        LuPivoting::Markowitz,
        LuPivoting::MarkowitzSuhl,
    ] {
        let p = LuParams {
            scaling: LuScaling::InfNorm,
            pivoting,
            refine_steps: 3,
            ..LuParams::default()
        };
        let sym = SparseLuSymbolic::analyze(&a).expect("symbolic");
        let mut lu = SparseLu::factor(&a, &sym, p.clone()).expect("sparse");
        let mut x = vec![S; 3];
        lu.ftran_refined(&a, &mut x).expect("sparse ftran_refined");
        assert_ones("sparse ftran", &x);
        // The basis is symmetric, so btran has the same answer.
        let mut x = vec![S; 3];
        lu.btran_refined(&a, &mut x).expect("sparse btran_refined");
        assert_ones("sparse btran", &x);

        let mut lu = DenseLu::factor(&cols, 3, p).expect("dense");
        let mut x = vec![S; 3];
        lu.ftran_refined(&g, &mut x).expect("dense ftran_refined");
        assert_ones("dense ftran", &x);
        let mut x = vec![S; 3];
        lu.btran_refined(&g, &mut x).expect("dense btran_refined");
        assert_ones("dense btran", &x);
    }
}

/// diag(1e-309, 1): representable and solvable (b = diag gives x = ones),
/// but ||A^-1||_1 = 1e309 is not a double. The estimate is `inf`, which is
/// the truth to within the format, and must not fail the solve it annotates.
#[test]
fn condition_estimate_beyond_the_double_range_is_infinite() {
    let a = CscMatrix::from_triplets(2, &[0, 1], &[0, 1], &[1e-309, 1.0]).expect("matrix");
    let mut s = Solver::new().with_scaling(ScalingStrategy::Identity);
    let st = s.factor(&a, None);
    assert!(matches!(st, FactorStatus::Success), "{st:?}");
    let f = s.factors().expect("factors");
    let k = s.estimate_condition_1norm(&a).expect("estimate");
    assert_eq!(k, f64::INFINITY);
    let (x, _) = solve_sparse_refined_with_diagnostics(&a, f, &[1e-309, 1.0]).expect("solve");
    assert_ones("with_diagnostics", &x);

    // The LU estimators: B = [[t, 1], [0, t]] with t = 1e-200 is its own U,
    // and B^-1 has the entry -1/t^2 = -1e400. `zero_pivot_tol` is relative
    // to max|B| = 1, so it must be off for a 1e-200 pivot.
    let cols = vec![vec![1e-200, 0.0], vec![1.0, 1e-200]];
    let p = LuParams {
        scaling: LuScaling::None,
        zero_pivot_tol: 0.0,
        ..LuParams::default()
    };
    let mut lu = SparseLu::factor_dense_columns(2, &cols, p.clone()).expect("sparse LU");
    let b = SparseColMatrix::from_dense_columns(2, &cols).expect("basis");
    let k = lu.condition_estimate_1(&b).expect("sparse LU estimate");
    assert_eq!(k, f64::INFINITY);
    let mut lu = DenseLu::factor(&cols, 2, p).expect("dense LU");
    let g = GeneralMatrix::from_columns(2, &cols).expect("basis");
    let k = lu.condition_estimate_1(&g).expect("dense LU estimate");
    assert_eq!(k, f64::INFINITY);
}
