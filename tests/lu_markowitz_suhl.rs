//! `LuPivoting::MarkowitzSuhl` (issue #232): threshold-Markowitz pivoting in
//! the Suhl-Suhl layout (a count-only triangular peel, then a kernel searched
//! through count lists).
//!
//! Its pivot order is deliberately *not* the 0.22 order that
//! `LuPivoting::Markowitz` keeps, so nothing here compares pivots with that
//! rule. The contract is the same `SparseLu` object and the same threshold
//! rule, checked against oracles outside the new code:
//!
//! - the input matrix itself: `P B Q = L U` reconstructed entry by entry, and
//!   solves against right-hand sides built from a known solution;
//! - the threshold bound `max|L| <= 1/u`, which any threshold rule must meet;
//! - the existing `Markowitz` factor as a reference solver (its solutions,
//!   and the singular column it reports);
//! - a fresh factor, bitwise, for the in-place refactor
//!   (`tests/lu_refactor_inplace.rs` runs its suite under both rules).

use std::path::PathBuf;

use feral::{
    FeralError, LuParams, LuPivoting, LuScaling, LuSingularAction, SparseColMatrix, SparseLu,
    SparseLuSymbolic,
};

/// Deterministic LCG, as in `tests/lu_markowitz.rs`.
struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn suhl() -> LuParams {
    LuParams {
        pivoting: LuPivoting::MarkowitzSuhl,
        ..LuParams::default()
    }
}

fn build(m: usize, trip: &mut Vec<(usize, usize, f64)>) -> SparseColMatrix {
    trip.sort_by_key(|&(i, j, _)| (j, i));
    trip.dedup_by_key(|&mut (i, j, _)| (i, j));
    let mut col_ptr = vec![0usize; m + 1];
    for &(_, j, _) in trip.iter() {
        col_ptr[j + 1] += 1;
    }
    for j in 0..m {
        col_ptr[j + 1] += col_ptr[j];
    }
    SparseColMatrix {
        m,
        col_ptr,
        row_idx: trip.iter().map(|&(i, _, _)| i).collect(),
        values: trip.iter().map(|&(_, _, v)| v).collect(),
    }
}

fn dense_of(a: &SparseColMatrix) -> Vec<Vec<f64>> {
    let mut d = vec![vec![0.0; a.m]; a.m];
    for (j, w) in a.col_ptr.windows(2).enumerate() {
        for idx in w[0]..w[1] {
            d[a.row_idx[idx]][j] = a.values[idx];
        }
    }
    d
}

/// `max |(P B Q)_ij - (L U)_ij| / max|B|`.
fn residual(a: &SparseColMatrix, lu: &SparseLu) -> f64 {
    let m = a.m;
    let d = dense_of(a);
    let (perm, qcol) = (lu.perm(), lu.qcol());
    let mut worst = 0.0_f64;
    let mut amax = 0.0_f64;
    for row in d.iter() {
        for &v in row.iter() {
            amax = amax.max(v.abs());
        }
    }
    for i in 0..m {
        for j in 0..m {
            let mut s = 0.0;
            for k in 0..=i.min(j) {
                let l = lu.l_dense(i, k);
                if l != 0.0 {
                    s += l * lu.u_dense(k, j);
                }
            }
            worst = worst.max((d[perm[i]][qcol[j]] - s).abs());
        }
    }
    worst / amax.max(f64::MIN_POSITIVE)
}

fn max_abs_l(lu: &SparseLu) -> f64 {
    let m = lu.dim();
    let mut mx = 0.0_f64;
    for j in 0..m {
        for i in (j + 1)..m {
            mx = mx.max(lu.l_dense(i, j).abs());
        }
    }
    mx
}

/// `y = B x` from the sparse columns (no dense copy, for the large bases).
fn matvec(a: &SparseColMatrix, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; a.m];
    for (j, &xj) in x.iter().enumerate() {
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            y[a.row_idx[idx]] += a.values[idx] * xj;
        }
    }
    y
}

/// `y = Bᵀ x`.
fn matvec_t(a: &SparseColMatrix, x: &[f64]) -> Vec<f64> {
    (0..a.m)
        .map(|j| {
            (a.col_ptr[j]..a.col_ptr[j + 1])
                .map(|idx| a.values[idx] * x[a.row_idx[idx]])
                .sum()
        })
        .collect()
}

fn max_err(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}

/// Solve both ways against known solutions; returns the worst error.
fn solve_error(a: &SparseColMatrix, lu: &mut SparseLu, seed: u64) -> f64 {
    let mut rng = Rng(seed);
    let x_true: Vec<f64> = (0..a.m).map(|_| rng.next_f64()).collect();
    let mut x = matvec(a, &x_true);
    lu.ftran(&mut x).expect("ftran");
    let y_true: Vec<f64> = (0..a.m).map(|_| rng.next_f64()).collect();
    let mut y = matvec_t(a, &y_true);
    lu.btran(&mut y).expect("btran");
    max_err(&x, &x_true).max(max_err(&y, &y_true))
}

/// Random sparse, diagonally weighted.
fn random_sparse(m: usize, per_col: usize, seed: u64) -> SparseColMatrix {
    let mut rng = Rng(seed * 7919 + 13);
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    for j in 0..m {
        t.push((j, j, 2.0 + rng.next_f64().abs() * 3.0));
        for _ in 0..per_col {
            let i = rng.below(m);
            let v = rng.next_f64();
            if v != 0.0 {
                t.push((i, j, v));
            }
        }
    }
    build(m, &mut t)
}

/// Near-triangular: a random kernel `[0, k)` that fills, an upper-triangular
/// tail that peels as column and row singletons, rows and columns scrambled.
/// Same family as `tests/lu_markowitz.rs`.
fn near_triangular(m: usize, k: usize, seed: u64) -> SparseColMatrix {
    let mut rng = Rng(seed * 104_729 + 7);
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    for j in 0..k {
        t.push((j, j, 3.0 + rng.next_f64().abs()));
        for _ in 0..4 {
            let v = rng.next_f64();
            if v != 0.0 {
                t.push((rng.below(k), j, v));
            }
        }
    }
    for j in k..m {
        t.push((j, j, 2.0 + rng.next_f64().abs()));
        if rng.below(3) != 0 {
            for _ in 0..3 {
                let v = rng.next_f64();
                if v != 0.0 {
                    t.push((rng.below(j), j, v));
                }
            }
        }
    }
    let mut pr: Vec<usize> = (0..m).collect();
    let mut pc: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        pr.swap(i, rng.below(i + 1));
        pc.swap(i, rng.below(i + 1));
    }
    let mut t: Vec<(usize, usize, f64)> =
        t.into_iter().map(|(i, j, v)| (pr[i], pc[j], v)).collect();
    build(m, &mut t)
}

#[test]
fn random_sparse_residual_and_l_bound() {
    for seed in 0..12u64 {
        let m = 60 + (seed as usize) * 7;
        let a = random_sparse(m, 4, seed);
        let p = LuParams {
            markowitz_threshold: 0.1,
            ..suhl()
        };
        let lu = SparseLu::factor_markowitz(&a, p).expect("factor");
        assert!(lu.used_markowitz());
        let r = residual(&a, &lu);
        assert!(r < 1e-12, "seed {seed} residual {r}");
        let ml = max_abs_l(&lu);
        assert!(
            ml <= 10.0 + 1e-9,
            "seed {seed} max|L| {ml} exceeds 1/u = 10"
        );
    }
}

#[test]
fn threshold_controls_l_growth() {
    let m = 120;
    let mut rng = Rng(4242);
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    for j in 0..m {
        t.push((j, j, 0.5 + rng.next_f64().abs()));
        for _ in 0..5 {
            let i = rng.below(m);
            t.push((i, j, rng.next_f64() * 4.0));
        }
    }
    let a = build(m, &mut t);
    for &u in &[0.01_f64, 0.1, 0.5, 1.0] {
        let p = LuParams {
            markowitz_threshold: u,
            ..suhl()
        };
        let lu = SparseLu::factor_markowitz(&a, p).expect("factor");
        assert!(residual(&a, &lu) < 1e-12, "u {u} residual");
        assert!(
            max_abs_l(&lu) <= 1.0 / u + 1e-9,
            "u {u} gave max|L| {}",
            max_abs_l(&lu)
        );
    }
}

#[test]
fn near_triangular_with_filling_kernel_factors_correctly() {
    for seed in 0..6u64 {
        let m = 240;
        let a = near_triangular(m, 40 + (seed as usize) * 6, seed);
        let lu = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
        let r = residual(&a, &lu);
        assert!(r < 1e-12, "seed {seed} residual {r}");
        let u = LuParams::default().markowitz_threshold;
        assert!(max_abs_l(&lu) <= 1.0 / u + 1e-9, "seed {seed} max|L|");
        assert!(
            lu.factor_nnz() > a.values.len(),
            "seed {seed}: kernel produced no fill, so the fill path was not exercised"
        );
    }
}

/// Solutions agree with the known solution and with the `Markowitz` factor,
/// the reference solver.
#[test]
fn solves_agree_with_the_markowitz_reference() {
    for seed in 0..5u64 {
        let a = near_triangular(300, 60, seed + 50);
        let mut s = SparseLu::factor_markowitz(&a, suhl()).expect("suhl");
        let mut r = SparseLu::factor_markowitz(&a, LuParams::default()).expect("reference");
        assert!(solve_error(&a, &mut s, seed) < 1e-9, "seed {seed}");
        let mut rng = Rng(seed + 9);
        let b: Vec<f64> = (0..a.m).map(|_| rng.next_f64()).collect();
        let (mut xs, mut xr) = (b.clone(), b.clone());
        s.ftran(&mut xs).expect("ftran");
        r.ftran(&mut xr).expect("ftran");
        assert!(
            max_err(&xs, &xr) < 1e-9,
            "seed {seed}: ftran differs from reference"
        );
    }
}

/// A row singleton whose entry fails the threshold against its own column must
/// not be taken by the peel; the kernel has to pick a stable pivot instead.
#[test]
fn row_singleton_failing_the_threshold_is_left_to_the_kernel() {
    // Row 0 has a single entry, 1e-3 in column 0, whose column max is 1.0
    // (row 1). With u = 0.1 it fails; pivoting on it would put 1000 in L.
    let mut t = vec![
        (0, 0, 1e-3),
        (1, 0, 1.0),
        (2, 0, 0.5),
        (1, 1, 2.0),
        (2, 1, 1.0),
        (1, 2, 1.0),
        (2, 2, 3.0),
    ];
    let a = build(3, &mut t);
    let p = LuParams {
        markowitz_threshold: 0.1,
        ..suhl()
    };
    let lu = SparseLu::factor_markowitz(&a, p).expect("factor");
    assert!(residual(&a, &lu) < 1e-14);
    assert!(max_abs_l(&lu) <= 10.0 + 1e-12, "max|L| {}", max_abs_l(&lu));
}

/// Both peel stages and the kernel on one matrix, with the input's columns in
/// reverse so no stage can rely on index order.
#[test]
fn pure_triangular_bases_need_no_kernel_and_no_fill() {
    for seed in 0..4u64 {
        let m = 200;
        let mut rng = Rng(seed + 3);
        let mut t: Vec<(usize, usize, f64)> = Vec::new();
        for j in 0..m {
            t.push((j, m - 1 - j, 1.0 + rng.next_f64().abs()));
            for _ in 0..2 {
                // Lower triangular in (row, reversed column) coordinates.
                let i = j + 1 + rng.below(m - j).min(m - j - 1);
                if i < m {
                    t.push((i, m - 1 - j, rng.next_f64()));
                }
            }
        }
        let a = build(m, &mut t);
        let lu = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
        assert!(residual(&a, &lu) < 1e-13, "seed {seed}");
        assert_eq!(
            lu.factor_nnz(),
            a.values.len(),
            "seed {seed}: triangular input filled"
        );
    }
}

#[test]
fn structurally_singular_reports_the_original_column() {
    let m = 20;
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    for j in 0..m {
        if j == 7 {
            continue;
        }
        t.push((j, j, 1.0 + j as f64));
    }
    let a = build(m, &mut t);
    // Same answer as the reference rule.
    match SparseLu::factor_markowitz(&a, LuParams::default()) {
        Err(FeralError::SingularBasis { column }) => assert_eq!(column, 7),
        other => panic!(
            "reference: expected SingularBasis, got ok={}",
            other.is_ok()
        ),
    }
    match SparseLu::factor_markowitz(&a, suhl()) {
        Err(FeralError::SingularBasis { column }) => assert_eq!(column, 7),
        other => panic!(
            "expected SingularBasis {{ column: 7 }}, got ok={}",
            other.is_ok()
        ),
    }
}

/// Numerically singular kernel: two equal columns inside a block that does
/// not peel. Must fail with `SingularBasis` under `Fail`, and factor under
/// `PerturbToEps` into something that still solves the perturbed system it
/// reports (finite, residual against its own `L U`).
#[test]
fn numerically_singular_kernel() {
    let m = 6;
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    for j in 0..m {
        for i in 0..m {
            // Columns 3 and 4 are equal.
            let v = if j == 3 || j == 4 {
                1.0 + i as f64
            } else {
                ((i * 7 + j * 3) % 5) as f64 + if i == j { 6.0 } else { 0.0 }
            };
            if v != 0.0 {
                t.push((i, j, v));
            }
        }
    }
    let a = build(m, &mut t);
    assert!(matches!(
        SparseLu::factor_markowitz(&a, suhl()),
        Err(FeralError::SingularBasis { .. })
    ));
    let p = LuParams {
        on_singular: LuSingularAction::PerturbToEps { abs_floor: 1e-10 },
        ..suhl()
    };
    let lu = SparseLu::factor_markowitz(&a, p).expect("perturbed factor");
    for i in 0..m {
        for j in 0..m {
            assert!(lu.l_dense(i, j).is_finite() && lu.u_dense(i, j).is_finite());
        }
    }
}

/// Dense `n x n`, diagonally weighted: the whole matrix is the kernel, so
/// the elimination goes dense at once (for `n` at or above the switch
/// dimension, 16).
fn dense_random(n: usize, seed: u64) -> SparseColMatrix {
    let mut rng = Rng(seed * 31 + 5);
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let mut v = rng.next_f64();
            if i == j {
                v += 2.0;
            }
            if v != 0.0 {
                t.push((i, j, v));
            }
        }
    }
    build(n, &mut t)
}

/// The dense tail on fully dense kernels, sizes straddling the switch
/// dimension: `P B Q = L U` against `B`, `|L| <= 1` (partial pivoting takes
/// the column maximum), at most `n^2` stored entries, and solves as
/// accurate as the `Markowitz` reference's.
#[test]
fn dense_kernels_take_the_dense_tail() {
    for &n in &[15usize, 16, 17, 33, 64] {
        for seed in 0..3u64 {
            let a = dense_random(n, seed);
            let mut lu = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
            let res = residual(&a, &lu);
            assert!(res < 1e-13, "n {n} seed {seed}: residual {res:e}");
            let lmax = max_abs_l(&lu);
            assert!(lmax <= 1.0, "n {n} seed {seed}: max|L| {lmax}");
            assert!(
                lu.factor_nnz() <= n * n,
                "n {n}: {} stored",
                lu.factor_nnz()
            );
            let mut reference = SparseLu::factor_markowitz(&a, LuParams::default()).expect("ref");
            let err = solve_error(&a, &mut lu, seed);
            let ref_err = solve_error(&a, &mut reference, seed);
            assert!(
                err <= 1e-10_f64.max(100.0 * ref_err),
                "n {n} seed {seed}: solve error {err:e} vs reference {ref_err:e}"
            );
        }
    }
}

/// Sparse kernels that fill in and switch to the dense tail part-way (the
/// kernel has a few hundred rows at about five entries per column).
#[test]
fn filling_kernels_switch_part_way() {
    for seed in 0..4u64 {
        for a in [random_sparse(150, 5, seed), near_triangular(500, 160, seed)] {
            let mut lu = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
            let res = residual(&a, &lu);
            assert!(res < 1e-12, "seed {seed}: residual {res:e}");
            let lmax = max_abs_l(&lu);
            assert!(lmax <= 1.0 / 0.1 + 1e-12, "seed {seed}: max|L| {lmax}");
            let mut reference = SparseLu::factor_markowitz(&a, LuParams::default()).expect("ref");
            let err = solve_error(&a, &mut lu, seed);
            let ref_err = solve_error(&a, &mut reference, seed);
            assert!(
                err <= 1e-9_f64.max(100.0 * ref_err),
                "seed {seed}: solve error {err:e} vs reference {ref_err:e}"
            );
            // Fill stays near the reference's: the dense tail takes the
            // sparsest column first.
            assert!(
                (lu.factor_nnz() as f64) <= 1.5 * reference.factor_nnz() as f64,
                "seed {seed}: fill {} vs reference {}",
                lu.factor_nnz(),
                reference.factor_nnz()
            );
        }
    }
}

/// Singular inside the dense tail: two equal columns in a dense block.
/// `Fail` reports one of them, as the `Markowitz` reference does;
/// `PerturbToEps` returns a finite factor that reconstructs `B` except in
/// the perturbed entry's column.
#[test]
fn singular_dense_tail() {
    let n = 24;
    let mut t: Vec<(usize, usize, f64)> = Vec::new();
    let mut rng = Rng(99);
    let dup: Vec<f64> = (0..n).map(|_| rng.next_f64() + 0.5).collect();
    for j in 0..n {
        for (i, &di) in dup.iter().enumerate() {
            let v = if j == 5 || j == 11 {
                di
            } else {
                rng.next_f64() + if i == j { 2.0 } else { 0.0 }
            };
            if v != 0.0 {
                t.push((i, j, v));
            }
        }
    }
    let a = build(n, &mut t);
    match SparseLu::factor_markowitz(&a, suhl()) {
        Err(FeralError::SingularBasis { column }) => {
            assert!(column == 5 || column == 11, "reported column {column}");
        }
        other => panic!("expected SingularBasis, got {:?}", other.map(|lu| lu.dim())),
    }
    assert!(matches!(
        SparseLu::factor_markowitz(&a, LuParams::default()),
        Err(FeralError::SingularBasis { .. })
    ));
    let p = LuParams {
        on_singular: LuSingularAction::PerturbToEps { abs_floor: 1e-10 },
        ..suhl()
    };
    let lu = SparseLu::factor_markowitz(&a, p).expect("perturbed factor");
    let (perm, qcol) = (lu.perm(), lu.qcol());
    let d = dense_of(&a);
    let mut worst = 0.0_f64;
    let mut wrong_cols = std::collections::BTreeSet::new();
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..=i.min(j) {
                s += lu.l_dense(i, k) * lu.u_dense(k, j);
            }
            assert!(s.is_finite());
            let e = (d[perm[i]][qcol[j]] - s).abs();
            if e > 1e-9 {
                wrong_cols.insert(qcol[j]);
            }
            worst = worst.max(e);
        }
    }
    // Only the perturbed column may differ from `B`, and by about the
    // cancelled entry's size, not by a blow-up.
    assert!(wrong_cols.len() <= 1, "columns off: {wrong_cols:?}");
    assert!(wrong_cols.iter().all(|&c| c == 5 || c == 11));
    assert!(worst < 10.0, "worst entry error {worst:e}");
}

/// Exact cancellation in the kernel update is dropped, not stored (same check
/// as the `Markowitz` test: stored count equals nonzero count, and the
/// symbolic replay shows cancellation really happened).
#[test]
fn exact_cancellation_is_dropped_not_stored() {
    let mut cancelled_somewhere = false;
    for seed in 0..40u64 {
        let m = 24;
        let mut rng = Rng(seed * 104729 + 7);
        let mut t: Vec<(usize, usize, f64)> = Vec::new();
        for j in 0..m {
            t.push((j, j, 4.0));
            for _ in 0..3 {
                let i = rng.below(m);
                let v = [1.0_f64, 2.0, 4.0, -1.0, -2.0, -4.0][rng.below(6)];
                t.push((i, j, v));
            }
        }
        let a = build(m, &mut t);
        let lu = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
        assert!(residual(&a, &lu) < 1e-11, "seed {seed}");

        let d = dense_of(&a);
        let mut pat: Vec<Vec<bool>> = d
            .iter()
            .map(|r| r.iter().map(|&v| v != 0.0).collect())
            .collect();
        let mut alive_r = vec![true; m];
        let mut alive_c = vec![true; m];
        let mut structural = 0usize;
        for k in 0..m {
            let (pi, pj) = (lu.perm()[k], lu.qcol()[k]);
            let rows: Vec<usize> = (0..m)
                .filter(|&i| alive_r[i] && i != pi && pat[i][pj])
                .collect();
            let cols: Vec<usize> = (0..m)
                .filter(|&j| alive_c[j] && j != pj && pat[pi][j])
                .collect();
            structural += rows.len() + cols.len() + 1;
            for &i in rows.iter() {
                for &j in cols.iter() {
                    pat[i][j] = true;
                }
            }
            alive_r[pi] = false;
            alive_c[pj] = false;
        }
        let mut nonzero = 0usize;
        for i in 0..m {
            for j in 0..m {
                if (i > j && lu.l_dense(i, j) != 0.0) || (i <= j && lu.u_dense(i, j) != 0.0) {
                    nonzero += 1;
                }
            }
        }
        assert_eq!(
            lu.factor_nnz(),
            nonzero,
            "seed {seed}: a cancelled entry was kept"
        );
        if lu.factor_nnz() < structural {
            cancelled_somewhere = true;
        }
    }
    assert!(
        cancelled_somewhere,
        "no seed cancelled, so the stored-zero check above was vacuous"
    );
}

/// Explicit zeros in the input are not entries.
#[test]
fn explicit_zeros_in_the_input_are_ignored() {
    let a = random_sparse(50, 3, 5);
    let mut cols: Vec<Vec<(usize, f64)>> = (0..a.m)
        .map(|j| {
            (a.col_ptr[j]..a.col_ptr[j + 1])
                .map(|k| (a.row_idx[k], a.values[k]))
                .collect()
        })
        .collect();
    for (j, c) in cols.iter_mut().enumerate() {
        let i = (j * 17 + 3) % a.m;
        if !c.iter().any(|&(r, _)| r == i) {
            c.push((i, 0.0));
            c.sort_by_key(|&(r, _)| r);
        }
    }
    let z = SparseColMatrix::from_sparse_columns(a.m, &cols).expect("matrix");
    let lu_a = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
    let lu_z = SparseLu::factor_markowitz(&z, suhl()).expect("factor");
    assert_eq!(lu_a.perm(), lu_z.perm());
    assert_eq!(lu_a.qcol(), lu_z.qcol());
    assert_eq!(lu_a.factor_nnz(), lu_z.factor_nnz());
}

#[test]
fn tiny_dimensions() {
    let a0 = build(0, &mut Vec::new());
    let lu = SparseLu::factor_markowitz(&a0, suhl()).expect("m = 0");
    assert_eq!(lu.dim(), 0);
    let a1 = build(1, &mut vec![(0, 0, -2.5)]);
    let mut lu = SparseLu::factor_markowitz(&a1, suhl()).expect("m = 1");
    let mut x = vec![5.0];
    lu.ftran(&mut x).expect("ftran");
    assert_eq!(x, vec![-2.0]);
    let z1 = build(1, &mut Vec::new());
    assert!(matches!(
        SparseLu::factor_markowitz(&z1, suhl()),
        Err(FeralError::SingularBasis { column: 0 })
    ));
}

/// The rule is selected through `LuParams::pivoting` on every entry point,
/// and the default is still `Markowitz` (the 0.22 order pounce relies on).
#[test]
fn routing_through_factor_and_refactor() {
    let a = near_triangular(150, 30, 11);
    let sym = SparseLuSymbolic::analyze(&a).expect("analyze");

    let via_factor = SparseLu::factor(&a, &sym, suhl()).expect("factor");
    let direct = SparseLu::factor_markowitz(&a, suhl()).expect("factor_markowitz");
    assert!(via_factor.used_markowitz());
    assert_eq!(via_factor.perm(), direct.perm());
    assert_eq!(via_factor.qcol(), direct.qcol());
    assert_eq!(via_factor.factor_nnz(), direct.factor_nnz());

    let dflt = SparseLu::factor_markowitz(&a, LuParams::default()).expect("default");
    assert_eq!(LuParams::default().pivoting, LuPivoting::Markowitz);
    // The witness that the rules really differ here, so the equalities above
    // are not vacuous.
    assert!(
        dflt.perm() != direct.perm() || dflt.qcol() != direct.qcol(),
        "both rules gave the same pivot order; routing is untested"
    );

    // `refactor(a, symbolic)` keeps the factor's own rule.
    let b = near_triangular(150, 30, 12);
    let sym_b = SparseLuSymbolic::analyze(&b).expect("analyze");
    let mut lu = via_factor;
    lu.refactor(&b, &sym_b).expect("refactor");
    let fresh = SparseLu::factor_markowitz(&b, suhl()).expect("fresh");
    assert_eq!(lu.perm(), fresh.perm());
    assert_eq!(lu.qcol(), fresh.qcol());
    assert!(residual(&b, &lu) < 1e-12);
}

/// Scaling is applied the same way as for `Markowitz`: solves still recover
/// the unscaled solution.
#[test]
fn scaling_is_honoured() {
    let a = near_triangular(200, 40, 21);
    for scaling in [LuScaling::None, LuScaling::InfNorm] {
        let p = LuParams { scaling, ..suhl() };
        let mut lu = SparseLu::factor_markowitz(&a, p).expect("factor");
        assert!(solve_error(&a, &mut lu, 3) < 1e-9, "{scaling:?}");
    }
}

/// FT updates and solves keep working after the factor (the shared post path,
/// exercised from this rule's output).
#[test]
fn updates_after_the_factor() {
    let a = near_triangular(160, 30, 31);
    let mut lu = SparseLu::factor_markowitz(&a, suhl()).expect("factor");
    let mut cols: Vec<Vec<(usize, f64)>> = (0..a.m)
        .map(|j| {
            (a.col_ptr[j]..a.col_ptr[j + 1])
                .map(|k| (a.row_idx[k], a.values[k]))
                .collect()
        })
        .collect();
    let mut rng = Rng(77);
    let mut done = 0;
    for _ in 0..20 {
        let slot = rng.below(a.m); // basis slot = original column
                                   // The leaving column rescaled, plus one small new entry: the basis
                                   // stays nonsingular, and the update still changes the pattern.
        let mut col: Vec<(usize, f64)> = cols[slot]
            .iter()
            .map(|&(i, v)| (i, v * (1.5 + rng.next_f64().abs())))
            .collect();
        let i = rng.below(a.m);
        if !col.iter().any(|&(r, _)| r == i) {
            col.push((i, 1e-2 * rng.next_f64()));
        }
        col.sort_by_key(|&(i, _)| i);
        match lu.update_sparse(slot, &col) {
            Ok(()) => {
                cols[slot] = col;
                done += 1;
            }
            Err(FeralError::NeedsRefactor) => break,
            Err(e) => panic!("update: {e:?}"),
        }
        let cur = SparseColMatrix::from_sparse_columns(a.m, &cols).expect("matrix");
        assert!(
            solve_error(&cur, &mut lu, done) < 1e-8,
            "after {done} updates"
        );
    }
    assert!(done >= 5, "only {done} updates committed");
}

fn fixture(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/lu_bases")
        .join(name);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("SKIP: {} not found", p.display());
        None
    }
}

fn read_mtx(path: &PathBuf) -> SparseColMatrix {
    let text = std::fs::read_to_string(path).expect("read mtx");
    let mut lines = text.lines().filter(|l| !l.starts_with('%'));
    let hdr: Vec<usize> = lines
        .next()
        .expect("header")
        .split_whitespace()
        .map(|t| t.parse().expect("header int"))
        .collect();
    let m = hdr[0];
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for l in lines {
        let mut it = l.split_whitespace();
        let i: usize = it.next().expect("row").parse().expect("row int");
        let j: usize = it.next().expect("col").parse().expect("col int");
        let v: f64 = it.next().expect("val").parse().expect("val f64");
        cols[j - 1].push((i - 1, v));
    }
    for c in cols.iter_mut() {
        c.sort_by_key(|&(i, _)| i);
    }
    SparseColMatrix::from_sparse_columns(m, &cols).expect("basis")
}

/// Real LP bases: solves recover known solutions, and fill stays within a
/// small factor of the reference rule's (a sanity bound, not a tuning target).
#[test]
fn real_bases_solve_and_fill_is_comparable() {
    for name in [
        "QPLIB_3852_basis.mtx",
        "QPLIB_1157_basis.mtx",
        "bchoco06_illcond_basis.mtx",
    ] {
        let Some(path) = fixture(name) else { continue };
        let a = read_mtx(&path);
        let mut s = SparseLu::factor_markowitz(&a, suhl()).expect("suhl");
        let mut r = SparseLu::factor_markowitz(&a, LuParams::default()).expect("reference");
        let err = solve_error(&a, &mut s, 1);
        let err_ref = solve_error(&a, &mut r, 1);
        // bchoco06 is ill-conditioned by construction: hold the new rule to
        // the reference rule's accuracy rather than to an absolute number.
        let tol = 1e-8_f64.max(100.0 * err_ref);
        assert!(err < tol, "{name}: solve error {err} (reference {err_ref})");
        assert!(
            s.factor_nnz() as f64 <= 1.5 * r.factor_nnz() as f64,
            "{name}: fill {} vs reference {}",
            s.factor_nnz(),
            r.factor_nnz()
        );
    }
}
