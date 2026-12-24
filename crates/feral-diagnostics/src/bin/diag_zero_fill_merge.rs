//! Issue #266: factor time, tree shape, residual and inertia with
//! `SupernodeParams::merge_zero_fill` off and on.
//!
//! Usage: diag_zero_fill_merge <pairs> <matrix.mtx>...
//!
//! Each pair times both arms once, alternating which goes first. The first
//! call of each arm (cold workspace) is not counted. `path` is the flop
//! count along the heaviest root-to-leaf path: the parallel driver cannot
//! beat it, and merging a child with its parent can lengthen it.

use feral::numeric::factorize::{
    factorize_multifrontal_parallel_with_workspace,
    factorize_multifrontal_supernodal_with_workspace, FactorWorkspace, SparseFactors,
};
use feral::numeric::solve::solve_sparse;
use feral::symbolic::{symbolic_factorize, SupernodeParams, SymbolicFactorization};
use feral::{read_mtx, CscMatrix, Inertia, NumericParams};
use std::time::Instant;

fn flops(ncol: usize, nrow: usize) -> f64 {
    (0..ncol).map(|k| ((nrow - k) as f64).powi(2)).sum()
}

/// `(total flops, heaviest path, contribution entries, stored L slots)`.
fn shape(s: &SymbolicFactorization) -> (f64, f64, usize, usize) {
    let (mut total, mut path, mut cb, mut stored) = (0.0, vec![0.0f64; 0], 0, 0);
    for sn in &s.supernodes {
        let f = flops(sn.ncol, sn.nrow);
        let below = sn.children.iter().map(|&c| path[c]).fold(0.0, f64::max);
        path.push(f + below);
        total += f;
        let c = sn.nrow - sn.ncol;
        cb += c * (c + 1) / 2;
        stored += sn.nrow * sn.ncol;
    }
    (total, path.iter().copied().fold(0.0, f64::max), cb, stored)
}

/// `||b - A x|| / (||A|| ||x|| + ||b||)`, infinity norms, unrefined.
fn backward_error(a: &CscMatrix, f: &SparseFactors) -> f64 {
    let b: Vec<f64> = (0..a.n).map(|i| 1.0 + (i % 7) as f64).collect();
    let Ok(x) = solve_sparse(f, &b) else {
        return f64::NAN;
    };
    let (mut r, mut row) = (b.clone(), vec![0.0; a.n]);
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            let (i, v) = (a.row_idx[k], a.values[k]);
            r[i] -= v * x[j];
            row[i] += v.abs();
            if i != j {
                r[j] -= v * x[i];
                row[j] += v.abs();
            }
        }
    }
    let norm = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    norm(&r) / (norm(&row) * norm(&x) + norm(&b))
}

fn factor(
    a: &CscMatrix,
    s: &SymbolicFactorization,
    ws: &mut FactorWorkspace,
    parallel: bool,
) -> (f64, SparseFactors, Inertia) {
    let p = NumericParams::default();
    let t = Instant::now();
    let r = if parallel {
        factorize_multifrontal_parallel_with_workspace(a, s, &p, ws)
    } else {
        factorize_multifrontal_supernodal_with_workspace(a, s, &p, ws)
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (f, i) = r.expect("factor");
    (ms, f, i)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let pairs: usize = args.next().and_then(|s| s.parse().ok()).expect("pairs");
    for path in args {
        let a = read_mtx(std::path::Path::new(&path))
            .and_then(|m| m.to_csc())
            .expect("read");
        let name = path.rsplit('/').next().unwrap_or(&path).to_string();
        let sym = [false, true].map(|on| {
            let p = SupernodeParams {
                merge_zero_fill: on,
                ..SupernodeParams::default()
            };
            symbolic_factorize(&a, &p).expect("symbolic")
        });
        let [off, on] = [shape(&sym[0]), shape(&sym[1])];
        let r = |x: f64, y: f64| if x > 0.0 { y / x } else { 1.0 };
        print!(
            "{name} n={} snodes {}->{} flops x{:.3} path x{:.3} cb x{:.3} stored x{:.3}",
            a.n,
            sym[0].supernodes.len(),
            sym[1].supernodes.len(),
            r(off.0, on.0),
            r(off.1, on.1),
            r(off.2 as f64, on.2 as f64),
            r(off.3 as f64, on.3 as f64),
        );
        for parallel in [false, true] {
            let mut ws = [FactorWorkspace::new(), FactorWorkspace::new()];
            let mut t = [Vec::new(), Vec::new()];
            let mut check = Vec::new();
            for arm in 0..2 {
                let (_, f, i) = factor(&a, &sym[arm], &mut ws[arm], parallel);
                check.push((i, backward_error(&a, &f)));
            }
            for k in 0..pairs {
                for arm in [k % 2, 1 - k % 2] {
                    t[arm].push(factor(&a, &sym[arm], &mut ws[arm], parallel).0);
                }
            }
            let wins = t[0].iter().zip(&t[1]).filter(|(x, y)| y < x).count();
            let mut stats = [(0.0, 0.0); 2];
            for (v, s) in t.iter_mut().zip(stats.iter_mut()) {
                v.sort_by(f64::total_cmp);
                *s = (v[v.len() / 2], v[0]);
            }
            print!(
                " | {} median {:.3}->{:.3} ms x{:.3} min x{:.3} wins {wins}/{pairs} inertia {} berr {:.1e}->{:.1e}",
                if parallel { "par" } else { "seq" },
                stats[0].0,
                stats[1].0,
                stats[1].0 / stats[0].0,
                stats[1].1 / stats[0].1,
                if check[0].0 == check[1].0 { "same" } else { "DIFFERS" },
                check[0].1,
                check[1].1,
            );
        }
        println!();
    }
}
