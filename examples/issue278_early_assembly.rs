//! Issue #278: time the `EarlyAssembly` schemes against `Off`.
//!
//! For every matrix: how many parents `WideParents` and `Auto` plan, and of the
//! typical one (median by block entries per front entry, B/A) the front order,
//! children and mean block order. Then the time of a warm `Solver::factor` under
//! each scheme divided by that under `Off`: the median over interleaved rounds,
//! each the best of three. `Off/Off` is the same ratio between two solvers that
//! both run `Off`: how far the figures can be trusted.
//!
//! Matrices: the ones in the repository, shared columns, stars, forests of stars
//! and grids. One thread, or the default `Solver` with `FERAL_PROBE_PARALLEL=1`.
//!
//! ```text
//! cargo run --release --example issue278_early_assembly -- [ms per matrix] [filter]
//! ```

use feral::symbolic::SymbolicFactorization;
use feral::{read_mtx, CscMatrix, EarlyAssembly, FactorStatus, Solver};
use std::path::Path;
use std::time::{Duration, Instant};

/// `leaves` single unknowns, each coupled to `width` columns of one of
/// `parents` separate groups, the groups tied by one last column.
fn stars(parents: usize, leaves: usize, width: usize) -> CscMatrix {
    let shared = parents * leaves;
    let last = shared + parents * width;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let mut push = |i: usize, j: usize, x: f64| {
        r.push(i);
        c.push(j);
        v.push(x);
    };
    for p in 0..parents {
        let first = shared + p * width;
        for l in 0..leaves {
            let i = p * leaves + l;
            push(i, i, 1.0 + (i as f64 * 0.7).sin().abs());
            for j in 0..width {
                push(first + j, i, ((i * width + j) as f64 * 1.3).sin());
            }
        }
        for j in 0..width {
            push(first + j, first + j, -1.0);
            push(last, first + j, 0.01);
        }
    }
    push(last, last, -1.0);
    CscMatrix::from_triplets(last + 1, &r, &c, &v).expect("stars")
}

/// KKT `[H A'; A -d I]` on a `k x k` (or `k x k x k`) grid.
fn grid(k: usize, dim: u32) -> CscMatrix {
    let n = k.pow(dim);
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        r.extend([i, n + i, n + i]);
        c.extend([i, i, n + i]);
        v.extend([4.0 + (i % 7) as f64 * 0.1, 1.0, -1e-2]);
        for d in 0..dim {
            let step = k.pow(d);
            if (i / step) % k + 1 < k {
                r.push(n + i + step);
                c.push(i);
                v.push(-0.5);
            }
        }
    }
    CscMatrix::from_triplets(2 * n, &r, &c, &v).expect("grid")
}

fn collect_mtx(dir: &Path, out: &mut Vec<(String, CscMatrix)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_mtx(&p, out);
        } else if p.extension().is_some_and(|x| x == "mtx")
            && let Ok(a) = read_mtx(&p).and_then(|m| m.to_csc())
        {
            let name = p.file_stem().map(|s| s.to_string_lossy().into_owned());
            out.push((name.unwrap_or_default(), a));
        }
    }
}

/// `(front order, children, mean block order, block entries / front area)` of
/// every parent `WideParents` plans, by the rule of `symbolic::accumulate_from`.
fn planned(s: &SymbolicFactorization) -> Vec<(usize, usize, f64, f64)> {
    let mut out = Vec::new();
    for sn in &s.supernodes {
        let area = sn.nrow * sn.nrow;
        let orders: Vec<usize> = sn
            .children
            .iter()
            .map(|&c| s.supernodes[c].nrow - s.supernodes[c].ncol())
            .collect();
        let total: usize = orders.iter().map(|c| c * (c + 1) / 2).sum();
        let mut held = 0;
        if orders.iter().any(|c| {
            held += c * (c + 1) / 2;
            held > area && total - held >= area
        }) {
            let mean = orders.iter().sum::<usize>() as f64 / orders.len() as f64;
            out.push((sn.nrow, orders.len(), mean, total as f64 / area as f64));
        }
    }
    out
}

fn once(solver: &mut Solver, a: &CscMatrix) -> f64 {
    let t = Instant::now();
    let status = solver.factor(a, None);
    let s = t.elapsed().as_secs_f64();
    std::hint::black_box(matches!(status, FactorStatus::Success));
    s
}

fn main() {
    let mut args = std::env::args().skip(1);
    let budget = args.next().and_then(|a| a.parse().ok()).unwrap_or(400);
    let filter = args.next().unwrap_or_default();
    let mut all = Vec::new();
    for dir in [
        "tests/data/parity",
        "tests/data/large",
        "external_benchmarks/stress/matrices",
        "dev/repros/issue-54",
    ] {
        collect_mtx(Path::new(dir), &mut all);
    }
    for (n, w) in [(300, 40), (1000, 60), (3000, 60), (3000, 120), (10000, 60)] {
        all.push((format!("shared:{n}x{w}"), stars(1, n, w)));
    }
    for w in [1, 2, 3, 4, 6, 8, 16, 32] {
        for n in [300, 3000, 30000] {
            all.push((format!("star:{n}x{w}"), stars(1, n, w)));
        }
    }
    for (p, n, w) in [
        (8, 300, 8),
        (64, 100, 2),
        (64, 100, 8),
        (64, 100, 24),
        (500, 40, 2),
        (500, 40, 6),
        (500, 200, 2),
        (500, 40, 16),
        (3000, 12, 6),
        (3000, 12, 16),
    ] {
        all.push((format!("forest:{p}x{n}x{w}"), stars(p, n, w)));
    }
    // Many planned parents, from few leaves each to many.
    for w in [3, 6, 12, 24, 48] {
        for l in [24, 40, 60, 100, 200] {
            let p = 40_000 / (l * (w + 6));
            all.push((format!("sweep:{p}x{l}x{w}"), stars(p, l, w)));
        }
    }
    for (k, d) in [(40, 2), (120, 2), (10, 3), (16, 3)] {
        all.push((format!("grid{d}:{k}"), grid(k, d)));
    }
    let parallel = std::env::var("FERAL_PROBE_PARALLEL").is_ok();
    let modes = [
        EarlyAssembly::Off,
        EarlyAssembly::Off,
        EarlyAssembly::Auto,
        EarlyAssembly::WideParents,
    ];
    println!(
        "{:<20} {:>6} {:>8} {:>5} {:>5} {:>5} {:>6} {:>6} {:>7} | {:>7} | {:>6} ({:>5} {:>5}) {:>6}",
        "matrix",
        "n",
        "Off ms",
        "wide",
        "auto",
        "order",
        "kids",
        "block",
        "B/A",
        "Off/Off",
        "Auto",
        "q1",
        "q3",
        "Wide"
    );
    for (name, a) in all.iter().filter(|(name, _)| name.contains(&filter)) {
        let mut plans = Vec::new();
        let mut ratios: [Vec<f64>; 4] = Default::default();
        let mut off = f64::MAX;
        // Fresh solvers in a different order each time, so that where their
        // buffers happen to lie does not favour one of them.
        for order in [[0, 1, 2, 3], [2, 3, 0, 1], [3, 1, 2, 0]] {
            let mut solvers: [Option<Solver>; 4] = [None, None, None, None];
            for k in order {
                let mut s = Solver::new().with_early_assembly(modes[k]);
                if !parallel {
                    s = s.with_parallel(false);
                }
                once(&mut s, a);
                if let Some(symbolic) = s.symbolic() {
                    plans = planned(symbolic);
                }
                solvers[k] = Some(s);
            }
            let start = Instant::now();
            let mut rounds = 0;
            while rounds < 4 || start.elapsed() < Duration::from_millis(budget / 3) {
                let mut best = [f64::MAX; 4];
                for rep in 0..12 {
                    let k = order[(rep + rounds) % 4];
                    if let Some(s) = &mut solvers[k] {
                        best[k] = best[k].min(once(s, a));
                    }
                }
                ratios[1].push(best[1] / best[0]);
                for k in [2, 3] {
                    ratios[k].push(2.0 * best[k] / (best[0] + best[1]));
                }
                off = off.min(best[0]).min(best[1]);
                rounds += 1;
            }
        }
        for r in &mut ratios {
            r.sort_by(f64::total_cmp);
        }
        let q = |k: usize, f: f64| ratios[k][((ratios[k].len() - 1) as f64 * f) as usize];
        plans.sort_by(|x, y| x.3.total_cmp(&y.3));
        let typical = plans.get(plans.len() / 2).copied().unwrap_or_default();
        println!(
            "{name:<20} {:>6} {:>8.3} {:>5} {:>5} {:>5} {:>6} {:>6.1} {:>7.1} | {:>7.3} | {:>6.3} ({:.3} {:.3}) {:>6.3}",
            a.n,
            off * 1e3,
            plans.len(),
            plans.iter().filter(|p| p.3 >= 8.0).count(),
            typical.0,
            typical.1,
            typical.2,
            typical.3,
            q(1, 0.5),
            q(2, 0.5),
            q(2, 0.25),
            q(2, 0.75),
            q(3, 0.5),
        );
    }
}
