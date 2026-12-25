//! Issue #271: warm refactorization of a condensed AC-OPF KKT (SPD).
//!
//! Rebuilds the matrix class of the issue from a MATPOWER case file, so the
//! benchmark needs no dump. For `pglib_opf_case78484_epigrids.m`
//! (<https://github.com/power-grid-lib/pglib-opf>, CC-BY 4.0, not vendored)
//! this gives n = 2 buses + 4 branches + 2 gens = 674,574 (the issue has
//! 674,142), 81,321 supernodes (81,653) and `sum (r-j)^2` = 1.26G (1.29G).
//!
//! The matrix is `K = Sigma + J^T D J` over the variables
//! `(va, vm, p_from, q_from, p_to, q_to, pg, qg)`, where `J` is the Jacobian
//! of the branch-flow definitions, the bus power balances and the thermal
//! limits at a perturbed flat start. `Sigma > 0` is the barrier diagonal and
//! `D > 0` the condensed constraint weights, both log-uniform from a fixed
//! seed, so `K` is SPD by construction. It is then scaled to a unit diagonal,
//! as POUNCE hands it over. Only the pattern and the dimensions are the
//! issue's; the values are synthetic.
//!
//! Usage:
//!   cargo run -p feral-diagnostics --release --bin bench_271_condensed_acopf \
//!     -- <case.m> time [reps]      warm refactor and solve times
//!     -- <case.m> profile [reps]   time by front size (`ProfileReport`)
//!     -- <case.m> phases [reps]    time by phase of the front factorization
//!     -- <case.m> shapes           flops and pivots by front size
//!     -- <case.m> solve [reps]     every solve path: times, solution digests
//!     -- <case.m> once [reps]      refactors only (for valgrind / perf)
//!     -- digests <a.mtx> ...       L/D bit digest per matrix and option set, to
//!                                  compare two builds of the solver
//!     -- solves <a.mtx> ...    solution digest per matrix and solve path
//!     -- solvetime <a.mtx> ... best time of one solve per matrix; `grid:<k>`
//!                              stands for the 5-point matrix of a k x k grid
//!     -- <case.m> dump <path>      lower CSC, little-endian: n:i64 nnz:i64
//!                                  colptr:i32[n+1] rowidx:i32[nnz] val:f64[nnz]
//!
//! Env: `B271_SQD=1`, `B271_FMA=1`, `B271_NEMIN=<k>` select solver options.
//! `B271_FULL=1` builds the uncondensed, indefinite `[Sigma, J^T; J, -1/D]`
//! instead (same solution in the variables), unscaled.

use feral::dense::factor::{panel_diag, phase_timing, PANEL_DIAG_ENABLED, PHASE_TIMING_ENABLED};
use feral::numeric::factorize::NumericParams;
use feral::scaling::ScalingStrategy;
use feral::symbolic::SupernodeParams;
use feral::{CscMatrix, FactorStatus, Solver};
use std::io::Write;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

type AnyError = Box<dyn std::error::Error>;

/// Rows of `mpc.<name> = [ ... ];` as numbers.
fn table(text: &str, name: &str) -> Result<Vec<Vec<f64>>, AnyError> {
    let open = format!("mpc.{name} = [");
    let start = text.find(&open).ok_or(format!("no table {name}"))? + open.len();
    let end = start + text[start..].find("];").ok_or("unterminated table")?;
    let mut rows = Vec::new();
    for line in text[start..end].lines() {
        let line = line.split('%').next().unwrap_or("");
        let line = line.trim().trim_end_matches(';');
        if line.is_empty() {
            continue;
        }
        let row: Result<Vec<f64>, _> = line.split_whitespace().map(str::parse).collect();
        rows.push(row?);
    }
    Ok(rows)
}

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        10f64.powf(lo + (hi - lo) * self.unit())
    }
}

/// The constraint rows are short (at most a bus degree), so `J^T D J` is
/// accumulated as one clique per row.
fn condensed_kkt(path: &str) -> Result<CscMatrix, AnyError> {
    let text = std::fs::read_to_string(path)?;
    let bus = table(&text, "bus")?;
    let gen_ = table(&text, "gen")?;
    let branch = table(&text, "branch")?;
    let mut bus_of = std::collections::HashMap::new();
    for (i, b) in bus.iter().enumerate() {
        bus_of.insert(b[0] as i64, i);
    }
    let at = |id: f64| -> Result<usize, AnyError> {
        bus_of
            .get(&(id as i64))
            .copied()
            .ok_or_else(|| format!("unknown bus {id}").into())
    };
    let branch: Vec<&Vec<f64>> = branch.iter().filter(|b| b[10] > 0.0).collect();
    let gens: Vec<&Vec<f64>> = gen_.iter().filter(|g| g[7] > 0.0).collect();
    let (nb, nl, ng) = (bus.len(), branch.len(), gens.len());
    let n = 2 * nb + 4 * nl + 2 * ng;
    let va = |i: usize| i;
    let vm = |i: usize| nb + i;
    // kind: 0 p_from, 1 q_from, 2 p_to, 3 q_to
    let flow = |l: usize, kind: usize| 2 * nb + kind * nl + l;
    let pg = |g: usize| 2 * nb + 4 * nl + g;
    let qg = |g: usize| 2 * nb + 4 * nl + ng + g;

    let mut rng = Lcg(0x2710_9E37_79B9_7F4A);
    let ang: Vec<f64> = (0..nb).map(|_| 0.2 * (rng.unit() - 0.5)).collect();
    let mag: Vec<f64> = (0..nb).map(|_| 1.0 + 0.1 * (rng.unit() - 0.5)).collect();

    let (mut ri, mut ci, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        ri.push(i);
        ci.push(i);
        vv.push(rng.log_uniform(-3.0, 2.0));
    }
    let full = std::env::var("B271_FULL").is_ok_and(|v| v == "1");
    let mut dim = n;
    let mut row_clique = |row: &[(usize, f64)], w: f64| {
        if full {
            for &(j, y) in row {
                ri.push(dim);
                ci.push(j);
                vv.push(y);
            }
            ri.push(dim);
            ci.push(dim);
            vv.push(-1.0 / w);
            dim += 1;
            return;
        }
        for (s, &(i, x)) in row.iter().enumerate() {
            for &(j, y) in &row[..=s] {
                ri.push(i.max(j));
                ci.push(i.min(j));
                vv.push(w * x * y);
            }
        }
    };

    let mut p_row: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nb];
    let mut q_row: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nb];
    for (l, b) in branch.iter().enumerate() {
        let (f, t) = (at(b[0])?, at(b[1])?);
        let z2 = b[2] * b[2] + b[3] * b[3];
        let (g, s) = (b[2] / z2, -b[3] / z2);
        let bc = b[4] / 2.0;
        let tap = if b[8] == 0.0 { 1.0 } else { b[8] };
        for (dir, (i, j)) in [(f, t), (t, f)].into_iter().enumerate() {
            let (vi, vj) = (mag[i], mag[j]);
            let th = ang[i] - ang[j];
            let (sn, cs) = th.sin_cos();
            // p = g vi^2 - vi vj (g cos + s sin) / tap, and likewise q.
            let a = (g * cs + s * sn) / tap;
            let c = (g * sn - s * cs) / tap;
            let (kp, kq) = (2 * dir, 2 * dir + 1);
            let (p, q) = (flow(l, kp), flow(l, kq));
            let dp = [
                (p, 1.0),
                (va(i), -vi * vj * c),
                (va(j), vi * vj * c),
                (vm(i), -2.0 * g * vi + vj * a),
                (vm(j), vi * a),
            ];
            let dq = [
                (q, 1.0),
                (va(i), vi * vj * a),
                (va(j), -vi * vj * a),
                (vm(i), 2.0 * (s + bc) * vi + vj * c),
                (vm(j), vi * c),
            ];
            row_clique(&dp, rng.log_uniform(1.0, 4.0));
            row_clique(&dq, rng.log_uniform(1.0, 4.0));
            let (fp, fq) = (rng.unit() - 0.5, rng.unit() - 0.5);
            row_clique(&[(p, 2.0 * fp), (q, 2.0 * fq)], rng.log_uniform(-3.0, 1.0));
            p_row[i].push((p, 1.0));
            q_row[i].push((q, 1.0));
        }
    }
    for (g, row) in gens.iter().enumerate() {
        let i = at(row[0])?;
        p_row[i].push((pg(g), -1.0));
        q_row[i].push((qg(g), -1.0));
    }
    for (i, b) in bus.iter().enumerate() {
        p_row[i].push((vm(i), 2.0 * b[4] / 100.0 * mag[i]));
        q_row[i].push((vm(i), -2.0 * b[5] / 100.0 * mag[i]));
        row_clique(&p_row[i], rng.log_uniform(1.0, 4.0));
        row_clique(&q_row[i], rng.log_uniform(1.0, 4.0));
    }

    if full {
        return Ok(CscMatrix::from_triplets(dim, &ri, &ci, &vv)?);
    }
    let mut k = CscMatrix::from_triplets(n, &ri, &ci, &vv)?;
    let mut diag = vec![0.0f64; n];
    for (j, d) in diag.iter_mut().enumerate() {
        for e in k.col_ptr[j]..k.col_ptr[j + 1] {
            if k.row_idx[e] == j {
                *d = 1.0 / k.values[e].sqrt();
            }
        }
    }
    for j in 0..n {
        for e in k.col_ptr[j]..k.col_ptr[j + 1] {
            let i = k.row_idx[e];
            k.values[e] = if i == j {
                1.0
            } else {
                k.values[e] * diag[i] * diag[j]
            };
        }
    }
    Ok(k)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn solver() -> Solver {
    let on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
    let mut sn = SupernodeParams::default();
    if let Some(k) = feral::env::usize_var("B271_NEMIN") {
        sn.nemin = k;
    }
    let mut np = NumericParams::default();
    np.bk.pivot_threshold = 1e-8;
    let mut s = Solver::with_params(np, sn)
        .with_parallel(false)
        .with_scaling(ScalingStrategy::Identity);
    if on("B271_FMA") {
        s = s.with_fma(true);
    }
    if on("B271_SQD") {
        s = s.with_sqd_mode(true);
    }
    s
}

fn factor(s: &mut Solver, k: &CscMatrix) -> Result<(), AnyError> {
    match s.factor(k, None) {
        FactorStatus::Success => Ok(()),
        other => Err(format!("factor: {other:?}").into()),
    }
}

/// FNV-1a over every stored `L` and `D` bit, in storage order.
fn digest(s: &Solver) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    if let Some(f) = s.factors() {
        for node in &f.node_factors {
            let ff = &node.frontal_factors;
            for x in ff.l.iter().chain(&ff.d_diag).chain(&ff.d_subdiag) {
                h = (h ^ x.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

/// `k` with every diagonal entry replaced by one that dominates its row, of
/// the same sign: any order of 1x1 pivots works, as `sqd_mode` needs.
fn dominant(k: &CscMatrix) -> CscMatrix {
    let mut k = k.clone();
    let mut sum = vec![1.0; k.n];
    let mut diag = vec![usize::MAX; k.n];
    for j in 0..k.n {
        for p in k.col_ptr[j]..k.col_ptr[j + 1] {
            let i = k.row_idx[p];
            if i == j {
                diag[j] = p;
            } else {
                sum[i] += k.values[p].abs();
                sum[j] += k.values[p].abs();
            }
        }
    }
    for (p, sum) in diag.into_iter().zip(sum) {
        if let Some(v) = k.values.get_mut(p) {
            *v = sum.copysign(*v);
        }
    }
    k
}

/// One line per matrix and option set: inertia, status and the digest of a
/// cold and a warm factorization (the warm one takes the recycling paths).
/// Most matrices violate the `sqd_mode` contract, which compares the errors;
/// `dominant` ones do not (unless a diagonal entry is not stored). The parallel
/// driver reports the violation of whichever front fails first, so
/// `sqd-parallel` can differ from run to run. `B271_SET=<name>` runs one set.
fn digests(paths: &[String]) {
    let only = std::env::var("B271_SET").ok();
    let wanted = |name: &str| only.as_deref().is_none_or(|o| o == name);
    for path in paths {
        let k = match feral::read_mtx(std::path::Path::new(path)).and_then(|m| m.to_csc()) {
            Ok(k) => k,
            Err(e) => {
                println!("{path} unreadable: {e:?}");
                continue;
            }
        };
        for (name, fma, u, parallel) in [
            ("default", false, None, false),
            ("parallel", false, None, true),
            ("fma", true, None, false),
            ("u=0.01", false, Some(0.01), false),
            ("u=0", false, Some(0.0), false),
        ] {
            if !wanted(name) {
                continue;
            }
            let mut np = NumericParams::default();
            if let Some(u) = u {
                np.bk.pivot_threshold = u;
            }
            let mut s = Solver::with_params(np, SupernodeParams::default())
                .with_parallel(parallel)
                .with_fma(fma);
            print!("{path} {name}");
            for _ in 0..2 {
                let st = s.factor(&k, None);
                print!(" {st:?} {:?} {:016x}", s.inertia(), digest(&s));
            }
            println!();
        }
        let dominant = dominant(&k);
        for (name, k, fma, parallel) in [
            ("sqd", &k, false, false),
            ("sqd-dominant", &dominant, false, false),
            ("sqd-dominant-fma", &dominant, true, false),
            ("sqd-parallel", &k, false, true),
        ] {
            if !wanted(name) || (only.is_none() && name == "sqd-parallel") {
                continue;
            }
            let mut s = Solver::new()
                .with_sqd_mode(true)
                .with_parallel(parallel)
                .with_fma(fma);
            print!("{path} {name}");
            for _ in 0..2 {
                let st = s.factor(k, None);
                print!(" {st:?} {:?} {:016x}", s.inertia(), digest(&s));
            }
            println!();
        }
    }
}

fn mix(h: u64, v: &[f64]) -> u64 {
    v.iter()
        .fold(h, |h, x| (h ^ x.to_bits()).wrapping_mul(0x0100_0000_01b3))
}

/// A right-hand side with entries of different size and sign.
fn some_rhs(n: usize, nrhs: usize) -> Vec<f64> {
    let mut rng = Lcg(7);
    (0..n * nrhs)
        .map(|_| (rng.unit() - 0.5) * rng.log_uniform(-3.0, 3.0))
        .collect()
}

/// Digest of the solution from every solve path, for the factor `s` holds.
fn solve_digests(s: &Solver, k: &CscMatrix) -> String {
    use feral::numeric::solve::{
        solve_sparse_cb, solve_sparse_many, solve_sparse_many_refined, solve_sparse_refined_auto,
        solve_sparse_refined_cb,
    };
    let Some(f) = s.factors() else {
        return "no factor".into();
    };
    let b = some_rhs(k.n, 9);
    let one = &b[..k.n];
    let mut out = String::new();
    let mut add = |name: &str, x: Result<Vec<f64>, feral::FeralError>| {
        out += &match x {
            Ok(x) => format!(" {name}={:016x}", mix(0xcbf2_9ce4_8422_2325, &x)),
            Err(e) => format!(" {name}={e:?}"),
        };
    };
    add("single", s.solve(one));
    add("cb", solve_sparse_cb(f, one, false));
    add("cb-par", solve_sparse_cb(f, one, true));
    for nrhs in [1, 3, 9] {
        let b = &b[..k.n * nrhs];
        add(&format!("many{nrhs}"), solve_sparse_many(f, b, nrhs));
    }
    add("many9-refined", solve_sparse_many_refined(k, f, &b, 9));
    add("refined", s.solve_refined(k, one));
    add("refined-cb", solve_sparse_refined_cb(k, f, one, true));
    add("refined-auto", solve_sparse_refined_auto(k, f, one, true));
    out
}

/// `grid:<k>` is the 5-point matrix of a `k x k` grid, anything else a file.
fn read(path: &str) -> Result<CscMatrix, feral::FeralError> {
    if let Some(k) = path.strip_prefix("grid:").and_then(|k| k.parse().ok()) {
        let k: usize = k;
        let (mut ri, mut ci, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for c in 0..k * k {
            for (r, x, there) in [
                (c, 4.1, true),
                (c + 1, -1.0, c % k + 1 < k),
                (c + k, -1.0, c + k < k * k),
            ] {
                if there {
                    ri.push(r);
                    ci.push(c);
                    v.push(x);
                }
            }
        }
        return CscMatrix::from_triplets(k * k, &ri, &ci, &v);
    }
    feral::read_mtx(std::path::Path::new(path)).and_then(|m| m.to_csc())
}

fn solves(paths: &[String]) {
    for path in paths {
        let Ok(k) = read(path) else { continue };
        for (name, u) in [("default", None), ("u=0.01", Some(0.01))] {
            let mut np = NumericParams::default();
            if let Some(u) = u {
                np.bk.pivot_threshold = u;
            }
            let mut s = Solver::with_params(np, SupernodeParams::default()).with_parallel(false);
            s.factor(&k, None);
            println!("{path} {name}{}", solve_digests(&s, &k));
        }
    }
}

/// Best time of a single solve and of nine at once, about 60 ms per matrix.
fn solve_times(paths: &[String]) -> Result<(), AnyError> {
    for path in paths {
        let Ok(k) = read(path) else { continue };
        let mut s = Solver::new().with_parallel(false);
        s.factor(&k, None);
        let Some(f) = s.factors() else { continue };
        let b = some_rhs(k.n, 9);
        let mut x = vec![0.0; k.n];
        let mut best = [f64::INFINITY; 2];
        for (which, best) in best.iter_mut().enumerate() {
            let start = Instant::now();
            while start.elapsed().as_millis() < 30 {
                let t = Instant::now();
                if which == 0 {
                    s.solve_into(&b[..k.n], &mut x)?;
                } else {
                    std::hint::black_box(feral::numeric::solve::solve_sparse_many(f, &b, 9)?);
                }
                *best = best.min(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        let kb: usize = f
            .node_factors
            .iter()
            .map(|d| d.frontal_factors.l.len())
            .sum();
        println!(
            "{path} {} {:.3} {:.3} l_kb={}",
            k.n,
            best[0],
            best[1],
            kb * 8 / 1024
        );
    }
    Ok(())
}

/// Time each solve path on the case matrix, interleaved.
fn solve_paths(s: &Solver, k: &CscMatrix, reps: usize) -> Result<(), AnyError> {
    use feral::numeric::solve::{solve_sparse_cb, solve_sparse_many};
    let f = s.factors().ok_or("no factor")?;
    let b = some_rhs(k.n, 9);
    let one = &b[..k.n];
    let mut x = vec![0.0; k.n];
    let names = ["single", "cb", "cb-par", "refined", "many3", "many9"];
    let mut t = vec![Vec::new(); names.len()];
    for _ in 0..reps {
        for (which, t) in t.iter_mut().enumerate() {
            let start = Instant::now();
            match which {
                0 => s.solve_into(one, &mut x)?,
                1 | 2 => x = solve_sparse_cb(f, one, which == 2)?,
                3 => x = s.solve_refined(k, one)?,
                _ => {
                    let nrhs = if which == 4 { 3 } else { 9 };
                    std::hint::black_box(solve_sparse_many(f, &b[..k.n * nrhs], nrhs)?);
                }
            }
            t.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    for (name, t) in names.iter().zip(&mut t) {
        let mid = median(t);
        println!("solve {name}: median={mid:.1} min={:.1}", t[0]);
    }
    println!("solutions{}", solve_digests(s, k));
    Ok(())
}

fn main() -> Result<(), AnyError> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("digests") => {
            digests(&args[2..]);
            return Ok(());
        }
        Some("solves") => {
            solves(&args[2..]);
            return Ok(());
        }
        Some("solvetime") => return solve_times(&args[2..]),
        _ => {}
    }
    let (Some(path), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err(
            "usage: bench_271_condensed_acopf <case.m> time|profile|phases|shapes|once|solve|dump [arg], or digests|solves|solvetime <a.mtx>...".into(),
        );
    };
    let k = condensed_kkt(path)?;
    println!("n={} nnz_lower={}", k.n, k.row_idx.len());
    if mode == "dump" {
        let out = args.get(3).ok_or("dump needs a path")?;
        let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
        w.write_all(&(k.n as i64).to_le_bytes())?;
        w.write_all(&(k.row_idx.len() as i64).to_le_bytes())?;
        for p in k.col_ptr.iter().chain(k.row_idx.iter()) {
            w.write_all(&i32::try_from(*p)?.to_le_bytes())?;
        }
        for v in &k.values {
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()?;
        return Ok(());
    }
    let reps: usize = args.get(3).and_then(|r| r.parse().ok()).unwrap_or(8);
    let mut s = solver().with_profiling(mode == "profile");
    let t0 = Instant::now();
    factor(&mut s, &k)?;
    println!("first_factor_ms={:.1}", t0.elapsed().as_secs_f64() * 1e3);
    if let (Some(f), Some(sy)) = (s.factors(), s.symbolic()) {
        let mut sq = 0.0f64;
        let (mut fronts, mut widest) = (0usize, 0usize);
        for nd in &f.node_factors {
            fronts += 1;
            widest = widest.max(nd.nrow);
            sq += (0..nd.nelim)
                .map(|j| ((nd.nrow - j) as f64).powi(2))
                .sum::<f64>();
        }
        if mode == "shapes" {
            println!("rows      fronts   flop%  mean_rows  mean_piv  p50_piv  p90_piv  max_piv");
            for (lo, hi) in [
                (1, 8),
                (9, 16),
                (17, 32),
                (33, 64),
                (65, 128),
                (129, 256),
                (257, 9999),
            ] {
                let mut piv = Vec::new();
                let (mut rows, mut w) = (0usize, 0.0f64);
                for nd in f
                    .node_factors
                    .iter()
                    .filter(|d| (lo..=hi).contains(&d.nrow))
                {
                    piv.push(nd.nelim);
                    rows += nd.nrow;
                    w += (0..nd.nelim)
                        .map(|j| ((nd.nrow - j) as f64).powi(2))
                        .sum::<f64>();
                }
                piv.sort_unstable();
                let c = piv.len().max(1);
                println!(
                    "{lo:>4}-{hi:<5}{:>7}{:>8.1}{:>11.1}{:>10.1}{:>9}{:>9}{:>9}",
                    piv.len(),
                    100.0 * w / sq,
                    rows as f64 / c as f64,
                    piv.iter().sum::<usize>() as f64 / c as f64,
                    piv.get(c / 2).copied().unwrap_or(0),
                    piv.get(c * 9 / 10).copied().unwrap_or(0),
                    piv.last().copied().unwrap_or(0)
                );
            }
            return Ok(());
        }
        println!(
            "supernodes={fronts} max_front={widest} nnz_l={} sum_sq={:.3}G inertia={:?}",
            sy.factor_nnz,
            sq / 1e9,
            s.inertia()
        );
    }
    // The second call builds the permute cache; the ones after it are warm.
    factor(&mut s, &k)?;
    if mode == "phases" {
        phase_timing::reset();
        panel_diag::reset();
        PHASE_TIMING_ENABLED.store(true, Relaxed);
        PANEL_DIAG_ENABLED.store(true, Relaxed);
    }
    let mut t_factor = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        factor(&mut s, &k)?;
        t_factor.push(t.elapsed().as_secs_f64() * 1e3);
    }
    if mode == "once" {
        return Ok(());
    }
    if mode == "solve" {
        return solve_paths(&s, &k, reps);
    }
    if mode == "phases" {
        let ms = |ns: u64| ns as f64 / 1e6 / reps as f64;
        let (asm, dense, panel, schur, tail) = phase_timing::snapshot();
        let (rows, scatter, extadd, lext, cext) = phase_timing::snapshot_detail();
        println!(
            "ms per refactor: assembly={:.1} (rows={:.1} scatter={:.1} extend_add={:.1})",
            ms(asm),
            ms(rows),
            ms(scatter),
            ms(extadd)
        );
        println!(
            "  dense={:.1} (panel={:.1} schur={:.1} tail={:.1} l_extract={:.1} cb_extract={:.1})",
            ms(dense),
            ms(panel),
            ms(schur),
            ms(tail),
            ms(lext),
            ms(cext)
        );
        for (name, count) in panel_diag::snapshot() {
            if count > 0 {
                println!("  {name}: {}", count / reps as u64);
            }
        }
    }
    println!(
        "refactor_ms median={:.1} min={:.1}",
        median(&mut t_factor),
        t_factor[0]
    );
    if mode == "profile" {
        if let Some(r) = s.profile_report() {
            println!("{r:#?}");
        }
        return Ok(());
    }
    let ones = vec![1.0; k.n];
    let mut b = vec![0.0; k.n];
    k.symv(&ones, &mut b);
    let mut x = vec![0.0; k.n];
    let mut t_solve = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        s.solve_into(&b, &mut x)?;
        t_solve.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let err = x.iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
    println!(
        "solve_ms median={:.1} min={:.1} max_err={err:.2e} digest={:016x}",
        median(&mut t_solve),
        t_solve[0],
        digest(&s)
    );
    Ok(())
}
