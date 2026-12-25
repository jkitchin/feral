//! Issue #267: cost of assembling contribution blocks into parent fronts.
//!
//! Usage: diag_extend_add <reps> <seq|par|phase|shape> <matrix.mtx>...
//!
//! - `seq` / `par`: warm refactor times (ms) of one `Solver`, one line per
//!   call, for pairing against another build of this binary.
//! - `phase`: share of the sequential warm factorization spent in assembly
//!   and in extend-add (`phase_timing`; the clock reads themselves weigh on
//!   tiny fronts, so compare builds, not absolute shares).
//! - `shape`: block and row-list sizes, and a digest of the whole factor.

use feral::dense::factor::{phase_timing, PHASE_TIMING_ENABLED};
use feral::numeric::factorize::SparseFactors;
use feral::{read_mtx, CscMatrix, FactorStatus, NumericParams, Solver};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// FNV-1a over every index and value bit of the factor.
fn digest(f: &SparseFactors) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |x: u64| h = (h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
    for nf in &f.node_factors {
        let ff = &nf.frontal_factors;
        for k in [nf.first_col, nf.ncol, nf.nelim, nf.n_delayed_in, nf.nrow] {
            eat(k as u64);
        }
        nf.row_indices.iter().for_each(|&r| eat(u64::from(r)));
        ff.perm.iter().for_each(|&r| eat(u64::from(r)));
        for v in [&ff.l, &ff.d_diag, &ff.d_subdiag] {
            v.iter().for_each(|x| eat(x.to_bits()));
        }
    }
    h
}

fn warm_solver(a: &CscMatrix, parallel: bool) -> Solver {
    let mut s =
        Solver::with_params(NumericParams::default(), Default::default()).with_parallel(parallel);
    // Cold analysis, then the first pattern-reusing call, which builds the
    // permute cache.
    for _ in 0..2 {
        let status = s.factor(a, None);
        assert!(matches!(status, FactorStatus::Success), "{status:?}");
    }
    s
}

fn main() {
    let mut args = std::env::args().skip(1);
    let reps: usize = args.next().and_then(|s| s.parse().ok()).expect("reps");
    let mode = args.next().expect("mode");
    for path in args {
        let a = read_mtx(std::path::Path::new(&path))
            .and_then(|m| m.to_csc())
            .expect("read");
        let name = path.rsplit('/').next().unwrap_or(&path);
        let mut s = warm_solver(&a, mode == "par");
        match mode.as_str() {
            "seq" | "par" => {
                for _ in 0..reps {
                    let t = Instant::now();
                    let _ = s.factor(&a, None);
                    println!("{name} {:.4}", t.elapsed().as_secs_f64() * 1e3);
                }
            }
            "phase" => {
                PHASE_TIMING_ENABLED.store(true, Relaxed);
                let mut rows = Vec::new();
                for _ in 0..reps {
                    phase_timing::reset();
                    let t = Instant::now();
                    let _ = s.factor(&a, None);
                    let total = t.elapsed().as_nanos() as f64;
                    let (assembly, ..) = phase_timing::snapshot();
                    let (_, scatter, extend, ..) = phase_timing::snapshot_detail();
                    rows.push([extend, scatter, assembly].map(|x| (x as f64 / 1e6, x as f64)));
                    let last = rows.len() - 1;
                    for c in &mut rows[last] {
                        c.1 *= 100.0 / total;
                    }
                }
                PHASE_TIMING_ENABLED.store(false, Relaxed);
                rows.sort_by(|x, y| x[0].0.total_cmp(&y[0].0));
                let m = rows[reps / 2];
                println!(
                    "{name} extend-add {:.3} ms ({:.2}%) scatter {:.3} ms ({:.2}%) assembly {:.3} ms ({:.2}%)",
                    m[0].0, m[0].1, m[1].0, m[1].1, m[2].0, m[2].1
                );
            }
            "shape" => {
                let sym = s.symbolic().expect("analysis");
                let f = s.factors().expect("factor");
                let (mut rows, mut entries, mut delayed) = (0usize, 0usize, 0usize);
                for sn in &sym.supernodes {
                    let c = sn.nrow - sn.ncol;
                    rows += c;
                    entries += c * (c + 1) / 2;
                }
                for nf in &f.node_factors {
                    delayed += usize::from(nf.n_delayed_in > 0);
                }
                println!(
                    "{name} n={} supernodes={} block-rows={rows} block-entries={entries} \
                     delayed-fronts={delayed} digest={:016x}",
                    a.n,
                    sym.supernodes.len(),
                    digest(f)
                );
            }
            other => panic!("unknown mode {other}"),
        }
    }
}
