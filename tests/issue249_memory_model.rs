//! Issue #249: `WorkEstimate::peak_bytes` (sequential) and
//! `WorkEstimate::peak_bytes_parallel` must bound what `Solver::factor`
//! really allocates, on the first call and on later ones, and the
//! stored-factor terms must equal what the numeric phase really keeps.
//!
//! The oracle is the process's own heap: a counting global allocator
//! (this test binary's only allocator) records the high-water of live
//! heap bytes during a few `Solver::factor` calls. It is external to the model —
//! the model is computed from the analysis alone, before any numeric
//! allocation. Everything runs in a single `#[test]` so no other test
//! thread allocates while a peak is being measured.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use feral::scaling::ScalingStrategy;
use feral::symbolic::OrderingMethod;
use feral::{CscMatrix, FactorStatus, Solver};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Allocations of at least this many bytes pause for 2 ms, so that every
/// worker of a pool comes to hold its buffers at the same time, whatever
/// the number of cores. Off by default.
static PAUSE_FROM: AtomicUsize = AtomicUsize::new(usize::MAX);

fn add(sz: usize) {
    let now = LIVE.fetch_add(sz, Ordering::Relaxed) + sz;
    PEAK.fetch_max(now, Ordering::Relaxed);
    if sz >= PAUSE_FROM.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

// SAFETY: every method forwards to `System` with the caller's layout
// unchanged; the counters are bookkeeping only and never touch memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: forwarded with the caller's valid layout.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: forwarded with the caller's valid layout.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: `p` came from `System` with layout `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `p` came from `System` with `l`.
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                add(new - l.size());
            } else {
                LIVE.fetch_sub(l.size() - new, Ordering::Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// 5-point Laplacian on a `k × k` grid, lower triangle (SPD).
fn grid(k: usize) -> CscMatrix {
    let n = k * k;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        r.push(j);
        c.push(j);
        v.push(4.0);
        if j % k + 1 < k {
            r.push(j + 1);
            c.push(j);
            v.push(-1.0);
        }
        if j + k < n {
            r.push(j + k);
            c.push(j);
            v.push(-1.0);
        }
    }
    CscMatrix::from_triplets(n, &r, &c, &v).expect("grid")
}

/// IPM-style KKT `[[I, Aᵀ], [A, -1e-8 I]]` with `A` the horizontal-edge
/// difference operator of a `k × k` grid (each row `x_i - x_{i+1}`),
/// lower triangle. Quasidefinite: inertia `(k², rows, 0)`.
fn kkt(k: usize) -> (CscMatrix, usize, usize) {
    let nv = k * k;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..nv {
        r.push(j);
        c.push(j);
        v.push(1.0);
    }
    let mut m = 0;
    for j in 0..nv {
        if j % k + 1 < k {
            let row = nv + m;
            r.extend([row, row]);
            c.extend([j, j + 1]);
            v.extend([1.0, -1.0]);
            // Couple each constraint to the variable one grid row below,
            // so the graph is two-dimensional and the tree is wide.
            if j + k < nv {
                r.push(row);
                c.push(j + k);
                v.push(0.5);
            }
            m += 1;
        }
    }
    for i in 0..m {
        r.push(nv + i);
        c.push(nv + i);
        v.push(-1e-8);
    }
    let n = nv + m;
    (CscMatrix::from_triplets(n, &r, &c, &v).expect("kkt"), nv, m)
}

/// Diagonally dominant matrix of order `n` with the given off-diagonal
/// pairs `(i, j)`, `i < j`.
fn from_pairs(n: usize, pairs: impl Iterator<Item = (usize, usize)>) -> CscMatrix {
    let (mut r, mut c): (Vec<_>, Vec<_>) = ((0..n).collect(), (0..n).collect());
    let mut v = vec![40.0; n];
    for (i, j) in pairs {
        r.push(j);
        c.push(i);
        v.push(-1.0);
    }
    CscMatrix::from_triplets(n, &r, &c, &v).expect("pairs")
}

/// Band of half-width `b`.
fn band(n: usize, b: usize) -> CscMatrix {
    from_pairs(
        n,
        (0..n).flat_map(move |i| (i + 1..(i + b + 1).min(n)).map(move |j| (i, j))),
    )
}

/// Mostly matrices whose factor is so sparse that the peak is not in the numeric
/// phase proper: the analysis's own working arrays (tridiagonal, tree,
/// METIS on a band), the triplet rebuild of the first value permutation
/// (band), or tiny fronts by the thousand (diagonal, arrow). And one dense
/// matrix, where the nested-dissection orderings' own scratch decides.
fn off_numeric_peaks() -> Vec<(&'static str, CscMatrix)> {
    let n = 10_000;
    vec![
        ("diagonal", band(n, 0)),
        ("tridiagonal", band(n, 1)),
        (
            "binary tree",
            from_pairs(n, (1..n).map(|i| ((i - 1) / 2, i))),
        ),
        ("band 6", band(n, 6)),
        ("band 20", band(n / 2, 20)),
        ("arrow", from_pairs(n / 4, (1..n / 4).map(|i| (0, i)))),
        ("dense", band(300, 299)),
    ]
}

/// One component of order `n` that fills in to a front of about `n / 2`
/// rows, with 40 small grids hanging off it, ordered as numbered. The tree
/// branches, so a parallel `Solver` enters the parallel driver, but it has
/// a single task: the driver runs the sequential path and splits the wide
/// front's trailing updates across the pool.
fn one_wide_front(n: usize) -> CscMatrix {
    const G: usize = 6;
    let base = 40 * G * G;
    let mut pairs = std::collections::BTreeSet::new();
    for p in 0..40 {
        let o = p * G * G;
        for i in 0..G * G {
            if i % G + 1 < G {
                pairs.insert((o + i, o + i + 1));
            }
            if i + G < G * G {
                pairs.insert((o + i, o + i + G));
            }
        }
        pairs.insert((o + G * G - 1, base + n - 1 - p));
    }
    // A cycle plus two random chords per vertex (Knuth's MMIX LCG).
    let mut s = 7u64;
    for i in 0..n {
        let mut link = |j: usize| {
            if i != j {
                pairs.insert((base + i.min(j), base + i.max(j)));
            }
        };
        link((i + 1) % n);
        for _ in 0..2 {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            link((s >> 33) as usize % n);
        }
    }
    from_pairs(base + n, pairs.into_iter())
}

/// Separate dense blocks of the given even orders. Rows `2i` and `2i + 1`
/// have zero diagonals and a dominant coupling, so every pivot is 2×2 and
/// none is delayed.
fn dense_pairs(orders: &[usize]) -> CscMatrix {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let mut at = 0;
    for &o in orders {
        for j in 0..o {
            for i in j..o {
                r.push(at + i);
                c.push(at + j);
                v.push(match (i == j, i / 2 == j / 2) {
                    (true, _) => 0.0,
                    (_, true) => 4.0 * o as f64,
                    _ => 1.0 + 0.1 * ((3 * i + j) % 5) as f64,
                });
            }
        }
        at += o;
    }
    CscMatrix::from_triplets(at, &r, &c, &v).expect("dense pairs")
}

/// Wait until no thread is still allocating or freeing. Dropping a rayon
/// pool does not join its workers, so the pool of an earlier `Solver` can be
/// freed during the next measurement and hide as many bytes of its peak.
fn settle() {
    let (mut last, mut calm) = (LIVE.load(Ordering::Relaxed), 0);
    while calm < 5 {
        std::thread::sleep(std::time::Duration::from_millis(1));
        let now = LIVE.load(Ordering::Relaxed);
        calm = if now == last { calm + 1 } else { 0 };
        last = now;
    }
}

/// Factor three times with a fresh `Solver`, returning the peak heap bytes
/// of the first call and of the repeats, both above the level before the
/// first call, and the solver. A repeat runs with the previous factor's
/// buffers and the caches of the calls before it, and the last one with
/// other values.
fn measure(m: &CscMatrix, method: OrderingMethod, parallel: bool) -> (usize, usize, Solver) {
    let s = Solver::new().with_ordering(method).with_parallel(parallel);
    measure_with(m, s)
}

fn measure_with(m: &CscMatrix, mut s: Solver) -> (usize, usize, Solver) {
    let mut other = m.clone();
    for (k, v) in other.values.iter_mut().enumerate() {
        *v *= 1.0 + 0.01 * (k % 7) as f64;
    }
    settle();
    let base = LIVE.load(Ordering::Relaxed);
    let mut peak = |m: &CscMatrix| {
        PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
        let st = s.factor(m, None);
        assert!(matches!(st, FactorStatus::Success), "factor: {st:?}");
        PEAK.load(Ordering::Relaxed) - base
    };
    let first = peak(m);
    let repeat = peak(m).max(peak(&other));
    (first, repeat, s)
}

#[test]
fn predicted_peak_bounds_the_measured_heap_and_stored_terms_are_exact() {
    let (kkt_m, nv, nc) = kkt(70);
    let cases: Vec<(&str, CscMatrix, OrderingMethod)> = vec![
        ("grid120/amd", grid(120), OrderingMethod::Amd),
        ("grid120/metis", grid(120), OrderingMethod::MetisND),
        ("kkt70/amf", kkt_m, OrderingMethod::Amf),
    ];
    let threads = rayon::current_num_threads();
    for (name, m, method) in &cases {
        // Sequential driver.
        let (first, repeat, s) = measure(m, method.clone(), false);
        let measured = first.max(repeat);
        let e = s.work_estimate().expect("estimate");
        let f = s.factors().expect("factors");
        if name.starts_with("kkt") {
            let inertia = s.inertia().expect("inertia");
            assert_eq!((inertia.positive, inertia.negative), (nv, nc), "{name}");
        }
        // Stored terms against the factor the numeric phase kept. Any
        // delayed pivot moves columns between fronts and is outside the
        // model, so only check exactness when there were none.
        let delayed: usize = f.node_factors.iter().map(|nf| nf.n_delayed_in).sum();
        if delayed == 0 {
            let values: usize = f
                .node_factors
                .iter()
                .map(|nf| nf.frontal_factors.l.len() * 8)
                .sum();
            assert_eq!(e.factor_stored_bytes, values, "{name}: stored values");
            let index: usize = f
                .node_factors
                .iter()
                .map(|nf| {
                    let ff = &nf.frontal_factors;
                    std::mem::size_of_val(nf.row_indices.as_slice())
                        + std::mem::size_of_val(ff.perm.as_slice())
                        + std::mem::size_of_val(ff.perm_inv.as_slice())
                        + (ff.d_diag.len() + ff.d_subdiag.len()) * 8
                        + std::mem::size_of::<feral::numeric::factorize::NodeFactors>()
                })
                .sum();
            assert_eq!(e.factor_index_bytes, index, "{name}: per-node index data");
        }
        assert!(
            e.peak_bytes >= measured,
            "{name}: sequential peak_bytes {} below measured {}",
            e.peak_bytes,
            measured
        );
        eprintln!("{name}: seq measured {measured} predicted {} old {} ratio {:.2} old-ratio {:.2} delayed {delayed}", e.peak_bytes, e.factor_bytes + e.peak_contrib_bytes, e.peak_bytes as f64 / measured as f64, (e.factor_bytes + e.peak_contrib_bytes) as f64 / measured as f64);
        // And not so loose it is useless: within 2x of the real peak.
        assert!(
            e.peak_bytes <= 2 * measured,
            "{name}: sequential peak_bytes {} over 2x measured {}",
            e.peak_bytes,
            measured
        );

        // Parallel driver, the Solver's own pool size.
        let (first, repeat, s) = measure(m, method.clone(), true);
        let measured_par = first.max(repeat);
        let e = s.work_estimate().expect("estimate");
        let predicted = e.peak_bytes_parallel(threads);
        assert!(
            predicted >= measured_par,
            "{name}: peak_bytes_parallel({threads}) {predicted} below measured {measured_par} \
             (frontier {:?})",
            e.parallel_frontier_bytes
        );
        eprintln!(
            "{name}: par measured {measured_par} predicted {predicted} ratio {:.2} frontier {:?}",
            predicted as f64 / measured_par as f64,
            e.parallel_frontier_bytes
        );
        assert!(predicted >= e.peak_bytes);
    }

    // Issue #268 review: the bound where the peak of a first call is not in
    // the numeric phase. Collected before asserting, so one run reports
    // every case.
    let mut bad = Vec::new();
    for (name, m) in &off_numeric_peaks() {
        for method in [
            OrderingMethod::Auto,
            OrderingMethod::Amd,
            OrderingMethod::Amf,
            OrderingMethod::MetisND,
            OrderingMethod::ScotchND,
            OrderingMethod::KahipND,
            OrderingMethod::AutoRace,
        ] {
            for parallel in [false, true] {
                let (first, repeat, s) = measure(m, method.clone(), parallel);
                let measured = first.max(repeat);
                let e = s.work_estimate().expect("estimate");
                let predicted = if parallel {
                    e.peak_bytes_parallel(threads)
                } else {
                    e.peak_bytes
                };
                let ratio = predicted as f64 / measured as f64;
                let line = format!(
                    "{name}/{method:?} parallel={parallel}: predicted {predicted} \
                     measured {measured} (first {first}, repeat {repeat}) ratio {ratio:.2}"
                );
                eprintln!("{line}");
                if ratio < 1.0 || (!parallel && ratio > 2.0) {
                    bad.push(line);
                }
            }
        }
    }
    // A cached MC64 scaling is held on top, in several copies.
    for (name, m) in &off_numeric_peaks() {
        let s = Solver::new()
            .with_parallel(false)
            .with_scaling(ScalingStrategy::Mc64Symmetric);
        let (first, repeat, s) = measure_with(m, s);
        let predicted = s.work_estimate().expect("estimate").peak_bytes;
        if predicted < first.max(repeat) {
            bad.push(format!(
                "{name}/mc64: predicted {predicted} first {first} repeat {repeat}"
            ));
        }
    }
    // The dense kernel's pack buffers (review of PR #272). Fronts that grow
    // by a few rows make each pooled buffer double; a wide front split
    // across the pool packs once more per running chunk.
    let natural = |m: &CscMatrix| OrderingMethod::External((0..m.n).collect());
    let growing = dense_pairs(&[600, 608, 616]);
    let wide = one_wide_front(1000);
    for (name, m, threads) in [
        ("growing fronts", &growing, None),
        ("one wide front", &wide, Some(1)),
        ("one wide front", &wide, Some(4)),
        ("one wide front", &wide, Some(40)),
    ] {
        let s = Solver::new()
            .with_ordering(natural(m))
            .with_parallel(threads.is_some())
            .with_num_threads(threads.unwrap_or(1));
        PAUSE_FROM.store(30_000, Ordering::Relaxed);
        let (first, repeat, s) = measure_with(m, s);
        PAUSE_FROM.store(usize::MAX, Ordering::Relaxed);
        let delayed: usize = s
            .factors()
            .map_or(1, |f| f.node_factors.iter().map(|nf| nf.n_delayed_in).sum());
        assert_eq!(delayed, 0, "{name}: the model assumes no delayed pivots");
        let e = s.work_estimate().expect("estimate");
        let predicted = threads.map_or(e.peak_bytes, |t| e.peak_bytes_parallel(t));
        let measured = first.max(repeat);
        let line = format!(
            "{name}, threads {threads:?}: predicted {predicted} measured {measured} \
             (first {first}, repeat {repeat}) ratio {:.4} frontier {:?}",
            predicted as f64 / measured as f64,
            e.parallel_frontier_bytes
        );
        eprintln!("{line}");
        if predicted < measured {
            bad.push(line);
        }
    }
    assert!(bad.is_empty(), "outside [1, 2]x:\n{}", bad.join("\n"));
}
