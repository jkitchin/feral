//! Issue #267: a contribution block whose child delayed no pivots carries no
//! row list of its own, because its rows are the trailing part of the
//! child's static rows. So a warm refactorization allocates nothing the size
//! of an index list per front.
//!
//! The oracle is a counting global allocator (this binary's only one), which
//! knows nothing about the solver. One `#[test]`, so that no other thread
//! allocates while a call is measured.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use feral::numeric::factorize::NumericParams;
use feral::{CscMatrix, FactorStatus, Solver};

struct Counting;
/// Allocations with 4-byte alignment. Today only `u32` index arrays ask for
/// it in a warm refactorization. The count cannot tell them from another
/// 4-byte type: a per-front `Vec<f32>` or `Vec<(u32, u32)>` would fail this
/// test too, without a row list being involved.
static U32_ALLOCS: AtomicUsize = AtomicUsize::new(0);

fn count(l: Layout) {
    if l.align() == std::mem::align_of::<u32>() {
        U32_ALLOCS.fetch_add(1, Relaxed);
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged; the counter never touches memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count(l);
        // SAFETY: forwarded with the caller's valid layout.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from `System` with layout `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        count(l);
        // SAFETY: forwarded unchanged; `p` came from `System` with `l`.
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// 5-point Laplacian on a `k x k` grid, lower triangle (SPD: no delays).
fn grid(k: usize) -> CscMatrix {
    let n = k * k;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        let right = (j % k + 1 < k).then_some((j + 1, -1.0));
        let down = (j + k < n).then_some((j + k, -1.0));
        for (i, x) in [Some((j, 4.0)), right, down].into_iter().flatten() {
            r.push(i);
            c.push(j);
            v.push(x);
        }
    }
    CscMatrix::from_triplets(n, &r, &c, &v).expect("grid")
}

#[test]
fn a_block_without_delays_allocates_no_row_list() {
    let a = grid(60);
    for parallel in [false, true] {
        let mut solver = Solver::with_params(NumericParams::default(), Default::default())
            .with_parallel(parallel);
        let mut factor = || {
            let status = solver.factor(&a, None);
            assert!(matches!(status, FactorStatus::Success), "{status:?}");
        };
        // Cold, then the call that builds the permute cache.
        factor();
        factor();
        let before = U32_ALLOCS.load(Relaxed);
        factor();
        let allocs = U32_ALLOCS.load(Relaxed) - before;

        let factors = solver.factors().expect("factors");
        assert!(factors.node_factors.iter().all(|nf| nf.n_delayed_in == 0));
        let with_block = factors
            .node_factors
            .iter()
            .filter(|nf| nf.nrow > nf.nelim)
            .count();
        assert!(with_block > 200, "fixture has only {with_block} blocks");
        // The scratch that maps a child's rows into its parent grows a few
        // times per workspace; a list per block would be `with_block`.
        assert!(
            allocs < with_block / 4,
            "parallel={parallel}: {allocs} index allocations for {with_block} blocks"
        );
    }
}
