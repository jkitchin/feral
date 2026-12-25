//! Software prefetch for the sparse solve (issue #271).
//!
//! A solve reads every front of the factor twice and does little arithmetic
//! per entry, so on factors larger than the cache it waits for memory. Each
//! front is its own allocation of a few KB, too short for the hardware
//! prefetcher to get going, and the backward sweep visits the fronts in
//! descending order, which it does not follow at all. The order is known in
//! advance, so the sweeps ask for the fronts ahead themselves. Measurements:
//! `dev/research/issue-271-solve-memory.md`.

use super::factorize::NodeFactors;

/// How many fronts ahead a sweep asks for L. 1 to 6 measure alike.
const AHEAD: usize = 3;

/// The index arrays are asked for this many fronts before L: finding out
/// where a front's data is takes reading its `NodeFactors` first.
const INDEX_LEAD: usize = 2;

/// Smallest factor, in entries of L, the sweeps prefetch for: 16 MB. Asking for
/// what is in the cache already only costs: up to 1.5x on small factors, and
/// still a little at 10 MB (2 MB of L2).
const MIN_ENTRIES: usize = 2 << 20;

/// Most bytes asked for per array. In a larger front the hardware prefetcher
/// has time to take over, and asking for all of it would push other fronts out
/// of the cache.
const MAX_BYTES: usize = 128 * 1024;

const LINE: usize = 64;

/// Ask for the start of `v` (up to [`MAX_BYTES`]) to be brought into the cache.
/// Only a hint: it changes no value and cannot fault.
#[inline(always)]
fn prefetch<T>(v: &[T]) {
    let start = v.as_ptr().cast::<u8>();
    let skew = start as usize % LINE;
    let line = start.wrapping_sub(skew);
    let bytes = std::mem::size_of_val(v).min(MAX_BYTES);
    let mut at = 0;
    while at < skew + bytes {
        prefetch_line(line.wrapping_add(at));
        at += LINE;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
fn prefetch_line(p: *const u8) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    // SAFETY: a prefetch does not access memory as far as the program can
    // tell and never faults, whatever the address. SSE is part of x86-64.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
fn prefetch_line(p: *const u8) {
    // SAFETY: as on x86-64: `prfm` is a hint that never faults. It touches no
    // register, flag or stack.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly)
        )
    }
}

#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline(always)]
fn prefetch_line(_: *const u8) {}

/// Whether the sweeps over a factor prefetch.
#[derive(Clone, Copy)]
pub(super) struct Prefetch(bool);

impl Prefetch {
    /// For a factor with `entries` stored entries of L.
    pub(super) fn for_entries(entries: usize) -> Self {
        Self(entries >= MIN_ENTRIES)
    }

    pub(super) fn for_nodes(nodes: &[NodeFactors]) -> Self {
        Self::for_entries(nodes.iter().map(|node| node.frontal_factors.l.len()).sum())
    }

    /// To call before working on a front. `at(d)` is the front `d` steps ahead
    /// in the sweep, if there is one.
    #[inline(always)]
    pub(super) fn fronts_ahead<'a>(self, at: impl Fn(usize) -> Option<&'a NodeFactors>) {
        if !self.0 {
            return;
        }
        if let Some(node) = at(AHEAD) {
            prefetch(&node.frontal_factors.l);
        }
        if let Some(node) = at(AHEAD + INDEX_LEAD) {
            prefetch(&node.row_indices);
            prefetch(&node.frontal_factors.perm);
            prefetch(&node.frontal_factors.d_diag);
            prefetch(&node.frontal_factors.d_subdiag);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Few test matrices are large enough to switch prefetching on.
    #[test]
    fn prefetch_takes_any_slice() {
        let v: Vec<u32> = (0..100_000).collect();
        for (from, to) in [(0, 0), (0, 1), (1, 2), (7, 40), (15, 17), (3, v.len())] {
            prefetch(&v[from..to]);
        }
        prefetch::<f64>(&[]);
        assert!(v.iter().zip(0..).all(|(&a, b)| a == b));
    }

    #[test]
    fn small_factors_do_not_prefetch() {
        assert!(!Prefetch::for_nodes(&[]).0);
        assert!(!Prefetch::for_entries(MIN_ENTRIES - 1).0);
        assert!(Prefetch::for_entries(MIN_ENTRIES).0);
    }
}
