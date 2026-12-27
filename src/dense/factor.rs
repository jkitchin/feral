use crate::dense::rook::{rook_rescue_with_hints, sym_row_argmax, RookKind, RowMaxHint};
use crate::error::FeralError;
use crate::inertia::Inertia;

// Phase 2.4.3: the rank-1 / rank-2 Schur-update inner loops dispatch to
// the 4-way unrolled non-FMA pulp kernels in `crate::dense::schur_kernel`.
// The non-FMA variants reproduce the scalar loop's rounding bit-for-bit
// (two IEEE 754 roundings per element) so inertia counts are identical
// to the scalar path — verified by bit-exact unit tests across a length
// sweep and by the full KKT bench. The ILP win comes from 4 independent
// accumulators exposing parallelism that the single-accumulator
// autovectorized scalar loop could not. The kernel itself dispatches
// per-arch (NEON on aarch64, AVX2 on x86_64-v3, scalar fallback
// elsewhere); see commit 18194807.
use crate::dense::{front_kernel, schur_kernel};

/// Phase 2.4.1c triage flag. When set to `true`, `factor_frontal_blocked`
/// delegates to the scalar `factor_frontal` unconditionally. Used by
/// `examples/triage_sparse_kernel_diff.rs` to A/B-compare the two
/// kernels across the full KKT corpus. Default `false` preserves
/// production dispatch; setting this is a diagnostic affordance only.
pub static FORCE_SCALAR_FRONTAL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Phase A diagnostic flag (dev/plans/dense-kernel-blas3.md). When set to
/// `true`, `lblt_panel_frontal` skips the inline 2×2 acceptance and
/// returns `ScalarFallback` on every 2×2 trigger (matching the pre-W-2
/// 2×2 behavior). Used to bisect parity regressions specifically to the
/// inline 2×2 path. Default `false` preserves the W-2 2×2 fast path.
pub static DISABLE_PANEL_INLINE_2X2: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Phase B-1.5 diagnostic flag
/// (`dev/research/dense-kernel-attribution-2026-04-28.md`). When `true`,
/// the panel driver and `lblt_panel_frontal` increment the counters in
/// `panel_diag` to attribute panel-vs-scalar work and bail reasons.
/// Default `false`; the load is one relaxed atomic + branch per call
/// site (well-predicted at "false") so production overhead is
/// negligible.
pub static PANEL_DIAG_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Counters populated when `PANEL_DIAG_ENABLED` is on. All `Relaxed`
/// reads/writes — the diagnostic binary clears them between matrices
/// and reads totals at the end of the run. Phase B-1.5
/// (`dev/research/dense-kernel-attribution-2026-04-28.md`).
pub mod panel_diag {
    use std::sync::atomic::AtomicU64;
    /// Panels that committed all `bs` requested pivots inline.
    pub static PANEL_FULL: AtomicU64 = AtomicU64::new(0);
    /// Panels that bailed with `n_elim < bs` via `ScalarFallback*`.
    pub static PANEL_PARTIAL: AtomicU64 = AtomicU64::new(0);
    /// Panels that broke on a delayed pivot (SSIDS may_delay path).
    pub static PANEL_DELAYED: AtomicU64 = AtomicU64::new(0);
    /// 2×2 trigger but argmax row r != col+1 (swap required), or
    /// col+1 >= ncol, or panel cap exhausted. Inline 2×2 declined
    /// before any peek-ahead; ScalarFallback returned.
    pub static FALLBACK_2X2_NEED_SWAP_OR_BOUND: AtomicU64 = AtomicU64::new(0);
    /// 2×2 trigger, no swap, but `arr >= alpha_bk * gamma_r` so the
    /// scalar path's swap-1×1 alternative would win. Bail.
    pub static FALLBACK_2X2_SWAP_1X1_WINS: AtomicU64 = AtomicU64::new(0);
    /// 2×2 trigger, no swap, but LAPACK-extension 1×1 alternative
    /// `akk * gamma_r >= alpha * gamma0^2` would win. Bail.
    pub static FALLBACK_2X2_LAPACK_1X1_WINS: AtomicU64 = AtomicU64::new(0);
    /// 2×2 candidate failed the Duff-Reid growth bound or the SSIDS
    /// scale-invariant det floor. Bail to scalar (which has the
    /// may_delay/ForceAccept escalation paths).
    pub static FALLBACK_2X2_GROWTH_OR_DET: AtomicU64 = AtomicU64::new(0);
    /// Scalar tail steps (panel disengaged because `remaining < PANEL_MIN_NCOL`).
    pub static SCALAR_TAIL_STEPS: AtomicU64 = AtomicU64::new(0);
    /// Pivots accepted inside the panel (committed via deferred-Schur).
    pub static PIVOTS_INLINE: AtomicU64 = AtomicU64::new(0);
    /// Pivots performed by `scalar_pivot_step` (after a fallback or in
    /// the scalar tail).
    pub static PIVOTS_SCALAR: AtomicU64 = AtomicU64::new(0);
    /// Phase A2 (`dev/plans/dense-kernel-w2-2x2-swap.md`): swap-required
    /// 2×2 pivots committed inline at c==0. Counts a successful
    /// `swap_rows_cols(col+1, r)` followed by an inline 2×2 accept.
    pub static INLINE_2X2_SWAP_OK: AtomicU64 = AtomicU64::new(0);
    /// Track A2 (`dev/plans/per-factor-cost-cluster.md`): scalar 2×2
    /// candidate delayed (`may_delay`) because the Duff-Reid growth
    /// bound failed and the SSIDS det floor passed.
    pub static SCALAR_2X2_DELAY_GROWTH: AtomicU64 = AtomicU64::new(0);
    /// Track A2: scalar 2×2 candidate delayed (`may_delay`) because the
    /// SSIDS scale-invariant det floor failed and the growth bound passed.
    pub static SCALAR_2X2_DELAY_DET: AtomicU64 = AtomicU64::new(0);
    /// Track A2: scalar 2×2 candidate delayed (`may_delay`) — both the
    /// Duff-Reid growth bound and the SSIDS det floor failed.
    pub static SCALAR_2X2_DELAY_BOTH: AtomicU64 = AtomicU64::new(0);
    /// Track A2: scalar 1×1 candidate delayed (`may_delay`) at the
    /// column-relative threshold gate in `try_reject_1x1_frontal`. Also
    /// covers the no-2×2-partner last-resort 1×1 fallback path.
    pub static SCALAR_1X1_DELAY: AtomicU64 = AtomicU64::new(0);
    /// Track A2: of the `SCALAR_2X2_DELAY_*` events, those whose 2×2
    /// block has `det < 0` — an indefinite (saddle-like) pivot, one
    /// positive / one negative eigenvalue, inertia-exact by construction.
    pub static SCALAR_2X2_DELAY_NEGDET: AtomicU64 = AtomicU64::new(0);
    /// Track A2: of the `SCALAR_1X1_DELAY` events, those whose diagonal
    /// is `|d| <= zero_tol` — a structurally near-zero column (a
    /// zero-(2,2)-block constraint column that fell through to the
    /// last-resort 1×1 because no 2×2 partner was found).
    pub static SCALAR_1X1_DELAY_TINY: AtomicU64 = AtomicU64::new(0);

    pub fn reset() {
        for c in [
            &PANEL_FULL,
            &PANEL_PARTIAL,
            &PANEL_DELAYED,
            &FALLBACK_2X2_NEED_SWAP_OR_BOUND,
            &FALLBACK_2X2_SWAP_1X1_WINS,
            &FALLBACK_2X2_LAPACK_1X1_WINS,
            &FALLBACK_2X2_GROWTH_OR_DET,
            &SCALAR_TAIL_STEPS,
            &PIVOTS_INLINE,
            &PIVOTS_SCALAR,
            &INLINE_2X2_SWAP_OK,
            &SCALAR_2X2_DELAY_GROWTH,
            &SCALAR_2X2_DELAY_DET,
            &SCALAR_2X2_DELAY_BOTH,
            &SCALAR_1X1_DELAY,
            &SCALAR_2X2_DELAY_NEGDET,
            &SCALAR_1X1_DELAY_TINY,
        ] {
            c.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub fn snapshot() -> [(&'static str, u64); 17] {
        use std::sync::atomic::Ordering::Relaxed;
        [
            ("panel_full", PANEL_FULL.load(Relaxed)),
            ("panel_partial", PANEL_PARTIAL.load(Relaxed)),
            ("panel_delayed", PANEL_DELAYED.load(Relaxed)),
            (
                "fallback_2x2_need_swap_or_bound",
                FALLBACK_2X2_NEED_SWAP_OR_BOUND.load(Relaxed),
            ),
            (
                "fallback_2x2_swap_1x1_wins",
                FALLBACK_2X2_SWAP_1X1_WINS.load(Relaxed),
            ),
            (
                "fallback_2x2_lapack_1x1_wins",
                FALLBACK_2X2_LAPACK_1X1_WINS.load(Relaxed),
            ),
            (
                "fallback_2x2_growth_or_det",
                FALLBACK_2X2_GROWTH_OR_DET.load(Relaxed),
            ),
            ("scalar_tail_steps", SCALAR_TAIL_STEPS.load(Relaxed)),
            ("pivots_inline", PIVOTS_INLINE.load(Relaxed)),
            ("pivots_scalar", PIVOTS_SCALAR.load(Relaxed)),
            ("inline_2x2_swap_ok", INLINE_2X2_SWAP_OK.load(Relaxed)),
            (
                "scalar_2x2_delay_growth",
                SCALAR_2X2_DELAY_GROWTH.load(Relaxed),
            ),
            ("scalar_2x2_delay_det", SCALAR_2X2_DELAY_DET.load(Relaxed)),
            ("scalar_2x2_delay_both", SCALAR_2X2_DELAY_BOTH.load(Relaxed)),
            ("scalar_1x1_delay", SCALAR_1X1_DELAY.load(Relaxed)),
            (
                "scalar_2x2_delay_negdet",
                SCALAR_2X2_DELAY_NEGDET.load(Relaxed),
            ),
            ("scalar_1x1_delay_tiny", SCALAR_1X1_DELAY_TINY.load(Relaxed)),
        ]
    }
}

/// Issue #44 — wall-time attribution of the supernode numeric loop.
///
/// When `true`, the multifrontal driver and the dense frontal factor
/// accumulate nanoseconds into [`phase_timing`] so a diagnostic binary
/// can split the loop into frontal assembly, dense panel/diagonal
/// factor, the deferred Schur trailing update, and the scalar pivot
/// tail. Default `false`; gate cost is one relaxed load + a
/// well-predicted branch, identical to [`PANEL_DIAG_ENABLED`].
pub static PHASE_TIMING_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Process-global nanosecond counters for the issue #44 phase probe.
///
/// Populated only when [`PHASE_TIMING_ENABLED`] is set. All `Relaxed`
/// — a diagnostic binary resets between matrices and reads totals at
/// the end. With `parallel = false` (the probe's mode) the counters
/// also support per-supernode deltas: snapshot before/after one
/// `factor_one_supernode` call.
pub mod phase_timing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    /// Frontal assembly: `build_row_indices` + original-entry scatter +
    /// child contribution-block extend-add.
    pub static ASSEMBLY_NS: AtomicU64 = AtomicU64::new(0);
    /// The whole dense frontal factor (`factor_one_supernode` step 3).
    pub static DENSEFACTOR_NS: AtomicU64 = AtomicU64::new(0);
    /// Of the dense factor: the panel/diagonal factor
    /// (`lblt_panel_frontal`).
    pub static PANELFACTOR_NS: AtomicU64 = AtomicU64::new(0);
    /// Of the dense factor: the deferred Schur trailing update
    /// (`apply_blocked_schur`).
    pub static SCHUR_NS: AtomicU64 = AtomicU64::new(0);
    /// Of the dense factor: the scalar pivot tail (`scalar_pivot_step`).
    pub static SCALARTAIL_NS: AtomicU64 = AtomicU64::new(0);

    // --- Sub-phase counters (drill-down of ASSEMBLY and DENSEFACTOR). ---
    /// Of assembly: `build_row_indices` (frontal row-index layout).
    pub static BUILDROW_NS: AtomicU64 = AtomicU64::new(0);
    /// Of assembly: Step 1 original-entry scatter (scaled `D·A·D`).
    pub static SCATTER_NS: AtomicU64 = AtomicU64::new(0);
    /// Of assembly: Step 2 child contribution-block extend-add.
    pub static EXTENDADD_NS: AtomicU64 = AtomicU64::new(0);
    /// Of the dense factor: `L`/`D` extraction from the in-place buffer.
    pub static LEXTRACT_NS: AtomicU64 = AtomicU64::new(0);
    /// Of the dense factor: contribution-block zero-fill + extraction.
    pub static CONTRIBEXTRACT_NS: AtomicU64 = AtomicU64::new(0);
    /// Of `contribextract`: just the `resize(cdim*cdim, 0.0)` zero-fill,
    /// isolated to size the dead-work it represents (the subsequent copy
    /// overwrites every lower-triangle cell, the only cells ever read).
    pub static CONTRIBZEROFILL_NS: AtomicU64 = AtomicU64::new(0);

    /// Zero all counters.
    pub fn reset() {
        for c in [
            &ASSEMBLY_NS,
            &DENSEFACTOR_NS,
            &PANELFACTOR_NS,
            &SCHUR_NS,
            &SCALARTAIL_NS,
            &BUILDROW_NS,
            &SCATTER_NS,
            &EXTENDADD_NS,
            &LEXTRACT_NS,
            &CONTRIBEXTRACT_NS,
            &CONTRIBZEROFILL_NS,
        ] {
            c.store(0, Relaxed);
        }
    }

    /// `(assembly, densefactor, panelfactor, schur, scalartail)` ns.
    pub fn snapshot() -> (u64, u64, u64, u64, u64) {
        (
            ASSEMBLY_NS.load(Relaxed),
            DENSEFACTOR_NS.load(Relaxed),
            PANELFACTOR_NS.load(Relaxed),
            SCHUR_NS.load(Relaxed),
            SCALARTAIL_NS.load(Relaxed),
        )
    }

    /// `(buildrow, scatter, extendadd, lextract, contribextract)` ns —
    /// the sub-phase drill-down of `assembly` and `densefactor`.
    pub fn snapshot_detail() -> (u64, u64, u64, u64, u64) {
        (
            BUILDROW_NS.load(Relaxed),
            SCATTER_NS.load(Relaxed),
            EXTENDADD_NS.load(Relaxed),
            LEXTRACT_NS.load(Relaxed),
            CONTRIBEXTRACT_NS.load(Relaxed),
        )
    }

    /// The dead-work zero-fill within `contribextract`, ns.
    pub fn snapshot_contrib_zerofill() -> u64 {
        CONTRIBZEROFILL_NS.load(Relaxed)
    }

    /// Begin timing a phase — `Some(Instant)` iff timing is enabled.
    #[inline]
    pub fn start() -> Option<Instant> {
        super::PHASE_TIMING_ENABLED.load(Relaxed).then(Instant::now)
    }

    /// End a phase started by [`start`], adding the elapsed time to
    /// `counter`. A `None` token (timing disabled) is a no-op.
    #[inline]
    pub fn stop(counter: &AtomicU64, started: Option<Instant>) {
        if let Some(t) = started {
            counter.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

/// Issue #13 Phase A + C — caller-supplied scratch.
///
/// **Phase A**: two internal-only working buffers (`subdiag`, `d_panel`)
/// reused across supernodes. The kernel `clear()`s then `resize()`s on
/// entry, preserving capacity across calls of differing `nrow` / `bs`.
///
/// **Phase C**: `contrib_pool` is a stack of recyclable `Vec<f64>`
/// buffers that the multifrontal driver feeds back after `extend_add`
/// has consumed a child's contribution block. The kernel pops one at
/// extract time and writes the trailing Schur block into it, in the
/// layout the caller asked for. A front that leaves an empty block (a
/// root) leaves the pool in place, so the factor never pins a recycled
/// buffer behind an empty block. When the pool is empty the kernel falls back
/// to a fresh allocation — `FrontalFactors` always owns its `contrib`
/// Vec, the pool is purely a malloc-amortisation channel.
#[derive(Default, Debug, Clone)]
pub struct FactorScratch {
    /// Working subdiagonal of D, length `nrow` per call.
    pub subdiag: Vec<f64>,
    /// Panel-local D values, length `bs` per call.
    pub d_panel: Vec<f64>,
    /// Recyclable contribution-block buffer (Phase C, single-slot).
    /// The factor kernel takes at extract time; the multifrontal driver
    /// puts after `extend_add` consumes a child contribution block.
    /// `None` means the kernel falls back to a fresh `Vec` allocation.
    /// A single-slot pool keeps bookkeeping cost to one branch +
    /// `Option::take` / `=Some(...)` per supernode; a multi-slot
    /// `Vec<Vec<f64>>` pool was tried and regressed bench p90 by ~0.2
    /// (small) / ~0.3 (medium) — see issue #13 Phase C investigation.
    pub contrib_pool: Option<Vec<f64>>,
    /// Pooled pack buffers for the packed trailing update (issue #128
    /// rest, session 2026-08-09). Reused across panels/fronts on the
    /// serial dispatch path only — the intra-front rayon path keeps
    /// per-range fresh allocations (a shared pool cannot cross the
    /// parallel split). Byte-exact: reuse re-zeroes via
    /// `clear()`+`resize(len, 0.0)`, so kernel inputs are identical to
    /// fresh allocations.
    pub pack_pool: PackPool,
    /// Recycled per-front output buffers (issue #153). See
    /// [`FactorOutputBufs`]; empty unless the multifrontal driver
    /// installed a previous factorization's buffers for this front.
    pub out: FactorOutputBufs,
}

/// Reusable buffers for the packed trailing update's A/B micro-panels.
#[derive(Default, Debug, Clone)]
pub struct PackPool {
    apack: Vec<f64>,
    bpack0: Vec<f64>,
    bpack1: Vec<f64>,
}

impl FactorScratch {
    /// Construct an empty scratch. Equivalent to `default()`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Heap bytes of the pooled kernel buffers, by capacity, without
    /// `contrib_pool` and `out`.
    #[cfg(test)]
    pub(crate) fn kernel_heap_bytes(&self) -> usize {
        let p = &self.pack_pool;
        [&self.subdiag, &self.d_panel, &p.apack, &p.bpack0, &p.bpack1]
            .iter()
            .map(|v| v.capacity() * std::mem::size_of::<f64>())
            .sum()
    }
}

/// Recyclable storage for the per-front *output* buffers of the BK
/// kernels (issue #153). The multifrontal driver installs the buffers of
/// the previous factorization's matching supernode here before calling
/// the kernel; the kernel takes each one and re-initializes it exactly as
/// the fresh allocation it replaces (`vec![0.0; n]`, `(0..n).collect()`,
/// `slice.to_vec()`), so results are byte-identical whether or not a
/// buffer was installed. Empty buffers (the default, and every direct
/// caller) mean the kernel allocates as before.
#[derive(Default, Debug, Clone)]
pub struct FactorOutputBufs {
    /// Becomes `FrontalFactors::l`.
    pub l: Vec<f64>,
    /// Becomes `FrontalFactors::d_diag`.
    pub d_diag: Vec<f64>,
    /// Becomes `FrontalFactors::d_subdiag`.
    pub d_subdiag: Vec<f64>,
    /// Becomes `FrontalFactors::perm`.
    pub perm: Vec<u32>,
    /// Becomes `FrontalFactors::perm_inv`.
    pub perm_inv: Vec<u32>,
}

/// Make `v` equal to `vec![0.0; len]`, reusing its capacity and growing to
/// exactly `len`. `Vec`'s own growth would double a buffer that is a few
/// entries short, and the kernel's pooled buffers keep their capacity: on
/// fronts growing row by row they held twice what `numeric::memory_model`
/// charges (issue #249, review of PR #272). A buffer reallocates at most
/// once per new largest size, beside filling all of it.
fn zeroed_exact(v: &mut Vec<f64>, len: usize) {
    v.clear();
    v.reserve_exact(len);
    v.resize(len, 0.0);
}

/// Take `buf` and return it as `vec![0.0; len]` (capacity reused).
#[inline]
fn take_zeroed_f64(buf: &mut Vec<f64>, len: usize) -> Vec<f64> {
    let mut v = std::mem::take(buf);
    v.clear();
    v.resize(len, 0.0);
    v
}

/// Take `buf` and return it as the `nrow x nelim` unit lower trapezoidal
/// factor held in the first `nelim` columns of the factored front `a`
/// (capacity reused). `subdiag[j] != 0` marks a 2x2 pivot at `(j, j + 1)`,
/// whose off-diagonal entry belongs to D. Every entry is written once.
fn take_unit_lower(
    buf: &mut Vec<f64>,
    a: &[f64],
    nrow: usize,
    nelim: usize,
    subdiag: &[f64],
) -> Vec<f64> {
    let mut l = std::mem::take(buf);
    l.clear();
    l.reserve(nrow * nelim);
    for (j, column) in a.chunks_exact(nrow).take(nelim).enumerate() {
        l.resize(j * nrow + j, 0.0);
        l.push(1.0);
        let mut from = j + 1;
        if from < nelim && subdiag[j] != 0.0 {
            l.push(0.0);
            from += 1;
        }
        l.extend_from_slice(&column[from..]);
    }
    l
}

/// Take `buf` and return it as `vec![0usize; len]` (capacity reused).
#[inline]
fn take_zeroed_u32(buf: &mut Vec<u32>, len: usize) -> Vec<u32> {
    let mut v = std::mem::take(buf);
    v.clear();
    v.resize(len, 0);
    v
}

/// A front's `u32` permutation as the `usize` one of [`Factors`].
fn widen(perm: Vec<u32>) -> Vec<usize> {
    perm.into_iter().map(|p| p as usize).collect()
}

/// Take `buf` and return it as `(0..len).collect()` (capacity reused).
#[inline]
fn take_iota(buf: &mut Vec<u32>, len: usize) -> Vec<u32> {
    let mut v = std::mem::take(buf);
    v.clear();
    v.extend(0..len as u32);
    v
}

/// Take `buf` and return it as `src.to_vec()` (capacity reused).
#[inline]
fn take_copy_f64(buf: &mut Vec<f64>, src: &[f64]) -> Vec<f64> {
    let mut v = std::mem::take(buf);
    v.clear();
    v.extend_from_slice(src);
    v
}

#[inline(always)]
fn diag_inc(counter: &std::sync::atomic::AtomicU64) {
    if PANEL_DIAG_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline(always)]
fn diag_add(counter: &std::sync::atomic::AtomicU64, n: u64) {
    if PANEL_DIAG_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        counter.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Dead-zero absolute floor for the 2×2 pivot cancellation test.
/// Matches SPRAL SSIDS `datatypes.f90:260` default (`small = 1e-20`),
/// used by `ldlt_tpp.cxx:98,106`. This is a true zero-detection floor
/// (near the underflow boundary), **not** a stability threshold — the
/// scale-invariant cancellation test at `factor_frontal`'s 2×2 gate
/// handles stability via ratios against the local block max.
const SSIDS_DET_SMALL: f64 = 1e-20;

/// SSIDS scale-invariant 2×2 determinant floor — the single predicate
/// that decides whether a symmetric 2×2 block `[[d11, d21], [d21, d22]]`
/// is *too singular to invert*. Ported from SSIDS
/// `src/ssids/cpu/kernels/ldlt_tpp.cxx:98-106`:
///
/// ```text
///   maxpiv   = max(|d11|, |d21|, |d22|)
///   detscale = 1 / maxpiv
///   detpiv0  = (d11 * detscale) * d22
///   detpiv1  = (d21 * detscale) * d21
///   detpiv   = detpiv0 - detpiv1          (== det / maxpiv)
///   fail iff maxpiv < SSIDS_DET_SMALL
///         OR |detpiv| < max(SSIDS_DET_SMALL, |detpiv0|/2, |detpiv1|/2)
/// ```
///
/// Returns `true` when the block must be rejected (factor side: delay /
/// fall back to 1×1; solve side: skip the block, leaving its solution
/// components untouched). The test is scale-invariant by construction —
/// the ratio of `|detpiv|` to fractions of `|detpiv0|`, `|detpiv1|` is
/// independent of the block's absolute magnitude — so a well-conditioned
/// block at any scale passes, unlike an absolute `|det| <= zero_tol_2x2`
/// floor. This is the **shared** acceptance predicate: the factor 2×2
/// gates and `d_block_solve` both call it, so a block the factorization
/// accepts is exactly a block the solve inverts (finding D4).
/// See dev/research/ssids-scale-invariant-det-floor.md.
#[inline]
pub(crate) fn ssids_det_floor_fail(d11: f64, d21: f64, d22: f64) -> bool {
    let max_piv = d11.abs().max(d21.abs()).max(d22.abs());
    if max_piv < SSIDS_DET_SMALL {
        return true;
    }
    let det_scale = 1.0 / max_piv;
    let detpiv0 = (d11 * det_scale) * d22;
    let detpiv1 = (d21 * det_scale) * d21;
    let detpiv = detpiv0 - detpiv1;
    let cancel_floor = SSIDS_DET_SMALL
        .max(detpiv0.abs() * 0.5)
        .max(detpiv1.abs() * 0.5);
    detpiv.abs() < cancel_floor
}

/// Pivot-growth threshold above which a factor is flagged for iterative
/// refinement. A well-pivoted BK factor with unit-diagonal L satisfies
/// |L_ij| ≤ 1/(1 − α) ≈ 2.78; values substantially above this indicate
/// that some accepted pivot was small relative to its column max.
///
/// With `pivot_threshold = 0.0` (the BK default), the alpha-test is
/// satisfied vacuously when both the candidate diagonal and its column
/// off-diagonals are simultaneously tiny, producing a "successful"
/// factor whose plain forward/back substitution cannot reach machine
/// precision. Bratu3d under default params reaches max|L| ≈ 8e16 and
/// returns a plain residual of 4.66e6; setting `pivot_threshold = 0.01`
/// keeps max|L| ≈ 27 with plain residual 1.25e-14. See
/// dev/journal/2026-04-25-02.org.
///
/// 1e6 is a conservative trigger: matrices with growth in [2.78, 1e6]
/// converge in 1–2 IR steps without being flagged here; matrices above
/// 1e6 are catastrophic and need IR for any reasonable accuracy.
const L_GROWTH_THRESHOLD: f64 = 1e6;

/// The exit scan of every dense factorization: one pass over the stored
/// `L` that answers two questions at once.
///
/// - Growth: sets `*needs_refinement = true` when any
///   `|L_ij| > L_GROWTH_THRESHOLD`, so callers using plain
///   `Solver::solve` (rather than `solve_refined`) get a programmatic
///   signal, `factors.needs_refinement`, that the factor is too unstable
///   for plain forward/back substitution.
/// - Issue #262: returns `NumericalOverflow` when `L` or `D` holds a
///   non-finite value: an assembly sum or the elimination overflowed. The
///   factor, and the inertia counted from it, must
///   not be returned.
///
/// Growth, `±inf` and NaN all have `|v|` bits above those of `T`, so the
/// common case needs one integer test per entry ([`any_magnitude_above`]).
/// Only a chunk that trips is looked at again.
/// Running here, per front, keeps the cost inside the (parallel) front
/// work and on data the extraction has just written.
fn check_factor_exit(
    l: &[f64],
    d_diag: &[f64],
    d_subdiag: &[f64],
    needs_refinement: &mut bool,
) -> Result<(), FeralError> {
    use crate::numeric::solver::first_non_finite;
    const CHUNK: usize = 1024;
    let overflow = |what: &str, at: usize, v: f64| {
        Err(FeralError::NumericalOverflow(format!(
            "factorization produced a non-finite {what} value at index {at} of a front \
             ({v}); the input was finite, so the elimination overflowed (a rescaling \
             strategy such as ScalingStrategy::Auto keeps it in range)"
        )))
    };
    for (c, chunk) in l.chunks(CHUNK).enumerate() {
        if any_magnitude_above(0, chunk, L_GROWTH_THRESHOLD) >> 63 != 0 {
            if let Some(i) = first_non_finite(chunk) {
                return overflow("L", c * CHUNK + i, chunk[i]);
            }
            *needs_refinement = true;
        }
    }
    if let Some(i) = first_non_finite(d_diag) {
        return overflow("D", i, d_diag[i]);
    }
    if let Some(i) = first_non_finite(d_subdiag) {
        return overflow("D off-diagonal", i, d_subdiag[i]);
    }
    Ok(())
}

/// Branch-free scan: returns `acc` with the sign bit (bit 63) also set when
/// some entry has `|v| > limit` or is NaN. `limit` is finite and positive;
/// with `limit = f64::MAX` the bit means "not finite".
///
/// Without its sign bit, an `f64`'s bit pattern orders like its magnitude,
/// with `inf` and then NaN on top. Adding `2^63 - 1 - bits(limit)` carries
/// into bit 63 exactly when the pattern exceeds `bits(limit)`, and cannot
/// wrap. Mask, add and OR on 64-bit lanes vectorize without narrowing.
#[inline(always)]
fn any_magnitude_above(acc: u64, values: &[f64], limit: f64) -> u64 {
    const MAGNITUDE: u64 = !(1u64 << 63);
    let bias = MAGNITUDE - limit.to_bits();
    values
        .iter()
        .fold(acc, |acc, v| acc | ((v.to_bits() & MAGNITUDE) + bias))
}

/// Threshold-partial-pivoting acceleration mode.
///
/// `Plain` (default) computes the column AMAX from scratch at every
/// pivot iteration. `Maxfromm` reuses MUMPS's MAXFROMM trick (see
/// `dfac_front_aux.F` `DMUMPS_FAC_I_LDLT` / `DMUMPS_FAC_MQ_LDLT`):
/// after a 1×1 rank-1 trailing update at pivot `k`, scan the freshly
/// updated column `k+1` once and stash its max. The next iteration
/// then accepts at pivot `k+1` without re-scanning iff
/// `|a_{k+1,k+1}| >= alpha * cached_max`. The acceptance predicate is
/// bit-identical to `Plain`'s BK test, so inertia and L/D are
/// unchanged — only the AMAX scan is skipped. Falls back to a full
/// scan on rejection / delay / 2×2.
///
/// See `dev/research/issue-10-app-vs-maxfromm.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TppMethod {
    /// Recompute the AMAX scan at every pivot (Phase ≤ 2.11 behavior).
    #[default]
    Plain,
    /// Capture column k+1's AMAX as a byproduct of the rank-1 trailing
    /// update at pivot k; reuse on the next pivot when the diagonal
    /// dominates by `alpha`.
    Maxfromm,
}

/// Parameters controlling Bunch-Kaufman factorization behavior.
#[derive(Debug, Clone)]
pub struct BunchKaufmanParams {
    /// Pivot threshold α. BK standard: (1 + sqrt(17)) / 8 ≈ 0.6404.
    pub alpha: f64,

    /// A 1×1 pivot |d| <= zero_tol is considered "truly zero" — the L
    /// column is zeroed (or the pivot is perturbed under PerturbToEps)
    /// and the solve will skip dividing by `d_diag[k]` when checking
    /// `|d| > factors.zero_tol`. Default: f64::EPSILON ≈ 2.22e-16.
    ///
    /// Rationale: for a well-equilibrated matrix with ||A|| ~ 1, the
    /// rounding error floor is ~eps. Any pivot more than eps above zero
    /// has a reliable sign and should be counted as positive/negative,
    /// not zero. The previous default of 100*eps (2.22e-14) was too
    /// aggressive and flagged legitimate small-positive pivots as zero
    /// on SPD matrices — verified by triage against canonical MUMPS,
    /// SSIDS, and rmumps on CERI651DLS_0534 and FBRAIN3LS_0788
    /// (2026-04-12, dev/journal/2026-04-12-01.org).
    ///
    /// This is the *solve-time* floor (propagated to Factors.zero_tol).
    /// For factor-time rank-deficiency detection on scaled matrices,
    /// see `null_pivot_tol`.
    pub zero_tol: f64,

    /// A 2×2 pivot block is "truly singular" when |det| <= zero_tol_2x2.
    /// Default: zero_tol². Solve-time floor; see `null_pivot_tol_2x2`
    /// for the factor-time rank-deficiency analogue.
    pub zero_tol_2x2: f64,

    /// Factor-time rank-deficiency floor for 1×1 pivots. A pivot with
    /// `zero_tol < |d| <= null_pivot_tol` lands inside the F-01
    /// "rank-deficiency band". The factor is left untouched: L stays
    /// divided by `d`, the trailing update fires, and the solve uses
    /// the strict `zero_tol` to decide whether to divide. Default
    /// equals `zero_tol` (band is empty → no F-01 detection).
    ///
    /// The sparse multifrontal driver overrides this to
    /// `sqrt(n) · EPS · ‖A_scaled‖_∞` (MUMPS CNTL(3)-style) when
    /// `on_zero_pivot != Fail`. See
    /// `dev/research/f01-rankdef-underreporting.md`.
    ///
    /// ### Band-pivot classification (2026-05-17 sign-fallback)
    ///
    /// A pivot that falls in the band `(zero_tol, null_pivot_tol]` is
    /// counted **by sign** (small but nonzero — `pos += 1` or
    /// `neg += 1`), not as zero, with `needs_refinement = true`.
    ///
    /// Why sign-fallback (and not "always zero in the band" as the
    /// original F-01 fix shipped):
    ///
    /// * **Match MUMPS/SSIDS consensus on borderline matrices.** A
    ///   pivot that clears `|d| > EPS` is, by definition,
    ///   distinguishable from zero in IEEE 754. Calling it zero
    ///   reports "rank deficient" on matrices that MUMPS 5.8.2 and
    ///   SPRAL SSIDS (both run with default settings — null-pivot
    ///   detection off) accept as full-rank with sign. The
    ///   correctness contract in `CLAUDE.md` requires feral to agree
    ///   with at least one of MUMPS/SSIDS on every non-singular
    ///   matrix; the original "always zero" band rule violated this
    ///   contract on `FBRAIN3LS_0839` (issue #39) where the trailing
    ///   pivot computes to `+2.47e-16` — slightly above `EPS = 2.22e-16`
    ///   and inside the multifrontal-override band of
    ///   `sqrt(6) · EPS · ||A||_inf ≈ 2.7e-15`. MUMPS and SSIDS both
    ///   report `(6,0,0)`; the original band rule reported `(5,0,1)`.
    ///   Sign-fallback restores `(6,0,0)` (the pivot is positive).
    ///
    /// * **Sign in the band is honest signal, not noise.** The band's
    ///   purpose is to detect rank deficiency from *accumulated*
    ///   rounding error — a pivot below `sqrt(n)·EPS·||A||` *could*
    ///   be entirely noise. But IEEE 754 still tells us the sign of
    ///   the computed value, and the sign on a band pivot has no
    ///   worse uncertainty than the sign on a `|d| ≈ 1e-8` pivot
    ///   already accepted by case (b). `needs_refinement = true`
    ///   guards the residual.
    ///
    /// * **Strict-zero (case a, `|d| <= zero_tol`) is unchanged.**
    ///   A pivot that fails to clear `EPS` is genuinely
    ///   indistinguishable from zero in IEEE 754 and remains in the
    ///   ForceAccept-zeros-L / Fail / PerturbToEps trichotomy.
    ///
    /// ### Trade-off vs the original F-01 design
    ///
    /// The original band rule (always count as zero) shipped to
    /// detect partial nullity in `synth/rankdef_*` matrices — the
    /// stress-suite F-01 evidence corpus. Under sign-fallback those
    /// matrices' band pivots are counted by sign instead. Concrete
    /// per-matrix delta from `cargo run --bin probe_f01 --release`
    /// (2026-05-17):
    ///
    /// | matrix         | before | after | net |
    /// |----------------|--------|-------|-----|
    /// | rankdef_5_2    | (2,2,1) | (2,3,0)? | -1 zero |
    /// | rankdef_10_3   | (4,4,2) | (4,5,1)  | -1 zero |
    /// | rankdef_50_5   | (23,22,5) | (25,24,1) | -4 zeros |
    /// | rankdef_200_20 | (104,82,14) | (?,?,~0) | -13 zeros |
    /// | dyadic u·uᵀ n=5 (unit test) | (1,0,4) | (1,0,4) | 0 — all band pivots are *exactly* 0.0 (case a strict-zero) so the F-01 unit-test invariant survives |
    /// | FBRAIN3LS_0839 (issue #39) | (5,0,1) | (6,0,0) | matches MUMPS+SSIDS |
    ///
    /// The CLAUDE.md correctness contract scopes the inertia
    /// invariant to non-singular matrices; `synth/rankdef_*` are
    /// designed-singular and outside the contract. The F-01
    /// regression test (`pounce_interface::
    /// f01_rankdef_surfaces_at_least_one_zero_pivot`) uses a rank-1
    /// dyadic whose trailing pivots compute to *exactly* 0.0, so it
    /// still passes — case (a) catches them regardless of the band
    /// rule. The stress baseline's `rankdef_*` reporting degrades;
    /// see `external_benchmarks/stress/report.py` for the new
    /// acceptance bar. Detail in
    /// `dev/research/f01-rankdef-underreporting.md` (2026-05-17
    /// addendum).
    pub null_pivot_tol: f64,

    /// Factor-time rank-deficiency floor for 2×2 pivot blocks. Mirrors
    /// `null_pivot_tol` for the 2×2 determinant check. Default equals
    /// `zero_tol_2x2`.
    pub null_pivot_tol_2x2: f64,

    /// What to do when the selected pivot is numerically zero.
    pub on_zero_pivot: ZeroPivotAction,

    /// Column-relative pivot threshold `u` (MUMPS `CNTL(1)`, SSIDS `options%u`).
    /// A 1×1 candidate pivot `a_kk` is accepted only if
    /// `|a_kk| >= u * max_{i>k}(|a_ik|)`, i.e. the pivot must dominate its
    /// column by at least a factor of `1/u`. Additionally, a 2×2 pivot block
    /// is accepted only if the Duff-Reid growth bound
    /// `(|a22|*RMAX + AMAX*TMAX)*u <= |det|` (and its symmetric partner)
    /// holds, where RMAX/TMAX are column maxes of the two pivot columns
    /// *beyond* the 2×2 block and AMAX is the cross term.
    ///
    /// Default `0.0` preserves Phase 1 behavior (no threshold check — every
    /// non-zero pivot is accepted). Callers opting into MC64 scaling should
    /// set this to `0.01` (MUMPS/SSIDS default) so that after symmetric
    /// equilibration, candidate pivots that are more than 100× smaller than
    /// their column max are rejected and flushed through the existing
    /// `ForceAccept` path. See dev/plans/scaling-aware-pivot-rejection.md
    /// and MUMPS `dfac_front_aux.F:1494-1606` for the reference formulas.
    pub pivot_threshold: f64,

    /// Panel width for the blocked dense Schur update. Consulted by the
    /// Phase 2.4.1b blocked-panel path in `factor_frontal`; ignored when
    /// `remaining <= block_size` or when `may_delay == true` routes the
    /// factor through the scalar path. Default 64 matches faer's
    /// `factor.rs:722` crossover. See `dev/plans/phase-2.4.1-blocked-ldlt.md`.
    pub block_size: usize,

    /// Opt-in FMA dispatch on the dense trailing-update / panel-update
    /// kernels. Default `false` keeps the cross-arch bit-exact non-FMA
    /// path; `true` switches to the FMA siblings for ~2x arithmetic
    /// throughput on aarch64 NEON and x86 V3 AVX2+FMA. Mirrors
    /// `NumericParams::fma`; the `Solver` factor funnel
    /// (`solver.rs`, `effective_params`) copies `NumericParams::fma`
    /// into this field before handing `&params.bk` to the multifrontal
    /// drivers (N1, `dev/research/repo-review-2026-06-09.md`). See
    /// `dev/research/fma-kernel-opt-in.md`, issue #8.
    pub fma: bool,

    /// Threshold-partial-pivoting acceleration. See [`TppMethod`].
    /// Default `Plain` (no acceleration); the multifrontal driver may
    /// flip this per-front via `NumericParams::tpp_method`.
    pub tpp_method: TppMethod,

    /// Absolute pivot magnitude floor (issue #38, MA57-style static
    /// pivoting). When `> 0.0`, every accepted 1×1 or 2×2 pivot whose
    /// magnitude (for 2×2: smallest |eigenvalue|) is below
    /// `static_pivot_floor` is perturbed up to the floor with the
    /// current sign preserved (1×1) or bent away from zero (2×2).
    /// Inertia is counted from the perturbed pivot and
    /// `needs_refinement` is set.
    ///
    /// Default `0.0` (disabled). The sparse multifrontal driver wires
    /// this up via `NumericParams::static_pivot_threshold` — callers
    /// pass a *relative* threshold there and `Solver::factor` computes
    /// `||A||_∞` once per call and stores the resulting absolute floor
    /// here.
    ///
    /// The factor satisfies `LDL^T = A + Δ` with `||Δ||_F ≤ floor` per
    /// perturbed pivot. Inertia reflects the inertia of `A + Δ`, not
    /// `A` — this is the whole point of the knob, matching MA57's
    /// behavior of bending small-magnitude pivots toward the IPM's
    /// expected inertia. Iterative refinement against unperturbed `A`
    /// recovers solve accuracy.
    ///
    /// See `dev/research/static-pivot-perturbation-2026-05-17.md`.
    pub static_pivot_floor: f64,

    /// Opt-in intra-front (node-level) parallelism for the trailing
    /// Schur update of a single dense front. Default `false` keeps the
    /// serial trailing update. When `true` **and** the trailing work
    /// clears `INTRAFRONT_MIN_AREA`, the all-1×1-pivot fast path
    /// (`apply_blocked_schur_panel`) splits its trailing-column loop
    /// across rayon workers with `par_chunks_mut`.
    ///
    /// Bit-exact regardless of thread count: each trailing column is
    /// reduced over the same pivot order on a single thread, so there
    /// is no cross-thread reduction (verified in
    /// `src/bin/probe_intrafront_schur.rs`, PR #59). Mirrors `fma`: the
    /// sparse multifrontal *parallel* driver copies a per-call value
    /// here; the *sequential* driver leaves it `false`, so a serial
    /// backend (`Solver::with_parallel(false)`) never spawns nested
    /// rayon work (pounce#79 oversubscription guarantee). See
    /// `dev/research/lever-1.1-intrafront-parallel-schur.md`.
    pub intrafront_parallel: bool,

    /// Opt-in per-front FMA size gate (issue #99, Lever 3). Default
    /// `None`. When `Some(t)`, a front with at least `t` rows
    /// (`nrow >= t`) uses the FMA trailing-Schur kernels **even when
    /// [`fma`](Self::fma) is `false`**; smaller fronts keep the bit-exact
    /// `*_nofma` kernels. This lets one factorization run the fast
    /// (single-rounding) FMA path on its throughput-dominant fronts while
    /// small fronts — where FMA rounding can perturb Bunch-Kaufman pivot
    /// classification on sensitive KKTs (`dev/tried-and-rejected.md`
    /// 2026-04-14) — stay on the reference kernels.
    ///
    /// The gate is on `nrow` (the front's row count = the size of its
    /// trailing update), **not** `nrow * ncol` area: on real conic KKTs
    /// the throughput-dominant fronts are *tall and thin* — e.g. the
    /// synthetic qap15 stand-in factors its dense border as ~117 fronts
    /// of `2000 × 16`, whose trailing-update cost (`~ncol * nrow²`) is
    /// large even though their area is small. An area gate silently
    /// misses exactly these fronts; a row gate catches them while still
    /// protecting genuinely small fronts. See
    /// `dev/research/issue-99-dense-front-fma-gate.md`.
    ///
    /// `None` (default) is a strict no-op: every front honors `fma` as
    /// before, so the production cross-arch bit-exactness contract is
    /// untouched. Enabling this changes cross-arch bit patterns on the
    /// gated fronts (single vs double rounding), so it is a deliberate
    /// opt-in, not a default. Inertia is preserved on well-conditioned
    /// fronts (the FMA path is one ULP per accumulate off nofma; see
    /// `schur_kernel::fma_vs_nofma_panel_kernels_within_n_elim_ulps`).
    pub fma_min_front_rows: Option<usize>,

    /// Cooperative interrupt for the numeric phase (issue #257, re-landing
    /// the numeric half of the parked #194 / PR #195 on the 0.25
    /// [`Interrupt`](crate::Interrupt)). `None` (default) never polls.
    ///
    /// When `Some`, the factorization checks
    /// [`Interrupt::is_triggered`](crate::Interrupt::is_triggered) at every
    /// supernode boundary in both multifrontal drivers and, inside a front,
    /// at every dense panel boundary, and returns
    /// [`FeralError::Interrupted`] (`stage` `"numeric"` or
    /// `"numeric_front"`) at the first one that sees it triggered. The
    /// overshoot past a deadline is therefore at most one panel, not one
    /// front: a delayed-pivot cascade (issue #8) concentrates a whole
    /// factorization into a few very wide fronts. A panel includes its
    /// trailing update over the whole front, so on a tall, thin front (few
    /// columns, many rows) one panel can still be long. The numeric
    /// prologue (scaling, including any MC64 matching, and the value
    /// permute) runs before the first poll. Polling changes no arithmetic,
    /// so an armed interrupt that does not trigger leaves the factors
    /// bit-identical.
    ///
    /// It lives here rather than on [`NumericParams`](crate::NumericParams)
    /// because the dense frontal factor is handed only
    /// `&BunchKaufmanParams`. `Solver::factor` copies the interrupt from
    /// [`Solver::set_interrupt`](crate::Solver::set_interrupt) into this
    /// field on every call, so through a `Solver` set it there, not here.
    pub interrupt: Option<crate::Interrupt>,
}

impl BunchKaufmanParams {
    /// True when [`interrupt`](Self::interrupt) is armed and has triggered.
    /// Unarmed, this is one `Option` branch with no clock read and no
    /// atomic load.
    #[inline]
    pub fn interrupt_triggered(&self) -> bool {
        self.interrupt
            .as_ref()
            .is_some_and(crate::Interrupt::is_triggered)
    }
}

/// Pivot steps between interrupt polls in the unblocked frontal factor
/// (issue #257). Each step updates the whole trailing block, so 16 steps
/// cost about as much as a quarter of a default 64-column panel.
const SCALAR_INTERRUPT_STRIDE: usize = 16;

/// Minimum trailing-update area `(nrow - j_start) * n_elim` below which
/// the intra-front parallel Schur path stays serial even when
/// [`BunchKaufmanParams::intrafront_parallel`] is set. Small fronts do
/// not amortize the rayon fork/join; this floor keeps them on the
/// zero-overhead serial path.
///
/// Lever B (issue #91): lowered from the original `256*256` to `256*128`.
/// On large-fill conic KKTs (qap15's 2955² root) the original floor left
/// the tail of each front's trailing update — and whole medium fronts —
/// on the serial path, capping schur scaling. Halving the floor pushes
/// that work onto the (byte-exact) parallel path for a measured **~17%**
/// end-to-end factor speedup on qap15 (interleaved: ~887 ms → ~739 ms,
/// 10 cores), with no correctness change (per-column reduction is
/// thread-independent). Going lower (≤ 16384) regressed — fork/join
/// overhead on genuinely tiny fronts — so `256*128` is the measured sweet
/// spot, not a floor-to-zero. See
/// `dev/research/issue-91-parallel-dense-front-2026-06-30.md` and the
/// original calibration `dev/research/lever-1.1-intrafront-parallel-schur.md`.
pub const INTRAFRONT_MIN_AREA: usize = 256 * 128;

/// Env override for [`INTRAFRONT_MIN_AREA`] (issue #91 Lever B tuning knob,
/// mirroring `FERAL_INTRAFRONT`/`FERAL_PARALLEL`). Byte-exact (pure
/// scheduling). Read once per parallel dispatch — a relaxed env read is
/// negligible beside the front's factor cost.
fn intrafront_min_area() -> usize {
    // Cached: this is read on the per-panel dispatch path, and an
    // `env::var` lookup there is pure fixed cost on small fronts (issue
    // #148 review measured the per-panel env reads at ~1-2% on n=128
    // fronts). Tuning knobs are set before the process starts, so a
    // one-shot read is the right semantics.
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env::usize_var_where("FERAL_INTRAFRONT_MIN_AREA", "> 0", |v| v > 0)
            .unwrap_or(INTRAFRONT_MIN_AREA)
    })
}

/// Issue #99 Lever 1 — shape-aware intra-front trigger for *tall, thin*
/// fronts. The [`INTRAFRONT_MIN_AREA`] gate is `trailing_cols * n_elim`,
/// which under-counts fronts with a large trailing width but small
/// elimination depth: their parallelizable trailing update costs
/// `~n_elim * trailing_cols²` (each of `trailing_cols` independent
/// columns does an `n_elim`-deep rank update over a length that scales
/// with the width), yet their *area* is small. On the qap15 conic-KKT
/// stand-in the throughput-dominant fronts are ~`2000 × 16`: area 31 744,
/// just under the 32 768 floor, so intra-front parallelism never fired and
/// 99.9 % of the schur loop ran serially.
///
/// This trigger fires when the front is both wide enough to split across
/// workers ([`INTRAFRONT_TALL_MIN_COLS`]) and deep enough per column to
/// amortize the fork ([`INTRAFRONT_TALL_MIN_ELIM`]). It is **OR-ed** with
/// the area gate, so every front that parallelized before still does —
/// this can only *add* parallelism to large-work fronts, never remove it,
/// which is why it cannot regress the area gate's measured calibration.
/// Byte-exact (pure scheduling; each trailing column is still reduced on a
/// single thread). See `dev/research/issue-99-dense-front-fma-gate.md`.
pub const INTRAFRONT_TALL_MIN_COLS: usize = 512;
/// Companion depth floor for [`INTRAFRONT_TALL_MIN_COLS`]; see there.
pub const INTRAFRONT_TALL_MIN_ELIM: usize = 8;

/// Whether the tall-front intra-front trigger fires for a trailing update
/// of `trailing_cols` columns at elimination depth `n_elim`. Issue #99
/// Lever 1.
#[inline]
fn intrafront_tall_gate(trailing_cols: usize, n_elim: usize) -> bool {
    trailing_cols >= INTRAFRONT_TALL_MIN_COLS && n_elim >= INTRAFRONT_TALL_MIN_ELIM
}

/// Columns per chunk when a trailing update of `ncol` columns is split
/// across `nthreads` workers: about four chunks per worker, for load
/// balance. Bit-exactness does not depend on it.
#[inline]
fn intrafront_chunk_cols(ncol: usize, nthreads: usize) -> usize {
    ncol.div_ceil(nthreads.saturating_mul(4)).max(1)
}

/// Bound on the pack buffers live at once while a front of order `nrow`
/// has its trailing updates split across a pool of `threads` workers, for
/// panels of up to `panel` pivots (issue #249, review of PR #272). Each
/// running chunk packs its own A panel, at most `nrow` rows, and two B
/// panels as wide as the chunk; a worker runs one chunk at a time. Zero
/// when no panel of the front passes the gates of
/// [`apply_blocked_schur_panel`].
pub(crate) fn intrafront_pack_bytes(nrow: usize, panel: usize, threads: usize) -> usize {
    let splits =
        nrow.saturating_mul(panel) >= intrafront_min_area() || intrafront_tall_gate(nrow, panel);
    if threads < 2 || !splits {
        return 0;
    }
    let a = nrow.next_multiple_of(schur_kernel::PACKED_MR);
    let b = intrafront_chunk_cols(nrow, threads).next_multiple_of(schur_kernel::PACKED_NR);
    ((a + 2 * b) * panel * std::mem::size_of::<f64>()).saturating_mul(threads)
}

/// Action to take when a near-zero pivot is encountered.
#[derive(Debug, Clone)]
pub enum ZeroPivotAction {
    /// Accept the tiny pivot at face value: zero the L column, count
    /// as one extra zero in the inertia signature, and flag for
    /// iterative refinement. The perturbation magnitude is unbounded —
    /// effectively the difference between the true pivot and zero.
    /// Use this only when downstream code can tolerate sign-loss in
    /// the perturbed positions (e.g. callers that re-check inertia
    /// against an expected signature and refactor on mismatch).
    ForceAccept,
    /// Return FeralError::NumericallyRankDeficient.
    Fail,
    /// Replace the tiny pivot with `sign(d) * max(|d|, abs_floor)`,
    /// keep the L column live, and count the perturbed pivot by its
    /// sign (positive or negative — never zero). Sign of `0.0` is
    /// treated as `+1.0`.
    ///
    /// Which pivots are "tiny": at the threshold-reject sites of the
    /// non-delaying 1×1 path (`try_reject_1x1_frontal`, `do_1x1_pivot`)
    /// any pivot that failed the `u · col_max` test with `|d| < abs_floor`
    /// is perturbed, not only `|d| <= zero_tol` (issue #213). A pivot
    /// in `(zero_tol, abs_floor)` used to be accepted unperturbed, so
    /// the L column was divided by a value smaller than the floor this
    /// action exists to enforce. The zero-off-diagonal-column path
    /// (`count_1x1_inertia`) and the trailing pivot of the dense
    /// `factor` keep the `|d| <= zero_tol` gate on purpose: their column
    /// has no off-diagonal entries, so `col_max = 0`, the pivot cannot
    /// fail the `u · col_max` test, and no L column is divided by `d`.
    ///
    /// The factor satisfies `L · D · L^T = A + Δ` exactly (within
    /// roundoff) for the L and D produced, but `Δ` is *not* localised
    /// to the perturbed diagonal entry. `L[i,k] = A[i,k] / d_new`
    /// stays live, so the trailing Schur update reduces `A[i,j]` by
    /// `A[i,k] · A[j,k] / d_new` rather than the "true" reduction
    /// `A[i,k] · A[j,k] / d_orig`. The implicit `Δ` per perturbed
    /// pivot therefore scales with `||A[k+1:,k]||² · |1/d_new −
    /// 1/d_orig|`, which is bounded by `||A[:,k]||² / abs_floor`
    /// in the worst case — *not* by `abs_floor` as a naive Weyl
    /// reading might suggest. On numerically reasonable IPM KKT
    /// matrices the unrefined residual stays small in practice
    /// (e.g. `~1e-5` on `robot_1600_0004`), but downstream code
    /// should drive iterative refinement against unperturbed `A`
    /// for tight tolerances. Sets `needs_refinement = true`.
    ///
    /// Closest published precedent: LAPACK static pivoting (Trefethen
    /// & Bau §22) and MA57's `cntl(4)` static-pivot replacement. A
    /// typical `abs_floor` recipe is `eps_rel · ||A||_∞` with
    /// `eps_rel` between `1e-12` and `1e-8` for IPM KKT systems.
    ///
    /// History: `dev/journal/2026-05-13-03.org` §01:15 (motivation),
    /// `dev/research/cascade-break-l-perturbation-2026-05-15.md`
    /// (forensics), `dev/tried-and-rejected.md` "L-zeroing fix"
    /// (rejected attempt at making the bound match the original
    /// docstring).
    PerturbToEps { abs_floor: f64 },
}

/// Compute the perturbed pivot for `ZeroPivotAction::PerturbToEps`.
/// `sign(0) = +1`, so a true zero pivot becomes `+abs_floor`.
#[inline]
fn perturb_to_floor(d: f64, abs_floor: f64) -> f64 {
    let mag = d.abs().max(abs_floor);
    if d < 0.0 {
        -mag
    } else {
        mag
    }
}

/// `true` when `on_zero_pivot` is `PerturbToEps { abs_floor }` and
/// `|d| < abs_floor`. Used at the threshold-reject sites so a pivot that
/// failed the threshold test in a non-delaying front is floored whenever
/// it is below the bounded-Δ floor, not only when it is below `zero_tol`
/// (issue #213: a 2.3e-16 pivot against a 1e-10 floor was accepted
/// unperturbed, and the L column divided by it grew to 1e16).
#[inline]
fn below_perturb_floor(d: f64, params: &BunchKaufmanParams) -> bool {
    match params.on_zero_pivot {
        ZeroPivotAction::PerturbToEps { abs_floor } => d.abs() < abs_floor,
        _ => false,
    }
}

/// MA57-style static-pivot perturbation for a 2×2 symmetric block
/// `[[a00, a10], [a10, a11]]`. Returns `Some((a00_new, a11_new))` when
/// the smaller `|eigenvalue|` is `< abs_floor`, otherwise `None`. The
/// returned block has the same off-diagonal `a10`; the diagonal entries
/// are shifted by `τ` with sign matched to push `λ_min` toward
/// `± abs_floor`. This bends the small eigenvalue away from zero while
/// leaving `λ_max` shifted by the same `τ` (changing its magnitude by
/// at most `τ`).
///
/// Pre-condition: `abs_floor > 0.0`. With `abs_floor == 0.0` returns
/// `None` (knob disabled).
///
/// Cost: one `sym2_eigenvalues` call (constant time). Caller writes
/// the returned diagonals back into the L storage before computing
/// `det` and counting inertia.
#[inline]
fn perturb_2x2_to_floor(a00: f64, a10: f64, a11: f64, abs_floor: f64) -> Option<(f64, f64)> {
    if abs_floor <= 0.0 {
        return None;
    }
    let (lam1, lam2) = sym2_eigenvalues(a00, a10, a11);
    // λ_min by absolute value (the "small" eigenvalue we want to push).
    let (lam_small, lam_other) = if lam1.abs() <= lam2.abs() {
        (lam1, lam2)
    } else {
        (lam2, lam1)
    };
    if lam_small.abs() >= abs_floor {
        return None;
    }
    // Push λ_small to ±abs_floor. Sign: preserve current sign of
    // λ_small; if λ_small == 0.0, push toward sign of λ_other (keeps
    // the (+,-) / (+,+) / (-,-) signature unambiguous); if both are
    // zero, push positive (matches `perturb_to_floor` convention).
    let target = if lam_small > 0.0 {
        abs_floor
    } else if lam_small < 0.0 {
        -abs_floor
    } else if lam_other > 0.0 {
        abs_floor
    } else if lam_other < 0.0 {
        -abs_floor
    } else {
        abs_floor
    };
    let tau = target - lam_small;
    Some((a00 + tau, a11 + tau))
}

impl Default for BunchKaufmanParams {
    fn default() -> Self {
        let zero_tol = f64::EPSILON;
        Self {
            alpha: (1.0 + 17f64.sqrt()) / 8.0, // ≈ 0.6404
            zero_tol,
            zero_tol_2x2: zero_tol * zero_tol,
            null_pivot_tol: zero_tol,
            null_pivot_tol_2x2: zero_tol * zero_tol,
            on_zero_pivot: ZeroPivotAction::Fail,
            pivot_threshold: 0.0,
            block_size: 64,
            fma: false,
            tpp_method: TppMethod::Plain,
            static_pivot_floor: 0.0,
            intrafront_parallel: false,
            fma_min_front_rows: None,
            interrupt: None,
        }
    }
}

/// Resolve the effective FMA flag for a front of `nrow` rows under
/// `params`. Returns `true` when the global [`BunchKaufmanParams::fma`]
/// is set, or when the per-front size gate
/// [`BunchKaufmanParams::fma_min_front_rows`] is armed and this front is
/// at least that tall (`nrow >= t`). Gating on `nrow` (not `nrow * ncol`
/// area) is deliberate: the throughput-dominant fronts on real conic
/// KKTs are tall and thin (large `nrow`, small `ncol`), so an area gate
/// misses them. Issue #99 Lever 3.
#[inline]
pub(crate) fn effective_front_fma(params: &BunchKaufmanParams, nrow: usize) -> bool {
    params.fma || params.fma_min_front_rows.is_some_and(|t| nrow >= t)
}

/// Issue #262: refuse a non-finite equilibration vector; the solve
/// multiplies by it. `L` and `D` are covered by [`check_factor_exit`].
fn check_equilibration_finite(d_eq: &[f64]) -> Result<(), FeralError> {
    match crate::numeric::solver::first_non_finite(d_eq) {
        None => Ok(()),
        Some(i) => Err(FeralError::NumericalOverflow(format!(
            "dense equilibration factor {i} is non-finite ({})",
            d_eq[i]
        ))),
    }
}

/// Factorization result: P·L·D_bk·Lᵀ·Pᵀ = D_eq·A·D_eq.
#[derive(Debug)]
pub struct Factors {
    pub n: usize,
    /// Unit lower triangular L in full n×n column-major storage.
    /// Diagonal entries are 1.0 (stored explicitly).
    pub l: Vec<f64>,
    /// D_bk diagonal entries in pivot order. Length n.
    pub d_diag: Vec<f64>,
    /// D_bk sub-diagonal entries. Length n. Zero for 1×1 pivots.
    pub d_subdiag: Vec<f64>,
    /// BK pivot permutation (forward). Length n.
    /// perm[i] = j means original row j was moved to pivot position i.
    pub perm: Vec<usize>,
    /// Inverse permutation. perm_inv[perm[i]] == i for all i.
    pub perm_inv: Vec<usize>,
    /// Equilibration scaling diagonal D_eq. Length n.
    pub d_eq: Vec<f64>,
    /// True when the factor is approximate and a residual check / iterative
    /// refinement is advised. Set by any of: a `ForceAccept`'d zero pivot,
    /// a `PerturbToEps` perturbation, an F-01 rank-deficiency band pivot
    /// (sign-fallback), an MA57-style static-pivot floor perturbation, or
    /// growth flagging (`|L_ij| > L_GROWTH_THRESHOLD`). (D9,
    /// repo-review-2026-06-09.md: previously documented as ForceAccept-only.)
    pub needs_refinement: bool,
    /// 1×1 pivot floor copied from BunchKaufmanParams at factor time.
    ///
    /// No longer gates the D-block solve (issue #116): the solve divides by
    /// any nonzero `d_diag[k]` and skips only force-zeroed pivots, which the
    /// factor marks by setting `d_diag[k]` to exactly `0.0` (and clearing the
    /// L column). The old `|d| <= zero_tol` skip wrongly dropped *live*
    /// small-but-nonzero pivots (rook rescue, static/PerturbToEps floor, F-01
    /// band) whose L column is intact and which must be divided by. Retained
    /// as an informational field for callers. See
    /// dev/plans/threshold-mismatch-fix.md for the original (superseded) gate.
    pub zero_tol: f64,
    /// 2×2 pivot block threshold (matches BunchKaufmanParams::zero_tol_2x2).
    pub zero_tol_2x2: f64,
}

/// Factor a symmetric indefinite matrix using Bunch-Kaufman pivoting.
/// Applies equilibration transparently before factoring.
pub fn factor(
    matrix: &crate::dense::matrix::SymmetricMatrix,
    params: &BunchKaufmanParams,
) -> Result<(Factors, Inertia), FeralError> {
    matrix.validate()?;
    let n = matrix.n;

    // Apply equilibration
    let d_eq = crate::dense::equilibrate::equilibrate_scaling(matrix);

    // Copy the lower triangle into a working array, applying equilibration
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            a[j * n + i] = d_eq[i] * matrix.data[j * n + i] * d_eq[j];
        }
    }

    // Initialize permutation as identity
    let mut perm: Vec<usize> = (0..n).collect();

    // Storage for D block subdiagonal
    let mut subdiag = vec![0.0; n];

    // Inertia counts
    let mut pos = 0usize;
    let mut neg = 0usize;
    let mut zero = 0usize;
    let mut needs_refinement = false;
    // Local n_tiny sink — `factor()` returns the legacy top-level `Factors`
    // which has no n_tiny field. Frontal entry points expose it via
    // `FrontalFactors::n_tiny`.
    let mut n_tiny = 0usize;
    let mut n_threshold_fail_accepts = 0usize;

    let alpha = params.alpha;
    let mut k = 0;

    // Fused update+argmax: the previous pivot's update computes γ₀ and r
    // for the next column, avoiding a redundant O(n) scan. On the first
    // iteration (or after a swap invalidates fused values), we fall back
    // to column_offdiag_max.
    let mut fused_gamma0 = 0.0f64;
    let mut fused_r = 0usize;
    let mut have_fused = false;

    while k < n {
        let remaining = n - k;

        if remaining == 1 {
            // Last pivot: always 1×1
            let mut d = a[k * n + k];

            // Issue #38: MA57-style static-pivot perturbation on the
            // trailing 1×1. Same semantics as `do_1x1_pivot`: floor
            // before any rejection logic, count by sign, mark
            // needs_refinement.
            if params.static_pivot_floor > 0.0 && d.abs() < params.static_pivot_floor {
                d = perturb_to_floor(d, params.static_pivot_floor);
                a[k * n + k] = d;
                needs_refinement = true;
                n_tiny += 1;
                if d > 0.0 {
                    pos += 1;
                } else {
                    neg += 1;
                }
                k += 1;
                continue;
            }

            if d.abs() <= params.zero_tol {
                match params.on_zero_pivot {
                    ZeroPivotAction::ForceAccept => {
                        // Issue #54: SSIDS-aligned policy. A strict-zero
                        // 1×1 pivot is recorded in the `zero` bucket, not
                        // routed to `pos`/`neg` by `sign(d)`. SSIDS
                        // (`NumericSubtree.hxx:259-267`) and MA57 both
                        // place these pivots in `zero` and emit a
                        // rank-deficient warning. The previous Issue #42
                        // rule split them by IEEE sign — which is post-
                        // Schur-update rounding noise, not algebra — and
                        // destabilised the IPM δ cascade on
                        // `nuffield2_trap` (#54).
                        needs_refinement = true;
                        zero += 1;
                    }
                    ZeroPivotAction::Fail => {
                        return Err(FeralError::NumericallyRankDeficient);
                    }
                    ZeroPivotAction::PerturbToEps { abs_floor } => {
                        let d_new = perturb_to_floor(d, abs_floor);
                        a[k * n + k] = d_new;
                        needs_refinement = true;
                        n_tiny += 1;
                        if d_new > 0.0 {
                            pos += 1;
                        } else {
                            neg += 1;
                        }
                    }
                }
            } else if matches!(params.on_zero_pivot, ZeroPivotAction::ForceAccept)
                && d.abs() <= params.null_pivot_tol
            {
                // F-01 band: sign-fallback (2026-05-17). Pivot is
                // above zero_tol but inside the rank-deficiency floor.
                // Count by sign (small but nonzero) and flag for
                // iterative refinement. The original "always zero"
                // rule violated the MUMPS/SSIDS consensus contract
                // on borderline matrices like FBRAIN3LS_0839 (#39).
                // See `BunchKaufmanParams::null_pivot_tol` doc and
                // `dev/research/f01-rankdef-underreporting.md`
                // (2026-05-17 addendum) for the trade-off analysis.
                needs_refinement = true;
                if d > 0.0 {
                    pos += 1;
                } else {
                    neg += 1;
                }
            } else if d > 0.0 {
                pos += 1;
            } else {
                neg += 1;
            }
            k += 1;
            continue;
        }

        // Step 1: Find γ₀ = max off-diagonal magnitude in column k
        // Use fused values from previous update when available.
        let (gamma0, r) = if have_fused {
            have_fused = false;
            (fused_gamma0, fused_r)
        } else {
            column_offdiag_max(&a, n, k)
        };

        if gamma0 == 0.0 {
            // Column is zero off-diagonal: 1×1 pivot (matrix reducible)
            count_1x1_inertia(
                &mut a,
                n,
                k,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
            )?;
            set_l_column_identity(&mut a, n, k)?;
            // No fused values — next column wasn't updated
            k += 1;
            continue;
        }

        // Step 3: Test if A[k,k] is acceptable as 1×1 pivot
        let akk = a[k * n + k].abs();
        if akk >= alpha * gamma0 {
            // Accept A[k,k] as 1×1 pivot, no swap — fused values are valid
            let (ng, nr) = do_1x1_pivot(
                &mut a,
                n,
                k,
                gamma0,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
            )?;
            fused_gamma0 = ng;
            fused_r = nr;
            have_fused = k + 1 < n;
            k += 1;
            continue;
        }

        // Step 4: Compute γᵣ = max off-diagonal magnitude in symmetric row/column r
        let gamma_r = symmetric_row_offdiag_max(&a, n, k, r);

        // Step 5: Test if A[r,r] is acceptable as 1×1 pivot (swap k↔r).
        // Order note (issue #134 F, `dev/decisions.md` 2026-11-19): this
        // swap-in 1×1 test runs BEFORE the LAPACK extension test below;
        // `dsytf2` and Bunch & Kaufman (1977) run them the other way round.
        // Both are bounded-growth 1×1 pivots and inertia is unchanged
        // (Sylvester); only L/perm differ when both hold. Kept for bit
        // stability; pinned by `issue_134f_pivot_order_tests`.
        let arr = a[r * n + r].abs();
        if arr >= alpha * gamma_r {
            // Swap invalidates any fused column — re-scan next iteration
            swap_rows_cols(&mut a, n, k, r, &mut perm);
            let (ng, nr) = do_1x1_pivot(
                &mut a,
                n,
                k,
                gamma_r,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
            )?;
            fused_gamma0 = ng;
            fused_r = nr;
            have_fused = k + 1 < n;
            k += 1;
            continue;
        }

        // Step 6: LAPACK extension — test if A[k,k] still usable
        if akk * gamma_r >= alpha * gamma0 * gamma0 {
            // No swap — fused values are valid
            let (ng, nr) = do_1x1_pivot(
                &mut a,
                n,
                k,
                gamma0,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
            )?;
            fused_gamma0 = ng;
            fused_r = nr;
            have_fused = k + 1 < n;
            k += 1;
            continue;
        }

        // Step 7: 2×2 pivot using rows/columns {k, r}
        if r != k + 1 {
            swap_rows_cols(&mut a, n, k + 1, r, &mut perm);
        }

        // Duff-Reid 2×2 growth bound (MUMPS dfac_front_aux.F:1599-1606).
        // See the corresponding comment in factor_frontal().
        let d11_v = a[k * n + k];
        let d21_v = a[k * n + (k + 1)];
        let d22_v = a[(k + 1) * n + (k + 1)];
        let det_v = d11_v * d22_v - d21_v * d21_v;
        let absdet = det_v.abs();
        let mut rmax = 0.0f64;
        let mut tmax = 0.0f64;
        for i in (k + 2)..n {
            let v0 = a[k * n + i].abs();
            if v0 > rmax {
                rmax = v0;
            }
            let v1 = a[(k + 1) * n + i].abs();
            if v1 > tmax {
                tmax = v1;
            }
        }
        let amax = d21_v.abs();
        let u = params.pivot_threshold;
        let growth_fail = (d22_v.abs() * rmax + amax * tmax) * u > absdet
            || (d11_v.abs() * tmax + amax * rmax) * u > absdet;

        if growth_fail {
            // 2×2 rejected by the Duff-Reid growth bound. Fall back to a
            // single 1×1 at k with the column-relative threshold. The
            // second position (k+1) is revisited on the next iteration.
            let (ng, nr) = do_1x1_pivot(
                &mut a,
                n,
                k,
                gamma0,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
            )?;
            fused_gamma0 = ng;
            fused_r = nr;
            have_fused = k + 1 < n;
            k += 1;
            continue;
        }

        // REG-2 (repo-review-2026-06-09-verification.md): the static-pivot
        // perturbation in `do_2x2_pivot` adds the same τ to *both*
        // diagonals, so for a BK-selected (opposite-sign) 2×2 block it
        // shifts the negative eigenvalue *toward* zero and can land it on
        // exactly zero — a singular perturbed block whose rank-2 update
        // divides by `det == 0` (`t = 1/(d00·d11 − 1)`), writing NaN to D
        // and ±inf to L. Re-gate the *perturbed* block exactly as the
        // frontal/scalar paths do (`ssids_det_floor_fail`, factor.rs:2763
        // / :3779) and fall back to a 1×1 pivot when it fails. No-op at the
        // default `static_pivot_floor == 0` (perturbation never fires), so
        // the BK 2×2 path is byte-identical there.
        if params.static_pivot_floor > 0.0
            && let Some((pd11, pd22)) =
                perturb_2x2_to_floor(d11_v, d21_v, d22_v, params.static_pivot_floor)
            && ssids_det_floor_fail(pd11, d21_v, pd22)
        {
            match params.on_zero_pivot {
                ZeroPivotAction::Fail => {
                    return Err(FeralError::NumericallyRankDeficient);
                }
                ZeroPivotAction::ForceAccept | ZeroPivotAction::PerturbToEps { .. } => {
                    needs_refinement = true;
                }
            }
            let (ng, nr) = do_1x1_pivot(
                &mut a,
                n,
                k,
                gamma0,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
            )?;
            fused_gamma0 = ng;
            fused_r = nr;
            have_fused = k + 1 < n;
            k += 1;
            continue;
        }

        let (ng, nr) = do_2x2_pivot(
            &mut a,
            n,
            k,
            &mut subdiag,
            params,
            &mut pos,
            &mut neg,
            &mut zero,
            &mut needs_refinement,
            &mut n_tiny,
        )?;
        fused_gamma0 = ng;
        fused_r = nr;
        have_fused = k + 2 < n;
        k += 2;
    }

    // Extract L and D from the working array.
    // For 2×2 blocks, the off-diagonal a[k*n+(k+1)] is the D block subdiag
    // (already stored in subdiag), NOT an L entry. L entries for a 2×2 block
    // at {k, k+1} start at row k+2.
    let mut l = vec![0.0; n * n];
    let mut d_diag = vec![0.0; n];

    let mut j = 0;
    while j < n {
        d_diag[j] = a[j * n + j];
        l[j * n + j] = 1.0;

        if j + 1 < n && subdiag[j] != 0.0 {
            // 2×2 block at (j, j+1): L entries start at row j+2
            d_diag[j + 1] = a[(j + 1) * n + (j + 1)];
            l[(j + 1) * n + (j + 1)] = 1.0;
            for i in (j + 2)..n {
                l[j * n + i] = a[j * n + i];
                l[(j + 1) * n + i] = a[(j + 1) * n + i];
            }
            j += 2;
        } else {
            // 1×1 block: L entries start at row j+1
            for i in (j + 1)..n {
                l[j * n + i] = a[j * n + i];
            }
            j += 1;
        }
    }

    // Compute inverse permutation
    let mut perm_inv = vec![0usize; n];
    for (i, &p) in perm.iter().enumerate() {
        perm_inv[p] = i;
    }

    let inertia = Inertia::new(pos, neg, zero);

    check_factor_exit(&l, &d_diag, &subdiag, &mut needs_refinement)?;
    check_equilibration_finite(&d_eq)?;

    Ok((
        Factors {
            n,
            l,
            d_diag,
            d_subdiag: subdiag,
            perm,
            perm_inv,
            d_eq,
            needs_refinement,
            zero_tol: params.zero_tol,
            zero_tol_2x2: params.zero_tol_2x2,
        },
        inertia,
    ))
}

/// Factor a dense symmetric indefinite matrix by treating it as a single
/// fully-summed front and delegating to `factor_frontal(may_delay=false)`.
///
/// Unlike `factor()`, this entry point inherits `factor_frontal`'s safe
/// rejection fallback (via `try_reject_1x1_frontal`): when the 2×2
/// Duff-Reid growth bound fails, the kernel does not divide by a zero
/// pivot, and pivots below the column-relative threshold are either
/// accepted with their correct sign or force-zeroed, with iterative
/// refinement flagged.
///
/// Knight-Ruiz equilibration is applied before the factorization
/// (matching `factor()`'s preprocessing) and `d_eq` is carried on the
/// returned `Factors` for the solve to un-equilibrate.
///
/// Rationale: per `dev/research/task-19-dense-acopp30-expert-consultation.md`,
/// the dense `factor()` entry point is under-constrained for pathological
/// KKT matrices (natural order + u=0 + no `|det|==0` rejection). MUMPS
/// 5.8.2, SPRAL SSIDS, and faer all route such matrices through a single
/// multifrontal / frontal code path. This wrapper gives the bench and
/// other dense callers access to the same safe kernel the sparse path
/// uses, without needing a full symbolic analysis (no AMD/METIS).
pub fn factor_single_front(
    matrix: &crate::dense::matrix::SymmetricMatrix,
    params: &BunchKaufmanParams,
) -> Result<(Factors, Inertia), FeralError> {
    matrix.validate()?;
    let n = matrix.n;

    let d_eq = crate::dense::equilibrate::equilibrate_scaling(matrix);

    // Build an equilibrated scratch SymmetricMatrix for factor_frontal.
    let mut eq_data = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            eq_data[j * n + i] = d_eq[i] * matrix.data[j * n + i] * d_eq[j];
        }
    }
    let eq_matrix = crate::dense::matrix::SymmetricMatrix { n, data: eq_data };

    let front = factor_frontal_blocked(&eq_matrix, n, false, params)?;
    check_equilibration_finite(&d_eq)?;

    // With may_delay=false and ncol=n, nelim==n, contrib is empty, and
    // the FrontalFactors fields map 1:1 to Factors plus d_eq.
    debug_assert_eq!(front.nelim, n);
    debug_assert_eq!(front.n_delayed, 0);
    debug_assert_eq!(front.contrib_dim, 0);

    let inertia = front.inertia;
    let factors = Factors {
        n,
        l: front.l,
        d_diag: front.d_diag,
        d_subdiag: front.d_subdiag,
        perm: widen(front.perm),
        perm_inv: widen(front.perm_inv),
        d_eq,
        needs_refinement: front.needs_refinement,
        zero_tol: front.zero_tol,
        zero_tol_2x2: front.zero_tol_2x2,
    };

    Ok((factors, inertia))
}

/// Result of partial frontal factorization for the multifrontal solver.
#[derive(Debug)]
pub struct FrontalFactors {
    /// Number of rows in the frontal (nrow).
    pub nrow: usize,
    /// Attempted column count (the `ncol` argument passed to `factor_frontal`).
    /// When `may_delay = true` and a pivot is rejected, the kernel may stop
    /// early with `nelim < ncol`; the leftover `ncol - nelim` columns are
    /// carried in the contribution block as delayed pivots. For the root
    /// supernode (`may_delay = false`) this always equals `nelim`.
    pub ncol: usize,
    /// Actually eliminated column count (`nelim ≤ ncol`). Solve loops use
    /// `nelim` as the upper bound of the D-block sweep.
    pub nelim: usize,
    /// L factor: nrow × nelim column-major. Unit diagonal (implicit).
    /// L[j*nrow + i] for i in [0, nrow), j in [0, nelim).
    pub l: Vec<f64>,
    /// D block diagonal (length nelim).
    pub d_diag: Vec<f64>,
    /// D block subdiagonal for 2×2 pivots (length nelim).
    pub d_subdiag: Vec<f64>,
    /// BK pivot permutation of the front's rows (length nrow, `u32` since
    /// issue #268): perm[i] = j means original row j was moved to position
    /// i. The first ncol positions may be permuted (delayed columns are
    /// swapped behind the nelim pivots); ncol..nrow are identity.
    pub perm: Vec<u32>,
    /// Inverse permutation.
    pub perm_inv: Vec<u32>,
    /// Schur complement / delayed-pivot block of dimension
    /// cdim = nrow - nelim, lower triangle only: cdim × cdim
    /// column-major with a zero strict upper triangle from every public
    /// entry; the crate's sequential multifrontal drivers ask for the
    /// lower triangle packed column-major instead. For the first
    /// `ncol - nelim` positions this holds the un-eliminated (delayed)
    /// fully-summed columns; the remaining `nrow - ncol` positions hold
    /// the non-fully-summed trailing rows. When `nelim == ncol` the whole
    /// block is the classic Schur complement S = A22 - L21 * D * L21^T.
    ///
    /// The multifrontal driver may move this `Vec` into the parent's
    /// `ContribBlock` (W-3b) — production paths must read `contrib` only
    /// before storing the `FrontalFactors` into a `NodeFactors`. Direct
    /// callers of `factor_frontal*` (tests, examples, the bit-parity
    /// reference) see the populated `contrib` as documented.
    pub contrib: Vec<f64>,
    /// Dimension of the contribution block (`nrow - nelim`).
    pub contrib_dim: usize,
    /// Number of delayed fully-summed columns in the contribution block,
    /// i.e. `ncol - nelim`. These occupy positions `0..n_delayed` of the
    /// contrib block; positions `n_delayed..contrib_dim` are the
    /// non-fully-summed trailing rows.
    pub n_delayed: usize,
    /// Inertia of the `nelim` eliminated pivots.
    pub inertia: Inertia,
    /// Whether the factor is approximate and a residual check / iterative
    /// refinement is advised. Set by any of: a `ForceAccept`'d zero pivot,
    /// a `PerturbToEps` perturbation, an F-01 rank-deficiency band pivot,
    /// a static-pivot floor perturbation, or growth flagging — not just
    /// ForceAccept (D9, repo-review-2026-06-09.md).
    pub needs_refinement: bool,
    /// Number of pivots rescued by rook search after BK-partial's column-
    /// relative threshold test rejected them (Phase 2.4.3). Zero on
    /// well-conditioned matrices. Aggregated per-front; the multifrontal
    /// driver sums across supernodes.
    pub n_rook_rescues: usize,
    /// Number of pivots perturbed to a static floor during this
    /// factorization. MUMPS-aligned diagnostic counter
    /// (`INFO(25) = NBTINYW` equivalent). Incremented at the three
    /// `perturb_to_floor` / `perturb_sym2x2_to_floor` sites where the
    /// kernel writes a perturbed value into the diagonal. Aggregated
    /// per-front; the multifrontal driver sums across supernodes.
    /// See `dev/research/mumps-perturbation-alignment-2026-05-27.md`
    /// and the issue #55 Phase A plan.
    pub n_tiny: usize,
    /// Number of 1×1 pivots that failed the threshold test
    /// `|d| <= max(u · col_max, null_pivot_tol)` but were accepted live,
    /// with their value unchanged, because the front could not delay them
    /// (`may_delay == false`: a root front or a cascade-break front). These
    /// are the F-01 band (case a') and small-but-nonzero (case b) accepts
    /// in `try_reject_1x1_frontal` / `do_1x1_pivot`. The L column of such
    /// a pivot is divided by `d`, so `|L| <= 1/u` does not hold for it.
    /// Pivots zeroed under `ForceAccept` or floored under `PerturbToEps`
    /// are not counted here (the latter are in [`n_tiny`](Self::n_tiny)).
    /// Issue #213.
    pub n_threshold_fail_accepts: usize,
    /// 1×1 pivot threshold from BunchKaufmanParams (see Factors::zero_tol).
    pub zero_tol: f64,
    /// 2×2 pivot threshold from BunchKaufmanParams.
    pub zero_tol_2x2: f64,
}

/// Outcome of an attempt to accept a 1×1 pivot via `try_reject_1x1_frontal`.
/// The caller uses this to decide whether to continue, force-accept, or
/// break out of the BK loop (SSIDS-style delayed pivoting).
#[derive(Debug, Clone, Copy, PartialEq)]
enum PivotOutcome {
    /// Pivot clears the column-relative threshold; do the rank-1 update.
    Accepted,
    /// Pivot is below threshold; L column has been zeroed and the zero
    /// has been counted. Caller increments k and continues. Only produced
    /// when `may_delay == false`.
    Rejected,
    /// Pivot is below threshold; caller should `break` the BK loop and
    /// let the parent supernode retry this column. Only produced when
    /// `may_delay == true`. The kernel has not mutated any state for
    /// the failed pivot.
    Delayed,
    /// Rook rescue (Phase 2.4.3) found a 2×2 block pivot at `{k, k+1}`
    /// after applying symmetric swaps. The gates (SSIDS det floor,
    /// Duff-Reid growth bound) were checked inside `rook_rescue`. The
    /// caller must count 2×2 inertia, record `subdiag[k] = d21`, apply
    /// `do_2x2_update`, and advance `k` by 2. Emitted only by
    /// `try_reject_1x1_with_rook_rescue`; panel path never sees this.
    AcceptedRook2x2 { d11: f64, d21: f64, d22: f64 },
}

/// Result of one iteration of the scalar BK pivot loop in
/// `factor_frontal`. `scalar_pivot_step` is the extracted per-step body;
/// the caller translates `Advanced(n)` into `k += n` and `Delayed` into
/// a `break` to keep the pre-extraction control flow byte-identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PivotStepResult {
    /// Eliminated `n` columns (1 for a 1×1 pivot, 2 for a 2×2 block).
    Advanced(usize),
    /// Eliminated one column with a 1×1 pivot `d != 0` and scaled it. Its
    /// update of the later columns is left to the caller, who asked for that
    /// (issue #271).
    Pending,
    /// Pivot was delayed (SSIDS-style); caller breaks the loop.
    Delayed,
}

/// Outcome of one `lblt_panel_frontal` invocation. The panel processes a
/// run of pure 1×1 pivots (no row/column swap, no 2×2) using faer-style
/// peek-ahead; any deviation from that path (2×2 candidate, swap
/// candidate, scalar-force condition) terminates the panel and asks the
/// caller to run `scalar_pivot_step` once before re-entering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PanelStatus {
    /// Panel eliminated `bs` 1×1 pivots cleanly.
    Full,
    /// Panel terminated early because the next pivot needed capabilities
    /// the panel doesn't support (2×2 or swap). Caller runs one scalar
    /// pivot step and may re-enter the panel afterwards. The panel
    /// peek-ahead'd column `k + n_elim` (one column) before bailing, so
    /// `apply_blocked_schur` must use `j_start = k + n_elim + 1` to
    /// avoid a double rank-1 update.
    ScalarFallback,
    /// Like `ScalarFallback`, but the panel ALSO peek-ahead'd column
    /// `k + n_elim + 1` while evaluating the no-swap 2×2 fast path
    /// (Phase A, dev/plans/dense-kernel-blas3.md). The 2×2 candidate
    /// failed one of the bail-out tests (swap-1×1 alternative,
    /// LAPACK-extension 1×1 alternative, growth bound, or det floor).
    /// Caller runs one scalar pivot step and uses
    /// `j_start = k + n_elim + 2` in `apply_blocked_schur` to avoid a
    /// double rank-1 update on either pre-updated column.
    ScalarFallbackPeekedNext,
    /// Panel terminated early because the next 1×1 pivot was rejected
    /// under the SSIDS `may_delay == true` contract — the parent
    /// supernode will absorb the delayed columns. Caller applies the
    /// deferred Schur update to trailing columns and breaks out of the
    /// outer loop (no further pivots in this supernode). Only produced
    /// when the caller passed `may_delay == true`.
    Delayed,
}

/// Factor a frontal matrix, eliminating only the first `ncol` columns.
///
/// This is the key dense kernel for the multifrontal solver. Unlike `factor()`,
/// pivot search is RESTRICTED to the first `ncol` rows/columns. Rows ncol..nrow
/// are never swapped into pivot positions, preserving their ordering for the
/// contribution block.
///
/// When `may_delay == true`, the first pivot that fails the column-relative
/// threshold (or the 2×2 Duff-Reid growth bound) causes the kernel to stop
/// early: the leftover `(ncol - nelim)` columns are carried forward in the
/// contribution block as delayed fully-summed columns. The SSIDS `ldlt_tpp`
/// kernel uses this "break on first failure" model — see
/// `dev/research/phase-2.3-delayed-pivoting.md` for the reference.
///
/// When `may_delay == false` (the root supernode or a cascade-break
/// front) and threshold pivoting is on, the front runs in two phases
/// (issue #221): a delay pass that swaps every column no pivot can take
/// to the end of the fully-summed range, then a forced pass over those
/// columns with `may_delay == false` and no rook search, where
/// `on_zero_pivot` (`ForceAccept`, `PerturbToEps`, ...) handles each
/// threshold failure. The blocked kernel runs the same two phases and is
/// bit-identical (`tests/issue_221_forced_front_parity.rs`).
///
/// After eliminating `nelim` pivots, the `(nrow - nelim) × (nrow - nelim)`
/// trailing block of the working matrix is extracted as the contribution
/// block. When `nelim == ncol` this is the classic Schur complement
/// `S = A22 - L21 * D * L21^T`. When `nelim < ncol` the first
/// `(ncol - nelim)` rows/columns of that block are delayed fully-summed
/// columns. No equilibration is applied.
/// Diagnostic per-phase timing sink for `factor_frontal_with_profile`.
/// Populated only when a caller opts in; the `factor_frontal` wrapper
/// passes `None` so production paths are branchless. Used by
/// `src/bin/diag_leaf_profile.rs` (Phase 2.9.2 Step A) to sub-time
/// the kernel and decide whether the arena refactor is worthwhile.
#[doc(hidden)]
#[derive(Default, Debug, Clone, Copy)]
pub struct FrontalProfile {
    pub alloc_copy_ns: u128,
    pub setup_ns: u128,
    pub pivot_loop_ns: u128,
    pub extract_ns: u128,
    pub n_calls: u64,
}

pub fn factor_frontal(
    matrix: &crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
) -> Result<FrontalFactors, FeralError> {
    factor_frontal_with_profile(matrix, ncol, may_delay, params, None)
}

/// Layout of [`FrontalFactors::contrib`]: an explicit argument of every
/// crate-internal kernel entry the multifrontal drivers call; the public
/// entries return `Square`.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContribLayout {
    /// `contrib_dim × contrib_dim` column-major; the lower triangle
    /// (`ci >= cj`) carries the values, the strict upper triangle is zero.
    #[default]
    Square,
    /// The lower triangle packed column-major: column `j` holds rows
    /// `j..contrib_dim`, so [`packed_lower_len`]`(contrib_dim,
    /// contrib_dim)` entries.
    PackedLower,
    /// No entries: the block stays in the front, at rows and columns
    /// `nelim..` of its lower triangle (issue #278).
    InFront,
}

/// Entries in the first `cols` columns of a lower triangle of order `dim`
/// packed column-major (`Σ_{k<cols} (dim − k)`), which is also the offset
/// of column `cols`; the whole triangle (`cols = dim`) has
/// `dim·(dim+1)/2`. The one definition of the packed layout's length,
/// shared by the kernel that writes it, the drivers that hold it and the
/// symbolic plan that sizes it.
#[inline]
pub(crate) fn packed_lower_len(dim: usize, cols: usize) -> usize {
    cols * (2 * dim - cols + 1) / 2
}

/// Largest capacity (entries) any contribution block extracted by
/// [`extract_contrib`] can have, for a block of `len` entries (issue #249):
/// `len` plus an eighth, or plus [`RECYCLE_SMALL`] entries for blocks under
/// `8 · RECYCLE_SMALL`. The memory model (`numeric::memory_model`) relies
/// on this bound.
#[inline]
pub(crate) fn recycle_cap_limit(len: usize) -> usize {
    len + (len / 8).max(RECYCLE_SMALL)
}

/// Slack (entries; 64 KiB) a recycled contribution buffer may always carry,
/// and the block size up to which a too-small pooled buffer is grown in
/// place rather than replaced. Below it the pool keeps the malloc
/// amortisation of issue #13 Phase C for small fronts, where a close-fit
/// rule alone cost ~14% refactor time on the parity KKTs (PR #251 review);
/// above it pinned slack is at most an eighth of the block.
pub(crate) const RECYCLE_SMALL: usize = 1 << 13;

/// Capacity (entries) of the block [`extract_contrib`] builds for `len`
/// entries from a pooled buffer of capacity `pool` (or none). Exactly the
/// rule `extract_contrib` applies, shared with the memory model:
/// - a buffer with `len ≤ capacity ≤ recycle_cap_limit(len)` is reused;
/// - a smaller buffer, for a block of at most [`RECYCLE_SMALL`] entries,
///   is grown by `Vec`'s amortized rule (`max(2 · capacity, len, 4)`);
/// - anything else is freed and the block allocated exactly.
///
/// Never above `recycle_cap_limit(len)`.
#[inline]
pub(crate) fn recycled_block_cap(pool: Option<usize>, len: usize) -> usize {
    match pool {
        Some(cap) if (len..=recycle_cap_limit(len)).contains(&cap) => cap,
        Some(cap) if cap < len && len <= RECYCLE_SMALL => (2 * cap).max(len).max(4),
        _ => len,
    }
}

/// Extract the trailing `(n − offset)²` block of the `n × n` column-major
/// `data` (lower triangle authoritative) in `layout`, into a buffer taken
/// from `pool` (fresh if it is empty). An empty block takes nothing: it
/// owns no allocation and the pool keeps its buffer. Every output cell is written exactly once
/// (issue #56 Lever B), through the spare capacity as `MaybeUninit<f64>` before the length
/// is grown, so `set_len` never exposes uninitialized elements (D6,
/// dev/research/repo-review-2026-06-09.md). Never clones `data` wholesale:
/// its strict upper triangle may hold stale bytes
/// (`SymmetricMatrix::from_pooled_buf`), which would make full-buffer
/// bit-compares nondeterministic (D10).
pub(crate) fn extract_contrib(
    data: &[f64],
    n: usize,
    offset: usize,
    layout: ContribLayout,
    pool: &mut Option<Vec<f64>>,
) -> Vec<f64> {
    let cdim = n - offset;
    let len = match layout {
        ContribLayout::Square => cdim * cdim,
        ContribLayout::PackedLower => packed_lower_len(cdim, cdim),
        ContribLayout::InFront => 0,
    };
    if len == 0 {
        return Vec::new();
    }
    // Issue #249 (rule: `recycled_block_cap`): reuse the pooled buffer when
    // it fits this block within `recycle_cap_limit`, or when it is smaller
    // and the block is small (grown in place, the issue #13 Phase C pool).
    // A much larger buffer would pin its excess for the block's whole life
    // (until the parent assembles it); a smaller one for a large block
    // would be reallocated (copied) and doubled. Otherwise free it and
    // allocate exactly — free it *first*: left to the end of the `match`,
    // it would be live beside the new block.
    let mut contrib = match pool.take() {
        Some(buf) if (len..=recycle_cap_limit(len)).contains(&buf.capacity()) => buf,
        Some(buf) if buf.capacity() < len && len <= RECYCLE_SMALL => buf,
        unfit => {
            drop(unfit);
            Vec::with_capacity(len)
        }
    };
    contrib.clear();
    contrib.reserve(len);
    {
        let spare = contrib.spare_capacity_mut();
        let mut at = 0;
        for cj in 0..cdim {
            if layout == ContribLayout::Square {
                for cell in &mut spare[at..at + cj] {
                    cell.write(0.0);
                }
                at += cj;
            }
            let column = &data[(offset + cj) * n + offset + cj..(offset + cj + 1) * n];
            for (cell, &v) in spare[at..at + column.len()].iter_mut().zip(column) {
                cell.write(v);
            }
            at += column.len();
        }
        debug_assert_eq!(at, len);
    }
    let _pt_zf = phase_timing::start();
    // SAFETY: `contrib` is empty with capacity >= len (`reserve(len)` on
    // the cleared buffer guarantees it), and the loop above initialized every element
    // in 0..len of that spare capacity; `f64` has no
    // Drop, so growing the length exposes only initialized values.
    // CONTRIBZEROFILL_NS brackets only this O(1) length carve-out.
    unsafe {
        contrib.set_len(len);
    }
    phase_timing::stop(&phase_timing::CONTRIBZEROFILL_NS, _pt_zf);
    contrib
}

#[doc(hidden)]
pub fn factor_frontal_with_profile(
    matrix: &crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
    mut profile: Option<&mut FrontalProfile>,
) -> Result<FrontalFactors, FeralError> {
    matrix.validate()?;
    let nrow = matrix.n;

    if ncol > nrow {
        return Err(FeralError::InvalidInput(format!(
            "ncol {} > nrow {}",
            ncol, nrow
        )));
    }
    if ncol == 0 {
        return Ok(FrontalFactors {
            nrow,
            ncol: 0,
            nelim: 0,
            l: Vec::new(),
            d_diag: Vec::new(),
            d_subdiag: Vec::new(),
            perm: (0..nrow as u32).collect(),
            perm_inv: (0..nrow as u32).collect(),
            contrib: extract_contrib(&matrix.data, nrow, 0, ContribLayout::Square, &mut None),
            contrib_dim: nrow,
            n_delayed: 0,
            inertia: Inertia {
                positive: 0,
                negative: 0,
                zero: 0,
            },
            needs_refinement: false,
            n_rook_rescues: 0,
            n_tiny: 0,
            n_threshold_fail_accepts: 0,
            zero_tol: params.zero_tol,
            zero_tol_2x2: params.zero_tol_2x2,
        });
    }

    // Phase: alloc + copy. Public-API callers do not provide a scratch
    // matrix; allocate a working copy here so the in-place kernel can
    // factor without aliasing the caller's borrow. The multifrontal
    // driver bypasses this copy via `factor_frontal_in_place_with_scratch`.
    let t0 = profile.as_ref().map(|_| std::time::Instant::now());
    let mut scratch_data = vec![0.0; nrow * nrow];
    for j in 0..nrow {
        for i in j..nrow {
            scratch_data[j * nrow + i] = matrix.data[j * nrow + i];
        }
    }
    let mut scratch_matrix = crate::dense::matrix::SymmetricMatrix {
        n: nrow,
        data: scratch_data,
    };
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t0) {
        p.alloc_copy_ns += t.elapsed().as_nanos();
    }

    let mut tmp_scratch = FactorScratch::new();
    factor_frontal_in_place_with_scratch_impl(
        &mut scratch_matrix,
        ncol,
        may_delay,
        params,
        &mut tmp_scratch,
        ContribLayout::Square,
        profile,
    )
}

/// Issue #13 — scalar-fallback in-place + scratch-pooled variant of
/// [`factor_frontal`].
///
/// Operates directly on `matrix.data` (treated as scratch) and reuses
/// the caller-supplied `FactorScratch` for the `subdiag` working buffer,
/// removing both the per-call `vec![0.0; nrow*nrow]` copy and the
/// per-call `vec![0.0; nrow]` subdiag allocation that `factor_frontal`
/// pays. Also skips `SymmetricMatrix::validate()`: the multifrontal
/// driver assembles fronts from value-checked CSC data. An assembly sum
/// or a child's Schur update can still overflow; that is refused by
/// `erase_finite` and `check_factor_exit`, not on entry (issue #262).
///
/// Bit-exact with `factor_frontal` on valid (finite) input — identical
/// pivot loop, identical extract logic.
pub(crate) fn factor_frontal_in_place_with_scratch(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
    scratch: &mut FactorScratch,
    contrib_layout: ContribLayout,
) -> Result<FrontalFactors, FeralError> {
    factor_frontal_in_place_with_scratch_impl(
        matrix,
        ncol,
        may_delay,
        params,
        scratch,
        contrib_layout,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn factor_frontal_in_place_with_scratch_impl(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
    scratch: &mut FactorScratch,
    contrib_layout: ContribLayout,
    mut profile: Option<&mut FrontalProfile>,
) -> Result<FrontalFactors, FeralError> {
    let nrow = matrix.n;

    if ncol > nrow {
        return Err(FeralError::InvalidInput(format!(
            "ncol {} > nrow {}",
            ncol, nrow
        )));
    }
    if ncol == 0 {
        return Ok(FrontalFactors {
            nrow,
            ncol: 0,
            nelim: 0,
            l: Vec::new(),
            d_diag: Vec::new(),
            d_subdiag: Vec::new(),
            perm: (0..nrow as u32).collect(),
            perm_inv: (0..nrow as u32).collect(),
            contrib: extract_contrib(
                &matrix.data,
                nrow,
                0,
                contrib_layout,
                &mut scratch.contrib_pool,
            ),
            contrib_dim: nrow,
            n_delayed: 0,
            inertia: Inertia {
                positive: 0,
                negative: 0,
                zero: 0,
            },
            needs_refinement: false,
            n_rook_rescues: 0,
            n_tiny: 0,
            n_threshold_fail_accepts: 0,
            zero_tol: params.zero_tol,
            zero_tol_2x2: params.zero_tol_2x2,
        });
    }

    // Factor in place into the caller's buffer. The pivot kernel reads
    // and writes only the lower triangle (strict upper is never touched).
    let a: &mut [f64] = matrix.data.as_mut_slice();

    // Phase: setup (perm, pooled subdiag, counters)
    let t0 = profile.as_ref().map(|_| std::time::Instant::now());
    let mut perm: Vec<u32> = take_iota(&mut scratch.out.perm, nrow);
    zeroed_exact(&mut scratch.subdiag, nrow);
    let subdiag: &mut [f64] = scratch.subdiag.as_mut_slice();
    let mut pos = 0usize;
    let mut neg = 0usize;
    let mut zero = 0usize;
    let mut needs_refinement = false;
    let mut n_rook_rescues = 0usize;
    let mut n_tiny = 0usize;
    let mut n_threshold_fail_accepts = 0usize;
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t0) {
        p.setup_ns += t.elapsed().as_nanos();
    }

    let t_pivot = profile.as_ref().map(|_| std::time::Instant::now());
    let mut k = 0;
    // MAXFROMM cache: live across `scalar_pivot_step` calls within
    // this front. Always start empty (no prior pivot for `k=0`).
    let mut cached_maxfromm: Option<f64> = None;
    // Fine-grained delayed pivoting (Track A2 / Fix 1): columns still
    // eligible for elimination are [k, ncol_eff). When a pivot delays,
    // `delay_swap_to_boundary` moves the stuck column out to
    // `ncol_eff - 1` and shrinks the range, so a delay forfeits one
    // column instead of the whole supernode tail. `may_delay == false`
    // never yields `Delayed`, so `ncol_eff` then stays `== ncol` and
    // this path is byte-identical to the pre-fix loop.
    let mut ncol_eff = ncol;

    // Issue #221: a front that cannot delay (cascade-break or root) with
    // threshold pivoting on runs in two phases, exactly as the blocked
    // kernel does (`factor_frontal_blocked_in_place_with_scratch`), so
    // the two stay bit-identical:
    // - phase 1 runs with delays enabled: every column gets the full BK /
    //   partner / rook search, and a failing column is swapped to the end
    //   of the fully-summed range by `delay_swap_to_boundary`;
    // - phase 2 factors those leftover columns `[nelim, ncol)` in order
    //   with `may_delay == false` and no rook search (`allow_rook ==
    //   false`), so a threshold-failing 1×1 is force-accepted in place.
    //   The blocked panel takes that decision inline (`force_inline`).
    // Without threshold pivoting nothing can delay, so one pass suffices.
    let two_phase = !may_delay && params.pivot_threshold > 0.0;
    let mut loop_may_delay = may_delay || two_phase;
    let mut allow_rook = true;
    let mut scalar_steps_since_poll = 0usize;
    loop {
        // Factor only the first ncol columns. Pivot search is restricted
        // to [k, ncol_eff); `ncol_eff` shrinks as stuck columns are delayed.
        while k < ncol_eff {
            // Issue #257: cooperative interrupt, every
            // `SCALAR_INTERRUPT_STRIDE` pivot steps. Each step is a
            // rank-1/rank-2 update of the trailing block, so the stride
            // bounds the overshoot at a panel's worth of work while
            // keeping the clock read off tiny fronts. Unarmed: one branch.
            if params.interrupt.is_some() {
                scalar_steps_since_poll += 1;
                if scalar_steps_since_poll >= SCALAR_INTERRUPT_STRIDE {
                    scalar_steps_since_poll = 0;
                    if params.interrupt_triggered() {
                        return Err(FeralError::Interrupted {
                            stage: "numeric_front",
                        });
                    }
                }
            }
            match scalar_pivot_step(
                a,
                nrow,
                ncol_eff,
                k,
                loop_may_delay,
                allow_rook,
                false,
                params,
                &mut perm,
                subdiag,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_rook_rescues,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
                &mut cached_maxfromm,
            )? {
                PivotStepResult::Advanced(n) => k += n,
                PivotStepResult::Pending => {
                    return Err(FeralError::InvalidInput(
                        "internal error: a pivot step left its update pending unasked".to_string(),
                    ));
                }
                PivotStepResult::Delayed => {
                    delay_swap_to_boundary(a, nrow, k, &mut ncol_eff, &mut perm);
                    // The column now at `k` changed; drop the stale
                    // MAXFROMM stash (it described the swapped-out column).
                    cached_maxfromm = None;
                }
            }
        }
        if two_phase && allow_rook && ncol_eff < ncol {
            ncol_eff = ncol;
            loop_may_delay = false;
            allow_rook = false;
            cached_maxfromm = None;
            continue;
        }
        break;
    }

    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_pivot) {
        p.pivot_loop_ns += t.elapsed().as_nanos();
    }
    let t_extract = profile.as_ref().map(|_| std::time::Instant::now());

    let nelim = k;
    let n_delayed = ncol - nelim;

    // Extract L (nrow × nelim), D diagonal, and contribution block
    let _pt_lx = phase_timing::start();
    let mut l = take_zeroed_f64(&mut scratch.out.l, nrow * nelim);
    let mut d_diag = take_zeroed_f64(&mut scratch.out.d_diag, nelim);

    let mut j = 0;
    while j < nelim {
        d_diag[j] = a[j * nrow + j];
        l[j * nrow + j] = 1.0; // unit diagonal

        if j + 1 < nelim && subdiag[j] != 0.0 {
            // 2×2 block
            d_diag[j + 1] = a[(j + 1) * nrow + (j + 1)];
            l[(j + 1) * nrow + (j + 1)] = 1.0;
            for i in (j + 2)..nrow {
                l[j * nrow + i] = a[j * nrow + i];
                l[(j + 1) * nrow + i] = a[(j + 1) * nrow + i];
            }
            j += 2;
        } else {
            for i in (j + 1)..nrow {
                l[j * nrow + i] = a[j * nrow + i];
            }
            j += 1;
        }
    }
    phase_timing::stop(&phase_timing::LEXTRACT_NS, _pt_lx);

    // Extract the contribution block: the trailing (nrow-nelim) block of
    // `a`, every cell written once (issue #56 Lever B), see
    // `extract_contrib`.
    let _pt_cx = phase_timing::start();
    let contrib = extract_contrib(a, nrow, nelim, contrib_layout, &mut scratch.contrib_pool);
    phase_timing::stop(&phase_timing::CONTRIBEXTRACT_NS, _pt_cx);

    let mut perm_inv = take_zeroed_u32(&mut scratch.out.perm_inv, nrow);
    for (i, &p) in perm.iter().enumerate() {
        perm_inv[p as usize] = i as u32;
    }

    check_factor_exit(&l, &d_diag, &subdiag[..nelim], &mut needs_refinement)?;

    let result = FrontalFactors {
        nrow,
        ncol,
        nelim,
        l,
        d_diag,
        d_subdiag: take_copy_f64(&mut scratch.out.d_subdiag, &subdiag[..nelim]),
        perm,
        perm_inv,
        contrib,
        contrib_dim: nrow - nelim,
        n_delayed,
        inertia: Inertia::new(pos, neg, zero),
        needs_refinement,
        n_rook_rescues,
        n_tiny,
        n_threshold_fail_accepts,
        zero_tol: params.zero_tol,
        zero_tol_2x2: params.zero_tol_2x2,
    };
    if let (Some(p), Some(t)) = (profile, t_extract) {
        p.extract_ns += t.elapsed().as_nanos();
        p.n_calls += 1;
    }
    Ok(result)
}

/// Blocked-panel BK LDLᵀ variant of `factor_frontal` (Phase 2.4.1b).
///
/// **Status: Step 4b GREEN (peek-ahead panel + deferred Schur).**
/// Implements the faer-style blocked kernel described in
/// `dev/plans/phase-2.4.1-blocked-ldlt.md`: a panel processes up to
/// `params.block_size` 1×1 pivots. Before each pivot search, the
/// current column is updated via **replay** — pending rank-1 updates
/// from prior panel pivots are applied in ascending pivot index using
/// the same `schur_kernel::axpy_minus_unroll4_nofma` kernel scalar
/// uses, which makes the per-element accumulation order identical to
/// `factor_frontal`. After the panel, the deferred rank-1 updates are
/// applied to the remaining trailing columns in the same pivot-outer
/// order, again via the bit-exact axpy kernel.
///
/// **Bit-parity guarantee.** Since (i) replay traverses `(i, j)` with
/// updates applied in ascending pivot index — identical to scalar's
/// pivot-outer/column-inner loop — and (ii) both paths use the same
/// axpy kernel, scalar and blocked produce byte-identical
/// `(L, D, perm, inertia, contrib)`. Enforced by `tests/blocked_ldlt.rs`.
///
/// **Fallbacks.** Any of the following routes through `scalar_pivot_step`
/// instead of the panel:
/// - `may_delay == true` (SSIDS-style delayed pivoting — Step 5 target).
/// - `ncol <= params.block_size` (small-front scalar fast path).
/// - Panel encounters a 2×2 candidate (`akk < alpha * gamma0`) or any
///   other non-trivial BK branch — panel returns `ScalarFallback`,
///   caller runs one `scalar_pivot_step` then re-enters the panel.
///
/// The scalar oracle (`factor_frontal`) is retained for correctness
/// and serves as the bit-parity reference.
pub fn factor_frontal_blocked(
    matrix: &crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
) -> Result<FrontalFactors, FeralError> {
    matrix.validate()?;
    let nrow = matrix.n;
    // Clone the lower triangle into a fresh scratch buffer so the
    // in-place entry can factor without aliasing the caller's borrow.
    // Hot-path callers in the multifrontal driver should call
    // `factor_frontal_blocked_in_place` directly to skip this copy.
    // (W-3a from `dev/plans/dense-kernel-speedup.md`.)
    let mut scratch_data = vec![0.0; nrow * nrow];
    for j in 0..nrow {
        for i in j..nrow {
            scratch_data[j * nrow + i] = matrix.data[j * nrow + i];
        }
    }
    let mut scratch = crate::dense::matrix::SymmetricMatrix {
        n: nrow,
        data: scratch_data,
    };
    factor_frontal_blocked_in_place(&mut scratch, ncol, may_delay, params)
}

/// In-place blocked-panel BK LDLᵀ. Factors directly into `matrix.data`
/// (which is treated as scratch storage); on return the lower-triangle
/// content of `matrix.data` is undefined. Skips the input `validate()`
/// scan: the multifrontal driver assembles fronts from a value-checked
/// CSC. A non-finite value that an assembly sum produces anyway is refused
/// during elimination or left in the contribution block, never dropped
/// (issue #262, `erase_finite`).
///
/// W-3a from `dev/plans/dense-kernel-speedup.md`: eliminates the
/// `nrow * nrow` duplicate allocation + lower-triangle copy that the
/// pre-W-3a `factor_frontal_blocked` performed on every call. For
/// CHAINWOO_0000's 1984-row root supernode that copy is 30 MB
/// per supernode call.
pub fn factor_frontal_blocked_in_place(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
) -> Result<FrontalFactors, FeralError> {
    let mut scratch = FactorScratch::new();
    factor_frontal_blocked_in_place_with_scratch(matrix, ncol, may_delay, params, &mut scratch)
}

/// Issue #13 Phase A — pooled-scratch variant of
/// [`factor_frontal_blocked_in_place`]. The caller-supplied `scratch`
/// holds the `subdiag` and `d_panel` working buffers; repeated calls
/// across a single `FactorScratch` lifetime amortise those two
/// allocations per supernode. The returned `FrontalFactors` still
/// owns its `l`/`d_diag`/`d_subdiag`/`perm`/`perm_inv`/`contrib`
/// Vecs — phase C (deferred) would extend the pooling there.
///
/// Bit-exact with [`factor_frontal_blocked_in_place`]: the scratch
/// buffers are `clear()`+`resize()`d on entry so a warm scratch from
/// a prior call (even of a different `nrow`) is indistinguishable
/// from a fresh `FactorScratch::new()`.
pub fn factor_frontal_blocked_in_place_with_scratch(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
    scratch: &mut FactorScratch,
) -> Result<FrontalFactors, FeralError> {
    factor_frontal_blocked_with_layout(
        matrix,
        ncol,
        may_delay,
        params,
        scratch,
        ContribLayout::Square,
    )
}

/// [`factor_frontal_blocked_in_place_with_scratch`] returning
/// [`FrontalFactors::contrib`] in `contrib_layout` (the multifrontal
/// drivers' layout of held blocks).
pub(crate) fn factor_frontal_blocked_with_layout(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
    scratch: &mut FactorScratch,
    contrib_layout: ContribLayout,
) -> Result<FrontalFactors, FeralError> {
    let nrow = matrix.n;

    // Issue #99 Lever 3: opt-in per-front FMA size gate. When
    // `fma_min_front_area` is armed and this front's trailing area is
    // large enough, factor it with the FMA trailing-Schur kernels even
    // if the global `fma` flag is off. Shadow `params` with a local
    // clone only when the gate actually changes the flag, so the common
    // (unarmed) path pays nothing; everything downstream reads
    // `params.fma` unchanged.
    let gated_params;
    let params: &BunchKaufmanParams = {
        let eff = effective_front_fma(params, nrow);
        if eff != params.fma {
            gated_params = BunchKaufmanParams {
                fma: eff,
                ..params.clone()
            };
            &gated_params
        } else {
            params
        }
    };

    if ncol > nrow {
        return Err(FeralError::InvalidInput(format!(
            "ncol {} > nrow {}",
            ncol, nrow
        )));
    }
    if ncol == 0 {
        return Ok(FrontalFactors {
            nrow,
            ncol: 0,
            nelim: 0,
            l: Vec::new(),
            d_diag: Vec::new(),
            d_subdiag: Vec::new(),
            perm: (0..nrow as u32).collect(),
            perm_inv: (0..nrow as u32).collect(),
            contrib: extract_contrib(
                &matrix.data,
                nrow,
                0,
                contrib_layout,
                &mut scratch.contrib_pool,
            ),
            contrib_dim: nrow,
            n_delayed: 0,
            inertia: Inertia {
                positive: 0,
                negative: 0,
                zero: 0,
            },
            needs_refinement: false,
            n_rook_rescues: 0,
            n_tiny: 0,
            n_threshold_fail_accepts: 0,
            zero_tol: params.zero_tol,
            zero_tol_2x2: params.zero_tol_2x2,
        });
    }

    // Phase 2.4.1c triage hook. When `FORCE_SCALAR_FRONTAL` is set,
    // delegate to `factor_frontal` unconditionally so a binary can
    // run the multifrontal driver with either kernel without
    // patching call sites. This is a diagnostic flag only — the
    // default (false) preserves the production dispatch.
    if FORCE_SCALAR_FRONTAL.load(std::sync::atomic::Ordering::Relaxed) {
        return factor_frontal(matrix, ncol, may_delay, params);
    }

    // Issue #9 Step 2 dispatch: 32×32 fully-summed fronts go through the
    // block-32 entry, whose eager `do_1x1_update` / `do_2x2_update` route
    // to the block-32 SIMD body (`update_1x1_block32` quad/dual/single
    // tiling) at n==32. The panel path (`lblt_panel_frontal`) was leaving
    // the batched-source quad kernel unused at bs==ncol==32 because
    // `j_start = k + n_elim == nrow` skips `apply_blocked_schur_panel`;
    // the eager-update path uses the quad kernel for every trailing tile
    // of 4 columns.
    //
    // D7: route the 32×32 front through `factor_block32`, the in-place
    // pooled-scratch production entry. It factors directly into
    // `matrix.data` reusing the caller's `scratch` and delegates to
    // `factor_frontal_in_place_with_scratch` (bit-exact with the
    // `factor_frontal` oracle for both lblt_panel_frontal and the block-32
    // SIMD body), paying none of the public `factor_frontal` entry's
    // overhead — a `validate()` re-scan, an n×n working copy, and a
    // throwaway `FactorScratch` — which would defeat the whole purpose of
    // this W-3a in-place path (issue #13).
    if nrow == crate::dense::block_ldlt32::BLOCK_SIZE
        && ncol == crate::dense::block_ldlt32::BLOCK_SIZE
    {
        return crate::dense::block_ldlt32::factor_block32(
            matrix,
            ncol,
            may_delay,
            params,
            scratch,
            contrib_layout,
        );
    }

    // Fallback conditions where the panel offers no advantage.
    // Delegation preserves parity trivially.
    //
    // W-1 (`dev/plans/dense-kernel-speedup.md`): engage the deferred-Schur
    // panel for any `ncol >= PANEL_MIN_NCOL`. Previously the gate was
    // `ncol > bs` (where `bs = params.block_size`, default 64), which
    // sent every 32×32 CHAINWOO root supernode (62% of factor time on
    // CHAINWOO_0000) through the scalar `factor_frontal` path. The
    // panel kernel `lblt_panel_frontal` already handles small-`bs`
    // dispatches; we widen the gate and clamp the working block size
    // to `min(params.block_size, ncol)` so a single panel pass covers
    // the entire elimination range when `ncol <= params.block_size`.
    const PANEL_MIN_NCOL: usize = 8;
    let bs = params.block_size.min(ncol);
    // Issue #271: the run kernel makes the loop below the faster one for
    // narrow fronts too. They never enter the panel, only its scalar tail.
    let run_kernel = nrow >= front_kernel::MIN_ROWS && packed_simd_enabled();
    if params.block_size < 2 || (ncol < PANEL_MIN_NCOL && !run_kernel) {
        // Issue #13: route the scalar fallback through the in-place,
        // scratch-pooled variant. The public `factor_frontal` entry
        // would re-validate `matrix.data` (a redundant NaN/Inf scan)
        // and clone the lower triangle into a fresh `nrow*nrow` buffer
        // (a redundant copy: the panel-fallback caller already holds
        // the data in `matrix.data` and was about to factor it in
        // place). The `_with_scratch` variant skips both and reuses
        // `scratch.subdiag`/`scratch.contrib_pool` — bit-identical
        // result on finite input.
        return factor_frontal_in_place_with_scratch_impl(
            matrix,
            ncol,
            may_delay,
            params,
            scratch,
            contrib_layout,
            None,
        );
    }

    // Factor in place into the caller's buffer — the kernel reads and
    // writes only the lower triangle (strict upper is never touched),
    // so reusing `matrix.data` is safe. After the panel loop and
    // L/D/contrib extract phases we discard `matrix.data` content.
    let a: &mut [f64] = matrix.data.as_mut_slice();

    let mut perm: Vec<u32> = take_iota(&mut scratch.out.perm, nrow);
    // Issue #13 Phase A: pooled `subdiag` and `d_panel` from caller-supplied
    // scratch. `clear()` + `resize()` preserves capacity across calls so a
    // warm scratch (even with a larger prior `nrow`/`bs`) reuses the heap
    // allocation. Zero-initialised — both buffers are read before write in
    // the may_delay-rejection and panel-bail paths.
    zeroed_exact(&mut scratch.subdiag, nrow);
    zeroed_exact(&mut scratch.d_panel, bs);
    // Take the pack pool out of the scratch so it can be threaded down
    // into the trailing update while `subdiag`/`d_panel` hold their own
    // borrows of `scratch`. Restored at the end of the function; early
    // error returns merely drop the pool (next call re-allocates once).
    let mut pack_pool = std::mem::take(&mut scratch.pack_pool);
    let subdiag: &mut [f64] = scratch.subdiag.as_mut_slice();
    let d_panel: &mut [f64] = scratch.d_panel.as_mut_slice();
    let mut pos = 0usize;
    let mut neg = 0usize;
    let mut zero = 0usize;
    let mut needs_refinement = false;
    let mut n_rook_rescues = 0usize;
    let mut n_tiny = 0usize;
    let mut n_threshold_fail_accepts = 0usize;
    // MAXFROMM cache: live across both scalar-tail steps and the
    // post-panel fallback step within this front. Panel paths do not
    // populate it (the panel processes its own AMAX); the cache is
    // simply None after a panel pass, which forces the next scalar
    // step to do a full scan exactly as it does today.
    let mut cached_maxfromm: Option<f64> = None;

    let mut k = 0;
    // Issue #271: 1 if the update of the pivot at `k - 1`, taken by a scalar
    // step, is still to be applied. The next panel starts with it
    // (`d_panel[0]`), so a pivot the panel hands over, a swap for example,
    // costs no pass over the trailing columns of its own.
    let mut pending = 0;
    // Fine-grained delayed pivoting (Track A2 / Fix 1) — see the plain
    // driver and `delay_swap_to_boundary`. The eligible elimination
    // range is [k, ncol_eff); a delayed pivot is swapped out to the
    // boundary instead of breaking the loop. `may_delay == false` never
    // delays, so `ncol_eff` then stays `== ncol`.
    let mut ncol_eff = ncol;
    // Issue #221: a front that cannot delay (cascade-break or root) runs
    // in two phases when threshold pivoting is on. Phase 1 is the normal
    // blocked pass with delays enabled internally, so every column gets
    // the full BK / partner / rook search and a failing column is swapped
    // to the end of the fully-summed range. Phase 2 factors those stuck
    // columns with `force_inline`: the panel force-accepts them in place
    // with deferred, blocked updates. Before, each one left the panel and
    // paid a rook scan plus an unblocked rank-1 update of the whole
    // trailing matrix, so a front with thousands of them ran at level-2
    // speed (qcqp1000-2c, nql180 after quality escalation). The scalar
    // kernel (`factor_frontal_in_place_with_scratch_impl`) runs the same
    // two phases; every phase-2 scalar step passes `allow_rook == false`
    // to match the panel, which cannot rook inline.
    let two_phase = !may_delay && params.pivot_threshold > 0.0;
    let mut loop_may_delay = may_delay || two_phase;
    let mut force_inline = false;
    loop {
        while k < ncol_eff {
            // Issue #257: cooperative interrupt once per panel (or per
            // scalar-tail pivot, of which there are fewer than
            // `PANEL_MIN_NCOL` per pass). Every iteration does at least
            // `O(nrow)` work and a panel far more, so this is one level out
            // from the kernels, and it is what makes one very wide cascade
            // front (issue #8) interruptible. Returning here drops the
            // scratch taken above, as the other early error returns do.
            // Fronts of fewer than `PANEL_MIN_NCOL` columns are left to the
            // driver's poll between fronts, as before issue #271: they ran in
            // the unblocked kernel and were done before its first poll.
            if ncol >= PANEL_MIN_NCOL && params.interrupt_triggered() {
                return Err(FeralError::Interrupted {
                    stage: "numeric_front",
                });
            }
            let remaining = ncol_eff - k;
            // Scalar tail engages when too few columns are left to amortize
            // the deferred-Schur dispatch. With W-1 the first panel may
            // process all `ncol` columns when `ncol <= bs`; subsequent
            // iterations fall into the scalar tail only once fewer than
            // `PANEL_MIN_NCOL` columns remain (matching the entry gate).
            if remaining < PANEL_MIN_NCOL {
                // Scalar tail: process remaining pivots one at a time.
                // Reborrow `a` (a `&mut [f64]`) so the same binding can be
                // passed across multiple call sites.
                let _pt = phase_timing::start();
                // Issue #271: eliminate the plain 1×1 pivots at the front of
                // the tail together, and leave the column that stops them,
                // with their updates applied, to the scalar step. Zero
                // multipliers are kept, as in `do_1x1_update`.
                if run_kernel && !force_inline {
                    let first = k - pending;
                    let cap = bs.min(remaining + pending);
                    let run = front_kernel::panel_run(
                        &mut *a,
                        nrow,
                        first,
                        pending,
                        cap,
                        &mut *d_panel,
                        usize::MAX,
                        params.fma,
                        plain_1x1_test(params),
                    );
                    let done = run.pivots == cap;
                    if run.pivots > 0 {
                        pos += run.positive;
                        neg += run.negative;
                        cached_maxfromm = None;
                        apply_blocked_schur(
                            &mut *a,
                            nrow,
                            first,
                            run.pivots,
                            first + run.pivots + usize::from(!done),
                            &*d_panel,
                            &*subdiag,
                            params.fma,
                            params.intrafront_parallel,
                            Some(&mut pack_pool),
                        );
                        diag_add(&panel_diag::PIVOTS_INLINE, (run.pivots - pending) as u64);
                        k = first + run.pivots;
                        pending = 0;
                    }
                    if done {
                        phase_timing::stop(&phase_timing::SCALARTAIL_NS, _pt);
                        continue;
                    }
                }
                diag_inc(&panel_diag::SCALAR_TAIL_STEPS);
                let step = scalar_pivot_step(
                    &mut *a,
                    nrow,
                    ncol_eff,
                    k,
                    loop_may_delay,
                    !force_inline,
                    run_kernel && !force_inline && k + 1 < ncol_eff,
                    params,
                    &mut perm,
                    &mut *subdiag,
                    &mut pos,
                    &mut neg,
                    &mut zero,
                    &mut needs_refinement,
                    &mut n_rook_rescues,
                    &mut n_tiny,
                    &mut n_threshold_fail_accepts,
                    &mut cached_maxfromm,
                )?;
                phase_timing::stop(&phase_timing::SCALARTAIL_NS, _pt);
                match step {
                    PivotStepResult::Advanced(n) => {
                        diag_add(&panel_diag::PIVOTS_SCALAR, n as u64);
                        k += n;
                    }
                    PivotStepResult::Pending => {
                        diag_add(&panel_diag::PIVOTS_SCALAR, 1);
                        d_panel[0] = a[k * nrow + k];
                        k += 1;
                        pending = 1;
                    }
                    PivotStepResult::Delayed => {
                        delay_swap_to_boundary(&mut *a, nrow, k, &mut ncol_eff, &mut perm);
                        cached_maxfromm = None;
                    }
                }
                continue;
            }

            // Clamp the panel cap to the remaining elimination range so the
            // last partial panel never peeks past column `ncol - 1`. Without
            // this clamp, when `ncol % bs != 0` the last panel call would
            // read/write columns in the contribution-block region.
            let first = k - pending;
            let panel_cap = bs.min(remaining + pending);
            // The panel rewrites column `k` and beyond; any cached MAXFROMM
            // from a prior scalar fallback no longer describes the post-panel
            // column. Clear so the next scalar step falls back to a full
            // AMAX scan exactly as Plain would.
            cached_maxfromm = None;
            let _pt = phase_timing::start();
            let (n_elim, status) = lblt_panel_frontal(
                &mut *a,
                nrow,
                ncol_eff,
                first,
                pending,
                panel_cap,
                loop_may_delay,
                params,
                &mut pos,
                &mut neg,
                &mut zero,
                &mut needs_refinement,
                &mut n_tiny,
                &mut n_threshold_fail_accepts,
                &mut *d_panel,
                &mut *subdiag,
                &mut perm,
                force_inline,
            )?;
            phase_timing::stop(&phase_timing::PANELFACTOR_NS, _pt);
            // On ScalarFallback and Delayed the panel peek-ahead'd column
            // `first+n_elim` (applied pivots 0..n_elim-1 to it) before deciding
            // it could not pivot. In scalar semantics that column's state at
            // break time already matches what pivots 0..n_elim-1 produce via
            // eager updates, so `apply_blocked_schur` must skip it to avoid
            // a double rank-1 update. On Full the column at `first+n_elim` was
            // not peek-ahead'd, so the deferred update starts there normally.
            let j_start = match status {
                PanelStatus::Full => first + n_elim,
                PanelStatus::ScalarFallback | PanelStatus::Delayed => first + n_elim + 1,
                // Phase A (dev/plans/dense-kernel-blas3.md): the no-swap
                // 2×2 inline path peek-ahead'd col+1 before bailing, so
                // BOTH col=first+n_elim and col+1=first+n_elim+1 already carry the
                // deferred updates from pivots 0..n_elim-1. Skip them
                // both to avoid a double rank-1 update.
                PanelStatus::ScalarFallbackPeekedNext => first + n_elim + 2,
            };
            let _pt = phase_timing::start();
            apply_blocked_schur(
                &mut *a,
                nrow,
                first,
                n_elim,
                j_start,
                &*d_panel,
                &*subdiag,
                params.fma,
                params.intrafront_parallel,
                Some(&mut pack_pool),
            );
            phase_timing::stop(&phase_timing::SCHUR_NS, _pt);
            k = first + n_elim;

            // Phase B-1.5 attribution: count panel outcome and committed pivots.
            diag_add(&panel_diag::PIVOTS_INLINE, (n_elim - pending) as u64);
            pending = 0;
            match status {
                PanelStatus::Full => diag_inc(&panel_diag::PANEL_FULL),
                PanelStatus::ScalarFallback | PanelStatus::ScalarFallbackPeekedNext => {
                    diag_inc(&panel_diag::PANEL_PARTIAL)
                }
                PanelStatus::Delayed => diag_inc(&panel_diag::PANEL_DELAYED),
            }

            match status {
                PanelStatus::Full => {}
                PanelStatus::ScalarFallback | PanelStatus::ScalarFallbackPeekedNext => {
                    // One scalar step to handle the 2×2/swap case the panel declined.
                    if k >= ncol_eff {
                        break;
                    }
                    match scalar_pivot_step(
                        &mut *a,
                        nrow,
                        ncol_eff,
                        k,
                        loop_may_delay,
                        !force_inline,
                        run_kernel && !force_inline && k + 1 < ncol_eff,
                        params,
                        &mut perm,
                        &mut *subdiag,
                        &mut pos,
                        &mut neg,
                        &mut zero,
                        &mut needs_refinement,
                        &mut n_rook_rescues,
                        &mut n_tiny,
                        &mut n_threshold_fail_accepts,
                        &mut cached_maxfromm,
                    )? {
                        PivotStepResult::Advanced(n) => {
                            diag_add(&panel_diag::PIVOTS_SCALAR, n as u64);
                            k += n;
                        }
                        PivotStepResult::Pending => {
                            diag_add(&panel_diag::PIVOTS_SCALAR, 1);
                            d_panel[0] = a[k * nrow + k];
                            k += 1;
                            pending = 1;
                        }
                        PivotStepResult::Delayed => {
                            delay_swap_to_boundary(&mut *a, nrow, k, &mut ncol_eff, &mut perm);
                            cached_maxfromm = None;
                        }
                    }
                }
                // Fine-grained delay (Track A2 / Fix 1): the panel stopped
                // because the pivot at column `k` (the value after the
                // `k += n_elim` above) was rejected under the `may_delay`
                // contract. `apply_blocked_schur` already brought the
                // trailing columns current, so the front is clean — swap
                // the stuck column to the boundary and keep eliminating
                // instead of forfeiting the supernode tail.
                PanelStatus::Delayed => {
                    delay_swap_to_boundary(&mut *a, nrow, k, &mut ncol_eff, &mut perm);
                    cached_maxfromm = None;
                }
            }
        }

        if two_phase && !force_inline && ncol_eff < ncol {
            ncol_eff = ncol;
            loop_may_delay = false;
            force_inline = true;
            cached_maxfromm = None;
            continue;
        }
        break;
    }
    let nelim = k;
    let n_delayed = ncol - nelim;

    // Extract L, D, contrib — identical logic to `factor_frontal`.
    let _pt_lx = phase_timing::start();
    let l = take_unit_lower(&mut scratch.out.l, a, nrow, nelim, subdiag);
    let mut d_diag = std::mem::take(&mut scratch.out.d_diag);
    d_diag.clear();
    d_diag.extend((0..nelim).map(|j| a[j * nrow + j]));
    phase_timing::stop(&phase_timing::LEXTRACT_NS, _pt_lx);

    // Issue #56 Lever B: single write per cell, see `extract_contrib`.
    let _pt_cx = phase_timing::start();
    let contrib = extract_contrib(a, nrow, nelim, contrib_layout, &mut scratch.contrib_pool);
    phase_timing::stop(&phase_timing::CONTRIBEXTRACT_NS, _pt_cx);

    let mut perm_inv = take_zeroed_u32(&mut scratch.out.perm_inv, nrow);
    for (i, &p) in perm.iter().enumerate() {
        perm_inv[p as usize] = i as u32;
    }

    // Return the pack pool to the scratch for the next front.
    scratch.pack_pool = pack_pool;

    check_factor_exit(&l, &d_diag, &subdiag[..nelim], &mut needs_refinement)?;

    Ok(FrontalFactors {
        nrow,
        ncol,
        nelim,
        l,
        d_diag,
        d_subdiag: take_copy_f64(&mut scratch.out.d_subdiag, &subdiag[..nelim]),
        perm,
        perm_inv,
        contrib,
        contrib_dim: nrow - nelim,
        n_delayed,
        inertia: Inertia::new(pos, neg, zero),
        needs_refinement,
        n_rook_rescues,
        n_tiny,
        n_threshold_fail_accepts,
        zero_tol: params.zero_tol,
        zero_tol_2x2: params.zero_tol_2x2,
    })
}

// =============================================================
// SQD (Symmetric Quasi-Definite) fast-path — issue #34
// =====================================================
//
// Vanderbei (1995) Theorem 2.1: every symmetric permutation of
// K = [[-E, A^T], [A, F]] with E, F ≻ 0 admits an LDL^T with purely
// diagonal D. The caller asserts the contract by opting in via
// Solver::with_sqd_mode(true); these kernels skip the Bunch-Kaufman
// 1x1-vs-2x2 selection and run a pure diagonal-pivot loop. Mutually
// exclusive with delayed pivoting (the builder enforces).
//
// Contract enforcement (phase e): each pivot is checked against two
// bounds derived from Gill-Saunders-Shinnerl 1996:
//   (i)  |d_kk|       > zero_tol        (near-zero guard)
//   (ii) max |l_{ik}| <= 1 / sqrt(EPS)  (column-growth guard,
//        ≈ 6.7e7 in f64)
// A trip on either surfaces `FeralError::SqdContractViolated
// { column, pivot }` immediately — never a silent BK fallback.
//
// References: dev/research/sqd-fast-path.md, dev/decisions.md
// 2026-05-16 entry, issue #34.

/// SQD fast-path top-level entry — analog of [`factor`] for a caller
/// who has asserted the Vanderbei (1995) quasi-definite contract.
///
/// Returns the same `Factors` shape as [`factor`] with `d_subdiag`
/// all zero (diagonal D), so existing solve paths handle the result
/// without modification. Equilibration is applied identically to
/// [`factor`].
///
/// Contract violation: `|d| <= params.zero_tol` or the column-growth
/// bound `max |l_{ik}| > 1/sqrt(EPS)` at any column k returns
/// `Err(FeralError::SqdContractViolated { column: k, pivot: d })`.
/// `params.on_zero_pivot` is *ignored*: SQD treats `zero_tol` as a
/// hard contract trip, not a force-accept threshold.
pub fn factor_diagonal(
    matrix: &crate::dense::matrix::SymmetricMatrix,
    params: &BunchKaufmanParams,
) -> Result<(Factors, Inertia), FeralError> {
    matrix.validate()?;
    let n = matrix.n;

    let d_eq = crate::dense::equilibrate::equilibrate_scaling(matrix);

    let mut scratch_data = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            scratch_data[j * n + i] = d_eq[i] * matrix.data[j * n + i] * d_eq[j];
        }
    }
    let mut scratch = crate::dense::matrix::SymmetricMatrix {
        n,
        data: scratch_data,
    };

    let frontal = factor_frontal_diagonal_in_place(&mut scratch, n, params)?;

    // Reshape FrontalFactors into top-level Factors. SQD eliminates
    // every column (nelim == ncol == nrow == n) so the contrib block
    // is empty and perm is identity.
    debug_assert_eq!(frontal.nelim, n, "SQD must eliminate every column");
    debug_assert_eq!(frontal.contrib_dim, 0, "SQD leaves no contribution");
    Ok((
        Factors {
            n,
            l: frontal.l,
            d_diag: frontal.d_diag,
            d_subdiag: frontal.d_subdiag,
            perm: widen(frontal.perm),
            perm_inv: widen(frontal.perm_inv),
            d_eq,
            needs_refinement: frontal.needs_refinement,
            zero_tol: params.zero_tol,
            zero_tol_2x2: params.zero_tol_2x2,
        },
        frontal.inertia,
    ))
}

/// SQD fast-path supernode kernel — analog of
/// [`factor_frontal_blocked_in_place_with_scratch`] for the
/// diagonal-D contract. Factors the first `ncol` columns of
/// `matrix.data` (column-major lower triangle) into `(L, D)` with
/// purely diagonal `D`, leaving the trailing
/// `(nrow - ncol) × (nrow - ncol)` Schur complement in the
/// contribution block. The update kernels are the Bunch-Kaufman path's —
/// only the per-pivot driver differs (no `column_offdiag_max`, no `symmetric_row_offdiag_max`,
/// no `try_reject_1x1_frontal`, no 2x2 branch).
///
/// `may_delay` is implicitly `false` (the SQD-vs-delayed builder
/// invariant is enforced one level up by `Solver::with_sqd_mode`);
/// the kernel has no delayed-pivot machinery.
pub fn factor_frontal_diagonal_in_place(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    params: &BunchKaufmanParams,
) -> Result<FrontalFactors, FeralError> {
    let mut scratch = FactorScratch::new();
    factor_frontal_diagonal_with_layout(matrix, ncol, params, &mut scratch, ContribLayout::Square)
}

/// [`factor_frontal_diagonal_in_place`] returning
/// [`FrontalFactors::contrib`] in `contrib_layout`, with the buffers of
/// `scratch` reused as in [`factor_frontal_blocked_with_layout`].
pub(crate) fn factor_frontal_diagonal_with_layout(
    matrix: &mut crate::dense::matrix::SymmetricMatrix,
    ncol: usize,
    params: &BunchKaufmanParams,
    scratch: &mut FactorScratch,
    contrib_layout: ContribLayout,
) -> Result<FrontalFactors, FeralError> {
    let nrow = matrix.n;

    if ncol > nrow {
        return Err(FeralError::InvalidInput(format!(
            "ncol {} > nrow {}",
            ncol, nrow
        )));
    }
    if ncol == 0 {
        return Ok(FrontalFactors {
            nrow,
            ncol: 0,
            nelim: 0,
            l: Vec::new(),
            d_diag: Vec::new(),
            d_subdiag: Vec::new(),
            perm: (0..nrow as u32).collect(),
            perm_inv: (0..nrow as u32).collect(),
            contrib: extract_contrib(
                &matrix.data,
                nrow,
                0,
                contrib_layout,
                &mut scratch.contrib_pool,
            ),
            contrib_dim: nrow,
            n_delayed: 0,
            inertia: Inertia {
                positive: 0,
                negative: 0,
                zero: 0,
            },
            needs_refinement: false,
            n_rook_rescues: 0,
            n_tiny: 0,
            n_threshold_fail_accepts: 0,
            zero_tol: params.zero_tol,
            zero_tol_2x2: params.zero_tol_2x2,
        });
    }

    let a = matrix.data.as_mut_slice();

    let mut pos = 0usize;
    let mut neg = 0usize;
    // SQD treats `zero_tol` as a contract trip, so the FMA flag is
    // the only `params` field that genuinely matters for the inner
    // kernel. Cache it once.
    let fma = params.fma;

    // Diagonal-only BK substitute. For each pivot:
    //   1. d = a[k,k]; if |d| <= zero_tol, contract violated.
    //   2. Scale L[:, k] by 1/d and update the later columns.
    //   3. Check the L-column growth bound (Gill-Saunders-Shinnerl
    //      1996): max_{i>k} |l_{ik}| <= 1/sqrt(EPS) ≈ 6.7e7. A
    //      violation means the diagonal pivot was too small relative
    //      to its column even though it cleared `zero_tol` — abort
    //      with SqdContractViolated rather than carry forward a
    //      back-error blow-up.
    //   4. Count inertia from the sign of d.
    //
    // Issue #271: in blocks, with the kernels of the plain 1×1 pivots of
    // the Bunch-Kaufman path, bit-identical to the rank-1 loop (which the
    // fronts too small for the kernels still run). The kernel tests step 3
    // before it scales: rounding is monotone, so the largest |l| is the
    // largest entry times |1/d|, rounded.
    let l_growth_bound = 1.0 / f64::EPSILON.sqrt();
    let violates =
        |d: f64, below: f64| d.abs() <= params.zero_tol || below * (1.0 / d).abs() > l_growth_bound;
    scratch.subdiag.clear();
    scratch.subdiag.resize(ncol, 0.0);
    let mut k = 0;
    if nrow >= front_kernel::MIN_ROWS && packed_simd_enabled() {
        let bs = params.block_size.clamp(1, front_kernel::MAX_PIVOTS);
        scratch.d_panel.clear();
        scratch.d_panel.resize(bs.min(ncol), 0.0);
        while k < ncol {
            let cap = bs.min(ncol - k);
            let run = front_kernel::panel_run(
                a,
                nrow,
                k,
                0,
                cap,
                &mut scratch.d_panel,
                usize::MAX,
                fma,
                |d, below| !violates(d, below),
            );
            if run.pivots < cap {
                let column = k + run.pivots;
                return Err(FeralError::SqdContractViolated {
                    column,
                    pivot: a[column * nrow + column],
                });
            }
            pos += run.positive;
            neg += run.negative;
            apply_blocked_schur(
                a,
                nrow,
                k,
                cap,
                k + cap,
                &scratch.d_panel,
                &scratch.subdiag,
                fma,
                params.intrafront_parallel,
                Some(&mut scratch.pack_pool),
            );
            k += cap;
        }
    }
    while k < ncol {
        let d = a[k * nrow + k];
        let below = a[k * nrow + k + 1..(k + 1) * nrow]
            .iter()
            .fold(0.0f64, |max, v| if v.abs() > max { v.abs() } else { max });
        if violates(d, below) {
            return Err(FeralError::SqdContractViolated {
                column: k,
                pivot: d,
            });
        }
        do_1x1_update(a, nrow, k, fma);
        if d > 0.0 {
            pos += 1;
        } else {
            neg += 1;
        }
        k += 1;
    }

    // Extract L (nrow × ncol), D diagonal, and contribution block —
    // the shape matches `factor_frontal_blocked_in_place_with_scratch`
    // so downstream consumers (solver, contribution-block assembler)
    // see no structural difference.
    let nelim = ncol;
    let l = take_unit_lower(&mut scratch.out.l, a, nrow, nelim, &scratch.subdiag);
    let mut d_diag = std::mem::take(&mut scratch.out.d_diag);
    d_diag.clear();
    d_diag.extend((0..nelim).map(|j| a[j * nrow + j]));

    let cdim = nrow - nelim;
    let contrib = extract_contrib(a, nrow, nelim, contrib_layout, &mut scratch.contrib_pool);

    let perm = take_iota(&mut scratch.out.perm, nrow);
    let perm_inv = take_iota(&mut scratch.out.perm_inv, nrow);

    let mut needs_refinement = false;
    check_factor_exit(&l, &d_diag, &[], &mut needs_refinement)?;

    Ok(FrontalFactors {
        nrow,
        ncol,
        nelim,
        l,
        d_diag,
        d_subdiag: take_zeroed_f64(&mut scratch.out.d_subdiag, nelim),
        perm,
        perm_inv,
        contrib,
        contrib_dim: cdim,
        n_delayed: 0,
        inertia: Inertia::new(pos, neg, 0),
        needs_refinement,
        n_rook_rescues: 0,
        n_tiny: 0,
        n_threshold_fail_accepts: 0,
        zero_tol: params.zero_tol,
        zero_tol_2x2: params.zero_tol_2x2,
    })
}

/// Test for a plain 1×1 pivot, given the pivot `d` and the largest entry
/// below it: the Bunch-Kaufman search keeps the diagonal and
/// `try_reject_1x1_frontal` accepts it unperturbed. False on NaN. It repeats
/// the rules of that function; `issue271_plain_pivot_tests` holds the two
/// together.
fn plain_1x1_test(params: &BunchKaufmanParams) -> impl Fn(f64, f64) -> bool + '_ {
    move |d, below| {
        let abs = d.abs();
        below > 0.0
            && abs >= params.alpha * below
            && abs > (params.pivot_threshold * below).max(params.null_pivot_tol)
            && abs > 0.0
            && !(params.static_pivot_floor > 0.0 && abs < params.static_pivot_floor)
    }
}

/// Whether the panel pivots `k..k + n_elim` are all 1×1 with `d != 0`.
fn all_plain_1x1(d_panel: &[f64], subdiag: &[f64], k: usize, n_elim: usize) -> bool {
    d_panel[..n_elim].iter().all(|&d| d != 0.0) && subdiag[k..k + n_elim].iter().all(|&s| s == 0.0)
}

/// Process one blocked panel of up to `bs` pure 1×1 pivots starting at
/// global column `k`. Applies per-column peek-ahead (replay of pending
/// rank-1 updates from prior panel pivots) before each pivot search so
/// the BK test sees the same column state scalar would. Terminates early
/// on any condition the panel cannot handle without a full-state view
/// (2×2 candidate, swap candidate, or — when `may_delay == true` — a
/// delayed pivot from the SSIDS threshold test).
///
/// The first `done` pivots (0 or 1) are already eliminated: 1×1, `d != 0`,
/// scaled, `d_panel` set, their updates pending. They count in `n_elim`.
///
/// On return, `a[k..k+n_elim]` columns hold scaled L columns (or zeroed
/// L columns for rejected pivots), `d_panel[0..n_elim]` holds the
/// pre-scaling diagonals (or 0 for rejected/zero-gamma0 pivots).
/// Columns `[k+n_elim, nrow)` are stale — the caller must apply
/// `apply_blocked_schur` before running further pivot searches or
/// extracting the contribution block.
#[allow(clippy::too_many_arguments)]
fn lblt_panel_frontal(
    a: &mut [f64],
    nrow: usize,
    ncol: usize,
    k: usize,
    done: usize,
    bs: usize,
    may_delay: bool,
    params: &BunchKaufmanParams,
    pos: &mut usize,
    neg: &mut usize,
    zero: &mut usize,
    needs_refinement: &mut bool,
    n_tiny: &mut usize,
    n_threshold_fail_accepts: &mut usize,
    d_panel: &mut [f64],
    subdiag: &mut [f64],
    // Phase A2 (`dev/plans/dense-kernel-w2-2x2-swap.md`): the panel
    // owns the swap-required 2×2 path; it commits row/col swaps via
    // `swap_rows_cols(a, nrow, col+1, r, perm)` and the change must
    // be visible to the caller's L extract step.
    perm: &mut [u32],
    // Issue #221: forced-inline mode for the stuck columns of a front
    // that cannot delay (cascade-break, root). A threshold-failing 1×1,
    // or a 2×2 candidate whose scalar outcome is provably the 1×1 at
    // `col`, is force-accepted at `col` inside the panel (no rook rescue,
    // which would need the stale trailing rows; the scalar forced pass
    // skips rook too), so its update stays deferred and blocked. Every
    // other case bails to `scalar_pivot_step`, keeping bit-parity with
    // the scalar kernel. Only used with `may_delay == false`.
    force_inline: bool,
) -> Result<(usize, PanelStatus), FeralError> {
    debug_assert!(!(force_inline && may_delay));
    let alpha_bk = params.alpha;
    let cap = bs;
    let mut c = done;
    // Forced-inline mode: set when the previous step evaluated the
    // `{col, col+1}` 2×2 (so column `col+1` already carries pivots
    // `0..c-1`) and then took a 1×1 at `col`. The next peek then
    // applies only pivot `c-1`, in the same order the eager path does.
    let mut next_prepeeked = false;
    // Issue #271: while every pivot of the panel so far is a 1×1 with
    // `d != 0`, plain pivots are eliminated in one kernel call. The column
    // the run stops at already carries pivots `0..c`.
    let run_kernel = !force_inline
        && nrow >= front_kernel::MIN_ROWS
        && cap <= front_kernel::MAX_PIVOTS
        && packed_simd_enabled();
    let mut all_1x1 = true;
    while c < cap {
        let mut peeked = false;
        if run_kernel && all_1x1 {
            let run = front_kernel::panel_run(
                a,
                nrow,
                k,
                c,
                cap,
                d_panel,
                done,
                params.fma,
                plain_1x1_test(params),
            );
            *pos += run.positive;
            *neg += run.negative;
            c = run.pivots;
            if c == cap {
                break;
            }
            peeked = true;
        }
        let col = k + c;

        // Peek-ahead: apply pending rank-1 (and rank-2 for accepted
        // panel-internal 2×2's) updates from pivots 0..c.
        if next_prepeeked {
            peek_ahead_replay_from(a, nrow, k, c - 1, c, col, d_panel, subdiag, 0, params.fma);
            next_prepeeked = false;
        } else if !peeked {
            peek_ahead_replay(a, nrow, k, c, col, d_panel, subdiag, done, params.fma);
        }

        // Compute gamma0 + argmax row over rows (col+1)..nrow
        // (unrestricted — matches scalar's gamma0 search, which
        // includes rows ncol..nrow for the BK test even in frontal
        // mode). The argmax row `r` is needed for the no-swap 2×2
        // fast path below.
        let mut gamma0 = 0.0f64;
        let mut r = col + 1;
        for i in (col + 1)..nrow {
            let v = a[col * nrow + i].abs();
            if v > gamma0 {
                gamma0 = v;
                r = i;
            }
        }

        if gamma0 == 0.0 {
            // Zero-column: matches scalar's gamma0==0 branch exactly.
            count_1x1_inertia(
                a,
                nrow,
                col,
                params,
                pos,
                neg,
                zero,
                needs_refinement,
                n_tiny,
            )?;
            set_l_column_identity(a, nrow, col)?;
            // The L column is all zeros (below diagonal); the diagonal is
            // unchanged (or perturbed in place by `count_1x1_inertia`
            // under `PerturbToEps`). Subsequent replay with
            // alpha = (0 * d) = 0 is a no-op, matching scalar.
            d_panel[c] = a[col * nrow + col];
            all_1x1 &= d_panel[c] != 0.0;
            c += 1;
            continue;
        }

        let akk = a[col * nrow + col].abs();
        if akk < alpha_bk * gamma0 {
            // 2×2 candidate. Try the no-swap 2×2 fast path inline
            // (Phase A of dev/plans/dense-kernel-blas3.md). The
            // conditions to accept inline mirror scalar_pivot_step's
            // 2×2 branch but require zero swap and zero rejection:
            //
            //   - argmax row `r` is exactly `col + 1` (so the rank-2
            //     pivot is over consecutive columns; no swap with a
            //     fully-summed row needed)
            //   - `col + 1 < ncol` (the 2×2 stays inside the
            //     fully-summed range)
            //   - `c + 1 < cap` (panel has room for two slots)
            //   - swap-1×1 alternative fails (`arr < alpha * gamma_r`
            //     where r = col+1)
            //   - LAPACK-extension 1×1 alternative fails
            //     (`akk * gamma_r < alpha * gamma0^2`)
            //   - Duff-Reid growth bound passes
            //   - SSIDS scale-invariant det floor passes
            //
            // Any condition fails → bail to scalar_pivot_step which
            // handles all the swap/rejection/rook-rescue branches the
            // panel deliberately does not.
            // Phase A2 (`dev/plans/dense-kernel-w2-2x2-swap.md`):
            // handle the swap-required 2×2 case (`r > col + 1`) inline
            // when `c == 0`. At `c == 0` no pivots are committed, so
            // the deferred state is identical to the scalar state and
            // peek-ahead is a no-op. Reading `arr` at the original `r`
            // and computing `gamma_r` over the un-mutated row matches
            // scalar's pre-swap reads bit-for-bit. Mid-panel
            // (`c > 0`) swap-2×2 still bails to scalar — it requires
            // peek-ahead-of-r plus a row-r-replay primitive that is
            // out of scope for A2.
            let need_swap = r > col + 1;
            // Scalar requires `r < ncol` for any swap (line 2120
            // `r_is_fully_summed = r < ncol`); the swap-2×2 path is
            // gated on the same predicate at line 2167. The no-swap
            // path doesn't need this check (r == col+1 < ncol already).
            let bounds_ok = col + 1 < ncol
                && c + 1 < cap
                && (!need_swap || r < ncol)
                && !DISABLE_PANEL_INLINE_2X2.load(std::sync::atomic::Ordering::Relaxed);
            let allowed = bounds_ok && (!need_swap || c == 0);
            // Forced-inline mode (issue #221) with no inline 2×2: the
            // panel may take the forced 1×1 at `col` itself only when
            // that is provably the decision `scalar_pivot_step` (with
            // `may_delay == false`, no rook) takes, so the blocked and
            // scalar kernels stay bit-identical. With BK's argmax `r`
            // not fully summed there is no swap-to-`r` 1×1, and the
            // scalar step ends in the 1×1 at `col` with `gamma0` (via the
            // LAPACK-extension test, which needs the stale row `r`, or
            // after its 2×2 partner search) unless that partner search
            // finds a 2×2 passing both gates. So:
            // - no fully-summed entry in column `col`: no `k+1` or
            //   `r_fs` partner exists, the 1×1 at `col` is certain;
            // - `a[col, col+1] != 0`: the partner is `col+1`. Peek it and
            //   run the scalar gates; if the 2×2 fails them the result is
            //   the 1×1 at `col` either way, else bail (the LAPACK test
            //   decides, and it needs row `r`);
            // - otherwise (`r_fs` partner, whose gates read a stale
            //   column) bail to the scalar step like the normal panel.
            let r_not_fs = !allowed && force_inline && r >= ncol;
            let mut forced_1x1 = r_not_fs
                && a[col * nrow + col + 1..col * nrow + ncol]
                    .iter()
                    .all(|v| *v == 0.0);
            if r_not_fs
                && !forced_1x1
                && c + 1 < cap
                && a[col * nrow + col + 1] != 0.0
                && params.static_pivot_floor <= 0.0
                && !matches!(params.on_zero_pivot, ZeroPivotAction::Fail)
            {
                // `col + 1 < ncol` here (the entry is fully summed) and
                // `c + 1 < cap`, so `col + 1` is the next panel column
                // and `next_prepeeked` hands it to the next peek.
                peek_ahead_replay(a, nrow, k, c, col + 1, d_panel, subdiag, done, params.fma);
                // Same gates, same arithmetic as `scalar_pivot_step`'s
                // partner branch (no static-pivot perturbation: the
                // floor is off on this path).
                let d11 = a[col * nrow + col];
                let d21 = a[col * nrow + (col + 1)];
                let d22 = a[(col + 1) * nrow + (col + 1)];
                let det = d11 * d22 - d21 * d21;
                let mut rmax = 0.0f64;
                let mut tmax = 0.0f64;
                for i in (col + 2)..nrow {
                    let v0 = a[col * nrow + i].abs();
                    if v0 > rmax {
                        rmax = v0;
                    }
                    let v1 = a[(col + 1) * nrow + i].abs();
                    if v1 > tmax {
                        tmax = v1;
                    }
                }
                let amax = d21.abs();
                let absdet = det.abs();
                let u = params.pivot_threshold;
                let growth_fail = (d22.abs() * rmax + amax * tmax) * u > absdet
                    || (d11.abs() * tmax + amax * rmax) * u > absdet;
                let det_floor_fail = ssids_det_floor_fail(d11, d21, d22);
                // The scalar step sets `needs_refinement` on a det-floor
                // failure only when the LAPACK test fails (unknown here).
                // A threshold-failing 1×1 sets it anyway, so the outcome
                // is ambiguous only for a 1×1 that passes the threshold
                // while the flag is still clear.
                let thr = (params.pivot_threshold * gamma0).max(params.null_pivot_tol);
                let ambiguous_refine = det_floor_fail && !*needs_refinement && d11.abs() > thr;
                if !(growth_fail || det_floor_fail) || ambiguous_refine {
                    diag_inc(&panel_diag::FALLBACK_2X2_NEED_SWAP_OR_BOUND);
                    return Ok((c, PanelStatus::ScalarFallbackPeekedNext));
                }
                forced_1x1 = true;
                next_prepeeked = true;
            }
            if !allowed && !forced_1x1 {
                diag_inc(&panel_diag::FALLBACK_2X2_NEED_SWAP_OR_BOUND);
                return Ok((c, PanelStatus::ScalarFallback));
            }
            // `forced_1x1`: fall through to the forced 1×1 at `col`
            // below. Nothing has been peeked or swapped yet, so the
            // deferred state is intact.
            if allowed {
                if need_swap {
                    // c == 0: state is scalar-equivalent; read arr/gamma_r
                    // at the original `r` row, then bail or commit swap.
                    // Bail returns `ScalarFallback` (no peek-ahead, no
                    // swap committed) — caller resumes at `j_start = k`
                    // and scalar redoes gamma0/r/swap identically.
                    let gamma_r_pre = symmetric_row_offdiag_max(a, nrow, col, r);
                    let arr_pre = a[r * nrow + r].abs();
                    // Same test order as `scalar_pivot_step` (swap-in 1×1
                    // first, then the LAPACK extension), so the bail-outs
                    // below hand scalar the identical decision. Issue #134 F.
                    if arr_pre >= alpha_bk * gamma_r_pre {
                        diag_inc(&panel_diag::FALLBACK_2X2_SWAP_1X1_WINS);
                        return Ok((c, PanelStatus::ScalarFallback));
                    }
                    if akk * gamma_r_pre >= alpha_bk * gamma0 * gamma0 {
                        diag_inc(&panel_diag::FALLBACK_2X2_LAPACK_1X1_WINS);
                        return Ok((c, PanelStatus::ScalarFallback));
                    }
                    // Commit the symmetric swap. After this, the state at
                    // column `col` is identical to scalar's post-swap
                    // state: a[col, col+1] holds the old `gamma0`, the
                    // (col+1, col+1) diagonal holds the old `arr`, and
                    // perm records the col+1 ↔ r swap.
                    swap_rows_cols(a, nrow, col + 1, r, perm);
                    // Fall through to the no-swap accept path; growth/det
                    // bail below uses `ScalarFallback` (no peek-ahead) —
                    // scalar restarts at `col`, sees the swapped state
                    // (its r will now be col+1), redoes the same checks,
                    // and lands in may_delay/ForceAccept identically.
                } else {
                    // No-swap path: peek-ahead col+1 with committed pivots
                    // 0..c-1. Scalar's eager updates have already mutated
                    // col+1 by this point (rank-1 from each prior pivot,
                    // rank-2 from any prior panel-internal 2×2). The
                    // deferred panel state has not. Replay onto col+1 so
                    // the upcoming reads of a[r_idx*..], gamma_r,
                    // growth-bound terms (rmax/tmax), and the L scaling
                    // step see the same state scalar would.
                    //
                    // CRITICAL: any bail-out in this branch MUST return
                    // `ScalarFallbackPeekedNext` (not `ScalarFallback`)
                    // so the caller knows to use `j_start = k + n_elim + 2`
                    // in `apply_blocked_schur` — col+1's deferred updates
                    // have already been applied here.
                    let r_idx = col + 1;
                    peek_ahead_replay(a, nrow, k, c, r_idx, d_panel, subdiag, done, params.fma);
                    let gamma_r = symmetric_row_offdiag_max(a, nrow, col, r_idx);
                    let arr = a[r_idx * nrow + r_idx].abs();
                    if arr >= alpha_bk * gamma_r {
                        diag_inc(&panel_diag::FALLBACK_2X2_SWAP_1X1_WINS);
                        return Ok((c, PanelStatus::ScalarFallbackPeekedNext));
                    }
                    if akk * gamma_r >= alpha_bk * gamma0 * gamma0 {
                        diag_inc(&panel_diag::FALLBACK_2X2_LAPACK_1X1_WINS);
                        return Ok((c, PanelStatus::ScalarFallbackPeekedNext));
                    }
                }

                // 2×2 accepted at (col, col+1) with no swap. Apply the
                // same growth + det-floor checks scalar applies.
                let mut d11 = a[col * nrow + col];
                let d21 = a[col * nrow + (col + 1)];
                let mut d22 = a[(col + 1) * nrow + (col + 1)];

                // Finding D2: mirror scalar_pivot_step's MA57-style
                // static-pivot perturbation (factor.rs:3624-3633). Push the
                // smaller |eigenvalue| up to `static_pivot_floor` *before*
                // the growth/det gates and inertia count, so a sub-floor
                // block is accepted at the floor (with the same
                // `needs_refinement` / `n_tiny` / inertia the scalar path
                // records) rather than accepted unperturbed. Without this
                // the panel and scalar paths diverge in D, L, the refinement
                // flag, and even inertia whenever the knob is on, breaking
                // the documented panel/scalar bit-parity contract.
                if let Some((new_d11, new_d22)) =
                    perturb_2x2_to_floor(d11, d21, d22, params.static_pivot_floor)
                {
                    d11 = new_d11;
                    d22 = new_d22;
                    a[col * nrow + col] = d11;
                    a[(col + 1) * nrow + (col + 1)] = d22;
                    *needs_refinement = true;
                    *n_tiny += 1;
                }

                let det = d11 * d22 - d21 * d21;

                // Duff-Reid 2×2 growth bound — same predicate as
                // scalar_pivot_step:1755-1756.
                let mut rmax = 0.0f64;
                let mut tmax = 0.0f64;
                for i in (col + 2)..nrow {
                    let v0 = a[col * nrow + i].abs();
                    if v0 > rmax {
                        rmax = v0;
                    }
                    let v1 = a[(col + 1) * nrow + i].abs();
                    if v1 > tmax {
                        tmax = v1;
                    }
                }
                let amax = d21.abs();
                let absdet = det.abs();
                let u = params.pivot_threshold;
                let growth_fail = (d22.abs() * rmax + amax * tmax) * u > absdet
                    || (d11.abs() * tmax + amax * rmax) * u > absdet;

                // SSIDS scale-invariant det floor — shared with the solve
                // gate (`d_block_solve`) via `ssids_det_floor_fail`.
                let det_floor_fail = ssids_det_floor_fail(d11, d21, d22);

                if growth_fail || det_floor_fail {
                    // Rejection means scalar will run its
                    // may_delay/ForceAccept branches; the panel can't
                    // reproduce that here without duplicating bookkeeping.
                    diag_inc(&panel_diag::FALLBACK_2X2_GROWTH_OR_DET);
                    if need_swap {
                        // Swap branch: no peek-ahead was done. Scalar
                        // restarts at `k + n_elim`; its own gamma0 search
                        // on the post-swap state finds argmax at col+1
                        // (so `r == col+1`, no second swap) and lands in
                        // the same growth/det reject branch.
                        return Ok((c, PanelStatus::ScalarFallback));
                    }
                    // No-swap branch: col+1 was peek-ahead'd above —
                    // caller must skip it (`j_start = k + n_elim + 2`).
                    return Ok((c, PanelStatus::ScalarFallbackPeekedNext));
                }

                // Inline accept: record D values, scale L block, update
                // inertia, defer the rank-2 trailing update.
                if need_swap {
                    diag_inc(&panel_diag::INLINE_2X2_SWAP_OK);
                }
                let pivot_inertia = count_2x2_inertia_val(d11, d21, d22)?;
                *pos += pivot_inertia.positive;
                *neg += pivot_inertia.negative;
                *zero += pivot_inertia.zero;

                d_panel[c] = d11;
                d_panel[c + 1] = d22;
                subdiag[k + c] = d21;

                // Scale the L block — same operation as do_2x2_update's
                // first loop (factor.rs:2075-2080). The trailing rank-2
                // update is deferred; replay happens via peek_ahead and
                // apply_blocked_schur honoring `subdiag[k+c] != 0`.
                if det.abs() != 0.0 {
                    let inv_det = 1.0 / det;
                    for i in (col + 2)..nrow {
                        let a_ik = a[col * nrow + i];
                        let a_ik1 = a[(col + 1) * nrow + i];
                        a[col * nrow + i] = (d22 * a_ik - d21 * a_ik1) * inv_det;
                        a[(col + 1) * nrow + i] = (d11 * a_ik1 - d21 * a_ik) * inv_det;
                    }
                }

                all_1x1 = false;
                c += 2;
                continue;
            }
        }

        // 1×1 pivot at col, no swap.
        //
        // Issue #117: when rook rescue is enabled (`pivot_threshold > 0`, e.g.
        // the multifrontal default `1e-8`), a below-threshold pivot is exactly
        // where `scalar_pivot_step` would attempt a rook rescue and sign-count
        // the pivot *live*, whereas the panel's non-rook `try_reject_1x1_frontal`
        // would zero-count or delay it — so the blocked and scalar kernels can
        // certify different inertia on the same front. The panel cannot run
        // `rook_rescue` itself (its trailing submatrix is not yet Schur-updated,
        // so the search would read stale entries), so it bails to the scalar
        // path, which re-decides the pivot from up-to-date state. Column `col`
        // is only read here (it is peek-ahead'd — pivots `0..c` applied — and
        // unmutated), so bailing before `try_reject_1x1_frontal` mutates it
        // preserves the `ScalarFallback` contract (`j_start = k+n_elim+1`, same
        // as the `Delayed` return below). When rook is disabled the panel keeps
        // its inline handling, so the default dense path is byte-unchanged.
        let threshold = (params.pivot_threshold * gamma0).max(params.null_pivot_tol);
        if params.pivot_threshold > 0.0 && !force_inline && a[col * nrow + col].abs() <= threshold {
            return Ok((c, PanelStatus::ScalarFallback));
        }

        // Try the column-relative threshold.
        let outcome = try_reject_1x1_frontal(
            a,
            nrow,
            col,
            gamma0,
            may_delay,
            params,
            pos,
            neg,
            zero,
            needs_refinement,
            n_tiny,
            n_threshold_fail_accepts,
        )?;
        match outcome {
            PivotOutcome::Accepted => {
                // Scale L column and record d. Matches `do_1x1_update`'s
                // scale-then-update; rank-1 is deferred to replay.
                let d = a[col * nrow + col];
                if d.abs() != 0.0 {
                    let inv_d = 1.0 / d;
                    for i in (col + 1)..nrow {
                        a[col * nrow + i] *= inv_d;
                    }
                }
                d_panel[c] = d;
                all_1x1 &= d != 0.0;
            }
            PivotOutcome::Rejected => {
                // `try_reject_1x1_frontal` has zeroed the L column and
                // diagonal. d = 0 → replay alpha = 0 → no-op, matching
                // scalar's `do_1x1_update` early-return on d == 0.
                d_panel[c] = 0.0;
                all_1x1 = false;
            }
            PivotOutcome::Delayed => {
                // SSIDS break-on-first-failure contract: the pivot was
                // below threshold and `may_delay == true`. The rejection
                // routine did NOT mutate state for this column, so we
                // return with `n_elim = c` and let the caller apply the
                // deferred Schur to columns `[k+c+1, nrow)`, then break
                // out of the outer loop. Column `k+c` retains its
                // peek-ahead state (pivots 0..c-1 applied), which
                // matches scalar's column state at break time exactly.
                return Ok((c, PanelStatus::Delayed));
            }
            PivotOutcome::AcceptedRook2x2 { .. } => {
                unreachable!("panel path never enables rook rescue")
            }
        }

        c += 1;
    }

    Ok((c, PanelStatus::Full))
}

/// Replay primitive: apply the first `n_committed` panel pivots
/// (those at panel positions `0..n_committed`) to `target_col` in
/// q-ascending order, honoring `subdiag[k+q] != 0` as a 2×2 marker.
/// Bit-exact with the eager scalar path applied to one trailing
/// column: scalar applies rank-1 updates in ascending pivot index, and the
/// inner axpy is the same kernel as in `do_1x1_update`. A zero multiplier is
/// skipped from pivot `keep_zeros` on (it can only change the sign of a
/// zero; the update of a scalar step's pivot never skipped it). Used for the
/// panel's next column (`target_col = k+c`)
/// and by the no-swap 2×2 inline path (where the panel must
/// peek-ahead `target_col = col+1` before reading the second pivot's
/// D values, growth-bound terms, and L scaling inputs).
#[allow(clippy::too_many_arguments)]
fn peek_ahead_replay(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    n_committed: usize,
    target_col: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    keep_zeros: usize,
    fma: bool,
) {
    peek_ahead_replay_from(
        a,
        nrow,
        k,
        0,
        n_committed,
        target_col,
        d_panel,
        subdiag,
        keep_zeros,
        fma,
    );
}

/// [`peek_ahead_replay`] restricted to pivots `q_start..n_committed`.
/// `q_start` must be the first pivot not yet applied to `target_col`
/// and must not split a 2×2 block (issue #221 forced-inline mode only
/// resumes after a 1×1).
#[allow(clippy::too_many_arguments)]
fn peek_ahead_replay_from(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    q_start: usize,
    n_committed: usize,
    target_col: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    keep_zeros: usize,
    fma: bool,
) {
    let col = target_col;
    let mut q = q_start;
    while q < n_committed {
        // Phase A 2×2 (dev/plans/dense-kernel-blas3.md): when pivot
        // q is the start of an inline 2×2 block, replay the rank-2
        // contribution via axpy2 — bit-exact with scalar
        // do_2x2_update:2094.
        if q + 1 < n_committed && subdiag[k + q] != 0.0 {
            let d11 = d_panel[q];
            let d22 = d_panel[q + 1];
            let d21 = subdiag[k + q];
            let q_col = k + q;
            let q1_col = k + q + 1;
            let l_jq = a[q_col * nrow + col];
            let l_jq1 = a[q1_col * nrow + col];
            let dl_jq = d11 * l_jq + d21 * l_jq1;
            let dl_jq1 = d21 * l_jq + d22 * l_jq1;
            // dst = column `col` rows col..nrow; src0/src1 =
            // columns q_col, q1_col rows col..nrow. Disjoint because
            // q1_col < col.
            let (before, rest) = a.split_at_mut(col * nrow);
            let src0 = &before[q_col * nrow + col..q_col * nrow + nrow];
            let src1 = &before[q1_col * nrow + col..q1_col * nrow + nrow];
            let dst = &mut rest[col..nrow];
            if fma {
                schur_kernel::axpy2_minus_unroll4(dst, src0, dl_jq, src1, dl_jq1);
            } else {
                schur_kernel::axpy2_minus_unroll4_nofma(dst, src0, dl_jq, src1, dl_jq1);
            }
            q += 2;
            continue;
        }
        // 1×1 contribution. Scalar's `do_1x1_update` returns early
        // when d == 0; skipping here preserves that no-op behavior
        // bit-exactly.
        let d_q = d_panel[q];
        if d_q.abs() == 0.0 {
            q += 1;
            continue;
        }
        let q_col = k + q;
        let l_jk = a[q_col * nrow + col];
        let alpha = l_jk * d_q;
        if alpha == 0.0 && q >= keep_zeros {
            q += 1;
            continue;
        }
        let (before, rest) = a.split_at_mut(col * nrow);
        let src = &before[q_col * nrow + col..q_col * nrow + nrow];
        let dst = &mut rest[col..nrow];
        if fma {
            schur_kernel::axpy_minus_unroll4(dst, src, alpha);
        } else {
            schur_kernel::axpy_minus_unroll4_nofma(dst, src, alpha);
        }
        q += 1;
    }
}

/// Apply the `n_elim` panel pivots' deferred rank-1 updates to the
/// trailing columns `[j_start, nrow)`.
///
/// W-2 (`dev/plans/dense-kernel-speedup.md`): when every accepted
/// pivot in the panel is a 1×1 (no 2×2 pivots and no rejected
/// pivots), use the rank-`n_elim` accumulator
/// `schur_kernel::schur_panel_minus_nofma` to issue one pulp dispatch
/// per trailing column instead of `n_elim` per column. Per-element
/// accumulation order — and hence bit-pattern — is preserved by
/// applying the per-q `mul + sub` sequentially in register
/// accumulators inside the kernel body.
///
/// The fallback path (rank-1 axpy in q-outer, j-inner order) remains
/// the bit-exact reference. We route to it whenever any pivot is
/// "rejected to zero" (rank-bs would still match because alpha=0 is
/// skipped, but exercising the simpler reference here keeps the
/// fallback honest) or when `n_elim < W2_RANK_BS_MIN` so the
/// per-column alpha-precompute overhead is amortised.
///
/// `j_start` is typically `k + n_elim`, except when the caller had the
/// panel peek-ahead one extra column (`ScalarFallback`), in which case
/// `j_start = k + n_elim + 1` to avoid double-updating the peeked column.
#[allow(clippy::too_many_arguments)]
fn apply_blocked_schur(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    n_elim: usize,
    j_start: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    fma: bool,
    intrafront_parallel: bool,
    pool: Option<&mut PackPool>,
) {
    if n_elim == 0 || j_start >= nrow {
        return;
    }

    // Issue #224 Step 2: a panel that bails after one or two pivots
    // leaves a rank-1/2 flush over the whole trailing block; packing it
    // into tiles buys nothing at that rank, so apply it directly with
    // the packed kernel's exact per-element sequence.
    let tiles = packed_simd_enabled()
        && nrow >= front_kernel::MIN_ROWS
        && all_plain_1x1(d_panel, subdiag, k, n_elim);
    if n_elim <= 2 && packed_schur_enabled() && !tiles {
        apply_small_flush_direct(a, nrow, k, n_elim, j_start, d_panel, subdiag, fma);
        return;
    }

    // Issue #99 Phase B-2: the packed trailing update
    // (`apply_schur_panel_range_packed`) handles a **mixed** 1×1 / 2×2 /
    // zero-d pivot stream byte-exactly — each element walks the pivot
    // stream in order, applying `mul → sub` for 1×1 and the fused
    // `(dl0·L_q + dl1·L_{q+1})` add-then-sub for 2×2, matching the scalar
    // reference and the strided fallback below. So when packing is
    // enabled route **every** panel through it (not only all-1×1),
    // extending the ~8–10× dense-front win to strongly-indefinite fronts
    // and the FMA path (whose rounding drifts more pivots to 2×2).
    if packed_schur_enabled() {
        apply_blocked_schur_panel(
            a,
            nrow,
            k,
            n_elim,
            j_start,
            d_panel,
            subdiag,
            fma,
            intrafront_parallel,
            pool,
        );
        return;
    }

    // --- Strided path (`FERAL_PACKED_SCHUR=0`) ---
    // W-2 fast path: when the panel produced n_elim 1×1 pivots all with
    // non-zero d AND no 2×2 pivots, run the rank-`n_elim` accumulator.
    // The 2×2 gate is a correctness requirement for the *strided* kernel:
    // `schur_panel_minus_*_strided` accumulates per-q sequentially
    // (`acc -= a_q · s_q`), bit-exact with sequential rank-1 axpys but
    // NOT with axpy2's fused `(a_0·s_0 + a_1·s_1)` add-then-sub. (The
    // packed path above lifts this because it walks the stream and emits
    // the fused form for 2×2 pairs.)
    const W2_RANK_BS_MIN: usize = 2;
    let any_zero_d = d_panel.iter().take(n_elim).any(|&d| d.abs() == 0.0);
    let has_2x2 = subdiag[k..k + n_elim].iter().any(|&s| s != 0.0);

    if !any_zero_d && !has_2x2 && n_elim >= W2_RANK_BS_MIN {
        apply_blocked_schur_panel(
            a,
            nrow,
            k,
            n_elim,
            j_start,
            d_panel,
            subdiag,
            fma,
            intrafront_parallel,
            pool,
        );
        return;
    }

    // Fallback: pivot-pair-or-singleton outer loop, kernel inner.
    // Per-element accumulation order matches scalar:
    //   - 1×1 at q: axpy with `alpha = l_jk * d_q` — bit-exact with
    //     do_1x1_update:2057.
    //   - 2×2 at (q, q+1): axpy2 with `(dl_j0, dl_j1)` derived from
    //     the d11/d21/d22 block — bit-exact with do_2x2_update:2085.
    let mut q = 0usize;
    while q < n_elim {
        if q + 1 < n_elim && subdiag[k + q] != 0.0 {
            // 2×2 contribution from cols (q, q+1).
            let d11 = d_panel[q];
            let d22 = d_panel[q + 1];
            let d21 = subdiag[k + q];
            let q_col = k + q;
            let q1_col = k + q + 1;
            for j in j_start..nrow {
                let l_jq = a[q_col * nrow + j];
                let l_jq1 = a[q1_col * nrow + j];
                let dl_jq = d11 * l_jq + d21 * l_jq1;
                let dl_jq1 = d21 * l_jq + d22 * l_jq1;
                // dst, src0, src1 are pairwise disjoint because
                // q_col < q1_col < j.
                let (before, rest) = a.split_at_mut(j * nrow);
                let src0 = &before[q_col * nrow + j..q_col * nrow + nrow];
                let src1 = &before[q1_col * nrow + j..q1_col * nrow + nrow];
                let dst = &mut rest[j..nrow];
                if fma {
                    schur_kernel::axpy2_minus_unroll4(dst, src0, dl_jq, src1, dl_jq1);
                } else {
                    schur_kernel::axpy2_minus_unroll4_nofma(dst, src0, dl_jq, src1, dl_jq1);
                }
            }
            q += 2;
        } else {
            let d_q = d_panel[q];
            if d_q.abs() == 0.0 {
                q += 1;
                continue;
            }
            let q_col = k + q;
            for j in j_start..nrow {
                let l_jk = a[q_col * nrow + j];
                let alpha = l_jk * d_q;
                if alpha == 0.0 {
                    continue;
                }
                let (before, rest) = a.split_at_mut(j * nrow);
                let src = &before[q_col * nrow + j..q_col * nrow + nrow];
                let dst = &mut rest[j..nrow];
                if fma {
                    schur_kernel::axpy_minus_unroll4(dst, src, alpha);
                } else {
                    schur_kernel::axpy_minus_unroll4_nofma(dst, src, alpha);
                }
            }
            q += 1;
        }
    }
}

/// Issue #224 Step 2: deferred-Schur flush of a rank-1 or rank-2 panel
/// (`n_elim <= 2`) as a direct column loop, no packing or tile dispatch.
///
/// Bit-exactness contract: identical, element by element, to the packed
/// tile walk (`apply_schur_panel_range_packed_impl` and
/// `schur_kernel::packed_schur_tiles_*`), whose per-element result
/// depends only on the order of operations applied to that element:
/// - 1×1 at `q` with `d_q != 0` (the packed walk skips `d_q == 0` and
///   nothing else): `b = L[j,q]·d_q`, then `a[i,j] = a[i,j] − b·L[i,q]`
///   (nofma), or one fused `(−b)·L[i,q] + a[i,j]` (fma);
/// - 2×2 at `(0, 1)`: `b0 = d11·L[j,0] + d21·L[j,1]`,
///   `b1 = d21·L[j,0] + d22·L[j,1]`, then
///   `a[i,j] = a[i,j] − (b0·L[i,0] + b1·L[i,1])` (nofma), or two chained
///   fused ops, `b0` first (fma);
/// - pivots applied in ascending `q`; every row `i ≥ j` of every column
///   `j ∈ [j_start, nrow)`.
///
/// Pinned by `tests/blocked_ldlt.rs::test_issue224_small_bail_flush_parity`
/// and the golden digests.
#[allow(clippy::too_many_arguments)]
fn apply_small_flush_direct(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    n_elim: usize,
    j_start: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    fma: bool,
) {
    debug_assert!((1..=2).contains(&n_elim) && k + n_elim <= j_start);
    // Pivot columns `k, k+1` precede `j_start` in column-major order.
    let (head, tail) = a.split_at_mut(j_start * nrow);
    let col0 = &head[k * nrow..(k + 1) * nrow];
    let col1 = if n_elim == 2 {
        &head[(k + 1) * nrow..(k + 2) * nrow]
    } else {
        &head[0..0]
    };
    let pair = n_elim == 2 && subdiag[k] != 0.0;
    for j in j_start..nrow {
        let off = (j - j_start) * nrow;
        let dst = &mut tail[off + j..off + nrow];
        if pair {
            let (d11, d22, d21) = (d_panel[0], d_panel[1], subdiag[k]);
            let (l0, l1) = (col0[j], col1[j]);
            let b0 = d11 * l0 + d21 * l1;
            let b1 = d21 * l0 + d22 * l1;
            let (s0, s1) = (&col0[j..nrow], &col1[j..nrow]);
            if fma {
                let (n0, n1) = (-b0, -b1);
                for ((x, &p), &q) in dst.iter_mut().zip(s0).zip(s1) {
                    *x = n1.mul_add(q, n0.mul_add(p, *x));
                }
            } else {
                for ((x, &p), &q) in dst.iter_mut().zip(s0).zip(s1) {
                    *x -= b0 * p + b1 * q;
                }
            }
        } else {
            for (q, col) in [col0, col1].into_iter().take(n_elim).enumerate() {
                let dq = d_panel[q];
                if dq == 0.0 {
                    continue;
                }
                let b = col[j] * dq;
                let src = &col[j..nrow];
                if fma {
                    let nb = -b;
                    for (x, &p) in dst.iter_mut().zip(src) {
                        *x = nb.mul_add(p, *x);
                    }
                } else {
                    for (x, &p) in dst.iter_mut().zip(src) {
                        *x -= b * p;
                    }
                }
            }
        }
    }
}

/// Rank-`n_elim` deferred-Schur trailing-update path (W-2). Walks
/// trailing columns `[j_start, nrow)` in the outer loop and, for each
/// `j`, builds a length-`n_elim` `alphas` vector then issues a single
/// `schur_kernel::schur_panel_minus_nofma` dispatch covering all
/// `n_elim` rank-1 contributions to the column.
///
/// Caller invariants:
/// - All `d_panel[0..n_elim]` are non-zero (1×1 pivots only). When any
///   d_q is zero, route to the rank-1 fallback in
///   `apply_blocked_schur` to keep the scalar reference honest. (The
///   kernel itself does skip zero alphas, so this gate is a perf
///   knob.)
/// - `j_start <= nrow` and `n_elim > 0`.
///
/// Bit-exactness contract: per-element, the SIMD body issues
/// `acc <- round(acc - round(alpha_q * src_q[i]))` for q in ascending
/// order, the same sequence as the rank-1 reference.
#[allow(clippy::too_many_arguments)]
fn apply_blocked_schur_panel(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    n_elim: usize,
    j_start: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    fma: bool,
    intrafront_parallel: bool,
    pool: Option<&mut PackPool>,
) {
    // Stack-friendly upper bound on n_elim. Sized at 128 to cover
    // the default `params.block_size = 64` and the larger panels
    // tuning experiments (probe_wide_supernode `PROBE_BLOCK_SIZE=128`)
    // want to explore. Stack cost: 4 buffers × 128 × 8 B = 4 KB per
    // call -- acceptable in the hot path.
    //
    // The `assert!` (not `debug_assert!`) is intentional: prior to
    // issue #36 a release build with `block_size > 64` produced a
    // cryptic "range end index N out of range for slice of length 64"
    // panic from the `[..n_elim]` slice below. The named assertion
    // gives a clear failure mode if anyone ever raises block_size
    // past this new ceiling.
    // The trailing columns [j_start, nrow) are each an independent
    // rank-`n_elim` update reading only the pivot panel columns
    // [k, k+n_elim) -- all of which precede `j_start` in column-major
    // memory. Split once at `j_start * nrow`: `head` is the read-only
    // source prefix (it contains the panel) and `tail` the mutable
    // trailing block. The per-range body is bit-exact regardless of how
    // `tail` is partitioned (each column reduced over ascending q on a
    // single thread; no cross-thread reduction), so the serial pass and
    // any `par_chunks_mut` split produce byte-identical results --
    // verified in `src/bin/probe_intrafront_schur.rs` (PR #59).
    let (head, tail) = a.split_at_mut(j_start * nrow);
    let head: &[f64] = head;

    let trailing_cols = nrow - j_start;
    let area = trailing_cols.saturating_mul(n_elim);
    // Fire on the classic area gate OR the shape-aware tall-front gate
    // (issue #99 Lever 1) — the latter catches wide, shallow fronts the
    // area metric misses. OR means no already-parallel front regresses.
    if intrafront_parallel
        && (area >= intrafront_min_area() || intrafront_tall_gate(trailing_cols, n_elim))
    {
        use rayon::prelude::*;
        let ncol = nrow - j_start;
        let nthreads = rayon::current_num_threads().max(1);
        let chunk_cols = intrafront_chunk_cols(ncol, nthreads);
        tail.par_chunks_mut(chunk_cols * nrow)
            .enumerate()
            .for_each(|(ci, block)| {
                let col_start = j_start + ci * chunk_cols;
                // Per-range fresh pack buffers: a shared pool cannot
                // cross the parallel split (and multi-slot pooling is
                // on the tried-and-rejected list). The memory model
                // counts them: `intrafront_pack_bytes`.
                apply_schur_panel_range(
                    head, block, col_start, nrow, k, n_elim, d_panel, subdiag, fma, None,
                );
            });
    } else {
        apply_schur_panel_range(
            head, tail, j_start, nrow, k, n_elim, d_panel, subdiag, fma, pool,
        );
    }
}

/// Apply the panel's deferred rank-`n_elim` updates to one contiguous
/// block of trailing columns `[col_start, col_start + block.len()/nrow)`.
///
/// `head` is the read-only front prefix `a[0 .. j_start*nrow]` holding
/// the pivot panel columns `[k, k+n_elim)`; `block` is the mutable slice
/// of trailing columns to update. Shared per-range body for the serial
/// and intra-front-parallel dispatch in [`apply_blocked_schur_panel`].
///
/// Bit-exact with the pre-refactor single-pass loop: identical alpha
/// values (`l * d`, same order), identical quad/dual/single kernel
/// dispatch, identical ascending-`q` accumulation, identical all-zero
/// skip. Because `head` always covers the full panel
/// (`col_start >= j_start >= k + n_elim`), the kernels read the same
/// source bytes for every column regardless of which column is written --
/// that is what makes any column partition valid.
///
/// `MAX_N_ELIM = 128` upper-bounds the on-stack alpha buffers. The
/// `assert!` (not `debug_assert!`) is intentional: prior to issue #36 a
/// release build with `block_size > 64` produced a cryptic out-of-range
/// slice panic; the named assertion gives a clear failure mode if anyone
/// ever raises `block_size` past this ceiling.
#[allow(clippy::too_many_arguments)]
fn apply_schur_panel_range(
    head: &[f64],
    block: &mut [f64],
    col_start: usize,
    nrow: usize,
    k: usize,
    n_elim: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    fma: bool,
    pool: Option<&mut PackPool>,
) {
    const MAX_N_ELIM: usize = 128;
    assert!(
        n_elim <= MAX_N_ELIM,
        "apply_schur_panel_range: n_elim {} exceeds MAX_N_ELIM {}",
        n_elim,
        MAX_N_ELIM
    );
    let ncol = block.len() / nrow;

    // Issue #99 BLAS-3: the packed, register-tiled trailing update is
    // ~25× faster than the strided per-column kernels below on this
    // hardware (measured `examples/bench_schur_micro`) and **byte-exact**
    // with them — each `A[i,j]` (i>=j) is reduced over ascending q with
    // the identical `mul → sub` (nofma) or `mul_add` (fma). The strided
    // kernels re-read the panel at column-stride `nrow` every q, which
    // cache-thrashes; the packed path reads L1-resident micro-panels.
    // Default on; `FERAL_PACKED_SCHUR=0` restores the strided path for
    // A/B benchmarking and as a safety override.
    if packed_schur_enabled() {
        // Issue #271: a panel of plain 1×1 pivots needs no pivot-stream walk.
        if packed_simd_enabled()
            && nrow >= front_kernel::MIN_ROWS
            && all_plain_1x1(d_panel, subdiag, k, n_elim)
        {
            let mut local = PackPool::default();
            let pool = pool.unwrap_or(&mut local);
            front_kernel::trailing_update(
                head,
                block,
                nrow,
                k,
                col_start,
                &d_panel[..n_elim],
                fma,
                &mut pool.apack,
                &mut pool.bpack0,
            );
            return;
        }
        apply_schur_panel_range_packed(
            head, block, col_start, nrow, k, n_elim, d_panel, subdiag, fma, pool,
        );
        return;
    }
    // Strided path below handles 1×1 pivots only; the caller
    // (`apply_blocked_schur`) guarantees an all-1×1 panel here, so
    // `subdiag` is unused on this path.
    let _ = subdiag;

    let mut alphas0_buf = [0.0f64; MAX_N_ELIM];
    let mut alphas1_buf = [0.0f64; MAX_N_ELIM];
    let mut alphas2_buf = [0.0f64; MAX_N_ELIM];
    let mut alphas3_buf = [0.0f64; MAX_N_ELIM];

    // Walk this block's trailing columns in groups of 4 (quad kernel),
    // then a 2-column dual remainder, then a 1-column single remainder --
    // the same fall-through as the original single-pass loop.
    let mut lc = 0usize;
    while lc + 3 < ncol {
        let j = col_start + lc;
        let alphas0 = &mut alphas0_buf[..n_elim];
        let alphas1 = &mut alphas1_buf[..n_elim];
        let alphas2 = &mut alphas2_buf[..n_elim];
        let alphas3 = &mut alphas3_buf[..n_elim];
        let mut all_zero = true;
        for q in 0..n_elim {
            let base = (k + q) * nrow;
            let d_q = d_panel[q];
            let alpha0 = head[base + j] * d_q;
            let alpha1 = head[base + j + 1] * d_q;
            let alpha2 = head[base + j + 2] * d_q;
            let alpha3 = head[base + j + 3] * d_q;
            alphas0[q] = alpha0;
            alphas1[q] = alpha1;
            alphas2[q] = alpha2;
            alphas3[q] = alpha3;
            if alpha0 != 0.0 || alpha1 != 0.0 || alpha2 != 0.0 || alpha3 != 0.0 {
                all_zero = false;
            }
        }
        if !all_zero {
            let (_done, rest) = block.split_at_mut(lc * nrow);
            let (col_j, rest1) = rest.split_at_mut(nrow);
            let (col_j1, rest2) = rest1.split_at_mut(nrow);
            let (col_j2, col_j3_and_after) = rest2.split_at_mut(nrow);
            let dst0 = &mut col_j[j..];
            let dst1 = &mut col_j1[(j + 1)..nrow];
            let dst2 = &mut col_j2[(j + 2)..nrow];
            let dst3 = &mut col_j3_and_after[(j + 3)..nrow];
            if fma {
                schur_kernel::schur_panel_minus_fma_strided_quad(
                    dst0, dst1, dst2, dst3, head, k, n_elim, nrow, j, alphas0, alphas1, alphas2,
                    alphas3,
                );
            } else {
                schur_kernel::schur_panel_minus_nofma_strided_quad(
                    dst0, dst1, dst2, dst3, head, k, n_elim, nrow, j, alphas0, alphas1, alphas2,
                    alphas3,
                );
            }
        }
        lc += 4;
    }

    if lc + 1 < ncol {
        let j = col_start + lc;
        let alphas0 = &mut alphas0_buf[..n_elim];
        let alphas1 = &mut alphas1_buf[..n_elim];
        let mut all_zero = true;
        for q in 0..n_elim {
            let base = (k + q) * nrow;
            let d_q = d_panel[q];
            let alpha0 = head[base + j] * d_q;
            let alpha1 = head[base + j + 1] * d_q;
            alphas0[q] = alpha0;
            alphas1[q] = alpha1;
            if alpha0 != 0.0 || alpha1 != 0.0 {
                all_zero = false;
            }
        }
        if !all_zero {
            let (_done, rest) = block.split_at_mut(lc * nrow);
            let (col_j, after_j) = rest.split_at_mut(nrow);
            let dst0 = &mut col_j[j..];
            let dst1 = &mut after_j[(j + 1)..nrow];
            if fma {
                schur_kernel::schur_panel_minus_fma_strided_dual(
                    dst0, dst1, head, k, n_elim, nrow, j, alphas0, alphas1,
                );
            } else {
                schur_kernel::schur_panel_minus_nofma_strided_dual(
                    dst0, dst1, head, k, n_elim, nrow, j, alphas0, alphas1,
                );
            }
        }
        lc += 2;
    }

    if lc < ncol {
        let j = col_start + lc;
        let alphas = &mut alphas0_buf[..n_elim];
        let mut all_zero_alpha = true;
        for q in 0..n_elim {
            let base = (k + q) * nrow;
            let alpha = head[base + j] * d_panel[q];
            alphas[q] = alpha;
            if alpha != 0.0 {
                all_zero_alpha = false;
            }
        }
        if !all_zero_alpha {
            let trailing_len = nrow - j;
            let (_done, rest) = block.split_at_mut(lc * nrow);
            let dst = &mut rest[j..nrow];
            if fma {
                schur_kernel::schur_panel_minus_fma_strided(
                    dst,
                    head,
                    k,
                    n_elim,
                    nrow,
                    j,
                    trailing_len,
                    alphas,
                );
            } else {
                schur_kernel::schur_panel_minus_nofma_strided(
                    dst,
                    head,
                    k,
                    n_elim,
                    nrow,
                    j,
                    trailing_len,
                    alphas,
                );
            }
        }
    }
}

/// Whether the packed BLAS-3 trailing update (issue #99) is enabled.
/// Default `true`; `FERAL_PACKED_SCHUR=0|off|false|no` restores the
/// strided per-column kernels for A/B benchmarking or as a safety
/// override. Byte-exact either way. Read once per panel dispatch (a
/// relaxed env read, negligible beside the trailing-update cost).
#[inline]
fn packed_schur_enabled() -> bool {
    // Cached (per-panel path; see `intrafront_min_area`).
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("FERAL_PACKED_SCHUR").as_deref(),
            Ok("0") | Ok("off") | Ok("false") | Ok("no")
        )
    })
}

/// Whether the packed trailing update runs the explicit-SIMD pulp tile
/// kernel (`schur_kernel::packed_schur_tiles_*`) or the scalar reference
/// tile loop. Default `true`; `FERAL_PACKED_SIMD=0|off|false|no`
/// restores the scalar loop for A/B benchmarking or as a safety
/// override (e.g. while re-validating a new arch). Byte-exact either
/// way — same per-element fold, lane width free.
#[inline]
fn packed_simd_enabled() -> bool {
    // Cached (per-panel path; see `intrafront_min_area`).
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("FERAL_PACKED_SIMD").as_deref(),
            Ok("0") | Ok("off") | Ok("false") | Ok("no")
        )
    })
}

/// Packed, register-tiled equivalent of [`apply_schur_panel_range`]
/// (issue #99, BLAS-3 — Phase B-2). Computes the same lower-triangular
/// rank-`n_elim` trailing update for `i >= j`, packing the panel into
/// `q`-contiguous `MR`/`NR` micro-panels so the inner loop reads
/// L1-resident memory instead of the strided `col_stride = nrow` access
/// that bottlenecks the strided kernels (~25× isolated,
/// `examples/bench_schur_micro`).
///
/// Handles a **mixed 1×1 / 2×2 / zero-d pivot stream**: each element
/// walks the stream in `q` order and emits, per step,
/// - **1×1** (`subdiag[k+q] == 0`): `acc -= (L[j,q]·d_q)·L[i,q]`
///   (`mul → sub` nofma / `mul_add` fma), skipping `d_q == 0` exactly as
///   the fallback does;
/// - **2×2** (`subdiag[k+q] != 0`, `q+1 < n_elim`): the fused rank-2
///   contribution `acc -= dl0·L[i,q] + dl1·L[i,q+1]` with
///   `dl0 = d11·L[j,q] + d21·L[j,q+1]`, `dl1 = d21·L[j,q] + d22·L[j,q+1]`
///   (`d11=d_panel[q]`, `d22=d_panel[q+1]`, `d21=subdiag[k+q]`), and
///   advances two.
///
/// **Byte-exact** with the strided kernels and the scalar reference:
/// packing changes only memory layout; the per-element rounding
/// sequence — `mul → sub` for 1×1 and add-then-sub / two-FMA for 2×2 —
/// matches `axpy_minus_unroll4*` / `axpy2_minus_unroll4*`
/// (`do_1x1_update` / `do_2x2_update`) exactly. Verified by the
/// `packed_matches_scalar_reference_bit_for_bit` unit test (mixed
/// streams) and the byte-exact factor-parity suite.
#[allow(clippy::too_many_arguments)]
fn apply_schur_panel_range_packed(
    head: &[f64],
    block: &mut [f64],
    col_start: usize,
    nrow: usize,
    k: usize,
    n_elim: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    fma: bool,
    pool: Option<&mut PackPool>,
) {
    apply_schur_panel_range_packed_impl(
        head,
        block,
        col_start,
        nrow,
        k,
        n_elim,
        d_panel,
        subdiag,
        fma,
        packed_simd_enabled(),
        pool,
    );
}

/// Implementation of the packed trailing update with an explicit
/// `use_simd` switch so the parity test can pin the pulp tile kernel and
/// the scalar reference tile loop against each other without touching
/// process-global env state.
#[allow(clippy::too_many_arguments)]
fn apply_schur_panel_range_packed_impl(
    head: &[f64],
    block: &mut [f64],
    col_start: usize,
    nrow: usize,
    k: usize,
    n_elim: usize,
    d_panel: &[f64],
    subdiag: &[f64],
    fma: bool,
    use_simd: bool,
    pool: Option<&mut PackPool>,
) {
    let ncol = block.len() / nrow;
    if ncol == 0 || n_elim == 0 {
        return;
    }
    // Pooled or fresh pack buffers (issue #128 rest). Pooled reuse
    // re-zeroes (`zeroed_exact`), making the buffer
    // contents identical to a fresh `vec![0.0; len]` — the packing
    // loops below then see indistinguishable inputs, so pooling is
    // byte-exact by construction. (`bpack0`'s zeros ARE load-bearing:
    // out-of-range column lanes are only ever zero-filled, never
    // written.)
    let mut local = PackPool::default();
    let pool = pool.unwrap_or(&mut local);
    // Register-tile dimensions. MR rows × NR cols per tile; the MR (row)
    // axis is the contiguous SIMD axis (explicit pulp lanes on the
    // default path, autovectorization on the scalar reference loop).
    // Shared with `schur_kernel::packed_schur_tiles_*`.
    const MR: usize = schur_kernel::PACKED_MR;
    const NR: usize = schur_kernel::PACKED_NR;

    // A 2×2 pivot pair starts at `q` when `subdiag[k+q] != 0` and `q+1`
    // is still in-panel. Same predicate as the strided fallback; the
    // walk below consumes such pairs two-at-a-time so the second element
    // (`q+1`) is never re-entered as a start.
    let is_2x2_start = |q: usize| q + 1 < n_elim && subdiag[k + q] != 0.0;

    // Column j (absolute) updates rows [j, nrow); the lowest column is
    // `col_start`, so the source/destination rows span [col_start, nrow).
    let row0 = col_start;
    let rowspan = nrow - row0;
    let col_end = col_start + ncol;
    let npanels_i = rowspan.div_ceil(MR);
    let npanels_j = ncol.div_ceil(NR);

    // Pack A (source rows): `apack[pi][q][ir] = L[row0+pi*MR+ir, k+q]`,
    // `L[x, k+q] = head[(k+q)*nrow + x]`. Every slot (including the
    // past-`nrow` padding) is overwritten below, so pooled reuse skips
    // the re-zero when the length already matches.
    let alen = npanels_i * n_elim * MR;
    let apack = &mut pool.apack;
    if apack.len() != alen {
        zeroed_exact(apack, alen);
    }
    for pi in 0..npanels_i {
        let i0 = row0 + pi * MR;
        for q in 0..n_elim {
            let base = (k + q) * nrow;
            let out = &mut apack[pi * (n_elim * MR) + q * MR..][..MR];
            for (ir, o) in out.iter_mut().enumerate() {
                let i = i0 + ir;
                *o = if i < nrow { head[base + i] } else { 0.0 };
            }
        }
    }
    // Pack B0 and B1 (D-scaled source columns). At a 1×1 step,
    // `B0 = L[j,q]·d_q` (`B1` unused). At a 2×2 start, `B0 = dl0`,
    // `B1 = dl1` (the block-scaled coefficients above). 2×2-second and
    // zero-d-1×1 positions carry a value that the accumulation walk
    // never reads.
    // Issue #128A: `bpack1` carries the second column of each 2×2 block's
    // D-scaled coefficients; it is written (below) and read (in the
    // accumulation walk) ONLY under `is_2x2_start`. An all-1×1 panel — every
    // panel on an SPD front, most on a well-conditioned indefinite one — never
    // touches it, so allocating and zero-filling `npanels_j·n_elim·NR` f64 was
    // pure waste on the common path. Allocate it lazily: empty when the panel
    // has no 2×2 pivot start (the `is_2x2_start`-gated indexing is then never
    // reached), full-sized otherwise.
    let has_2x2 = (0..n_elim).any(is_2x2_start);
    let blen = npanels_j * n_elim * NR;
    // `bpack0`/`bpack1` zeros are load-bearing (out-of-range column
    // lanes stay zero), so pooled reuse must re-zero.
    let bpack0 = &mut pool.bpack0;
    zeroed_exact(bpack0, blen);
    let bpack1 = &mut pool.bpack1;
    zeroed_exact(bpack1, if has_2x2 { blen } else { 0 });
    for pj in 0..npanels_j {
        let j0 = col_start + pj * NR;
        for q in 0..n_elim {
            let base = (k + q) * nrow;
            let off = pj * (n_elim * NR) + q * NR;
            if is_2x2_start(q) {
                let d11 = d_panel[q];
                let d22 = d_panel[q + 1];
                let d21 = subdiag[k + q];
                let base1 = (k + q + 1) * nrow;
                for jr in 0..NR {
                    let j = j0 + jr;
                    if j < col_end {
                        let l_jq = head[base + j];
                        let l_jq1 = head[base1 + j];
                        bpack0[off + jr] = d11 * l_jq + d21 * l_jq1;
                        bpack1[off + jr] = d21 * l_jq + d22 * l_jq1;
                    }
                }
            } else {
                let dq = d_panel[q];
                for jr in 0..NR {
                    let j = j0 + jr;
                    if j < col_end {
                        bpack0[off + jr] = head[base + j] * dq;
                    }
                }
            }
        }
    }

    // Packing complete — read-only from here.
    let apack: &[f64] = apack;
    let bpack0: &[f64] = bpack0;
    let bpack1: &[f64] = bpack1;

    // Tiled update over the lower triangle (i >= j): explicit-SIMD pulp
    // tile kernel by default (one dispatch per panel; see
    // `schur_kernel::packed_schur_tiles_nofma` for the bit-exactness
    // contract), scalar reference tile loop below via
    // `FERAL_PACKED_SIMD=0`. Byte-exact either way.
    //
    // Work gate: a panel's tile walk touches `rowspan × ncol` dst
    // elements over `n_elim` pivots. Below ~1k multiply-subtracts the
    // dispatch boundary (outlined `#[target_feature]` call, ~100-200 ns)
    // costs more than the inline scalar walk (~10 ns on a degenerate
    // HAHN1-shaped panel, `examples/bench_packed_tiny`), so tiny panels
    // stay on the scalar walk. The gate is bit-neutral — both sides are
    // byte-exact — and `FERAL_PACKED_SIMD_MIN_WORK` overrides the
    // threshold for per-arch retuning (aarch64 M-series re-measure
    // pending).
    const PACKED_SIMD_MIN_WORK: usize = 1024;
    let simd_work = n_elim.saturating_mul(nrow - col_start).saturating_mul(ncol);
    // Cached: this ran an `env::var` lookup AND a string parse on every
    // panel before issue #148's review caught it.
    static MIN_WORK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let min_work = *MIN_WORK.get_or_init(|| {
        crate::env::usize_var("FERAL_PACKED_SIMD_MIN_WORK").unwrap_or(PACKED_SIMD_MIN_WORK)
    });
    if use_simd && simd_work >= min_work {
        if fma {
            schur_kernel::packed_schur_tiles_fma(
                block,
                apack,
                bpack0,
                bpack1,
                &d_panel[..n_elim],
                &subdiag[k..],
                nrow,
                col_start,
            );
        } else {
            schur_kernel::packed_schur_tiles_nofma(
                block,
                apack,
                bpack0,
                bpack1,
                &d_panel[..n_elim],
                &subdiag[k..],
                nrow,
                col_start,
            );
        }
        return;
    }
    for pj in 0..npanels_j {
        let j0 = col_start + pj * NR;
        let bbase = pj * (n_elim * NR);
        for pi in 0..npanels_i {
            let i0 = row0 + pi * MR;
            // Skip tiles entirely in the strict upper triangle: the
            // largest row `i0 + MR - 1` is still below the smallest
            // column `j0`, so no element satisfies i >= j.
            if i0 + MR <= j0 {
                continue;
            }
            let abase = pi * (n_elim * MR);

            // Load the C tile (lower-triangle, in-range elements only;
            // out-of-range/upper stay 0 and are never stored).
            let mut acc = [[0.0f64; MR]; NR];
            for (jr, accj) in acc.iter_mut().enumerate() {
                let j = j0 + jr;
                if j >= col_end {
                    continue;
                }
                let colblk = (j - col_start) * nrow;
                for (ir, a) in accj.iter_mut().enumerate() {
                    let i = i0 + ir;
                    if i < nrow && i >= j {
                        *a = block[colblk + i];
                    }
                }
            }

            // Walk the pivot stream in `q` order. Out-of-range column
            // lanes carry packed 0 coefficients (0·L = 0), so they are
            // inert and never stored.
            let mut q = 0usize;
            while q < n_elim {
                if is_2x2_start(q) {
                    let a0 = &apack[abase + q * MR..][..MR];
                    let a1 = &apack[abase + (q + 1) * MR..][..MR];
                    let b0 = &bpack0[bbase + q * NR..][..NR];
                    let b1 = &bpack1[bbase + q * NR..][..NR];
                    if fma {
                        for (jr, accj) in acc.iter_mut().enumerate() {
                            let n0 = -b0[jr];
                            let n1 = -b1[jr];
                            for (ir, acci) in accj.iter_mut().enumerate() {
                                // Two FMAs, matching axpy2_minus_unroll4.
                                *acci = n1.mul_add(a1[ir], n0.mul_add(a0[ir], *acci));
                            }
                        }
                    } else {
                        for (jr, accj) in acc.iter_mut().enumerate() {
                            let (d0, d1) = (b0[jr], b1[jr]);
                            for (ir, acci) in accj.iter_mut().enumerate() {
                                // Add-then-sub, matching axpy2_minus_unroll4_nofma.
                                *acci -= d0 * a0[ir] + d1 * a1[ir];
                            }
                        }
                    }
                    q += 2;
                } else {
                    // 1×1; skip a zero pivot exactly as the fallback does.
                    if d_panel[q] != 0.0 {
                        let a0 = &apack[abase + q * MR..][..MR];
                        let b0 = &bpack0[bbase + q * NR..][..NR];
                        if fma {
                            for (jr, accj) in acc.iter_mut().enumerate() {
                                let nb = -b0[jr];
                                for (ir, acci) in accj.iter_mut().enumerate() {
                                    *acci = nb.mul_add(a0[ir], *acci);
                                }
                            }
                        } else {
                            for (jr, accj) in acc.iter_mut().enumerate() {
                                let bj = b0[jr];
                                for (ir, acci) in accj.iter_mut().enumerate() {
                                    *acci -= bj * a0[ir];
                                }
                            }
                        }
                    }
                    q += 1;
                }
            }

            // Store back the lower-triangle, in-range elements.
            for (jr, accj) in acc.iter().enumerate() {
                let j = j0 + jr;
                if j >= col_end {
                    continue;
                }
                let colblk = (j - col_start) * nrow;
                for (ir, a) in accj.iter().enumerate() {
                    let i = i0 + ir;
                    if i < nrow && i >= j {
                        block[colblk + i] = *a;
                    }
                }
            }
        }
    }
}

/// MAXFROMM capture: scan column `col` of the trailing submatrix
/// (rows `col+1..n`) for its max absolute value. Returns `None` when
/// the column has no off-diagonal entries (last pivot).
///
/// Cheap because the column was just written by the rank-1 trailing
/// update at pivot `k = col - 1` — the cache line containing
/// `a[col*n + col+1 ..]` is hot.
#[inline]
fn capture_maxfromm_col(a: &[f64], n: usize, col: usize) -> Option<f64> {
    if col + 1 >= n {
        return None;
    }
    let mut mf = 0.0f64;
    for i in (col + 1)..n {
        let v = a[col * n + i].abs();
        if v > mf {
            mf = v;
        }
    }
    Some(mf)
}

/// Translate a `PivotOutcome` from `try_reject_1x1_with_rook_rescue`
/// (or plain `try_reject_1x1_frontal`) into a `PivotStepResult` and
/// perform the required trailing-update. Used at every scalar BK
/// 1×1 call site to centralize the `AcceptedRook2x2` dispatch.
///
/// `maxfromm` is the MAXFROMM cache slot: when `Some`, on
/// `Accepted` the freshly updated column `k+1` is scanned and the
/// result stored; on every other outcome the slot is cleared (next
/// iteration must re-scan). When `None`, no capture happens.
#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_1x1_outcome(
    outcome: PivotOutcome,
    a: &mut [f64],
    nrow: usize,
    k: usize,
    subdiag: &mut [f64],
    pos: &mut usize,
    neg: &mut usize,
    zero: &mut usize,
    fma: bool,
    defer: bool,
    maxfromm: Option<&mut Option<f64>>,
) -> Result<PivotStepResult, FeralError> {
    match outcome {
        PivotOutcome::Accepted if defer && a[k * nrow + k] != 0.0 => {
            if let Some(slot) = maxfromm {
                *slot = None;
            }
            let column = &mut a[k * nrow + k..(k + 1) * nrow];
            let inv_d = 1.0 / column[0];
            for x in &mut column[1..] {
                *x *= inv_d;
            }
            Ok(PivotStepResult::Pending)
        }
        PivotOutcome::Accepted => {
            do_1x1_update(a, nrow, k, fma);
            if let Some(slot) = maxfromm {
                *slot = capture_maxfromm_col(a, nrow, k + 1);
            }
            Ok(PivotStepResult::Advanced(1))
        }
        PivotOutcome::Rejected => {
            if let Some(slot) = maxfromm {
                *slot = None;
            }
            Ok(PivotStepResult::Advanced(1))
        }
        PivotOutcome::Delayed => {
            if let Some(slot) = maxfromm {
                *slot = None;
            }
            Ok(PivotStepResult::Delayed)
        }
        PivotOutcome::AcceptedRook2x2 { d11, d21, d22 } => {
            let inertia = count_2x2_inertia_val(d11, d21, d22)?;
            *pos += inertia.positive;
            *neg += inertia.negative;
            *zero += inertia.zero;
            subdiag[k] = d21;
            do_2x2_update(a, nrow, k, d11, d21, d22, fma);
            if let Some(slot) = maxfromm {
                *slot = None;
            }
            Ok(PivotStepResult::Advanced(2))
        }
    }
}

/// One iteration of the scalar BK pivot loop for `factor_frontal`.
///
/// Extracted verbatim from the pre-extraction in-line loop body so the
/// Phase 2.4.1b blocked-panel path can share the rejection/delay fallback
/// with the unblocked driver. Byte-identical behavior with the original
/// body is required — see `dev/plans/phase-2.4.1-blocked-ldlt.md` §2.
///
/// Returns `Advanced(1)` or `Advanced(2)` on success; `Delayed` when the
/// SSIDS-style delay path fires (only possible when `may_delay == true`).
#[allow(clippy::too_many_arguments)]
fn scalar_pivot_step(
    a: &mut [f64],
    nrow: usize,
    ncol: usize,
    k: usize,
    may_delay: bool,
    // Issue #221: `false` in the forced pass of a front that cannot
    // delay. A threshold-failing 1×1 is then force-accepted without a
    // rook search, the same decision the blocked panel takes inline
    // (`lblt_panel_frontal` with `force_inline`), so the scalar and
    // blocked kernels stay bit-identical.
    allow_rook: bool,
    // Leave the update of a 1×1 pivot to the caller (`Pending`).
    defer: bool,
    params: &BunchKaufmanParams,
    perm: &mut [u32],
    subdiag: &mut [f64],
    pos: &mut usize,
    neg: &mut usize,
    zero: &mut usize,
    needs_refinement: &mut bool,
    n_rook_rescues: &mut usize,
    n_tiny: &mut usize,
    n_threshold_fail_accepts: &mut usize,
    cached_maxfromm: &mut Option<f64>,
) -> Result<PivotStepResult, FeralError> {
    let alpha = params.alpha;
    let remaining = ncol - k;
    let use_maxfromm = matches!(params.tpp_method, TppMethod::Maxfromm);
    // Take ownership of any cached value: it belongs to *this* pivot.
    // Subsequent paths will re-populate it (or leave it None).
    let cached = cached_maxfromm.take();

    if remaining == 1 {
        // Last eliminated pivot: always 1×1. Compute the column max
        // over rows (k+1..nrow) for the column-relative threshold.
        // Issue #117: rook rescue CAN fire here — `rook_rescue` only requires
        // `k < ncol` and can accept the 1×1 at `k` itself (`arr >= u*gamma_r`,
        // no swap). Routing through the rook wrapper (like every other scalar
        // 1×1 site) keeps the last pivot's accept/sign-count consistent with
        // the rest of the front; the old direct `try_reject_1x1_frontal` call
        // could zero-count or delay a pivot the wrapper would rook-accept.
        let col_max = if let Some(mf) = cached {
            mf
        } else {
            let mut m = 0.0f64;
            for i in (k + 1)..nrow {
                let v = a[k * nrow + i].abs();
                if v > m {
                    m = v;
                }
            }
            m
        };
        let outcome = try_reject_1x1_with_rook_rescue(
            a,
            nrow,
            ncol,
            k,
            col_max,
            may_delay,
            allow_rook,
            params,
            perm,
            pos,
            neg,
            zero,
            needs_refinement,
            n_rook_rescues,
            n_tiny,
            n_threshold_fail_accepts,
            &[],
        )?;
        return finish_1x1_outcome(
            outcome, a, nrow, k, subdiag, pos, neg, zero, params.fma, defer, None,
        );
    }

    // MAXFROMM short-circuit: if the previous 1×1 stash gives a
    // gamma0-equivalent for this pivot AND the diagonal already
    // dominates by `alpha`, skip the AMAX scan and routing 1×1-at-k.
    // gamma0 is `max_{i>k} |a[i,k]|` — for the in-place column-k
    // factor, MAXFROMM captured exactly this set after pivot k-1.
    // Bit-identical to the full-scan BK 1×1 path that follows.
    if use_maxfromm && let Some(mf) = cached {
        let akk = a[k * nrow + k].abs();
        // Issue #123: a cached `mf == 0.0` (all-zero trailing column, e.g.
        // exact fp cancellation from duplicate columns) is a cache MISS, not
        // a hit. The gate `akk >= alpha * mf` is unconditionally true at
        // `mf == 0.0` (`0 ≥ 0`), which would route a zero column through the
        // rook-rescue path — but Plain's full scan hits `gamma0 == 0.0` and
        // takes the dedicated zero-column branch (`count_1x1_inertia` +
        // identity L column, below). Those differ under `may_delay` (Delayed
        // vs counted-in-place) and `ForceAccept` (D zeroed vs tiny value
        // kept), breaking the documented Plain/Maxfromm bit-parity. Falling
        // through re-scans and lands in the same zero-column branch — the
        // cache only ever accelerates the common nonzero case.
        if mf != 0.0 && akk >= alpha * mf {
            let outcome = try_reject_1x1_with_rook_rescue(
                a,
                nrow,
                ncol,
                k,
                mf,
                may_delay,
                allow_rook,
                params,
                perm,
                pos,
                neg,
                zero,
                needs_refinement,
                n_rook_rescues,
                n_tiny,
                n_threshold_fail_accepts,
                &[],
            )?;
            return finish_1x1_outcome(
                outcome,
                a,
                nrow,
                k,
                subdiag,
                pos,
                neg,
                zero,
                params.fma,
                defer,
                Some(cached_maxfromm),
            );
        }
        // Diagonal too small relative to cached MAXFROMM — fall
        // through to full scan. `cached_maxfromm` is already
        // cleared (we `.take()`d it above).
    }

    // Find max |A[i,k]| for i in (k, ncol) — restricted to fully-summed rows
    let (gamma0, r, gamma_fs, r_fs) = {
        let mut max_val = 0.0f64;
        let mut max_row = k + 1;
        // Search within fully-summed rows first
        for i in (k + 1)..ncol {
            let v = a[k * nrow + i].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        // Fully-summed argmax: the issue #221 2×2 partner fallback.
        let (gamma_fs, r_fs) = (max_val, max_row);
        // Also check sub-diagonal rows (they contribute to gamma0 for
        // the BK pivot test, but are never swapped into pivot position)
        for i in ncol..nrow {
            let v = a[k * nrow + i].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        (max_val, max_row, gamma_fs, r_fs)
    };

    if gamma0 == 0.0 {
        count_1x1_inertia(a, nrow, k, params, pos, neg, zero, needs_refinement, n_tiny)?;
        set_l_column_identity(a, nrow, k)?;
        return Ok(PivotStepResult::Advanced(1));
    }

    let akk = a[k * nrow + k].abs();

    if akk >= alpha * gamma0 {
        // 1×1 pivot at k, no swap
        let outcome = try_reject_1x1_with_rook_rescue(
            a,
            nrow,
            ncol,
            k,
            gamma0,
            may_delay,
            allow_rook,
            params,
            perm,
            pos,
            neg,
            zero,
            needs_refinement,
            n_rook_rescues,
            n_tiny,
            n_threshold_fail_accepts,
            &[],
        )?;
        return finish_1x1_outcome(
            outcome,
            a,
            nrow,
            k,
            subdiag,
            pos,
            neg,
            zero,
            params.fma,
            defer,
            if use_maxfromm {
                Some(&mut *cached_maxfromm)
            } else {
                None
            },
        );
    }

    // gamma_r: max off-diagonal in symmetric row r
    // Same max as `symmetric_row_offdiag_max` (a max over the same set is
    // order-independent); the argmax, in rook's scan order, lets the rook
    // walk below start from these two scans instead of repeating them
    // (issue #224 Step 1).
    let (gamma_r, r_argmax) = sym_row_argmax(a, nrow, k, r);
    // Valid only while `a` is untouched since the scans above.
    let bk_hints: [RowMaxHint; 2] = [(k, gamma0, r), (r, gamma_r, r_argmax)];
    let arr = a[r * nrow + r].abs();

    // Can we swap r into pivot position? Only if r < ncol (fully summed)
    let r_is_fully_summed = r < ncol;

    // Order note (issue #134 F, `dev/decisions.md` 2026-11-19): this
    // swap-in 1×1 test runs BEFORE the LAPACK extension test below;
    // `dsytf2` and Bunch & Kaufman (1977) run them the other way round.
    // Both are bounded-growth 1×1 pivots and inertia is unchanged
    // (Sylvester); only L/perm differ when both hold. Kept for bit
    // stability; pinned by `issue_134f_pivot_order_tests`.
    if r_is_fully_summed && arr >= alpha * gamma_r {
        // 1×1 pivot at r, swap r↔k
        swap_rows_cols(a, nrow, k, r, perm);
        let outcome = try_reject_1x1_with_rook_rescue(
            a,
            nrow,
            ncol,
            k,
            gamma_r,
            may_delay,
            allow_rook,
            params,
            perm,
            pos,
            neg,
            zero,
            needs_refinement,
            n_rook_rescues,
            n_tiny,
            n_threshold_fail_accepts,
            &[],
        )?;
        return finish_1x1_outcome(
            outcome,
            a,
            nrow,
            k,
            subdiag,
            pos,
            neg,
            zero,
            params.fma,
            defer,
            if use_maxfromm {
                Some(&mut *cached_maxfromm)
            } else {
                None
            },
        );
    }

    if akk * gamma_r >= alpha * gamma0 * gamma0 {
        // 1×1 pivot at k (LAPACK extension), no swap
        let outcome = try_reject_1x1_with_rook_rescue(
            a,
            nrow,
            ncol,
            k,
            gamma0,
            may_delay,
            allow_rook,
            params,
            perm,
            pos,
            neg,
            zero,
            needs_refinement,
            n_rook_rescues,
            n_tiny,
            n_threshold_fail_accepts,
            &bk_hints,
        )?;
        return finish_1x1_outcome(
            outcome,
            a,
            nrow,
            k,
            subdiag,
            pos,
            neg,
            zero,
            params.fma,
            defer,
            if use_maxfromm {
                Some(&mut *cached_maxfromm)
            } else {
                None
            },
        );
    }

    // 2×2 partner selection (issue #46). BK's magnitude-argmax `r` is
    // the textbook 2×2 partner when it is fully summed. When it is not
    // (`r >= ncol` — an out-of-front coupling), fall back to the literal
    // next column `k+1`, *provided* `k` and `k+1` are actually coupled
    // (`a[k,k+1] != 0`). The `LdltCompress` analysis phase co-locates
    // every MC64-matched saddle pair at adjacent fully-summed columns,
    // so for a zero-diagonal KKT constraint column `k+1` is the
    // numerically correct partner even when BK's magnitude argmax points
    // at an out-of-front coupling. Without this, such a column delays up
    // the elimination tree and the delays cascade (issue #46: 23×
    // factor-nnz blowup on the CHO `parmest` KKT, where the matched
    // partner sits co-located at k+1 but the kernel never considers it).
    //
    // The 2×2 is still gated by the Duff-Reid growth bound and the SSIDS
    // det floor below: a `{k,k+1}` candidate that is numerically unsound
    // fails those tests and the code falls through to the last-resort
    // 1×1 exactly as before. This widens the 2×2 *search*, it does not
    // relax the stability gate. The `a[k,k+1] != 0` guard keeps the path
    // bit-identical to the pre-#46 kernel for every structurally
    // uncoupled neighbour. See
    // `dev/research/kkt-zero-2x2-block-cascade-2026-05-20.md`.
    //
    // Issue #221: when `k+1` is uncoupled too, try the largest
    // fully-summed entry of column `k` (`r_fs`), as SSIDS's TPP partner
    // search does. Delayed columns land at the end of the fully-summed
    // range, so a matched pair split across supernodes is rarely adjacent
    // in the parent front. A zero-diagonal constraint column whose largest
    // entry couples to a hub row that is not yet fully summed then delays
    // at every front up the tree (brainpc3: about 2000 delays carried
    // through 428 fronts, 9 s against 0.02 s). The candidate is taken only
    // if it already passes both 2×2 gates, checked before any swap, so a
    // rejected candidate leaves the old path (rook-wrapped 1×1) unchanged.
    let partner = if r_is_fully_summed && k + 1 < ncol {
        Some(r)
    } else if k + 1 < ncol && a[k * nrow + (k + 1)] != 0.0 {
        Some(k + 1)
    } else if k + 1 < ncol
        && gamma_fs != 0.0
        && crate::dense::rook::passes_2x2_gates(a, nrow, k, k, r_fs, params.pivot_threshold)
    {
        Some(r_fs)
    } else {
        None
    };

    if let Some(partner) = partner {
        // 2×2 pivot using {k, partner}; bring `partner` into k+1.
        if partner != k + 1 {
            swap_rows_cols(a, nrow, k + 1, partner, perm);
        }
        let mut d11 = a[k * nrow + k];
        let d21 = a[k * nrow + (k + 1)];
        let mut d22 = a[(k + 1) * nrow + (k + 1)];

        // Issue #38: MA57-style static-pivot perturbation on the 2×2
        // block. Push the smaller |eigenvalue| up to the floor before
        // the Duff-Reid growth bound / detpiv tests fire, so a
        // borderline (eigval < floor) block is accepted at the floor
        // rather than rejected and force-accepted as a small 1×1.
        if let Some((new_d11, new_d22)) =
            perturb_2x2_to_floor(d11, d21, d22, params.static_pivot_floor)
        {
            d11 = new_d11;
            d22 = new_d22;
            a[k * nrow + k] = d11;
            a[(k + 1) * nrow + (k + 1)] = d22;
            *needs_refinement = true;
            *n_tiny += 1;
        }

        let det = d11 * d22 - d21 * d21;

        // Duff-Reid 2×2 growth bound (MUMPS dfac_front_aux.F:1599-1606):
        //
        //   reject iff  (|a22|*RMAX + AMAX*TMAX) * u  >  |det|
        //        OR     (|a11|*TMAX + AMAX*RMAX) * u  >  |det|
        //
        // where RMAX = max |a[i, k]| for i > k+1
        //       TMAX = max |a[i, k+1]| for i > k+1
        //       AMAX = |a[k+1, k]| = |d21|
        // (i.e., RMAX and TMAX are the column maxes of the two pivot
        // columns *beyond* the 2×2 block; AMAX is the cross term.)
        //
        // When pivot_threshold == 0.0 the growth bound is always
        // satisfied (0 <= |det|), preserving Phase 1 behavior.
        let mut rmax = 0.0f64;
        let mut tmax = 0.0f64;
        for i in (k + 2)..nrow {
            let v0 = a[k * nrow + i].abs();
            if v0 > rmax {
                rmax = v0;
            }
            let v1 = a[(k + 1) * nrow + i].abs();
            if v1 > tmax {
                tmax = v1;
            }
        }
        let amax = d21.abs();
        let absdet = det.abs();
        let u = params.pivot_threshold;
        let growth_fail = (d22.abs() * rmax + amax * tmax) * u > absdet
            || (d11.abs() * tmax + amax * rmax) * u > absdet;

        // Scale-invariant cancellation-aware determinant floor, ported
        // from SSIDS `src/ssids/cpu/kernels/ldlt_tpp.cxx:98-106`. This
        // replaces the prior absolute `|det| <= zero_tol_2x2` floor,
        // which was only meaningful on equilibrated matrices. Shared with
        // the solve gate (`d_block_solve`) via `ssids_det_floor_fail` so
        // a block the factor accepts is exactly a block the solve inverts
        // (finding D4).
        let det_floor_fail = ssids_det_floor_fail(d11, d21, d22);

        if growth_fail || det_floor_fail {
            // 2×2 rejected. SSIDS-style delayed pivoting: when
            // `may_delay == true`, break out immediately so the parent
            // supernode can retry this pivot with a larger pivot search
            // window. Otherwise fall back to a single 1×1 at k with the
            // column-relative threshold, which triggers the existing
            // ForceAccept path.
            if may_delay {
                if growth_fail && det_floor_fail {
                    diag_inc(&panel_diag::SCALAR_2X2_DELAY_BOTH);
                } else if growth_fail {
                    diag_inc(&panel_diag::SCALAR_2X2_DELAY_GROWTH);
                } else {
                    diag_inc(&panel_diag::SCALAR_2X2_DELAY_DET);
                }
                if det < 0.0 {
                    diag_inc(&panel_diag::SCALAR_2X2_DELAY_NEGDET);
                }
                return Ok(PivotStepResult::Delayed);
            }
            if det_floor_fail {
                match params.on_zero_pivot {
                    ZeroPivotAction::Fail => {
                        return Err(FeralError::NumericallyRankDeficient);
                    }
                    ZeroPivotAction::ForceAccept | ZeroPivotAction::PerturbToEps { .. } => {
                        // PerturbToEps falls back to ForceAccept-style
                        // accounting for a near-singular 2×2 block; the
                        // subsequent 1×1 attempt below will apply the
                        // bounded-Δ perturbation per pivot.
                        *needs_refinement = true;
                    }
                }
            }
            let outcome = try_reject_1x1_with_rook_rescue(
                a,
                nrow,
                ncol,
                k,
                gamma0,
                may_delay,
                allow_rook,
                params,
                perm,
                pos,
                neg,
                zero,
                needs_refinement,
                n_rook_rescues,
                n_tiny,
                n_threshold_fail_accepts,
                &[],
            )?;
            return finish_1x1_outcome(
                outcome,
                a,
                nrow,
                k,
                subdiag,
                pos,
                neg,
                zero,
                params.fma,
                defer,
                if use_maxfromm {
                    Some(&mut *cached_maxfromm)
                } else {
                    None
                },
            );
        }

        let pivot_inertia = count_2x2_inertia_val(d11, d21, d22)?;
        *pos += pivot_inertia.positive;
        *neg += pivot_inertia.negative;
        *zero += pivot_inertia.zero;

        subdiag[k] = d21;
        // 2×2 update — cache for pivot k+2 cannot be derived from a
        // 2×2 trailing update without extra bookkeeping; clear so the
        // next iteration falls back to a full scan. (Phase 4 may wire
        // 2×2 capture; see issue-10 research note.)
        do_2x2_update(a, nrow, k, d11, d21, d22, params.fma);
        Ok(PivotStepResult::Advanced(2))
    } else {
        // No 2×2 partner: only one column left, or r is not fully
        // summed and k is structurally uncoupled from k+1.
        // Last-resort 1×1 at k with column-relative rejection.
        let outcome = try_reject_1x1_with_rook_rescue(
            a,
            nrow,
            ncol,
            k,
            gamma0,
            may_delay,
            allow_rook,
            params,
            perm,
            pos,
            neg,
            zero,
            needs_refinement,
            n_rook_rescues,
            n_tiny,
            n_threshold_fail_accepts,
            &bk_hints,
        )?;
        finish_1x1_outcome(
            outcome,
            a,
            nrow,
            k,
            subdiag,
            pos,
            neg,
            zero,
            params.fma,
            defer,
            if use_maxfromm {
                Some(&mut *cached_maxfromm)
            } else {
                None
            },
        )
    }
}

/// Apply the column-relative pivot threshold to a frontal 1×1 candidate at
/// position `k` with column max `col_max`. Returns:
///
/// - `Accepted` — pivot clears the threshold; caller should apply the
///   rank-1 update.
/// - `Rejected` — pivot is below threshold AND `may_delay == false`; the
///   L column has been zeroed and a zero pivot has been counted via
///   `ZeroPivotAction::ForceAccept`. Caller increments `k` and continues.
/// - `Delayed` — pivot is below threshold AND `may_delay == true`; no
///   state has been mutated. Caller should break the BK loop so the parent
///   supernode can retry this column.
///
/// `ZeroPivotAction::Fail` short-circuits to `Err(NumericallyRankDeficient)`
/// regardless of `may_delay`.
///
/// `plain_1x1_test` repeats the rules for accepting a pivot unperturbed. Change
/// both together.
#[allow(clippy::too_many_arguments)]
fn try_reject_1x1_frontal(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    col_max: f64,
    may_delay: bool,
    params: &BunchKaufmanParams,
    pos: &mut usize,
    neg: &mut usize,
    // Issue #54: SSIDS-aligned. Strict-zero pivots (the ForceAccept
    // branch below) increment `zero`, not pos/neg by sign.
    zero: &mut usize,
    needs_refinement: &mut bool,
    n_tiny: &mut usize,
    n_threshold_fail_accepts: &mut usize,
) -> Result<PivotOutcome, FeralError> {
    let d = a[k * nrow + k];

    // Issue #38: MA57-style static-pivot perturbation. If
    // `static_pivot_floor > 0.0` and `|d|` is below it, perturb in
    // place to `sign(d) * floor` and accept directly. This short-
    // circuits the may_delay / rook-rescue / force-accept logic
    // because the floored pivot is, by construction, large enough to
    // accept. Inertia is counted by sign; `needs_refinement = true`.
    // The downstream `do_1x1_update` will divide by the perturbed
    // pivot. See `dev/research/static-pivot-perturbation-2026-05-17.md`.
    if params.static_pivot_floor > 0.0 && d.abs() < params.static_pivot_floor {
        let d_new = perturb_to_floor(d, params.static_pivot_floor);
        a[k * nrow + k] = d_new;
        *needs_refinement = true;
        *n_tiny += 1;
        if d_new > 0.0 {
            *pos += 1;
        } else {
            *neg += 1;
        }
        return Ok(PivotOutcome::Accepted);
    }

    // Reject-gate uses `null_pivot_tol` so rank-deficiency pivots in
    // the [zero_tol, null_pivot_tol] band are routed through the case
    // split below. When `null_pivot_tol == zero_tol` (default) this
    // collapses to the historical floor.
    let threshold = (params.pivot_threshold * col_max).max(params.null_pivot_tol);

    if d.abs() <= threshold {
        if may_delay {
            diag_inc(&panel_diag::SCALAR_1X1_DELAY);
            if d.abs() <= params.zero_tol {
                diag_inc(&panel_diag::SCALAR_1X1_DELAY_TINY);
            }
            return Ok(PivotOutcome::Delayed);
        }
        // At the root (may_delay=false) we have no parent to absorb
        // the rejected pivot. Three branches by absolute magnitude:
        //
        //  (a)  |d| <= zero_tol  — truly numerically zero. Set d=0
        //       so solve skips this position; count as zero. This is
        //       the strict floor (default EPS).
        //
        //  (a') zero_tol < |d| <= null_pivot_tol — rank-deficiency
        //       band per Wilkinson's backward error bound. As of the
        //       2026-05-17 sign-fallback this band collapses into case
        //       (b): the pivot is counted *by sign*, not as zero (the
        //       pre-2026-05-17 rule counted it zero — see the inline
        //       comment at the case (a') code below for the full
        //       rationale; D9, repo-review-2026-06-09.md). d_diag and L
        //       stay intact so the solve can still divide by `d` (its
        //       strict `factors.zero_tol` check on the divide stays at
        //       EPS); `needs_refinement = true` guards the residual.
        //
        //  (b)  null_pivot_tol < |d| <= u*col_max — small but clearly
        //       nonzero by the relative-scale test. Accept with
        //       correct sign, request iterative refinement. Matches
        //       SSIDS/MUMPS convention for degenerate LPs (e.g.
        //       DEGENLPA where MUMPS reports (20, 15, 0)).
        //
        // Issue #213: under `PerturbToEps { abs_floor }` (cascade-break
        // fronts) every threshold-failing pivot with `|d| < abs_floor`
        // is floored, not only the strict zeros. Before this, a pivot in
        // `(zero_tol, abs_floor)` — e.g. 2.3e-16 against a 1e-10 floor —
        // skipped the perturbation and reached case (b), so the L column
        // was divided by it and |L| grew to 1e16 (wrong inertia, backward
        // error 8e3, `n_tiny == 0`).
        if d.abs() <= params.zero_tol || below_perturb_floor(d, params) {
            match params.on_zero_pivot {
                ZeroPivotAction::ForceAccept => {
                    // Issue #54: SSIDS-aligned. The strict-zero pivot is
                    // accepted in place (`L_col = 0`, `D_kk = 0`) and
                    // recorded as a zero eigenvalue, matching SSIDS
                    // `ldlt_tpp.cxx:179-204` + `NumericSubtree.hxx:259-267`
                    // (and MA57). Previous Issue #42 rule split by
                    // `sign(d)` — IEEE rounding noise from the Schur
                    // update, not algebra.
                    *needs_refinement = true;
                    *zero += 1;
                    set_l_column_identity(a, nrow, k)?;
                    a[k * nrow + k] = 0.0;
                    return Ok(PivotOutcome::Rejected);
                }
                ZeroPivotAction::Fail => return Err(FeralError::NumericallyRankDeficient),
                ZeroPivotAction::PerturbToEps { abs_floor } => {
                    let d_new = perturb_to_floor(d, abs_floor);
                    a[k * nrow + k] = d_new;
                    *needs_refinement = true;
                    *n_tiny += 1;
                    if d_new > 0.0 {
                        *pos += 1;
                    } else {
                        *neg += 1;
                    }
                    // Fall through to Accepted: caller runs do_1x1_update
                    // with the perturbed pivot.
                    return Ok(PivotOutcome::Accepted);
                }
            }
        }
        // Case (a'): rank-deficiency band. As of 2026-05-17 this
        // collapses into case (b) — *sign-fallback* — rather than
        // counting as zero. The factor was already left intact
        // (L scaled by `d`, trailing update fires, solve divides
        // by the small-but-real `d`); the only change vs the
        // 2026-05-16 "always zero in band" rule is the inertia
        // count goes by sign instead of being zero. Sign-fallback
        // restores MUMPS/SSIDS consensus on borderline-singular
        // matrices (FBRAIN3LS_0839, issue #39). See
        // `BunchKaufmanParams::null_pivot_tol` doc for the full
        // trade-off; preserved as a distinct branch to keep the
        // explicit fall-through visible and to leave room for a
        // future opt-in flag should some caller need the strict
        // "band ⇒ zero" rule back.
        if matches!(params.on_zero_pivot, ZeroPivotAction::ForceAccept)
            && d.abs() <= params.null_pivot_tol
        {
            *needs_refinement = true;
            *n_threshold_fail_accepts += 1;
            if d > 0.0 {
                *pos += 1;
            } else {
                *neg += 1;
            }
            return Ok(PivotOutcome::Accepted);
        }
        // Case (b): small but nonzero — accept with correct sign.
        // Counted so callers can see a pivot whose L column escapes the
        // `|L| <= 1/u` bound (issue #213).
        *needs_refinement = true;
        *n_threshold_fail_accepts += 1;
        if d > 0.0 {
            *pos += 1;
        } else {
            *neg += 1;
        }
        return Ok(PivotOutcome::Accepted);
    }

    // Accept: sign-based inertia.
    if d > 0.0 {
        *pos += 1;
    } else {
        *neg += 1;
    }
    Ok(PivotOutcome::Accepted)
}

/// Phase 2.4.3 splice: attempt a 1×1 pivot with rook rescue on rejection.
///
/// Fast path: if `|d| > threshold`, delegate to `try_reject_1x1_frontal`
/// unchanged (well-conditioned matrices pay zero rook cost, matching the
/// plan's "rescue, not top-level" design).
///
/// Slow path: if the column-relative threshold rejects the pivot at `k`,
/// call `rook_rescue` before falling through to delay / force-accept.
/// On rook success, apply the symmetric swap sequence via
/// `swap_rows_cols` (updating `perm`), increment `n_rook_rescues`, and
/// return either `Accepted` (1×1 rescue — caller runs `do_1x1_update`)
/// or `AcceptedRook2x2` (2×2 rescue — caller runs the 2×2 update path).
///
/// Panel path (`lblt_panel_frontal`) cannot safely apply mid-panel
/// swaps (they would invalidate `d_panel` replay state), so it keeps
/// calling the original `try_reject_1x1_frontal` directly and never
/// enters this wrapper. See plan §"Blocked-panel interaction".
#[allow(clippy::too_many_arguments)]
fn try_reject_1x1_with_rook_rescue(
    a: &mut [f64],
    nrow: usize,
    ncol: usize,
    k: usize,
    col_max: f64,
    may_delay: bool,
    // Issue #221: `false` skips the rook search (forced pass of a front
    // that cannot delay); the pivot goes straight to
    // `try_reject_1x1_frontal`.
    allow_rook: bool,
    params: &BunchKaufmanParams,
    perm: &mut [u32],
    pos: &mut usize,
    neg: &mut usize,
    zero: &mut usize,
    needs_refinement: &mut bool,
    n_rook_rescues: &mut usize,
    n_tiny: &mut usize,
    n_threshold_fail_accepts: &mut usize,
    // Issue #224: row maxima the caller scanned on this unmodified front
    // (see `rook_rescue_with_hints`); empty when `a` changed since.
    rook_hints: &[RowMaxHint],
) -> Result<PivotOutcome, FeralError> {
    let d = a[k * nrow + k];
    let threshold = (params.pivot_threshold * col_max).max(params.null_pivot_tol);

    // Well-conditioned fast path: pivot clears the threshold. Delegate
    // verbatim so accounting stays byte-identical to the pre-rook path.
    if d.abs() > threshold {
        return try_reject_1x1_frontal(
            a,
            nrow,
            k,
            col_max,
            may_delay,
            params,
            pos,
            neg,
            zero,
            needs_refinement,
            n_tiny,
            n_threshold_fail_accepts,
        );
    }

    // Threshold failed — try rook rescue before delay/force-accept.
    let rescued = if allow_rook {
        rook_rescue_with_hints(a, nrow, ncol, k, params, rook_hints)
    } else {
        None
    };
    if let Some(pivot) = rescued {
        *n_rook_rescues += 1;
        for &(p, q) in &pivot.swaps[..pivot.n_swaps] {
            swap_rows_cols(a, nrow, p, q, perm);
        }
        match pivot.kind {
            RookKind::Pivot1x1 => {
                let d_new = a[k * nrow + k];
                // A rook-accepted pivot below the rank-deficiency floor is
                // *live* (its L column is kept and the solve now divides by it,
                // issue #116) but ill-conditioned: flag iterative refinement
                // and count it as a tiny pivot, matching the static-floor and
                // F-01 accept paths (the rook path previously set neither).
                // Inertia is unchanged — still counted by sign.
                if d_new.abs() <= params.null_pivot_tol {
                    *needs_refinement = true;
                    *n_tiny += 1;
                }
                if d_new > 0.0 {
                    *pos += 1;
                } else {
                    *neg += 1;
                }
                return Ok(PivotOutcome::Accepted);
            }
            RookKind::Pivot2x2 => {
                let d11 = a[k * nrow + k];
                let d21 = a[k * nrow + (k + 1)];
                let d22 = a[(k + 1) * nrow + (k + 1)];
                return Ok(PivotOutcome::AcceptedRook2x2 { d11, d21, d22 });
            }
        }
    }

    // Rook could not rescue — delegate to the existing delay /
    // force-accept logic.
    try_reject_1x1_frontal(
        a,
        nrow,
        k,
        col_max,
        may_delay,
        params,
        pos,
        neg,
        zero,
        needs_refinement,
        n_tiny,
        n_threshold_fail_accepts,
    )
}

/// 1×1 rank-1 update: update columns k+1..n after eliminating column k.
///
/// `fma=true` selects the FMA panel kernels (issue #8 opt-in); `fma=false`
/// preserves the cross-arch bit-exact non-FMA path.
pub(crate) fn do_1x1_update(a: &mut [f64], n: usize, k: usize, fma: bool) {
    // Issue #9 Step 2: route n==32 to the block-32 SIMD body. Bit-exact
    // per the parity sweep in `block_ldlt32::tests` (4 unit tests cover
    // p=0/5/30 + zero-pivot).
    if n == crate::dense::block_ldlt32::BLOCK_SIZE {
        crate::dense::block_ldlt32::update_1x1_block32(a, k, fma);
        return;
    }
    let d = a[k * n + k];
    if d.abs() == 0.0 {
        return;
    }
    let inv_d = 1.0 / d;
    for i in (k + 1)..n {
        a[k * n + i] *= inv_d;
    }
    for j in (k + 1)..n {
        let l_jk = a[k * n + j];
        let alpha = l_jk * d;
        // src = column k rows j..n (already scaled by inv_d above);
        // dst = column j rows j..n. Disjoint because k < j.
        let (before, rest) = a.split_at_mut(j * n);
        let src = &before[k * n + j..k * n + n];
        let dst = &mut rest[j..n];
        if fma {
            schur_kernel::axpy_minus_unroll4(dst, src, alpha);
        } else {
            schur_kernel::axpy_minus_unroll4_nofma(dst, src, alpha);
        }
    }
}

/// Rank-2 update after a 2×2 pivot at columns `k`, `k+1`.
///
/// `fma=true` selects the FMA panel kernels (issue #8 opt-in); `fma=false`
/// preserves the cross-arch bit-exact non-FMA path.
pub(crate) fn do_2x2_update(
    a: &mut [f64],
    n: usize,
    k: usize,
    d11: f64,
    d21: f64,
    d22: f64,
    fma: bool,
) {
    // Issue #9 Step 2: route n==32 to the block-32 body. The Step 4 SIMD
    // rank-2 kernel is still pending, so update_2x2_block32 is currently
    // the scalar per-column axpy2 (bit-identical to this function at
    // n==32); the indirection is a hook for Step 4.
    if n == crate::dense::block_ldlt32::BLOCK_SIZE {
        crate::dense::block_ldlt32::update_2x2_block32(a, k, d11, d21, d22, fma);
        return;
    }
    let det = d11 * d22 - d21 * d21;
    if det.abs() == 0.0 {
        return;
    }
    let inv_det = 1.0 / det;

    for i in (k + 2)..n {
        let a_ik = a[k * n + i];
        let a_ik1 = a[(k + 1) * n + i];
        a[k * n + i] = (d22 * a_ik - d21 * a_ik1) * inv_det;
        a[(k + 1) * n + i] = (d11 * a_ik1 - d21 * a_ik) * inv_det;
    }

    for j in (k + 2)..n {
        let l_j0 = a[k * n + j];
        let l_j1 = a[(k + 1) * n + j];
        let dl_j0 = d11 * l_j0 + d21 * l_j1;
        let dl_j1 = d21 * l_j0 + d22 * l_j1;
        // src0, src1 = columns k, k+1 rows j..n (scaled by the
        // rank-1 block of the 2×2 update above); dst = column j
        // rows j..n. Pairwise disjoint because k < k+1 < j.
        let (before, rest) = a.split_at_mut(j * n);
        let src0 = &before[k * n + j..k * n + n];
        let src1 = &before[(k + 1) * n + j..(k + 1) * n + n];
        let dst = &mut rest[j..n];
        if fma {
            schur_kernel::axpy2_minus_unroll4(dst, src0, dl_j0, src1, dl_j1);
        } else {
            schur_kernel::axpy2_minus_unroll4_nofma(dst, src0, dl_j0, src1, dl_j1);
        }
    }
}

/// Count inertia of a 2×2 D block `[[d11, d21], [d21, d22]]`, returning
/// an `Inertia` struct. Thin wrapper over [`classify_2x2_inertia`];
/// propagates the non-finite-block error (issue #122B).
fn count_2x2_inertia_val(d11: f64, d21: f64, d22: f64) -> Result<Inertia, FeralError> {
    classify_2x2_inertia(d11, d21, d22)
}

/// Determinant of the symmetric 2×2 `[[d11, d21], [d21, d22]]` computed
/// without catastrophic cancellation.
///
/// `det = d11*d22 - d21*d21` written naively loses all significant
/// digits — and can flip sign or round to *exactly* 0.0 — when the two
/// products are close: a borderline pivot, or a block one of whose
/// diagonal entries lies far below the other's ULP (as for a split MC64
/// pair reaching the root front, the pinene Track-A3 case).
///
/// This uses Kahan's fused difference-of-products: with `w = fl(d21*d21)`
/// and its exact rounding error `e = fma(d21, d21, -w)`, the determinant
/// is `(d11*d22 - w) + e`, the first term evaluated with one `fma`. The
/// result has relative error ≤ 2·u for *any* inputs (Jeannerod, Louvet &
/// Muller 2013), so `sign(det)` is exact whenever the block is not
/// genuinely singular to working precision. The product `d11*d22` never
/// adds `d11` into `d22`, so no diagonal entry is annihilated — unlike
/// `tr = d11+d22` or the discriminant `(d11-d22)^2`.
///
/// `f64::mul_add` is a correctly-rounded fused multiply-add on every
/// platform (hardware FMA where available, software otherwise).
#[inline]
fn det_sym2x2(d11: f64, d21: f64, d22: f64) -> f64 {
    let w = d21 * d21;
    let e = d21.mul_add(d21, -w); // exact rounding error of d21*d21
    let f = d11.mul_add(d22, -w); // d11*d22 - w
    f + e
}

/// Inertia of the symmetric 2×2 `[[d11, d21], [d21, d22]]`, classified
/// from the cancellation-free sign of its determinant ([`det_sym2x2`])
/// and the sign of its trace.
///
/// For a symmetric 2×2 the eigenvalues `λ₁,λ₂` satisfy `λ₁·λ₂ = det` and
/// `λ₁+λ₂ = tr`, so the inertia is fixed by those two signs alone:
///
/// * `det < 0` → eigenvalues straddle zero → `(1, 1, 0)`
/// * `det > 0` → both share the sign of `tr` (which is then non-zero) →
///   `(2, 0, 0)` if `tr > 0`, else `(0, 2, 0)`
/// * `det == 0` → one eigenvalue is exactly 0, the other equals `tr` →
///   `(1, 0, 1)` / `(0, 1, 1)` / `(0, 0, 2)` by the sign of `tr`
///
/// This never inspects a *subtracted* eigenvalue, so it cannot fabricate
/// a spurious zero the way `0.5·(tr ∓ s)` does when `tr ≈ s`: a genuine
/// non-singular block whose small eigenvalue rounds to 0.0 there is here
/// classified by `sign(det)`, which `det_sym2x2` keeps exact. A `zero`
/// is produced only on genuine exact singularity (`det_sym2x2 == 0.0`).
/// `sign(tr)` is reliable because correctly-rounded FP addition never
/// rounds a non-zero sum across zero. See journal 2026-05-21-03 §18:05
/// and `dev/plans/kkt-cascade-fix2-2x2-inertia-cancellation.md`.
#[inline]
fn classify_2x2_inertia(d11: f64, d21: f64, d22: f64) -> Result<Inertia, FeralError> {
    // Non-finite guard (issue #122B): a NaN `det`/`tr` fails every ordered
    // comparison below and would fall through to the `(0, 0, 2)` arm —
    // certifying a NaN block as two *zero* eigenvalues, the worst possible
    // failure shape for a solver with a hard inertia contract. Block inputs
    // are validated finite at factor entry, but an intermediate `inf − inf`
    // in a release-mode Schur update is not excluded, so reject here rather
    // than launder it into a certified inertia.
    if !d11.is_finite() || !d21.is_finite() || !d22.is_finite() {
        return Err(FeralError::NumericalOverflow(format!(
            "non-finite 2x2 pivot block: d11={}, d21={}, d22={}",
            d11, d21, d22
        )));
    }
    let det = det_sym2x2(d11, d21, d22);
    let tr = d11 + d22;
    let inertia = if det < 0.0 {
        Inertia::new(1, 1, 0)
    } else if det > 0.0 {
        if tr > 0.0 {
            Inertia::new(2, 0, 0)
        } else {
            Inertia::new(0, 2, 0)
        }
    } else {
        // det == 0.0 exactly — genuinely singular: one eigenvalue is 0,
        // the other equals tr.
        if tr > 0.0 {
            Inertia::new(1, 0, 1)
        } else if tr < 0.0 {
            Inertia::new(0, 1, 1)
        } else {
            Inertia::new(0, 0, 2)
        }
    };
    Ok(inertia)
}

/// Closed-form eigenvalues of the symmetric 2×2 matrix
/// `[[d11, d21], [d21, d22]]`.
///
/// Returns `(λ_max, λ_min)`. The discriminant is computed as
/// `(d11 - d22)^2 + 4*d21^2` (sum of squares, never negative, no
/// cancellation), guaranteeing real eigenvalues and the correct sign
/// classification even when `det = d11*d22 - d21*d21` would underflow
/// or flip sign under round-off.
#[inline]
fn sym2_eigenvalues(d11: f64, d21: f64, d22: f64) -> (f64, f64) {
    let tr = d11 + d22;
    let diff = d11 - d22;
    // disc = (d11 - d22)^2 + (2*d21)^2 — algebraically equal to tr^2 - 4*det
    // but free of cancellation.  Clamp to 0 to guard against -0.0 from FMA
    // contractions (theoretically impossible for a sum of squares; cheap).
    let disc = (diff * diff + (2.0 * d21) * (2.0 * d21)).max(0.0);
    let s = disc.sqrt();
    let lam1 = 0.5 * (tr + s);
    let lam2 = 0.5 * (tr - s);
    (lam1, lam2)
}

/// Find max |A[i,k]| for i > k (column k, below diagonal).
/// Returns (max_value, row_index_of_max).
fn column_offdiag_max(a: &[f64], n: usize, k: usize) -> (f64, usize) {
    let mut max_val = 0.0;
    let mut max_idx = k + 1;
    for i in (k + 1)..n {
        let val = a[k * n + i].abs();
        if val > max_val {
            max_val = val;
            max_idx = i;
        }
    }
    (max_val, max_idx)
}

/// Compute the max off-diagonal magnitude in the full symmetric row/column r,
/// restricted to the trailing submatrix starting at column k.
/// This searches both below the diagonal (column r, rows > r) and
/// to the left of the diagonal (row r, columns `k..r`, i.e. `k` through
/// `r-1` inclusive).
///
/// IMPORTANT: the left-of-diagonal range **includes** position (r, k).
/// This is deliberate and load-bearing — it matches LAPACK dsytf2's
/// ROWMAX, which includes A(IMAX, K). A(r, k) is the candidate pivot's
/// partner entry; dropping it (e.g. narrowing the loop to `(k+1)..r`)
/// would corrupt Bunch-Kaufman pivot selection. Pinned by
/// `row_offdiag_tests::row_offdiag_max_includes_position_r_k` (finding
/// D8, dev/research/repo-review-2026-06-09.md).
fn symmetric_row_offdiag_max(a: &[f64], n: usize, k: usize, r: usize) -> f64 {
    let mut max_val = 0.0;

    // Below diagonal: column r, rows r+1..n
    for i in (r + 1)..n {
        let val = a[r * n + i].abs();
        if val > max_val {
            max_val = val;
        }
    }

    // Left of diagonal: row r, columns k..r (stored as a[col*n + r] for col < r)
    for j in k..r {
        let val = a[j * n + r].abs();
        if val > max_val {
            max_val = val;
        }
    }

    max_val
}

/// Swap rows and columns p and q in the lower triangle of the working matrix,
/// and update the permutation vector.
/// Fine-grained delayed pivoting (Track A2 / Fix 1).
///
/// The Bunch-Kaufman pivot at column `k` delayed. Rather than breaking
/// the driver loop — which forfeits the whole remaining tail of the
/// supernode as delayed pivots (the cascade amplifier, see
/// `dev/research/kkt-cascade-amplifier-2026-05-21.md`) — swap the stuck
/// column out to the fully-summed boundary `*ncol_eff - 1` and shrink
/// the eligible range. The driver then keeps eliminating at `k`, so a
/// delay forfeits exactly one column.
///
/// Sound because a `Delayed` return leaves the front clean (see
/// `PivotOutcome::Delayed`): columns `[k, nrow)` are consistently
/// updated through pivot `k-1`, so this symmetric swap of two
/// un-eliminated columns introduces no inconsistency. `swap_rows_cols`
/// records the permutation in `perm`; the multifrontal driver maps the
/// contribution block back through `perm` (`factorize.rs` builds the
/// contrib row indices as `row_indices[ff.perm[nelim + cj]]`), so the
/// order of delayed columns within the block does not matter.
#[inline]
fn delay_swap_to_boundary(
    a: &mut [f64],
    nrow: usize,
    k: usize,
    ncol_eff: &mut usize,
    perm: &mut [u32],
) {
    debug_assert!(
        k < *ncol_eff,
        "stuck column {k} must lie within the eligible range [k, {})",
        *ncol_eff,
    );
    *ncol_eff -= 1;
    swap_rows_cols(a, nrow, k, *ncol_eff, perm);
}

fn swap_rows_cols<T>(a: &mut [f64], n: usize, p: usize, q: usize, perm: &mut [T]) {
    if p == q {
        return;
    }
    // Ensure p < q
    let (p, q) = if p < q { (p, q) } else { (q, p) };

    // Swap permutation entries
    perm.swap(p, q);

    // Swap diagonal entries
    a.swap(p * n + p, q * n + q);

    // Swap columns p and q below row q (both in lower triangle)
    for i in (q + 1)..n {
        a.swap(p * n + i, q * n + i);
    }

    // Swap entries in column p (rows p+1..q-1) with entries in row q (cols p+1..q-1)
    // a[p*n + i] (col p, row i) with a[i*n + q] (col i, row q) for i in (p+1)..q
    for i in (p + 1)..q {
        a.swap(p * n + i, i * n + q);
    }

    // Swap a[p*n + q] (col p, row q) with... nothing — this is the (q, p) entry
    // In symmetric swap, the off-diagonal (p, q) entry needs special handling:
    // swap columns p row p+1..q-1 already done
    // Swap rows: for columns 0..p, swap a[j*n + p] with a[j*n + q]
    for j in 0..p {
        a.swap(j * n + p, j * n + q);
    }
}

/// Perform a 1×1 pivot at position k: compute L column, rank-1 update,
/// and fused argmax of the next column (Section 6 of research note).
/// Returns (gamma0_next, r_next) for the next pivot step's column.
///
/// `col_max` is the maximum off-diagonal magnitude in the column being
/// used as pivot (gamma0 for k-no-swap, gamma_r for k↔r swap). The pivot
/// is rejected via the ForceAccept path whenever
/// `|d| < max(zero_tol, pivot_threshold * col_max)`. This matches
/// MUMPS dfac_front_aux.F:1494-1495 and SSIDS options%u semantics:
/// the pivot must dominate its column by at least 1/u, otherwise the
/// rank-1 update would amplify rounding by ~1/|d| per position.
/// Scale column `k` by `1/d`, apply the rank-1 trailing update to
/// columns `k+1..n`, and return the fused `(gamma0, argmax-row)` of the
/// updated column `k+1` — the shared tail of both `do_1x1_pivot`
/// branches (main and static-floor, previously duplicated).
///
/// Deliberately scalar: an explicit pulp SIMD route (one dispatch per
/// pivot step, byte-exact) was built and measured flat at every size —
/// eager n=512: 11.21 vs 11.23 ms; n=200/96 identical; all warm fixture
/// medians unchanged — because these plain loops already autovectorize
/// and the eager path is pivot-search/bandwidth-bound. Reverted; see
/// dev/tried-and-rejected.md 2026-08-09 and
/// dev/research/small-front-eager-simd-2026-08-09.md before retrying.
fn rank1_scale_update_argmax(a: &mut [f64], n: usize, k: usize, d: f64) -> (f64, usize) {
    let d_inv = 1.0 / d;
    for i in (k + 1)..n {
        a[k * n + i] *= d_inv;
    }

    let mut next_gamma0 = 0.0;
    let mut next_r = k + 2;

    // Fused rank-1 update + argmax of column k+1.
    // Column k+1 is only updated in the j=k+1 iteration, so it is
    // handled separately to track the argmax during the same memory
    // pass.
    if k + 1 < n {
        let j = k + 1;
        let l_jk = a[k * n + j];
        let l_jk_d = l_jk * d;
        // Update diagonal
        a[j * n + j] -= a[k * n + j] * l_jk_d;
        // Update off-diagonal and track argmax
        for i in (j + 1)..n {
            a[j * n + i] -= a[k * n + i] * l_jk_d;
            let val = a[j * n + i].abs();
            if val > next_gamma0 {
                next_gamma0 = val;
                next_r = i;
            }
        }
    }

    // Remaining columns: plain update (no argmax tracking)
    for j in (k + 2)..n {
        let l_jk = a[k * n + j];
        let l_jk_d = l_jk * d;
        for i in j..n {
            a[j * n + i] -= a[k * n + i] * l_jk_d;
        }
    }

    (next_gamma0, next_r)
}

#[allow(clippy::too_many_arguments)]
fn do_1x1_pivot(
    a: &mut [f64],
    n: usize,
    k: usize,
    col_max: f64,
    params: &BunchKaufmanParams,
    pos: &mut usize,
    neg: &mut usize,
    // Issue #54: SSIDS-aligned. Strict-zero pivots (the ForceAccept
    // branch below) increment `zero`, not pos/neg by sign.
    zero: &mut usize,
    needs_refinement: &mut bool,
    n_tiny: &mut usize,
    n_threshold_fail_accepts: &mut usize,
) -> Result<(f64, usize), FeralError> {
    let mut d = a[k * n + k];

    // Issue #38: MA57-style static-pivot perturbation. If a static-pivot
    // floor is enabled and `|d|` is below it, perturb `d` up to the
    // floor with the current sign preserved (sign(0) → +). Count by
    // sign, mark needs_refinement, and skip the column-relative
    // rejection logic — the floored pivot is, by construction, large
    // enough to use directly. See
    // `dev/research/static-pivot-perturbation-2026-05-17.md`.
    if params.static_pivot_floor > 0.0 && d.abs() < params.static_pivot_floor {
        d = perturb_to_floor(d, params.static_pivot_floor);
        a[k * n + k] = d;
        *needs_refinement = true;
        *n_tiny += 1;
        if d > 0.0 {
            *pos += 1;
        } else {
            *neg += 1;
        }
        return Ok(rank1_scale_update_argmax(a, n, k, d));
    }

    let threshold = (params.pivot_threshold * col_max).max(params.null_pivot_tol);

    if d.abs() <= threshold {
        // Pivot rejected (either absolute floor or column-relative
        // Duff-Reid/MUMPS threshold). Three-way split mirrors
        // try_reject_1x1_frontal: strict-zero (zero L), rank-deficiency
        // band (count zero but keep factor live), or small-but-real
        // (count by sign). Issue #213: under `PerturbToEps` a sub-floor
        // pivot is perturbed, not accepted as case (b).
        if d.abs() <= params.zero_tol || below_perturb_floor(d, params) {
            // Truly-zero path: zero L, route by on_zero_pivot.
            match params.on_zero_pivot {
                ZeroPivotAction::ForceAccept => {
                    // Issue #54: SSIDS-aligned. Strict-zero pivot goes
                    // into the `zero` bucket; L column and diagonal are
                    // zeroed so `solve` skips this position. Matches
                    // SSIDS `ldlt_tpp.cxx:179-204` and MA57.
                    *needs_refinement = true;
                    *zero += 1;
                    set_l_column_identity(a, n, k)?;
                    a[k * n + k] = 0.0;
                    // D1 (dev/research/repo-review-2026-06-09.md): no
                    // rank-1 update ran (column k was zeroed), so the
                    // trailing submatrix is unchanged. Returning a
                    // fabricated fused `(0.0, k+2)` would make the caller's
                    // next iteration see `gamma0 == 0.0`, take the
                    // "zero off-diagonal column" fast path, and discard
                    // column k+1's real off-diagonals. Report the genuine
                    // off-diagonal max of the (unmodified) next column
                    // instead. `do_1x1_pivot` is only called for
                    // remaining >= 2, so `k+1 < n`.
                    return Ok(column_offdiag_max(a, n, k + 1));
                }
                ZeroPivotAction::Fail => return Err(FeralError::NumericallyRankDeficient),
                ZeroPivotAction::PerturbToEps { abs_floor } => {
                    d = perturb_to_floor(d, abs_floor);
                    a[k * n + k] = d;
                    *needs_refinement = true;
                    // D9 (repo-review-2026-06-09.md): count the perturbed
                    // pivot as tiny, matching the `n_tiny` contract ("bump
                    // at each `perturb_to_floor` call site") honored by the
                    // static-floor path above and the sibling
                    // `try_reject_1x1_frontal` / `count_1x1_inertia`.
                    *n_tiny += 1;
                    if d > 0.0 {
                        *pos += 1;
                    } else {
                        *neg += 1;
                    }
                    // Fall through to L scaling + rank-1 update with the
                    // perturbed `d` already counted.
                }
            }
        } else if matches!(params.on_zero_pivot, ZeroPivotAction::ForceAccept)
            && d.abs() <= params.null_pivot_tol
        {
            // F-01 rank-deficiency band: sign-fallback (2026-05-17).
            // Pivot is above zero_tol but inside the rank-deficiency
            // floor. Count by sign (same treatment as case b below)
            // and flag for iterative refinement. The factor stays
            // live: L is scaled by d, the trailing update fires, and
            // the solve divides by the small-but-real pivot.
            //
            // Why not "always zero" (the original F-01 rule): a
            // band pivot that clears |d| > EPS is distinguishable
            // from zero in IEEE 754; calling it zero diverges from
            // MUMPS/SSIDS consensus on borderline-singular matrices
            // (FBRAIN3LS_0839, issue #39). The
            // `BunchKaufmanParams::null_pivot_tol` doc has the full
            // trade-off analysis; see also
            // `dev/research/f01-rankdef-underreporting.md`.
            *needs_refinement = true;
            *n_threshold_fail_accepts += 1;
            if d > 0.0 {
                *pos += 1;
            } else {
                *neg += 1;
            }
        } else {
            // Small but real (case b): accept with sign. Counted so
            // callers can see the `|L| <= 1/u` bound fail (issue #213).
            *needs_refinement = true;
            *n_threshold_fail_accepts += 1;
            if d > 0.0 {
                *pos += 1;
            } else {
                *neg += 1;
            }
        }
    } else {
        // Accept: count inertia by sign.
        if d > 0.0 {
            *pos += 1;
        } else {
            *neg += 1;
        }
    }

    Ok(rank1_scale_update_argmax(a, n, k, d))
}

/// Perform a 2×2 pivot at positions {k, k+1}.
/// Uses the normalized computation from faer to avoid catastrophic cancellation.
/// Returns (gamma0_next, r_next) for the next pivot step's column.
#[allow(clippy::too_many_arguments)]
fn do_2x2_pivot(
    a: &mut [f64],
    n: usize,
    k: usize,
    subdiag: &mut [f64],
    params: &BunchKaufmanParams,
    pos: &mut usize,
    neg: &mut usize,
    zero: &mut usize,
    needs_refinement: &mut bool,
    n_tiny: &mut usize,
) -> Result<(f64, usize), FeralError> {
    let mut a00 = a[k * n + k];
    let a10 = a[k * n + (k + 1)];
    let mut a11 = a[(k + 1) * n + (k + 1)];

    // Issue #38: MA57-style static-pivot perturbation on the 2×2 block.
    // If `static_pivot_floor > 0.0` and the smaller |eigenvalue| is
    // below the floor, shift the diagonals to push that eigenvalue to
    // ±floor before the rank-2 update fires. Mark needs_refinement.
    // The block remains symmetric and well-conditioned for the
    // downstream Schur update. See
    // `dev/research/static-pivot-perturbation-2026-05-17.md`.
    if let Some((new_a00, new_a11)) = perturb_2x2_to_floor(a00, a10, a11, params.static_pivot_floor)
    {
        a00 = new_a00;
        a11 = new_a11;
        a[k * n + k] = a00;
        a[(k + 1) * n + (k + 1)] = a11;
        *needs_refinement = true;
        *n_tiny += 1;
    }

    // Store the 2×2 block subdiagonal
    subdiag[k] = a10;

    // Count inertia from the 2×2 block. The cancellation-prone
    // `det = a00*a11 - a10*a10` is still needed for the rank-deficiency
    // gate (zero_tol_2x2 / null_pivot_tol_2x2). Sign-counting itself is
    // done from `a10` via the cancellation-free discriminant form inside
    // `count_2x2_inertia`. See issue #38.
    let det = a00 * a11 - a10 * a10;
    count_2x2_inertia(
        det,
        a00,
        a10,
        a11,
        params,
        pos,
        neg,
        zero,
        needs_refinement,
        n_tiny,
    )?;

    if (k + 2) >= n {
        // No trailing submatrix to update
        return Ok((0.0, 0));
    }

    // Normalized 2×2 computation (from faer, Section 4.3 of research note)
    let d10_abs = a10.abs();

    if d10_abs < f64::EPSILON * 1e-10 {
        // Degenerate 2×2 block — treat L columns as zero
        erase_finite(&mut a[k * n + k + 2..(k + 1) * n], k)?;
        erase_finite(&mut a[(k + 1) * n + k + 2..(k + 2) * n], k + 1)?;
        // D1 (dev/research/repo-review-2026-06-09.md): no rank-2 update
        // ran, so the trailing submatrix is unchanged. As in the 1×1
        // strict-zero branch, returning a fabricated `(0.0, k+3)` would
        // make the caller discard column k+2's real off-diagonals via the
        // "zero off-diagonal column" fast path. Report the genuine
        // off-diagonal max of the (unmodified) next column. The
        // `(k+2) >= n` early return above guarantees `k+2 < n`.
        return Ok(column_offdiag_max(a, n, k + 2));
    }

    let d00 = a00 / d10_abs;
    let d11 = a11 / d10_abs;
    let t = 1.0 / (d00 * d11 - 1.0);
    let d10 = a10 / d10_abs; // sign only (±1 for reals)
    let d = t / d10_abs;

    let mut next_gamma0 = 0.0;
    let mut next_r = k + 3;

    // Fused rank-2 update + argmax of next column (k+2).
    // Column k+2 is only updated in the j=k+2 iteration, so handle separately.
    if k + 2 < n {
        let j = k + 2;
        let x0 = a[k * n + j];
        let x1 = a[(k + 1) * n + j];
        let w0 = (x0 * d11 - x1 * d10) * d;
        let w1 = (x1 * d00 - x0 * d10) * d;

        // Update diagonal
        a[j * n + j] -= a[k * n + j] * w0 + a[(k + 1) * n + j] * w1;
        // Update off-diagonal and track argmax for column k+2
        for i in (j + 1)..n {
            a[j * n + i] -= a[k * n + i] * w0 + a[(k + 1) * n + i] * w1;
            let val = a[j * n + i].abs();
            if val > next_gamma0 {
                next_gamma0 = val;
                next_r = i;
            }
        }

        a[k * n + j] = w0;
        a[(k + 1) * n + j] = w1;
    }

    // Remaining columns: plain update (no argmax tracking)
    for j in (k + 3)..n {
        let x0 = a[k * n + j];
        let x1 = a[(k + 1) * n + j];
        let w0 = (x0 * d11 - x1 * d10) * d;
        let w1 = (x1 * d00 - x0 * d10) * d;

        for i in j..n {
            a[j * n + i] -= a[k * n + i] * w0 + a[(k + 1) * n + i] * w1;
        }

        a[k * n + j] = w0;
        a[(k + 1) * n + j] = w1;
    }

    Ok((next_gamma0, next_r))
}

/// Count inertia for a 1×1 pivot at position `k` (column-major stride
/// `stride`). When the pivot is below `zero_tol` and the configured
/// `ZeroPivotAction` is `PerturbToEps`, the diagonal entry at
/// `a[k*stride + k]` is overwritten with the perturbed pivot in place
/// so the D-block solve will divide by the bounded magnitude.
#[allow(clippy::too_many_arguments)]
fn count_1x1_inertia(
    a: &mut [f64],
    stride: usize,
    k: usize,
    params: &BunchKaufmanParams,
    pos: &mut usize,
    neg: &mut usize,
    // Issue #54: SSIDS-aligned. Strict-zero pivots (the ForceAccept
    // branch below) increment `zero`, not pos/neg by sign.
    zero: &mut usize,
    needs_refinement: &mut bool,
    // Issue #55 Phase A1: MUMPS `INFO(25) = NBTINYW` equivalent.
    // Incremented at each `perturb_to_floor` call site below.
    n_tiny: &mut usize,
) -> Result<(), FeralError> {
    let d = a[k * stride + k];

    // Issue #38: MA57-style static-pivot perturbation. The callers of
    // `count_1x1_inertia` (factor.rs:619, 2065, 2958) are always the
    // "zero off-diagonal column" branch — no trailing update fires on
    // this column, so overwriting `a[k*stride + k]` in place is sound.
    if params.static_pivot_floor > 0.0 && d.abs() < params.static_pivot_floor {
        let d_new = perturb_to_floor(d, params.static_pivot_floor);
        a[k * stride + k] = d_new;
        *needs_refinement = true;
        *n_tiny += 1;
        if d_new > 0.0 {
            *pos += 1;
        } else {
            *neg += 1;
        }
        return Ok(());
    }

    if d.abs() <= params.zero_tol {
        match params.on_zero_pivot {
            ZeroPivotAction::ForceAccept => {
                // Issue #54: SSIDS-aligned. Strict-zero pivot → `zero`
                // bucket. See `count_2x2_inertia_val` siblings and
                // `try_reject_1x1_frontal` for parallel changes.
                *needs_refinement = true;
                *zero += 1;
                Ok(())
            }
            ZeroPivotAction::Fail => Err(FeralError::NumericallyRankDeficient),
            ZeroPivotAction::PerturbToEps { abs_floor } => {
                let d_new = perturb_to_floor(d, abs_floor);
                a[k * stride + k] = d_new;
                *needs_refinement = true;
                *n_tiny += 1;
                if d_new > 0.0 {
                    *pos += 1;
                } else {
                    *neg += 1;
                }
                Ok(())
            }
        }
    } else if matches!(params.on_zero_pivot, ZeroPivotAction::ForceAccept)
        && d.abs() <= params.null_pivot_tol
    {
        // F-01 rank-deficiency band: sign-fallback (2026-05-17). Count
        // by sign, leave d intact so the solve can divide (solve still
        // checks the strict factors.zero_tol). Sign-fallback restores
        // MUMPS/SSIDS consensus on borderline-singular matrices where
        // the trailing pivot rounds to just above EPS but well below
        // the Wilkinson floor. See `BunchKaufmanParams::null_pivot_tol`
        // doc and `dev/research/f01-rankdef-underreporting.md`
        // 2026-05-17 addendum.
        *needs_refinement = true;
        if d > 0.0 {
            *pos += 1;
        } else {
            *neg += 1;
        }
        Ok(())
    } else if d > 0.0 {
        *pos += 1;
        Ok(())
    } else {
        *neg += 1;
        Ok(())
    }
}

/// Count inertia for a 2×2 pivot block.
///
/// Classifies signs via [`classify_2x2_inertia`] — the cancellation-free
/// `sign(det)` (Kahan difference-of-products) plus `sign(tr)` — matching
/// `count_2x2_inertia_val` and the rmumps / canonical-MUMPS conventions.
/// The caller still passes the precomputed `det`, which is only used here
/// for the rank-deficiency gates (`zero_tol_2x2`, `null_pivot_tol_2x2`).
/// The sign accounting no longer depends on that cancellation-prone
/// `det`: a borderline (+,+) block whose `det = a00*a11 - a10*a10`
/// flipped sign under round-off would previously have been mis-counted
/// as (+,−), and (Track A3) a genuine non-singular block whose small
/// eigenvalue `0.5·(tr∓s)` rounds to exactly 0.0 was mis-counted as
/// having a `zero`. The closed-form classifier was originally proposed
/// against issue #38 Failure B (rocket_12800 wrong inertia by 1-2 on
/// early IPM iters); the diagnostic probe disproved that hypothesis —
/// rocket_12800's 2×2 blocks are all well-separated (+,−), and the
/// inertia gap versus MA57 comes from MA57's `cntl(5)` static-pivot
/// perturbation, not from a sign-counting bug. See
/// `dev/journal/2026-05-17-01.org` 16:30 entry for the disproof.
#[allow(clippy::too_many_arguments)]
fn count_2x2_inertia(
    det: f64,
    a00: f64,
    a10: f64,
    a11: f64,
    params: &BunchKaufmanParams,
    pos: &mut usize,
    neg: &mut usize,
    zero: &mut usize,
    needs_refinement: &mut bool,
    // Reserved for issue #55 Phase A1: the 2×2 perturb_2x2_to_floor
    // site lives in the *callers* of count_2x2_inertia (do_2x2_pivot,
    // scalar_pivot_step), not here. This parameter is currently unused
    // but kept in the signature to match count_1x1_inertia and to
    // accommodate future near-singular bounded-Δ perturbations of the
    // 2×2 determinant gate.
    _n_tiny: &mut usize,
) -> Result<(), FeralError> {
    // 2026-04-27 (Fix B in dev/research/2x2-bk-inertia-accounting.md):
    // switched the same-sign branch from `a00 > 0` to `trace > 0`. KKT
    // matrices produce 2×2 blocks where `a00 == 0` (variable rows have
    // zero Hessian diagonal) but `a11` carries the sign — the old rule
    // mis-attributed those. The trace-based rule matches canonical
    // Fortran MUMPS on ACOPP30_0000 (see dev/journal/2026-04-12-01.org
    // §15:45 "MAJOR FINDING"). The 2026-04-12 attempt was abandoned
    // because it regressed 16 dense matrices vs rmumps; the regression
    // was against an outdated rmumps oracle, not against canonical
    // MUMPS.
    //
    // 2026-05-17 (issue #38 Failure B): switched the same-sign branch
    // sign-decision from `det > 0` plus trace to the closed-form
    // eigenvalue computation.
    //
    // 2026-05-21 (Track A3, Fix 2): replaced the `sym2_eigenvalues`
    // sign-counting with `classify_2x2_inertia`. `sym2_eigenvalues`
    // computes `λ = 0.5·(tr ∓ s)`; that final subtraction itself
    // cancels and IEEE-rounds an analytically-nonzero small eigenvalue
    // of a genuine non-singular block to *exactly* 0.0, which the
    // non-singular branch below then mis-counted as `zero` (pinene
    // KKT iters 8/9). `classify_2x2_inertia` decides from the
    // cancellation-free `sign(det)` (Kahan difference-of-products) and
    // never inspects a subtracted eigenvalue. See journal
    // 2026-05-21-03 §18:05 and
    // `dev/plans/kkt-cascade-fix2-2x2-inertia-cancellation.md`.
    //
    // The `det` argument (the cancellation-prone `a00*a11 - a10*a10`)
    // is retained only for the near-singular *gates* below — it selects
    // which band a block falls in (and hence `needs_refinement`); the
    // sign accounting no longer depends on it.
    if det.abs() <= params.zero_tol_2x2 {
        // Near-singular 2×2 block.
        match params.on_zero_pivot {
            ZeroPivotAction::ForceAccept | ZeroPivotAction::PerturbToEps { .. } => {
                // Issue #42 (Option A): a force-accepted near-singular
                // 2×2 block never reports a `zero` pivot — both
                // eigenvalues are counted by sign. `classify_2x2_inertia`
                // yields a genuine `zero` only on exact singularity
                // (`det == 0.0` to the last bit); fold that into `neg`,
                // preserving the pre-existing `λ>0 → pos, else → neg`
                // convention. PerturbToEps shares this path: a
                // bounded-Δ perturbation of the block determinant would
                // require modifying the already-applied 2×2 update,
                // which is out of scope; it gets the same sign
                // accounting and relies on iterative refinement.
                *needs_refinement = true;
                let inertia = classify_2x2_inertia(a00, a10, a11)?;
                *pos += inertia.positive;
                *neg += inertia.negative + inertia.zero;
                Ok(())
            }
            ZeroPivotAction::Fail => Err(FeralError::NumericallyRankDeficient),
        }
    } else if matches!(params.on_zero_pivot, ZeroPivotAction::ForceAccept)
        && det.abs() <= params.null_pivot_tol_2x2
    {
        // F-01 rank-deficiency band for 2×2 blocks. Issue #42 (Option
        // A): pure sign-counting — no "zero" bucket, exactly matching
        // the 1×1 paths. The only thing F-01-bandness adds for a 2×2
        // block is `needs_refinement`.
        //
        // History: the 2026-05-17 rule still counted a root as `zero`
        // when `|lam| <= zero_tol`; #39 then made the 1×1 band
        // sign-count; #42 (Option A) completes the collapse so neither
        // the 1×1 nor the 2×2 path ever increments `zero`. The block
        // update has already fired; the solve divides using strict
        // `factors.zero_tol_2x2`. See `dev/decisions.md` and
        // `dev/research/f01-rankdef-underreporting.md`.
        *needs_refinement = true;
        let inertia = classify_2x2_inertia(a00, a10, a11)?;
        *pos += inertia.positive;
        *neg += inertia.negative + inertia.zero;
        Ok(())
    } else {
        // Non-singular block: `det.abs()` is above both bands, so the
        // block is genuinely non-singular and `classify_2x2_inertia`
        // reports `(1,1,0)` / `(2,0,0)` / `(0,2,0)` — never a `zero`.
        // A `zero` is surfaced here only on the (effectively
        // unreachable) genuine exact singularity, in which case
        // reporting it honestly is correct.
        let inertia = classify_2x2_inertia(a00, a10, a11)?;
        let _ = det; // det used only for the singularity gates above
        *pos += inertia.positive;
        *neg += inertia.negative;
        *zero += inertia.zero;
        Ok(())
    }
}

/// Set L column at position k to the identity column (1 on diagonal, 0
/// below). Refuses a non-finite column, see [`erase_finite`].
fn set_l_column_identity(a: &mut [f64], n: usize, k: usize) -> Result<(), FeralError> {
    erase_finite(&mut a[k * n + k + 1..(k + 1) * n], k)
}

/// Zero the sub-diagonal entries of pivot column `k`, or refuse if one is
/// not finite (issue #262).
///
/// Every other path carries a non-finite value on into `L`, `D` or the
/// contribution block, where `check_factor_exit` or an ancestor front
/// refuses it. Only zeroing a column erases it, and that can happen
/// unnoticed: column maxima are found with `v > max`, which is false for
/// NaN, so a column whose only nonzero entries are NaN looks like a zero
/// column. Checking here costs nothing on a front that zeroes no column.
fn erase_finite(col: &mut [f64], k: usize) -> Result<(), FeralError> {
    if let Some(i) = crate::numeric::solver::first_non_finite(col) {
        return Err(FeralError::NumericalOverflow(format!(
            "pivot column {k} of a front holds a non-finite value ({}); \
             the input was finite, so an assembly sum or Schur update overflowed",
            col[i]
        )));
    }
    col.fill(0.0);
    Ok(())
}

#[cfg(test)]
mod growth_flag_tests {
    use super::*;

    fn scan(l: &[f64], flag: &mut bool) {
        assert!(check_factor_exit(l, &[], &[], flag).is_ok());
    }

    #[test]
    fn growth_below_threshold_does_not_flag() {
        let l = vec![1.0, 2.78, -2.5, 0.0, 100.0, -999_999.0];
        let mut flag = false;
        scan(&l, &mut flag);
        assert!(!flag, "max|L| = 999_999 < 1e6 should not flag");
    }

    #[test]
    fn growth_above_threshold_flags() {
        let l = vec![1.0, 2.0, 1.5e6, -3.0];
        let mut flag = false;
        scan(&l, &mut flag);
        assert!(flag, "max|L| = 1.5e6 > 1e6 must flag");
    }

    #[test]
    fn catastrophic_growth_flags() {
        let l = vec![1.0, 1.0, 8.06e16, 1.0];
        let mut flag = false;
        scan(&l, &mut flag);
        assert!(flag, "max|L| = 8e16 (bratu3d-class) must flag");
    }

    #[test]
    fn negative_large_entry_flags() {
        let l = vec![-2e10, 1.0];
        let mut flag = false;
        scan(&l, &mut flag);
        assert!(flag, "negative large |L| must flag");
    }

    #[test]
    fn already_set_flag_is_preserved() {
        let l = vec![0.0, 0.0]; // would not flag on its own
        let mut flag = true; // pre-set by zero-pivot path
        scan(&l, &mut flag);
        assert!(flag, "must not clobber pre-set flag");
    }

    #[test]
    fn empty_l_does_not_flag() {
        let l: Vec<f64> = vec![];
        let mut flag = false;
        scan(&l, &mut flag);
        assert!(!flag);
    }

    /// The comparison is strict, so a value at the threshold is not growth.
    #[test]
    fn threshold_itself_does_not_flag() {
        let mut flag = false;
        scan(&[1e6, -1e6], &mut flag);
        assert!(!flag);
    }

    /// Issue #262: a non-finite value in any stored array is refused, at
    /// every position across the 1024-entry chunk boundary, including
    /// after a chunk that only has growth and when the refinement flag is
    /// already set (the old scan returned early then).
    #[test]
    fn non_finite_value_in_any_array_is_refused() {
        let mut fired = 0;
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for pos in [0, 1, 1023, 1024, 2047, 2048, 2500] {
                for preset in [false, true] {
                    let mut l = vec![0.5; 2501];
                    l[2] = 1e9;
                    l[pos] = bad;
                    let mut flag = preset;
                    match check_factor_exit(&l, &[1.0], &[0.0], &mut flag) {
                        Err(FeralError::NumericalOverflow(m)) => {
                            assert!(m.contains(&format!("index {pos} ")), "{m}")
                        }
                        other => panic!("L[{pos}] = {bad}: {other:?}"),
                    }
                    fired += 1;
                }
            }
            for (d, e) in [([1.0, bad], [0.0, 0.0]), ([1.0, 1.0], [bad, 0.0])] {
                let mut flag = false;
                assert!(matches!(
                    check_factor_exit(&[1.0, 0.5], &d, &e, &mut flag),
                    Err(FeralError::NumericalOverflow(_))
                ));
                fired += 1;
            }
            assert!(check_equilibration_finite(&[1.0, bad]).is_err());
        }
        assert_eq!(fired, 3 * (7 * 2 + 2));
        assert!(check_equilibration_finite(&[1.0, 2.0]).is_ok());
    }

    /// The bit test against the IEEE comparison it replaces, at the edges:
    /// zeros, subnormals, both sides of each limit, infinities and NaNs of
    /// either sign.
    #[test]
    fn magnitude_test_matches_the_float_comparison() {
        let t = L_GROWTH_THRESHOLD;
        let up = f64::from_bits(t.to_bits() + 1);
        let down = f64::from_bits(t.to_bits() - 1);
        let mut hits = 0;
        for v in [
            0.0,
            5e-324,
            f64::MIN_POSITIVE,
            1.0,
            down,
            t,
            up,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(u64::MAX >> 1),
        ] {
            for v in [v, -v] {
                for limit in [t, f64::MAX] {
                    let got = any_magnitude_above(0, &[0.0, v, 1.0], limit) >> 63 != 0;
                    assert_eq!(got, v.is_nan() || v.abs() > limit, "{v} vs {limit}");
                    hits += usize::from(got);
                }
            }
        }
        // Per sign: above 1e6 are up, MAX, inf, 3 NaNs; not finite are 4.
        assert_eq!(hits, 2 * (6 + 4));
    }

    /// Growth in a later chunk is still found.
    #[test]
    fn growth_past_the_first_chunk_flags() {
        let mut l = vec![0.5; 3000];
        l[2999] = -2e6;
        let mut flag = false;
        scan(&l, &mut flag);
        assert!(flag);
    }

    /// A non-finite value in the trailing block is not refused by the
    /// front that holds it, but must leave in the contribution block, where
    /// the parent's check sees it. Front: 12 fully-summed columns (panel
    /// path) or 2 (scalar path) of 16, dominant diagonal.
    #[test]
    fn non_finite_trailing_value_reaches_the_contribution_block() {
        for ncol in [2usize, 12] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let n = 16;
                let mut m = crate::dense::matrix::SymmetricMatrix {
                    n,
                    data: vec![0.0; n * n],
                };
                for j in 0..n {
                    for i in j..n {
                        m.data[j * n + i] = if i == j { 40.0 } else { 1.0 };
                    }
                }
                m.data[13 * n + 14] = bad;
                let f = factor_frontal_blocked_in_place(
                    &mut m,
                    ncol,
                    true,
                    &BunchKaufmanParams::default(),
                )
                .unwrap();
                assert_eq!(f.nelim, ncol);
                let c = f.contrib_dim;
                let at = (13 - ncol) * c + (14 - ncol);
                assert!(!f.contrib[at].is_finite(), "ncol {ncol}, {bad}");
                let mut parent = crate::dense::matrix::SymmetricMatrix {
                    n: c,
                    data: f.contrib.clone(),
                };
                assert!(matches!(
                    factor_frontal_blocked_in_place(
                        &mut parent,
                        c,
                        false,
                        &BunchKaufmanParams::default()
                    ),
                    Err(FeralError::NumericalOverflow(_))
                ));
            }
        }
    }
}

#[cfg(test)]
mod non_finite_front_tests {
    use super::*;

    /// Issue #262: whatever the pivoting does, a non-finite value in a
    /// fully-summed column is refused or is still visible in the
    /// contribution block. Random small and panel-sized fronts, all three
    /// kernels, every zero-pivot action. Without the check in
    /// `erase_finite` about 0.6 % of these are accepted with finite factors.
    #[test]
    fn non_finite_value_is_never_silently_dropped() {
        let mut seed = 12345u64;
        let mut rnd = move |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for it in 0..40_000 {
            let n = match rnd(40) {
                0 => 70 + rnd(30) as usize,
                1..=9 => 12 + rnd(24) as usize,
                _ => 1 + rnd(10) as usize,
            };
            let ncol = if rnd(2) == 0 {
                n
            } else {
                1 + rnd(n as u64) as usize
            };
            let (density, diag, tiny) = (1 + rnd(10), rnd(3), rnd(4) == 0);
            let mut data = vec![0.0; n * n];
            for c in 0..n {
                for r in c..n {
                    let mut v = if rnd(10) < density {
                        rnd(2001) as f64 / 1000.0 - 1.0
                    } else {
                        0.0
                    };
                    if r == c {
                        v *= [0.0, 10.0, 1.0][diag as usize];
                    }
                    if tiny && rnd(3) == 0 {
                        v *= 1e-18;
                    }
                    data[c * n + r] = v;
                }
            }
            for _ in 0..1 + rnd(3) {
                let j = rnd(ncol as u64) as usize;
                let i = j + rnd((n - j) as u64) as usize;
                data[j * n + i] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][rnd(3) as usize];
            }
            let params = BunchKaufmanParams {
                on_zero_pivot: match rnd(3) {
                    0 => ZeroPivotAction::ForceAccept,
                    1 => ZeroPivotAction::Fail,
                    _ => ZeroPivotAction::PerturbToEps { abs_floor: 1e-10 },
                },
                tpp_method: if rnd(2) == 0 {
                    TppMethod::Maxfromm
                } else {
                    TppMethod::Plain
                },
                ..BunchKaufmanParams::default()
            };
            let delay = rnd(2) == 0;
            let mut m = crate::dense::matrix::SymmetricMatrix { n, data };
            let result = match it % 3 {
                0 => factor_frontal_blocked_in_place(&mut m, ncol, delay, &params),
                // Not `factor_frontal`, whose `validate()` refuses these first.
                1 => factor_frontal_in_place_with_scratch(
                    &mut m,
                    ncol,
                    delay,
                    &params,
                    &mut FactorScratch::new(),
                    ContribLayout::Square,
                ),
                _ => factor_frontal_diagonal_in_place(&mut m, ncol, &params),
            };
            if let Ok(f) = result {
                let d = f.contrib_dim;
                let visible = (0..d).any(|c| (c..d).any(|r| !f.contrib[c * d + r].is_finite()));
                assert!(visible, "case {it}: n {n}, ncol {ncol}, delay {delay}");
            }
        }
    }
}

#[cfg(test)]
mod recycle_tests {
    use super::*;

    /// Issue #249 / PR #251 review: the capacity `extract_contrib` gives a
    /// block is exactly `recycled_block_cap` (which the memory model
    /// simulates), never above `recycle_cap_limit`, and the values are the
    /// trailing block whatever buffer was recycled.
    #[test]
    fn extract_contrib_capacity_follows_the_shared_rule() {
        for cdim in [1usize, 3, 20, 511, 512, 1500] {
            let n = cdim + 2;
            let data: Vec<f64> = (0..n * n).map(|k| k as f64).collect();
            let len = packed_lower_len(cdim, cdim);
            let limit = recycle_cap_limit(len);
            let mut pools = vec![None, Some(0), Some(1), Some(3), Some(len / 2)];
            pools.extend([len - 1, len, len + len / 8, limit, limit + 1, 3 * len].map(Some));
            for pool_cap in pools {
                let mut pool = pool_cap.map(Vec::<f64>::with_capacity);
                let actual_pool = pool.as_ref().map(Vec::capacity);
                let block = extract_contrib(&data, n, 2, ContribLayout::PackedLower, &mut pool);
                assert_eq!(block.len(), len);
                assert_eq!(
                    block.capacity(),
                    recycled_block_cap(actual_pool, len),
                    "cdim {cdim}, pool {actual_pool:?}"
                );
                assert!(
                    block.capacity() <= limit,
                    "cdim {cdim}, pool {actual_pool:?}"
                );
                assert!(pool.is_none(), "the pool is always consumed");
                // Column 0 of the block is column 2 of `data` from row 2.
                assert_eq!(block[0], data[2 * n + 2]);
                assert_eq!(block[len - 1], data[(n - 1) * n + n - 1]);
            }
        }
    }
}

#[cfg(test)]
mod sym2_inertia_tests {
    use super::*;

    /// Helper: compare eigenvalues to within 1 ulp-scaled tolerance.
    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn sym2_eigs_diagonal_block() {
        let (l1, l2) = sym2_eigenvalues(3.0, 0.0, 5.0);
        assert!(close(l1, 5.0, 1e-15));
        assert!(close(l2, 3.0, 1e-15));
    }

    #[test]
    fn sym2_eigs_pure_off_diagonal() {
        // [[0, 1], [1, 0]] — eigenvalues ±1.
        let (l1, l2) = sym2_eigenvalues(0.0, 1.0, 0.0);
        assert!(close(l1, 1.0, 1e-15));
        assert!(close(l2, -1.0, 1e-15));
    }

    #[test]
    fn sym2_eigs_known_block() {
        // [[2, 1], [1, 2]] — eigenvalues 3, 1.
        let (l1, l2) = sym2_eigenvalues(2.0, 1.0, 2.0);
        assert!(close(l1, 3.0, 1e-15));
        assert!(close(l2, 1.0, 1e-15));
    }

    #[test]
    fn sym2_eigs_borderline_positive_definite_block() {
        // Construct a genuinely (+,+) block where the determinant is
        // tiny but positive: a = c = 1 + 1e-12, b = 1. Eigenvalues are
        // 2 + 1e-12 (large) and 1e-12 (small positive). The closed-form
        // discriminant `(a-c)^2 + 4*b^2 = 0 + 4 = 4` gives λ_min =
        // ((2+1e-12) - 2) / 2 = 5e-13 > 0 — bit-exact, no cancellation.
        let (l1, l2) = sym2_eigenvalues(1.0 + 1e-12, 1.0, 1.0 + 1e-12);
        assert!(l1 > 0.0, "max eigenvalue must be positive; got {l1:e}");
        assert!(
            l2 > 0.0,
            "min eigenvalue of a (+,+) borderline block must remain positive under round-off; got {l2:e}"
        );
    }

    #[test]
    fn sym2_eigs_negative_definite_block() {
        // Same block, negated: a = c = -(1+1e-12), b = 1. Eigenvalues
        // are 1 - (1+1e-12) ≈ -1e-12 (small negative) and
        // -(1+1e-12) - 1 ≈ -2 (large negative). Both non-positive.
        let (l1, l2) = sym2_eigenvalues(-(1.0 + 1e-12), 1.0, -(1.0 + 1e-12));
        assert!(l1 < 0.0, "max eigenvalue must be negative; got {l1:e}");
        assert!(l2 < 0.0, "min eigenvalue must be negative; got {l2:e}");
    }

    #[test]
    fn count_2x2_inertia_val_positive_definite() {
        let inertia = count_2x2_inertia_val(2.0, 1.0, 2.0).unwrap();
        assert_eq!(inertia.positive, 2);
        assert_eq!(inertia.negative, 0);
        assert_eq!(inertia.zero, 0);
    }

    #[test]
    fn count_2x2_inertia_val_negative_definite() {
        let inertia = count_2x2_inertia_val(-2.0, 1.0, -2.0).unwrap();
        assert_eq!(inertia.positive, 0);
        assert_eq!(inertia.negative, 2);
        assert_eq!(inertia.zero, 0);
    }

    #[test]
    fn count_2x2_inertia_val_indefinite() {
        // [[1, 2], [2, 1]] eigs are 3, -1.
        let inertia = count_2x2_inertia_val(1.0, 2.0, 1.0).unwrap();
        assert_eq!(inertia.positive, 1);
        assert_eq!(inertia.negative, 1);
        assert_eq!(inertia.zero, 0);
    }

    #[test]
    fn count_2x2_inertia_val_borderline_pd_does_not_misclassify() {
        // Block `[[a, 1], [1, a]]` with `a = 1.0 + ulp/2`. The
        // mathematically exact det is `a^2 - 1` which is a tiny
        // positive number (≈ 1.1e-16), so the matrix is positive
        // definite. But `a*a - 1.0` in IEEE arithmetic computes
        // `1.0 - 1.0 = 0.0` (the ulp is lost when squaring then
        // subtracting). The old `det > 0`-then-trace classifier would
        // fall into the `det == 0` (rank-deficient) branch and report
        // (1, 0, 1). The closed-form discriminant
        // `(a - a)^2 + 4*b^2 = 4` gives `λ_min = ((2a) - 2)/2 = a - 1`
        // ≈ 1e-16 > 0; the classifier reports (2, 0, 0).
        //
        // Either way: must not report any negative eigenvalues for a
        // matrix whose true spectrum is (+, +).
        let a = 1.0 + f64::EPSILON;
        let inertia = count_2x2_inertia_val(a, 1.0, a).unwrap();
        assert_eq!(inertia.negative, 0, "must not over-report negatives");
    }

    #[test]
    fn count_2x2_inertia_val_cancellation_does_not_flip_sign() {
        // Stronger version: same matrix shape, with a values chosen
        // so that the OLD `det = a*c - b*b` actually rounds to slightly
        // negative (it can flip sign if `b*b` rounds up while `a*c`
        // rounds down). The robust classifier still reports (2,0,0)
        // because the discriminant form cannot lose the sign.
        //
        // Use a = 1.0, b such that b*b = 1.0 - tiny, c = 1.0 + 2*tiny.
        // det_true ≈ 1.0*1.0 + 2*tiny - (1.0 - tiny) = 3*tiny > 0.
        // In IEEE the multiplications can round either way; only the
        // discriminant form is guaranteed not to flip sign.
        //
        // Pick concrete values:
        let a = 1.0;
        let c = 1.0 + 4.0 * f64::EPSILON;
        let b = (1.0 - f64::EPSILON).sqrt(); // b*b ≈ 1 - eps mathematically
        let inertia = count_2x2_inertia_val(a, b, c).unwrap();
        // True det = (1)(1 + 4eps) - (1 - eps) = 5 eps > 0; (+,+).
        assert_eq!(inertia.negative, 0, "must not over-report negatives");
    }

    // ---- Track A3 fix-forward: cancellation-free 2×2 inertia ----
    //
    // External oracle: a *diagonal* symmetric 2×2 `[[d11,0],[0,d22]]`
    // has eigenvalues `d11` and `d22` exactly, so its inertia is the
    // signs of the diagonal entries by inspection. The det/trace
    // classification of a symmetric 2×2 is textbook (λ₁λ₂ = det,
    // λ₁+λ₂ = tr). These cases are hand-derived, independent of the
    // implementation under test.
    //
    // The three `*_tiny_huge_*` cases each have a diagonal entry far
    // below the other's ULP, so `tr = d11±d22` and the discriminant
    // both annihilate the small entry — the regime where the old
    // `0.5·(tr∓s)` eigenvalue rounds an analytically-nonzero root to
    // exactly 0.0 and fabricates a spurious `zero`. They FAILED on the
    // pre-fix code; see journal 2026-05-21-03 §18:05.

    #[test]
    fn count_2x2_inertia_val_diagonal_tiny_huge_positive() {
        // [[1e-30, 0], [0, 1e30]] — eigenvalues 1e-30 and 1e30, both
        // strictly positive ⇒ inertia (2, 0, 0). det = 1e-30·1e30 = 1.0.
        let inertia = count_2x2_inertia_val(1e-30, 0.0, 1e30).unwrap();
        assert_eq!(inertia, Inertia::new(2, 0, 0), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_diagonal_tiny_neg_huge_pos() {
        // [[-1e-30, 0], [0, 1e30]] — eigenvalues -1e-30 and 1e30,
        // opposite signs ⇒ straddle ⇒ inertia (1, 1, 0).
        let inertia = count_2x2_inertia_val(-1e-30, 0.0, 1e30).unwrap();
        assert_eq!(inertia, Inertia::new(1, 1, 0), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_diagonal_both_negative() {
        // [[-1e-30, 0], [0, -1e30]] — eigenvalues -1e-30 and -1e30,
        // both strictly negative ⇒ inertia (0, 2, 0).
        let inertia = count_2x2_inertia_val(-1e-30, 0.0, -1e30).unwrap();
        assert_eq!(inertia, Inertia::new(0, 2, 0), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_genuine_singular_positive() {
        // [[0, 0], [0, 5]] — eigenvalues 0 and 5 ⇒ inertia (1, 0, 1).
        // A genuine exact zero must still be reported as `zero`.
        let inertia = count_2x2_inertia_val(0.0, 0.0, 5.0).unwrap();
        assert_eq!(inertia, Inertia::new(1, 0, 1), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_genuine_singular_negative() {
        // [[0, 0], [0, -5]] — eigenvalues 0 and -5 ⇒ inertia (0, 1, 1).
        let inertia = count_2x2_inertia_val(0.0, 0.0, -5.0).unwrap();
        assert_eq!(inertia, Inertia::new(0, 1, 1), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_genuine_double_zero() {
        // [[0, 0], [0, 0]] — both eigenvalues 0 ⇒ inertia (0, 0, 2).
        let inertia = count_2x2_inertia_val(0.0, 0.0, 0.0).unwrap();
        assert_eq!(inertia, Inertia::new(0, 0, 2), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_off_diagonal_straddle() {
        // [[0, 1], [1, 0]] — eigenvalues ±1 ⇒ inertia (1, 1, 0).
        let inertia = count_2x2_inertia_val(0.0, 1.0, 0.0).unwrap();
        assert_eq!(inertia, Inertia::new(1, 1, 0), "got {inertia}");
    }

    #[test]
    fn count_2x2_inertia_val_well_separated_pd() {
        // [[2, 1], [1, 2]] — eigenvalues 3 and 1 ⇒ inertia (2, 0, 0).
        let inertia = count_2x2_inertia_val(2.0, 1.0, 2.0).unwrap();
        assert_eq!(inertia, Inertia::new(2, 0, 0), "got {inertia}");
    }

    /// Issue #122B: a non-finite 2×2 block must be rejected, never
    /// laundered into a certified `(0, 0, 2)` (two *zero* eigenvalues).
    /// Pre-fix, NaN `det`/`tr` failed every ordered comparison and fell
    /// through to the zero-zero arm — the worst failure shape for a hard
    /// inertia contract. This tests every non-finite argument slot.
    #[test]
    fn classify_2x2_non_finite_block_errors_not_double_zero() {
        for (d11, d21, d22) in [
            (f64::NAN, 1.0, 2.0),
            (2.0, f64::NAN, 1.0),
            (1.0, 2.0, f64::NAN),
            (f64::INFINITY, 1.0, 2.0),
            (1.0, 2.0, f64::NEG_INFINITY),
            (f64::INFINITY, 1.0, f64::NEG_INFINITY),
        ] {
            let got = classify_2x2_inertia(d11, d21, d22);
            assert!(
                // Issue #262: an overflow inside the elimination, not bad
                // input, so `NumericalOverflow` (was `InvalidInput`).
                matches!(got, Err(FeralError::NumericalOverflow(_))),
                "non-finite block ({d11}, {d21}, {d22}) must error, got {got:?}"
            );
            // Belt-and-suspenders: it must never come back as any inertia,
            // least of all the certified double-zero.
            assert_ne!(
                got.ok(),
                Some(Inertia::new(0, 0, 2)),
                "non-finite block laundered into certified (0,0,2)"
            );
        }
        // The finite path is unchanged: a genuine double-zero still classifies.
        assert_eq!(
            classify_2x2_inertia(0.0, 0.0, 0.0).unwrap(),
            Inertia::new(0, 0, 2)
        );
    }

    #[test]
    fn count_2x2_inertia_nonsingular_branch_no_spurious_zero() {
        // The non-singular (`else`) branch of `count_2x2_inertia` must
        // not fabricate a `zero` for a genuinely non-singular block.
        // [[1e-30, 0], [0, 1e30]]: det = 1.0, far above the
        // near-singular bands ⇒ takes the `else` branch ⇒ must report
        // (2, 0, 0). The pre-fix code reported (1, 0, 1).
        let params = BunchKaufmanParams::default();
        let det = 1e-30 * 1e30 - 0.0; // = 1.0, the value the caller passes
        let mut pos = 0;
        let mut neg = 0;
        let mut zero = 0;
        let mut needs_refinement = false;
        let mut n_tiny = 0usize;
        count_2x2_inertia(
            det,
            1e-30,
            0.0,
            1e30,
            &params,
            &mut pos,
            &mut neg,
            &mut zero,
            &mut needs_refinement,
            &mut n_tiny,
        )
        .expect("non-singular 2×2 must classify without error");
        assert_eq!((pos, neg, zero), (2, 0, 0), "spurious zero in else branch");
    }
}

#[cfg(test)]
mod static_pivot_tests {
    //! Issue #38: MA57-style static-pivot perturbation tests.
    //!
    //! The dense `factor` entry point applies its own iterative
    //! infinity-norm equilibration (`equilibrate_scaling`), which
    //! makes pivot magnitudes hard to control directly. To exercise
    //! the BK pivot kernel at known scale we use unequilibrated
    //! single-supernode inputs and disable equilibration by setting
    //! all rows to unit-row-max already (so `d_eq` ≈ 1 within
    //! convergence tolerance), plus a tight tolerance match on the
    //! reflected pivot floor.
    use super::*;

    /// `perturb_2x2_to_floor` helper: smaller eigenvalue is below
    /// floor — returns Some, larger eigenvalue is barely changed.
    #[test]
    fn perturb_2x2_helper_pushes_small_eigenvalue() {
        // [[1, 0], [0, -1e-10]] — eigenvalues 1 and -1e-10.
        let (a00, a10, a11) = (1.0, 0.0, -1e-10);
        let floor = 1e-6;
        let (new_a00, new_a11) = perturb_2x2_to_floor(a00, a10, a11, floor).expect("must perturb");
        // λ_small (-1e-10) gets pushed to -floor = -1e-6.
        let (l1, l2) = sym2_eigenvalues(new_a00, a10, new_a11);
        let lmin = if l1.abs() < l2.abs() { l1 } else { l2 };
        assert!(
            (lmin.abs() - floor).abs() < 1e-12,
            "smaller |eig| should equal floor; got {lmin:e}"
        );
        assert!(lmin < 0.0, "sign of λ_min must stay negative; got {lmin:e}");
    }

    /// Helper preserves sign of small positive eigenvalue too.
    #[test]
    fn perturb_2x2_helper_preserves_positive_sign() {
        let (a00, a10, a11) = (-1.0, 0.0, 1e-10);
        let floor = 1e-6;
        let (new_a00, new_a11) = perturb_2x2_to_floor(a00, a10, a11, floor).expect("must perturb");
        let (l1, l2) = sym2_eigenvalues(new_a00, a10, new_a11);
        let lmin = if l1.abs() < l2.abs() { l1 } else { l2 };
        assert!(lmin > 0.0, "sign of λ_min must stay positive; got {lmin:e}");
        assert!((lmin - floor).abs() < 1e-12);
    }

    /// `perturb_2x2_to_floor` no-op when both eigenvalues already
    /// exceed the floor.
    #[test]
    fn perturb_2x2_helper_no_op_above_floor() {
        let (a00, a10, a11) = (2.0, 0.0, -1.0);
        assert!(perturb_2x2_to_floor(a00, a10, a11, 0.1).is_none());
    }

    /// `perturb_2x2_to_floor` disabled when floor = 0.0.
    #[test]
    fn perturb_2x2_helper_disabled_when_floor_zero() {
        let (a00, a10, a11) = (1e-20, 0.0, 1e-20);
        assert!(perturb_2x2_to_floor(a00, a10, a11, 0.0).is_none());
    }

    /// Helper handles the "true zero" case: pushes to +floor along
    /// the sign of the other eigenvalue.
    #[test]
    fn perturb_2x2_helper_handles_zero_small_eigenvalue() {
        // [[1, 0], [0, 0]] — eigenvalues 1, 0.
        let (a00, a10, a11) = (1.0, 0.0, 0.0);
        let floor = 1e-6;
        let (new_a00, new_a11) = perturb_2x2_to_floor(a00, a10, a11, floor).expect("must perturb");
        let (l1, l2) = sym2_eigenvalues(new_a00, a10, new_a11);
        let lmin = if l1.abs() < l2.abs() { l1 } else { l2 };
        // λ_other > 0, so the zero λ_small is pushed positive.
        assert!(lmin > 0.0, "λ_small pushed toward sign(λ_other)");
        assert!((lmin - floor).abs() < 1e-12);
    }

    // NOTE: end-to-end perturbation behavior is verified via the
    // sparse `Solver::factor` integration tests in
    // `tests/issue_38_static_pivot.rs`. The dense `factor` entry
    // point applies iterative `equilibrate_scaling` (Knight-Ruiz),
    // which normalizes diagonals to ±1 on diagonal inputs and makes
    // controlled-magnitude floor tests subtle. The kernel-level
    // perturbation helpers above (`perturb_2x2_to_floor`,
    // `perturb_to_floor`) plus the sparse-solver integration tests
    // cover the full pipeline.

    /// REG-2 (repo-review-2026-06-09-verification.md): a BK-selected 2×2
    /// block whose static-pivot perturbation drives the block to exactly
    /// singular must not produce a NaN/inf factor. `perturb_2x2_to_floor`
    /// adds the same τ to *both* diagonals, so for an indefinite
    /// (opposite-sign) block it shifts the negative eigenvalue *toward*
    /// zero; with the floor tuned so it lands on exactly zero, the legacy
    /// unblocked `do_2x2_pivot` divided by `det == 0`
    /// (`t = 1/(d00·d11 − 1)`) and wrote NaN to D / ±inf to L. A valid
    /// LDLᵀ factor never contains NaN/inf. The frontal/scalar paths
    /// already re-gate the perturbed block via `ssids_det_floor_fail`;
    /// this pins the unblocked `factor()` path to the same guard.
    #[test]
    fn perturb_singular_2x2_does_not_produce_nan_factor() {
        // Leading 2×2 block [[-0.5, 1.0], [1.0, -0.5]] (eigenvalues
        // 0.5, −1.5), plus A[2,0] = 0.25, A[2,2] = 1.0. Every row's
        // ∞-norm is 1.0, so Knight-Ruiz equilibration is ≈ identity
        // (dyadic values) and the BK kernel sees the block as written.
        let a = crate::dense::matrix::SymmetricMatrix::from_lower_triangle(
            3,
            &[
                (0, 0, -0.5),
                (1, 0, 1.0),
                (1, 1, -0.5),
                (2, 0, 0.25),
                (2, 2, 1.0),
            ],
        );
        let params = BunchKaufmanParams {
            on_zero_pivot: ZeroPivotAction::ForceAccept,
            // floor 2.0 sends the small eigenvalue 0.5 → +2.0 (τ = 1.5),
            // which drives the −1.5 eigenvalue to exactly 0.0.
            static_pivot_floor: 2.0,
            ..Default::default()
        };
        let (factors, inertia) = factor(&a, &params).expect("factor must not error");
        assert!(
            factors.d_diag.iter().all(|x| x.is_finite()),
            "D has non-finite entries: {:?}",
            factors.d_diag
        );
        assert!(
            factors.l.iter().all(|x| x.is_finite()),
            "L has non-finite entries"
        );
        assert_eq!(
            inertia.positive + inertia.negative + inertia.zero,
            3,
            "inertia must account for all 3 pivots"
        );
    }
}

#[cfg(test)]
mod row_offdiag_tests {
    use super::*;

    /// D8 (repo-review-2026-06-09.md): the doc comment on
    /// `symmetric_row_offdiag_max` claimed it *excludes* position (r, k),
    /// but the loop `for j in k..r` includes it — and that inclusion is
    /// load-bearing: it matches LAPACK dsytf2's ROWMAX, which includes
    /// A(IMAX, K). A "fix" toward the (wrong) comment — narrowing the loop
    /// to `(k + 1)..r` — would drop A(r, k) from the pivot-selection max
    /// and corrupt Bunch-Kaufman pivot choice. This test pins the true
    /// behavior so the comment can never again tempt that regression.
    ///
    /// Construction: column-major 4×4, the ONLY nonzero off-diagonal in
    /// row r = 2's search window (k = 0) sits exactly at (r, k) = (2, 0),
    /// stored at `a[k * n + r] = a[2]`. The returned max must therefore
    /// equal that value; if (r, k) were excluded the window would be empty
    /// and the result 0.0. Oracle: LAPACK dsytf2 ROWMAX semantics — A(r, k)
    /// is part of the row-r off-diagonal max.
    /// Issue #224 Step 1: `scalar_pivot_step` now takes `gamma_r` from
    /// `rook::sym_row_argmax` (to seed the rook walk) instead of
    /// `symmetric_row_offdiag_max`. The two scan the same entries in a
    /// different order; the max of a set is order-independent, so the
    /// values must agree bit-for-bit — including exact ties, signed zeros,
    /// an inf and a NaN (skipped by `>` in either order). Also pins that row
    /// `k`'s `sym_row_argmax` equals BK's `gamma0` scan (value and argmax)
    /// whenever `gamma0 > 0`, which is what the `(k, gamma0, r)` hint
    /// relies on.
    #[test]
    fn rook_row_argmax_matches_bk_row_scans() {
        let mut x: u64 = 0x0224_0224_0224_0001;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..300 {
            let n = 2 + (next() * 70.0) as usize;
            let mut a = vec![0.0f64; n * n];
            for j in 0..n {
                for i in j..n {
                    let t = next();
                    a[j * n + i] = if t < 0.3 {
                        0.0
                    } else if t < 0.35 {
                        -0.0
                    } else if t < 0.6 {
                        if next() < 0.5 {
                            -3.0
                        } else {
                            3.0
                        }
                    } else {
                        (next() - 0.5) * 8.0
                    };
                }
            }
            if case % 7 == 0 {
                a[n * n - 1 - n] = f64::INFINITY;
            }
            if case % 11 == 0 {
                a[n / 2] = f64::NAN;
            }
            let ncol = 1 + (next() * n as f64) as usize % n;
            for k in 0..n.min(ncol) {
                for r in (k + 1)..n {
                    let old = symmetric_row_offdiag_max(&a, n, k, r);
                    let (new, _) = sym_row_argmax(&a, n, k, r);
                    assert_eq!(old.to_bits(), new.to_bits(), "case {case} k {k} r {r}");
                }
                // BK's gamma0 scan, as written in `scalar_pivot_step`.
                let (mut g0, mut r0) = (0.0f64, k + 1);
                for i in (k + 1)..ncol {
                    let v = a[k * n + i].abs();
                    if v > g0 {
                        g0 = v;
                        r0 = i;
                    }
                }
                for i in ncol.max(k + 1)..n {
                    let v = a[k * n + i].abs();
                    if v > g0 {
                        g0 = v;
                        r0 = i;
                    }
                }
                if g0 > 0.0 {
                    let (gk, rk) = sym_row_argmax(&a, n, k, k);
                    assert_eq!((g0.to_bits(), r0), (gk.to_bits(), rk), "case {case} k {k}");
                }
            }
        }
    }

    #[test]
    fn row_offdiag_max_includes_position_r_k() {
        let n = 4;
        let mut a = vec![0.0f64; n * n];
        // entry (r = 2, k = 0): column-major a[k * n + r] = a[0 * 4 + 2] = a[2].
        a[2] = 7.0;
        let got = symmetric_row_offdiag_max(&a, n, 0, 2);
        assert_eq!(
            got, 7.0,
            "A(r, k) must be included in the row-r off-diagonal max (LAPACK ROWMAX)"
        );
    }
}

#[cfg(test)]
mod maxfromm_capture_tests {
    use super::*;

    /// Issue #123: `capture_maxfromm_col` returns `Some(0.0)` for an all-zero
    /// trailing column (the exact-cancellation case). This is the value the
    /// short-circuit consumer must treat as a cache MISS — pinning it here so
    /// a refactor of the capture side can't silently change the precondition
    /// the fix relies on. A nonzero column returns its off-diagonal max, and
    /// the last-column case returns `None`.
    #[test]
    fn capture_maxfromm_col_zero_column_is_some_zero() {
        let n = 4;
        // Column 1's trailing rows (2, 3) are exactly zero → Some(0.0).
        let mut a = vec![0.0f64; n * n];
        // Column-major (row i, col j) lives at `j * n + i`.
        // Leave column 1's tail (rows 2, 3) zero; put noise elsewhere to prove
        // it is ignored: column 1's diagonal (n + 1) and column 0 row 3 (3).
        a[n + 1] = 5.0; // col 1 diagonal — not scanned (scan starts at col+1)
        a[3] = 9.0; // col 0 row 3 — a different column, not scanned
        assert_eq!(capture_maxfromm_col(&a, n, 1), Some(0.0));

        // Nonzero tail → its off-diagonal max. Column 1 rows 2 and 3.
        let mut b = vec![0.0f64; n * n];
        b[n + 2] = 3.0;
        b[n + 3] = -7.0;
        assert_eq!(capture_maxfromm_col(&b, n, 1), Some(7.0));

        // Last column (no rows below) → None, never Some(0.0).
        assert_eq!(capture_maxfromm_col(&a, n, n - 1), None);
    }
}

#[cfg(test)]
mod zero_pivot_n_tiny_tests {
    use super::*;

    /// D9 (repo-review-2026-06-09.md): `n_tiny` (the MUMPS INFO(25) =
    /// NBTINYW analogue) is documented and implemented as "incremented at
    /// each `perturb_to_floor` call site" — its three sibling zero-pivot
    /// implementations (`do_1x1_pivot`'s static-floor path,
    /// `try_reject_1x1_frontal`, `count_1x1_inertia`) all bump it on both
    /// the static-floor and the `PerturbToEps` perturbation. But
    /// `do_1x1_pivot`'s `ZeroPivotAction::PerturbToEps` arm called
    /// `perturb_to_floor` without incrementing `n_tiny`, undercounting
    /// perturbed pivots on that path.
    ///
    /// Reproduction: drive `do_1x1_pivot` directly with an exactly-zero
    /// pivot (`|d| = 0 <= zero_tol`), `static_pivot_floor` disabled, and
    /// `on_zero_pivot = PerturbToEps`. That routes through the truly-zero
    /// match into the `PerturbToEps` arm, which perturbs the pivot to
    /// `+abs_floor` and must therefore count one tiny pivot. Oracle: the
    /// documented n_tiny contract plus the three sibling implementations
    /// (MUMPS NBTINYW semantics) — every `perturb_to_floor` is one tiny
    /// pivot.
    #[test]
    fn do_1x1_pivot_perturb_to_eps_counts_n_tiny() {
        let n = 2;
        // Column-major 2×2: A(0,0)=0 (the zero pivot), A(1,0)=0, A(1,1)=1.
        let mut a = vec![0.0f64, 0.0f64, 0.0f64, 1.0f64];
        let params = BunchKaufmanParams {
            on_zero_pivot: ZeroPivotAction::PerturbToEps { abs_floor: 1e-10 },
            ..Default::default()
        };
        let (mut pos, mut neg, mut zero, mut n_tiny) = (0usize, 0usize, 0usize, 0usize);
        let mut n_threshold_fail_accepts = 0usize;
        let mut needs_refinement = false;
        let col_max = 0.0; // max |A[i,0]| for i>0 — the (1,0) entry is 0.
        let res = do_1x1_pivot(
            &mut a,
            n,
            0,
            col_max,
            &params,
            &mut pos,
            &mut neg,
            &mut zero,
            &mut needs_refinement,
            &mut n_tiny,
            &mut n_threshold_fail_accepts,
        );
        assert!(res.is_ok(), "PerturbToEps path must accept, not error");
        assert_eq!(
            n_tiny, 1,
            "PerturbToEps perturbs the pivot via perturb_to_floor — it must count as one tiny pivot (MUMPS NBTINYW)"
        );
        assert!(needs_refinement, "a perturbed pivot must flag refinement");
        // Perturbed to +abs_floor → counted as a positive eigenvalue.
        assert_eq!((pos, neg, zero), (1, 0, 0));
    }
}

#[cfg(test)]
mod ncol_zero_contrib_tests {
    use super::*;

    /// D10 (repo-review-2026-06-09.md): a front with `ncol == 0` eliminates
    /// nothing — the whole matrix is the contribution block. The early
    /// returns cloned `matrix.data` wholesale, carrying the strict
    /// upper-triangle bytes, which `SymmetricMatrix::from_pooled_buf`
    /// explicitly leaves uninitialized/stale ("callers must not depend on
    /// the strict upper triangle being zero"). The normal extraction path
    /// zero-fills the upper triangle, so full-buffer bit-compares (the
    /// block32 harness) saw nondeterministic data on the `ncol == 0` path.
    ///
    /// Reproduction: build the front matrix from a pooled buffer poisoned
    /// with a sentinel everywhere; `from_pooled_buf` zeros only the lower
    /// triangle, leaving the sentinel in the strict upper triangle (the
    /// exact stale-pooled-buffer scenario). Factor with `ncol == 0` and
    /// assert the returned contrib's strict upper triangle is exactly zero.
    /// Oracle: the normal extraction convention — a contrib block's strict
    /// upper triangle is always zero-normalized (factor.rs contrib extract).
    #[test]
    fn ncol_zero_contrib_has_zeroed_upper_triangle() {
        let n = 3;
        // Pooled buffer pre-poisoned with a sentinel; from_pooled_buf zeros
        // only the lower triangle, leaving the sentinel in the strict upper.
        let buf = vec![99.0f64; n * n];
        let matrix = crate::dense::matrix::SymmetricMatrix::from_pooled_buf(n, buf);
        let params = BunchKaufmanParams::default();
        let f = factor_frontal_with_profile(&matrix, 0, false, &params, None)
            .expect("ncol==0 front must succeed");
        assert_eq!(f.contrib_dim, n);
        assert_eq!(f.contrib.len(), n * n);
        // Strict upper triangle (ci < cj) must be exactly zero-normalized.
        for cj in 0..n {
            for ci in 0..cj {
                assert_eq!(
                    f.contrib[cj * n + ci],
                    0.0,
                    "contrib strict upper triangle ({ci},{cj}) must be zero, not stale pooled-buffer data"
                );
            }
        }
    }
}

#[cfg(test)]
mod packed_schur_tests {
    use super::*;

    /// Scalar reference for the mixed 1×1 / 2×2 / zero-d trailing update,
    /// walking the pivot stream in `q` order with the exact per-element
    /// rounding the kernels must reproduce:
    /// - 1×1 (`subdiag[k+q]==0`, `d_q!=0`): `acc -= (L[j,q]·d_q)·L[i,q]`,
    ///   as `mul→sub` (nofma) or a single `mul_add` (fma);
    /// - 2×2 (`subdiag[k+q]!=0`): `acc -= dl0·L[i,q] + dl1·L[i,q+1]` as
    ///   add-then-sub (nofma) or two chained FMAs (fma).
    ///
    /// This mirrors `axpy_minus_unroll4*` / `axpy2_minus_unroll4*` exactly,
    /// so the packed kernel must be **byte-identical** for both `fma`
    /// modes.
    #[allow(clippy::too_many_arguments)]
    fn scalar_ref(
        head: &[f64],
        block: &mut [f64],
        col_start: usize,
        nrow: usize,
        k: usize,
        n_elim: usize,
        d_panel: &[f64],
        subdiag: &[f64],
        fma: bool,
    ) {
        let ncol = block.len() / nrow;
        for lc in 0..ncol {
            let j = col_start + lc;
            for i in j..nrow {
                let mut acc = block[lc * nrow + i];
                let mut q = 0usize;
                while q < n_elim {
                    if q + 1 < n_elim && subdiag[k + q] != 0.0 {
                        let d11 = d_panel[q];
                        let d22 = d_panel[q + 1];
                        let d21 = subdiag[k + q];
                        let b0 = (k + q) * nrow;
                        let b1 = (k + q + 1) * nrow;
                        let dl0 = d11 * head[b0 + j] + d21 * head[b1 + j];
                        let dl1 = d21 * head[b0 + j] + d22 * head[b1 + j];
                        if fma {
                            acc = (-dl1).mul_add(head[b1 + i], (-dl0).mul_add(head[b0 + i], acc));
                        } else {
                            acc -= dl0 * head[b0 + i] + dl1 * head[b1 + i];
                        }
                        q += 2;
                    } else {
                        if d_panel[q] != 0.0 {
                            let base = (k + q) * nrow;
                            let alpha = head[base + j] * d_panel[q];
                            if fma {
                                acc = (-alpha).mul_add(head[base + i], acc);
                            } else {
                                acc -= alpha * head[base + i];
                            }
                        }
                        q += 1;
                    }
                }
                block[lc * nrow + i] = acc;
            }
        }
    }

    /// `apply_schur_panel_range_packed` is byte-identical to the scalar
    /// reference across a size sweep — for both `fma` modes and for pivot
    /// streams mixing 1×1, 2×2, and zero-d pivots — including
    /// non-multiple-of-MR/NR row/col counts and `col_start > k+n_elim`
    /// chunk offsets.
    #[test]
    fn packed_matches_scalar_reference_bit_for_bit() {
        // Deterministic pseudo-random front data.
        let mut s = 0x51ED_270B_5A11_CE17u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        // Pool carried dirty across every case/shape below, so pooled
        // reuse exercises stale lengths and stale contents — the
        // re-zero path must make it byte-identical to fresh buffers.
        let mut pool = PackPool::default();
        // (nrow, k, n_elim, col_start, subdiag-pattern). Patterns:
        //   "1x1"  — all 1×1
        //   "2x2"  — 2×2 pairs at q = 2 and q = 5 (where they fit)
        //   "zero" — a zero-d 1×1 at q = 1
        for &(nrow, k, n_elim, col_start, pat) in &[
            (40usize, 0usize, 8usize, 8usize, "1x1"),
            (37, 0, 5, 5, "1x1"),
            (64, 0, 16, 16, "2x2"),
            (100, 0, 12, 30, "2x2"), // chunk offset > k+n_elim, with 2×2
            (23, 0, 8, 3, "2x2"),
            (40, 0, 8, 8, "zero"),
            (50, 0, 10, 10, "2x2"),
            (9, 0, 2, 2, "1x1"),
        ] {
            let head: Vec<f64> = (0..nrow * (k + n_elim)).map(|_| next()).collect();
            let mut d_panel: Vec<f64> = (0..n_elim).map(|_| 0.5 + next().abs()).collect();
            let mut subdiag = vec![0.0f64; k + n_elim];
            match pat {
                "2x2" => {
                    if 2 + 1 < n_elim {
                        subdiag[k + 2] = 0.3 + next().abs();
                    }
                    if 5 + 1 < n_elim {
                        subdiag[k + 5] = -(0.3 + next().abs());
                    }
                }
                "zero" => {
                    d_panel[1] = 0.0;
                }
                _ => {}
            }
            let ncol = nrow - col_start;
            let block0: Vec<f64> = (0..ncol * nrow).map(|_| next()).collect();

            for fma in [false, true] {
                let mut b_ref = block0.clone();
                scalar_ref(
                    &head, &mut b_ref, col_start, nrow, k, n_elim, &d_panel, &subdiag, fma,
                );
                // Both the explicit-SIMD pulp tile kernel (use_simd =
                // true, the default) and the scalar reference tile loop
                // (the `FERAL_PACKED_SIMD=0` fallback) must match the
                // scalar per-column reference bit-for-bit.
                for use_simd in [true, false] {
                    for use_pool in [false, true] {
                        let mut b_packed = block0.clone();
                        apply_schur_panel_range_packed_impl(
                            &head,
                            &mut b_packed,
                            col_start,
                            nrow,
                            k,
                            n_elim,
                            &d_panel,
                            &subdiag,
                            fma,
                            use_simd,
                            if use_pool { Some(&mut pool) } else { None },
                        );
                        for lc in 0..ncol {
                            let j = col_start + lc;
                            for i in j..nrow {
                                assert_eq!(
                                    b_packed[lc * nrow + i].to_bits(),
                                    b_ref[lc * nrow + i].to_bits(),
                                    "packed != scalar (fma={fma}, simd={use_simd}, pool={use_pool}, pat={pat}) at (i={i},j={j}) nrow={nrow} n_elim={n_elim}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod issue_213_perturb_band_tests {
    use super::*;
    use crate::dense::matrix::SymmetricMatrix;

    /// 3×3 front, one fully-summed column, lower triangle column-major:
    ///
    /// ```text
    ///   [ d    .    .  ]
    ///   [ 1.0  2.0  .  ]
    ///   [ 0.5  0.0  3.0]
    /// ```
    fn front(d: f64) -> SymmetricMatrix {
        let n = 3;
        let mut data = vec![0.0f64; n * n];
        data[0] = d;
        data[1] = 1.0;
        data[2] = 0.5;
        data[n + 1] = 2.0;
        data[2 * n + 2] = 3.0;
        SymmetricMatrix { n, data }
    }

    fn cb_params(on_zero_pivot: ZeroPivotAction) -> BunchKaufmanParams {
        BunchKaufmanParams {
            on_zero_pivot,
            pivot_threshold: 1e-8,
            ..Default::default()
        }
    }

    /// Issue #213: in a non-delaying front (`may_delay = false`, the
    /// cascade-break configuration) under `PerturbToEps { 1e-10 }`, a
    /// pivot `d = ±3e-16` fails the threshold test (`3e-16 <= 1e-8 · 1`)
    /// but sits above `zero_tol = EPS ≈ 2.2e-16`. It used to bypass the
    /// perturbation and be accepted as case (b): `L = (1/d, 0.5/d) ≈
    /// 3.3e15`, `n_tiny = 0`. It must now be floored to `±1e-10`.
    ///
    /// Oracle (hand calculation): `d' = ±1e-10`, `L21 = (1, 0.5) / d' =
    /// ±(1e10, 5e9)`, Schur complement `A22 − a21 a21ᵀ / d'` =
    /// `[[2 ∓ 1e10, ∓5e9], [∓5e9, 3 ∓ 2.5e9]]`.
    #[test]
    fn sub_floor_pivot_above_zero_tol_is_perturbed() {
        for &(d, sign) in &[(3e-16f64, 1.0f64), (-3e-16f64, -1.0f64)] {
            let params = cb_params(ZeroPivotAction::PerturbToEps { abs_floor: 1e-10 });
            assert!(
                d.abs() > params.zero_tol,
                "test pivot must sit above zero_tol"
            );
            for (name, ff) in [
                ("scalar", factor_frontal(&front(d), 1, false, &params)),
                (
                    "blocked",
                    factor_frontal_blocked(&front(d), 1, false, &params),
                ),
            ] {
                let ff = ff.unwrap_or_else(|e| panic!("{name}: {e:?}"));
                assert_eq!(ff.nelim, 1, "{name}");
                assert_eq!(ff.n_tiny, 1, "{name}: perturbed pivot must count as tiny");
                assert!(ff.needs_refinement, "{name}");
                assert_eq!(ff.d_diag[0], sign * 1e-10, "{name}: pivot floored");
                if sign > 0.0 {
                    assert_eq!((ff.inertia.positive, ff.inertia.negative), (1, 0), "{name}");
                } else {
                    assert_eq!((ff.inertia.positive, ff.inertia.negative), (0, 1), "{name}");
                }
                assert_eq!(ff.inertia.zero, 0, "{name}");
                let l = &ff.l;
                let rel = |x: f64, y: f64| ((x - y) / y).abs();
                assert!(rel(l[1], sign * 1e10) < 1e-14, "{name}: L10 = {}", l[1]);
                assert!(rel(l[2], sign * 5e9) < 1e-14, "{name}: L20 = {}", l[2]);
                let c = &ff.contrib;
                let cd = ff.contrib_dim;
                assert_eq!(cd, 2, "{name}");
                assert!(
                    rel(c[0], 2.0 - sign * 1e10) < 1e-14,
                    "{name}: S00 = {}",
                    c[0]
                );
                assert!(rel(c[1], -sign * 5e9) < 1e-14, "{name}: S10 = {}", c[1]);
                assert!(
                    rel(c[cd + 1], 3.0 - sign * 2.5e9) < 1e-14,
                    "{name}: S11 = {}",
                    c[cd + 1]
                );
            }
        }
    }

    /// Pivots at or above the floor keep the old case-(b) treatment: a
    /// threshold-failing `d = 1e-9 > 1e-10` is accepted unperturbed with
    /// `n_tiny = 0`. Guards against widening the perturbation band past
    /// the documented `|d| < abs_floor`.
    #[test]
    fn pivot_above_floor_is_not_perturbed() {
        let params = cb_params(ZeroPivotAction::PerturbToEps { abs_floor: 1e-10 });
        for (name, ff) in [
            ("scalar", factor_frontal(&front(1e-9), 1, false, &params)),
            (
                "blocked",
                factor_frontal_blocked(&front(1e-9), 1, false, &params),
            ),
        ] {
            let ff = ff.unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(ff.n_tiny, 0, "{name}");
            assert_eq!(ff.d_diag[0], 1e-9, "{name}");
            assert_eq!(ff.inertia.positive, 1, "{name}");
            // 1e-9 <= u · col_max = 1e-8 fails the threshold and is kept
            // as is: the L column (1e9, 5e8) escapes 1/u = 1e8.
            assert_eq!(ff.n_threshold_fail_accepts, 1, "{name}");
        }
    }

    /// `n_threshold_fail_accepts` counts only live, unchanged accepts of
    /// threshold-failing pivots. A floored pivot goes to `n_tiny`
    /// instead, a passing pivot is in neither, and a delayed pivot is in
    /// neither (it was not accepted).
    #[test]
    fn threshold_fail_accepts_counts_only_unchanged_accepts() {
        let perturb = cb_params(ZeroPivotAction::PerturbToEps { abs_floor: 1e-10 });
        let force = cb_params(ZeroPivotAction::ForceAccept);
        // (d, params, may_delay, expected n_threshold_fail_accepts, expected n_tiny)
        let cases = [
            (3e-16, &perturb, false, 0, 1), // floored
            (1e-9, &perturb, false, 1, 0),  // above floor, kept
            (3e-16, &force, false, 1, 0),   // case (b) under ForceAccept
            (0.5, &force, false, 0, 0),     // passes 1e-8 · 1
            (1e-9, &force, true, 0, 0),     // delayed, not accepted
        ];
        for (d, params, may_delay, want_tfa, want_tiny) in cases {
            for (name, ff) in [
                ("scalar", factor_frontal(&front(d), 1, may_delay, params)),
                (
                    "blocked",
                    factor_frontal_blocked(&front(d), 1, may_delay, params),
                ),
            ] {
                let ff = ff.unwrap_or_else(|e| panic!("{name} d={d}: {e:?}"));
                assert_eq!(
                    (ff.n_threshold_fail_accepts, ff.n_tiny),
                    (want_tfa, want_tiny),
                    "{name} d={d} may_delay={may_delay}"
                );
            }
        }
    }

    /// `ForceAccept` (the root / non-cascade-break policy) is unchanged:
    /// a threshold-failing `d = 3e-16 > zero_tol` is accepted by sign
    /// with its value intact and no perturbation counted.
    #[test]
    fn force_accept_band_unchanged() {
        let params = cb_params(ZeroPivotAction::ForceAccept);
        let ff =
            factor_frontal(&front(3e-16), 1, false, &params).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(ff.n_tiny, 0);
        assert_eq!(ff.d_diag[0], 3e-16);
        assert_eq!(ff.inertia.positive, 1);
        assert_eq!(ff.n_threshold_fail_accepts, 1);
    }
}

#[cfg(test)]
mod contrib_layout_tests {
    use super::*;
    use crate::dense::matrix::SymmetricMatrix;

    /// Deterministic dense front: an indefinite lower triangle (so the
    /// BK kernel pivots, and with `may_delay` delays some columns) or,
    /// with `dominant`, a positive diagonally dominant one the SQD
    /// kernel accepts.
    fn front(n: usize, dominant: bool) -> SymmetricMatrix {
        let mut data = vec![0.0f64; n * n];
        for j in 0..n {
            for i in j..n {
                let k = (i * n + j) as u64;
                let h = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 11) as f64 / (1u64 << 53) as f64
                    - 0.5;
                data[j * n + i] = if i != j {
                    h
                } else if dominant {
                    n as f64
                } else {
                    1e-3 * h
                };
            }
        }
        SymmetricMatrix { n, data }
    }

    /// The packed block holds the square block's lower triangle bit for
    /// bit, the square block's strict upper triangle is zero, and the
    /// layout changes nothing else the kernel returns.
    fn assert_layouts_agree(square: &FrontalFactors, packed: &FrontalFactors) {
        let c = square.contrib_dim;
        assert_eq!(packed.contrib_dim, c);
        assert_eq!(square.contrib.len(), c * c);
        assert_eq!(packed.contrib.len(), c * (c + 1) / 2);
        let mut at = 0;
        for j in 0..c {
            for i in 0..j {
                assert_eq!(square.contrib[j * c + i].to_bits(), 0);
            }
            for i in j..c {
                assert_eq!(
                    packed.contrib[at].to_bits(),
                    square.contrib[j * c + i].to_bits()
                );
                at += 1;
            }
        }
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&packed.l), bits(&square.l));
        assert_eq!(bits(&packed.d_diag), bits(&square.d_diag));
        assert_eq!(bits(&packed.d_subdiag), bits(&square.d_subdiag));
        assert_eq!(packed.perm, square.perm);
        assert_eq!(packed.n_delayed, square.n_delayed);
        assert_eq!(packed.inertia, square.inertia);
    }

    #[test]
    fn packed_contribution_is_the_square_lower_triangle() {
        // Without delays the kernel must accept the small pivots.
        let params = BunchKaufmanParams {
            on_zero_pivot: ZeroPivotAction::ForceAccept,
            ..BunchKaufmanParams::default()
        };
        let mut delayed = 0;
        for (n, ncol) in [(1, 0), (5, 0), (6, 2), (40, 3), (90, 70), (300, 260)] {
            for may_delay in [false, true] {
                let run = |layout| {
                    let mut m = front(n, false);
                    factor_frontal_blocked_with_layout(
                        &mut m,
                        ncol,
                        may_delay,
                        &params,
                        &mut FactorScratch::new(),
                        layout,
                    )
                    .unwrap()
                };
                let square = run(ContribLayout::Square);
                delayed += square.n_delayed;
                assert_layouts_agree(&square, &run(ContribLayout::PackedLower));
            }
            let run = |layout| {
                let mut m = front(n, true);
                factor_frontal_diagonal_with_layout(
                    &mut m,
                    ncol,
                    &params,
                    &mut FactorScratch::new(),
                    layout,
                )
                .unwrap()
            };
            assert_layouts_agree(
                &run(ContribLayout::Square),
                &run(ContribLayout::PackedLower),
            );
        }
        assert!(delayed > 0, "the corpus must exercise delayed columns");
    }
}

#[cfg(test)]
mod issue_134f_pivot_order_tests {
    use super::*;
    use crate::dense::matrix::SymmetricMatrix;

    /// Issue #134 item F: when both 1×1 tests pass, feral takes the
    /// swap-in 1×1 (`|a_rr| >= α·γ_r`) before LAPACK's no-swap extension
    /// (`|a_kk|·γ_r >= α·γ_0²`); `dsytf2` and Bunch & Kaufman (1977) test
    /// them in the other order. Both are bounded-growth 1×1 pivots and the
    /// inertia is the same either way (Sylvester); only L/perm differ.
    /// This pins feral's order (see `dev/decisions.md`, 2026-11-19).
    ///
    /// Matrix (lower triangle, column-major), α = (1 + √17)/8 ≈ 0.6404:
    ///
    /// ```text
    ///   [ 0.5  .    .  ]
    ///   [ 1.0  1.5  .  ]
    ///   [ 0.0  2.0  3.0]
    /// ```
    ///
    /// Hand oracle. Step 1 (k = 0): γ_0 = 1 at r = 1; 0.5 < α·1, so no
    /// plain 1×1. γ_r = max(1, 2) = 2. Swap test 1.5 >= α·2 ≈ 1.281 holds,
    /// and so does the LAPACK test 0.5·2 = 1 >= α·1 ≈ 0.640. feral swaps:
    /// pivot d = 1.5 on original index 1, L = (1, 2)/1.5 = (2/3, 4/3) on
    /// original (0, 2). LAPACK would pivot on 0.5 at index 0.
    /// Step 2: Schur complement on original {0, 2} is
    /// [[0.5 − 1/1.5, −2/1.5], [·, 3 − 4/1.5]] = [[−1/6, −4/3], [·, 1/3]].
    /// γ_0 = 4/3, 1/6 < α·4/3; γ_r = 4/3; 1/3 < α·4/3; (1/6)(4/3) = 2/9 <
    /// α·16/9: 2×2 pivot, det = −1/18 − 16/9 < 0 → one +, one −.
    /// Inertia (2, 1, 0), perm [1, 0, 2].
    #[test]
    fn swap_1x1_is_preferred_over_lapack_extension() {
        let n = 3;
        let mut data = vec![0.0f64; n * n];
        data[0] = 0.5;
        data[1] = 1.0;
        data[n + 1] = 1.5;
        data[n + 2] = 2.0;
        data[2 * n + 2] = 3.0;
        let m = SymmetricMatrix { n, data };
        let params = BunchKaufmanParams::default();
        let alpha = params.alpha;
        // Both 1×1 tests hold at step 1 (the case this test is about).
        assert!(0.5 < alpha * 1.0);
        assert!(1.5 >= alpha * 2.0, "swap test");
        assert!(0.5 * 2.0 >= alpha * 1.0 * 1.0, "LAPACK extension test");
        for (name, ff) in [
            ("scalar", factor_frontal(&m, 3, false, &params)),
            ("blocked", factor_frontal_blocked(&m, 3, false, &params)),
        ] {
            let ff = ff.unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(ff.nelim, 3, "{name}");
            assert_eq!(ff.perm, vec![1, 0, 2], "{name}: swap 1×1 first");
            let tol = 1e-14;
            assert!(
                (ff.d_diag[0] - 1.5).abs() < tol,
                "{name}: d0 {}",
                ff.d_diag[0]
            );
            assert_eq!(ff.d_subdiag[0], 0.0, "{name}: step 1 is 1×1");
            assert!(
                (ff.d_diag[1] + 1.0 / 6.0).abs() < tol,
                "{name}: {:?}",
                ff.d_diag
            );
            assert!(
                (ff.d_subdiag[1] + 4.0 / 3.0).abs() < tol,
                "{name}: {:?}",
                ff.d_subdiag
            );
            assert!(
                (ff.d_diag[2] - 1.0 / 3.0).abs() < tol,
                "{name}: {:?}",
                ff.d_diag
            );
            // L column 0 (pivot on original 1): rows hold original 0, 2.
            assert!((ff.l[1] - 2.0 / 3.0).abs() < tol, "{name}: {:?}", ff.l);
            assert!((ff.l[2] - 4.0 / 3.0).abs() < tol, "{name}: {:?}", ff.l);
            assert_eq!(
                (ff.inertia.positive, ff.inertia.negative, ff.inertia.zero),
                (2, 1, 0),
                "{name}"
            );
        }
    }
}

/// Issue #257: the panel-boundary interrupt polls in both dense frontal
/// kernels. Control flow only; the oracle is "stops" vs "the unarmed run".
#[cfg(test)]
mod issue257_interrupt_tests {
    use super::*;
    use crate::dense::matrix::SymmetricMatrix;
    use crate::Interrupt;
    use std::time::{Duration, Instant};

    /// Diagonally dominant, indefinite: Gershgorin gives `n/2` of each sign.
    fn front(n: usize) -> SymmetricMatrix {
        let mut m = SymmetricMatrix::zeros(n);
        for j in 0..n {
            for i in (j + 1)..n {
                m.set(i, j, 0.01 * ((i * 7 + j * 3) % 11) as f64);
            }
            m.set(
                j,
                j,
                if j % 2 == 0 {
                    2.0 * n as f64
                } else {
                    -2.0 * n as f64
                },
            );
        }
        m
    }

    fn armed(interrupt: Interrupt) -> BunchKaufmanParams {
        BunchKaufmanParams {
            interrupt: Some(interrupt),
            ..Default::default()
        }
    }

    fn expired() -> Interrupt {
        Interrupt::at(Instant::now() - Duration::from_secs(1))
    }

    #[test]
    fn unblocked_kernel_stops_within_its_poll_stride() {
        // 40 columns > SCALAR_INTERRUPT_STRIDE, so at least one poll runs.
        let m = front(40);
        match factor_frontal(&m, 40, false, &armed(expired())) {
            Err(FeralError::Interrupted { stage }) => assert_eq!(stage, "numeric_front"),
            other => panic!("expected Interrupted, got {:?}", other.map(|f| f.nelim)),
        }
        // Fewer columns than the stride never polls: no clock read on tiny fronts.
        let small = front(SCALAR_INTERRUPT_STRIDE - 1);
        assert!(factor_frontal(&small, small.n, false, &armed(expired())).is_ok());
    }

    #[test]
    fn blocked_kernel_stops_at_a_panel_boundary() {
        let m = front(200);
        match factor_frontal_blocked(&m, 200, false, &armed(expired())) {
            Err(FeralError::Interrupted { stage }) => assert_eq!(stage, "numeric_front"),
            other => panic!("expected Interrupted, got {:?}", other.map(|f| f.nelim)),
        }
    }

    #[test]
    fn unexpired_interrupt_is_bit_identical_in_both_kernels() {
        let m = front(120);
        let far = armed(Interrupt::after(Duration::from_secs(3600)));
        let plain = BunchKaufmanParams::default();
        for blocked in [false, true] {
            let run = |p: &BunchKaufmanParams| {
                if blocked {
                    factor_frontal_blocked(&m, 120, false, p)
                } else {
                    factor_frontal(&m, 120, false, p)
                }
            };
            let (a, b) = match (run(&plain), run(&far)) {
                (Ok(a), Ok(b)) => (a, b),
                _ => panic!("both runs must succeed (blocked={blocked})"),
            };
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.l), bits(&b.l), "blocked={blocked}");
            assert_eq!(bits(&a.d_diag), bits(&b.d_diag), "blocked={blocked}");
            assert_eq!(a.perm, b.perm);
            assert_eq!(a.inertia, b.inertia);
            assert_eq!((a.inertia.positive, a.inertia.negative), (60, 60));
        }
    }
}

/// Issue #271: `plain_1x1_test` repeats the rules of `try_reject_1x1_frontal`,
/// which is the oracle here.
#[cfg(test)]
mod issue271_plain_pivot_tests {
    use super::*;

    /// Whether `try_reject_1x1_frontal` accepts `d` without changing or
    /// flagging anything.
    fn accepted_as_is(d: f64, below: f64, may_delay: bool, p: &BunchKaufmanParams) -> bool {
        let mut a = [d, below, f64::NAN, 1.0];
        let (mut pos, mut neg, mut zero) = (0, 0, 0);
        let (mut refine, mut tiny, mut fails) = (false, 0, 0);
        let outcome = try_reject_1x1_frontal(
            &mut a,
            2,
            0,
            below,
            may_delay,
            p,
            &mut pos,
            &mut neg,
            &mut zero,
            &mut refine,
            &mut tiny,
            &mut fails,
        );
        matches!(outcome, Ok(PivotOutcome::Accepted))
            && a[0].to_bits() == d.to_bits()
            && (pos, neg) == (usize::from(d > 0.0), usize::from(d < 0.0))
            && (zero, refine, tiny, fails) == (0, false, 0, 0)
    }

    /// Pivots on, just above and just below every limit, for options that make
    /// each of the limits the deciding one.
    #[test]
    fn plain_test_agrees_with_try_reject() {
        let (mut plain, mut not_plain, mut rejected_past_alpha) = (0, 0, 0);
        for pivot_threshold in [0.0, 1e-8, 0.01, 0.9] {
            for null_pivot_tol in [0.0, f64::EPSILON, 1e-10, 1e-3] {
                for static_pivot_floor in [0.0, 1e-12, 1e-3, 2.0] {
                    for on_zero_pivot in [
                        ZeroPivotAction::ForceAccept,
                        ZeroPivotAction::Fail,
                        ZeroPivotAction::PerturbToEps { abs_floor: 1e-9 },
                    ] {
                        let p = BunchKaufmanParams {
                            pivot_threshold,
                            null_pivot_tol,
                            static_pivot_floor,
                            on_zero_pivot,
                            ..Default::default()
                        };
                        let test = plain_1x1_test(&p);
                        for below in [1e-300, 1e-14, 1e-9, 1e-3, 1.0, 1e5] {
                            for limit in [
                                0.0,
                                p.alpha * below,
                                pivot_threshold * below,
                                null_pivot_tol,
                                static_pivot_floor,
                                p.zero_tol,
                                1e-9,
                                2.0 * below,
                            ] {
                                for abs in [limit, limit.next_up(), limit.next_down().max(0.0)] {
                                    for (d, may_delay) in
                                        [(abs, false), (abs, true), (-abs, false), (-abs, true)]
                                    {
                                        let past_alpha = abs >= p.alpha * below;
                                        let as_is = accepted_as_is(d, below, may_delay, &p);
                                        assert_eq!(
                                            test(d, below),
                                            past_alpha && as_is,
                                            "d={d:e} below={below:e} delay={may_delay} {p:?}"
                                        );
                                        plain += usize::from(test(d, below));
                                        not_plain += usize::from(!test(d, below));
                                        rejected_past_alpha += usize::from(past_alpha && !as_is);
                                    }
                                }
                            }
                        }
                        assert!(!test(f64::NAN, 1.0) && !test(1.0, f64::NAN) && !test(1.0, 0.0));
                    }
                }
            }
        }
        let least = plain.min(not_plain).min(rejected_past_alpha);
        assert!(least > 1000, "{plain} {not_plain} {rejected_past_alpha}");
    }
}
