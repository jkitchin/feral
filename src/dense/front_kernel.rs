//! SIMD kernels for a run of plain 1x1 pivots in a front (issue #271).
//!
//! Most fronts eliminate most of their columns with 1x1 pivots that need no
//! swap, rejection or perturbation. [`panel_run`] eliminates such a run in one
//! kernel call and [`trailing_update`] applies it to the rest of the front.
//! Everything else stays in `dense::factor`.
//!
//! **Bit-exactness.** Each entry `(i, j)` of the front receives the pivots in
//! ascending order, each as `mul` then `sub` (or one fused operation with
//! `fma`), exactly as in the scalar kernel. The kernels only change which
//! entries are worked on together, so results do not depend on the lane width.
//!
//! **Strict upper triangle.** The front is stored as a full square with only
//! the lower triangle meaningful. The kernels work on whole vectors that end
//! at the last row, and the ones that reach the diagonal also read and write
//! entries above it. Those entries are never read as data, here or in
//! `dense::factor`, so whatever they hold stays there.

use super::schur_kernel::{dispatch_fma, dispatch_nofma};

/// Rows of a tile. A multiple of every lane count (1, 2, 4, 8).
const MR: usize = 8;
/// Columns of a tile.
const NR: usize = 4;

/// Largest number of pivots a run or an update may span: the bound
/// `dense::factor` asserts for `block_size` (issue #36).
pub(crate) const MAX_PIVOTS: usize = 128;

/// Smallest front the kernels accept (one full tile).
pub(crate) const MIN_ROWS: usize = MR;

/// Fold pivots into `V` consecutive vectors of one column:
/// `acc -= w[q] * src[offsets[q] + at ..]`, in ascending `q`.
#[inline(always)]
fn fold_column<S: pulp::Simd, const FMA: bool, const V: usize>(
    simd: S,
    acc: &mut [S::f64s; V],
    src: &[f64],
    at: usize,
    w: &[f64],
    offsets: &[usize],
) {
    for (&wq, &offset) in w.iter().zip(offsets) {
        let (rows, _) = S::as_simd_f64s(&src[offset + at..][..V * S::F64_LANES]);
        if FMA {
            let neg = simd.splat_f64s(-wq);
            for (x, &l) in acc.iter_mut().zip(rows) {
                *x = simd.mul_add_f64s(neg, l, *x);
            }
        } else {
            let wq = simd.splat_f64s(wq);
            for (x, &l) in acc.iter_mut().zip(rows) {
                *x = simd.sub_f64s(*x, simd.mul_f64s(wq, l));
            }
        }
    }
}

/// Apply the pivots `(w, offsets)` to rows `col..` of a column and return
/// `max |x_i|` over the rows below the diagonal. `dst` is the whole column,
/// at least one vector long; `src` holds the pivot columns.
#[inline(always)]
fn update_column<S: pulp::Simd, const FMA: bool>(
    simd: S,
    dst: &mut [f64],
    col: usize,
    src: &[f64],
    w: &[f64],
    offsets: &[usize],
) -> f64 {
    let lanes = S::F64_LANES;
    let nrow = dst.len();
    let vectors = (nrow - col).div_ceil(lanes);
    // The first vector holds the diagonal. It starts above row 0 in the
    // aligned layout when the column is short of rows; it then starts at row
    // 0 and overlaps the second one, so it is loaded before and stored after
    // the others. Overlapped rows are computed twice, to the same value.
    let first = nrow.saturating_sub(vectors * lanes);
    let body = nrow - (vectors - 1) * lanes;
    let mut top = [S::as_simd_f64s(&dst[first..first + lanes]).0[0]];
    fold_column::<S, FMA, 1>(simd, &mut top, src, first, w, offsets);
    let zero = simd.splat_f64s(0.0);
    let skip = col + 1 - first;
    // `max(x, max)`: on x86 a NaN `x` keeps `max`, as `x > max` does.
    // An empty mask is not asked for: pulp 0.22.2 panics on it with AVX-512.
    let mut max = if skip < lanes {
        let below = simd.mask_between_m64s(skip as u64, lanes as u64).mask();
        simd.max_f64s(simd.select_f64s(below, simd.abs_f64s(top[0]), zero), zero)
    } else {
        zero
    };

    let (cells, _) = S::as_mut_simd_f64s(&mut dst[body..]);
    let mut at = body;
    let (blocks, rest) = cells.as_chunks_mut::<4>();
    for block in blocks {
        fold_column::<S, FMA, 4>(simd, block, src, at, w, offsets);
        for &x in &*block {
            max = simd.max_f64s(simd.abs_f64s(x), max);
        }
        at += 4 * lanes;
    }
    for cell in rest {
        let mut acc = [*cell];
        fold_column::<S, FMA, 1>(simd, &mut acc, src, at, w, offsets);
        *cell = acc[0];
        max = simd.max_f64s(simd.abs_f64s(acc[0]), max);
        at += lanes;
    }
    S::as_mut_simd_f64s(&mut dst[first..first + lanes]).0[0] = top[0];
    simd.reduce_max_f64s(max)
}

/// Outcome of [`panel_run`].
pub(crate) struct Run {
    /// Panel pivots eliminated, counting the ones before the run.
    pub(crate) pivots: usize,
    /// Positive pivots of the run.
    pub(crate) positive: usize,
    /// Negative pivots of the run.
    pub(crate) negative: usize,
}

struct PanelRun<'a, A, const FMA: bool> {
    front: &'a mut [f64],
    nrow: usize,
    first_col: usize,
    done: usize,
    cap: usize,
    d_panel: &'a mut [f64],
    keep_zeros: usize,
    accept: A,
}

impl<A: Fn(f64, f64) -> bool, const FMA: bool> pulp::WithSimd for PanelRun<'_, A, FMA> {
    type Output = Run;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Run {
        let Self {
            front,
            nrow,
            first_col,
            done,
            cap,
            d_panel,
            keep_zeros,
            accept,
        } = self;
        let mut run = Run {
            pivots: done,
            positive: 0,
            negative: 0,
        };
        let mut w = [0.0f64; MAX_PIVOTS];
        let mut offsets = [0usize; MAX_PIVOTS];
        while run.pivots < cap {
            let col = first_col + run.pivots;
            let (src, rest) = front.split_at_mut(col * nrow);
            let mut len = 0;
            for (q, &d) in d_panel[..run.pivots].iter().enumerate() {
                let offset = (first_col + q) * nrow;
                let wq = src[offset + col] * d;
                w[len] = wq;
                offsets[len] = offset;
                len += usize::from(q < keep_zeros || wq != 0.0);
            }
            let dst = &mut rest[..nrow];
            let below = update_column::<S, FMA>(simd, dst, col, src, &w[..len], &offsets[..len]);
            let d = dst[col];
            if !accept(d, below) {
                return run;
            }
            let scale = 1.0 / d;
            let (head, body) = S::as_mut_rsimd_f64s(&mut dst[col + 1..]);
            for x in head {
                *x *= scale;
            }
            let scale = simd.splat_f64s(scale);
            for x in body {
                *x = simd.mul_f64s(*x, scale);
            }
            d_panel[run.pivots] = d;
            if d > 0.0 {
                run.positive += 1;
            } else {
                run.negative += 1;
            }
            run.pivots += 1;
        }
        run
    }
}

/// Eliminate consecutive columns of the panel that starts at `first_col`
/// while `accept(d, max |a_i|)` holds for the updated pivot and the entries
/// below it.
///
/// The panel's first `done` pivots, already eliminated, must be 1x1 with
/// `d_panel` nonzero; their updates are pending on every later column. The run
/// ends after `cap` pivots, or at the first column `accept` turns down. That
/// column (`first_col + pivots`) then carries all earlier pivots, and is
/// neither scaled nor counted. From panel pivot `keep_zeros` on, multipliers
/// that are zero are left out, which only matters for the sign of zeros.
#[allow(clippy::too_many_arguments)]
pub(crate) fn panel_run<A: Fn(f64, f64) -> bool>(
    front: &mut [f64],
    nrow: usize,
    first_col: usize,
    done: usize,
    cap: usize,
    d_panel: &mut [f64],
    keep_zeros: usize,
    fma: bool,
    accept: A,
) -> Run {
    assert!(nrow >= MIN_ROWS && first_col + cap <= nrow && cap <= MAX_PIVOTS);
    if fma {
        dispatch_fma(PanelRun::<A, true> {
            front,
            nrow,
            first_col,
            done,
            cap,
            d_panel,
            keep_zeros,
            accept,
        })
    } else {
        dispatch_nofma(PanelRun::<A, false> {
            front,
            nrow,
            first_col,
            done,
            cap,
            d_panel,
            keep_zeros,
            accept,
        })
    }
}

/// `MR` rows of the pivot columns: pivot `q` at `rows[q * stride..]`.
#[derive(Clone, Copy)]
struct Source<'a> {
    rows: &'a [f64],
    stride: usize,
}

/// Load rows `at..at + MR` of `N` columns `stride` apart.
#[inline(always)]
fn load_tile<const N: usize>(cols: &[f64], stride: usize, at: usize) -> [[f64; MR]; N] {
    let mut tile = [[0.0; MR]; N];
    for (j, t) in tile.iter_mut().enumerate() {
        t.copy_from_slice(&cols[j * stride + at..][..MR]);
    }
    tile
}

#[inline(always)]
fn store_tile<const N: usize>(cols: &mut [f64], stride: usize, at: usize, tile: &[[f64; MR]; N]) {
    for (j, t) in tile.iter().enumerate() {
        cols[j * stride + at..][..MR].copy_from_slice(t);
    }
}

/// `tile[j] -= b[q][j] * source[q]`, in ascending `q`.
#[inline(always)]
fn fold_tile<S: pulp::Simd, const FMA: bool, const N: usize>(
    simd: S,
    tile: &mut [[f64; MR]; N],
    source: Source<'_>,
    b: &[f64],
) {
    for (q, b) in b.as_chunks::<NR>().0.iter().enumerate() {
        let (l, _) = S::as_simd_f64s(&source.rows[q * source.stride..][..MR]);
        for (t, &bj) in tile.iter_mut().zip(b) {
            let (t, _) = S::as_mut_simd_f64s(&mut t[..]);
            if FMA {
                let neg = simd.splat_f64s(-bj);
                for (x, &l) in t.iter_mut().zip(l) {
                    *x = simd.mul_add_f64s(neg, l, *x);
                }
            } else {
                let bj = simd.splat_f64s(bj);
                for (x, &l) in t.iter_mut().zip(l) {
                    *x = simd.sub_f64s(*x, simd.mul_f64s(bj, l));
                }
            }
        }
    }
}

struct TrailingUpdate<'a, const FMA: bool> {
    head: &'a [f64],
    block: &'a mut [f64],
    nrow: usize,
    first_col: usize,
    col_start: usize,
    d_panel: &'a [f64],
    /// Pivot rows packed by tile, or empty to read them in place.
    packed: &'a [f64],
    /// `NR * d_panel.len()` entries of scratch.
    b: &'a mut [f64],
}

impl<const FMA: bool> TrailingUpdate<'_, FMA> {
    /// Update `N` columns from `col` on.
    #[inline(always)]
    fn columns<S: pulp::Simd, const N: usize>(&mut self, simd: S, col: usize) {
        let nrow = self.nrow;
        let n_elim = self.d_panel.len();
        for (q, (b, &d)) in self
            .b
            .as_chunks_mut::<NR>()
            .0
            .iter_mut()
            .zip(self.d_panel)
            .enumerate()
        {
            let l = &self.head[(self.first_col + q) * nrow + col..][..N];
            for (b, &l) in b.iter_mut().zip(l) {
                *b = l * d;
            }
        }
        let b = &self.b[..n_elim * NR];
        let cols = &mut self.block[(col - self.col_start) * nrow..][..N * nrow];
        let pivots = &self.head[self.first_col * nrow..];
        let tiles = (nrow - col).div_ceil(MR);
        let source = |t: usize, at: usize| {
            // Tile `t` counts from the bottom of the front.
            if !self.packed.is_empty() && at == nrow - (t + 1) * MR {
                Source {
                    rows: &self.packed[t * n_elim * MR..][..n_elim * MR],
                    stride: MR,
                }
            } else {
                Source {
                    rows: &pivots[at..],
                    stride: nrow,
                }
            }
        };
        // As in `update_column`: the tile with the diagonal is loaded first
        // and stored last, because it can overlap the next one.
        let first = nrow.saturating_sub(tiles * MR);
        let mut top = load_tile::<N>(cols, nrow, first);
        for t in (0..tiles - 1).rev() {
            let at = nrow - (t + 1) * MR;
            let mut tile = load_tile::<N>(cols, nrow, at);
            fold_tile::<S, FMA, N>(simd, &mut tile, source(t, at), b);
            store_tile(cols, nrow, at, &tile);
        }
        fold_tile::<S, FMA, N>(simd, &mut top, source(tiles - 1, first), b);
        store_tile(cols, nrow, first, &top);
    }
}

impl<const FMA: bool> pulp::WithSimd for TrailingUpdate<'_, FMA> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(mut self, simd: S) {
        let end = self.col_start + self.block.len() / self.nrow;
        let mut col = self.col_start;
        while col + NR <= end {
            self.columns::<S, NR>(simd, col);
            col += NR;
        }
        match end - col {
            1 => self.columns::<S, 1>(simd, col),
            2 => self.columns::<S, 2>(simd, col),
            3 => self.columns::<S, 3>(simd, col),
            _ => {}
        }
    }
}

/// Pivot columns above this many entries are packed by tile: read in place,
/// they no longer stay in the L1 cache from one group of columns to the next.
const PACK_MIN_ENTRIES: usize = 4096;

/// Apply the pivots `first_col..first_col + d_panel.len()` (all 1x1, nonzero)
/// to the lower triangle of the columns in `block`, which start at column
/// `col_start`. `head` is the front up to at most `block`, and holds the pivot
/// columns, scaled. `packed` and `b` are scratch, reused across calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trailing_update(
    head: &[f64],
    block: &mut [f64],
    nrow: usize,
    first_col: usize,
    col_start: usize,
    d_panel: &[f64],
    fma: bool,
    packed: &mut Vec<f64>,
    b: &mut Vec<f64>,
) {
    let n_elim = d_panel.len();
    assert!(nrow >= MIN_ROWS && block.len().is_multiple_of(nrow));
    assert!(first_col + n_elim <= col_start && col_start + block.len() / nrow <= nrow);
    if b.len() < n_elim * NR {
        b.resize(n_elim * NR, 0.0);
    }
    let rows = nrow - col_start;
    let packed: &[f64] = if rows * n_elim >= PACK_MIN_ENTRIES {
        // Whole tiles only; a tile that would start above row 0 is read in
        // place.
        let tiles = rows.div_ceil(MR).min(nrow / MR);
        let len = tiles * n_elim * MR;
        if packed.len() < len {
            packed.resize(len, 0.0);
        }
        for (t, tile) in packed[..len].chunks_exact_mut(n_elim * MR).enumerate() {
            let at = nrow - (t + 1) * MR;
            for (q, out) in tile.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                out.copy_from_slice(&head[(first_col + q) * nrow + at..][..MR]);
            }
        }
        &packed[..len]
    } else {
        &[]
    };
    let b = &mut b[..n_elim * NR];
    if fma {
        dispatch_fma(TrailingUpdate::<true> {
            head,
            block,
            nrow,
            first_col,
            col_start,
            d_panel,
            packed,
            b,
        });
    } else {
        dispatch_nofma(TrailingUpdate::<false> {
            head,
            block,
            nrow,
            first_col,
            col_start,
            d_panel,
            packed,
            b,
        });
    }
}
