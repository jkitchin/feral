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

use super::schur_kernel::{dispatch_nofma, dispatch_wide};

/// Rows of a tile. A multiple of every lane count (1, 2, 4, 8).
const MR: usize = 8;
/// Rows of a tile with 8 lanes (AVX-512). With `MR` rows a tile would be four
/// vectors, too few additions in flight to use the wider unit.
const MR_WIDE: usize = 24;
/// Columns of a tile.
const NR: usize = 4;

/// Smallest front worth AVX-512. Tiny fronts take about 25 ns longer with it.
const WIDE_MIN_ROWS: usize = 64;

/// Run a kernel on a front of `nrow` rows. Whether it fuses is up to the
/// kernel; every unit chosen here can. NEON, AVX2 and AVX-512 have the
/// instructions, and an x86 CPU without AVX2 gets pulp's scalar unit (never
/// SSE), whose `mul_add` is the fused one of the standard library or `libm`.
#[inline(always)]
fn dispatch<K: pulp::WithSimd>(nrow: usize, k: K) -> K::Output {
    if nrow >= WIDE_MIN_ROWS {
        dispatch_wide(k)
    } else {
        dispatch_nofma(k)
    }
}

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
    let (blocks, rest) = cells.as_chunks_mut::<8>();
    for block in blocks {
        let mut acc = *block;
        fold_column::<S, FMA, 8>(simd, &mut acc, src, at, w, offsets);
        *block = acc;
        for x in acc {
            max = simd.max_f64s(simd.abs_f64s(x), max);
        }
        at += 8 * lanes;
    }
    let (blocks, rest) = rest.as_chunks_mut::<4>();
    for block in blocks {
        let mut acc = *block;
        fold_column::<S, FMA, 4>(simd, &mut acc, src, at, w, offsets);
        *block = acc;
        for x in acc {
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
        dispatch(
            nrow,
            PanelRun::<A, true> {
                front,
                nrow,
                first_col,
                done,
                cap,
                d_panel,
                keep_zeros,
                accept,
            },
        )
    } else {
        dispatch(
            nrow,
            PanelRun::<A, false> {
                front,
                nrow,
                first_col,
                done,
                cap,
                d_panel,
                keep_zeros,
                accept,
            },
        )
    }
}

/// The rows of one tile in the pivot columns: pivot `q` at `rows[q * stride..]`.
#[derive(Clone, Copy)]
struct Source<'a> {
    rows: &'a [f64],
    stride: usize,
}

/// Load rows `at..at + R` of `N` columns `stride` apart.
#[inline(always)]
fn load_tile<const R: usize, const N: usize>(
    cols: &[f64],
    stride: usize,
    at: usize,
) -> [[f64; R]; N] {
    let mut tile = [[0.0; R]; N];
    for (j, t) in tile.iter_mut().enumerate() {
        t.copy_from_slice(&cols[j * stride + at..][..R]);
    }
    tile
}

#[inline(always)]
fn store_tile<const R: usize, const N: usize>(
    cols: &mut [f64],
    stride: usize,
    at: usize,
    tile: &[[f64; R]; N],
) {
    for (j, t) in tile.iter().enumerate() {
        cols[j * stride + at..][..R].copy_from_slice(t);
    }
}

/// `tile[j] -= b[q][j] * source[q]`, in ascending `q`.
#[inline(always)]
fn fold_tile<S: pulp::Simd, const FMA: bool, const R: usize, const N: usize>(
    simd: S,
    tile: &mut [[f64; R]; N],
    source: Source<'_>,
    b: &[f64],
) {
    for (q, b) in b.as_chunks::<NR>().0.iter().enumerate() {
        let (l, _) = S::as_simd_f64s(&source.rows[q * source.stride..][..R]);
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

/// Pivot columns above this many entries are packed by tile: read in place,
/// they no longer stay in the L1 cache from one group of columns to the next.
const PACK_MIN_ENTRIES: usize = 4096;

struct TrailingUpdate<'a, const FMA: bool> {
    head: &'a [f64],
    block: &'a mut [f64],
    nrow: usize,
    first_col: usize,
    col_start: usize,
    d_panel: &'a [f64],
    /// Scratch for the pivot rows packed by tile.
    packed: &'a mut Vec<f64>,
    /// `NR * d_panel.len()` entries of scratch.
    b: &'a mut [f64],
}

impl<const FMA: bool> TrailingUpdate<'_, FMA> {
    /// Copy the pivot rows tile by tile, or leave `packed` empty to have them
    /// read in place.
    #[inline(always)]
    fn pack<const R: usize>(&mut self) {
        let n_elim = self.d_panel.len();
        let rows = self.nrow - self.col_start;
        self.packed.clear();
        if rows * n_elim < PACK_MIN_ENTRIES {
            return;
        }
        // Whole tiles only; a tile that would start above row 0 is read in
        // place. Exact growth: `numeric::memory_model` counts no more than
        // `nrow` rows for this buffer.
        let tiles = rows.div_ceil(R).min(self.nrow / R);
        self.packed.reserve_exact(tiles * R * n_elim);
        for t in 0..tiles {
            let at = self.nrow - (t + 1) * R;
            for q in 0..n_elim {
                let column = &self.head[(self.first_col + q) * self.nrow..][..self.nrow];
                self.packed.extend_from_slice(&column[at..at + R]);
            }
        }
    }

    /// Update `N` columns from `col` on.
    #[inline(always)]
    fn columns<S: pulp::Simd, const R: usize, const N: usize>(&mut self, simd: S, col: usize) {
        let nrow = self.nrow;
        let n_elim = self.d_panel.len();
        let multipliers = self.b.as_chunks_mut::<NR>().0;
        for (q, (b, &d)) in multipliers.iter_mut().zip(self.d_panel).enumerate() {
            let l = &self.head[(self.first_col + q) * nrow + col..][..N];
            for (b, &l) in b.iter_mut().zip(l) {
                *b = l * d;
            }
        }
        let b = &self.b[..n_elim * NR];
        let cols = &mut self.block[(col - self.col_start) * nrow..][..N * nrow];
        let pivots = &self.head[self.first_col * nrow..];
        let packed = &self.packed[..];
        let tiles = (nrow - col).div_ceil(R);
        let source = |t: usize, at: usize| {
            // Tile `t` counts from the bottom of the front. A top tile that would
            // start above row 0 is not packed.
            if !packed.is_empty() && at + (t + 1) * R == nrow {
                Source {
                    rows: &packed[t * n_elim * R..][..n_elim * R],
                    stride: R,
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
        let first = nrow.saturating_sub(tiles * R);
        let mut top = load_tile::<R, N>(cols, nrow, first);
        for t in (0..tiles - 1).rev() {
            let at = nrow - (t + 1) * R;
            let mut tile = load_tile::<R, N>(cols, nrow, at);
            fold_tile::<S, FMA, R, N>(simd, &mut tile, source(t, at), b);
            store_tile(cols, nrow, at, &tile);
        }
        fold_tile::<S, FMA, R, N>(simd, &mut top, source(tiles - 1, first), b);
        store_tile(cols, nrow, first, &top);
    }

    #[inline(always)]
    fn run<S: pulp::Simd, const R: usize>(&mut self, simd: S) {
        self.pack::<R>();
        let end = self.col_start + self.block.len() / self.nrow;
        let mut col = self.col_start;
        while col + NR <= end {
            self.columns::<S, R, NR>(simd, col);
            col += NR;
        }
        match end - col {
            1 => self.columns::<S, R, 1>(simd, col),
            2 => self.columns::<S, R, 2>(simd, col),
            3 => self.columns::<S, R, 3>(simd, col),
            _ => {}
        }
    }
}

impl<const FMA: bool> pulp::WithSimd for TrailingUpdate<'_, FMA> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(mut self, simd: S) {
        if S::F64_LANES == 8 && self.nrow >= MR_WIDE {
            self.run::<S, MR_WIDE>(simd);
        } else {
            self.run::<S, MR>(simd);
        }
    }
}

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
        b.reserve_exact(n_elim * NR - b.len());
        b.resize(n_elim * NR, 0.0);
    }
    let b = &mut b[..n_elim * NR];
    if fma {
        dispatch(
            nrow,
            TrailingUpdate::<true> {
                head,
                block,
                nrow,
                first_col,
                col_start,
                d_panel,
                packed,
                b,
            },
        );
    } else {
        dispatch(
            nrow,
            TrailingUpdate::<false> {
                head,
                block,
                nrow,
                first_col,
                col_start,
                d_panel,
                packed,
                b,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    enum Unit {
        /// What x86 CPUs without AVX2 get.
        Scalar,
        Default,
        #[cfg(target_arch = "x86_64")]
        Avx2,
        #[cfg(target_arch = "x86_64")]
        Avx512,
    }

    const UNITS: &[Unit] = &[
        Unit::Scalar,
        Unit::Default,
        #[cfg(target_arch = "x86_64")]
        Unit::Avx2,
        #[cfg(target_arch = "x86_64")]
        Unit::Avx512,
    ];

    /// Run `k` on one vector unit; `None` if this CPU does not have it.
    fn run<K: pulp::WithSimd>(unit: Unit, k: K) -> Option<K::Output> {
        match unit {
            Unit::Scalar => Some(k.with_simd(pulp::Scalar::new())),
            Unit::Default => Some(dispatch_wide(k)),
            #[cfg(target_arch = "x86_64")]
            Unit::Avx2 => pulp::x86::V3::try_new().map(|v| pulp::Simd::vectorize(v, k)),
            #[cfg(target_arch = "x86_64")]
            Unit::Avx512 => pulp::x86::V4::try_new().map(|v| pulp::Simd::vectorize(v, k)),
        }
    }

    /// The strict upper triangle is NaN: reading it as data would show.
    fn front(nrow: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut a: Vec<f64> = (0..nrow * nrow)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        for j in 0..nrow {
            a[j * nrow..j * nrow + j].fill(f64::NAN);
            a[j * nrow + j] += nrow as f64;
        }
        a
    }

    fn lower_bits(a: &[f64], nrow: usize) -> Vec<u64> {
        let column = |j: usize| a[j * nrow + j..(j + 1) * nrow].iter().map(|x| x.to_bits());
        (0..nrow).flat_map(column).collect()
    }

    /// One pivot applied to one entry, as the scalar kernel does it.
    fn step(a: f64, w: f64, l: f64, fma: bool) -> f64 {
        if fma {
            (-w).mul_add(l, a)
        } else {
            a - w * l
        }
    }

    fn check<const FMA: bool>(nrow: usize, first_col: usize, cap: usize) {
        let start = front(nrow, (nrow * 1000 + cap) as u64);
        // Plain loops: the panel left-looking, then every later column.
        let mut want = start.clone();
        let mut d_want = vec![0.0; cap];
        for col in first_col..nrow {
            for q in 0..cap.min(col - first_col) {
                let pivot = (first_col + q) * nrow;
                let w = want[pivot + col] * d_want[q];
                for i in col..nrow {
                    let l = want[pivot + i];
                    want[col * nrow + i] = step(want[col * nrow + i], w, l, FMA);
                }
            }
            if col < first_col + cap {
                let d = want[col * nrow + col];
                d_want[col - first_col] = d;
                let scale = 1.0 / d;
                for x in &mut want[col * nrow + col + 1..(col + 1) * nrow] {
                    *x *= scale;
                }
            }
        }
        for &unit in UNITS {
            let mut got = start.clone();
            let mut d_panel = vec![0.0; cap];
            let panel = PanelRun::<_, FMA> {
                front: &mut got,
                nrow,
                first_col,
                done: 0,
                cap,
                d_panel: &mut d_panel,
                keep_zeros: 0,
                accept: |_, _| true,
            };
            let Some(outcome) = run(unit, panel) else {
                continue;
            };
            let tag = format!("{unit:?} {nrow} rows, {cap} pivots from {first_col}, fma={FMA}");
            assert_eq!(outcome.pivots, cap, "{tag}");
            let (head, block) = got.split_at_mut((first_col + cap) * nrow);
            let update = TrailingUpdate::<FMA> {
                head,
                block,
                nrow,
                first_col,
                col_start: first_col + cap,
                d_panel: &d_panel,
                packed: &mut vec![f64::NAN; 7],
                b: &mut vec![0.0; cap * NR],
            };
            assert!(run(unit, update).is_some());
            assert_eq!(lower_bits(&got, nrow), lower_bits(&want, nrow), "{tag}");
        }
    }

    /// `numeric::memory_model` charges `nrow` rows per pivot for the packed
    /// rows, also after fronts that grow by a few rows.
    #[test]
    fn scratch_does_not_outgrow_the_memory_model() {
        let (mut packed, mut b) = (Vec::new(), Vec::new());
        for (nrow, cap) in [(200, 40), (300, 64), (308, 64), (316, 64)] {
            let mut a = front(nrow, 5);
            let (head, block) = a.split_at_mut(cap * nrow);
            let d = vec![1.0; cap];
            trailing_update(head, block, nrow, 0, cap, &d, false, &mut packed, &mut b);
            assert!(!packed.is_empty() && packed.capacity() <= nrow * cap);
            assert_eq!(b.capacity(), cap * NR);
        }
    }

    /// `dense::factor` only sees the widest unit of the CPU the tests run on.
    #[test]
    fn every_vector_unit_matches_the_plain_loops() {
        for nrow in (MR..=MR_WIDE + 2).chain([31, 47, 48, 49, 63, 64, 65, 71, 72, 73, 100]) {
            for (first_col, cap) in [
                (0, 1),
                (0, 5),
                (3, 4),
                (0, nrow - 3),
                (2, nrow / 2),
                (0, 64),
            ] {
                if first_col + cap < nrow {
                    check::<false>(nrow, first_col, cap);
                    check::<true>(nrow, first_col, cap);
                }
            }
        }
        // Packed, with a top tile that would start above row 0: 24 rows per
        // tile, then 8.
        for (nrow, cap) in [(239, 20), (831, 5)] {
            check::<false>(nrow, 0, cap);
            check::<true>(nrow, 0, cap);
        }
    }
}
