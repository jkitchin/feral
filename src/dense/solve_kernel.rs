//! Substitution with the unit lower trapezoidal factor of one front, for a
//! single right-hand side (issue #271).
//!
//! **Bit-exactness.** Both kernels give the bits of the plain loops over
//! columns: every entry takes the same `mul` and `sub` in the same order, with
//! no fused operation, so the solution depends neither on the CPU nor on
//! which solve core called.

use super::schur_kernel::dispatch_nofma;

/// Columns eliminated per pass over the rows below them.
const BLOCK: usize = 4;

/// Fronts below this many factor entries take the plain loop.
const PLAIN_MAX_ENTRIES: usize = 32;

/// `w := L^-1 w` for the first `nelim` columns: `w[i] -= L[i, j] * w[j]` for
/// ascending `j` and all rows `i > j`. `l` is `w.len() x nelim`, column-major.
///
/// Tiny fronts are common, and on them a function call or the set-up of a vector
/// loop shows. They take a plain loop, inlined into the sweep.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
pub(crate) fn forward(l: &[f64], nelim: usize, w: &mut [f64]) {
    if l.len() >= PLAIN_MAX_ENTRIES {
        return forward_wide(l, nelim, w);
    }
    let nrow = w.len();
    for i in 1..nrow {
        let mut x = w[i];
        for j in 0..nelim.min(i) {
            x -= l[j * nrow + i] * w[j];
        }
        w[i] = x;
    }
}

fn forward_wide(l: &[f64], nelim: usize, w: &mut [f64]) {
    dispatch_nofma(Forward { l, nelim, w });
}

struct Forward<'a> {
    l: &'a [f64],
    nelim: usize,
    w: &'a mut [f64],
}

impl pulp::WithSimd for Forward<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        let Self { l, nelim, w } = self;
        let nrow = w.len();
        let blocked = nelim - nelim % BLOCK;
        let mut first = 0;
        while first < blocked {
            let (head, tail) = w[first..].split_at_mut(BLOCK);
            let column = |q: usize| l[(first + q) * nrow + first..][..nrow - first].split_at(BLOCK);
            let ((t0, l0), (t1, l1), (t2, l2), (_, l3)) =
                (column(0), column(1), column(2), column(3));
            let p0 = head[0];
            let p1 = head[1] - t0[1] * p0;
            let p2 = head[2] - t0[2] * p0 - t1[2] * p1;
            let p3 = head[3] - t0[3] * p0 - t1[3] * p1 - t2[3] * p2;
            head.copy_from_slice(&[p0, p1, p2, p3]);

            let (x, x_end) = S::as_mut_simd_f64s(tail);
            let ((v0, e0), (v1, e1)) = (S::as_simd_f64s(l0), S::as_simd_f64s(l1));
            let ((v2, e2), (v3, e3)) = (S::as_simd_f64s(l2), S::as_simd_f64s(l3));
            let pivots = [p0, p1, p2, p3].map(|p| simd.splat_f64s(p));
            for ((((x, &a), &b), &c), &d) in x.iter_mut().zip(v0).zip(v1).zip(v2).zip(v3) {
                for (l, p) in [a, b, c, d].into_iter().zip(pivots) {
                    *x = simd.sub_f64s(*x, simd.mul_f64s(l, p));
                }
            }
            for ((((x, a), b), c), d) in x_end.iter_mut().zip(e0).zip(e1).zip(e2).zip(e3) {
                *x = *x - a * p0 - b * p1 - c * p2 - d * p3;
            }
            first += BLOCK;
        }
        for j in blocked..nelim {
            let (head, tail) = w.split_at_mut(j + 1);
            let below = &l[j * nrow..][j + 1..nrow];
            let (x, x_end) = S::as_mut_simd_f64s(tail);
            let (v, end) = S::as_simd_f64s(below);
            let pivot = simd.splat_f64s(head[j]);
            for (x, &l) in x.iter_mut().zip(v) {
                *x = simd.sub_f64s(*x, simd.mul_f64s(l, pivot));
            }
            for (x, l) in x_end.iter_mut().zip(end) {
                *x -= l * head[j];
            }
        }
    }
}

/// `w := L^-T w` for the first `nelim` columns: for descending `j`,
/// `w[j] -= sum over i > j of L[i, j] * w[i]`, summed in ascending `i` from
/// zero. `l` as in [`forward`]. The entries from `nelim` on are only read.
///
/// The order of the sum rules out vectors. On a factor that does not fit in the
/// cache they would not help: memory sets the pace
/// (`dev/research/issue-271-solve-memory.md`).
#[inline(always)]
#[allow(clippy::needless_range_loop)]
pub(crate) fn backward(l: &[f64], nelim: usize, w: &mut [f64]) {
    let nrow = w.len();
    for j in (0..nelim).rev() {
        let mut sum = 0.0;
        for i in (j + 1)..nrow {
            sum += l[j * nrow + i] * w[i];
        }
        w[j] -= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loops the sparse solve ran before issue #271.
    fn reference(l: &[f64], nelim: usize, w: &mut [f64], backward: bool) {
        let nrow = w.len();
        if backward {
            for j in (0..nelim).rev() {
                let mut sum = 0.0;
                for i in (j + 1)..nrow {
                    sum += l[j * nrow + i] * w[i];
                }
                w[j] -= sum;
            }
        } else {
            for j in 0..nelim {
                let w_j = w[j];
                for i in (j + 1)..nrow {
                    w[i] -= l[j * nrow + i] * w_j;
                }
            }
        }
    }

    #[test]
    fn kernels_match_the_plain_loops_bit_for_bit() {
        let mut state = 9u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for nrow in (0..40).chain([63, 64, 65, 130]) {
            for nelim in (0..=nrow).filter(|k| *k < 14 || nrow - k < 6) {
                // The upper triangle and the diagonal must not be read.
                let mut l = vec![f64::NAN; nrow * nelim];
                for j in 0..nelim {
                    for i in (j + 1)..nrow {
                        l[j * nrow + i] = if i % 11 == 7 { 0.0 } else { next() };
                    }
                }
                let start: Vec<f64> = (0..nrow).map(|_| next()).collect();
                for back in [false, true] {
                    let (mut got, mut want) = (start.clone(), start.clone());
                    if back {
                        backward(&l, nelim, &mut got);
                    } else {
                        forward(&l, nelim, &mut got);
                    }
                    reference(&l, nelim, &mut want, back);
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&got), bits(&want), "{nrow}x{nelim} backward={back}");
                }
            }
        }
    }
}
