//! Issue #271: the fast paths of the blocked frontal kernel (a run of plain
//! 1x1 pivots in one kernel call, whole-tile loads and stores, in-place tiles
//! for small updates) must not change a bit of the result.
//!
//! Oracle: `factor_frontal`, the scalar kernel, which uses none of them. The
//! sweeps cross every tile edge, and `stop_at_every_column` ends the 1x1 run
//! at every position. The strict upper triangle is NaN on entry, so a read of
//! it that reached an output would show.

use feral::dense::factor::{
    factor_frontal, factor_frontal_blocked_in_place_with_scratch, factor_frontal_diagonal_in_place,
    FactorScratch, FrontalFactors,
};
use feral::{BunchKaufmanParams, FeralError, SymmetricMatrix, ZeroPivotAction};

struct Rng(u64);

impl Rng {
    /// SplitMix64, uniform in `[-1, 1)`.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// Diagonally dominant, positive: only plain 1x1 pivots.
    Spd,
    /// Dominant diagonal of alternating sign, a third of the entries zero.
    IndefiniteSparse,
    /// Weak diagonal: 2x2 pivots, swaps and rejections.
    Weak,
    /// Dominant, except that every fifth diagonal entry is tiny or zero.
    Mixed,
}

const KINDS: [Kind; 4] = [Kind::Spd, Kind::IndefiniteSparse, Kind::Weak, Kind::Mixed];

fn front(n: usize, kind: Kind, seed: u64) -> SymmetricMatrix {
    let mut rng = Rng(seed ^ ((n as u64) << 32));
    let mut data = vec![f64::NAN; n * n];
    for j in 0..n {
        for i in j..n {
            let v = rng.next();
            let big = n as f64 + 1.0;
            data[j * n + i] = match (kind, i == j) {
                (Kind::Spd, true) => big + v,
                (Kind::Spd, false) => v,
                (Kind::IndefiniteSparse, true) if i % 2 == 0 => big + v,
                (Kind::IndefiniteSparse, true) => -big + v,
                (Kind::IndefiniteSparse, false) if v > 0.33 => 0.0,
                (Kind::IndefiniteSparse, false) => v,
                (Kind::Weak, true) => 0.05 * v,
                (Kind::Weak, false) => v,
                (Kind::Mixed, true) if i % 10 == 4 => 0.0,
                (Kind::Mixed, true) if i % 5 == 4 => 1e-9 * v,
                (Kind::Mixed, true) => big + v,
                (Kind::Mixed, false) => v,
            };
        }
    }
    SymmetricMatrix { n, data }
}

fn params(u: f64) -> BunchKaufmanParams {
    BunchKaufmanParams {
        on_zero_pivot: ZeroPivotAction::ForceAccept,
        pivot_threshold: u,
        ..BunchKaufmanParams::default()
    }
}

fn param_sets() -> Vec<BunchKaufmanParams> {
    vec![
        params(1e-8),
        params(0.0),
        BunchKaufmanParams {
            block_size: 16,
            static_pivot_floor: 1e-3,
            fma: true,
            ..params(0.01)
        },
    ]
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_same(want: &FrontalFactors, got: &FrontalFactors, tag: &str) {
    assert_eq!(
        (want.nrow, want.ncol, want.nelim, want.contrib_dim),
        (got.nrow, got.ncol, got.nelim, got.contrib_dim),
        "{tag}: shape"
    );
    assert_eq!(want.inertia, got.inertia, "{tag}: inertia");
    assert_eq!(
        (
            want.n_delayed,
            want.needs_refinement,
            want.n_rook_rescues,
            want.n_tiny,
            want.n_threshold_fail_accepts
        ),
        (
            got.n_delayed,
            got.needs_refinement,
            got.n_rook_rescues,
            got.n_tiny,
            got.n_threshold_fail_accepts
        ),
        "{tag}: counters"
    );
    assert_eq!(want.perm, got.perm, "{tag}: perm");
    assert_eq!(want.perm_inv, got.perm_inv, "{tag}: perm_inv");
    assert_eq!(bits(&want.d_diag), bits(&got.d_diag), "{tag}: d_diag");
    assert_eq!(
        bits(&want.d_subdiag),
        bits(&got.d_subdiag),
        "{tag}: d_subdiag"
    );
    assert_eq!(bits(&want.l), bits(&got.l), "{tag}: l");
    assert_eq!(bits(&want.contrib), bits(&got.contrib), "{tag}: contrib");
}

/// `scratch` is shared by all calls, as in the multifrontal driver.
fn check(
    m: &SymmetricMatrix,
    ncol: usize,
    may_delay: bool,
    p: &BunchKaufmanParams,
    scratch: &mut FactorScratch,
    tag: &str,
) {
    let want = factor_frontal(m, ncol, may_delay, p);
    let mut work = SymmetricMatrix {
        n: m.n,
        data: m.data.clone(),
    };
    let got = factor_frontal_blocked_in_place_with_scratch(&mut work, ncol, may_delay, p, scratch);
    match (want, got) {
        (Ok(w), Ok(g)) => assert_same(&w, &g, tag),
        (Err(w), Err(g)) => assert_eq!(format!("{w:?}"), format!("{g:?}"), "{tag}: error"),
        (w, g) => panic!("{tag}: scalar ok={} blocked ok={}", w.is_ok(), g.is_ok()),
    }
}

#[test]
fn every_small_shape_matches_the_scalar_kernel() {
    let mut scratch = FactorScratch::default();
    for (s, p) in param_sets().iter().enumerate() {
        for kind in KINDS {
            for nrow in 1..=36 {
                let m = front(nrow, kind, 271);
                for ncol in 1..=nrow {
                    for may_delay in [false, true] {
                        let tag = format!("{kind:?} {nrow}x{ncol} delay={may_delay} set={s}");
                        check(&m, ncol, may_delay, p, &mut scratch, &tag);
                    }
                }
            }
        }
    }
}

#[test]
fn medium_shapes_match_the_scalar_kernel() {
    let mut scratch = FactorScratch::default();
    for (s, p) in param_sets().iter().enumerate() {
        for kind in KINDS {
            for (nrow, ncol) in [
                (42, 16),
                (63, 7),
                (89, 18),
                (90, 3),
                (131, 65),
                (172, 25),
                (201, 6),
            ] {
                let m = front(nrow, kind, 1);
                for may_delay in [false, true] {
                    let tag = format!("{kind:?} {nrow}x{ncol} delay={may_delay} set={s}");
                    check(&m, ncol, may_delay, p, &mut scratch, &tag);
                }
            }
        }
    }
}

/// A panel wider than the run kernel takes (128 pivots) still factors.
#[test]
fn a_block_size_above_the_kernel_limit_still_works() {
    let p = BunchKaufmanParams {
        block_size: 200,
        ..params(1e-8)
    };
    let mut scratch = FactorScratch::default();
    for kind in KINDS {
        let m = front(150, kind, 3);
        check(&m, 150, false, &p, &mut scratch, "block_size 200");
    }
}

/// An SPD front with one column that is not a plain 1x1 accept, at every
/// position: a zero diagonal (2x2 or swap), a pivot just under the threshold,
/// an all-zero column, and a pivot of the other sign (still a plain accept).
///
/// An all-zero *last* column is left out: the two kernels have always differed
/// there (the scalar one delays it, the panel counts it in place).
#[test]
fn stop_at_every_column() {
    let mut scratch = FactorScratch::default();
    for (nrow, ncol) in [(11, 6), (25, 13), (47, 20), (90, 70)] {
        let base = front(nrow, Kind::Spd, 5);
        for at in 0..ncol {
            for case in 0..4 {
                if case == 2 && at + 1 == ncol {
                    continue;
                }
                let mut m = SymmetricMatrix {
                    n: nrow,
                    data: base.data.clone(),
                };
                match case {
                    0 => m.set(at, at, 0.0),
                    1 => m.set(at, at, 1e-12),
                    2 => (0..nrow).for_each(|i| m.set(i, at, 0.0)),
                    _ => m.set(at, at, -(nrow as f64)),
                }
                for (s, p) in param_sets().iter().enumerate() {
                    for may_delay in [false, true] {
                        let tag = format!("{nrow}x{ncol} at={at} case={case} set={s}");
                        check(&m, ncol, may_delay, p, &mut scratch, &tag);
                    }
                }
            }
        }
    }
}

/// Signed zeros in the input survive the same way on both paths. Only fronts
/// below the panel's 8 columns: the panel skips zero multipliers and the scalar
/// kernel does not, so on `-0.0` entries they have always differed in the sign
/// of some zeros.
#[test]
fn negative_zeros_match_the_scalar_kernel() {
    let mut scratch = FactorScratch::default();
    for (nrow, ncol) in [(9, 5), (30, 6), (60, 7), (20, 1)] {
        let mut m = front(nrow, Kind::IndefiniteSparse, 9);
        for v in &mut m.data {
            if *v == 0.0 {
                *v = -0.0;
            }
        }
        for p in &param_sets() {
            for may_delay in [false, true] {
                check(&m, ncol, may_delay, p, &mut scratch, "negative zeros");
            }
        }
    }
}

fn fnv(hash: &mut u64, words: impl IntoIterator<Item = u64>) {
    for w in words {
        for byte in w.to_le_bytes() {
            *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
        }
    }
}

/// The blocked kernel itself, on inputs where the scalar kernel is no oracle
/// for it: `-0.0` entries, and an all-zero last column. The digest was
/// recorded at c03ec8e, before issue #271 touched the kernel.
#[test]
fn signed_zeros_and_zero_last_column_match_the_recorded_digest() {
    let mut scratch = FactorScratch::default();
    let mut hash = 0xCBF2_9CE4_8422_2325;
    let mut fronts = 0;
    for kind in KINDS {
        for (nrow, ncol) in [(8, 8), (13, 9), (30, 16), (32, 32), (61, 24), (99, 80)] {
            for case in 0..2 {
                let mut m = front(nrow, kind, 77);
                let mut rng = Rng(nrow as u64);
                for j in 0..nrow {
                    for i in j..nrow {
                        if case == 0 && i != j && rng.next() > 0.2 {
                            m.set(i, j, -0.0);
                        } else if case == 1 && (i == ncol - 1 || j == ncol - 1) {
                            m.set(i, j, 0.0);
                        }
                    }
                }
                for p in &param_sets() {
                    for may_delay in [false, true] {
                        let mut work = SymmetricMatrix {
                            n: nrow,
                            data: m.data.clone(),
                        };
                        let f = factor_frontal_blocked_in_place_with_scratch(
                            &mut work,
                            ncol,
                            may_delay,
                            p,
                            &mut scratch,
                        )
                        .expect("finite front");
                        fronts += 1;
                        fnv(&mut hash, [f.nelim as u64, f.n_delayed as u64]);
                        fnv(&mut hash, f.perm.iter().map(|&p| u64::from(p)));
                        for v in [&f.l, &f.d_diag, &f.d_subdiag, &f.contrib] {
                            fnv(&mut hash, bits(v));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(fronts, 288);
    assert_eq!(format!("{hash:016x}"), "48ecff9516bd8ff4");
}

/// The `sqd_mode` kernel runs the same block kernels. On a dominant front the
/// Bunch-Kaufman search never leaves the diagonal, so the scalar kernel is an
/// oracle for it too. A pivot that breaks the contract is reported with its
/// column and its value, which the scalar kernel leaves in the contribution
/// block when it stops just before that column.
#[test]
fn sqd_kernel_matches_the_scalar_kernel() {
    let sets = [
        params(1e-8),
        BunchKaufmanParams {
            block_size: 5,
            fma: true,
            ..params(0.0)
        },
    ];
    let copy = |m: &SymmetricMatrix| SymmetricMatrix {
        n: m.n,
        data: m.data.clone(),
    };
    let mut broken = 0;
    for p in &sets {
        for kind in [Kind::Spd, Kind::IndefiniteSparse] {
            for (nrow, ncols) in [(3, 1..=3), (17, 1..=17), (36, 1..=36), (90, 60..=66)] {
                let m = front(nrow, kind, 34);
                for ncol in ncols {
                    let tag = format!("sqd {kind:?} {nrow}x{ncol} fma={}", p.fma);
                    let want = factor_frontal(&m, ncol, false, p).expect("dominant");
                    let got =
                        factor_frontal_diagonal_in_place(&mut copy(&m), ncol, p).expect("dominant");
                    assert_same(&want, &got, &tag);

                    // Break the contract at the last column: a tiny pivot
                    // (growth), then a zero one.
                    let before = factor_frontal(&m, ncol - 1, false, p).expect("dominant");
                    let update = m.get(ncol - 1, ncol - 1) - before.contrib[0];
                    for pivot in [1e-12, 0.0] {
                        let mut bad = copy(&m);
                        bad.set(ncol - 1, ncol - 1, update + pivot);
                        let stopped = factor_frontal(&bad, ncol - 1, false, p).expect("dominant");
                        let column = &stopped.contrib[..stopped.contrib_dim];
                        let value = column[0];
                        let growth = column[1..].iter().fold(0.0, |m, v| v.abs().max(m));
                        let breaks = value.abs() <= p.zero_tol
                            || growth / value.abs() > 1.0 / f64::EPSILON.sqrt();
                        broken += usize::from(breaks);
                        match factor_frontal_diagonal_in_place(&mut bad, ncol, p) {
                            Err(FeralError::SqdContractViolated { column, pivot }) => {
                                assert!(breaks, "{tag}: refused {value:e}");
                                assert_eq!(column, ncol - 1, "{tag}");
                                assert_eq!(pivot.to_bits(), value.to_bits(), "{tag}");
                            }
                            Ok(_) => assert!(!breaks, "{tag}: accepted {value:e}"),
                            Err(e) => panic!("{tag}: {e:?}"),
                        }
                    }
                }
            }
        }
    }
    assert!(broken > 400, "only {broken} fronts broke the contract");
}
