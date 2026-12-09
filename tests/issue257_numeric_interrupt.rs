//! Issue #257: the numeric factorization polls the `Interrupt` armed via
//! `Solver::with_interrupt` / `set_interrupt` (re-landing the numeric half
//! of the parked #194 / PR #195 on the 0.25 `Interrupt`).
//!
//! Oracles, none from feral itself:
//! - Inertia: every test matrix is strictly diagonally dominant by
//!   construction, so by Gershgorin its inertia is the sign count of its
//!   diagonal (the discs left and right of zero are disjoint).
//! - "Bit-identical when armed but unexpired": the unarmed run of the same
//!   build is the reference, compared bit for bit.
//! - Timing: only relative to a full run of the same matrix in the same
//!   process, never an absolute bound, so CI speed cannot flake it.

use feral::{CscMatrix, FactorStatus, FeralError, Inertia, Interrupt, Solver};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Deterministic pseudo-random off-diagonal in (-1, 1).
fn val(i: usize, j: usize) -> f64 {
    let mut h = (i as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 32;
    (h % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

/// `nblk` dense diagonal blocks of size `bs`, each column coupled to two
/// rows of a dense border of size `nb` (an arrowhead of dense blocks). The elimination tree has
/// `nblk` independent dense leaves and one dense root front of `nb`
/// columns, so both drivers have real work and the root is one wide front.
/// Border diagonals are negative: an indefinite, saddle-like KKT. Every
/// diagonal is `±(1 + sum |off-diagonals in its row|)`.
fn arrow(nblk: usize, bs: usize, nb: usize) -> (CscMatrix, Inertia) {
    let n = nblk * bs + nb;
    let border0 = nblk * bs;
    let mut rowsum = vec![0.0f64; n];
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let mut push = |i: usize, j: usize, x: f64, rowsum: &mut Vec<f64>| {
        // lower triangle: i > j
        r.push(i);
        c.push(j);
        v.push(x);
        rowsum[i] += x.abs();
        rowsum[j] += x.abs();
    };
    for b in 0..nblk {
        let o = b * bs;
        for j in 0..bs {
            for i in (j + 1)..bs {
                push(o + i, o + j, val(o + i, o + j), &mut rowsum);
            }
            // Each leaf column couples to two border rows only, so a leaf
            // front stays small. Coupling every column to the whole border
            // makes each leaf a `bs + nb`-row front whose single panel
            // carries an `nb x nb` trailing update; the overshoot is then
            // one such panel, which on this matrix is a third of the run.
            let mut ks = vec![(o + j) % nb, (7 * (o + j) + 3) % nb];
            ks.sort_unstable();
            ks.dedup();
            for k in ks {
                push(
                    border0 + k,
                    o + j,
                    0.1 * val(border0 + k, o + j),
                    &mut rowsum,
                );
            }
        }
    }
    for j in 0..nb {
        for i in (j + 1)..nb {
            push(
                border0 + i,
                border0 + j,
                val(border0 + i, border0 + j),
                &mut rowsum,
            );
        }
    }
    for (i, s) in rowsum.iter().enumerate() {
        r.push(i);
        c.push(i);
        let d = 1.0 + s;
        v.push(if i >= border0 { -d } else { d });
    }
    let m = CscMatrix::from_triplets(n, &r, &c, &v).expect("arrow matrix");
    let inertia = Inertia {
        positive: border0,
        negative: nb,
        zero: 0,
    };
    (m, inertia)
}

fn rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| val(i, n + i)).collect()
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn expect_interrupted(st: &FactorStatus) -> &'static str {
    match st {
        FactorStatus::FatalError(FeralError::Interrupted { stage }) => stage,
        other => panic!("expected Interrupted, got {other:?}"),
    }
}

/// An expired interrupt on a *cached* analysis (which never polls in the
/// symbolic phase) stops the numeric phase; the factor is dropped, the
/// analysis is kept, and disarming re-runs bit-identically. Both drivers.
#[test]
fn expired_interrupt_stops_numeric_and_recovers() {
    let (m, inertia) = arrow(3, 40, 30);
    let b = rhs(m.n);
    for parallel in [false, true] {
        let mut s = Solver::new().with_parallel(parallel);
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
        assert_eq!(s.inertia(), Some(&inertia), "parallel={parallel}");
        let x0 = s.solve(&b).expect("solve");

        s.set_interrupt(Some(Interrupt::at(Instant::now() - Duration::from_secs(1))));
        let st = s.factor(&m, None);
        assert_eq!(expect_interrupted(&st), "numeric", "parallel={parallel}");
        assert!(
            matches!(s.solve(&b), Err(FeralError::NoFactor)),
            "an interrupted factor must leave no factor (parallel={parallel})"
        );
        assert!(s.inertia().is_none());
        assert!(
            s.symbolic().is_some(),
            "only the numeric phase was cut short; the analysis stays cached"
        );

        s.set_interrupt(None);
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
        assert_eq!(s.inertia(), Some(&inertia));
        assert_eq!(bits(&s.solve(&b).expect("solve")), bits(&x0));
    }
}

/// A cancel flag set before the call is honoured too (not only deadlines).
#[test]
fn set_flag_stops_numeric() {
    let (m, _) = arrow(2, 30, 20);
    let flag = Arc::new(AtomicBool::new(true));
    for parallel in [false, true] {
        let mut s = Solver::new().with_parallel(parallel);
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
        s.set_interrupt(Some(Interrupt::none().with_flag(flag.clone())));
        expect_interrupted(&s.factor(&m, None));
    }
}

/// Armed but never triggering: factors bit-identical to the unarmed run,
/// on both drivers, cold and warm.
#[test]
fn unexpired_interrupt_is_bit_identical() {
    let (m, inertia) = arrow(4, 50, 60);
    let b = rhs(m.n);
    for parallel in [false, true] {
        let mut plain = Solver::new().with_parallel(parallel);
        let flag = Arc::new(AtomicBool::new(false));
        let mut armed = Solver::new().with_parallel(parallel).with_interrupt(Some(
            Interrupt::after(Duration::from_secs(3600)).with_flag(flag),
        ));
        for _ in 0..2 {
            assert!(matches!(plain.factor(&m, None), FactorStatus::Success));
            assert!(matches!(armed.factor(&m, None), FactorStatus::Success));
            assert_eq!(plain.inertia(), Some(&inertia));
            assert_eq!(armed.inertia(), Some(&inertia));
            assert_eq!(
                bits(&armed.solve(&b).expect("solve")),
                bits(&plain.solve(&b).expect("solve")),
                "parallel={parallel}"
            );
        }
    }
}

/// The acceptance case: one numeric factorization well over a deadline
/// stops close to it, and a deadline that falls inside the wide root front
/// is caught there (stage `"numeric_front"`, i.e. a panel-boundary poll,
/// not a supernode one). Both drivers.
#[test]
fn deadline_inside_one_wide_front_stops_within_a_panel() {
    // Small leaves, one wide root front that dominates the cost. The front
    // is sized so a full run takes hundreds of milliseconds in either build:
    // a run of a few ms made the overshoot bound flaky when test binaries
    // ran concurrently (PR #258 review: 24/60 failures with 12 copies at
    // once), because one scheduler pause exceeded the slack.
    let nb = if cfg!(debug_assertions) { 450 } else { 1500 };
    let (m, _) = arrow(2, 20, nb);
    for parallel in [false, true] {
        let mut s = Solver::new().with_parallel(parallel);
        // Warm: analysis cached, so the timed calls are numeric only.
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
        let mut full = Duration::MAX;
        for _ in 0..2 {
            let t = Instant::now();
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            full = full.min(t.elapsed());
        }

        // Where the root front starts within a run depends on the build,
        // so sweep the deadline through the run rather than bet on one
        // fraction, and require one attempt to land inside the front.
        // Every interrupted attempt must stop close to its deadline.
        let mut landed = false;
        for step in 1..=9u32 {
            let budget = full.mul_f64(f64::from(step) * 0.1);
            let t0 = Instant::now();
            s.set_interrupt(Some(Interrupt::at(t0 + budget)));
            let st = s.factor(&m, None);
            let took = t0.elapsed();
            if matches!(st, FactorStatus::Success) {
                continue; // this run beat its deadline
            }
            let stage = expect_interrupted(&st);
            // The overshoot is at most one panel plus scheduling noise.
            // The first 64-column panel carries a trailing update of about
            // 64 * nb^2 of the front's nb^3 / 3 flops, i.e. ~192 / nb of
            // the run: ~13% in release (nb = 1500), ~43% in debug
            // (nb = 450). Allow twice that plus a tenth of a run.
            let panel_share = (192.0 / nb as f64).min(1.0);
            let allowance = full.mul_f64(2.0 * panel_share + 0.1);
            assert!(
                took < budget + allowance,
                "stopped at {took:?}, deadline {budget:?}, allowance \
                 {allowance:?}, full run {full:?} (parallel={parallel}, \
                 stage {stage})"
            );
            if stage == "numeric_front" {
                landed = true;
                break;
            }
        }
        assert!(
            landed,
            "no deadline in the sweep was caught inside the root front, so \
             the panel poll was never exercised (parallel={parallel}, full \
             run {full:?})"
        );

        s.set_interrupt(None);
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
    }
}

/// The opt-in ordering race (#203) runs its probes with this interrupt.
/// An interrupted race measured nothing, so it must not record a result
/// (which would stop it from ever running for this pattern).
#[test]
fn interrupted_race_is_not_recorded() {
    let (m, inertia) = arrow(2, 30, 20);
    let mut s = Solver::new()
        .with_ordering_race(vec![
            feral::symbolic::OrderingMethod::Amd,
            feral::symbolic::OrderingMethod::Amf,
        ])
        .with_interrupt(Some(Interrupt::at(Instant::now() - Duration::from_secs(1))));
    expect_interrupted(&s.factor(&m, None));
    assert!(
        s.last_race().is_none(),
        "an interrupted race is not a result"
    );
    s.set_interrupt(None);
    assert!(matches!(s.factor(&m, None), FactorStatus::Success));
    assert_eq!(s.inertia(), Some(&inertia));
    assert!(s.last_race().is_some(), "the race runs once disarmed");
}
