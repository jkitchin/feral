//! Stateful linear-solver handle (`Solver`) for the POUNCE IPM
//! integration. Mirrors Ipopt's `SymLinearSolver` contract: factor →
//! check inertia → escalate quality → re-factor.
//!
//! The free functions in `factorize` / `solve` remain the primary
//! entry points; this is a thin coordinator that owns persistent
//! quality-escalation state and a cached `SymbolicFactorization`
//! for refactor-on-same-pattern reuse.
//!
//! See `dev/research/pounce-integration-interface.md` and
//! `dev/plans/pounce-integration-interface.md`.

use crate::error::FeralError;
use crate::inertia::Inertia;
use crate::numeric::condition::estimate_condition_1norm;
use crate::numeric::factorize::{
    factorize_multifrontal_parallel_with_workspace, factorize_multifrontal_with_workspace,
    EarlyAssembly, FactorWorkspace, InputPattern, NumericParams, ProfileReport, Profiler,
    SparseFactors,
};
use crate::numeric::reanalysis::{
    cheaper_by_margin, cost_ratio_fires, effective, is_probe_index, pick, probes_allowed,
    AnalysisOrigin, DeclineReason, Measure, ReanalysisEvent, ReanalysisPolicy, ReanalysisReport,
    ReanalysisState, StoredAnalysis, TrialOutcome,
};
use crate::numeric::solve::{
    solve_sparse, solve_sparse_into, solve_sparse_many, solve_sparse_many_into,
    solve_sparse_many_refined_into, solve_sparse_refined_auto_into, RefineOptions,
    SolveManyWorkspace, BLAS3_REFINE_THRESHOLD,
};
use crate::scaling::{
    mc64_value_bound_passes, pick_scaling_strategy, precompute_mc64_validity, Mc64CacheValidity,
    ScalingStrategy,
};
use crate::sparse::csc::CscMatrix;
use crate::symbolic::supernode::SupernodeParams;
use crate::symbolic::{
    symbolic_factorize_with_method, OrderingMethod, SymbolicFactorization, SymbolicProfileReport,
    SymbolicProfiler,
};
use std::sync::{Arc, Mutex};

/// Snapshot of per-`factor()` diagnostic state for issue #52
/// (opt-in instrumentation). Phase A surface — every field is read
/// off state `Solver` already maintains, so producing this snapshot
/// is O(1) work and the live code path that updates it costs two
/// integer writes per `factor()` regardless of whether any caller
/// ever reads it.
///
/// `None` returned by [`Solver::last_factor_stats`] until the first
/// `factor()` call that ends with a stored factor (`Success`,
/// `Singular`-with-partial, or `WrongInertia`). Hard failures
/// (`FatalError`, `Err(NumericallyRankDeficient)`) clear the
/// snapshot alongside the existing `last_factors` / `last_inertia`
/// reset, so a stale stats blob cannot survive a failed retry.
/// What the adaptive routing actually chose for a factorization
/// (issue #205).
///
/// `OrderingMethod::Auto` and `OrderingPreprocess::Auto` pick a concrete
/// method from pattern features, and before this existed a caller knew
/// the fill it got but not which ordering produced it. A routing change
/// is invisible in every other number — fill, time and inertia can all
/// move for a routing reason and read as a numeric one, or stay put
/// while the route silently changes — so it gets reported on every
/// factorization rather than only profiled ones.
///
/// The `requested` / `used` pair is the load-bearing part: it separates
/// "I asked for AMD and got AMD" from "I asked for `Auto` and got
/// whatever today's heuristics chose". `used` is always a concrete
/// method; it is never `Auto` or `AutoRace`.
///
/// This is the ordering counterpart to
/// [`crate::scaling::ScalingInfo`], which already did the same job for
/// `ScalingStrategy::Auto`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderingInfo {
    /// The method the caller configured, verbatim — including the
    /// `Auto` / `AutoRace` sentinels.
    pub requested: OrderingMethod,
    /// The concrete method the analysis actually ran. Never a sentinel.
    ///
    /// Requesting this method directly must reproduce the same factor;
    /// `tests/issue205_ordering_info.rs` pins that, so the field is a
    /// falsifiable claim rather than a label.
    pub used: OrderingMethod,
    /// The resolved ordering preprocessor. Never
    /// [`OrderingPreprocess::Auto`].
    pub preprocess: crate::symbolic::OrderingPreprocess,
    /// True when ordering escalation fired for this pattern — the
    /// "routed, then re-routed after observing pivot growth" case, the
    /// same shape as `ScalingInfo`'s MC64-fallback variant.
    pub escalated: bool,
    /// True when this factorization reused a cached symbolic analysis
    /// rather than running a new one. Mirrors
    /// [`FactorStats::pattern_reused`]; repeated here so a caller
    /// logging `ordering_info` alone can tell a fresh routing decision
    /// from a replayed one.
    pub pattern_reused: bool,
    /// Supernodes in the elimination tree — cheap, already computed,
    /// and usually the first thing you want when explaining a fill
    /// number.
    pub n_supernodes: usize,
    /// Rows in the largest frontal matrix.
    pub max_front_rows: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorStats {
    /// `CscMatrix::nnz()` of the matrix passed to `factor()`.
    pub nnz_a: usize,
    /// `SparseFactors::factor_nnz()` — nnz of the stored `L` factor.
    pub nnz_l: usize,
    /// `nnz_l / nnz_a`. Quick fill-in proxy; values < 10 on KKT-style
    /// systems indicate a healthy ordering.
    pub fill_ratio: f64,
    /// Inertia of the factored matrix. Mirrors [`Solver::inertia`].
    pub inertia: Inertia,
    /// Minimum `|pivot|` over eliminated 1×1 / 2×2 blocks. Mirrors
    /// [`Solver::min_pivot_magnitude`].
    pub min_abs_pivot: f64,
    /// Maximum `|pivot|`. Mirrors [`Solver::max_pivot_magnitude`].
    pub max_abs_pivot: f64,
    /// `true` iff this `factor()` reused the cached symbolic
    /// factorisation (the previous factor's pattern fingerprint
    /// matched the current matrix). The first `factor()` on a
    /// fresh `Solver`, and the first `factor()` after a pattern
    /// change, both report `false`.
    pub pattern_reused: bool,
    /// Scaling outcome of the numeric phase. Mirrors
    /// [`Solver::scaling_info`].
    pub scaling_info: crate::scaling::ScalingInfo,
    /// Which ordering the adaptive routing actually chose (issue #205).
    /// The counterpart to `scaling_info`, for `OrderingMethod::Auto`.
    pub ordering_info: OrderingInfo,
    /// MUMPS `INFO(25)` / NBTINYW equivalent: count of pivots that
    /// were statically perturbed to `sign(d)·floor` during this
    /// factor() call, summed across all supernodes. Counts both 1×1
    /// (`perturb_to_floor`) and 2×2 (`perturb_2x2_to_floor`) events.
    /// Diagnostic only — does not affect inertia or solve behavior,
    /// and is not gated on by any acceptance check. Mirrors
    /// [`SparseFactors::n_tiny`](crate::numeric::factorize::SparseFactors::n_tiny).
    pub n_tiny: usize,
    /// Number of non-root supernodes factored under the cascade-break
    /// trigger: their delay budget was exceeded, so any threshold-failing
    /// pivot in them was perturbed or accepted in place rather than
    /// delayed. Set from the budget alone, so nonzero means the
    /// `|L| <= 1/u` growth bound *may* not cover the whole factor. Read it
    /// together with `n_tiny` and `n_threshold_fail_accepts`, which count
    /// the pivots that actually escaped the bound. Mirrors
    /// [`SparseFactors::n_cascade_break_nodes`](crate::numeric::factorize::SparseFactors::n_cascade_break_nodes).
    /// Issue #213.
    pub n_cascade_break_nodes: usize,
    /// Subset of `n_cascade_break_nodes` triggered only by the issue
    /// #221 delay-chain backstop (the node's own #215 delay budget was
    /// not exceeded). Mirrors
    /// [`SparseFactors::n_cascade_break_chain_nodes`](crate::numeric::factorize::SparseFactors::n_cascade_break_chain_nodes).
    pub n_cascade_break_chain_nodes: usize,
    /// Number of 1×1 pivots that failed the threshold test and were
    /// accepted with their value unchanged because their front could not
    /// delay (root or cascade-break fronts), so their L column is not
    /// bounded by `1/u`. Root fronts accept such pivots by design, so a
    /// small count is normal; a factor where this is nonzero *and*
    /// `n_cascade_break_nodes > 0` is the issue #213 pattern, and a caller
    /// that reads inertia (e.g. an IPM inertia correction) may want to
    /// refactor with a different ordering or larger `nemin` rather than
    /// trust it. Mirrors
    /// [`SparseFactors::n_threshold_fail_accepts`](crate::numeric::factorize::SparseFactors::n_threshold_fail_accepts).
    pub n_threshold_fail_accepts: usize,
    /// Largest realized multiplier `max |L_ij|`. With `n_tiny == 0` and
    /// `n_threshold_fail_accepts == 0`, `1 / max_abs_l` is the largest
    /// pivot threshold this factor already satisfies, whatever threshold
    /// it was computed with. Mirrors
    /// [`SparseFactors::max_abs_l`](crate::numeric::factorize::SparseFactors::max_abs_l).
    pub max_abs_l: f64,
    /// Dense-front work the cached analysis predicts,
    /// [`crate::symbolic::predicted_front_flops`]: `Σ F(ncol, nrow)` over
    /// supernodes with `F(c, r) = Σ_{k<c} (r − k)²`. Exact integer.
    /// Issue #227.
    pub predicted_flops: u128,
    /// Dense-front work this factor actually did,
    /// [`SparseFactors::actual_front_flops`]: the same sum over the
    /// stored fronts' `(nelim, nrow)`, so delayed pivots count where they
    /// were eliminated. `actual_flops / predicted_flops` is how stale the
    /// analysis is for these values. Exact integer, identical across
    /// thread counts. Issue #227.
    pub actual_flops: u128,
    /// `true` iff this `factor()` adopted a different symbolic analysis
    /// under [`ReanalysisPolicy`] (issue #227). `pattern_reused` stays
    /// `true` on such a call: the pattern was reused, the analysis was
    /// replaced. Always `false` under the default `Never`.
    pub reanalysed: bool,
    /// Analyses adopted by the re-analysis policy on this pattern so far
    /// (issue #227). Always `0` under `Never`.
    pub reanalysis_count: u32,
}

impl FactorStats {
    /// Number of pivots whose sign the factor could not resolve: pivots
    /// at or below the perturbation floor that were set to `sign(d)·floor`
    /// (`n_tiny`). Their `sign(d)` may be round-off, so when this is
    /// nonzero the reported inertia is not guaranteed and can be off by
    /// as much as this count. An IPM that drives inertia correction from
    /// the count should treat a nonzero value as "inertia unknown". Zero
    /// means no pivot was floored; the inertia then follows from the
    /// computed pivots, as in any threshold-pivoting LDLᵀ. Under the
    /// default parameters only cascade-break fronts floor pivots (the
    /// issue #38 static-pivot floor is opt-in). Issue #215.
    pub fn inertia_uncertain(&self) -> usize {
        self.n_tiny
    }
}

/// Result of a single `Solver::factor` attempt.
#[derive(Debug)]
pub enum FactorStatus {
    /// Factorization succeeded. If `check_inertia` was supplied, the
    /// actual inertia matched.
    Success,
    /// Numerically singular: factor encountered a zero pivot under
    /// `ZeroPivotAction::Fail`, or scaling reported `PartialSingular`.
    Singular,
    /// Inertia was checked and disagreed with the expected count.
    /// The factor is still stored — `solve()` may proceed.
    WrongInertia { actual: Inertia, expected: Inertia },
    /// Unrecoverable error (dimension mismatch, alloc failure,
    /// symbolic-analysis failure).
    FatalError(FeralError),
}

/// Quality-escalation state. Mirrors Ipopt's two-stage
/// `IncreaseQuality` (scaling, then pivot threshold).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityLevel {
    /// Factory defaults; no escalation has fired yet.
    Baseline,
    /// Stage-1 fired: scaling flipped from `Identity` to `InfNorm`.
    ScalingEnabled,
    /// Stage-2 fired one or more times: pivot threshold raised.
    PivotRaised,
    /// Both stages exhausted; `pivot_threshold` is at `pivtol_max`.
    Exhausted,
}

/// How far a stored factor is from satisfying a pivot threshold, as
/// [`Solver::increase_quality`] judges it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FactorStability {
    /// Pivots floored to `±floor` (`n_tiny`): the factor is of a perturbed
    /// matrix, whatever the threshold.
    n_tiny: usize,
    /// Pivots that failed the threshold and were accepted unchanged
    /// (`n_threshold_fail_accepts`). Relative to the threshold the factor
    /// was computed with; their growth is part of `max_abs_l`.
    n_forced: usize,
    /// Realized `max |L_ij|` ([`SparseFactors::max_abs_l`]).
    max_abs_l: f64,
    /// Pivots counted as zero eigenvalues
    /// ([`SparseFactors::n_zero_pivots`]). `ForceAccept`, the default for
    /// root fronts, zeroes a pivot it cannot take and counts it only here,
    /// so without this field a factor with exact-zero pivots looked
    /// admissible.
    n_zero: usize,
}

impl FactorStability {
    fn of(factors: &SparseFactors) -> Self {
        Self {
            n_tiny: factors.n_tiny(),
            n_forced: factors.n_threshold_fail_accepts(),
            max_abs_l: factors.max_abs_l(),
            n_zero: factors.n_zero_pivots(),
        }
    }

    /// Every pivot of the factor passes threshold `u`: none was floored,
    /// forced or zeroed, and every multiplier satisfies `|L| <= 1/u`.
    /// A factor with a zero pivot is never admissible: a raised threshold
    /// may take that column as part of a 2×2 or after other pivots, and a
    /// genuinely singular matrix keeps its zero pivots at every rung, so
    /// the ladder is then left to the caller's other remedies.
    fn admissible_at(&self, u: f64) -> bool {
        self.n_tiny == 0 && self.n_forced == 0 && self.n_zero == 0 && self.max_abs_l * u <= 1.0
    }

    /// Pivots the factor gave up on: floored, zeroed, or accepted below
    /// the threshold. A pivot that moves between these counts from one
    /// factor to the next is not a change.
    fn n_given_up(&self) -> usize {
        self.n_tiny + self.n_zero + self.n_forced
    }

    /// The factor computed at the raised threshold `u` is worse than the
    /// factor that prompted the raise: it gave up on more pivots, or its
    /// growth both breaks the raised bound `1/u` and exceeds the growth
    /// before. A forced accept at the raised threshold is a pivot the rung
    /// could not place within its own bound, so more of them means the
    /// rung did not deliver what it asked for, whatever happened to the
    /// growth elsewhere (brainpc1: 0 → 2 forced at 1e-6 with `max |L|`
    /// down 100×, then three more rungs that changed nothing). A genuinely
    /// singular matrix has the same zero count at every rung, so it is not
    /// worse.
    fn worse_than(&self, before: &Self, u: f64) -> bool {
        self.n_given_up() > before.n_given_up()
            || (self.max_abs_l * u > 1.0 && self.max_abs_l > before.max_abs_l)
    }
}

/// Structural fingerprint used to detect when the cached
/// `SymbolicFactorization` is stale. Two genuinely identical
/// patterns produce the same fingerprint by construction; the
/// `structural_hash` field hashes both `col_ptr` and `row_idx`
/// so two matrices that share `n` and `nnz` but differ in
/// per-column degree distribution or per-column row indices
/// fingerprint differently.
///
/// Hash collisions between distinct patterns are mathematically
/// possible but cryptographically improbable (`u64` SipHash via
/// `DefaultHasher`). The IPM use case never relies on this:
/// successive iterates have *byte-identical* `col_ptr` / `row_idx`,
/// so the equality test fires before any hash collision could
/// matter. The structural hash is a defensive measure for
/// general callers who might hand `Solver` two structurally
/// distinct matrices that happen to share `(n, nnz)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PatternFingerprint {
    n: usize,
    nnz: usize,
    structural_hash: u64,
}

/// Index of the first non-finite (`±∞` / NaN) entry, if any.
///
/// Issue #237: the plain early-exit loop does not vectorize; this scans
/// fixed-size chunks with a branch-free OR reduction over the exponent
/// bits (all-ones exponent ⇔ non-finite) and only walks a chunk entry by
/// entry once it is known to hold a bad value, so the index reported is
/// the same as the early-exit loop's.
pub(crate) fn first_non_finite(values: &[f64]) -> Option<usize> {
    const CHUNK: usize = 1024;
    const EXP: u64 = 0x7ff0_0000_0000_0000;
    for (c, chunk) in values.chunks(CHUNK).enumerate() {
        let bad = chunk
            .iter()
            .fold(false, |acc, v| acc | ((v.to_bits() & EXP) == EXP));
        if bad {
            return chunk
                .iter()
                .position(|v| !v.is_finite())
                .map(|i| c * CHUNK + i);
        }
    }
    None
}

impl PatternFingerprint {
    fn of(matrix: &CscMatrix) -> Self {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        matrix.col_ptr.hash(&mut h);
        matrix.row_idx.hash(&mut h);
        Self {
            n: matrix.n,
            nnz: matrix.row_idx.len(),
            structural_hash: h.finish(),
        }
    }
}

/// Issue #237 / #202: opt-in reuse of a computed `InfNorm`
/// (Knight–Ruiz ∞-norm) scaling vector across same-pattern
/// factorizations. See [`Solver::with_infnorm_reuse`].
///
/// Reuse never changes inertia (`D·A·D` has the inertia of `A` for any
/// positive diagonal `D`); it can change pivot choices and the residual
/// before refinement, which is why it is opt-in and guarded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfNormReuse {
    /// Consecutive factorizations that may reuse one computed vector
    /// before a fresh computation is forced. `0` never reuses.
    pub max_age: usize,
    /// Guard, `>= 1`: a cached vector `d` is reused only if every nonzero
    /// row of `D·A·D` (current values) has ∞-norm in
    /// `[1/max_row_ratio, max_row_ratio]`. Checked with one
    /// equilibration pass, about a tenth of a fresh computation. A fresh
    /// computation leaves rows within a few percent of 1.
    /// `f64::INFINITY` disables the guard.
    pub max_row_ratio: f64,
}

impl Default for InfNormReuse {
    /// `max_age = 5`, `max_row_ratio = 2.0`: recompute at least every
    /// sixth factorization, and whenever any row of the reused scaling
    /// is off by more than a factor of 2.
    fn default() -> Self {
        Self {
            max_age: 5,
            max_row_ratio: 2.0,
        }
    }
}

/// Issue #237: the cached `InfNorm` vector behind [`InfNormReuse`].
struct InfNormCache {
    /// Pattern the vector was computed for.
    fingerprint: PatternFingerprint,
    /// User-order scaling vector from the last fresh computation.
    scaling: Vec<f64>,
    /// Reuses since that computation.
    age: usize,
}

/// Solver-scope value-bounded MC64 scaling cache (Track B2).
///
/// An IPM driver replays `factor()` on a bit-identical sparsity
/// pattern with drifting values. The MC64 Hungarian that produces
/// the scaling vector is pattern-dominated, so the iter-0 scaling
/// `D₀` is usually still good for iter N. This cache stores `D₀`
/// plus the baseline diagonal-dominance fingerprint; on each warm
/// `factor()` `mc64_value_bound_passes` decides reuse-vs-recompute
/// in O(nnz) without rerunning the Hungarian (~4 s on
/// `rocket_12800`). See `dev/plans/mc64-value-bounded-cache.md`.
///
/// Distinct from `SymbolicFactorization::cached_mc64`, the one-shot
/// post-symbolic cache that is still cleared after every factor for
/// issue #38 — this lives at `Solver` scope and is gated, so reusing
/// it cannot reintroduce the #38 inertia drift.
struct Mc64ScalingCache {
    /// Pattern this cache was built for. Reuse is rejected unless the
    /// current matrix fingerprints identically.
    fingerprint: PatternFingerprint,
    /// User-order MC64 scaling vector `D₀` from the cache-baseline
    /// factor. Injected as `ScalingStrategy::External` on a hit.
    scaling: Vec<f64>,
    /// Baseline diagonal-dominance fingerprint for the value bound.
    validity: Mc64CacheValidity,
}

/// Stateful linear-solver handle. Mirrors Ipopt `SymLinearSolver`.
///
/// Owns quality-escalation state and a cached `SymbolicFactorization`
/// so repeated `factor()` calls on structurally identical matrices
/// reuse the symbolic analysis. The β refactor (scaling moved from
/// symbolic to numeric phase) makes this cache reuse correct even
/// across stage-1 quality escalation.
/// One arm's outcome in an ordering race. See
/// [`Solver::with_ordering_race`].
#[derive(Debug, Clone, PartialEq)]
pub struct RaceArm {
    /// The ordering this arm ran.
    pub method: OrderingMethod,
    /// Wall time of a **steady-state** `factor()` for this arm — the
    /// arm's second factorization, with its symbolic analysis already
    /// cached. `None` if the arm failed.
    ///
    /// This, and not the first `factor()`, is what the race compares.
    /// The first call is dominated by the symbolic analysis, which an
    /// interior-point host pays once and then reuses across every
    /// iterate; ranking arms by it picks the ordering that is cheapest
    /// to *analyse* rather than the one that is cheapest to *use*. On
    /// the issue #203 matrix at n=224,646 that inverted the answer.
    pub factor_us: Option<u128>,
    /// Wall time of the arm's first `factor()`, which includes its
    /// symbolic analysis. Reported for cost accounting, not used for
    /// ranking.
    pub first_factor_us: Option<u128>,
    /// The inertia the arm reported, or `None` if it failed.
    pub inertia: Option<Inertia>,
    /// True for the arm the race adopted.
    pub winner: bool,
}

/// What an ordering race decided, for logging by the host.
#[derive(Debug, Clone, PartialEq)]
pub struct RaceResult {
    /// One entry per arm, in the order the caller listed them.
    pub arms: Vec<RaceArm>,
    /// Index into `arms` of the adopted arm, or `None` when the race
    /// declined (every arm failed, or the survivors disagreed on
    /// inertia — see [`Solver::with_ordering_race`]).
    pub winner: Option<usize>,
    /// True when two arms both succeeded and reported different
    /// inertias. The race declines to choose in that case: the
    /// disagreement is a correctness signal, not a timing question.
    pub inertia_disagreement: bool,
}

/// Pick the arm to adopt from `(time, inertia)` outcomes.
///
/// Pure so the policy can be tested without running a factorization.
/// Rules, in order:
///
/// 1. arms that failed (`None` time) are ignored;
/// 2. if no arm succeeded, decline (`None`);
/// 3. if two surviving arms report different inertias, decline — the
///    orderings disagree about the matrix, which is a correctness
///    question and not one a stopwatch should settle;
/// 4. otherwise take the fastest, **unless** it beats the runner-up by
///    less than `margin` (relative), in which case take the arm
///    earliest in the caller's list. Near-ties go to the caller's
///    stated preference rather than to timing noise.
fn pick_race_winner(
    outcomes: &[(Option<u128>, Option<Inertia>)],
    margin: f64,
) -> (Option<usize>, bool) {
    let live: Vec<usize> = (0..outcomes.len())
        .filter(|&i| outcomes[i].0.is_some())
        .collect();
    if live.is_empty() {
        return (None, false);
    }
    let mut disagree = false;
    let mut seen: Option<&Inertia> = None;
    for &i in &live {
        if let Some(inr) = outcomes[i].1.as_ref() {
            match seen {
                Some(prev) if prev != inr => disagree = true,
                None => seen = Some(inr),
                _ => {}
            }
        }
    }
    if disagree {
        return (None, true);
    }
    let us = |i: usize| outcomes[i].0.unwrap_or(u128::MAX) as f64;
    let best = *live
        .iter()
        .min_by(|&&a, &&b| us(a).total_cmp(&us(b)))
        .unwrap_or(&live[0]);
    // Everything within `margin` of the best is a tie; among ties the
    // caller's ordering of `arms` breaks it.
    let cutoff = us(best) * (1.0 + margin);
    let winner = live
        .iter()
        .copied()
        .find(|&i| us(i) <= cutoff)
        .unwrap_or(best);
    (Some(winner), false)
}

pub struct Solver {
    numeric_params: NumericParams,
    snode_params: SupernodeParams,
    pivtol_max: f64,
    quality_level: QualityLevel,
    /// `pivot_threshold` before the first stage-2 bump, where an undone
    /// ladder returns to.
    ladder_start: Option<f64>,
    /// Stability of the factor that prompted the most recent stage-2
    /// bump. The next `increase_quality` call consumes it to judge that
    /// bump, so a rung is judged once, against the factor that prompted it.
    rung_before: Option<FactorStability>,
    last_symbolic: Option<SymbolicFactorization>,
    last_factors: Option<SparseFactors>,
    last_inertia: Option<Inertia>,
    last_pattern_fingerprint: Option<PatternFingerprint>,
    /// The exact `(col_ptr, row_idx)` of the pattern the cached symbolic was
    /// built for, kept in lockstep with `last_pattern_fingerprint`. The
    /// fingerprint is only a `u64` hash, so a collision between two distinct
    /// patterns sharing `(n, nnz)` would silently reuse a stale symbolic —
    /// its `perm` scatters the new values into fronts whose `row_map` lookups
    /// miss, dropping entries and corrupting the factor/inertia with no error.
    /// The exact `O(n + nnz)` compare on a fingerprint hit forecloses that
    /// (issue #121), mirroring the permute-cache's REG-1 stored-pattern rule.
    ///
    /// Shared with the workspace's permute cache, so the pattern is held once
    /// (issue #268).
    last_pattern: Option<Arc<InputPattern>>,
    /// Diagnostic counter: number of times `symbolic_factorize` was
    /// called from this `Solver`. Used by integration tests to
    /// verify the cache-reuse property and by future telemetry.
    symbolic_call_count: usize,
    /// Diagnostic counter: number of `factor()` calls whose
    /// resulting `ScalingInfo` was `Mc64FallbackToInfnorm`. Issue #24:
    /// surfaces the previously-silent MC64 → InfNorm fallback so
    /// IPM drivers can warn / log a structured diagnostic without
    /// reaching into per-factor state. Increments once per
    /// `factor()` that fell back; resets on `Solver::new()`.
    mc64_fallback_count: usize,
    /// Issue #65: count of `factor()` calls whose `Auto`-resolved
    /// (non-MC64) scaling force-accepted zero pivots and were re-run
    /// with `Mc64Symmetric`, which strictly reduced the zero count and
    /// was adopted. Each such call recovers a (near-)full-rank inertia
    /// that the InfNorm/Identity path mis-reported as singular. Mirrors
    /// `mc64_fallback_count`'s diagnostic role; resets on `Solver::new()`.
    mc64_scaling_fallback_count: usize,
    /// N4 (`dev/research/repo-review-2026-06-09.md`): count of `factor()`
    /// calls that actually *ran* the issue-#65 MC64 retry factorization
    /// (whether or not it was adopted). Distinct from
    /// `mc64_scaling_fallback_count`, which counts only adoptions. Exposed
    /// so callers — and the N4 regression test — can observe that a
    /// genuinely-singular pattern does not re-pay the full Hungarian +
    /// second factorization on every subsequent `factor()`. The
    /// `mc64_retry_not_adopted` latch below caps this at one per pattern
    /// on the non-adoption path. Resets on `Solver::new()`.
    mc64_retry_attempts: usize,
    /// N4: per-pattern latch. Set once the issue-#65 MC64 retry ran and was
    /// *not* adopted (the matrix is genuinely singular — MC64 cannot change
    /// rank, so the strict-zero-improvement gate failed). While set, the
    /// retry gate is skipped, so a singular pattern factored repeatedly
    /// (e.g. an IPM that never regularizes) pays the wasted second
    /// factorization once, not once per call. Cleared on pattern change
    /// alongside `auto_picked_strategy`. The *adoption* path self-latches
    /// without this flag: adoption pins `auto_picked_strategy` and
    /// `effective_params.scaling` to `Mc64Symmetric`, which the gate's
    /// `!matches!(..Mc64Symmetric)` clause already suppresses.
    ///
    /// Tradeoff (interacts with the inertia hard rule; see `dev/decisions.md`
    /// 2026-06-11): this latch is keyed on the *pattern*, but MC64 acts on
    /// *values*. A pattern singular at iterate `k` (retry not adopted, latch
    /// set) that becomes MC64-rescuable at `k+1` on the *same pattern with
    /// different values* has its retry suppressed — reporting unrescued inertia
    /// where the pre-latch code recovered. Bounded: MC64 cannot change rank, so
    /// a *structurally* rank-deficient KKT (the issue-#43 routine case this was
    /// built for) is exactly safe; the residual risk is a *numerically*-only
    /// singular iterate. If ever seen to violate the inertia gate, make the
    /// latch values-aware rather than remove it.
    mc64_retry_not_adopted: bool,
    /// Pooled scratch for the numeric phase. Retained across
    /// `factor` calls so IPM-style re-factorizations (same
    /// pattern, new values; or bumped pivot threshold) do not
    /// re-allocate per-supernode buffers. Cleared to a
    /// well-defined initial state on every
    /// `factorize_multifrontal_with_workspace` entry, so stale
    /// data cannot leak between factor attempts.
    workspace: FactorWorkspace,
    /// Route `factor()` through the rayon-parallel multifrontal
    /// driver when `true`. Defaults to whether the platform reports
    /// more than one usable hardware thread — see
    /// [`Solver::default_use_parallel`] and issue #154; on ordinary
    /// multi-core native hosts that is `true`. The parallel driver is
    /// bit-exact with the sequential supernodal driver and falls
    /// through to the sequential path via
    /// `should_parallelize_assembly` when the supernode count is
    /// below `N_PAR_MIN`, so default-on does not regress small-
    /// problem latency. See issue #7.
    use_parallel: bool,
    /// Issue #249: `true` when the most recent `factor` ran the
    /// sequential driver although `use_parallel` is on, because
    /// `WorkEstimate::peak_bytes_parallel` exceeded `max_factor_bytes`
    /// while the sequential prediction fitted.
    budget_forced_sequential: bool,
    /// Worker count for `parallel_pool` requested through
    /// [`Solver::with_num_threads`]; 0 means "derive it" (see
    /// `pool_num_threads`).
    num_threads: usize,
    /// Lazily-built rayon `ThreadPool` reused across every
    /// `factor()` call that dispatches the parallel multifrontal
    /// driver. `None` until first parallel-fire; once built, the
    /// pool's worker threads persist for the `Solver`'s lifetime
    /// (or until `Drop`).
    ///
    /// Reusing the pool eliminates the per-call thread-spawn and
    /// initial cv-wait-wakeup cost that issue #19 flagged at 53%
    /// sys time on `robot_1600`. Once warm, the workers stay
    /// parked between calls and resume on the next `install`
    /// without re-entering the kernel scheduler for each new task.
    ///
    /// Thread count: `num_threads` when non-zero, else
    /// `pool_num_threads()` at first build — the
    /// `RAYON_NUM_THREADS` override if set and parseable, else
    /// `available_parallelism()`, else 1. This mirrors rayon's own
    /// default without calling `rayon::current_num_threads()`, which
    /// would initialize the *global* registry as a side effect
    /// (issue #154). Wrapped in `Arc` so `install` can run inside
    /// the same `&mut self` borrow that touches `numeric_params`
    /// and `workspace` — `install` only needs `&ThreadPool`.
    parallel_pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    /// Fill-reducing ordering method passed to every
    /// `symbolic_factorize_with_method` call this `Solver` issues.
    /// Default `OrderingMethod::Auto` — the same dispatcher
    /// `symbolic_factorize` uses, so unconfigured `Solver`s match
    /// the free-function default exactly. Library consumers override
    /// via `with_ordering` to experimentally try ND on banded /
    /// 1D-banded KKTs (#33 suggested action §3, supernode-shape
    /// thesis).
    ordering: OrderingMethod,
    /// Candidate orderings for the measured race (issue #203). Empty
    /// disables it, which is the default; fewer than two entries is a
    /// no-op. See [`Solver::with_ordering_race`].
    race_arms: Vec<OrderingMethod>,
    /// Relative margin inside which two arms count as tied. Default
    /// 0.05.
    race_margin: f64,
    /// Outcome of the race for the currently cached pattern. `Some`
    /// means the race has already run for this pattern and must not
    /// run again; cleared with the symbolic cache on a pattern miss.
    race_result: Option<RaceResult>,
    /// Issue #102 follow-up: pivot-growth ceiling above which `factor()`
    /// escalates the ordering. When `OrderingPreprocess::Auto` dropped an
    /// available `LdltCompress` (predicate fired but the fill verify chose
    /// `None`), a factor whose pivot growth `max|piv|/min|piv|` exceeds this
    /// bound is numerically inadequate (the MC64 matching `LdltCompress`
    /// provides was needed) — feral re-factors with `LdltCompress`. `None`
    /// disables. Default sits in the measured gap between healthy
    /// (≤7.5e19: qap15, cont5 early) and broken (4.1e32: cont5 late).
    ordering_escalation_growth: Option<f64>,
    /// Runtime latch: once a factor on this pattern has escalated to
    /// `LdltCompress` (above), every subsequent factor on the same pattern
    /// forces `LdltCompress` directly (no re-probe). Reset on pattern change.
    ordering_escalated: bool,
    /// Warm cascade-break auto-arm threshold. `Some(β)` means: at the
    /// start of `factor()`, if the previous factor on this pattern
    /// generated a supernode with `n_delayed_in >= β·n`, locally set
    /// `cascade_break_ratio = 0.5` and `cascade_break_eps = DEFAULT_CASCADE_BREAK_EPS` (1e-14)
    /// for this call. `None` (default) disables the auto-arm.
    ///
    /// Symbolic-time auto-arm was disproved on 2026-05-17 (see
    /// `dev/research/warm-state-cascade-amplification-2026-05-17.md`
    /// step 3): the cascade is a runtime property of delayed pivots,
    /// not a pattern property. Warm auto-arm pays the cost on the
    /// first factor and rescues iter 2+ on the same pattern.
    auto_cascade_break_beta: Option<f64>,
    /// Maximum per-supernode `n_delayed_in` observed in the previous
    /// `factor()` call. Reset to `None` on pattern change.
    prev_max_n_delayed_in: Option<usize>,
    /// Latch: once the warm auto-arm has fired on this pattern,
    /// stay armed for every subsequent factor on the same pattern.
    /// Reset to `false` on pattern change. Without latching the
    /// trigger fires once, suppresses the cascade so the next factor
    /// sees small delays, and disarms — letting a fresh cascade hit
    /// next iter. With latching we pay the CB cost permanently after
    /// the first observed cascade rather than oscillating.
    auto_arm_latched: bool,
    /// Track B2 master switch for the value-bounded MC64 scaling
    /// cache. Default `true`; flip off with `with_mc64_cache(false)`
    /// for tests/probes that need every factor to recompute scaling
    /// from scratch. When `false`, `mc64_scaling_cache` stays `None`.
    mc64_cache_enabled: bool,
    /// Solver-scope value-bounded MC64 scaling cache. `Some` only
    /// after a factor on the current pattern ran the MC64 Hungarian
    /// to completion (see the `mc64_ran` gate in `factor()` — a bare
    /// `ScalingInfo::Applied` is *not* sufficient, since InfNorm and
    /// External also report it; issue #49). Cleared on pattern
    /// change. See [`Mc64ScalingCache`].
    mc64_scaling_cache: Option<Mc64ScalingCache>,
    /// Diagnostic counter: number of `factor()` calls that reused
    /// the value-bounded MC64 scaling cache. Exposed via
    /// [`Solver::mc64_cache_hit_count`].
    mc64_cache_hit_count: usize,
    /// Issue #237: opt-in `InfNorm` reuse policy; `None` (default)
    /// recomputes on every factorization.
    infnorm_reuse: Option<InfNormReuse>,
    /// Issue #237: cached `InfNorm` vector; `Some` only with
    /// `infnorm_reuse` set and after a fresh `InfNorm` factorization on
    /// the current pattern. Cleared on pattern change.
    infnorm_cache: Option<InfNormCache>,
    /// Diagnostic counter: factorizations that reused the cached
    /// `InfNorm` vector. See [`Solver::infnorm_reuse_hit_count`].
    infnorm_reuse_hit_count: usize,
    /// Issue #51: sticky `Auto` scaling pick. When the configured
    /// scaling is `ScalingStrategy::Auto`, [`pick_scaling_strategy`] is
    /// consulted exactly *once* per pattern (on the first `factor()`
    /// after a fingerprint mismatch). The chosen concrete strategy is
    /// cached here and reused on every subsequent `factor()` call as
    /// long as the pattern is unchanged.
    ///
    /// Motivation: the picker is value-aware (issue #47 — it skips
    /// explicit-zero entries when judging slack-mass) and can flap
    /// between `Mc64Symmetric` and `InfNorm` across IPM iterations on
    /// the same matrix structure. On `powerflow22` factor_4 → factor_5
    /// this flap reran MC64 from scratch each iteration (~50 s),
    /// because the MC64 cache only populates on `Applied` from a real
    /// `Mc64Symmetric` resolution and the picker's value-driven
    /// rerouting kept toggling away. Sticking with the first concrete
    /// pick mirrors the MUMPS ICNTL(7) / SSIDS `options%ordering`
    /// pattern: structural choice once, numeric reuse every iter.
    ///
    /// Cleared on pattern change alongside [`Solver::mc64_scaling_cache`].
    auto_picked_strategy: Option<ScalingStrategy>,
    /// Issue #52: `nnz_a` of the matrix passed to the most recent
    /// `factor()` call that ended with a stored factor. `None`
    /// before the first such call and after any hard-failure
    /// `factor()`. Written unconditionally — Phase A of issue #52
    /// has no runtime gate (the cost of one `usize` write is
    /// cheaper than the gating check would be).
    last_nnz_a: Option<usize>,
    /// Issue #52: whether the most recent `factor()` reused the
    /// cached symbolic factorisation (pattern fingerprint matched
    /// the prior call's). Sampled at `factor()` entry, before the
    /// cache-miss invalidation block. `None` until the first
    /// `factor()` that stores a factor.
    last_pattern_reused: Option<bool>,
    /// Issue #52 (Phase B): user opt-in for the diagnostic
    /// profilers. Default `false`. Flipped on via
    /// [`Solver::with_profiling`]. When `false`, neither
    /// `last_profiler` nor `last_symbolic_profiler` is ever
    /// constructed, the [`NumericParams::profiler`] field stays
    /// `None`, and the existing zero-overhead `is_none()` gates in
    /// the multifrontal driver fire as before.
    profiling_enabled: bool,
    /// Issue #52 (Phase B): numeric-phase profiler from the most
    /// recent `factor()` call. `Some` only when
    /// `profiling_enabled = true` and a `factor()` has run since
    /// `with_profiling(true)` was set. Replaced (not appended to)
    /// on every `factor()` call so the report reflects a single
    /// invocation rather than accumulating across calls.
    last_profiler: Option<Arc<Mutex<Profiler>>>,
    /// Issue #52 (Phase B): symbolic-phase profiler from the most
    /// recent `factor()` that re-ran symbolic analysis (cache miss).
    /// Set to `None` on cache-hit factors so callers can disambiguate
    /// "symbolic phase skipped" from "symbolic phase ran but produced
    /// no data" — pinned by test `b3_symbolic_profile_report_only_on_cache_miss_factor`.
    last_symbolic_profiler: Option<Arc<Mutex<SymbolicProfiler>>>,
    /// Issue #227: when a cached value-dependent analysis may be replaced
    /// on the same pattern. Default [`ReanalysisPolicy::Never`].
    reanalysis: ReanalysisPolicy,
    /// Issue #227: per-pattern policy state (store of candidate analyses,
    /// trial budget, latches, last report). Reset on a pattern change.
    reanalysis_state: ReanalysisState,
}

impl Solver {
    /// Construct a `Solver` with default `NumericParams` and
    /// `SupernodeParams`, MA27-style `pivtol_max = 0.5`.
    pub fn new() -> Self {
        Self::with_params(NumericParams::default(), SupernodeParams::default())
    }

    /// Construct a `Solver` with explicit parameters.
    pub fn with_params(np: NumericParams, sn: SupernodeParams) -> Self {
        Self {
            numeric_params: np,
            snode_params: sn,
            pivtol_max: 0.5,
            quality_level: QualityLevel::Baseline,
            ladder_start: None,
            rung_before: None,
            last_symbolic: None,
            last_factors: None,
            last_inertia: None,
            last_pattern_fingerprint: None,
            last_pattern: None,
            symbolic_call_count: 0,
            mc64_fallback_count: 0,
            mc64_scaling_fallback_count: 0,
            mc64_retry_attempts: 0,
            mc64_retry_not_adopted: false,
            workspace: FactorWorkspace::new(),
            use_parallel: Self::default_use_parallel(),
            budget_forced_sequential: false,
            num_threads: 0,
            parallel_pool: None,
            race_arms: Vec::new(),
            race_margin: 0.05,
            race_result: None,
            ordering: OrderingMethod::Auto,
            ordering_escalation_growth: Some(1e24),
            ordering_escalated: false,
            auto_cascade_break_beta: None,
            prev_max_n_delayed_in: None,
            auto_arm_latched: false,
            mc64_cache_enabled: true,
            mc64_scaling_cache: None,
            mc64_cache_hit_count: 0,
            infnorm_reuse: None,
            infnorm_cache: None,
            infnorm_reuse_hit_count: 0,
            auto_picked_strategy: None,
            last_nnz_a: None,
            last_pattern_reused: None,
            profiling_enabled: false,
            last_profiler: None,
            last_symbolic_profiler: None,
            reanalysis: ReanalysisPolicy::Never,
            reanalysis_state: ReanalysisState::default(),
        }
    }

    /// The value `Solver::new()` / `Solver::with_params` give
    /// `use_parallel`: `true` iff the platform reports more than one
    /// usable hardware thread.
    ///
    /// Issue #154. The previous hardcoded `true` was wrong in a way
    /// the caller could not see on any host that cannot run threads:
    /// `factor()` would build a `ThreadPool` that either fails to
    /// spawn (`wasm32-wasip1`, where `available_parallelism` and
    /// `thread::spawn` are both `Unsupported`) or — on a
    /// threads-enabled wasm host whose worker pool has not been
    /// stood up — blocks waiting for workers that never arrive.
    /// Deriving the default means embedders no longer carry
    /// target-specific configuration for something the library can
    /// see for itself.
    ///
    /// `available_parallelism()` is deliberate: it is the only probe
    /// that answers this question *without* initializing rayon's
    /// global registry, which is the side effect we are avoiding. On
    /// Linux it honors `sched_getaffinity` and the cgroup CPU quota,
    /// so a container pinned to one CPU also defaults to sequential —
    /// correct on its own terms, since the parallel driver on one
    /// core is pure scheduling overhead.
    ///
    /// Two hosts get the "wrong" answer conservatively, and
    /// [`Solver::with_parallel(true)`](Solver::with_parallel) is the
    /// escape hatch for both: a correctly-initialized
    /// `wasm32-unknown-unknown` + wasm-bindgen-rayon page does have
    /// working threads but still reports `Err` here (std cannot see
    /// JS-side workers), and a single-CPU-quota host with
    /// `RAYON_NUM_THREADS` set high is being told something std
    /// cannot confirm. Both already require an explicit init step,
    /// and the failure mode they trade into is "slower than it could
    /// be" rather than "hangs".
    pub fn default_use_parallel() -> bool {
        std::thread::available_parallelism().is_ok_and(|n| n.get() > 1)
    }

    /// Worker count for the `Solver`-owned pool: `RAYON_NUM_THREADS`
    /// if set and parseable as a non-zero count, else
    /// `available_parallelism()`, else 1.
    ///
    /// This reproduces rayon's own default-thread-count rule rather
    /// than asking rayon for it. `rayon::current_num_threads()`
    /// answers the same question but initializes the global registry
    /// to do so — spawning a second set of workers we never use, and
    /// on a host that cannot spawn, failing inside rayon rather than
    /// at our own `build()` call where we can handle it (issue #154).
    fn pool_num_threads() -> usize {
        Self::pool_num_threads_from(
            std::env::var("RAYON_NUM_THREADS").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    }

    /// Pure core of [`Solver::pool_num_threads`], split out so the
    /// precedence rule is testable without mutating process-global
    /// environment state from a threaded test runner.
    fn pool_num_threads_from(rayon_num_threads: Option<&str>, hardware: Option<usize>) -> usize {
        rayon_num_threads
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .or(hardware)
            .unwrap_or(1)
            .max(1)
    }

    /// Build (lazily) the rayon `ThreadPool` that the parallel
    /// multifrontal driver will execute inside, and return an
    /// `Arc` to it. The pool is constructed on the first call and
    /// reused on every subsequent one — see the field doc on
    /// `parallel_pool` for the issue #19 motivation.
    ///
    /// On `ThreadPoolBuilder::build` failure the caller is given
    /// `None` and every dispatch site falls back to the *sequential*
    /// driver — never to the global rayon pool. `build()` fails
    /// whenever worker threads cannot be spawned: `wasm32-wasip1`
    /// (`spawn` is `Unsupported`), and ordinary Linux under thread
    /// exhaustion (`RLIMIT_NPROC`, cgroup `pids.max`). Both are
    /// precisely the situations where silently escalating to a
    /// second, global pool is least welcome — see issue #154 and
    /// compare #102's nested-rayon workspace-mutex self-deadlock.
    fn ensure_parallel_pool(&mut self) -> Option<std::sync::Arc<rayon::ThreadPool>> {
        if self.parallel_pool.is_none() {
            let n = match self.num_threads {
                0 => Self::pool_num_threads(),
                n => n,
            };
            match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
                Ok(pool) => {
                    self.parallel_pool = Some(std::sync::Arc::new(pool));
                }
                Err(_) => return None,
            }
        }
        self.parallel_pool.as_ref().map(std::sync::Arc::clone)
    }

    /// Toggle the rayon-parallel multifrontal driver. The default is
    /// derived from the platform — see
    /// [`Solver::default_use_parallel`] — and is `true` on an
    /// ordinary multi-core native host.
    ///
    /// Pass `false` to force the sequential supernodal driver (useful
    /// for determinism studies or single-threaded benchmarks). The
    /// two drivers are bit-exact equal on every supernode — flipping
    /// this only affects scheduling, not numerics.
    ///
    /// Pass `true` to force the parallel driver on a host whose
    /// threads std cannot see: a wasm-bindgen-rayon page that stood
    /// up its own worker pool, or a cgroup-pinned container where you
    /// have set `RAYON_NUM_THREADS` yourself. Note that the derived
    /// default deliberately does *not* consult `RAYON_NUM_THREADS` —
    /// that variable sizes the pool once we have decided to build
    /// one, and cannot vouch for threads existing. Forcing `true`
    /// where threads genuinely cannot be spawned is safe but wasted:
    /// pool construction fails and every dispatch falls back to the
    /// sequential driver.
    ///
    /// Memory: the parallel task-graph driver holds packed contribution
    /// blocks like the sequential one (issue #249), plus the blocks of
    /// finished subtree tasks waiting for their parent task and one
    /// workspace per worker; see `WorkEstimate::peak_bytes_parallel`. It
    /// ignores `NumericParams::early_assembly`, so
    /// `EarlyAssembly::WideParents` takes effect only where the sequential
    /// driver runs: with `false`, on a one-worker pool, or when the tree has too little task
    /// parallelism and the parallel entry point hands it to the
    /// sequential driver. A wide tree whose leaves are heavy enough to be
    /// tasks of their own keeps the classic memory profile under `true`.
    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.use_parallel = parallel;
        self
    }

    /// Set how many worker threads this `Solver`'s own pool has. `0` (the
    /// default) derives the count: `RAYON_NUM_THREADS` if set, else the
    /// hardware count. A non-zero count takes precedence over both, so two
    /// `Solver`s in one process can use different counts.
    ///
    /// The count covers everything the `Solver` runs in its pool: the
    /// factorization, the refined solves and the scaling sweeps. It
    /// changes scheduling only; factors and solutions are bit-identical
    /// at every count. The exception is a `max_factor_bytes` budget: the
    /// parallel driver's predicted peak grows with the count, so a larger
    /// one can send a factorization to the sequential driver (same
    /// factors, see `WorkEstimate::peak_bytes_parallel`).
    ///
    /// With [`with_parallel(false)`](Solver::with_parallel) the count is
    /// unused. A pool of one worker, requested or derived, runs the
    /// sequential drivers on that worker.
    pub fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.set_num_threads(num_threads);
        self
    }

    /// [`Solver::with_num_threads`] on an existing `Solver`. A different
    /// count drops the current pool, and the next `factor` builds the new
    /// one; the cached analysis and factors are kept. Solves before that
    /// next `factor` run in the calling thread.
    pub fn set_num_threads(&mut self, num_threads: usize) {
        if self.num_threads != num_threads {
            self.num_threads = num_threads;
            self.parallel_pool = None;
        }
    }

    /// Choose when the sequential drivers assemble children's contribution
    /// blocks into their parent's front. Default [`EarlyAssembly::Off`]
    /// holds every block until the parent is assembled;
    /// [`EarlyAssembly::WideParents`] assembles children into a wide
    /// parent's front as they finish, lowering peak memory on trees where
    /// one small front has many children, at a few percent of
    /// factorization time. Factors are bit-identical either way. Sets
    /// [`NumericParams::early_assembly`]; see there for the rule, and
    /// [`Solver::with_parallel`] for when the parallel task-graph driver
    /// runs instead and ignores it.
    pub fn with_early_assembly(mut self, mode: EarlyAssembly) -> Self {
        self.numeric_params.early_assembly = mode;
        self
    }

    /// Toggle the FMA opt-in dispatch on dense trailing-update and
    /// panel-update kernels. Default `false` keeps the bit-exact
    /// `*_nofma` path; pass `true` to dispatch through the FMA
    /// siblings (`schur_panel_minus_fma_strided*`,
    /// `axpy_minus_unroll4`, `axpy2_minus_unroll4`) for ~2x arithmetic
    /// throughput on aarch64 NEON and x86 V3 AVX2+FMA. Trade-off
    /// detailed on [`NumericParams::fma`].
    pub fn with_fma(mut self, fma: bool) -> Self {
        self.numeric_params.fma = fma;
        self
    }

    /// Set the pivot-growth ceiling for ordering escalation (issue #102
    /// follow-up), or `None` to disable it. When `OrderingPreprocess::Auto`
    /// drops an available `LdltCompress` on symbolic fill but the resulting
    /// factor has `max|piv|/min|piv|` above this bound, `factor()` re-factors
    /// with `LdltCompress` (the MC64 matching the near-singular pivots
    /// needed). Default `Some(1e24)`. Only affects `Auto`; an explicit
    /// `None`/`LdltCompress` preprocess request is respected as-is.
    pub fn with_ordering_escalation(mut self, growth_ceiling: Option<f64>) -> Self {
        self.ordering_escalation_growth = growth_ceiling;
        self
    }

    /// Opt into the FMA trailing-Schur kernels on **tall fronts only**
    /// (issue #99, Lever 3). Every front with at least `min_rows` rows
    /// (`nrow >= min_rows`) uses the single-rounding FMA kernels (~1.6×
    /// measured end-to-end on the synthetic qap15 stand-in, x86 V3);
    /// smaller fronts keep the bit-exact `*_nofma` path. This lets one
    /// factorization run the fast path on its throughput-dominant fronts
    /// while sensitive small KKT fronts — where FMA rounding can perturb
    /// Bunch-Kaufman pivot classification — stay on the reference
    /// kernels.
    ///
    /// The gate is on **rows**, not `nrow * ncol` area: real conic-KKT
    /// factorizations spend their time in *tall, thin* fronts (large
    /// `nrow`, small `ncol` — e.g. `2000 × 16`), which an area gate
    /// misses entirely. Unlike [`with_fma`](Self::with_fma)
    /// (all-or-nothing), this leaves small fronts bit-exact. It still
    /// changes cross-arch bit patterns on the gated fronts, so it is a
    /// deliberate opt-in. Inertia is preserved on well-conditioned
    /// fronts. A reasonable starting `min_rows` is `256`. See
    /// `dev/research/issue-99-dense-front-fma-gate.md`.
    pub fn with_fma_large_fronts(mut self, min_rows: usize) -> Self {
        // Written straight to `bk` — the params the dense front factor
        // reads — so no separate `NumericParams` field or funnel is
        // needed (contrast `with_fma`, kept separate for historical
        // reasons). Both multifrontal drivers pass `bk` per front.
        self.numeric_params.bk.fma_min_front_rows = Some(min_rows);
        self
    }

    /// Disable delayed pivoting. When `on = true`, every supernode
    /// runs as if it were the root: pivots failing the BK threshold
    /// or 2×2 Duff–Reid test are force-accepted in place via
    /// `ZeroPivotAction::ForceAccept` rather than being delayed up
    /// to the parent. FERAL analogue of MA57's `cntl[4]` static-
    /// pivoting fallback. Use only when iterative refinement is
    /// available to recover the lost accuracy on accepted small
    /// pivots — appropriate for IPM KKT systems where outer
    /// regularization (δ_c, δ_x) and refinement absorb the residual.
    pub fn with_static_pivoting(mut self, on: bool) -> Self {
        self.numeric_params.allow_delayed_pivots = !on;
        self
    }

    /// Adaptive cascade-break trigger. At any non-root supernode
    /// whose front is at least `ratio` delayed columns from below
    /// (`n_delayed_in / expanded_ncol >= ratio`), flip that one
    /// supernode to `may_delay = false` with a locally-overridden
    /// `ZeroPivotAction::ForceAccept` policy. Light-delay nodes
    /// keep SSIDS-style delayed pivoting; heavy-delay nodes absorb
    /// the perturbation rather than passing 10^4–10^5 delays into
    /// the root front.
    ///
    /// Pass `0.5` for a starting threshold ("front is at least 50%
    /// delays"). Set to `0.0` to force-break at any non-root node
    /// that received any delay (equivalent to `with_static_pivoting`
    /// except the root still uses the configured `on_zero_pivot`).
    /// Pass `None` semantics by not calling this builder.
    pub fn with_cascade_break(mut self, ratio: f64) -> Self {
        self.numeric_params.cascade_break_ratio = Some(ratio);
        self
    }

    /// Warm auto-arm for cascade-break. With `Some(β)`, the next
    /// `factor()` call on the same pattern after a factor that
    /// produced a supernode with `n_delayed_in ≥ β·n` locally arms
    /// `cascade_break_ratio = 0.5` and `cascade_break_eps = DEFAULT_CASCADE_BREAK_EPS` (1e-14)
    /// for the duration of that call only. `numeric_params` is not
    /// mutated; the user-set `cascade_break_*` knobs (if any) take
    /// precedence and disable the auto-arm.
    ///
    /// Recommended `β` ≈ 0.05 — 5% of `n` as `n_delayed_in` at any
    /// supernode means the cascade is well underway. Below ~0.02
    /// the trigger fires on benign light-delay nodes.
    ///
    /// Symbolic-time auto-arm was disproved on 2026-05-17 (cascade
    /// is a runtime property; see
    /// `dev/research/warm-state-cascade-amplification-2026-05-17.md`).
    /// Warm auto-arm is the cheapest viable single-shot rescue: the
    /// first factor pays the cascade cost, iter 2+ rides the rescue
    /// without user intervention.
    pub fn with_auto_cascade_break(mut self, beta: f64) -> Self {
        self.auto_cascade_break_beta = Some(beta);
        self
    }

    /// Toggle the value-bounded MC64 scaling cache (Track B2).
    /// Default `true`.
    ///
    /// When on, a `factor()` that runs the MC64 Hungarian
    /// (`ScalingInfo::Applied`) caches the resulting scaling vector
    /// at `Solver` scope. Subsequent `factor()` calls on the same
    /// sparsity pattern reuse it — skipping the Hungarian, ~4 s on
    /// `rocket_12800` — whenever an O(nnz) value-bound check confirms
    /// the current matrix's values have not drifted past the
    /// matching's diagonal-dominance guarantee. On drift the check
    /// rejects and the Hungarian reruns fresh (the pre-B2 behaviour).
    ///
    /// Pass `false` for tests and probes that must observe a fresh
    /// MC64 on every factor; this also keeps `mc64_scaling_cache`
    /// permanently `None`. See `dev/plans/mc64-value-bounded-cache.md`.
    pub fn with_mc64_cache(mut self, on: bool) -> Self {
        self.mc64_cache_enabled = on;
        if !on {
            self.mc64_scaling_cache = None;
        }
        self
    }

    /// Issue #237 / #202: reuse a computed `InfNorm` (Knight–Ruiz)
    /// scaling vector across factorizations of the same pattern.
    ///
    /// `None` (the default) recomputes the scaling on every
    /// factorization, as before. With `Some(policy)`, when the scaling
    /// resolves to `InfNorm` (explicitly, or `Auto` pinned to it on the
    /// first factorization of the pattern), the vector computed by one
    /// factorization is reused by up to `policy.max_age` following ones,
    /// as long as it still keeps every row of the scaled matrix within
    /// `policy.max_row_ratio` of unit ∞-norm (one equilibration pass
    /// checks this, about a tenth of a fresh computation). Otherwise the
    /// scaling is recomputed and the cache refreshed. A pattern change
    /// drops the cache.
    ///
    /// Inertia is unaffected (`D·A·D` has the inertia of `A`); pivot
    /// choices and residuals before refinement can differ from per-call
    /// scaling. Intended for interior-point hosts whose values drift
    /// gradually between iterations. [`InfNormReuse::default`] is
    /// `max_age = 5`, `max_row_ratio = 2.0`.
    pub fn with_infnorm_reuse(mut self, policy: Option<InfNormReuse>) -> Self {
        self.infnorm_reuse = policy;
        if policy.is_none() {
            self.infnorm_cache = None;
        }
        self
    }

    /// Issue #52 (Phase B): opt into per-`factor()` diagnostic
    /// profiling. Default `false`.
    ///
    /// When `true`, every subsequent [`Solver::factor`] call
    /// allocates a fresh per-call `Arc<Mutex<Profiler>>`
    /// (numeric phase) and — on symbolic cache miss only — a
    /// `Arc<Mutex<SymbolicProfiler>>` (symbolic phase), wires them
    /// through the existing `NumericParams::profiler` /
    /// `SupernodeParams::symbolic_profiler` injection points, and
    /// makes the resulting reports available via
    /// [`Solver::profile_report`] and
    /// [`Solver::symbolic_profile_report`].
    ///
    /// When `false` (the default), neither profiler is ever
    /// constructed and the existing `is_none()` gates in the
    /// multifrontal and symbolic drivers fire on the cold path —
    /// the live code path is byte-identical to a pre-issue-52
    /// build. This is the contract the issue motivates and the
    /// plan in `dev/plans/issue-52-opt-in-stats.md` pins.
    ///
    /// Cost when enabled (measured by `benches/issue52_overhead.rs`
    /// on tridiagonal SPDs, sequential driver, 30 samples × 3 s):
    ///
    /// | n    | default-off | with_profiling(true) | delta  |
    /// |------|-------------|----------------------|--------|
    /// |   64 | 257.6 µs    | 258.9 µs             | +0.5%  |
    /// |  256 | 345.2 µs    | 347.0 µs             | +0.5%  |
    /// | 1024 | 714.7 µs    | 709.1 µs             | -0.8%  |
    ///
    /// All three points sit inside criterion's noise band on the
    /// dev machine, i.e. the per-supernode `Instant::now()` pair
    /// plus the uncontended `Arc<Mutex<Profiler>>` push is below
    /// our measurement floor on tridiagonal workloads. The
    /// parallel driver pays the same per-supernode cost but the
    /// lock is contended across rayon workers; engineering a
    /// thread-local accumulator is deferred (plan §B2b) and is
    /// the escape hatch if a real IPM workload shows > 1%
    /// regression with profiling on.
    ///
    /// Default-off vs the pre-issue-52 `main` baseline (same bench,
    /// same machine) is within ±1.2% across all three n — i.e. the
    /// "default-off is byte-identical" contract holds empirically
    /// to within the noise floor.
    ///
    /// Toggling `false → true` does not invalidate any cached
    /// state. Toggling `true → false` drops the previously
    /// recorded profilers, so a subsequent `profile_report()` call
    /// returns `None`. This mirrors how `with_mc64_cache(false)`
    /// drops the MC64 cache.
    pub fn with_profiling(mut self, on: bool) -> Self {
        self.profiling_enabled = on;
        if !on {
            self.last_profiler = None;
            self.last_symbolic_profiler = None;
        }
        self
    }

    /// Override the scaling strategy. Default `ScalingStrategy::Auto`
    /// lets [`pick_scaling_strategy`] route per-matrix; pass an
    /// explicit variant (`Identity`, `InfNorm`, `Mc64Symmetric`, or
    /// `External(v)`) to pin every `factor()` to that strategy.
    ///
    /// Pinning is the recommended escape hatch when an IPM driver
    /// observes the picker flapping between MC64 and InfNorm on
    /// successive iterations (issue #51): a fixed strategy stabilizes
    /// the MC64 scaling cache and keeps numeric refactor cost
    /// O(symbolic-reuse). The default `Auto` is sticky on cached
    /// pattern (resolved once per pattern, reused on subsequent
    /// `factor()` calls) which already prevents the flap; this builder
    /// is for hosts that want full control of the choice.
    pub fn with_scaling(mut self, scaling: ScalingStrategy) -> Self {
        self.numeric_params.scaling = scaling;
        self
    }

    /// Enable static-pivot perturbation for cascade-break supernodes.
    /// At triggered supernodes the BK policy switches to
    /// `ZeroPivotAction::PerturbToEps { abs_floor: eps }`: each
    /// rejected pivot becomes `sign(d) * max(|d|, eps)` and is
    /// counted by sign rather than absorbed as zero.
    ///
    /// The factor satisfies `L · D · L^T = A + Δ` for the L and D
    /// produced, but `Δ` is *not* bounded by `eps`. See the
    /// `ZeroPivotAction::PerturbToEps` docstring and
    /// `dev/research/cascade-break-l-perturbation-2026-05-15.md`
    /// for the correct bound (the implicit Δ flows through the
    /// trailing Schur update and is bounded in `||A||² / eps`).
    /// On IPM KKT matrices the unrefined residual stays small in
    /// practice; iterative refinement against unperturbed `A` is
    /// recommended for tight tolerances.
    ///
    /// Without this knob, cascade-break uses the legacy unbounded
    /// `ForceAccept` (zero-out L and D at the rejected pivot;
    /// inertia is not preserved in general). The 0.94–0.95 ratio
    /// sweet spot reported on `pinene_3200_0009` is matrix-specific
    /// — see `dev/journal/2026-05-13-03.org` §01:15.
    ///
    /// Recommended `eps`: `1e-8` to `1e-10` for KKT systems with
    /// `||A||_∞` in the `O(1)–O(10³)` range typical of IPM iterates.
    /// Callers should multiply by an estimate of `||A||_∞` for
    /// non-normalized matrices.
    pub fn with_cascade_break_eps(mut self, eps: f64) -> Self {
        self.numeric_params.cascade_break_eps = Some(eps);
        self
    }

    /// Enable MA57-style static-pivot perturbation (issue #38). On
    /// every `factor()` call the solver derives an absolute floor
    /// `static_pivot_floor = t * ||D·A·D||_∞` from the *scaled* matrix
    /// norm (post-scaling; N2) and propagates it into the BK pivot
    /// kernels.
    /// Every accepted 1×1 / 2×2 pivot whose magnitude (for 2×2:
    /// smallest |eigenvalue|) is below the floor is perturbed up to
    /// the floor and counted by sign. The factor satisfies
    /// `LDL^T = A + Δ` with `||Δ||_F ≤ floor` per perturbed pivot.
    ///
    /// Inertia is then reported for the perturbed `A + Δ`, not `A`.
    /// On rocket_12800 iter 1 the true matrix has 38402 negative
    /// eigenvalues but the IPM expects 38400; with `t = 1e-8` and
    /// `||A||_∞ ≈ 25`, the floor of `2.5e-7` bends two near-zero
    /// negative pivots over into the positive bucket, matching the
    /// IPM expectation and cutting ipopt-feral's δ_w escalation
    /// retries.
    ///
    /// Default `None` (disabled). Recommended starting value: `1e-8`
    /// (matches MA57's `cntl[0]` default in Ipopt). Iterative
    /// refinement against unperturbed `A` recovers solve accuracy.
    ///
    /// See `dev/research/static-pivot-perturbation-2026-05-17.md`
    /// and the C ABI's `FERAL_STATIC_PIVOT` env var.
    pub fn with_static_pivot_threshold(mut self, t: f64) -> Self {
        self.numeric_params.static_pivot_threshold = Some(t);
        self
    }

    /// Opt into the MC64 partial-singular stderr breadcrumb. When
    /// `on = true`, each `factor()` whose scaling phase leaves
    /// variables unmatched (`ScalingInfo::PartialSingular`) emits a
    /// one-line `warning:` to stderr.
    ///
    /// Default `false`. `PartialSingular` is routine and benign for
    /// IPM hosts, which factorize structurally rank-deficient KKT
    /// systems on the first attempt of most iterations; an
    /// unconditional stderr write floods host logs for behavior that
    /// is expected and recovered downstream. The same fact is always
    /// available structurally via [`Solver::scaling_info`] (and as a
    /// count via [`Solver::mc64_fallback_count`] for the `Auto`-
    /// fallback case), so this toggle is a diagnostic convenience,
    /// not a correctness signal. The `FERAL_WARN_PARTIAL_SINGULAR`
    /// env var sets it for the C ABI. Issue #43.
    pub fn with_partial_singular_warning(mut self, on: bool) -> Self {
        self.numeric_params.warn_partial_singular = on;
        self
    }

    /// Enable the symmetric-quasi-definite (SQD) fast-path. When
    /// `on = true`, the caller asserts the input KKT has Vanderbei
    /// (1995) structure `K = [[-E, A^T], [A, F]]` with `E, F` SPD —
    /// the common case in IPOPT after the first inertia correction
    /// sets `δ_w, δ_c > 0`, and structural in IP-PMM
    /// (Pougkakiotis-Gondzio 2020). Under this contract every
    /// symmetric permutation admits an `LDL^T` with diagonal `D`
    /// (Vanderbei Thm 2.1), so the per-supernode Bunch-Kaufman
    /// 1x1-vs-2x2 search is skipped entirely.
    ///
    /// Default `off`. Mutually exclusive with delayed pivoting and
    /// cascade-break: enabling SQD also clears
    /// `allow_delayed_pivots` (no delayed pivots — every supernode
    /// runs root-style with diagonal-only kernel) and
    /// `cascade_break_ratio` (no cascade absorption — diagonal-only
    /// kernel has no rejected pivots to absorb). The
    /// `cascade_break_eps` knob is also cleared for the same reason.
    /// Disabling SQD (`on = false`) restores neither: callers that
    /// want delayed pivoting back must re-enable explicitly.
    ///
    /// Contract violations at runtime surface as
    /// `FeralError::SqdContractViolated { column, pivot }` — loud
    /// failure, never silent BK fallback. See
    /// `dev/research/sqd-fast-path.md`, `dev/decisions.md`
    /// 2026-05-16 entry, and issue #34.
    pub fn with_sqd_mode(mut self, on: bool) -> Self {
        self.numeric_params.sqd_mode = on;
        if on {
            self.numeric_params.allow_delayed_pivots = false;
            self.numeric_params.cascade_break_ratio = None;
            self.numeric_params.cascade_break_eps = None;
        }
        self
    }

    /// Override the fill-reducing ordering method used at the next
    /// (and subsequent) symbolic factorization. Default
    /// `OrderingMethod::Auto` matches the free-function
    /// `symbolic_factorize` dispatcher exactly.
    ///
    /// Motivating use case: issue #33's 1D-banded Mittelmann panel
    /// (clnlbeam) bottlenecked at 97% main-thread in the scalar 1×1
    /// pivot path because AMD produces thin supernodes on banded
    /// structure. Nested-dissection orderings (`ScotchND`,
    /// `MetisND`, `KahipND`) tend to produce squarer fronts on such
    /// problems, letting more work batch through the blocked panel
    /// kernel. Library consumers can switch in
    /// `Solver::new().with_ordering(OrderingMethod::ScotchND)` and
    /// re-time to test the supernode-shape thesis without rebuilding.
    ///
    /// Takes effect at the next `factor()` call that triggers a
    /// symbolic re-factorization. A cached symbolic from a prior
    /// `factor()` with a different ordering is not invalidated by
    /// this call alone — pattern-fingerprint mismatch is what
    /// triggers symbolic invalidation. To force a re-symbolic with
    /// the new method on the same pattern, call this *before* the
    /// first `factor()`, or pass a structurally-different matrix.
    pub fn with_ordering(mut self, method: OrderingMethod) -> Self {
        self.ordering = method;
        self
    }

    /// Refuse analyses whose predicted memory exceeds `bytes` (issue
    /// #246). Sets [`SupernodeParams::max_factor_bytes`]: the symbolic
    /// phase checks the predicted factor bytes before its supernodal
    /// finish, and the full predicted sequential peak
    /// ([`WorkEstimate::peak_bytes`]) after it. When the parallel driver
    /// is on and [`WorkEstimate::peak_bytes_parallel`] for this solver's
    /// thread count exceeds the budget, `factor` runs that factorization
    /// on the sequential driver instead (same factors; slower, but within
    /// the prediction; issue #249, see
    /// [`Solver::ran_sequential_for_budget`]). A refusal surfaces from
    /// [`Solver::factor`] as
    /// `FactorStatus::FatalError(FeralError::MemoryBudgetExceeded { .. })`,
    /// so a host can give up cleanly instead of being killed for running
    /// out of memory. `None` (default) is unlimited. Ordering-race arms
    /// over the budget fail their probe and are skipped.
    ///
    /// [`WorkEstimate::peak_bytes`]: crate::symbolic::WorkEstimate::peak_bytes
    /// [`WorkEstimate::peak_bytes_parallel`]: crate::symbolic::WorkEstimate::peak_bytes_parallel
    pub fn with_max_factor_bytes(mut self, bytes: Option<usize>) -> Self {
        self.snode_params.max_factor_bytes = bytes;
        self
    }

    /// `true` when the most recent [`Solver::factor`] ran the sequential
    /// driver although the parallel one is on, because the parallel
    /// prediction ([`WorkEstimate::peak_bytes_parallel`]) exceeded the
    /// [`Solver::with_max_factor_bytes`] budget while the sequential one
    /// ([`WorkEstimate::peak_bytes`]) fitted (issue #249).
    ///
    /// [`WorkEstimate::peak_bytes`]: crate::symbolic::WorkEstimate::peak_bytes
    /// [`WorkEstimate::peak_bytes_parallel`]: crate::symbolic::WorkEstimate::peak_bytes_parallel
    pub fn ran_sequential_for_budget(&self) -> bool {
        self.budget_forced_sequential
    }

    /// Stop the symbolic analysis when `interrupt` triggers (issue #246,
    /// PR #247 review). Sets [`SupernodeParams::interrupt`]. An interrupted
    /// analysis surfaces from [`Solver::factor`] as
    /// `FactorStatus::FatalError(FeralError::Interrupted { stage })` and is
    /// not cached, so the next `factor` analyses again. A cached analysis
    /// (same pattern) is reused without consulting the interrupt.
    ///
    /// The numeric phase polls the same interrupt (issue #257): at every
    /// supernode boundary in both drivers and, inside a front, at every
    /// dense panel boundary, so the overshoot is at most about one panel.
    /// It surfaces as `FatalError(Interrupted { stage: "numeric" })` (or
    /// `"numeric_front"`), the stored factor is dropped (`solve` returns
    /// `NoFactor`), and the cached symbolic analysis stays valid, so the
    /// next `factor` with the interrupt removed or unexpired re-runs only
    /// the numeric phase. An armed interrupt that never triggers leaves
    /// the factor bit-identical. A deadline is absolute, so a host that
    /// reuses one `Solver` should install a fresh one per call with
    /// [`Solver::set_interrupt`]. Ordering-race probes inherit it.
    pub fn with_interrupt(mut self, interrupt: Option<crate::Interrupt>) -> Self {
        self.snode_params.interrupt = interrupt;
        self
    }

    /// Replace the interrupt installed by [`Solver::with_interrupt`]
    /// (`None` removes it).
    pub fn set_interrupt(&mut self, interrupt: Option<crate::Interrupt>) {
        self.snode_params.interrupt = interrupt;
    }

    /// Factor `matrix`. If `check_inertia` is `Some(expected)`,
    /// returns `WrongInertia { actual, expected }` on mismatch
    /// without invalidating the stored factor (caller may still
    /// `solve` against it). See plan §`factor()` flow.
    /// Opt into a **measured** ordering race (issue #203).
    ///
    /// On the first `factor()` for a given pattern, every listed
    /// ordering is run end to end on a probe solver that carries this
    /// solver's full configuration, the wall times are compared, and
    /// the fastest is adopted for this pattern. Subsequent `factor()`
    /// calls on the same pattern reuse the winner with no extra cost;
    /// a pattern change re-races.
    ///
    /// **Why measure instead of predict.** Every cheap predictor was
    /// checked on 2026-09-17 and all of them mispredict: `nnz_L` (two
    /// orderings within 1.5% of each other while wall-clock differed
    /// 3.52x), the `ncol * nrow^2` flop proxy (predicted 1.37x against
    /// a measured 3.52x, and the wrong *sign* on a third matrix) and
    /// `max_front` (right on three of six). The dominant term on the
    /// matrix that motivated this was a scheduling effect — wide
    /// fronts serialise — that no symbolic quantity captures. See
    /// `dev/research/issue-203-auto-routing-2026-09-17.md`.
    ///
    /// **What is compared.** Each arm's *steady-state* factorization —
    /// its second `factor()`, with the symbolic analysis already
    /// cached — not its first. The first call is dominated by the
    /// analysis, which the host pays once and reuses; ranking on it
    /// picks the ordering cheapest to analyse rather than the one
    /// cheapest to use, and on the issue #203 matrix at n=224,646 that
    /// inverts the answer (`Amf` analyses faster, `MetisND` factors
    /// 3.5x faster). So each arm runs twice.
    ///
    /// **Cost.** `k` analyses and `3k` factorizations, once per
    /// pattern — one to build each arm's analysis and two more per arm
    /// to time its steady state, taking the minimum. That pays
    /// for itself in an interior-point host, which factors the same
    /// pattern on every iterate and reuses the symbolic across them;
    /// it is a straight loss for a caller that factors once. Hence
    /// opt-in, off by default.
    ///
    /// **It never changes the answer.** The race picks which ordering
    /// to use; the factorization it produces is the one that ordering
    /// would have produced anyway. If two arms report *different*
    /// inertias the race declines to choose, keeps the configured
    /// ordering, and flags it in [`RaceResult::inertia_disagreement`]
    /// — a disagreement is a correctness signal, not a timing question.
    ///
    /// Fewer than two arms is a no-op.
    ///
    /// The probes run with this solver's interrupt (issue #257). An
    /// interrupted race records no result and starts again from the first
    /// arm on the next `factor`. So with a per-call deadline shorter than
    /// a whole race, the race never completes, and every call spends its
    /// time on a partial race until the deadline is lifted.
    pub fn with_ordering_race(mut self, arms: Vec<OrderingMethod>) -> Self {
        self.race_arms = arms;
        self.race_result = None;
        self
    }

    /// Relative margin inside which two race arms count as tied
    /// (default `0.05`). Among tied arms the one listed earliest in
    /// [`Solver::with_ordering_race`] wins, so near-ties go to the
    /// caller's stated preference rather than to timing noise.
    ///
    /// Negative or non-finite values are clamped to `0.0`.
    pub fn with_race_margin(mut self, margin: f64) -> Self {
        self.race_margin = if margin.is_finite() && margin > 0.0 {
            margin
        } else {
            0.0
        };
        self
    }

    /// A-priori memory and work estimate for the currently cached
    /// symbolic analysis (issue #204), or `None` if no analysis has run
    /// yet — i.e. before the first `factor()` on a pattern.
    ///
    /// The estimate is a property of the *pattern*, so it is stable
    /// across refactorizations with new values and costs nothing to
    /// read. See [`crate::symbolic::WorkEstimate`] for what each field
    /// means and why there is no predicted runtime.
    /// Issue #227: let this `Solver` replace a cached value-dependent
    /// symbolic analysis on the same pattern when a trial factorization of
    /// the current matrix under another analysis is cheaper with the same
    /// inertia. See [`crate::numeric::reanalysis`]. Default
    /// [`ReanalysisPolicy::Never`], which is bit-identical to feral
    /// without the policy.
    pub fn with_reanalysis(mut self, policy: ReanalysisPolicy) -> Self {
        self.reanalysis = policy;
        self
    }

    /// The configured [`ReanalysisPolicy`] (issue #227).
    pub fn reanalysis_policy(&self) -> &ReanalysisPolicy {
        &self.reanalysis
    }

    /// What the re-analysis policy did on the most recent `factor()` call:
    /// `None` when no event fired (always, under `Never`). Issue #227.
    pub fn last_reanalysis(&self) -> Option<&ReanalysisReport> {
        self.reanalysis_state.last_report.as_ref()
    }

    pub fn work_estimate(&self) -> Option<crate::symbolic::WorkEstimate> {
        self.last_symbolic.as_ref().map(|s| s.work_estimate())
    }

    /// What the last ordering race decided, or `None` if no race has
    /// run for the current pattern.
    pub fn last_race(&self) -> Option<&RaceResult> {
        self.race_result.as_ref()
    }

    /// A probe solver carrying this solver's configuration and none of
    /// its cached state.
    ///
    /// Every builder-settable field must be copied here; a field left
    /// out means the race times an arm under a configuration the real
    /// solver will not use. `race_arms` is deliberately **not** copied
    /// — that is what stops a probe from racing recursively.
    /// `parallel_pool` is shared (it is an `Arc`) so the race does not
    /// build `k` thread pools and every arm is timed on the same
    /// threads.
    fn race_probe(&self) -> Solver {
        let mut p = Solver::with_params(self.numeric_params.clone(), self.snode_params.clone());
        p.pivtol_max = self.pivtol_max;
        p.quality_level = self.quality_level;
        p.use_parallel = self.use_parallel;
        p.num_threads = self.num_threads;
        p.parallel_pool = self.parallel_pool.clone();
        p.ordering_escalation_growth = self.ordering_escalation_growth;
        p.auto_cascade_break_beta = self.auto_cascade_break_beta;
        p.mc64_cache_enabled = self.mc64_cache_enabled;
        p.infnorm_reuse = self.infnorm_reuse;
        // Profiling is the one configuration deliberately *not*
        // inherited: a probe's profile is not the caller's, and
        // collecting it would slow the very thing being timed.
        p.profiling_enabled = false;
        p
    }

    /// True when `status` is an interrupt (issue #257).
    fn is_interrupted(status: &FactorStatus) -> bool {
        matches!(
            status,
            FactorStatus::FatalError(FeralError::Interrupted { .. })
        )
    }

    /// Run the ordering race for `matrix` and adopt the winner.
    ///
    /// Sets `self.ordering` and moves the winning probe's symbolic
    /// analysis into this solver's cache — the analysis is the
    /// expensive half (seconds, on the matrices this was built for),
    /// so it is worth moving rather than recomputing. The numeric
    /// factorization is *not* adopted: it re-runs on the real solver
    /// so that quality escalation, inertia checking and status
    /// reporting all follow their normal path.
    fn run_ordering_race(&mut self, matrix: &CscMatrix) {
        let arms = self.race_arms.clone();
        let mut probes: Vec<Option<Solver>> = Vec::with_capacity(arms.len());
        let mut outcomes: Vec<(Option<u128>, Option<Inertia>)> = Vec::with_capacity(arms.len());

        let mut firsts: Vec<Option<u128>> = Vec::with_capacity(arms.len());
        for arm in &arms {
            let mut probe = self.race_probe();
            probe.ordering = arm.clone();
            // First call: builds the symbolic analysis. Timed for cost
            // accounting but deliberately *not* used for ranking — see
            // `RaceArm::factor_us`.
            let t = std::time::Instant::now();
            let first = probe.factor(matrix, None);
            let first_us = t.elapsed().as_micros();
            // Issue #257: probes inherit the interrupt. An interrupted arm
            // measured nothing, so abandon the race without recording a
            // result; it runs again on the next `factor` of this pattern.
            if Self::is_interrupted(&first) {
                return;
            }
            if !matches!(first, FactorStatus::Success) {
                outcomes.push((None, None));
                firsts.push(None);
                probes.push(None);
                continue;
            }
            // Subsequent calls: the symbolic is cached and every
            // warm-start cache is populated, so these are the
            // per-iterate cost the host will actually pay. Rank on the
            // **minimum** of `STEADY_SAMPLES` of them — a single sample
            // was measured drifting 50% high on a loaded machine, which
            // is enough to invert the pick between two arms that are
            // genuinely close.
            const STEADY_SAMPLES: usize = 2;
            let mut steady_us = u128::MAX;
            let mut steady = FactorStatus::Success;
            for _ in 0..STEADY_SAMPLES {
                let t = std::time::Instant::now();
                steady = probe.factor(matrix, None);
                if Self::is_interrupted(&steady) {
                    return;
                }
                if !matches!(steady, FactorStatus::Success) {
                    break;
                }
                steady_us = steady_us.min(t.elapsed().as_micros());
            }
            match steady {
                FactorStatus::Success => {
                    outcomes.push((Some(steady_us), probe.last_inertia.clone()));
                    firsts.push(Some(first_us));
                    probes.push(Some(probe));
                }
                _ => {
                    outcomes.push((None, None));
                    firsts.push(None);
                    probes.push(None);
                }
            }
        }

        let (winner, disagree) = pick_race_winner(&outcomes, self.race_margin);
        self.race_result = Some(RaceResult {
            arms: arms
                .iter()
                .enumerate()
                .map(|(i, m)| RaceArm {
                    method: m.clone(),
                    factor_us: outcomes[i].0,
                    first_factor_us: firsts[i],
                    inertia: outcomes[i].1.clone(),
                    winner: winner == Some(i),
                })
                .collect(),
            winner,
            inertia_disagreement: disagree,
        });

        if let Some(w) = winner {
            self.ordering = arms[w].clone();
            // Adopt the winner's symbolic analysis. Safe because the
            // probe factored this exact matrix, so its cached pattern
            // and fingerprint describe `matrix`.
            if let Some(p) = probes.into_iter().nth(w).flatten() {
                if p.last_symbolic.is_some() {
                    self.last_symbolic = p.last_symbolic;
                    self.last_pattern = p.last_pattern;
                    self.last_pattern_fingerprint = p.last_pattern_fingerprint;
                }
            }
        }
    }

    /// The numeric phase's pool-or-sequential dispatch (issue #154): run
    /// the parallel driver inside `pool.install` when `use_parallel` is on
    /// and a pool exists, otherwise the sequential driver — never the
    /// parallel driver bare on the global rayon pool. A one-worker pool
    /// gets the sequential driver, which is faster there (pounce#965),
    /// still inside `install` so that rayon code it reaches (the scaling
    /// sweeps) sees one worker and not the caller's pool. The drivers are
    /// bit-exact, so this choice is scheduling only. An associated
    /// function (not `&mut self`) so callers can pass a `symbolic`
    /// borrowed from `self` next to `&mut self.workspace`.
    fn dispatch_numeric(
        use_parallel: bool,
        pool: Option<&Arc<rayon::ThreadPool>>,
        workspace: &mut FactorWorkspace,
        matrix: &CscMatrix,
        symbolic: &SymbolicFactorization,
        params: &NumericParams,
    ) -> Result<(SparseFactors, Inertia), FeralError> {
        match pool.filter(|_| use_parallel) {
            Some(p) if p.current_num_threads() > 1 => p.install(|| {
                factorize_multifrontal_parallel_with_workspace(matrix, symbolic, params, workspace)
            }),
            Some(p) => p.install(|| {
                factorize_multifrontal_with_workspace(matrix, symbolic, params, workspace)
            }),
            None => factorize_multifrontal_with_workspace(matrix, symbolic, params, workspace),
        }
    }

    /// Issue #227: evaluate the re-analysis events on the factor just
    /// stored and, when a candidate analysis wins its trial, swap it in.
    ///
    /// Called from `factor_impl` after the factor is stored, only when the
    /// policy is not `Never`. `params` are the numeric parameters the
    /// stored factor was computed with; every trial uses the same ones
    /// (minus the profiler and the permute-cache hint), so a trial differs
    /// from the incumbent only in its analysis. Trials neither recycle
    /// output buffers nor run the #65 MC64 retry, and a trial or candidate
    /// analysis that errors is discarded — the incumbent is never put at
    /// risk.
    fn reanalysis_events(
        &mut self,
        matrix: &CscMatrix,
        params: &NumericParams,
        pool: Option<&Arc<rayon::ThreadPool>>,
        escalation: bool,
    ) {
        use crate::symbolic::{predicted_front_flops, OrderingPreprocess};
        let Some((p, every)) = effective(&self.reanalysis) else {
            return;
        };
        let k = self.reanalysis_state.factor_index;
        let (inc_pred, inc, inc_value_dependent) =
            match (&self.last_symbolic, &self.last_factors, &self.last_inertia) {
                (Some(s), Some(f), Some(i)) => (
                    predicted_front_flops(s),
                    Measure {
                        actual: f.actual_front_flops(),
                        inertia: i.clone(),
                        n_tiny: f.n_tiny(),
                        n_zero: f.n_zero_pivots(),
                    },
                    s.resolved_preprocess == OrderingPreprocess::LdltCompress,
                ),
                _ => return,
            };

        // The first factor of a pattern was analysed on its own matrix:
        // nothing is stale yet.
        let event = if escalation {
            Some(ReanalysisEvent::Escalation)
        } else if k < 2 {
            None
        } else if let Some(ratio) = cost_ratio_fires(
            inc.actual,
            inc_pred,
            p.trigger_ratio,
            self.reanalysis_state.cost_latched,
        ) {
            Some(ReanalysisEvent::Cost { ratio })
        } else if every {
            Some(ReanalysisEvent::Always)
        } else if is_probe_index(k, p.probe_first, p.probe_step, p.probe_last)
            && probes_allowed(inc_pred, matrix.nnz(), p.min_flops_per_nnz_for_probes)
        {
            Some(ReanalysisEvent::Probe { k })
        } else {
            None
        };
        let Some(event) = event else {
            return;
        };
        let is_cost = matches!(event, ReanalysisEvent::Cost { .. });
        let mut report = ReanalysisReport {
            event,
            factor_index: k,
            incumbent_predicted: inc_pred,
            incumbent_actual: inc.actual,
            fresh_predicted: None,
            trials: Vec::new(),
            declined: None,
        };
        // Issue #221: a rung is judged against the factor that prompted
        // it; a different analysis in between would break that.
        if self.ladder_start.is_some() || self.rung_before.is_some() {
            report.declined = Some(DeclineReason::Ladder);
            self.reanalysis_state.last_report = Some(report);
            return;
        }
        if self.reanalysis_state.trials_used >= p.max_trials_per_pattern {
            report.declined = Some(DeclineReason::CapReached);
            self.reanalysis_state.last_report = Some(report);
            return;
        }

        // Fresh candidate (cost and probe events): the solver's own
        // configuration, with `LdltCompress` forced after an escalation.
        let mut fresh: Option<StoredAnalysis> = None;
        let mut fresh_trial = false;
        let mut identical = false;
        if !escalation {
            let mut sp = self.snode_params.clone();
            sp.symbolic_profiler = None;
            if self.ordering_escalated {
                sp.preprocess = OrderingPreprocess::LdltCompress;
            }
            let analysed = symbolic_factorize_with_method(matrix, &sp, self.ordering.clone());
            // Issue #257 (PR #258 review): `sp` carries the interrupt, so
            // the fresh analysis can be cut short. That measured nothing
            // either: stop here, before any verdict. Otherwise a cost event
            // with no stored candidate would decline and arm
            // `cost_latched`. Any other analysis error is still just a
            // missing candidate, as before.
            if let Err(FeralError::Interrupted { .. }) = analysed {
                return;
            }
            if let Ok(sym) = analysed {
                self.symbolic_call_count += 1;
                let fp = predicted_front_flops(&sym);
                report.fresh_predicted = Some(fp);
                // A pattern-only analysis next to a pattern-only incumbent
                // is the same analysis.
                identical =
                    sym.resolved_preprocess == OrderingPreprocess::None && !inc_value_dependent;
                if !identical {
                    let reference = if is_cost { inc.actual } else { inc_pred };
                    fresh_trial = cheaper_by_margin(fp, reference, p.margin);
                    fresh = Some(StoredAnalysis {
                        sym,
                        origin: AnalysisOrigin::Fresh { k },
                        predicted: fp,
                    });
                }
            }
        }

        // Candidates in trial order: the fresh analysis, then (cost and
        // escalation events) every stored one.
        let mut stored = std::mem::take(&mut self.reanalysis_state.stored);
        let mut order: Vec<Option<usize>> = Vec::new();
        if fresh_trial {
            order.push(None);
        }
        if is_cost || escalation {
            order.extend((0..stored.len()).map(Some));
        }
        let mut trial_params = params.clone();
        trial_params.profiler = None;
        trial_params.pattern_reused_hint = false;
        let mut measures: Vec<Measure> = Vec::new();
        let mut tried: Vec<Option<usize>> = Vec::new();
        let mut best: Option<(usize, SparseFactors, Inertia)> = None;
        let mut interrupted = false;
        for c in order {
            if self.reanalysis_state.trials_used >= p.max_trials_per_pattern {
                break;
            }
            let (sym, origin, predicted, from_store) = match c {
                None => match fresh.as_mut() {
                    Some(f) => (&mut f.sym, f.origin, f.predicted, false),
                    None => continue,
                },
                Some(i) => match stored.get_mut(i) {
                    Some(sa) => (&mut sa.sym, sa.origin, sa.predicted, true),
                    None => continue,
                },
            };
            self.reanalysis_state.trials_used += 1;
            let out = Self::dispatch_numeric(
                self.use_parallel,
                pool,
                &mut self.workspace,
                matrix,
                sym,
                &trial_params,
            );
            // Issue #38 invariant: the one-shot MC64 cache never outlives
            // the factor it was built for.
            sym.cached_mc64 = None;
            let (f, i) = match out {
                Ok(fi) => fi,
                // Issue #257: an interrupted trial measured nothing. Refund
                // its trial and stop; every later trial would stop too.
                Err(FeralError::Interrupted { .. }) => {
                    self.reanalysis_state.trials_used -= 1;
                    interrupted = true;
                    break;
                }
                Err(_) => continue,
            };
            let m = Measure {
                actual: f.actual_front_flops(),
                inertia: i.clone(),
                n_tiny: f.n_tiny(),
                n_zero: f.n_zero_pivots(),
            };
            report.trials.push(TrialOutcome {
                origin,
                from_store,
                predicted,
                actual: m.actual,
                inertia: i.clone(),
                n_tiny: m.n_tiny,
                n_zero: m.n_zero,
                adopted: false,
            });
            let admissible = crate::numeric::reanalysis::judge(&m, &inc, p.margin).is_ok();
            let improves = match &best {
                Some((b, _, _)) => m.actual < measures[*b].actual,
                None => true,
            };
            measures.push(m);
            tried.push(c);
            if admissible && improves {
                best = Some((measures.len() - 1, f, i));
            }
        }

        // Issue #257: after an interrupt, judge nothing and latch nothing
        // (a decline would arm `cost_latched`). The incumbent factor stays
        // stored; the event is evaluated afresh on a later factor.
        if interrupted {
            self.reanalysis_state.stored = stored;
            return;
        }
        match (pick(&measures, &inc, p.margin), best) {
            (Ok(j), Some((b, f, i))) if j == b => {
                let adopted = match tried[j] {
                    None => fresh.take(),
                    Some(si) => (si < stored.len()).then(|| stored.remove(si)),
                };
                if let Some(new) = adopted {
                    report.trials[j].adopted = true;
                    let old_origin =
                        std::mem::replace(&mut self.reanalysis_state.incumbent_origin, new.origin);
                    if let Some(mut old) = self.last_symbolic.replace(new.sym) {
                        if old.resolved_preprocess == OrderingPreprocess::LdltCompress {
                            old.cached_mc64 = None;
                            stored.push(StoredAnalysis {
                                sym: old,
                                origin: old_origin,
                                predicted: inc_pred,
                            });
                        }
                    }
                    self.last_factors = Some(f);
                    self.last_inertia = Some(i);
                    // Observations of the displaced analysis's factors.
                    self.prev_max_n_delayed_in = None;
                    self.auto_arm_latched = false;
                    let st = &mut self.reanalysis_state;
                    st.adoptions += 1;
                    st.reanalysed_now = true;
                    st.cost_latched = false;
                }
            }
            (verdict, _) => {
                report.declined = Some(match verdict {
                    Err(Some(r)) => r,
                    _ if identical && measures.is_empty() => DeclineReason::Identical,
                    _ if escalation && measures.is_empty() => DeclineReason::NoCandidate,
                    _ => DeclineReason::NotCheaper,
                });
                if is_cost {
                    self.reanalysis_state.cost_latched = true;
                }
            }
        }
        // A value-dependent fresh analysis that was not adopted is kept as
        // a candidate for a later event.
        if let Some(f) = fresh {
            if f.sym.resolved_preprocess == OrderingPreprocess::LdltCompress {
                stored.push(f);
            }
        }
        while stored.len() > p.max_stored {
            stored.remove(0);
        }
        self.reanalysis_state.stored = stored;
        self.reanalysis_state.last_report = Some(report);
    }

    pub fn factor(&mut self, matrix: &CscMatrix, check_inertia: Option<Inertia>) -> FactorStatus {
        self.factor_impl(matrix, check_inertia, None)
    }

    /// Body of [`Solver::factor`]. `reentry_pattern_reused` is `Some` only
    /// on the ordering-escalation re-entry, which keeps the pattern
    /// fingerprint (so the escalation latch survives) and would otherwise
    /// report its outer call's fresh analysis as a reuse (issue #215).
    fn factor_impl(
        &mut self,
        matrix: &CscMatrix,
        check_inertia: Option<Inertia>,
        reentry_pattern_reused: Option<bool>,
    ) -> FactorStatus {
        // Step 0: reject non-finite input. A single +∞ / -∞ / NaN
        // entry sends the BK pivot-search loop into pathological
        // behavior (every threshold test fails against the inf
        // column max; pivots cascade indefinitely). Caught upstream:
        // dtoc2 iter 1 was shipping 103 inf entries from IPOPT's
        // δ_w bump that overflowed beyond 1e308 — feral spun until
        // timeout. Fail fast with a clear message so the IPM driver
        // can decide to back off δ_w. O(nnz), allocation-free.
        // See `dev/journal/2026-05-17-01.org` §08:00 (dtoc2 root
        // cause), §11:50 (input-validation fix).
        if let Some(k) = first_non_finite(&matrix.values) {
            let v = matrix.values[k];
            return FactorStatus::FatalError(FeralError::InvalidInput(format!(
                "matrix value at nnz index {k} is non-finite ({v}); \
                 fix the upstream computation before calling factor()"
            )));
        }
        // Step 1: pattern identity. The exact compare against the stored
        // pattern (issue #121) decides reuse; the fingerprint is only a
        // fast reject and the key of the MC64 scaling cache.
        //
        // Issue #237: `last_pattern` and `last_pattern_fingerprint` are
        // set and cleared together (symbolic success, race adoption,
        // invalidation), so when the exact compare succeeds the stored
        // fingerprint IS this matrix's fingerprint and hashing it again
        // (SipHash over col_ptr + row_idx, ~half the per-call work
        // outside the driver on a 6 M-nnz KKT) is skipped. A mismatch
        // usually exits the compare early; then, and on a first call,
        // the fingerprint is computed as before.
        let exact_pattern_match = self
            .last_pattern
            .as_ref()
            .is_some_and(|p| p.matches(matrix));
        let fp = match (exact_pattern_match, self.last_pattern_fingerprint) {
            (true, Some(stored)) => stored,
            _ => PatternFingerprint::of(matrix),
        };

        // Issue #52 (Phase B): rotate the per-call profiler arcs.
        // Always reset `last_symbolic_profiler` (the symbolic block
        // below may or may not run); it stays `None` on cache hits.
        // The numeric `last_profiler` is replaced with a fresh arc
        // when profiling is enabled — the report reflects this single
        // `factor()` call, not the accumulation across calls. Both
        // stay `None` when `profiling_enabled = false`, in which case
        // every gate downstream short-circuits on the cold path.
        self.last_symbolic_profiler = None;
        self.last_profiler = if self.profiling_enabled {
            Some(Arc::new(Mutex::new(Profiler::new())))
        } else {
            None
        };

        // Issue #52 (Phase A): sample the symbolic-cache-hit signal
        // *before* the cache-miss invalidation below clears
        // `last_pattern_fingerprint`. `last_symbolic` is kept in
        // lockstep with `last_pattern_fingerprint` (both set together
        // after a successful symbolic, both cleared together in the
        // invalidation block and in `invalidate_symbolic_cache`), so a
        // matching fingerprint guarantees the cached symbolic will be
        // reused on this call. Sampling at entry — rather than at the
        // success branch — keeps the signal honest even if downstream
        // work fails after the symbolic has already been reused.
        // The cache is valid only when the fingerprint matches AND the exact
        // stored pattern matches (issue #121): the fingerprint is a fast
        // reject; an equal fingerprint is confirmed by the O(n + nnz) compare
        // so a hash collision can never reuse a stale symbolic.
        let cache_valid = self.last_pattern_fingerprint == Some(fp) && exact_pattern_match;
        // The reported reuse signal; the escalation re-entry passes its
        // outer call's value through.
        let pattern_reused = reentry_pattern_reused.unwrap_or(cache_valid);

        // Step 2: invalidate cache on pattern change.
        if !cache_valid {
            self.last_symbolic = None;
            self.last_pattern = None;
            self.last_factors = None;
            self.last_inertia = None;
            self.last_pattern_fingerprint = None;
            // Warm auto-arm signal is pattern-bound: a new pattern
            // means the prior n_delayed observation no longer applies.
            self.prev_max_n_delayed_in = None;
            self.auto_arm_latched = false;
            // Issue #102 follow-up: a new pattern re-tries the fill-preferred
            // (fast) ordering; escalation is re-decided from its pivot growth.
            self.ordering_escalated = false;
            // Track B2: the MC64 scaling cache is keyed on the
            // pattern fingerprint; a new pattern voids it.
            self.mc64_scaling_cache = None;
            // Issue #237: so is the InfNorm reuse cache.
            self.infnorm_cache = None;
            // Issue #51: sticky Auto pick is also pattern-bound.
            self.auto_picked_strategy = None;
            // N4: the "MC64 retry tried and not adopted" latch is keyed on
            // the pattern fingerprint — a new pattern may not be singular,
            // so the retry is allowed to run again.
            self.mc64_retry_not_adopted = false;
            // The race is pattern-bound: a new pattern re-races.
            self.race_result = None;
            // Issue #227: the store, trial budget and latches are
            // per pattern.
            self.reanalysis_state = ReanalysisState::default();
        }
        // Issue #227: per-call bookkeeping (the escalation re-entry is
        // part of its outer call). Diagnostic only; nothing numeric reads
        // it.
        if reentry_pattern_reused.is_none() {
            let st = &mut self.reanalysis_state;
            st.factor_index = st.factor_index.saturating_add(1);
            st.reanalysed_now = false;
            st.last_report = None;
        }

        // Step 2.5: the measured ordering race (issue #203). Runs at
        // most once per pattern, before the symbolic below, and may
        // replace `self.ordering` and pre-populate the symbolic cache
        // with the winner's analysis. `race_arms` is empty by default,
        // so this is a single `len()` check on every existing path.
        if self.race_arms.len() >= 2 && self.race_result.is_none() {
            self.run_ordering_race(matrix);
        }

        // Step 3: ensure symbolic is cached.
        if self.last_symbolic.is_none() {
            // Issue #52 (Phase B): when profiling is enabled, inject
            // a fresh `Arc<Mutex<SymbolicProfiler>>` into a per-call
            // clone of `snode_params`. The clone is needed because
            // `symbolic_factorize_with_method` takes `&SupernodeParams`
            // and the field on `Solver` must keep its caller-supplied
            // configuration intact across factor() calls. When
            // profiling is off, we pass `&self.snode_params` directly
            // — zero allocation, byte-identical to pre-issue-52
            // behavior.
            // Issue #102 follow-up: after escalation, force `LdltCompress`
            // (its MC64 matching stabilizes the near-singular pivots the fast
            // `None` ordering mishandled). Otherwise use the caller's config.
            let escalated = self.ordering_escalated;
            let result = if self.profiling_enabled || escalated {
                let mut sp = self.snode_params.clone();
                if self.profiling_enabled {
                    let arc = Arc::new(Mutex::new(SymbolicProfiler::new()));
                    self.last_symbolic_profiler = Some(Arc::clone(&arc));
                    sp.symbolic_profiler = Some(arc);
                }
                if escalated {
                    sp.preprocess = crate::symbolic::OrderingPreprocess::LdltCompress;
                }
                // `OrderingMethod` is no longer `Copy` (the `External`
                // variant carries a `Vec`); clone the configured ordering.
                symbolic_factorize_with_method(matrix, &sp, self.ordering.clone())
            } else {
                symbolic_factorize_with_method(matrix, &self.snode_params, self.ordering.clone())
            };
            match result {
                Ok(sym) => {
                    self.symbolic_call_count += 1;
                    self.last_symbolic = Some(sym);
                    // Issue #227: where the cached analysis came from (the
                    // escalation re-entry computes the #102 analysis).
                    self.reanalysis_state.incumbent_origin = if reentry_pattern_reused.is_some() {
                        AnalysisOrigin::Escalation {
                            k: self.reanalysis_state.factor_index,
                        }
                    } else {
                        AnalysisOrigin::Initial
                    };
                    self.last_pattern_fingerprint = Some(fp);
                    // Store the exact pattern (issue #121) so a future
                    // fingerprint hit is confirmed by an exact compare, never
                    // reused on a hash collision. Cloned only on a cache miss.
                    self.last_pattern = Some(Arc::new(InputPattern::of(matrix)));
                }
                Err(e) => return FactorStatus::FatalError(e),
            }
        }
        // Step 3.5: ensure the parallel `ThreadPool` is built when
        // we're about to dispatch the parallel driver. Done *before*
        // the immutable `symbolic` borrow below so the mutable borrow
        // on `self.parallel_pool` doesn't collide. The pool persists
        // across `factor()` calls — see the field doc on
        // `parallel_pool` for the issue #19 motivation. The clone is
        // an `Arc::clone` (one atomic refcount bump) — the pool
        // itself stays put.
        let pool = if self.use_parallel {
            self.ensure_parallel_pool()
        } else {
            None
        };

        // Safe: just-set above or already Some.
        let symbolic = match &self.last_symbolic {
            Some(s) => s,
            None => unreachable!("symbolic just populated"),
        };

        // Issue #249: the analysis already passed the budget on the
        // sequential driver's predicted peak. The parallel driver holds
        // more (a frontier of finished subtree blocks, one workspace per
        // worker), and its prediction is a bound over every schedule. When
        // that bound exceeds the budget, run this factorization on the
        // sequential driver instead (same factors, bit-exact; issue #154's
        // no-pool path), so the budget costs speed, not a refusal. A
        // one-worker pool runs the sequential driver anyway.
        let pool = match (pool, self.snode_params.max_factor_bytes) {
            (Some(p), Some(budget))
                if p.current_num_threads() > 1
                    && symbolic
                        .work_estimate()
                        .peak_bytes_parallel(p.current_num_threads())
                        > budget =>
            {
                self.budget_forced_sequential = true;
                None
            }
            (p, _) => {
                self.budget_forced_sequential = false;
                p
            }
        };

        // Step 3.6: warm cascade-break auto-arm. If the prior factor
        // on this pattern produced a supernode with n_delayed_in >=
        // β·n, locally arm cascade_break for this call. User-set
        // cascade_break_* takes precedence (auto-arm only fills in
        // when both are None). The effective params is a clone — we
        // never mutate self.numeric_params here so the user's
        // configuration survives across factor() calls.
        let auto_arm_fires = match (
            self.auto_cascade_break_beta,
            self.prev_max_n_delayed_in,
            self.numeric_params.cascade_break_ratio,
        ) {
            (Some(_), _, None) if self.auto_arm_latched => true,
            (Some(beta), Some(prev), None) => {
                let fires = (prev as f64) >= beta * (symbolic.n as f64);
                if fires {
                    self.auto_arm_latched = true;
                }
                fires
            }
            _ => false,
        };
        let effective_params: NumericParams = if auto_arm_fires {
            if std::env::var("FERAL_AUTO_CB_DEBUG").is_ok() {
                eprintln!(
                    "[auto-cb] armed: prev_max_n_delayed_in={} n={} β={:.3}",
                    self.prev_max_n_delayed_in.unwrap_or(0),
                    symbolic.n,
                    self.auto_cascade_break_beta.unwrap_or(0.0),
                );
            }
            let mut p = self.numeric_params.clone();
            p.cascade_break_ratio = Some(0.5);
            if p.cascade_break_eps.is_none() {
                p.cascade_break_eps = Some(crate::numeric::factorize::DEFAULT_CASCADE_BREAK_EPS);
            }
            p
        } else {
            if std::env::var("FERAL_AUTO_CB_DEBUG").is_ok()
                && self.auto_cascade_break_beta.is_some()
            {
                eprintln!(
                    "[auto-cb] not armed: prev_max_n_delayed_in={:?} n={} β={:.3}",
                    self.prev_max_n_delayed_in,
                    symbolic.n,
                    self.auto_cascade_break_beta.unwrap_or(0.0),
                );
            }
            self.numeric_params.clone()
        };

        // Step 3.7: issue #38 — MA57-style static-pivot perturbation.
        // `static_pivot_threshold = Some(t)` is a *relative* threshold;
        // the absolute floor `static_pivot_floor = t · ‖·‖∞` it implies
        // is applied by the BK pivot kernels to pivots of the SCALED
        // matrix `D·A·D`. Finding N2 (`dev/research/repo-review-2026-06-09.md`):
        // the floor must therefore be derived from `‖D·A·D‖∞`, not the
        // unscaled user `‖A‖∞` — under a norm-normalizing scaling
        // (InfNorm / MC64) the two norms differ by the scaling ratio, so
        // an unscaled floor made `t` behave like a different value in
        // pivot space. The conversion now lives in
        // `factorize::apply_post_scaling_overrides`, alongside the F-01
        // null-pivot floor, where the scaled ∞-norm is already in hand.
        let mut effective_params = effective_params;

        // N1 (dev/research/repo-review-2026-06-09.md): sync the user-facing
        // FMA opt-in (`NumericParams::fma`, set by `with_fma`) into the BK
        // params the dense kernels actually read (`bk.fma`). Without this the
        // toggle was a silent no-op: `with_fma(true)` set `numeric_params.fma`
        // but every BK call site consumes `&params.bk`, whose `fma` field
        // stayed at its `false` default, so the documented ~2× FMA kernels
        // (issue #8) never dispatched through the public API. `effective_params`
        // is the single funnel feeding both the sequential and parallel
        // multifrontal drivers, so syncing here covers every factor() path.
        effective_params.bk.fma = effective_params.fma;
        // Issue #257: the numeric phase polls the same `Interrupt` as the
        // symbolic one. The dense frontal factor sees only `params.bk`, so
        // it goes there; the Solver's interrupt is the single source.
        effective_params.bk.interrupt = self.snode_params.interrupt.clone();

        // Step 3.75: Issue #51 — sticky Auto pick. The Auto pipeline
        // (`compute_scaling_auto_with_cache`) is value-aware on two
        // levels: the picker (`pick_scaling_strategy`, issue #47 skips
        // explicit-zero entries) and Policy-4 post-fallback
        // (InfNorm-spread / off-diag-ratio guards). Either can flap
        // between IPM iterations on a fixed pattern, making MC64 rerun
        // from scratch and turning `factor_5` on powerflow22 into a
        // 53 s pure-numeric job (vs 1 s with sticky InfNorm).
        //
        // Strategy: let the first Auto call run the full pipeline to
        // capture both picker and Policy-4 outcomes, then *stash the
        // resolved strategy* in `auto_picked_strategy` (derived from
        // `ScalingInfo` below in the success branch). Every subsequent
        // factor on the same pattern bypasses Auto and uses the
        // resolved strategy directly — mirrors MUMPS ICNTL(7) / SSIDS
        // `options%ordering`: decide once at first call, persist for
        // every refactor on the cached structure.
        if matches!(effective_params.scaling, ScalingStrategy::Auto) {
            if let Some(picked) = &self.auto_picked_strategy {
                effective_params.scaling = picked.clone();
            }
        }

        // Step 3.8: Track B2 — value-bounded MC64 scaling cache. When
        // a prior factor on this exact pattern produced an MC64
        // scaling (`ScalingInfo::Applied`) and the current matrix's
        // values have not drifted past the matching's diagonal-
        // dominance bound, reuse the cached scaling vector instead of
        // rerunning the Hungarian (~4 s on rocket_12800). The reuse
        // is injected as `ScalingStrategy::External`, which the
        // numeric prologue's `compute_scaling_with_cache` resolves in
        // O(n). The value-bound check (`mc64_value_bound_passes`) is
        // the correctness gate that keeps this from reintroducing the
        // #38 iter-0-scaling-on-iter-N inertia drift: on drift it
        // rejects and we fall through to a fresh MC64 — same path as
        // the cache being absent. See
        // `dev/plans/mc64-value-bounded-cache.md`.
        // Issue #237: opt-in InfNorm reuse. Only on the InfNorm route
        // (explicit, or Auto pinned to it above — the first call of a
        // pattern is never pinned, so it always computes fresh), for the
        // pattern the vector was computed on, within the age limit, and
        // only if one equilibration pass says the vector still keeps
        // every row of D·A·D within the ratio guard.
        let infnorm_reuse_hit = match (&self.infnorm_reuse, &mut self.infnorm_cache) {
            (Some(policy), Some(c))
                if matches!(effective_params.scaling, ScalingStrategy::InfNorm)
                    && c.fingerprint == fp
                    && c.age < policy.max_age =>
            {
                let pass = match pool.as_ref() {
                    Some(p) => p.install(|| {
                        crate::scaling::infnorm::rows_within_ratio(
                            matrix,
                            &c.scaling,
                            policy.max_row_ratio,
                        )
                    }),
                    None => crate::scaling::infnorm::rows_within_ratio(
                        matrix,
                        &c.scaling,
                        policy.max_row_ratio,
                    ),
                };
                if pass {
                    c.age += 1;
                    effective_params.scaling = ScalingStrategy::External(c.scaling.clone());
                }
                pass
            }
            _ => false,
        };
        if infnorm_reuse_hit {
            self.infnorm_reuse_hit_count += 1;
        }

        let scaling_cache_hit = if self.mc64_cache_enabled {
            match &self.mc64_scaling_cache {
                Some(c)
                    if c.fingerprint == fp
                        && mc64_value_bound_passes(matrix, &c.scaling, &c.validity) =>
                {
                    effective_params.scaling = ScalingStrategy::External(c.scaling.clone());
                    true
                }
                _ => false,
            }
        } else {
            false
        };
        if scaling_cache_hit {
            self.mc64_cache_hit_count += 1;
        }

        // Issue #52 (Phase B): inject the per-call numeric profiler
        // into `effective_params` so the multifrontal drivers
        // accumulate per-supernode timings. Cloning the Arc bumps a
        // refcount only; the underlying profiler stays at the
        // `self.last_profiler` location so the report accessor can
        // read it after factor() returns. No-op when profiling is off
        // (`last_profiler` is `None`, the gate in the driver fires
        // on the cold path).
        if let Some(arc) = self.last_profiler.as_ref() {
            effective_params.profiler = Some(Arc::clone(arc));
        }

        // Issue #56 Lever A.2: hand the symbolic-cache reuse signal to
        // the numeric drivers so they can take the permute-cache fast
        // path. `pattern_reused` is computed above (line 774) at the
        // same point the symbolic cache is consulted; both signals
        // share the same fingerprint contract, so a `true` value here
        // implies the workspace's cached permute structure is still
        // valid for this matrix.
        effective_params.pattern_reused_hint = cache_valid;

        // Step 4: numeric factor via the pooled workspace; map errors.
        // Both drivers share the same signature and a bit-exact
        // contract; pick by the `use_parallel` toggle. When parallel
        // is on and a pool was successfully built, run the
        // dispatcher inside `pool.install(...)` so any `rayon::scope`
        // / `rayon::current_thread_index` calls inside the parallel
        // driver use this pool's workers instead of the global pool.
        // The dispatcher inside
        // `factorize_multifrontal_parallel_with_workspace` may still
        // route to the sequential driver via
        // `should_parallelize_assembly`; in that case `install` is a
        // no-op on the inner code that doesn't touch rayon.
        //
        // Issue #154: when `use_parallel` is on but the pool could
        // NOT be built, fall back to the *sequential* driver rather
        // than running the parallel one bare. Running it bare means
        // running it on the global rayon pool, which defeats the
        // isolation this per-`Solver` pool exists to provide, and
        // arrives exactly when nesting is least welcome — `build()`
        // only fails when threads cannot be spawned at all
        // (`wasm32-wasip1`) or the host is already out of them
        // (`RLIMIT_NPROC`, cgroup `pids.max`). The two drivers are
        // bit-exact, so this is a scheduling fallback, not a
        // numerical one.
        //
        // Issue #153: hand the previous factor (same pattern — a pattern
        // change already dropped it at Step 2) to the workspace so the
        // drivers reuse its per-front output buffers instead of
        // allocating ~6 Vecs per supernode. Taking it here changes no
        // observable state: every path below either stores the new
        // factor or sets `last_factors = None`, and `factor_impl` never
        // reads `last_factors`. Memory only — the reused buffers are
        // fully re-initialized (tests/factor_output_recycling.rs).
        self.workspace.begin_recycle(self.last_factors.take());
        // Issues #237, #268: `last_pattern` is this matrix's pattern,
        // compared or copied above. The permute cache shares it, and its
        // warm path does not compare again. Consumed by the driver (one
        // call only).
        self.workspace.input_pattern = self.last_pattern.clone();
        let result = Self::dispatch_numeric(
            self.use_parallel,
            pool.as_ref(),
            &mut self.workspace,
            matrix,
            symbolic,
            &effective_params,
        );
        // Issue #237: paths that never reach the permute (dense fast
        // path) leave the handle set; never let it outlive this call.
        self.workspace.input_pattern = None;

        // Issue #65: inertia-guided MC64 scaling fallback. When the user
        // configured `Auto`, the resolved scaling was NOT MC64, and the
        // factor force-accepted zero pivots (`inertia.zero > 0` — the
        // singular signature), re-run with `Mc64Symmetric` and adopt it
        // iff it strictly reduces the zero count. On ill-conditioned but
        // effectively full-rank indefinite KKTs (e.g. sawpath, cond≈4e20)
        // the InfNorm/Identity BK sequence collapses ~100 pivots to the
        // working-precision floor and reports a wrong, rank-deficient
        // inertia; MC64's symmetric matching pulls large entries onto the
        // diagonal so the sequence never hits the floor, recovering the
        // true inertia. MC64 cannot change rank, so on a GENUINELY
        // singular matrix the retry also force-accepts zeros, the
        // strict-improvement gate fails, and the original factor is kept
        // (cost: one wasted factorization). The gate is `Auto` only —
        // explicit InfNorm/Identity/MC64 are respected as configured.
        // Adoption pins the sticky-Auto strategy (below) to MC64 so every
        // refactor on this pattern skips the retry. See
        // `dev/research/issue-65-mc64-scaling-fallback.md`.
        let mut mc64_fallback_adopted = false;
        // N4: did the retry factorization run this call, and did it end in
        // non-adoption? Mirror the `mc64_fallback_adopted` pattern — set
        // locals inside the move-consuming `match`, apply to `self` after.
        let mut mc64_retry_ran = false;
        let mut mc64_retry_not_adopted_now = false;
        let result = match result {
            Ok((factors, inertia))
                if matches!(self.numeric_params.scaling, ScalingStrategy::Auto)
                    && !matches!(effective_params.scaling, ScalingStrategy::Mc64Symmetric)
                    // N4: per-pattern latch — once the retry ran and was not
                    // adopted (genuinely singular), do not re-pay it on every
                    // subsequent same-pattern factor().
                    && !self.mc64_retry_not_adopted
                    && inertia.zero > 0 =>
            {
                mc64_retry_ran = true;
                let first_zero = inertia.zero;
                let mut retry_params = effective_params.clone();
                retry_params.scaling = ScalingStrategy::Mc64Symmetric;
                if let Some(arc) = self.last_profiler.as_ref() {
                    retry_params.profiler = Some(Arc::clone(arc));
                }
                // Same #154 pool-or-sequential dispatch as the initial
                // factor above — never the parallel driver bare.
                // Issue #237: same matrix, same validation as above.
                self.workspace.input_pattern = self.last_pattern.clone();
                let retry = Self::dispatch_numeric(
                    self.use_parallel,
                    pool.as_ref(),
                    &mut self.workspace,
                    matrix,
                    symbolic,
                    &retry_params,
                );
                self.workspace.input_pattern = None;
                match retry {
                    Ok((rf, ri)) if ri.zero < first_zero => {
                        effective_params.scaling = ScalingStrategy::Mc64Symmetric;
                        mc64_fallback_adopted = true;
                        Ok((rf, ri))
                    }
                    // Issue #257 (as #195's review found for #194): an
                    // interrupt is not evidence about MC64, since the retry
                    // never finished. Propagate it, deliberately discarding
                    // the usable first factor: the host asked to stop, and
                    // its own deadline check owns the outcome. Leave
                    // `mc64_retry_not_adopted` disarmed: that latch is keyed
                    // on the pattern, so arming it would suppress the #65
                    // rescue for the rest of an IPM solve.
                    Err(e @ FeralError::Interrupted { .. }) => Err(e),
                    // MC64 did not improve the zero count (e.g. the matrix
                    // is genuinely singular) or it errored — keep the
                    // original factor. N4: latch so subsequent same-pattern
                    // factor()s skip this wasted retry entirely.
                    _ => {
                        mc64_retry_not_adopted_now = true;
                        Ok((factors, inertia))
                    }
                }
            }
            other => other,
        };
        if mc64_fallback_adopted {
            self.mc64_scaling_fallback_count += 1;
        }
        // N4: observability + latch. Count every retry that ran; arm the
        // per-pattern latch when the retry was not adopted so a genuinely
        // singular pattern pays the wasted second factorization at most once.
        if mc64_retry_ran {
            self.mc64_retry_attempts += 1;
        }
        if mc64_retry_not_adopted_now {
            self.mc64_retry_not_adopted = true;
        }

        // Issue #38: invalidate the one-shot MC64 cache that the
        // symbolic phase populated for the immediately-following
        // numeric reuse. The cache stores the iter-0 Hungarian
        // matching, dual variables, and column maxes; an IPM driver
        // calls `factor()` repeatedly on the same pattern with new
        // values, and reusing iter-0 scaling on iter-N matrix silently
        // corrupts inertia and (eventually) explodes factor cost. See
        // `dev/journal/2026-05-16-30.org` §17:25 and the rocket_12800
        // / pinene_3200 reproducers. The cache stays valid for the
        // *first* numeric call after symbolic (values match by
        // construction); clearing it here means call #2+ falls through
        // to a fresh `compute_symmetric(matrix)` against current values.
        // Cost: one extra MC64 (~100–200 ms on n≈1e5) per warm refactor
        // when scaling resolves to `Mc64Symmetric`; correctness wins.
        if let Some(s) = self.last_symbolic.as_mut() {
            s.cached_mc64 = None;
        }
        // Issue #262: the dense kernels refuse a front whose assembly or
        // elimination overflowed, so an `Ok` factor is finite. That used to be stored and reported as `Success`, with
        // an inertia counted from non-finite pivots. The `Err` arm below
        // clears the stored factor so `solve()` cannot use a previous one.
        debug_assert!(result
            .as_ref()
            .map_or(true, |(f, _)| f.first_non_finite_entry().is_none()));
        match result {
            Ok((factors, inertia)) => {
                // Step 5: stash; PartialSingular maps to Singular.
                let partial_singular = matches!(
                    factors.scaling_info,
                    crate::scaling::ScalingInfo::PartialSingular { .. }
                );
                // Issue #51: derive the sticky-Auto pin from the
                // resolved `ScalingInfo`. Runs only when the user
                // configured `Auto` and we haven't stashed a pick yet
                // — i.e. exactly once per pattern (the field clears on
                // pattern change). Maps the Auto pipeline's actual
                // outcome (picker output + Policy-4 fallback) to the
                // concrete strategy that next factor()'s effective
                // params should use.
                if self.auto_picked_strategy.is_none()
                    && matches!(self.numeric_params.scaling, ScalingStrategy::Auto)
                {
                    use crate::scaling::ScalingInfo;
                    let resolved = if mc64_fallback_adopted {
                        // Issue #65: the picker's choice mis-factored
                        // (spurious zeros) and the MC64 retry rescued it.
                        // Pin MC64 so every refactor on this pattern uses
                        // it directly and skips the retry. (Without this
                        // the picker — `pick_scaling_strategy` — would
                        // re-pin InfNorm and every iterate would re-pay
                        // the retry.)
                        ScalingStrategy::Mc64Symmetric
                    } else {
                        match &factors.scaling_info {
                            // Policy-4 fired: pin to InfNorm to preserve
                            // the fallback decision on every refactor.
                            ScalingInfo::Mc64FallbackToInfnorm { .. } => ScalingStrategy::InfNorm,
                            // Partial Hungarian still produced a real MC64
                            // result; keep dispatching through it.
                            ScalingInfo::PartialSingular { .. } => ScalingStrategy::Mc64Symmetric,
                            // No scaling applied → pin to Identity.
                            ScalingInfo::NotApplied => ScalingStrategy::Identity,
                            // The picker's choice survived Auto's checks.
                            // Use `pick_scaling_strategy` once to recover
                            // which concrete variant it was (Identity /
                            // InfNorm / Mc64Symmetric); from here on it
                            // never re-evaluates.
                            ScalingInfo::Applied => pick_scaling_strategy(matrix),
                        }
                    };
                    self.auto_picked_strategy = Some(resolved);
                }
                // Issue #237: refresh the InfNorm reuse cache after a fresh
                // InfNorm computation (route InfNorm now, explicit or
                // pinned just above, and not a reuse hit). Any other
                // route drops it.
                if self.infnorm_reuse.is_some() && !infnorm_reuse_hit {
                    let route_infnorm =
                        matches!(effective_params.scaling, ScalingStrategy::InfNorm)
                            || (matches!(effective_params.scaling, ScalingStrategy::Auto)
                                && matches!(
                                    self.auto_picked_strategy,
                                    Some(ScalingStrategy::InfNorm)
                                ));
                    self.infnorm_cache = if route_infnorm && !mc64_fallback_adopted {
                        Some(InfNormCache {
                            fingerprint: fp,
                            scaling: factors.scaling.clone(),
                            age: 0,
                        })
                    } else {
                        None
                    };
                }
                // Issue #24: bump the MC64-fallback counter so callers
                // can poll a single number to detect "Auto promised
                // matching, actually got InfNorm" without inspecting
                // per-factor state.
                if factors.scaling_info.is_mc64_fallback() {
                    self.mc64_fallback_count += 1;
                }
                // Record the max per-supernode n_delayed_in seen on
                // this factor so the next factor() on the same
                // pattern can warm-arm cascade_break. See
                // `with_auto_cascade_break` for the policy.
                self.prev_max_n_delayed_in = Some(
                    factors
                        .node_factors
                        .iter()
                        .map(|nf| nf.n_delayed_in)
                        .max()
                        .unwrap_or(0),
                );
                // Track B2: maintain the value-bounded MC64 scaling
                // cache. This block runs only on a cache *miss*
                // (`!scaling_cache_hit`); the injected-`External` reuse
                // path keeps its existing entry untouched. On a miss,
                // if this factor ran the MC64 Hungarian to completion,
                // install a fresh entry so the next warm factor on this
                // pattern can skip the ~seconds-scale Hungarian.
                //
                // Issue #49: `ScalingInfo::Applied` alone is NOT a
                // sufficient gate. `compute_infnorm` (and `External`)
                // also report `Applied` — it means only "a non-trivial
                // scaling was applied, the solve must undo it", not
                // "MC64 ran". Caching an InfNorm vector here is both
                // pointless (InfNorm is O(nnz) — there is nothing
                // expensive to amortize) and a staleness hazard: the
                // warm-hit path would replay a stale iter-0 InfNorm
                // scaling on a drifted iter-N matrix. So additionally
                // require the effective strategy to have *run* the
                // Hungarian: explicit `Mc64Symmetric`, or `Auto` that
                // `pick_scaling_strategy` routes to `Mc64Symmetric`.
                // `Auto`'s Policy-4 / spread fallbacks report
                // `Mc64FallbackToInfnorm` and `PartialSingular` reports
                // its own variant — both already excluded by requiring
                // `Applied`. On any non-MC64 outcome drop the cache so
                // a later genuine MC64 reinstalls it.
                // Issue #51: widen the gate to include
                // `ScalingInfo::PartialSingular`. MC64 with a partial
                // matching still produced a real Hungarian result —
                // the unmatched positions land at `scaling[i] = 1.0`
                // (mc64.rs:222) and the matched positions carry the
                // true dual scaling. Caching this is correctness-safe
                // (the value-bound check still gates reuse) and is
                // what made factor_5 on powerflow22 take 53 s instead
                // of 1 s before this widening: every IPM iter on a
                // structurally rank-deficient KKT reran the Hungarian.
                let mc64_ran = matches!(
                    factors.scaling_info,
                    crate::scaling::ScalingInfo::Applied
                        | crate::scaling::ScalingInfo::PartialSingular { .. }
                ) && match &effective_params.scaling {
                    ScalingStrategy::Mc64Symmetric => true,
                    ScalingStrategy::Auto => matches!(
                        pick_scaling_strategy(matrix),
                        ScalingStrategy::Mc64Symmetric
                    ),
                    // InfNorm, Identity, or a user-supplied External:
                    // not an MC64 Hungarian result — never cache.
                    ScalingStrategy::InfNorm
                    | ScalingStrategy::Identity
                    | ScalingStrategy::External(_) => false,
                };
                if self.mc64_cache_enabled && !scaling_cache_hit {
                    if mc64_ran {
                        let scaling = factors.scaling.clone();
                        let validity = precompute_mc64_validity(matrix, &scaling);
                        self.mc64_scaling_cache = Some(Mc64ScalingCache {
                            fingerprint: fp,
                            scaling,
                            validity,
                        });
                    } else {
                        self.mc64_scaling_cache = None;
                    }
                }
                self.last_factors = Some(factors);
                self.last_inertia = Some(inertia.clone());
                // Issue #52 (Phase A): record stats alongside the
                // factor itself. Two unconditional integer writes.
                self.last_nnz_a = Some(matrix.nnz());
                self.last_pattern_reused = Some(pattern_reused);

                // Issue #102 follow-up: escalate the ordering on catastrophic
                // pivot growth. `OrderingPreprocess::Auto`'s fill verify can
                // drop a `LdltCompress` the matrix numerically *needs* (its
                // MC64 matching stabilizes near-singular ±ε diagonals); this
                // is invisible to symbolic fill but shows as huge pivot growth
                // in the resulting factor (e.g. cont5_2_4_l's late IPM KKTs:
                // ~4e32 with None vs ~1e15 with LdltCompress, breaking IPM
                // convergence). When growth exceeds the ceiling and Auto did
                // drop an available LdltCompress, re-factor with LdltCompress.
                // Growth is checked first (cheap); the O(nnz) predicate probe
                // only runs in the rare high-growth case. Clears just the
                // symbolic cache (keeps the pattern fingerprint, so the
                // escalation latch survives the recursive re-factor).
                if !self.ordering_escalated
                    && self.snode_params.preprocess == crate::symbolic::OrderingPreprocess::Auto
                {
                    if let Some(limit) = self.ordering_escalation_growth {
                        // Issue #237: the O(1) preprocess test runs first
                        // and the pivot extent is computed in one pass
                        // (it was two: min and max each walked every
                        // node's D, ~6 ms per call at 80k supernodes).
                        // All three conditions are pure, so the order
                        // changes no outcome.
                        let dropped_compress = self.last_symbolic.as_ref().is_some_and(|s| {
                            s.resolved_preprocess == crate::symbolic::OrderingPreprocess::None
                        });
                        let growth = if dropped_compress {
                            match self
                                .last_factors
                                .as_ref()
                                .and_then(|f| f.pivot_magnitude_extent())
                            {
                                Some((mn, mx)) if mn > 0.0 => mx / mn,
                                _ => 0.0,
                            }
                        } else {
                            0.0
                        };
                        if dropped_compress
                            && growth > limit
                            && crate::symbolic::pick_ordering_preprocess(matrix)
                                == crate::symbolic::OrderingPreprocess::LdltCompress
                        {
                            self.ordering_escalated = true;
                            self.last_symbolic = None;
                            return self.factor_impl(matrix, check_inertia, Some(pattern_reused));
                        }
                    }
                }
                // Issue #227: re-analysis events on the stored factor. Under
                // `Never` (the default) this is the only line that reads
                // the policy, and the factor and status are untouched. On
                // the #102 escalation re-entry (the outer call returns this
                // call's status) the event is the escalation itself: the
                // stored value-dependent analyses are trialled against the
                // fresh escalated one.
                let (partial_singular, inertia) =
                    if matches!(self.reanalysis, ReanalysisPolicy::Never) {
                        (partial_singular, inertia)
                    } else {
                        self.reanalysis_events(
                            matrix,
                            &effective_params,
                            pool.as_ref(),
                            reentry_pattern_reused.is_some(),
                        );
                        // An adoption replaced the stored factor; the status
                        // follows the factor handed to the caller.
                        match (&self.last_factors, &self.last_inertia) {
                            (Some(f), Some(i)) => (
                                matches!(
                                    f.scaling_info,
                                    crate::scaling::ScalingInfo::PartialSingular { .. }
                                ),
                                i.clone(),
                            ),
                            _ => (partial_singular, inertia),
                        }
                    };
                // Issue #262: an adopted trial factor came through the same
                // kernels, so it is finite too.
                debug_assert!(self
                    .last_factors
                    .as_ref()
                    .is_none_or(|f| f.first_non_finite_entry().is_none()));
                if partial_singular {
                    FactorStatus::Singular
                } else if let Some(expected) = check_inertia {
                    if inertia == expected {
                        FactorStatus::Success
                    } else {
                        // Keep the factor stored — caller may
                        // still solve() against it. Mirrors Ipopt
                        // SYMSOLVER_WRONG_INERTIA semantics.
                        FactorStatus::WrongInertia {
                            actual: inertia,
                            expected,
                        }
                    }
                } else {
                    FactorStatus::Success
                }
            }
            Err(FeralError::NumericallyRankDeficient) => {
                self.last_factors = None;
                self.last_inertia = None;
                self.last_nnz_a = None;
                self.last_pattern_reused = None;
                FactorStatus::Singular
            }
            Err(e) => {
                self.last_factors = None;
                self.last_inertia = None;
                self.last_nnz_a = None;
                self.last_pattern_reused = None;
                FactorStatus::FatalError(e)
            }
        }
    }

    /// Drop any stored numeric factor (and its inertia), so the next
    /// `solve*` returns `FeralError::NoFactor` until `factor()` runs
    /// again. Used by the C ABI when the matrix structure is replaced
    /// (X9): a protocol-violating `set_structure` → `solve` that skips
    /// `factor` must fail cleanly rather than reuse the previous
    /// structure's factor.
    ///
    /// The cached symbolic analysis and pattern fingerprint are left in
    /// place, so a same-structure re-initialization still reuses the
    /// symbolic factorization on the next `factor()`.
    pub fn invalidate_factors(&mut self) {
        self.last_factors = None;
        self.last_inertia = None;
    }

    /// Solve `A x = b` against the most recent stored factor.
    /// Returns `FeralError::NoFactor` if no factor is stored.
    /// `WrongInertia` does *not* clear the factor, so this remains
    /// callable in that state (caller's choice).
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, FeralError> {
        match &self.last_factors {
            Some(f) => solve_sparse(f, rhs),
            None => Err(FeralError::NoFactor),
        }
    }

    /// In-place [`Solver::solve`]: writes the solution into `x_out`
    /// rather than returning an owned `Vec` (issue #178 item 2).
    ///
    /// A host that already owns its right-hand-side buffer otherwise
    /// pays an allocation plus a copy-back of `n` doubles per
    /// back-solve. Bit-for-bit identical to [`Solver::solve`] on the
    /// same factor and right-hand side.
    ///
    /// Errors, in precedence order: [`FeralError::NoFactor`] when no
    /// factor is stored, then [`FeralError::DimensionMismatch`] when
    /// `x_out.len() != n`. Never panics.
    ///
    /// Aliasing `rhs` and `x_out` is unrepresentable in safe Rust —
    /// `&[f64]` and `&mut [f64]` into one allocation cannot coexist — so
    /// the compiler rejects the aliased call and this method does not
    /// need to.
    pub fn solve_into(&self, rhs: &[f64], x_out: &mut [f64]) -> Result<(), FeralError> {
        match &self.last_factors {
            Some(f) => solve_sparse_into(f, rhs, x_out),
            None => Err(FeralError::NoFactor),
        }
    }

    /// Solve with iterative refinement against the original matrix
    /// and the stored factor. Returns `FeralError::NoFactor` if no
    /// factor is stored.
    pub fn solve_refined(&self, matrix: &CscMatrix, rhs: &[f64]) -> Result<Vec<f64>, FeralError> {
        self.solve_refined_opts(matrix, rhs, RefineOptions::default())
    }

    /// [`Solver::solve_refined`] with a caller-supplied cap on the number
    /// of refinement correction steps (issue #178).
    ///
    /// `RefineOptions::default()` is bit-for-bit identical to
    /// [`Solver::solve_refined`]. `RefineOptions::with_max_steps(1)` is
    /// the case an interior-point host wants: one correction per call,
    /// leaving the convergence decision to the host's own refinement
    /// loop, which is the loop that computes the residual ratio anyone
    /// actually consults. See [`RefineOptions`] for the full semantics —
    /// notably that the cap never overrides the convergence, divergence,
    /// or plateau exits, and never returns an iterate worse than
    /// [`Solver::solve`]'s.
    pub fn solve_refined_opts(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        opts: RefineOptions,
    ) -> Result<Vec<f64>, FeralError> {
        let f = match &self.last_factors {
            Some(f) => f,
            None => return Err(FeralError::NoFactor),
        };
        let mut x = vec![0.0; f.n];
        self.refine_into(matrix, f, rhs, &mut x, opts)?;
        Ok(x)
    }

    /// In-place [`Solver::solve_refined_opts`]: writes the best-residual
    /// iterate into `x_out` (issue #178 item 2).
    ///
    /// Pass `RefineOptions::default()` for the exact behavior of
    /// [`Solver::solve_refined`]. Errors follow the same precedence as
    /// [`Solver::solve_into`] — `NoFactor` before `DimensionMismatch`,
    /// never a panic — and aliasing `rhs` with `x_out` is likewise
    /// unrepresentable in safe Rust.
    pub fn solve_refined_into(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        x_out: &mut [f64],
        opts: RefineOptions,
    ) -> Result<(), FeralError> {
        let f = match &self.last_factors {
            Some(f) => f,
            None => return Err(FeralError::NoFactor),
        };
        self.refine_into(matrix, f, rhs, x_out, opts)
    }

    /// Shared body of the single-RHS refined entry points, so the
    /// allocating and in-place forms cannot drift apart.
    fn refine_into(
        &self,
        matrix: &CscMatrix,
        factors: &SparseFactors,
        rhs: &[f64],
        x_out: &mut [f64],
        opts: RefineOptions,
    ) -> Result<(), FeralError> {
        // Issue #131 Gap A: when parallelism is on, refine through the
        // contribution-block solve core (pooled across the initial +
        // correction solves). Install on this solver's pool (built during
        // the parallel factor) so the solve uses the same worker count
        // and does not oversubscribe.
        //
        // Issue #154: if no pool was built, do not fall through to
        // rayon's global pool — no pool means threads were unavailable,
        // and reaching for a different pool does not make them available.
        //
        // Issue #177: *which core* runs is no longer a runtime decision
        // at all. The two cores use different reassociations, so a gate
        // derived from `rayon::current_num_threads()` — or from whether
        // the pool got built, or from `use_parallel` (itself defaulted
        // from `available_parallelism()`) — made the arithmetic a
        // function of the host's core count. `SolveCore::Auto` picks from
        // the factor's structure alone, so a given factor solves
        // identically on every host; `use_parallel` and the pool now
        // choose only the execution strategy, which is bit-neutral.
        match (self.use_parallel, &self.parallel_pool) {
            (true, Some(pool)) => {
                let parallel = pool.current_num_threads() > 1;
                pool.install(|| {
                    solve_sparse_refined_auto_into(matrix, factors, rhs, x_out, parallel, opts)
                })
            }
            _ => solve_sparse_refined_auto_into(matrix, factors, rhs, x_out, false, opts),
        }
    }

    /// Solve `A · X = B` for `X` against the most recent stored factor,
    /// where `B` and `X` are column-major `n × nrhs` matrices stored
    /// as flat slices of length `n * nrhs`. Returns
    /// `FeralError::NoFactor` if no factor is stored.
    ///
    /// Equivalent to `nrhs` independent `solve` calls but shares
    /// workspace and the supernodal traversal across columns.
    /// Mehrotra predictor-corrector IPM uses `nrhs = 2`. See
    /// `dev/plans/kkt-feature-gaps.md` F1.
    pub fn solve_many(&self, rhs: &[f64], nrhs: usize) -> Result<Vec<f64>, FeralError> {
        match &self.last_factors {
            Some(f) => solve_sparse_many(f, rhs, nrhs),
            None => Err(FeralError::NoFactor),
        }
    }

    /// In-place [`Solver::solve_many`]: writes the column-major solution
    /// into `x_out` (issue #178 item 2).
    ///
    /// Bit-for-bit identical to [`Solver::solve_many`]. `nrhs == 0` is a
    /// no-op. Errors follow the same precedence as
    /// [`Solver::solve_into`]: `NoFactor`, then `DimensionMismatch` when
    /// `rhs` or `x_out` is not `n * nrhs` long. Never panics.
    pub fn solve_many_into(
        &self,
        rhs: &[f64],
        nrhs: usize,
        x_out: &mut [f64],
    ) -> Result<(), FeralError> {
        let factors = match &self.last_factors {
            Some(f) => f,
            None => return Err(FeralError::NoFactor),
        };
        let n = factors.n;
        if x_out.len() != n * nrhs {
            return Err(FeralError::DimensionMismatch {
                expected: n * nrhs,
                got: x_out.len(),
            });
        }
        if nrhs == 0 {
            return Ok(());
        }
        let mut ws = SolveManyWorkspace::for_factors(factors, nrhs);
        solve_sparse_many_into(factors, rhs, nrhs, x_out, &mut ws)
    }

    /// Multi-RHS solve with per-column iterative refinement against
    /// the original matrix and the stored factor. Each column is
    /// refined independently — convergence is per-column, not all-
    /// at-once, matching the predictor-corrector use case where
    /// the two columns target different residual basins.
    pub fn solve_many_refined(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        nrhs: usize,
    ) -> Result<Vec<f64>, FeralError> {
        self.solve_many_refined_opts(matrix, rhs, nrhs, RefineOptions::default())
    }

    /// [`Solver::solve_many_refined`] with a caller-supplied cap on the
    /// number of refinement correction steps (issue #178).
    ///
    /// The cap applies **per column**, matching the per-column
    /// convergence this entry point already provides:
    /// `RefineOptions::with_max_steps(1)` gives every column at most one
    /// correction, and a column that converges sooner still stops sooner.
    /// `RefineOptions::default()` is bit-for-bit identical to
    /// [`Solver::solve_many_refined`].
    pub fn solve_many_refined_opts(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        nrhs: usize,
        opts: RefineOptions,
    ) -> Result<Vec<f64>, FeralError> {
        let n = match &self.last_factors {
            Some(f) => f.n,
            None => return Err(FeralError::NoFactor),
        };
        if nrhs == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0; n * nrhs];
        self.solve_many_refined_into(matrix, rhs, nrhs, &mut out, opts)?;
        Ok(out)
    }

    /// In-place [`Solver::solve_many_refined_opts`]: writes the
    /// column-major best-iterate solution into `x_out` (issue #178
    /// item 2).
    ///
    /// Pass `RefineOptions::default()` for the exact behavior of
    /// [`Solver::solve_many_refined`]. `nrhs == 0` is a no-op. Errors
    /// follow the same precedence as [`Solver::solve_into`]: `NoFactor`,
    /// then `DimensionMismatch`. Never panics.
    pub fn solve_many_refined_into(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        nrhs: usize,
        x_out: &mut [f64],
        opts: RefineOptions,
    ) -> Result<(), FeralError> {
        let factors = match &self.last_factors {
            Some(f) => f,
            None => return Err(FeralError::NoFactor),
        };
        let n = factors.n;
        if x_out.len() != n * nrhs {
            return Err(FeralError::DimensionMismatch {
                expected: n * nrhs,
                got: x_out.len(),
            });
        }
        if nrhs == 0 {
            return Ok(());
        }
        if rhs.len() != n * nrhs {
            return Err(FeralError::DimensionMismatch {
                expected: n * nrhs,
                got: rhs.len(),
            });
        }
        // Wide solves refine through the batched panel kernel (issue
        // #58); narrow solves (the IPM predictor-corrector, nrhs = 2)
        // keep the proven per-column loop, bit-identical.
        if nrhs >= BLAS3_REFINE_THRESHOLD {
            return solve_sparse_many_refined_into(matrix, factors, rhs, nrhs, x_out, opts);
        }
        for c in 0..nrhs {
            let src = &rhs[c * n..(c + 1) * n];
            let dst = &mut x_out[c * n..(c + 1) * n];
            self.refine_into(matrix, factors, src, dst, opts)?;
        }
        Ok(())
    }

    /// Estimate `kappa_1(A) = ||A||_1 * ||A^{-1}||_1` via the
    /// Hager-Higham 1-norm power iteration. Cost: 3-5 solves with the
    /// stored factor. Returns `FeralError::NoFactor` if no factor is
    /// stored. See `dev/research/condition-estimate.md` and F2 of
    /// `dev/plans/kkt-feature-gaps.md`.
    pub fn estimate_condition_1norm(&self, matrix: &CscMatrix) -> Result<f64, FeralError> {
        match &self.last_factors {
            Some(f) => estimate_condition_1norm(matrix, f),
            None => Err(FeralError::NoFactor),
        }
    }

    /// Two-stage quality escalation. Persistent across `factor()`
    /// calls. Returns `false` when it declines to change anything: both
    /// stages exhausted, or a stage-2 rung that cannot help (below).
    /// Mirrors `IpTSymLinearSolver::IncreaseQuality`.
    ///
    /// Stage 1 (`Baseline → ScalingEnabled`): if scaling strategy
    /// is `Identity`, flip to `InfNorm` (FERAL default). Skipped
    /// if scaling is already non-`Identity`.
    ///
    /// Stage 2 (`* → PivotRaised → Exhausted`): bump
    /// `bk.pivot_threshold`. From 0.0 jump to 0.01 (W5 special
    /// case, kept for callers that explicitly disable the threshold
    /// via `with_bk` + `BunchKaufmanParams::default`); else
    /// `min(pivtol_max, threshold^0.75)`. When the new threshold
    /// reaches `pivtol_max`, transition to `Exhausted` for the
    /// *next* call.
    ///
    /// `NumericParams::default()` already starts at
    /// `pivot_threshold = 1e-8` (MA27 default, issue #2), so for
    /// `Solver::new()` callers the W5 special case is dead and the
    /// cascade goes 1e-8 → 1e-6 → 10^-4.5 → ... → `pivtol_max`.
    ///
    /// A stage-2 rung asks for a factor with a tighter multiplier bound
    /// `|L| <= 1/u`. Measured against the stored factor, two rungs cannot
    /// deliver that, and both are declined (`false`, so the caller moves
    /// on to its next remedy, e.g. Ipopt's `δ_c`):
    ///
    /// - **Already admissible.** No pivot of the stored factor escaped the
    ///   threshold test (none floored, force-accepted, or zeroed: a factor
    ///   with a zero pivot, e.g. `ForceAccept` on a singular matrix, never
    ///   qualifies) and its realized `max |L|` already meets the next
    ///   rung's bound. The factor is a valid factorization at the higher
    ///   threshold, so refactoring cannot strengthen its stability. The
    ///   ladder is left as it is.
    /// - **The previous rung made it worse.** In a multifrontal factor a
    ///   higher threshold means more delays, and fronts that cannot delay
    ///   floor or force-accept pivots. A raise is judged once, at the next
    ///   call: if the factor at the raised threshold gave up on more pivots
    ///   (floored, zeroed or force-accepted) than the factor that prompted
    ///   the raise, or its realized growth breaks the raised bound and
    ///   exceeds the growth before, raising the threshold works against
    ///   this problem. The threshold returns to where the ladder started
    ///   and the ladder is marked `Exhausted`.
    ///
    /// Without a stored factor neither test applies, and the record of an
    /// unjudged raise is kept until a factor exists to judge it. Issue #221;
    /// `dev/research/issue-221-quality-rung-admissibility.md`.
    pub fn increase_quality(&mut self) -> bool {
        const FIRST_PIVOT_THRESHOLD: f64 = 0.01;
        const PIVOT_EXPONENT: f64 = 0.75;
        const EPS_CAP: f64 = 1e-12;

        let now = self.last_factors.as_ref().map(FactorStability::of);
        // The record is consumed only against a stored factor; with none
        // (a failed or invalidated factor) it waits for the next one.
        let judged = match now {
            Some(_) => self.rung_before.take(),
            None => None,
        };
        if let (Some(before), Some(now)) = (judged, now) {
            if now.worse_than(&before, self.numeric_params.bk.pivot_threshold) {
                if let Some(start) = self.ladder_start.take() {
                    self.numeric_params.bk.pivot_threshold = start;
                }
                self.quality_level = QualityLevel::Exhausted;
                return false;
            }
        }

        match self.quality_level {
            QualityLevel::Exhausted => false,
            QualityLevel::Baseline
                if matches!(self.numeric_params.scaling, ScalingStrategy::Identity) =>
            {
                // Stage 1: flip Identity → InfNorm.
                self.numeric_params.scaling = ScalingStrategy::InfNorm;
                self.quality_level = QualityLevel::ScalingEnabled;
                true
            }
            // Stage 2; from `Baseline` this means stage 1 is a no-op.
            QualityLevel::Baseline | QualityLevel::ScalingEnabled | QualityLevel::PivotRaised => {
                let current = self.numeric_params.bk.pivot_threshold;
                let next = self.next_pivot_threshold(FIRST_PIVOT_THRESHOLD, PIVOT_EXPONENT);
                if now.is_some_and(|st| st.admissible_at(next)) {
                    return false;
                }
                self.ladder_start.get_or_insert(current);
                // Without a stored factor keep any unjudged record: the
                // next factor is then judged against the last factor that
                // prompted a raise.
                if now.is_some() {
                    self.rung_before = now;
                }
                self.bump_pivot_threshold(FIRST_PIVOT_THRESHOLD, PIVOT_EXPONENT, EPS_CAP);
                true
            }
        }
    }

    /// The threshold the stage-2 rule would move to next.
    fn next_pivot_threshold(&self, first_jump: f64, exponent: f64) -> f64 {
        let pivtol = self.numeric_params.bk.pivot_threshold;
        if pivtol == 0.0 {
            first_jump
        } else {
            pivtol.powf(exponent).min(self.pivtol_max)
        }
    }

    /// Apply the stage-2 pivot rule and update `quality_level`.
    /// Caller has already decided that stage 2 should fire and
    /// that `Exhausted` is not the current state.
    fn bump_pivot_threshold(&mut self, first_jump: f64, exponent: f64, eps_cap: f64) {
        let next = self.next_pivot_threshold(first_jump, exponent);
        self.numeric_params.bk.pivot_threshold = next;
        self.quality_level = if next >= self.pivtol_max - eps_cap {
            QualityLevel::Exhausted
        } else {
            QualityLevel::PivotRaised
        };
    }

    /// Test/diagnostic accessor for the current pivot threshold.
    pub fn pivot_threshold(&self) -> f64 {
        self.numeric_params.bk.pivot_threshold
    }

    /// Test/diagnostic accessor for the current scaling strategy.
    pub fn scaling_strategy(&self) -> &ScalingStrategy {
        &self.numeric_params.scaling
    }

    /// Whether `factor()` is configured to use the rayon-parallel
    /// multifrontal driver. Defaults to
    /// [`Solver::default_use_parallel`] — `true` on an ordinary
    /// multi-core native host. See `with_parallel`.
    pub fn parallel(&self) -> bool {
        self.use_parallel
    }

    /// The count set with [`Solver::with_num_threads`]; `0` when it is
    /// derived from `RAYON_NUM_THREADS` or the hardware.
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Whether the SQD (symmetric quasi-definite) fast-path is enabled.
    /// See `with_sqd_mode`.
    pub fn sqd_mode(&self) -> bool {
        self.numeric_params.sqd_mode
    }

    /// Number of negative eigenvalues from the last factor.
    /// Panics if no factor has been performed yet (mirrors Ipopt
    /// `NumberOfNegEVals()`, which has the same precondition).
    pub fn num_negative_eigenvalues(&self) -> usize {
        match &self.last_inertia {
            Some(i) => i.negative,
            None => panic!("num_negative_eigenvalues called before factor()"),
        }
    }

    /// Whether the solver provides inertia. Always `true` for FERAL.
    pub fn provides_inertia(&self) -> bool {
        true
    }

    /// Full inertia of the last successful factor, if any. Returns
    /// `None` if no factor is stored. See `num_negative_eigenvalues`
    /// for the Ipopt-shaped accessor that panics on a missing factor.
    pub fn inertia(&self) -> Option<&Inertia> {
        self.last_inertia.as_ref()
    }

    /// Minimum eigenvalue of D over the most recent factor's pivots.
    /// Returns `None` if no factor is stored. Mirrors Ipopt
    /// `SymLinearSolver::MinDiagonal` for the unconstrained
    /// inertia-correction shortcut. See
    /// [`SparseFactors::min_diagonal`].
    pub fn min_diagonal(&self) -> Option<f64> {
        self.last_factors.as_ref().and_then(|f| f.min_diagonal())
    }

    /// Smallest accepted pivot magnitude `min|λ(D)|` over the most
    /// recent factor — FERAL's near-singularity signal, the analog of
    /// MA57's `CNTL(2)` small-pivot threshold. Returns `None` if no
    /// factor is stored. Unlike [`min_diagonal`](Self::min_diagonal)
    /// (signed smallest eigenvalue), this is the smallest-in-magnitude
    /// pivot regardless of sign. Pair with
    /// [`max_pivot_magnitude`](Self::max_pivot_magnitude) for the
    /// scale-free ratio. See [`SparseFactors::min_pivot_magnitude`] and
    /// `dev/research/near-singularity-signal.md`.
    pub fn min_pivot_magnitude(&self) -> Option<f64> {
        self.last_factors
            .as_ref()
            .and_then(|f| f.min_pivot_magnitude())
    }

    /// Largest accepted pivot magnitude `max|λ(D)|` over the most
    /// recent factor. Returns `None` if no factor is stored. See
    /// [`min_pivot_magnitude`](Self::min_pivot_magnitude) and
    /// [`SparseFactors::max_pivot_magnitude`].
    pub fn max_pivot_magnitude(&self) -> Option<f64> {
        self.last_factors
            .as_ref()
            .and_then(|f| f.max_pivot_magnitude())
    }

    /// Borrow the most recent successful factor, if any. Lets a
    /// caller drive `solve_sparse_refined` directly when needed.
    pub fn factors(&self) -> Option<&SparseFactors> {
        self.last_factors.as_ref()
    }

    /// Borrow the cached symbolic factorization, if any.
    ///
    /// Populated on the first `factor()` (or `refactor()`) call for a
    /// given sparsity pattern and reused across subsequent calls on
    /// structurally identical matrices. Exposes the fill-reducing
    /// ordering, supernode partition, and predicted
    /// L nonzero count without a back-pointer through `factors()`.
    /// Returns `None` before the first factorization or after
    /// `invalidate_symbolic_cache()`.
    pub fn symbolic(&self) -> Option<&SymbolicFactorization> {
        self.last_symbolic.as_ref()
    }

    /// Permuted pattern, elimination tree and column counts behind
    /// [`Self::symbolic`], rebuilt on each call (issue #268). `None`
    /// whenever `symbolic()` is.
    pub fn column_structure(&self) -> Option<crate::symbolic::ColumnStructure> {
        let (sym, p) = (self.last_symbolic.as_ref()?, self.last_pattern.as_ref()?);
        sym.column_structure_of(sym.n, &p.col_ptr, &p.row_idx).ok()
    }

    /// Current quality-escalation level.
    pub fn quality_level(&self) -> QualityLevel {
        self.quality_level
    }

    /// Number of times `symbolic_factorize` has been invoked from
    /// this `Solver`. Increments on the first `factor()` call after
    /// `Solver::new()` and on any subsequent `factor()` whose
    /// matrix pattern differs from the cached one. Diagnostic /
    /// test-facing counter.
    pub fn symbolic_call_count(&self) -> usize {
        self.symbolic_call_count
    }

    /// `ScalingInfo` from the most recent successful `factor()`.
    /// Returns `None` if no factor is stored. Use this to detect
    /// `Mc64FallbackToInfnorm` (issue #24) or `PartialSingular`
    /// after factoring without re-deriving it from a `factors()`
    /// borrow.
    pub fn scaling_info(&self) -> Option<&crate::scaling::ScalingInfo> {
        self.last_factors.as_ref().map(|f| &f.scaling_info)
    }

    /// Number of `factor()` calls on this `Solver` whose resulting
    /// `ScalingInfo` was `Mc64FallbackToInfnorm`. Issue #24:
    /// `ScalingStrategy::Auto` can silently fall back from MC64 to
    /// InfNorm in two cases (`InfNormSpreadAcceptable`,
    /// `Mc64WorseThanInfnorm` — see [`Mc64FallbackReason`]). This
    /// counter lets long-running IPM drivers detect the fallback
    /// without inspecting each factor's `scaling_info`.
    ///
    /// [`Mc64FallbackReason`]: crate::scaling::Mc64FallbackReason
    pub fn mc64_fallback_count(&self) -> usize {
        self.mc64_fallback_count
    }

    /// Issue #65: number of `factor()` calls whose `Auto`-resolved
    /// (non-MC64) scaling force-accepted zero pivots and were rescued by
    /// re-running with `Mc64Symmetric` (which strictly reduced the zero
    /// count and was adopted). A non-zero value means the matrix was
    /// effectively full-rank but the InfNorm/Identity path mis-reported
    /// it as singular — the symptom in issue #65 (false-infeasible IPM
    /// exits). Resets on `Solver::new()`.
    pub fn mc64_scaling_fallback_count(&self) -> usize {
        self.mc64_scaling_fallback_count
    }

    /// N4 (`dev/research/repo-review-2026-06-09.md`): number of `factor()`
    /// calls that actually *ran* the issue-#65 MC64 retry factorization,
    /// whether or not it was adopted. Differs from
    /// [`Solver::mc64_scaling_fallback_count`] (adoptions only) on the
    /// non-adoption path: a genuinely singular matrix runs the retry, fails
    /// the strict-zero-improvement gate, and keeps the original factor.
    ///
    /// Before the N4 fix this incremented on *every* same-pattern
    /// `factor()` (the non-adoption arm set no latch), so an IPM that never
    /// regularizes re-paid a full Hungarian + second factorization
    /// indefinitely. With the per-pattern latch this is capped at one per
    /// pattern on the non-adoption path. Resets on `Solver::new()`.
    ///
    /// Counts retries *started*: one cut short by the interrupt (issue
    /// #257) is counted too. Such a retry does not arm the latch, so the
    /// next same-pattern `factor()` may run, and count, it again.
    pub fn mc64_retry_attempt_count(&self) -> usize {
        self.mc64_retry_attempts
    }

    /// Number of `factor()` calls on this `Solver` that reused the
    /// value-bounded MC64 scaling cache (Track B2) instead of
    /// rerunning the Hungarian. Resets on `Solver::new()`; stays `0`
    /// when `with_mc64_cache(false)` is set. Lets tests and replay
    /// probes report the cache hit rate without inspecting
    /// per-factor state. See `dev/plans/mc64-value-bounded-cache.md`.
    pub fn mc64_cache_hit_count(&self) -> usize {
        self.mc64_cache_hit_count
    }

    /// Issue #237: number of `factor()` calls that reused the cached
    /// `InfNorm` scaling vector (see [`Solver::with_infnorm_reuse`]).
    pub fn infnorm_reuse_hit_count(&self) -> usize {
        self.infnorm_reuse_hit_count
    }

    /// Issue #52 (Phase A): snapshot of per-`factor()` diagnostic
    /// state. `None` until the first `factor()` call that ends with
    /// a stored factor (`Success`, `WrongInertia`, or `Singular`
    /// from a `PartialSingular` scaling).
    ///
    /// Returning by value rather than by reference because the
    /// snapshot is assembled on demand from already-stored fields —
    /// no `FactorStats` instance is held inside `Solver`. Cost is
    /// one struct copy and `SparseFactors::factor_nnz()` (O(number
    /// of supernodes), no allocation).
    pub fn last_factor_stats(&self) -> Option<FactorStats> {
        let nnz_a = self.last_nnz_a?;
        let pattern_reused = self.last_pattern_reused?;
        let factors = self.last_factors.as_ref()?;
        let inertia = self.last_inertia.as_ref()?.clone();
        let nnz_l = factors.factor_nnz();
        // nnz_a == 0 ⇒ n == 0 (empty matrix). Pin fill_ratio to 0.0
        // rather than NaN so downstream consumers can compare it
        // without special-casing the empty case.
        let fill_ratio = if nnz_a == 0 {
            0.0
        } else {
            nnz_l as f64 / nnz_a as f64
        };
        // For min/max pivot, mirror the existing accessors' fallback
        // (0.0 when no eliminated pivots exist — the n == 0 case).
        let min_abs_pivot = factors.min_pivot_magnitude().unwrap_or(0.0);
        let max_abs_pivot = factors.max_pivot_magnitude().unwrap_or(0.0);
        let scaling_info = factors.scaling_info.clone();
        let n_tiny = factors.n_tiny();
        let n_cascade_break_nodes = factors.n_cascade_break_nodes();
        let n_cascade_break_chain_nodes = factors.n_cascade_break_chain_nodes();
        let n_threshold_fail_accepts = factors.n_threshold_fail_accepts();
        let max_abs_l = factors.max_abs_l();
        let actual_flops = factors.actual_front_flops();
        let sym = self.last_symbolic.as_ref()?;
        let predicted_flops = crate::symbolic::predicted_front_flops(sym);
        let mut n_supernodes = 0usize;
        let mut max_front_rows = 0usize;
        for sn in &sym.supernodes {
            n_supernodes += 1;
            max_front_rows = max_front_rows.max(sn.nrow);
        }
        let ordering_info = OrderingInfo {
            requested: self.ordering.clone(),
            used: sym.resolved_method.clone(),
            preprocess: sym.resolved_preprocess,
            escalated: self.ordering_escalated,
            pattern_reused,
            n_supernodes,
            max_front_rows,
        };
        Some(FactorStats {
            nnz_a,
            nnz_l,
            fill_ratio,
            inertia,
            min_abs_pivot,
            max_abs_pivot,
            pattern_reused,
            scaling_info,
            ordering_info,
            n_tiny,
            n_cascade_break_nodes,
            n_cascade_break_chain_nodes,
            n_threshold_fail_accepts,
            max_abs_l,
            predicted_flops,
            actual_flops,
            reanalysed: self.reanalysis_state.reanalysed_now,
            reanalysis_count: self.reanalysis_state.adoptions,
        })
    }

    /// Issue #52 (Phase B): numeric-phase profile report from the
    /// most recent `factor()` call. Returns `None` if profiling is
    /// disabled, if no `factor()` has run since `with_profiling(true)`
    /// was set, or if the per-call `Mutex` is poisoned (the latter
    /// only possible after a panic while the profiler is held — the
    /// driver never panics under the lock, so this is a defensive
    /// fall-through).
    ///
    /// The returned `ProfileReport` is a snapshot — repeated calls
    /// against the same `factor()` produce identical reports.
    ///
    /// Note: the profiler is wired into
    /// `factorize_multifrontal_supernodal_with_workspace` only.
    /// Matrices that route through the tiny path (`n ≤ 16`) or the
    /// dense fast path (density ≥ 25%, `n ≤ 128`) return
    /// `Some(ProfileReport)` with `n_supernodes = 0` and
    /// `total_us = 0` — the per-supernode loop did not run. A
    /// `Some` with zero counters is the correct "took the fast
    /// path" signal for callers who want to attribute solve time
    /// across factor routes.
    pub fn profile_report(&self) -> Option<ProfileReport> {
        let arc = self.last_profiler.as_ref()?;
        // No `unwrap()` per the CLAUDE.md hard rule on src/. Poisoned
        // mutex is silently dropped — same policy the existing
        // Profiler doc enshrines.
        arc.lock().ok().map(|guard| guard.report())
    }

    /// Issue #52 (Phase B): symbolic-phase profile report from the
    /// most recent `factor()` that re-ran the symbolic analysis
    /// (cache miss). Returns `None` if profiling is disabled, if no
    /// cache-miss `factor()` has run since `with_profiling(true)`
    /// was set, or on a `factor()` whose symbolic was served from
    /// the cache (the symbolic phase did not run, so there is
    /// nothing to report). Cache-hit returning `None` is the
    /// disambiguator pounce wants: "did the symbolic phase run, and
    /// if so what did it cost?"
    ///
    /// Poisoned mutex policy matches [`Solver::profile_report`].
    pub fn symbolic_profile_report(&self) -> Option<SymbolicProfileReport> {
        let arc = self.last_symbolic_profiler.as_ref()?;
        arc.lock().ok().map(|guard| guard.report())
    }

    /// Drop the cached symbolic factorisation and its associated
    /// pattern fingerprint, forcing the next `factor()` call to
    /// re-run `symbolic_factorize_with_method` from scratch.
    ///
    /// The pooled numeric `workspace`, the cached `last_factors`,
    /// and the persistent `parallel_pool` are NOT touched. This is
    /// the bisection hook for the warm-state amplification
    /// investigation (`dev/research/warm-state-cascade-amplification-2026-05-17.md`):
    /// it lets a probe distinguish "warm everything" from
    /// "warm everything *except* symbolic" without rebuilding the
    /// whole `Solver`.
    pub fn invalidate_symbolic_cache(&mut self) {
        self.last_symbolic = None;
        self.last_pattern_fingerprint = None;
        self.last_pattern = None;
    }
}

impl Default for Solver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::factor::BunchKaufmanParams;

    fn solver_with_scaling(scaling: ScalingStrategy) -> Solver {
        let np = NumericParams {
            bk: BunchKaufmanParams::default(),
            scaling,
            small_leaf: Default::default(),
            profiler: None,
            parallel_telemetry: None,
            fma: false,
            allow_delayed_pivots: true,
            cascade_break_ratio: None,
            cascade_break_eps: None,
            min_parallel_flops: None,
            sqd_mode: false,
            static_pivot_threshold: None,
            warn_partial_singular: false,
            pattern_reused_hint: false,
            use_static_row_indices: true,
            early_assembly: EarlyAssembly::Off,
        };
        Solver::with_params(np, SupernodeParams::default())
    }

    /// #43 — the MC64 partial-singular stderr breadcrumb is off by
    /// default (feral stays quiet as a library should) and the
    /// `with_partial_singular_warning` builder toggles it.
    #[test]
    fn partial_singular_warning_default_off_and_builder_toggles() {
        assert!(
            !NumericParams::default().warn_partial_singular,
            "default must be quiet (#43)"
        );
        assert!(
            !NumericParams::with_bk(BunchKaufmanParams::default()).warn_partial_singular,
            "with_bk constructor must also default quiet (#43)"
        );

        let off = Solver::new();
        assert!(!off.numeric_params.warn_partial_singular);

        let on = Solver::new().with_partial_singular_warning(true);
        assert!(on.numeric_params.warn_partial_singular);

        let back_off = Solver::new()
            .with_partial_singular_warning(true)
            .with_partial_singular_warning(false);
        assert!(!back_off.numeric_params.warn_partial_singular);
    }

    /// Regression for the dtoc2 iter-1 hang (2026-05-17 §08:00,
    /// §11:50): IPOPT's δ_w bump overflowed beyond 1e308 on 103
    /// diagonal entries, shipping a matrix with literal `+inf`
    /// values to feral. Without input validation the BK pivot
    /// search loops forever (every threshold test fails against
    /// the inf column max). With Step 0 validation in `factor()`,
    /// the call must return `FatalError(InvalidInput)` in O(nnz)
    /// rather than hang.
    #[test]
    fn factor_rejects_non_finite_values() {
        let n = 10;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        col_ptr.push(0);
        for j in 0..n {
            row_idx.push(j);
            values.push(if j == 5 { f64::INFINITY } else { 2.0 });
            col_ptr.push(row_idx.len());
        }
        let csc = CscMatrix {
            n,
            col_ptr,
            row_idx,
            values,
        };
        let mut s = Solver::new();
        match s.factor(&csc, None) {
            FactorStatus::FatalError(FeralError::InvalidInput(msg)) => {
                assert!(
                    msg.contains("non-finite"),
                    "error message should explain the trip: got {msg}"
                );
            }
            other => panic!("expected FatalError(InvalidInput), got {other:?}"),
        }

        // NaN must also be rejected.
        let mut values2: Vec<f64> = (0..n).map(|_| 2.0_f64).collect();
        values2[3] = f64::NAN;
        let csc2 = CscMatrix {
            n,
            col_ptr: csc.col_ptr.clone(),
            row_idx: csc.row_idx.clone(),
            values: values2,
        };
        match s.factor(&csc2, None) {
            FactorStatus::FatalError(FeralError::InvalidInput(_)) => {}
            other => panic!("expected FatalError(InvalidInput) for NaN, got {other:?}"),
        }
    }

    /// Issue #24: an arrow KKT with uniform absolute values triggers
    /// the `Auto` MC64 routing (high diag_only ratio + a dense arrow
    /// head of size > 32) but the pre-MC64 InfNorm trial passes the
    /// IN_SPREAD_GUARD, so the fallback fires. After `factor()` returns
    /// Success, `Solver::scaling_info` reports the new variant and
    /// `mc64_fallback_count` is 1.
    ///
    /// Construction (mirrors the scaling-module test
    /// `auto_surfaces_infnorm_spread_fallback_on_uniform_diag`):
    /// n=200 with column 0 dense (200 stored entries of value 2.0)
    /// and columns 1..199 degree-1 with the diagonal value 2.0.
    /// All stored absolute values are 2.0, so InfNorm converges to a
    /// uniform `d` and the IN_SPREAD_GUARD fires. The dense-column
    /// gate (>32) added on 2026-05-17 to `pick_scaling_strategy` is
    /// satisfied by column 0.
    ///
    /// Note: `n` must exceed the dense fast-path gate
    /// (`should_use_dense_fast_path`, n=128 with density<0.25). With
    /// nnz ≈ 2n = 400, density = 400 / n² = 1% << 25% so the sparse
    /// path is taken and Auto's fallback fires.
    #[test]
    fn mc64_fallback_surfaces_via_solver_api() {
        let n = 200;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        // Column 0: dense, uniform |a| = 2.0.
        for i in 0..n {
            row_idx.push(i);
            values.push(2.0);
        }
        col_ptr.push(row_idx.len());
        // Columns 1..n: degree-1 diagonal, value 2.0.
        for j in 1..n {
            row_idx.push(j);
            values.push(2.0);
            col_ptr.push(row_idx.len());
        }
        let csc = CscMatrix {
            n,
            col_ptr,
            row_idx,
            values,
        };
        // Precondition: not on the dense fast-path so Auto's
        // fallback logic actually runs.
        assert!(
            !crate::numeric::factorize::should_use_dense_fast_path(csc.n, csc.row_idx.len()),
            "test setup error: matrix would take dense fast-path"
        );

        let mut s = solver_with_scaling(ScalingStrategy::Auto);
        assert_eq!(s.mc64_fallback_count(), 0);
        assert!(s.scaling_info().is_none());

        let status = s.factor(&csc, None);
        assert!(
            matches!(status, FactorStatus::Success),
            "factor must succeed on a positive-definite uniform diagonal, got {:?}",
            status
        );

        // The new ScalingInfo variant is surfaced through the
        // `scaling_info` accessor, and the fallback counter is
        // bumped exactly once.
        match s.scaling_info() {
            Some(crate::scaling::ScalingInfo::Mc64FallbackToInfnorm {
                reason: crate::scaling::Mc64FallbackReason::InfNormSpreadAcceptable,
            }) => {}
            other => panic!(
                "expected Mc64FallbackToInfnorm{{InfNormSpreadAcceptable}}, got {:?}",
                other
            ),
        }
        assert_eq!(s.mc64_fallback_count(), 1);

        // Issue #51: with sticky Auto pin, the first call resolves
        // the Auto pipeline once (recording the `Mc64FallbackToInfnorm`
        // outcome), then stashes `InfNorm` on the Solver. The second
        // factor() bypasses Auto entirely and runs straight InfNorm —
        // its `scaling_info` is `Applied`, not `Mc64FallbackToInfnorm`,
        // so the fallback counter does NOT bump again. The fallback
        // information is still preserved on iter 1; iter 2 is just a
        // direct InfNorm with no fallback to surface.
        let _ = s.factor(&csc, None);
        assert_eq!(
            s.mc64_fallback_count(),
            1,
            "sticky Auto pin: iter 2 runs straight InfNorm, no \
             fallback to count"
        );
        assert_eq!(
            s.symbolic_call_count(),
            1,
            "symbolic must be cached across re-factor on same pattern"
        );
        assert!(
            matches!(s.auto_picked_strategy, Some(ScalingStrategy::InfNorm)),
            "Mc64FallbackToInfnorm must pin to InfNorm; got {:?}",
            s.auto_picked_strategy
        );
    }

    /// Issue #38: the `OrderingPreprocess::LdltCompress` path populates
    /// `SymbolicFactorization::cached_mc64` for the immediately-following
    /// numeric reuse. In an IPM driver the same `Solver` is fed values-
    /// drifting matrices on the same pattern, and reusing the iter-0
    /// cache on iter-N silently corrupts inertia and explodes per-factor
    /// cost (rocket_12800 reproducer: 43.2 s wrong vs 1.6 s correct).
    ///
    /// The fix in `Solver::factor` clears `cached_mc64` after every
    /// numeric call. This test locks the invariant directly by
    /// inspecting the field, since the downstream symptom (wrong
    /// inertia) only manifests on large arrow-KKT matrices where the
    /// scaling change destabilises Bunch-Kaufman pivoting — Sylvester's
    /// law keeps inertia invariant under any symmetric scaling on
    /// small well-conditioned matrices, so a behavioural test on a
    /// 4×4 reproducer is insensitive.
    #[test]
    fn mc64_cache_invalidated_after_factor_issue_38() {
        use crate::symbolic::OrderingPreprocess;
        // 4×4 block-anti-diagonal: MC64 matches (0,2) and (1,3) on
        // the large off-diagonals, so `LdltCompress` populates
        // `cached_mc64` (ncmp=2 < n=4 makes the compression path
        // take the cache-storing branch).
        let csc =
            CscMatrix::from_triplets(4, &[0, 1, 2, 3], &[0, 1, 0, 1], &[1.0, 1.0, 10.0, 10.0])
                .expect("valid CSC");

        let np = NumericParams {
            scaling: ScalingStrategy::Mc64Symmetric,
            ..NumericParams::default()
        };
        let sn = SupernodeParams {
            nemin: 1,
            preprocess: OrderingPreprocess::LdltCompress,
            ..SupernodeParams::default()
        };
        let mut s = Solver::with_params(np, sn);

        let status = s.factor(&csc, None);
        assert!(
            matches!(status, FactorStatus::Success),
            "factor must succeed on block-antidiag, got {:?}",
            status
        );
        let sym = s
            .last_symbolic
            .as_ref()
            .expect("symbolic must be stored after Success");
        assert!(
            sym.cached_mc64.is_none(),
            "cached_mc64 must be cleared after factor() (issue #38: IPM \
             reuse of iter-0 MC64 cache on iter-N matrix silently corrupts \
             inertia and explodes factor cost on real arrow-KKTs)"
        );
    }

    /// Symmetric tridiagonal `n×n` CSC (lower triangle) with `diag`
    /// on the diagonal and `off` on the first sub-diagonal. When
    /// `diag > 2·|off|` the matrix is strictly diagonally dominant
    /// with a positive diagonal, hence SPD with inertia `(n, 0, 0)`.
    fn tridiag(n: usize, diag: f64, off: f64) -> CscMatrix {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for j in 0..n {
            rows.push(j);
            cols.push(j);
            vals.push(diag);
            if j + 1 < n {
                rows.push(j + 1);
                cols.push(j);
                vals.push(off);
            }
        }
        CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("valid CSC")
    }

    fn mc64_solver() -> Solver {
        let np = NumericParams {
            scaling: ScalingStrategy::Mc64Symmetric,
            ..NumericParams::default()
        };
        Solver::with_params(np, SupernodeParams::default())
    }

    /// Track B2: re-factoring an identical matrix reuses the
    /// value-bounded MC64 scaling cache — zero value drift, the
    /// value bound passes, the Hungarian is skipped on call 2.
    #[test]
    fn mc64_scaling_cache_hit_on_identical_refactor() {
        let a = tridiag(6, 10.0, 1.0); // SPD → inertia (6,0,0)
        let mut s = mc64_solver();

        let st1 = s.factor(&a, Some(Inertia::new(6, 0, 0)));
        assert!(matches!(st1, FactorStatus::Success), "factor 1: {:?}", st1);
        assert_eq!(s.mc64_cache_hit_count(), 0, "first factor cannot hit");

        let st2 = s.factor(&a, Some(Inertia::new(6, 0, 0)));
        assert!(matches!(st2, FactorStatus::Success), "factor 2: {:?}", st2);
        assert_eq!(
            s.mc64_cache_hit_count(),
            1,
            "identical refactor must reuse the cached MC64 scaling"
        );
    }

    /// Track B2: a cache hit must produce a bit-identical
    /// factorization to the cache-off path. Oracle = the cache-off
    /// fresh-MC64 path (pre-B2 code). On identical values fresh MC64
    /// is deterministic, so reusing `D₀` applies the same congruence.
    #[test]
    fn mc64_cache_hit_bit_matches_cache_off() {
        let a = tridiag(6, 10.0, 1.0);
        let rhs: Vec<f64> = (1..=6).map(|x| x as f64).collect();

        let mut on = mc64_solver(); // cache on by default
        let mut off = mc64_solver().with_mc64_cache(false);

        for call in 0..3 {
            let so = on.factor(&a, None);
            let sf = off.factor(&a, None);
            assert!(
                matches!(so, FactorStatus::Success) && matches!(sf, FactorStatus::Success),
                "call {call}: on={:?} off={:?}",
                so,
                sf
            );
            let xo = on.solve(&rhs).expect("cache-on solve");
            let xf = off.solve(&rhs).expect("cache-off solve");
            assert_eq!(
                xo, xf,
                "call {call}: cache-on solve must bit-match cache-off"
            );
            assert_eq!(
                on.last_inertia, off.last_inertia,
                "call {call}: inertia must match"
            );
        }
        assert_eq!(
            on.mc64_cache_hit_count(),
            2,
            "calls 1 and 2 reuse the call-0 cache"
        );
        assert_eq!(
            off.mc64_cache_hit_count(),
            0,
            "with_mc64_cache(false) never hits"
        );
    }

    /// Track B2: a pattern change voids the cache; it is rebuilt for
    /// the new pattern and hits on that pattern's repeated factor.
    #[test]
    fn mc64_cache_rebuilt_on_pattern_change() {
        let a6 = tridiag(6, 10.0, 1.0);
        let a8 = tridiag(8, 10.0, 1.0); // distinct pattern (n differs)
        let mut s = mc64_solver();

        assert!(matches!(
            s.factor(&a6, Some(Inertia::new(6, 0, 0))),
            FactorStatus::Success
        ));
        assert!(matches!(
            s.factor(&a6, Some(Inertia::new(6, 0, 0))),
            FactorStatus::Success
        ));
        assert_eq!(s.mc64_cache_hit_count(), 1, "repeated a6 factor hits");

        assert!(
            matches!(
                s.factor(&a8, Some(Inertia::new(8, 0, 0))),
                FactorStatus::Success
            ),
            "a different pattern must factor cleanly"
        );
        assert_eq!(
            s.mc64_cache_hit_count(),
            1,
            "a pattern change cannot be a cache hit"
        );
        assert!(matches!(
            s.factor(&a8, Some(Inertia::new(8, 0, 0))),
            FactorStatus::Success
        ));
        assert_eq!(
            s.mc64_cache_hit_count(),
            2,
            "the rebuilt cache hits on the repeated a8 factor"
        );
    }

    /// Track B2 — issue #49. The value-bounded *MC64* cache must not
    /// engage when scaling resolves to InfNorm. `compute_infnorm`
    /// reports `ScalingInfo::Applied` — byte-identical to a completed
    /// MC64 matching — so the pre-fix population gate
    /// `matches!(scaling_info, Applied)` wrongly cached the InfNorm
    /// vector and a warm hit replayed a stale iter-0 InfNorm scaling
    /// on the drifted iter-N matrix.
    ///
    /// A tridiagonal SPD matrix routes to InfNorm under `Auto`
    /// (`max_col_nnz = 2 < 32`, no arrow head, no slack mass), so a
    /// `Solver::new()` (default `Auto`, cache on) re-factoring it must
    /// keep `mc64_cache_hit_count` at 0 — the gate now additionally
    /// requires the effective strategy to have run the Hungarian.
    #[test]
    fn mc64_cache_does_not_engage_on_infnorm_route_issue_49() {
        let a = tridiag(6, 10.0, 1.0); // SPD → inertia (6,0,0)
                                       // Precondition: Auto really routes this matrix to InfNorm.
                                       // If routing ever changes this guards the test's premise.
        assert!(
            matches!(pick_scaling_strategy(&a), ScalingStrategy::InfNorm),
            "test setup error: tridiag must route to InfNorm"
        );

        let mut s = Solver::new(); // Auto scaling, cache on by default
        for call in 0..3 {
            let st = s.factor(&a, Some(Inertia::new(6, 0, 0)));
            assert!(matches!(st, FactorStatus::Success), "call {call}: {:?}", st);
        }
        assert_eq!(
            s.mc64_cache_hit_count(),
            0,
            "an InfNorm-routed scaling must never populate or hit the \
             MC64 cache (issue #49: InfNorm's ScalingInfo::Applied was \
             indistinguishable from a completed MC64 matching)"
        );
        // Symbolic stays cached across the warm refactors — the fix
        // only touches the scaling cache, not the symbolic cache.
        assert_eq!(s.symbolic_call_count(), 1, "symbolic must be cached");
    }

    /// Track B2 — the #38 guard. When the matrix values drift far
    /// past the matching's diagonal-dominance bound, the value-bound
    /// check must reject the stale cache and rerun the Hungarian.
    /// This is the property that keeps the B2 cache from
    /// reintroducing the #38 iter-0-scaling-on-iter-N inertia drift.
    ///
    /// `a0` is diagonally dominant SPD → inertia (4,0,0). `a1` shares
    /// the pattern but blows the off-diagonal 50× past the diagonal.
    /// `a1` is a Toeplitz tridiagonal with eigenvalues
    /// `λ_k = 10 + 100·cos(kπ/5)` = {90.9, 40.9, −20.9, −70.9}
    /// → inertia (2,2,0) (hand oracle).
    #[test]
    fn mc64_cache_rejected_on_value_drift_issue_38_guard() {
        let a0 = tridiag(4, 10.0, 1.0);
        let a1 = tridiag(4, 10.0, 50.0);
        let mut s = mc64_solver();

        assert!(matches!(
            s.factor(&a0, Some(Inertia::new(4, 0, 0))),
            FactorStatus::Success
        ));
        assert_eq!(
            s.mc64_cache_hit_count(),
            0,
            "first factor installs the cache"
        );

        // a1's values have drifted far past the dominance bound
        // under a0's scaling: the value-bound check must reject, the
        // Hungarian reruns fresh, and inertia stays correct.
        let st = s.factor(&a1, Some(Inertia::new(2, 2, 0)));
        assert!(
            matches!(st, FactorStatus::Success),
            "drifted matrix must factor to its correct inertia (2,2,0), got {:?}",
            st
        );
        assert_eq!(
            s.mc64_cache_hit_count(),
            0,
            "value drift past the dominance bound must reject the stale cache"
        );
    }

    /// Issue #51 — `with_scaling` overrides the configured strategy.
    /// `Solver::new().with_scaling(InfNorm)` must store `InfNorm` in
    /// `numeric_params.scaling`; subsequent factors must never touch
    /// the MC64 cache (gate excludes `InfNorm` per issue #49).
    #[test]
    fn issue_51_with_scaling_builder_overrides_default() {
        let a = tridiag(6, 10.0, 1.0);
        let mut s = Solver::new().with_scaling(ScalingStrategy::InfNorm);
        assert!(matches!(s.scaling_strategy(), ScalingStrategy::InfNorm));
        for _ in 0..3 {
            assert!(matches!(
                s.factor(&a, Some(Inertia::new(6, 0, 0))),
                FactorStatus::Success
            ));
        }
        assert_eq!(
            s.mc64_cache_hit_count(),
            0,
            "explicit InfNorm pin must never run MC64"
        );
        assert!(
            s.mc64_scaling_cache.is_none(),
            "InfNorm pin must leave the MC64 cache empty"
        );
    }

    /// Issue #51 — sticky `Auto` pick: the picker runs *once* per
    /// pattern. On the first `factor()` we resolve a concrete strategy
    /// and cache it on the `Solver`; every subsequent `factor()` on
    /// the same pattern reuses that pick without re-consulting the
    /// (value-aware) picker. Pattern change clears the cached pick.
    #[test]
    fn issue_51_auto_pick_is_sticky_on_cached_pattern() {
        let a = tridiag(6, 10.0, 1.0); // routes to InfNorm under Auto
        let mut s = Solver::new(); // Auto, cache on
        assert!(s.auto_picked_strategy.is_none(), "starts empty");
        assert!(matches!(
            s.factor(&a, Some(Inertia::new(6, 0, 0))),
            FactorStatus::Success
        ));
        assert!(
            matches!(s.auto_picked_strategy, Some(ScalingStrategy::InfNorm)),
            "first Auto resolution must populate the sticky pick, got {:?}",
            s.auto_picked_strategy
        );
        // Second factor: still InfNorm, sticky cache survives.
        assert!(matches!(
            s.factor(&a, Some(Inertia::new(6, 0, 0))),
            FactorStatus::Success
        ));
        assert!(matches!(
            s.auto_picked_strategy,
            Some(ScalingStrategy::InfNorm)
        ));

        // Pattern change clears the sticky pick alongside the symbolic
        // and MC64 caches.
        let b = tridiag(8, 10.0, 1.0);
        assert!(matches!(
            s.factor(&b, Some(Inertia::new(8, 0, 0))),
            FactorStatus::Success
        ));
        assert!(
            matches!(s.auto_picked_strategy, Some(ScalingStrategy::InfNorm)),
            "fresh pattern re-resolves the pick"
        );
    }

    /// Issue #51 — `PartialSingular` populates the MC64 cache. The
    /// pre-fix gate required `ScalingInfo::Applied`; a partial
    /// matching reported its own variant and dropped the cache, which
    /// caused the powerflow22 factor_5 50× slowdown (the IPM KKT was
    /// structurally rank-deficient → every iter was `PartialSingular`
    /// → cache never populated → Hungarian reran every iter).
    ///
    /// Builds a 4×4 matrix with one structurally zero diagonal so MC64
    /// matches 3 of 4 rows. The cache must populate on call 1 and hit
    /// on call 2.
    #[test]
    fn issue_51_partial_singular_populates_cache() {
        // 4×4, lower triangle:
        //   diag(2,0,2,2) + off (1,0) = 1 + off (3,2) = 1
        // Row 1's diagonal is zero. MC64 cannot match column 1 to its
        // own row (no nonzero), so it lands `PartialSingular { 1 }` but
        // still produces a valid scaling vector.
        let csc = CscMatrix::from_triplets(
            4,
            &[0, 1, 2, 3, 3],
            &[0, 0, 2, 2, 3],
            &[2.0, 1.0, 2.0, 1.0, 2.0],
        )
        .expect("valid CSC");
        let mut s = mc64_solver();

        // First factor: PartialSingular path. The Solver maps this to
        // FactorStatus::Singular by design (see Step 5 in factor()),
        // but the scaling_info on the stored factor is the real
        // `PartialSingular { .. }` — which the widened gate uses to
        // populate the cache.
        let st1 = s.factor(&csc, None);
        // We don't assert on FactorStatus here — the relevant signal
        // is whether the gate populated the cache. The factor may
        // come back Singular; that's fine.
        let _ = st1;
        assert!(
            s.mc64_scaling_cache.is_some(),
            "issue #51: PartialSingular must still populate the cache; \
             on a structurally rank-deficient IPM KKT this kept \
             factor_5 at 53 s before the fix"
        );

        // Second factor: same matrix, same pattern. Cache must hit.
        let _ = s.factor(&csc, None);
        assert_eq!(
            s.mc64_cache_hit_count(),
            1,
            "PartialSingular cache must be hit on the warm refactor"
        );
    }

    /// Track B2: `with_mc64_cache(false)` keeps every factor on the
    /// fresh-MC64 path — no hits ever, and the cache stays `None`.
    #[test]
    fn mc64_cache_disabled_never_hits() {
        let a = tridiag(6, 10.0, 1.0);
        let mut s = mc64_solver().with_mc64_cache(false);
        for _ in 0..4 {
            assert!(matches!(
                s.factor(&a, Some(Inertia::new(6, 0, 0))),
                FactorStatus::Success
            ));
        }
        assert_eq!(s.mc64_cache_hit_count(), 0, "disabled cache never hits");
        assert!(
            s.mc64_scaling_cache.is_none(),
            "disabled cache stays unpopulated"
        );
    }

    /// U1 — Baseline + Identity scaling: stage 1 fires.
    #[test]
    fn u1_increase_quality_baseline_identity_to_scaling_enabled() {
        let mut s = solver_with_scaling(ScalingStrategy::Identity);
        assert_eq!(s.quality_level(), QualityLevel::Baseline);
        assert_eq!(s.pivot_threshold(), 0.0);

        assert!(s.increase_quality());

        assert!(matches!(s.scaling_strategy(), ScalingStrategy::InfNorm));
        assert_eq!(s.pivot_threshold(), 0.0, "stage 1 must not touch pivot");
        assert_eq!(s.quality_level(), QualityLevel::ScalingEnabled);
    }

    /// U2 — Baseline + non-Identity scaling: stage 1 is a no-op,
    /// fall through to stage 2.
    #[test]
    fn u2_increase_quality_baseline_nonidentity_skips_to_pivot_raised() {
        let mut s = solver_with_scaling(ScalingStrategy::InfNorm);
        assert_eq!(s.quality_level(), QualityLevel::Baseline);

        assert!(s.increase_quality());

        assert_eq!(s.pivot_threshold(), 0.01, "first jump rule");
        assert_eq!(s.quality_level(), QualityLevel::PivotRaised);
    }

    /// U3 — Subsequent pivot bumps follow the geometric rule.
    #[test]
    fn u3_increase_quality_pivot_geometric_rule() {
        let mut s = solver_with_scaling(ScalingStrategy::InfNorm);
        s.numeric_params.bk.pivot_threshold = 0.01;
        s.quality_level = QualityLevel::PivotRaised;

        assert!(s.increase_quality());
        let want = 0.01_f64.powf(0.75);
        assert!(
            (s.pivot_threshold() - want).abs() < 1e-15,
            "got {}",
            s.pivot_threshold()
        );
        assert_eq!(s.quality_level(), QualityLevel::PivotRaised);
    }

    /// U4 — Pivot bump caps at `pivtol_max` and transitions to
    /// `Exhausted`; the next call returns `false`.
    #[test]
    fn u4_increase_quality_caps_at_pivtol_max_then_exhausts() {
        let mut s = solver_with_scaling(ScalingStrategy::InfNorm);
        s.numeric_params.bk.pivot_threshold = 0.49;
        s.quality_level = QualityLevel::PivotRaised;

        // 0.49^0.75 ≈ 0.585, capped to pivtol_max = 0.5.
        assert!(s.increase_quality());
        assert_eq!(s.pivot_threshold(), 0.5);
        assert_eq!(s.quality_level(), QualityLevel::Exhausted);

        assert!(!s.increase_quality());
        assert_eq!(s.pivot_threshold(), 0.5);
        assert_eq!(s.quality_level(), QualityLevel::Exhausted);
    }

    fn stab(n_tiny: usize, n_forced: usize, n_zero: usize, max_abs_l: f64) -> FactorStability {
        FactorStability {
            n_tiny,
            n_forced,
            max_abs_l,
            n_zero,
        }
    }

    /// Q1 — `worse_than` counts every pivot given up on, whatever its kind.
    /// brainpc1 (issue #221): rung 1e-8 → 1e-6 turned a clean factor with
    /// `max |L|` 1.0e8 into one with 2 forced accepts and `max |L|` 9.8e5.
    /// The rung did not place those pivots within its own bound.
    #[test]
    fn q1_forced_accepts_at_the_raised_rung_are_worse() {
        let before = stab(0, 0, 0, 9.97e7);
        assert!(stab(0, 2, 0, 9.8e5).worse_than(&before, 1e-6));
        assert!(stab(1, 0, 0, 9.8e5).worse_than(&before, 1e-6));
        assert!(stab(0, 0, 1, 9.8e5).worse_than(&before, 1e-6));
        // Clean, growth within the raised bound: not worse.
        assert!(!stab(0, 0, 0, 9.8e5).worse_than(&before, 1e-6));
        // A pivot that moves from floored to forced is not a change.
        assert!(!stab(0, 1, 0, 9.8e5).worse_than(&stab(1, 0, 0, 9.97e7), 1e-6));
        // Growth that breaks the raised bound and exceeds the old growth.
        assert!(stab(0, 0, 0, 2e8).worse_than(&before, 1e-6));
        // Growth above the old value but within the raised bound: not worse.
        assert!(!stab(0, 0, 0, 5e5).worse_than(&stab(0, 0, 0, 1e5), 1e-6));
    }

    /// U5 — Repeated calls always terminate at `Exhausted` in
    /// finitely many steps.
    #[test]
    fn u5_increase_quality_exhausted_returns_false() {
        let mut s = solver_with_scaling(ScalingStrategy::Identity);
        let mut steps = 0;
        while s.increase_quality() {
            steps += 1;
            assert!(steps < 20, "did not exhaust within 20 steps");
        }
        assert_eq!(s.quality_level(), QualityLevel::Exhausted);
    }

    /// F1 — same pattern fingerprints equal, structural hash stable
    /// across value changes.
    #[test]
    fn f1_fingerprint_same_pattern_equal() {
        let a = CscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[2.0, 3.0, 5.0]).unwrap();
        let b = CscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[7.0, 11.0, 13.0]).unwrap();
        let fa = PatternFingerprint::of(&a);
        let fb = PatternFingerprint::of(&b);
        assert_eq!(
            fa, fb,
            "byte-identical patterns must fingerprint identically"
        );
    }

    /// F2 — pre-existing footgun closed: two matrices with identical
    /// `(n, nnz)` but different sparsity patterns now fingerprint
    /// differently. Under the legacy `(n, col_ptr_len, row_idx_len)`
    /// scheme these collided silently.
    #[test]
    fn f2_fingerprint_distinguishes_same_n_nnz_different_pattern() {
        // Two 3x3 matrices, both with 3 nonzeros (lower-triangle
        // CSC), but completely different patterns:
        //
        //   A = diag(2, 3, 5)          B = [[2 . .]
        //                                    [1 3 .]
        //                                    [. 1 .]]   (zero-diag last col)
        //
        // Both have n=3, nnz=3. Under the old fingerprint they would
        // collide. The new structural hash must separate them.
        let a = CscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[2.0, 3.0, 5.0]).unwrap();
        let b = CscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[2.0, 3.0, 5.0]).unwrap();
        // Sanity: B before mutation matches A.
        assert_eq!(PatternFingerprint::of(&a), PatternFingerprint::of(&b));

        // Now build a structurally different matrix with same (n, nnz)
        // — same column pointers (one entry per column) but different
        // row indices: [2, 2, 2] instead of [0, 1, 2].
        let c = CscMatrix::from_triplets(3, &[2, 2, 2], &[0, 1, 2], &[2.0, 3.0, 5.0]).unwrap();
        assert_eq!(c.n, a.n);
        assert_eq!(c.row_idx.len(), a.row_idx.len());
        assert_eq!(c.col_ptr.len(), a.col_ptr.len());
        assert_ne!(
            PatternFingerprint::of(&a),
            PatternFingerprint::of(&c),
            "same (n, nnz) but different row_idx must fingerprint differently"
        );
    }

    /// F3 — different col_ptr distribution at same `(n, nnz)`
    /// fingerprints differently.
    #[test]
    fn f3_fingerprint_distinguishes_different_col_ptr() {
        // A: 4x4 diagonal, col_ptr = [0,1,2,3,4], nnz=4.
        let a = CscMatrix::from_triplets(4, &[0, 1, 2, 3], &[0, 1, 2, 3], &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        // B: 4x4 with same nnz=4 but two entries in column 0 and one
        // each in cols 1, 2 — different col_ptr.
        let b = CscMatrix::from_triplets(4, &[0, 1, 1, 2], &[0, 0, 1, 2], &[1.0, 0.5, 2.0, 3.0])
            .unwrap();
        assert_eq!(a.n, b.n);
        assert_eq!(a.row_idx.len(), b.row_idx.len());
        assert_ne!(
            PatternFingerprint::of(&a),
            PatternFingerprint::of(&b),
            "different col_ptr distribution must fingerprint differently"
        );
    }

    /// Issue #268: the input pattern is held once. The permute cache
    /// must share `last_pattern`'s allocation after a warm refactor, after
    /// the analysis is dropped and rebuilt for the same pattern, and after
    /// a pattern change, in both drivers. Inertia by hand: all matrices
    /// are diagonally dominant with a known count of negative diagonals.
    #[test]
    fn input_pattern_is_shared_with_the_permute_cache_issue_268() {
        let banded = |n: usize, off: usize| {
            let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
            for i in 0..n {
                r.push(i);
                c.push(i);
                v.push(if i % 3 == 0 { -4.0 } else { 4.0 });
                if i + off < n {
                    r.push(i + off);
                    c.push(i);
                    v.push(1.0);
                }
            }
            CscMatrix::from_triplets(n, &r, &c, &v).expect("banded")
        };
        // Same n and nnz would need the same `off`; these differ in both.
        let (a, b) = (banded(600, 1), banded(600, 7));
        let want = Inertia::new(400, 200, 0);
        for parallel in [false, true] {
            let mut s = Solver::new().with_parallel(parallel);
            let factor = |s: &mut Solver, m: &CscMatrix, shared: bool, what: &str| {
                let st = s.factor(m, Some(want.clone()));
                assert!(matches!(st, FactorStatus::Success), "{what}: {st:?}");
                let kept = s.last_pattern.as_ref().expect("pattern");
                assert!(kept.matches(m), "{what}: wrong pattern kept");
                assert!(s.workspace.input_pattern.is_none(), "{what}: handle left");
                if shared {
                    let c = s.workspace.permute_cache.as_ref().expect("cache");
                    assert!(Arc::ptr_eq(kept, &c.input_pattern), "{what}: two copies");
                }
            };
            // The first factorization of a pattern builds no permute cache.
            factor(&mut s, &a, false, "a cold");
            factor(&mut s, &a, true, "a warm 1");
            factor(&mut s, &a, true, "a warm 2");
            s.invalidate_symbolic_cache();
            factor(&mut s, &a, false, "a rebuilt");
            factor(&mut s, &a, true, "a rebuilt, warm");
            factor(&mut s, &b, false, "b cold");
            factor(&mut s, &b, true, "b warm");
        }
    }

    /// F4 — issue #121: a forged fingerprint collision must NOT reuse the
    /// stale symbolic. The fingerprint is a `u64`, so two distinct patterns
    /// sharing `(n, nnz)` can (with probability 2⁻⁶⁴) collide; a hash-only
    /// cache check would then scatter the new values through the old pattern's
    /// `perm`, silently corrupting the factor and inertia. The exact
    /// `(col_ptr, row_idx)` compare on a fingerprint hit closes that.
    ///
    /// We reproduce the 2⁻⁶⁴ event deterministically by overwriting the stored
    /// fingerprint with B's while `last_pattern` still holds A's exact pattern.
    #[test]
    fn f4_forged_fingerprint_collision_does_not_reuse_stale_symbolic() {
        // A: SPD tridiagonal → inertia (3,0,0). col_ptr=[0,2,4,5],
        // row_idx=[0,1,1,2,2].
        let a = tridiag(3, 10.0, 1.0);
        // B: 3×3 arrow, small diagonal, indefinite. SAME (n, nnz)=(3,5) and
        // SAME col_ptr as A, but a DIFFERENT row_idx (the arrow tail in cols
        // 0/1 hits row 2, not the sub-diagonal). Hand oracle: (1,-1,0) gives
        // λ=0.1; the orthogonal 2×2 block [[0.1,√2],[√2,0.1]] gives
        // 0.1±√2 = {1.514, −1.314} → inertia (2,1,0).
        let b = CscMatrix::from_triplets(
            3,
            &[0, 2, 1, 2, 2],
            &[0, 0, 1, 1, 2],
            &[0.1, 1.0, 0.1, 1.0, 0.1],
        )
        .expect("valid CSC");
        // Precondition: A and B share (n, nnz) and col_ptr but differ in
        // row_idx, so a stale-symbolic reuse would silently corrupt B.
        assert_eq!(a.n, b.n);
        assert_eq!(a.col_ptr, b.col_ptr, "same col_ptr — collision realistic");
        assert_ne!(a.row_idx, b.row_idx, "different pattern — must not reuse");

        // Oracle for B from an untainted Solver (no forged collision).
        let mut fresh = Solver::new();
        let st = fresh.factor(&b, None);
        assert!(
            matches!(st, FactorStatus::Success),
            "fresh B factor: {:?}",
            st
        );
        assert_eq!(
            *fresh.inertia().expect("B inertia"),
            Inertia::new(2, 1, 0),
            "hand oracle: B is indefinite (2,1,0)"
        );

        // Collision scenario on a single Solver: factor A, then forge B's
        // fingerprint over the stored one.
        let mut s = Solver::new();
        let st = s.factor(&a, Some(Inertia::new(3, 0, 0)));
        assert!(matches!(st, FactorStatus::Success), "A factor: {:?}", st);
        let calls_after_a = s.symbolic_call_count();
        assert_eq!(calls_after_a, 1);

        // Forge the collision: overwrite the stored fingerprint with B's so
        // the fast-reject passes, while `last_pattern` still holds A's exact
        // pattern.
        s.last_pattern_fingerprint = Some(PatternFingerprint::of(&b));

        let st = s.factor(&b, None);
        assert!(
            matches!(st, FactorStatus::Success),
            "B factor after forged collision: {:?}",
            st
        );
        // The exact-compare guard must reject the collision and rebuild the
        // symbolic — a hash-only check would keep this at 1 and corrupt B.
        assert_eq!(
            s.symbolic_call_count(),
            calls_after_a + 1,
            "forged fingerprint collision must force a fresh symbolic (issue #121)"
        );
        // And B's inertia matches the untainted oracle — no silent corruption.
        assert_eq!(
            *s.inertia().expect("B inertia after collision"),
            Inertia::new(2, 1, 0),
            "B inertia must be correct despite the forged collision"
        );
    }

    // -- Issue #7: parallel driver exposure on `Solver` -----------------

    /// Issue #154: `Solver::new()` derives `use_parallel` from the
    /// platform instead of hardcoding `true`. On any host that reports
    /// more than one hardware thread — every ordinary multi-core
    /// machine, including CI — that is still `true`, so the #7
    /// default-on behavior is unchanged where it was ever meaningful.
    /// On a host that cannot report threads (`wasm32-wasip1`) or is
    /// pinned to one CPU, it is `false`.
    ///
    /// Asserted against the same probe the constructor uses rather
    /// than a hardcoded `true`: the old test passed on a 4-core box
    /// and would have failed on a single-core runner, which is a
    /// latent environment dependence, not a check.
    #[test]
    fn solver_parallel_default_follows_platform() {
        let expected = std::thread::available_parallelism().is_ok_and(|n| n.get() > 1);
        assert_eq!(
            Solver::default_use_parallel(),
            expected,
            "default_use_parallel() must be `available_parallelism() > 1`"
        );
        assert_eq!(
            Solver::new().parallel(),
            expected,
            "Solver::new() must adopt the platform-derived default"
        );
        assert_eq!(
            Solver::default().parallel(),
            expected,
            "Solver::default() delegates to new() and must agree"
        );
    }

    /// Issue #154: the pool worker count reproduces rayon's own rule —
    /// `RAYON_NUM_THREADS` wins when it parses to a non-zero count,
    /// otherwise the hardware count, otherwise 1 — without calling
    /// `rayon::current_num_threads()` and initializing rayon's global
    /// registry as a side effect.
    #[test]
    fn pool_num_threads_precedence() {
        // RAYON_NUM_THREADS wins over the hardware count.
        assert_eq!(Solver::pool_num_threads_from(Some("3"), Some(8)), 3);
        assert_eq!(Solver::pool_num_threads_from(Some(" 3 "), Some(8)), 3);
        // Unset falls back to the hardware count.
        assert_eq!(Solver::pool_num_threads_from(None, Some(8)), 8);
        // Garbage and zero are ignored, not propagated: a zero would
        // make `ThreadPoolBuilder::build()` fail on an otherwise
        // healthy host.
        assert_eq!(Solver::pool_num_threads_from(Some("0"), Some(8)), 8);
        assert_eq!(Solver::pool_num_threads_from(Some("many"), Some(8)), 8);
        // Neither source available (the wasm32-wasip1 shape): 1, never 0.
        assert_eq!(Solver::pool_num_threads_from(None, None), 1);
        assert_eq!(Solver::pool_num_threads_from(Some("0"), None), 1);
        // The live probe never returns a pool-invalid count.
        assert!(Solver::pool_num_threads() >= 1);
    }

    /// `Solver::with_parallel` toggles the driver flag in both
    /// directions.
    #[test]
    fn solver_with_parallel_toggles() {
        let solver = Solver::new().with_parallel(false);
        assert!(!solver.parallel());
        let solver = solver.with_parallel(true);
        assert!(solver.parallel());
    }

    /// Issue #19 follow-up: the `Solver`-owned rayon `ThreadPool` is
    /// built lazily on first parallel-fire and reused on subsequent
    /// `factor()` calls. Verify by Arc-pointer identity that the
    /// pool stored across two factorizations is the same instance.
    ///
    /// Construct an indefinite tridiagonal that is large enough
    /// (`n = 4096`) to clear the `should_parallelize_assembly`
    /// structural gate's `N_PAR_MIN = 32` supernode count, but small
    /// enough that the new flop gate may or may not fire — pool
    /// construction is independent of whether the gate ends up
    /// dispatching parallel for the inner driver, since `factor()`
    /// always calls `ensure_parallel_pool()` when `use_parallel`
    /// is on.
    ///
    /// Constructed with an explicit `with_parallel(true)` (issue
    /// #154): the default is now platform-derived, and this test is
    /// about pool reuse, not about what the default happens to be on
    /// the runner. Left implicit it would panic on a single-CPU host.
    #[test]
    fn solver_reuses_thread_pool_across_factors() {
        // Indefinite tridiagonal: `2 -1 0 ... ; -1 2 -1 ... ; ...`
        // shifted by `-2.5*I` to push some eigenvalues negative,
        // so it doesn't get rejected by an SPD-only fast path.
        let n = 256usize;
        let mut rows: Vec<usize> = Vec::new();
        let mut cols: Vec<usize> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(2.0 - 2.5);
            if i + 1 < n {
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
        }
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("matrix");

        let mut s = Solver::new().with_parallel(true);
        assert!(s.parallel_pool.is_none(), "pool must be lazy");

        let r1 = s.factor(&m, None);
        assert!(
            matches!(r1, FactorStatus::Success),
            "first factor must succeed, got {:?}",
            r1
        );
        let p1 = s
            .parallel_pool
            .as_ref()
            .expect("pool must be built after first parallel factor")
            .clone();

        let r2 = s.factor(&m, None);
        assert!(matches!(r2, FactorStatus::Success));
        let p2 = s.parallel_pool.as_ref().expect("pool persists").clone();

        // `Arc::ptr_eq` confirms it's the same `ThreadPool`
        // instance — not just a structurally-equivalent rebuild.
        assert!(
            std::sync::Arc::ptr_eq(&p1, &p2),
            "ThreadPool must be reused across factor() calls (issue #19 follow-up)"
        );
    }

    /// pounce#965: `with_num_threads` sizes this solver's pool. Two
    /// solvers in one process can differ, a changed count replaces the
    /// pool at the next factor without redoing the analysis, an unchanged
    /// one keeps it, and 0 goes back to the derived count. Factors and
    /// solutions do not move.
    #[test]
    fn solver_num_threads_sizes_its_own_pool() {
        // 2D grid Laplacian shifted to be indefinite: a branchy tree.
        let g = 160usize;
        let n = g * g;
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(4.0 - 1.3 + 0.01 * (i % 7) as f64);
            for (step, edge) in [(1, i % g + 1 < g), (g, i + g < n)] {
                if edge {
                    rows.push(i + step);
                    cols.push(i);
                    vals.push(-1.0);
                }
            }
        }
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("matrix");
        let rhs: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
        let workers = |s: &Solver| s.parallel_pool.as_ref().map(|p| p.current_num_threads());

        // Force the tree driver past its flop gate; the telemetry shows
        // that it ran.
        let stats = std::sync::Arc::new(crate::numeric::factorize::AtomicLockStats::default());
        let np = NumericParams {
            min_parallel_flops: Some(0),
            parallel_telemetry: Some(stats.clone()),
            ..NumericParams::default()
        };
        let solver =
            || Solver::with_params(np.clone(), SupernodeParams::default()).with_parallel(true);

        let mut a = solver().with_num_threads(2);
        let mut b = solver().with_num_threads(3);
        assert!(matches!(a.factor(&m, None), FactorStatus::Success));
        let tasks = stats.snapshot().n_tasks;
        assert!(tasks > 0, "grid too small for the task driver");
        assert!(matches!(b.factor(&m, None), FactorStatus::Success));
        assert!(stats.snapshot().n_tasks > tasks);
        assert_eq!((workers(&a), workers(&b)), (Some(2), Some(3)));
        let xa = a.solve_refined(&m, &rhs).expect("solve");
        assert_eq!(xa, b.solve_refined(&m, &rhs).expect("solve"));

        // Same count: the pool survives.
        let before = a.parallel_pool.clone().expect("pool");
        a.set_num_threads(2);
        let after = a.parallel_pool.clone().expect("pool kept");
        assert!(std::sync::Arc::ptr_eq(&before, &after));

        // New count: pool dropped, factors still usable, analysis reused.
        let analyses = a.symbolic_call_count;
        a.set_num_threads(4);
        assert_eq!(workers(&a), None);
        assert_eq!(xa, a.solve_refined(&m, &rhs).expect("solve without a pool"));
        assert!(matches!(a.factor(&m, None), FactorStatus::Success));
        assert_eq!(workers(&a), Some(4));
        assert_eq!(a.symbolic_call_count, analyses);
        assert_eq!(xa, a.solve_refined(&m, &rhs).expect("solve"));

        // 0 derives the count again.
        a.set_num_threads(0);
        assert!(matches!(a.factor(&m, None), FactorStatus::Success));
        assert_eq!(workers(&a), Some(Solver::pool_num_threads()));
    }

    /// A one-worker pool runs the sequential driver: no task is spawned,
    /// and a memory budget has nothing to send back to it. Same bits as
    /// two workers.
    #[test]
    fn solver_with_one_thread_runs_the_sequential_driver() {
        let g = 160usize;
        let n = g * g;
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(2.7 + 0.01 * (i % 7) as f64);
            for (step, edge) in [(1, i % g + 1 < g), (g, i + g < n)] {
                if edge {
                    rows.push(i + step);
                    cols.push(i);
                    vals.push(-1.0);
                }
            }
        }
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("matrix");
        let rhs: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();

        let run = |threads: usize, budget: Option<usize>| {
            let stats = std::sync::Arc::new(crate::numeric::factorize::AtomicLockStats::default());
            let np = NumericParams {
                min_parallel_flops: Some(0),
                parallel_telemetry: Some(stats.clone()),
                ..NumericParams::default()
            };
            let mut s = Solver::with_params(np, SupernodeParams::default())
                .with_parallel(true)
                .with_num_threads(threads);
            if let Some(b) = budget {
                s = s.with_max_factor_bytes(Some(b));
            }
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            let x = s.solve_refined(&m, &rhs).expect("solve");
            let bits: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
            let est = s.last_symbolic.as_ref().expect("analysis").work_estimate();
            (
                bits,
                stats.snapshot().n_tasks,
                s.ran_sequential_for_budget(),
                (est.peak_bytes, est.peak_bytes_parallel(1)),
            )
        };

        let (x1, tasks1, _, (seq, par1)) = run(1, None);
        let (x2, tasks2, _, _) = run(2, None);
        assert_eq!(tasks1, 0, "one worker must not run the task driver");
        assert!(tasks2 > 0, "two workers must");
        assert_eq!(x1, x2);

        // A budget between the two predictions is not what made it
        // sequential.
        assert!(par1 > seq);
        let (x1b, _, for_budget, _) = run(1, Some(seq));
        assert!(!for_budget);
        assert_eq!(x1, x1b);
    }

    /// When `use_parallel` is false, the lazy pool must never be
    /// built — there's no need for one and we don't want to spawn
    /// worker threads we won't use.
    #[test]
    fn solver_with_parallel_false_does_not_build_pool() {
        let n = 32usize;
        let mut rows: Vec<usize> = Vec::new();
        let mut cols: Vec<usize> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(2.0);
            if i + 1 < n {
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
        }
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("matrix");

        let mut s = Solver::new().with_parallel(false);
        let r = s.factor(&m, None);
        assert!(matches!(r, FactorStatus::Success));
        assert!(
            s.parallel_pool.is_none(),
            "with_parallel(false) must not build a thread pool"
        );
    }

    /// Issue #154: `use_parallel` on with no pool built must run the
    /// refine in this thread, not on rayon's global pool.
    ///
    /// That state is reachable in production whenever
    /// `ThreadPoolBuilder::build()` fails — `wasm32-wasip1`, or an
    /// ordinary Linux host out of threads (`RLIMIT_NPROC`, cgroup
    /// `pids.max`). We cannot make `build()` fail from a test, so we
    /// reproduce the resulting field state directly: factor with the
    /// parallel driver off (so no pool is built), then flip the flag.
    /// `solve_refined` and `solve_many_refined` read `parallel_pool`
    /// without building one, so this exercises exactly the fallback
    /// arm those two call sites take.
    ///
    /// Issue #177 narrowed what "must not perturb numerics" means here.
    /// The original wording asserted the fallback against a plain
    /// *sequential* solver, which was only ever true because this
    /// fixture is small enough that the parallel dispatch declined the
    /// contribution-block core anyway. `use_parallel` now selects the
    /// core outright, so the invariant that actually holds — and the
    /// one worth defending — is that **pool availability changes
    /// nothing**: pool-less parallel must equal pooled parallel, bit
    /// for bit. Both are asserted below, the sequential comparison
    /// retained because on this path-like fixture the CB core and the
    /// shared-vector core do coincide, so it still has content.
    /// `tests/refined_solve_core_stability.rs` carries the same
    /// pooled-vs-pool-less assertion on a factor where they do not.
    #[test]
    fn solver_parallel_without_pool_falls_back_to_serial_refine() {
        let n = 64usize;
        let mut rows: Vec<usize> = Vec::new();
        let mut cols: Vec<usize> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(2.0 - 2.5);
            if i + 1 < n {
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
        }
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("matrix");
        let rhs: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();

        // Reference: sequential throughout.
        let mut seq = Solver::new().with_parallel(false);
        assert!(matches!(seq.factor(&m, None), FactorStatus::Success));
        let seq_x = seq.solve_refined(&m, &rhs).expect("sequential refine");
        let seq_many = seq
            .solve_many_refined(&m, &rhs, 1)
            .expect("sequential multi-refine");

        // Same factor, then `use_parallel` flipped on with
        // `parallel_pool` still `None` — the post-build-failure state.
        let mut s = Solver::new().with_parallel(false);
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
        s.use_parallel = true;
        assert!(
            s.parallel_pool.is_none(),
            "fixture must reproduce the pool-less state"
        );

        let x = s.solve_refined(&m, &rhs).expect("fallback refine");
        assert!(
            s.parallel_pool.is_none(),
            "the refine fallback must not build a pool behind our back"
        );
        for (i, (a, b)) in x.iter().zip(seq_x.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "solve_refined[{}] differs: fallback = {}, sequential = {}",
                i,
                a,
                b
            );
        }

        let many = s
            .solve_many_refined(&m, &rhs, 1)
            .expect("fallback multi-refine");
        for (i, (a, b)) in many.iter().zip(seq_many.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "solve_many_refined[{}] differs: fallback = {}, sequential = {}",
                i,
                a,
                b
            );
        }

        // Issue #177: the invariant that must hold on *every* factor —
        // requesting parallelism and getting a pool must give the same
        // bits as requesting it and not getting one.
        let mut pooled = Solver::new().with_parallel(true);
        assert!(matches!(pooled.factor(&m, None), FactorStatus::Success));
        let pooled_x = pooled.solve_refined(&m, &rhs).expect("pooled refine");
        for (i, (a, b)) in x.iter().zip(pooled_x.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "solve_refined[{}] differs: pool-less = {}, pooled = {}",
                i,
                a,
                b
            );
        }
        let pooled_many = pooled
            .solve_many_refined(&m, &rhs, 1)
            .expect("pooled multi-refine");
        for (i, (a, b)) in many.iter().zip(pooled_many.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "solve_many_refined[{}] differs: pool-less = {}, pooled = {}",
                i,
                a,
                b
            );
        }
    }

    /// Amdahl-ceiling breakdown for the parallel driver. For each
    /// large matrix, runs the sequential driver with a `Profiler`
    /// attached, reports the supernode-time histogram, and computes
    /// the Amdahl ceiling = `total_seq / max_snode_seq`. Combined
    /// with the wall-clock A/B from
    /// `solver_parallel_speedup_largematrices`, this localises
    /// whether the remaining gap to the ceiling is from
    /// non-supernode work (assembly, mutex, allocation) or from
    /// being already at the ceiling (Amdahl-bound).
    ///
    /// `#[ignore]`'d — same data-dir contract as the speedup test.
    /// Invoke under release with:
    ///
    /// ```text
    /// cargo test --release solver_parallel_profile_breakdown \
    ///     -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn solver_parallel_profile_breakdown() {
        use crate::numeric::factorize::Profiler;
        use crate::read_mtx;
        use std::path::PathBuf;
        use std::sync::{Arc, Mutex};
        use std::time::Instant;

        let dir = PathBuf::from("tests/data/large");
        if !dir.is_dir() {
            eprintln!("SKIP: {} not found.", dir.display());
            return;
        }
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "mtx"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            eprintln!("SKIP: no .mtx in {}.", dir.display());
            return;
        }

        for path in &paths {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .trim_end_matches(".mtx")
                .to_string();
            let mtx = match read_mtx(path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("[{}] SKIP read: {:?}", name, e);
                    continue;
                }
            };
            let csc = match mtx.to_csc() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("[{}] SKIP csc: {:?}", name, e);
                    continue;
                }
            };

            // Sequential with profiler.
            let prof = Arc::new(Mutex::new(Profiler::new()));
            let np = NumericParams {
                profiler: Some(prof.clone()),
                ..NumericParams::default()
            };
            let mut seq = Solver::with_params(np, SupernodeParams::default()).with_parallel(false);
            let t0 = Instant::now();
            let seq_status = seq.factor(&csc, None);
            let seq_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Parallel A/B (fresh solver, no profiler — driver does
            // not record timings).
            let mut par = Solver::new();
            let t0 = Instant::now();
            let par_status = par.factor(&csc, None);
            let par_ms = t0.elapsed().as_secs_f64() * 1e3;

            let prof = match prof.lock() {
                Ok(p) => p.clone(),
                Err(e) => {
                    eprintln!("[{}] profiler poisoned: {}", name, e);
                    continue;
                }
            };
            let report = prof.report();
            let timings = prof.timings();
            let max_ns = timings.iter().map(|t| t.ns).max().unwrap_or(0);
            let top: Vec<_> = {
                let mut v: Vec<_> = timings.iter().collect();
                v.sort_by_key(|t| std::cmp::Reverse(t.ns));
                v.into_iter().take(5).collect()
            };
            let amdahl_ceiling_ms = if max_ns > 0 {
                seq_ms / ((report.total_us as f64 * 1000.0) / (max_ns as f64))
            } else {
                f64::INFINITY
            };

            let ok_seq = matches!(seq_status, FactorStatus::Success);
            let ok_par = matches!(par_status, FactorStatus::Success);

            eprintln!();
            eprintln!(
                "=== {} (n={}, nnz={}) [seq={}, par={}]",
                name,
                csc.n,
                csc.row_idx.len(),
                if ok_seq { "OK" } else { "FAIL" },
                if ok_par { "OK" } else { "FAIL" }
            );
            eprintln!(
                "  seq wall:       {:>9.1} ms   par wall: {:>9.1} ms   measured speedup: {:.2}×",
                seq_ms,
                par_ms,
                if par_ms > 0.0 { seq_ms / par_ms } else { 0.0 }
            );
            eprintln!(
                "  n_supernodes:   {:>9}     loop: {:.1} us   prologue: {} us   epilogue: {} us   overhead: {:.1}%",
                report.n_supernodes,
                report.loop_ns as f64 / 1000.0,
                report.prologue_us,
                report.epilogue_us,
                report.overhead_pct
            );
            eprintln!(
                "  Amdahl ceiling: par >= {:>5.1} ms  ⇒ max speedup ≈ {:.2}×  (largest single snode = {:.3} us = {:.1}% of total)",
                amdahl_ceiling_ms,
                if max_ns > 0 {
                    (report.total_us as f64 * 1000.0) / (max_ns as f64)
                } else {
                    0.0
                },
                max_ns as f64 / 1000.0,
                if report.total_us > 0 {
                    100.0 * (max_ns as f64) / (report.total_us as f64 * 1000.0)
                } else {
                    0.0
                }
            );
            eprintln!("  top-5 supernodes by us:");
            for t in &top {
                eprintln!(
                    "      snode #{:6}  nrow={:6}  ncol={:6}  us={:>10.3}  ({:.1}% of total)",
                    t.snode_idx,
                    t.nrow,
                    t.ncol,
                    t.ns as f64 / 1000.0,
                    if report.total_us > 0 {
                        100.0 * (t.ns as f64) / (report.total_us as f64 * 1000.0)
                    } else {
                        0.0
                    }
                );
            }
            eprintln!("  size histogram:");
            for b in &report.buckets {
                if b.count == 0 {
                    continue;
                }
                eprintln!(
                    "      nrow {:>6}   count={:>6}   sum_us={:>10.1}   {:5.1}% of loop   avg_us={:.3}",
                    b.range,
                    b.count,
                    b.sum_ns as f64 / 1000.0,
                    b.pct_of_total,
                    b.avg_ns / 1000.0
                );
            }

            // Critical-path analysis: the TRUE parallel ceiling is
            // `total_work / longest_weighted_path_through_etree`, not
            // `total_work / max_single_snode`. The naive ceiling above
            // is an upper bound; the weighted-path ceiling is what an
            // ideal scheduler with infinite workers can actually
            // reach. If `true_ceiling ≈ measured_speedup`, the etree
            // topology is the limit and no scheduler change will
            // help — only restructuring (e.g. intra-supernode
            // parallelism) can. Re-runs `symbolic_factorize` because
            // the Solver consumed its symbolic; the call is
            // deterministic.
            let symbolic =
                match crate::symbolic::symbolic_factorize(&csc, &SupernodeParams::default()) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("  (skip critical path: symbolic_factorize failed: {:?})", e);
                        continue;
                    }
                };
            let n_snodes = symbolic.supernodes.len();
            let mut work_ns = vec![0u64; n_snodes];
            for t in timings {
                if t.snode_idx < n_snodes {
                    work_ns[t.snode_idx] = t.ns;
                }
            }
            // Postorder property: child indices < parent index, so a
            // single forward pass computes earliest-finish bottom-up.
            let mut earliest_finish = vec![0u64; n_snodes];
            for (i, snode) in symbolic.supernodes.iter().enumerate() {
                let max_child = snode
                    .children
                    .iter()
                    .filter(|&&c| c < n_snodes)
                    .map(|&c| earliest_finish[c])
                    .max()
                    .unwrap_or(0);
                earliest_finish[i] = max_child + work_ns[i];
            }
            let critical_path_ns = earliest_finish.iter().max().copied().unwrap_or(0);
            let total_ns = work_ns.iter().sum::<u64>();
            let true_ceiling = if critical_path_ns > 0 {
                (total_ns as f64) / (critical_path_ns as f64)
            } else {
                0.0
            };
            // Depth from root (root = 0). Build parent table from
            // children, then walk parents in reverse postorder.
            let mut parent: Vec<Option<usize>> = vec![None; n_snodes];
            for (i, s) in symbolic.supernodes.iter().enumerate() {
                for &c in &s.children {
                    if c < n_snodes {
                        parent[c] = Some(i);
                    }
                }
            }
            let mut depth = vec![0usize; n_snodes];
            for i in (0..n_snodes).rev() {
                if let Some(p) = parent[i] {
                    depth[i] = depth[p] + 1;
                }
            }
            let max_depth = *depth.iter().max().unwrap_or(&0);
            let mut level_count = vec![0usize; max_depth + 1];
            let mut level_work_ns = vec![0u64; max_depth + 1];
            for i in 0..n_snodes {
                level_count[depth[i]] += 1;
                level_work_ns[depth[i]] += work_ns[i];
            }
            eprintln!(
                "  CRITICAL PATH: {:.1} us = {:.3} ms   total_work: {:.1} us = {:.3} ms",
                critical_path_ns as f64 / 1000.0,
                (critical_path_ns as f64) / 1e6,
                total_ns as f64 / 1000.0,
                (total_ns as f64) / 1e6
            );
            eprintln!(
                "  TRUE parallel ceiling: {:.2}× (total_work / critical_path)",
                true_ceiling
            );
            eprintln!(
                "  etree depth: max={}  upper-tree level distribution (top 15 levels from root):",
                max_depth
            );
            for d in 0..=(max_depth.min(14)) {
                if level_count[d] == 0 {
                    continue;
                }
                eprintln!(
                    "      depth {:>4}  count={:>6}  work_us={:>10.1}  ({:.1}% of total)",
                    d,
                    level_count[d],
                    level_work_ns[d] as f64 / 1000.0,
                    if total_ns > 0 {
                        100.0 * (level_work_ns[d] as f64) / (total_ns as f64)
                    } else {
                        0.0
                    }
                );
            }
        }
        eprintln!();
    }

    /// Wall-clock A/B between the parallel and sequential drivers on
    /// the four matrices in `tests/data/large/`. `#[ignore]`'d
    /// because it requires the large-matrix data dir (gitignored)
    /// and is a measurement, not a correctness gate.
    ///
    /// Invoke under release with:
    ///
    /// ```text
    /// cargo test --release solver_parallel_speedup_largematrices \
    ///     -- --ignored --nocapture
    /// ```
    ///
    /// Prints per-matrix wall-clock for `Solver::new()` (parallel)
    /// vs `Solver::new().with_parallel(false)` (sequential), plus
    /// the inertia check across both modes. Output is parsed by
    /// `dev/sessions/*.md` checkpoints — keep the format stable.
    #[test]
    #[ignore]
    fn solver_parallel_speedup_largematrices() {
        use crate::read_mtx;
        use std::path::PathBuf;
        use std::time::Instant;

        let dir = PathBuf::from("tests/data/large");
        if !dir.is_dir() {
            eprintln!("SKIP: {} not found.", dir.display());
            return;
        }

        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "mtx"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            eprintln!("SKIP: no .mtx in {}.", dir.display());
            return;
        }

        eprintln!(
            "\n  matrix                          n       nnz   par_ms   seq_ms  speedup  inertia_eq"
        );
        eprintln!(
            "  ------------------------------ -------- -------- -------- -------- -------- ----------"
        );
        for path in &paths {
            let mtx = match read_mtx(path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("  SKIP {}: {:?}", path.display(), e);
                    continue;
                }
            };
            let csc = match mtx.to_csc() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("  SKIP {}: csc {:?}", path.display(), e);
                    continue;
                }
            };
            let nnz = csc.row_idx.len();
            let n = csc.n;

            let mut par = Solver::new();
            let t0 = Instant::now();
            let par_status = par.factor(&csc, None);
            let par_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut seq = Solver::new().with_parallel(false);
            let t0 = Instant::now();
            let seq_status = seq.factor(&csc, None);
            let seq_ms = t0.elapsed().as_secs_f64() * 1e3;

            let par_ok = matches!(par_status, FactorStatus::Success);
            let seq_ok = matches!(seq_status, FactorStatus::Success);
            let inertia_eq = if par_ok && seq_ok {
                par.num_negative_eigenvalues() == seq.num_negative_eigenvalues()
            } else {
                false
            };

            let speedup = if par_ms > 0.0 { seq_ms / par_ms } else { 0.0 };
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .trim_end_matches(".mtx");
            eprintln!(
                "  {:30} {:8} {:8} {:8.1} {:8.1} {:7.2}× {:>10}",
                name,
                n,
                nnz,
                par_ms,
                seq_ms,
                speedup,
                if inertia_eq {
                    "yes"
                } else if par_ok && seq_ok {
                    "NO"
                } else {
                    "(failed)"
                }
            );
        }
        eprintln!();
    }

    /// Thread-count sweep: factor each large corpus matrix under the
    /// parallel driver with `RAYON_NUM_THREADS=1,2,4,8` (a custom
    /// rayon pool is built per row). Used to discriminate between
    /// compute-bound and memory-bandwidth-bound regimes — if speedup
    /// flattens at 4→8 threads on a matrix, the inner kernel has
    /// saturated DRAM bandwidth, not lock contention or per-task
    /// overhead.
    ///
    /// `#[ignore]` for the same reason as
    /// `solver_parallel_speedup_largematrices`: requires the
    /// gitignored large-matrix data dir and is a measurement, not a
    /// correctness gate.
    ///
    /// Invoke under release with:
    ///
    /// ```text
    /// cargo test --release solver_parallel_threadcount_sweep \
    ///     -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn solver_parallel_threadcount_sweep() {
        use crate::read_mtx;
        use std::path::PathBuf;
        use std::time::Instant;

        let dir = PathBuf::from("tests/data/large");
        if !dir.is_dir() {
            eprintln!("SKIP: {} not found.", dir.display());
            return;
        }

        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "mtx"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            eprintln!("SKIP: no .mtx in {}.", dir.display());
            return;
        }

        let thread_counts: &[usize] = &[1, 2, 4, 8];
        eprintln!(
            "\n  matrix                          n       nnz    T=1_ms   T=2_ms   T=4_ms   T=8_ms   sp_2   sp_4   sp_8"
        );
        eprintln!(
            "  ------------------------------ -------- -------- -------- -------- -------- -------- ------ ------ ------"
        );
        for path in &paths {
            let mtx = match read_mtx(path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("  SKIP {}: {:?}", path.display(), e);
                    continue;
                }
            };
            let csc = match mtx.to_csc() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("  SKIP {}: csc {:?}", path.display(), e);
                    continue;
                }
            };
            let nnz = csc.row_idx.len();
            let n = csc.n;

            let mut wall_ms: Vec<f64> = Vec::with_capacity(thread_counts.len());
            for &nt in thread_counts {
                let pool = match rayon::ThreadPoolBuilder::new().num_threads(nt).build() {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!(
                            "  SKIP {}: failed to build rayon pool with {} threads: {}",
                            path.display(),
                            nt,
                            e
                        );
                        continue;
                    }
                };
                let elapsed_ms = pool.install(|| {
                    let mut solver = Solver::new();
                    let t0 = Instant::now();
                    let _ = solver.factor(&csc, None);
                    t0.elapsed().as_secs_f64() * 1e3
                });
                wall_ms.push(elapsed_ms);
            }

            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .trim_end_matches(".mtx");
            let t1 = wall_ms.first().copied().unwrap_or(f64::NAN);
            let t2 = wall_ms.get(1).copied().unwrap_or(f64::NAN);
            let t4 = wall_ms.get(2).copied().unwrap_or(f64::NAN);
            let t8 = wall_ms.get(3).copied().unwrap_or(f64::NAN);
            let sp2 = if t2 > 0.0 { t1 / t2 } else { f64::NAN };
            let sp4 = if t4 > 0.0 { t1 / t4 } else { f64::NAN };
            let sp8 = if t8 > 0.0 { t1 / t8 } else { f64::NAN };
            eprintln!(
                "  {:30} {:8} {:8} {:8.1} {:8.1} {:8.1} {:8.1} {:5.2}× {:5.2}× {:5.2}×",
                name, n, nnz, t1, t2, t4, t8, sp2, sp4, sp8
            );
        }
        eprintln!();
    }

    /// Diagnostic: profile the parallel driver's shared storage across
    /// the large-matrix corpus. Wires
    /// `NumericParams::parallel_telemetry` and reports per-matrix
    /// wait/hold time on the task-boundary contribution slots and store
    /// time on the write-once `node_factors_out` cells, plus the aggregate
    /// time spent inside `factor_one_supernode`. Aggregated body time
    /// across N workers can exceed wall time by up to N×, which
    /// reveals worker idleness when (body / N) < wall.
    ///
    /// Motivation: post-perf session 2026-05-12-01, cont-201 sits at
    /// ~30% of its 4.83× node-level parallel ceiling. The suspects were
    /// two global mutexes and rayon task-spawn overhead. The mutexes are
    /// gone (pounce#965), so the waits should be near zero; the test now
    /// shows that and splits the rest of the time by phase.
    ///
    /// Ignored by default — same gating as
    /// `solver_parallel_threadcount_sweep`.
    ///
    /// Invoke under release with:
    ///
    /// ```text
    /// cargo test --release solver_parallel_lock_breakdown \
    ///     -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn solver_parallel_lock_breakdown() {
        use crate::numeric::factorize::AtomicLockStats;
        use crate::read_mtx;
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::time::Instant;

        let dir = PathBuf::from("tests/data/large");
        if !dir.is_dir() {
            eprintln!("SKIP: {} not found.", dir.display());
            return;
        }

        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "mtx"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            eprintln!("SKIP: no .mtx in {}.", dir.display());
            return;
        }

        // Use a single fixed pool size so the breakdown is
        // apples-to-apples across matrices. 4 threads strikes a
        // balance: enough to surface contention, not so many that
        // worker idleness obscures it.
        let n_threads = 4usize;
        let pool = match rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
        {
            Ok(p) => p,
            Err(e) => {
                eprintln!("SKIP: rayon pool build failed: {}", e);
                return;
            }
        };

        eprintln!(
            "\n  Parallel shared-storage + phase breakdown (T={} threads)",
            n_threads
        );
        eprintln!(
            "  matrix                 wall_ms  body_ms_agg  body/T   contrib_wait_ms  contrib_hold_ms  nf_store_ms  n_tasks  body_frac  wait_frac"
        );
        eprintln!(
            "  ---------------------- -------- ----------- -------- ---------------- ---------------- ----------- -------- --------- ---------"
        );

        for path in &paths {
            let mtx = match read_mtx(path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("  SKIP {}: {:?}", path.display(), e);
                    continue;
                }
            };
            let csc = match mtx.to_csc() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("  SKIP {}: csc {:?}", path.display(), e);
                    continue;
                }
            };
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .trim_end_matches(".mtx");

            let stats = Arc::new(AtomicLockStats::default());
            let np = NumericParams {
                parallel_telemetry: Some(stats.clone()),
                fma: false,
                allow_delayed_pivots: true,
                cascade_break_ratio: None,
                cascade_break_eps: None,
                min_parallel_flops: None,
                ..NumericParams::default()
            };

            // First call pays the symbolic-analyze cost; second call
            // hits the Solver's pattern-fingerprint cache so wall ≈
            // pure numeric. This matches the pounce/IPM use case
            // where many factors reuse the same SymbolicFactorization.
            // We report the SECOND call's stats so the breakdown
            // reflects the production hot path.
            let (wall_ms, snap, wall_first_ms) = pool.install(|| {
                let mut solver = Solver::with_params(np, SupernodeParams::default());
                let t_first = Instant::now();
                let _ = solver.factor(&csc, None);
                let wall_first = t_first.elapsed().as_secs_f64() * 1e3;
                // Reset telemetry so the snapshot reflects only the
                // second call.
                stats
                    .contrib_wait_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .contrib_hold_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .node_factors_hold_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .factor_body_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .task_wall_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .ws_lock_wait_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats.n_tasks.store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_scaling_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_permute_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_symmetric_pattern_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_tree_setup_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_thread_ws_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_leaves_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_scope_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                stats
                    .phase_collect_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                let t0 = Instant::now();
                let _ = solver.factor(&csc, None);
                let wall = t0.elapsed().as_secs_f64() * 1e3;
                (wall, stats.snapshot(), wall_first)
            });

            eprintln!(
                "  --- {} (cold wall={:.1} ms, cached/2nd wall={:.1} ms) ---",
                name, wall_first_ms, wall_ms
            );

            let body_ms_agg = (snap.factor_body_ns as f64) / 1e6;
            let body_per_t = body_ms_agg / (n_threads as f64);
            let body_frac = if wall_ms > 0.0 {
                body_per_t / wall_ms
            } else {
                0.0
            };
            let total_wait_ms = snap.contrib_wait_ns as f64 / 1e6;
            let wait_frac_agg = if body_ms_agg > 0.0 {
                total_wait_ms / body_ms_agg
            } else {
                0.0
            };

            eprintln!(
                "  {:22} {:8.1} {:11.1} {:8.1} {:16.3} {:16.3} {:11.3} {:8} {:8.2}× {:8.2}%",
                name,
                wall_ms,
                body_ms_agg,
                body_per_t,
                snap.contrib_wait_ns as f64 / 1e6,
                snap.contrib_hold_ns as f64 / 1e6,
                snap.node_factors_hold_ns as f64 / 1e6,
                snap.n_tasks,
                body_frac,
                wait_frac_agg * 100.0
            );
            // Per-phase breakdown of the (sequential) driver wrapper
            // — these run on the calling thread before/after the
            // rayon::scope. They form the "non-loop" floor that
            // bounds achievable parallel speedup, independent of how
            // many threads you give it.
            let scaling = snap.phase_scaling_ns as f64 / 1e6;
            let permute = snap.phase_permute_ns as f64 / 1e6;
            let sympat = snap.phase_symmetric_pattern_ns as f64 / 1e6;
            let tree = snap.phase_tree_setup_ns as f64 / 1e6;
            let tws = snap.phase_thread_ws_ns as f64 / 1e6;
            let leaves = snap.phase_leaves_ns as f64 / 1e6;
            let scope = snap.phase_scope_ns as f64 / 1e6;
            let collect = snap.phase_collect_ns as f64 / 1e6;
            let phase_sum = scaling + permute + sympat + tree + tws + leaves + scope + collect;
            let non_loop = phase_sum - scope;
            eprintln!(
                "    phases (ms): scaling={:.2} permute={:.2} sympat={:.2} tree={:.2} thread_ws={:.2} leaves={:.2} scope={:.2} collect={:.2}",
                scaling, permute, sympat, tree, tws, leaves, scope, collect,
            );
            eprintln!(
                "    sum_phases={:.2} ms,  non_loop (everything except rayon::scope)={:.2} ms,  scope/wall={:.2}",
                phase_sum,
                non_loop,
                if wall_ms > 0.0 { scope / wall_ms } else { 0.0 },
            );

            // Within-scope breakdown: where does the rayon::scope
            // wall time go? `scope` is the wall time of the
            // rayon::scope on the calling thread. We measure
            // `task_wall_agg`, the aggregate wall time of the
            // `scope.spawn` closure body across all tasks (includes
            // lock waits + factor_body + per-task control flow). The
            // gap `scope * T - task_wall_agg` is rayon idle (a
            // worker has no eligible task and is waiting), which
            // upper-bounds the parallelism deficit attributable to
            // the etree topology + scheduler. Within each task,
            // `task_wall_per_t - body_per_t - (contrib + nf + ws)`
            // is the per-task control-flow floor.
            let task_wall_agg = snap.task_wall_ns as f64 / 1e6;
            let task_wall_per_t = task_wall_agg / (n_threads as f64);
            let ws_wait = snap.ws_lock_wait_ns as f64 / 1e6;
            let scope_capacity = scope * (n_threads as f64);
            let rayon_idle = (scope_capacity - task_wall_agg).max(0.0);
            let in_task_locks = (snap.contrib_wait_ns
                + snap.contrib_hold_ns
                + snap.node_factors_hold_ns
                + snap.ws_lock_wait_ns) as f64
                / 1e6;
            let ctrl_flow_agg = (task_wall_agg - body_ms_agg - in_task_locks).max(0.0);
            eprintln!(
                "    within-scope: task_wall_agg={:.2} ms  task_wall/T={:.2} ms  ws_wait_agg={:.3} ms  in_task_locks_agg={:.2} ms  ctrl_flow_agg={:.2} ms  rayon_idle (scope·T − task_wall)={:.2} ms ({:.0}% of capacity)",
                task_wall_agg,
                task_wall_per_t,
                ws_wait,
                in_task_locks,
                ctrl_flow_agg,
                rayon_idle,
                if scope_capacity > 0.0 {
                    100.0 * rayon_idle / scope_capacity
                } else {
                    0.0
                },
            );
        }
        eprintln!();
    }

    /// Probe: what does `pick_scaling_strategy` return for each
    /// corpus matrix, and where does the wall time inside
    /// `phase_scaling_ns` actually live? Splits the 3.95 ms cont-201
    /// cached-mode scaling slice into (strategy pick) +
    /// (compute_scaling) + (scaling_pivot_order build).
    ///
    /// The hypothesis under test: the scaling phase's per-factor cost
    /// is unavoidable per-iteration value-dependent work (InfNorm
    /// must re-run because it depends on values, not pattern), NOT a
    /// missed cache. If true, the 3.95 ms is fundamental and not
    /// recoverable for the IPM hot path. If false (e.g. the
    /// strategy-pick or scaling_pivot_order build dominates),
    /// there is engineering work available.
    #[test]
    #[ignore]
    fn solver_scaling_phase_split() {
        use crate::read_mtx;
        use crate::scaling::{compute_scaling_with_cache, pick_scaling_strategy};
        use std::path::PathBuf;
        use std::time::Instant;

        let dir = PathBuf::from("tests/data/large");
        if !dir.is_dir() {
            eprintln!("SKIP: {} not found.", dir.display());
            return;
        }

        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "mtx"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            eprintln!("SKIP: no .mtx in {}.", dir.display());
            return;
        }

        eprintln!("\n  Scaling-phase split (Auto strategy default)");
        eprintln!(
            "  matrix                 n       nnz     picked        pick_ms  scale_ms  reorder_ms  total_ms"
        );
        eprintln!(
            "  ---------------------- ------- ------- ------------- -------  --------  ----------  --------"
        );

        for path in &paths {
            let mtx = match read_mtx(path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let csc = match mtx.to_csc() {
                Ok(c) => c,
                Err(_) => continue,
            };
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .trim_end_matches(".mtx");

            // Strategy pick: scans col_ptr (O(n)) for diag-only count.
            let t0 = Instant::now();
            let picked = pick_scaling_strategy(&csc);
            let pick_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Compute scaling itself with the resolved strategy.
            // We deliberately pass `cache = None` here so the timing
            // reflects the path the Solver hits when no MC64 cache
            // was built (most non-arrow matrices). For MC64 cases we
            // would need the cache; documented below.
            let t1 = Instant::now();
            let (scaling_vec, _info) = match compute_scaling_with_cache(&csc, &picked, None) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let scale_ms = t1.elapsed().as_secs_f64() * 1e3;

            // Reorder: O(n) gather under symbolic.perm. We don't have
            // the symbolic factorize here; use identity perm to time
            // the gather kernel itself. This upper-bounds the cache-
            // friendly case; the real path has a non-identity perm.
            let perm: Vec<usize> = (0..csc.n).collect();
            let t2 = Instant::now();
            let _reordered: Vec<f64> = perm.iter().map(|&old| scaling_vec[old]).collect();
            let reorder_ms = t2.elapsed().as_secs_f64() * 1e3;

            let total = pick_ms + scale_ms + reorder_ms;
            let picked_label = format!("{:?}", picked);
            eprintln!(
                "  {:22} {:7} {:7} {:13} {:7.3}  {:7.3}   {:7.3}     {:7.3}",
                name,
                csc.n,
                csc.nnz(),
                picked_label,
                pick_ms,
                scale_ms,
                reorder_ms,
                total
            );
        }
        eprintln!();
    }

    /// Bit-exact parity: factoring the same matrix under the
    /// parallel driver and the sequential driver must produce
    /// identical summed inertia and identical `solve(rhs)` output.
    /// The parallel driver documents bit-exact parity (same FP sum
    /// order per supernode, per-thread workspaces, mutex only on
    /// the contribution-block store), so this is asserted with
    /// `==`, not a tolerance. Per CLAUDE.md hard rules, do not
    /// loosen this to a tolerance without recorded justification.
    ///
    /// Fixture: 64 independent 2×2 indefinite blocks `[[1, 2],
    /// [2, 1]]` give n = 128 with 64 disjoint elimination trees,
    /// well above the `N_PAR_MIN = 32` gate so the parallel driver
    /// actually dispatches the rayon task graph rather than falling
    /// through to the sequential path.
    #[test]
    fn solver_parallel_factor_matches_sequential() {
        const N_BLOCKS: usize = 64;
        let n = 2 * N_BLOCKS;
        let mut rows = Vec::with_capacity(3 * N_BLOCKS);
        let mut cols = Vec::with_capacity(3 * N_BLOCKS);
        let mut vals = Vec::with_capacity(3 * N_BLOCKS);
        for b in 0..N_BLOCKS {
            let i = 2 * b;
            // Lower triangle of [[1, 2], [2, 1]] per block.
            rows.push(i);
            cols.push(i);
            vals.push(1.0);
            rows.push(i + 1);
            cols.push(i);
            vals.push(2.0);
            rows.push(i + 1);
            cols.push(i + 1);
            vals.push(1.0);
        }
        let csc = CscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();

        // Deterministic RHS: 1..=n as f64.
        let rhs: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();

        // Issue #154: `with_parallel(true)` explicitly. The default is
        // platform-derived now, so `Solver::new()` on a single-CPU
        // runner would make this test compare the sequential driver
        // against itself and pass vacuously — the bit-exactness
        // contract from #7 would stop being checked without failing.
        let mut par = Solver::new().with_parallel(true);
        assert!(par.parallel());
        assert!(matches!(par.factor(&csc, None), FactorStatus::Success));
        let par_factors = par.factors().expect("parallel factors");
        let par_inertia =
            par_factors
                .node_factors
                .iter()
                .fold((0usize, 0usize, 0usize), |(p, ng, z), nf| {
                    (
                        p + nf.inertia.positive,
                        ng + nf.inertia.negative,
                        z + nf.inertia.zero,
                    )
                });
        let par_n_supernodes = par_factors.node_factors.len();
        assert!(
            par_n_supernodes >= crate::numeric::factorize::N_PAR_MIN,
            "fixture should produce >= N_PAR_MIN supernodes, got {}",
            par_n_supernodes
        );
        let par_neg = par.num_negative_eigenvalues();
        let par_x = par.solve(&rhs).expect("parallel solve");

        let mut seq = Solver::new().with_parallel(false);
        assert!(!seq.parallel());
        assert!(matches!(seq.factor(&csc, None), FactorStatus::Success));
        let seq_inertia = seq
            .factors()
            .expect("sequential factors")
            .node_factors
            .iter()
            .fold((0usize, 0usize, 0usize), |(p, ng, z), nf| {
                (
                    p + nf.inertia.positive,
                    ng + nf.inertia.negative,
                    z + nf.inertia.zero,
                )
            });
        let seq_neg = seq.num_negative_eigenvalues();
        let seq_x = seq.solve(&rhs).expect("sequential solve");

        assert_eq!(par_inertia, seq_inertia, "summed inertia mismatch");
        assert_eq!(par_neg, seq_neg, "num_negative_eigenvalues mismatch");
        for (i, (a, b)) in par_x.iter().zip(seq_x.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "solve[{}] differs: parallel = {} ({:#x}), sequential = {} ({:#x})",
                i,
                a,
                a.to_bits(),
                b,
                b.to_bits()
            );
        }
    }

    /// Issue #51 corpus regression — sticky-Auto pin must hold across
    /// real IPM-iter dumps on every `tests/data/parity/<family>/` dir
    /// that has ≥ 2 iter snapshots of the same KKT pattern.
    ///
    /// The pre-fix bug surfaced on `powerflow22`: between IPM iters
    /// (same pattern, drifted values) `pick_scaling_strategy` flapped
    /// between MC64 and InfNorm, and `PartialSingular` outcomes
    /// dropped the MC64 cache — `factor_5` reran the Hungarian from
    /// scratch in 53 s instead of riding the cache at ~1 s. Our cache
    /// tests only exercised *identical*-value refactors, so the flap
    /// surface was invisible.
    ///
    /// Defense: walk every parity dir that has multiple `.mtx`
    /// snapshots (acopp30, ceri651a, hatfldbne, hatfldg, hahn1,
    /// degenlpb, ssi, meyer3ne, …), build one `Solver::new()`, factor
    /// every snapshot in lexicographic (iter) order, and assert:
    ///
    /// 1. The pattern fingerprint matches across iters (sanity — if a
    ///    corpus dir has mixed patterns the test skips that family).
    /// 2. `symbolic_call_count() == 1` after every factor: the
    ///    symbolic cache must survive the value drift.
    /// 3. `auto_picked_strategy` is `Some(_)` after iter 0 and the
    ///    *same* `Some(_)` after every later iter (no flap).
    /// 4. If the family resolved to `Mc64Symmetric`,
    ///    `mc64_cache_hit_count() >= N - 1` over N factors (subject to
    ///    the value-bound check passing — if it rejects we tolerate
    ///    misses, but the strategy choice must still be sticky).
    ///
    /// Skipped families: ones where the corpus genuinely changes
    /// pattern between snapshots (no Iter-A → Iter-B value-drift
    /// relationship to test), or where any factor returns
    /// non-`Success` / `Singular` (out of scope for this test —
    /// inertia gating is covered elsewhere).
    ///
    /// `#[ignore]` because the test sweeps the parity corpus and runs
    /// real factorizations end-to-end. Invoke with:
    ///
    /// ```text
    /// cargo test --release issue_51_corpus_sticky_auto_holds_across_ipm_iters \
    ///     -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn issue_51_corpus_sticky_auto_holds_across_ipm_iters() {
        use crate::read_mtx;
        use std::path::PathBuf;

        let root = PathBuf::from("tests/data/parity");
        if !root.is_dir() {
            eprintln!("SKIP: {} not found.", root.display());
            return;
        }

        let mut families: Vec<PathBuf> = std::fs::read_dir(&root)
            .expect("read_dir parity root")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        families.sort();

        let mut tested = 0usize;
        let mut skipped_singleton = 0usize;
        let mut skipped_pattern_drift = 0usize;
        let mut skipped_non_success = 0usize;
        let mut by_strategy: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();

        for fam_dir in &families {
            let fam = fam_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .to_string();

            let mut snaps: Vec<PathBuf> = std::fs::read_dir(fam_dir)
                .expect("read_dir family")
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "mtx"))
                .collect();
            snaps.sort();
            if snaps.len() < 2 {
                skipped_singleton += 1;
                continue;
            }

            // Load every iter into CSC up front, verify shared pattern
            // (sanity — corpus convention is one problem per family,
            // but skip-don't-fail if a family violates it).
            let mut csc_iters: Vec<crate::sparse::csc::CscMatrix> = Vec::with_capacity(snaps.len());
            let mut pattern_drift = false;
            for p in &snaps {
                let m = match read_mtx(p) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("[{}] SKIP read {}: {:?}", fam, p.display(), e);
                        pattern_drift = true;
                        break;
                    }
                };
                let csc = match m.to_csc() {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[{}] SKIP to_csc {}: {:?}", fam, p.display(), e);
                        pattern_drift = true;
                        break;
                    }
                };
                if let Some(first) = csc_iters.first() {
                    if PatternFingerprint::of(first) != PatternFingerprint::of(&csc) {
                        eprintln!(
                            "[{}] SKIP: pattern drift between {} and {}",
                            fam,
                            snaps[0].display(),
                            p.display()
                        );
                        pattern_drift = true;
                        break;
                    }
                }
                csc_iters.push(csc);
            }
            if pattern_drift {
                skipped_pattern_drift += 1;
                continue;
            }

            // Factor every iter against one Solver. We must observe
            // sticky behavior across all of them.
            let mut s = Solver::new();
            let n_iters = csc_iters.len();
            let mut any_non_success = false;
            let mut first_pick: Option<ScalingStrategy> = None;
            for (idx, csc) in csc_iters.iter().enumerate() {
                let status = s.factor(csc, None);
                match status {
                    FactorStatus::Success => {}
                    other => {
                        eprintln!(
                            "[{}] iter {} → {:?} (non-Success); skipping family",
                            fam, idx, other
                        );
                        any_non_success = true;
                        break;
                    }
                }

                // Invariant 2: symbolic cache must hold across iters.
                assert_eq!(
                    s.symbolic_call_count(),
                    1,
                    "[{}] iter {}: symbolic_call_count grew to {} — symbolic \
                     cache invalidated by value drift on shared pattern",
                    fam,
                    idx,
                    s.symbolic_call_count()
                );

                // Invariant 3: sticky-Auto pin populated on iter 0,
                // unchanged on iter N.
                let picked = s.auto_picked_strategy.clone().unwrap_or_else(|| {
                    panic!(
                        "[{}] iter {}: auto_picked_strategy not set after \
                         successful Auto factor",
                        fam, idx
                    )
                });
                if let Some(first) = &first_pick {
                    assert!(
                        scaling_eq(first, &picked),
                        "[{}] iter {}: auto_picked_strategy flapped from \
                         {:?} to {:?} on shared pattern — sticky-Auto pin \
                         broken (issue #51 regression)",
                        fam,
                        idx,
                        first,
                        picked
                    );
                } else {
                    first_pick = Some(picked);
                }
            }
            if any_non_success {
                skipped_non_success += 1;
                continue;
            }

            let first_pick = first_pick.expect("at least one iter must have populated first_pick");

            // MC64 cache hit count is informational, not asserted.
            // The value-bound check (`mc64_value_bound_passes`) is
            // designed to reject reuse when values have drifted past
            // the matching's diagonal-dominance bound, and parity
            // corpus dirs sample non-adjacent IPM iters (e.g. HAHN1
            // has iters 4, 6, 23) where genuine drift is expected.
            // The defensive invariant for issue #51 is the *sticky
            // pick* assertion above — picker flap forces the
            // Hungarian to rerun unconditionally; cache rejection is
            // by design and falls through to the fresh-MC64 path,
            // which is correct (just slower than a hit).

            tested += 1;
            *by_strategy.entry(format!("{:?}", first_pick)).or_insert(0) += 1;
            eprintln!(
                "[{}] {} iters, sticky pick = {:?}, mc64 hits = {}, \
                 mc64 fallback bumps = {}",
                fam,
                n_iters,
                first_pick,
                s.mc64_cache_hit_count(),
                s.mc64_fallback_count()
            );
        }

        eprintln!();
        eprintln!(
            "issue #51 corpus regression: {} families tested \
             ({} singleton-skip, {} pattern-drift-skip, {} non-success-skip)",
            tested, skipped_singleton, skipped_pattern_drift, skipped_non_success
        );
        for (k, v) in &by_strategy {
            eprintln!("  {:>20}: {}", k, v);
        }

        // Guard against corpus regression where the test silently
        // covers zero families.
        assert!(
            tested >= 5,
            "expected at least 5 multi-iter parity families; only {} \
             actually exercised — corpus has likely changed shape",
            tested
        );
    }

    /// `ScalingStrategy` does not derive `Eq` (the `External(Vec<f64>)`
    /// variant carries float weights) so we compare by-variant for the
    /// purposes of the issue #51 corpus sticky check. Auto resolution
    /// only ever produces `Identity`, `InfNorm`, or `Mc64Symmetric`
    /// (never `External` and never `Auto` itself), so variant equality
    /// is the right granularity.
    fn scaling_eq(a: &ScalingStrategy, b: &ScalingStrategy) -> bool {
        matches!(
            (a, b),
            (ScalingStrategy::Identity, ScalingStrategy::Identity)
                | (ScalingStrategy::InfNorm, ScalingStrategy::InfNorm)
                | (
                    ScalingStrategy::Mc64Symmetric,
                    ScalingStrategy::Mc64Symmetric
                )
                | (ScalingStrategy::Auto, ScalingStrategy::Auto)
        )
    }

    // ---- ordering race selection policy (issue #203) ----------------
    //
    // `pick_race_winner` is pure so the policy can be pinned without
    // running a factorization, where timing noise would make the
    // assertions flaky.

    fn inr(p: usize, n: usize) -> Inertia {
        Inertia {
            positive: p,
            negative: n,
            zero: 0,
        }
    }

    #[test]
    fn race_picks_the_fastest_arm_outside_the_margin() {
        let o = vec![
            (Some(1000u128), Some(inr(5, 5))),
            (Some(400), Some(inr(5, 5))),
            (Some(900), Some(inr(5, 5))),
        ];
        assert_eq!(pick_race_winner(&o, 0.05), (Some(1), false));
    }

    #[test]
    fn race_breaks_near_ties_by_caller_order() {
        // 400 vs 410 is inside a 5% margin: the earlier-listed arm wins,
        // so timing noise cannot flip the choice.
        let o = vec![
            (Some(410u128), Some(inr(5, 5))),
            (Some(400), Some(inr(5, 5))),
        ];
        assert_eq!(pick_race_winner(&o, 0.05), (Some(0), false));
        // Outside the margin the fastest wins.
        assert_eq!(pick_race_winner(&o, 0.001), (Some(1), false));
    }

    #[test]
    fn race_ignores_failed_arms() {
        let o = vec![(None, None), (Some(700u128), Some(inr(5, 5))), (None, None)];
        assert_eq!(pick_race_winner(&o, 0.05), (Some(1), false));
    }

    #[test]
    fn race_declines_when_every_arm_failed() {
        let o = vec![(None, None), (None, None)];
        assert_eq!(pick_race_winner(&o, 0.05), (None, false));
    }

    #[test]
    fn race_declines_on_inertia_disagreement() {
        // Two orderings that disagree about the matrix is a correctness
        // signal; a stopwatch must not settle it.
        let o = vec![
            (Some(100u128), Some(inr(5, 5))),
            (Some(900), Some(inr(6, 4))),
        ];
        assert_eq!(pick_race_winner(&o, 0.05), (None, true));
    }

    #[test]
    fn race_margin_is_clamped_to_non_negative() {
        let s = Solver::new().with_race_margin(-1.0);
        assert_eq!(s.race_margin, 0.0);
        let s = Solver::new().with_race_margin(f64::NAN);
        assert_eq!(s.race_margin, 0.0);
        let s = Solver::new().with_race_margin(0.2);
        assert_eq!(s.race_margin, 0.2);
    }

    #[test]
    fn race_is_off_by_default() {
        let s = Solver::new();
        assert!(s.race_arms.is_empty());
        assert!(s.last_race().is_none());
    }

    /// Every configuration field a builder can set must reach the race
    /// probe. A field left behind means the race times an arm under a
    /// configuration the real solver never uses — which is how
    /// `mc64_cache_enabled` was caught. When a new `with_*` builder
    /// adds a field, this test is where it must be registered.
    #[test]
    fn race_probe_inherits_every_configured_field() {
        let s = Solver::new()
            .with_parallel(false)
            .with_num_threads(3)
            .with_fma(true)
            .with_fma_large_fronts(4096)
            .with_static_pivoting(true)
            .with_cascade_break(3.5)
            .with_auto_cascade_break(2.5)
            .with_mc64_cache(false)
            .with_scaling(ScalingStrategy::Identity)
            .with_cascade_break_eps(1e-7)
            .with_static_pivot_threshold(1e-9)
            .with_partial_singular_warning(true)
            .with_sqd_mode(true)
            .with_ordering_escalation(Some(12.0))
            .with_reanalysis(ReanalysisPolicy::Always)
            .with_ordering_race(vec![OrderingMethod::Amd, OrderingMethod::Amf]);
        let p = s.race_probe();

        // Everything the `with_*` builders write into `numeric_params`.
        // `NumericParams` is not `PartialEq`, so compare its `Debug`
        // rendering — that covers every field without needing the
        // derive, and a new field shows up in it automatically.
        assert_eq!(
            format!("{:?}", p.numeric_params),
            format!("{:?}", s.numeric_params),
            "numeric_params"
        );
        assert_eq!(p.snode_params.nemin, s.snode_params.nemin, "snode_params");
        // Top-level configuration fields.
        assert_eq!(p.use_parallel, s.use_parallel, "use_parallel");
        assert_eq!(p.num_threads, s.num_threads, "num_threads");
        assert_eq!(p.pivtol_max, s.pivtol_max, "pivtol_max");
        assert_eq!(p.quality_level, s.quality_level, "quality_level");
        assert_eq!(
            p.ordering_escalation_growth, s.ordering_escalation_growth,
            "ordering_escalation_growth"
        );
        assert_eq!(
            p.auto_cascade_break_beta, s.auto_cascade_break_beta,
            "auto_cascade_break_beta"
        );
        assert_eq!(
            p.mc64_cache_enabled, s.mc64_cache_enabled,
            "mc64_cache_enabled"
        );

        // And the two things a probe must NOT inherit.
        assert!(
            p.race_arms.is_empty(),
            "a probe that inherited race_arms would recurse"
        );
        assert!(!p.profiling_enabled, "a probe must not collect profiles");
        // A probe factors once per pattern, so re-analysis could never
        // fire in it; it keeps the default rather than paying for state.
        assert_eq!(p.reanalysis, ReanalysisPolicy::Never);
    }

    /// Issue #153: a warm, pattern-reused `factor()` recycles the previous
    /// factor's per-front output buffers; a cold one has nothing to
    /// recycle. Byte-exactness of the recycled path is covered by
    /// `tests/factor_output_recycling.rs`.
    #[test]
    fn warm_refactor_recycles_output_buffers_issue_153() {
        let m = match crate::io::mtx::read_mtx(std::path::Path::new(
            "tests/data/parity/hahn1/HAHN1_0004.mtx",
        ))
        .and_then(|x| x.to_csc())
        {
            Ok(m) => m,
            Err(e) => panic!("fixture: {e:?}"),
        };
        for parallel in [false, true] {
            let mut s = Solver::new().with_parallel(parallel);
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            assert_eq!(
                s.workspace.recycle_hits, 0,
                "cold factor has nothing to recycle"
            );
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            let n_snodes = s.factors().map(|f| f.node_factors.len()).unwrap_or(0);
            assert!(n_snodes > 1);
            assert_eq!(
                s.workspace.recycle_hits, n_snodes,
                "parallel={parallel}: every supernode should get recycled buffers"
            );
            // A pattern change must not recycle across analyses.
            s.invalidate_factors();
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            assert_eq!(
                s.workspace.recycle_hits, 0,
                "nothing stored, nothing recycled"
            );
        }
    }

    /// Issue #237: the chunked non-finite scan reports the same (first)
    /// index as the plain early-exit loop. Oracle: hand-placed positions,
    /// including both sides of the 1024-entry chunk boundary, and finite
    /// edge values (largest finite, smallest subnormal, -0.0) that must
    /// not trip it.
    #[test]
    fn first_non_finite_matches_hand_placed_index_issue_237() {
        let len = 5000usize;
        let base: Vec<f64> = (0..len)
            .map(|k| match k % 4 {
                0 => f64::MAX,
                1 => -f64::MIN_POSITIVE / 4.0, // subnormal
                2 => -0.0,
                _ => (k as f64).cos(),
            })
            .collect();
        assert_eq!(first_non_finite(&base), None);
        assert_eq!(first_non_finite(&[]), None);
        for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for &(pos, second) in &[
                (0usize, None),
                (1023, Some(1024usize)),
                (1024, Some(4999)),
                (2047, Some(2048)),
                (4999, None),
            ] {
                let mut v = base.clone();
                v[pos] = bad;
                if let Some(q) = second {
                    v[q] = f64::NAN;
                }
                assert_eq!(first_non_finite(&v), Some(pos), "{bad} at {pos}");
            }
        }
    }

    /// Issue #237: a warm call skips re-hashing the pattern only when the
    /// stored pattern matches exactly; a same-`(n, nnz)` pattern change
    /// after warm calls still re-runs the symbolic analysis, and the
    /// result matches a fresh Solver (hand oracle: inertia (2, 1, 0)).
    #[test]
    fn warm_calls_reuse_and_pattern_change_rebuilds_issue_237() {
        // A: diagonal SPD 3x3 with one off-diagonal (1,0).
        let a = CscMatrix::from_triplets(3, &[0, 1, 1, 2], &[0, 0, 1, 2], &[4.0, 1.0, 4.0, 4.0])
            .expect("valid CSC");
        // B: same (n, nnz), off-diagonal moved to (2,0), (2,2) negative.
        let b = CscMatrix::from_triplets(3, &[0, 2, 1, 2], &[0, 0, 1, 2], &[4.0, 1.0, 4.0, -4.0])
            .expect("valid CSC");
        let mut s = Solver::new();
        for _ in 0..3 {
            assert!(matches!(s.factor(&a, None), FactorStatus::Success));
        }
        assert_eq!(s.symbolic_call_count(), 1, "warm calls must reuse");
        assert_eq!(
            s.last_pattern_fingerprint,
            Some(PatternFingerprint::of(&a)),
            "stored fingerprint stays the pattern's hash"
        );
        assert!(matches!(s.factor(&b, None), FactorStatus::Success));
        assert_eq!(s.symbolic_call_count(), 2, "pattern change must re-analyse");
        assert_eq!(s.last_pattern_fingerprint, Some(PatternFingerprint::of(&b)));
        assert_eq!(*s.inertia().expect("B inertia"), Inertia::new(2, 1, 0));
    }

    /// Issue #249: a budget between the sequential and parallel
    /// predictions makes a parallel `Solver` run the sequential driver for
    /// that factorization instead of refusing; a generous budget keeps the
    /// parallel driver; the factors are the same either way.
    #[test]
    fn max_factor_bytes_between_the_predictions_runs_sequential_issue_249() {
        let k = 60;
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
        let m = CscMatrix::from_triplets(n, &r, &c, &v).expect("grid");
        let mut probe = Solver::new()
            .with_ordering(OrderingMethod::MetisND)
            .with_parallel(true);
        assert!(matches!(probe.factor(&m, None), FactorStatus::Success));
        assert!(!probe.ran_sequential_for_budget(), "no budget, no fallback");
        let e = probe.work_estimate().expect("estimate");
        assert!(
            e.parallel_frontier_bytes.is_some(),
            "grid tree must be wide"
        );
        let threads = Solver::pool_num_threads();
        let par = e.peak_bytes_parallel(threads);
        assert!(
            par > e.peak_bytes,
            "parallel {par} vs sequential {}",
            e.peak_bytes
        );
        let between = e.peak_bytes + (par - e.peak_bytes) / 2;
        let x_ref = probe.solve(&vec![1.0; n]).expect("solve");

        let mut s = Solver::new()
            .with_ordering(OrderingMethod::MetisND)
            .with_parallel(true)
            .with_max_factor_bytes(Some(between));
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
        assert!(
            s.ran_sequential_for_budget(),
            "budget below the parallel bound"
        );
        let x = s.solve(&vec![1.0; n]).expect("solve");
        assert_eq!(x, x_ref, "the drivers are bit-exact");

        let mut roomy = Solver::new()
            .with_ordering(OrderingMethod::MetisND)
            .with_parallel(true)
            .with_max_factor_bytes(Some(par));
        assert!(matches!(roomy.factor(&m, None), FactorStatus::Success));
        assert!(
            !roomy.ran_sequential_for_budget(),
            "budget admits the parallel bound"
        );

        let mut tight = Solver::new()
            .with_ordering(OrderingMethod::MetisND)
            .with_parallel(true)
            .with_max_factor_bytes(Some(e.peak_bytes - 1));
        assert!(matches!(
            tight.factor(&m, None),
            FactorStatus::FatalError(FeralError::MemoryBudgetExceeded { stage: "peak", .. })
        ));
    }

    /// Issue #246 step 3: a `Solver` with a factor-memory budget refuses
    /// cleanly through `FactorStatus::FatalError`, without panicking, and
    /// an unbudgeted `Solver` on the same matrix still factors.
    #[test]
    fn max_factor_bytes_refuses_through_factor_status() {
        let m = tridiag(10, 4.0, -1.0);
        let mut s = Solver::new().with_max_factor_bytes(Some(1));
        match s.factor(&m, None) {
            FactorStatus::FatalError(FeralError::MemoryBudgetExceeded {
                budget_bytes,
                stage,
                ..
            }) => {
                assert_eq!(budget_bytes, 1);
                assert_eq!(stage, "factor");
            }
            other => panic!("expected MemoryBudgetExceeded, got {other:?}"),
        }
        assert!(
            s.symbolic().is_none(),
            "a refused analysis must not be cached"
        );
        let mut ok = Solver::new().with_max_factor_bytes(None);
        assert!(matches!(ok.factor(&m, None), FactorStatus::Success));
    }

    /// Issue #257 (PR #258 review): the re-analysis's own fresh symbolic
    /// analysis runs with the solver's interrupt. If that is cut short, a
    /// cost event with no stored candidate must not decline and latch. The
    /// twin with an unexpired interrupt is the control: the same event does
    /// decline (`Identical`) and arms `cost_latched`, so the test would see
    /// the latch if the interrupt were dropped.
    #[test]
    fn interrupted_fresh_reanalysis_does_not_latch() {
        use crate::numeric::reanalysis::OnStaleParams;
        use crate::Interrupt;
        use std::time::{Duration, Instant};
        let m = tridiag(60, 4.0, -1.0);
        let run = |interrupt: Interrupt| {
            // trigger_ratio 0: the cost event fires on any factor.
            let mut s = Solver::new().with_reanalysis(ReanalysisPolicy::OnStale(OnStaleParams {
                trigger_ratio: 0.0,
                ..OnStaleParams::default()
            }));
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            assert!(s.reanalysis_state.stored.is_empty());
            s.reanalysis_state.factor_index = 2; // past the first-factor guard
            s.reanalysis_state.last_report = None;
            s.snode_params.interrupt = Some(interrupt);
            let params = s.numeric_params.clone();
            s.reanalysis_events(&m, &params, None, false);
            s
        };

        let control = run(Interrupt::after(Duration::from_secs(3600)));
        assert!(
            control.reanalysis_state.cost_latched,
            "the control's cost event must decline and latch, or this test \
             proves nothing"
        );

        let s = run(Interrupt::at(Instant::now() - Duration::from_secs(1)));
        assert!(
            !s.reanalysis_state.cost_latched,
            "an interrupt must not latch"
        );
        assert!(s.reanalysis_state.last_report.is_none(), "nothing judged");
        assert!(
            s.last_factors.is_some(),
            "the incumbent factor stays stored"
        );
    }

    /// Issue #257: a re-analysis trial (#227) that sees the interrupt
    /// measures nothing. Its trial is refunded, no verdict is recorded (so
    /// `cost_latched` cannot arm) and the incumbent factor stays stored. A
    /// twin solver with an unexpired interrupt is the control: there the
    /// same call does spend a trial, so the refund is observable.
    #[test]
    fn interrupted_reanalysis_trial_is_refunded_and_judges_nothing() {
        use crate::Interrupt;
        use std::time::{Duration, Instant};
        let m = tridiag(60, 4.0, -1.0);
        let run = |interrupt: Interrupt| {
            let mut s = Solver::new().with_reanalysis(ReanalysisPolicy::Always);
            assert!(matches!(s.factor(&m, None), FactorStatus::Success));
            // Seed one stored analysis and raise the escalation event,
            // which trials every stored analysis. (A pattern-only fresh
            // analysis next to a pattern-only incumbent is "identical" and
            // never trialled, so the fresh path cannot drive this.)
            let sym = crate::symbolic::symbolic_factorize_with_method(
                &m,
                &s.snode_params,
                s.ordering.clone(),
            )
            .expect("analysis");
            let predicted = crate::symbolic::predicted_front_flops(&sym);
            s.reanalysis_state.stored.push(StoredAnalysis {
                sym,
                origin: AnalysisOrigin::Escalation { k: 1 },
                predicted,
            });
            let before = s.reanalysis_state.trials_used;
            s.reanalysis_state.last_report = None;
            let mut params = s.numeric_params.clone();
            params.bk.interrupt = Some(interrupt);
            s.reanalysis_events(&m, &params, None, true);
            (s, before)
        };

        let (control, before) = run(Interrupt::after(Duration::from_secs(3600)));
        assert_eq!(
            control.reanalysis_state.trials_used,
            before + 1,
            "the control must actually run a trial, or this test proves nothing"
        );
        assert!(control.reanalysis_state.last_report.is_some());

        let (s, before) = run(Interrupt::at(Instant::now() - Duration::from_secs(1)));
        assert_eq!(s.reanalysis_state.trials_used, before, "trial refunded");
        assert!(s.reanalysis_state.last_report.is_none(), "nothing judged");
        assert!(!s.reanalysis_state.cost_latched);
        assert!(
            s.last_factors.is_some(),
            "the incumbent factor stays stored"
        );
    }

    /// Issue #246 / PR #247 review: an interrupted analysis surfaces as
    /// `FatalError(Interrupted)`, is not cached, and clearing the interrupt
    /// lets the same `Solver` factor.
    #[test]
    fn interrupt_refuses_through_factor_status_and_recovers() {
        use crate::Interrupt;
        let m = tridiag(10, 4.0, -1.0);
        let expired = Interrupt::at(std::time::Instant::now() - std::time::Duration::from_secs(1));
        let mut s = Solver::new().with_interrupt(Some(expired));
        match s.factor(&m, None) {
            FactorStatus::FatalError(FeralError::Interrupted { .. }) => {}
            other => panic!("expected Interrupted, got {other:?}"),
        }
        assert!(
            s.symbolic().is_none(),
            "an interrupted analysis must not be cached"
        );
        s.set_interrupt(None);
        assert!(matches!(s.factor(&m, None), FactorStatus::Success));
    }
}
