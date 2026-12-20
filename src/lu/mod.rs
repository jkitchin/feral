//! Unsymmetric LU factorization family for simplex basis factorization
//! (issue #81).
//!
//! This is a **separate** factorization family from feral's symmetric LDLᵀ
//! solver. An LU basis is unsymmetric and square, factored as `P B Q = L U`
//! with threshold partial pivoting (row permutation `P`) and, on the sparse
//! path, a fill-reducing column permutation `Q`. There is no inertia.
//!
//! The design target is a revised-simplex basis engine: cheap rank-1
//! column-replacement updates and warm `ftran` (`B⁻¹a`) / `btran` (`B⁻ᵀa`)
//! solves, not just one-shot factor/solve. See `dev/research/unsymmetric-lu.md`
//! and `dev/plans/unsymmetric-lu-epic.md`.

pub mod condition;
pub mod dense_factor;
pub mod dense_matrix;
pub mod dense_solve;
pub mod dense_update;
pub(crate) mod markowitz;
pub(crate) mod markowitz_suhl;
pub(crate) mod row_store;
pub mod scaling;
pub mod sparse_factor;
pub(crate) mod sparse_hyper;
pub mod sparse_matrix;
pub mod sparse_solve;
pub mod sparse_symbolic;
pub(crate) mod sparse_triangular;
pub mod sparse_update;

pub use dense_factor::DenseLu;
pub use dense_matrix::GeneralMatrix;
pub use sparse_factor::SparseLu;
pub use sparse_matrix::SparseColMatrix;
pub use sparse_symbolic::{LuOrderingParams, SparseLuSymbolic};

/// What to do when the LU factorization hits a numerically null pivot column.
///
/// Mirrors [`crate::dense::factor::ZeroPivotAction`] for the symmetric side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LuSingularAction {
    /// Return [`FeralError::SingularBasis`](crate::error::FeralError::SingularBasis).
    Fail,
    /// Replace the pivot with `sign(d) · max(|d|, abs_floor)` and continue.
    PerturbToEps {
        /// Lower bound applied to the perturbed pivot magnitude.
        abs_floor: f64,
    },
}

/// Why a rank-1 [`SparseLu::update`]/[`DenseLu::update`] gave up and returned
/// [`FeralError::NeedsRefactor`](crate::error::FeralError::NeedsRefactor).
///
/// `update()` still returns the payload-free `Err(NeedsRefactor)` (additive,
/// non-breaking); the cause and a magnitude are recorded separately and read
/// back via [`SparseLu::last_refactor`]/[`DenseLu::last_refactor`]. This lets a
/// caller distinguish an **ill-conditioning** failure (`Growth`, `TinyPivot`,
/// `Singular`) — where iterative refine-and-retry is the right response — from a
/// mere **bookkeeping-budget** trip (`UpdateBudget`), where a plain refactor
/// suffices and refine-and-retry is wasted work (discopt#364). See issue #95.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefactorCause {
    /// The element-growth high-water ratio `‖U‖∞ / ‖U₀‖∞` exceeded
    /// [`LuParams::max_growth`]. Magnitude = the growth ratio that tripped.
    Growth,
    /// The update-count budget [`LuParams::max_updates`] was reached before this
    /// update. Magnitude = the update count that hit the cap (`= max_updates`).
    UpdateBudget,
    /// A bump/final diagonal pivot fell at or below `zero_pivot_tol · ‖U₀‖∞`, or
    /// was non-finite. Magnitude = `|pivot|` of the offending diagonal. On the
    /// dense path a linearly dependent replacement also surfaces here (it drives
    /// the final `U` diagonal to ~0); only the sparse path can report `Singular`
    /// distinctly.
    TinyPivot,
    /// The replacement column is linearly dependent on the retained basis: the
    /// sparse spike has no entry at or below its own diagonal in triangular-rank
    /// order, so no bump pivot exists. Magnitude = `0.0`. Sparse-only (the dense
    /// path reports this as `TinyPivot`).
    Singular,
}

/// Two-sided scaling strategy for the LU basis (issue #81 robustness layer).
///
/// Mirrors the spirit of [`crate::scaling::ScalingStrategy`] but keeps the row
/// and column scalings separate (the basis is unsymmetric).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LuScaling {
    /// No scaling.
    None,
    /// Two-sided Knight–Ruiz ∞-norm equilibration.
    InfNorm,
    /// Unsymmetric MC64 (max-weight bipartite matching) scaling + row
    /// permutation, with a partial-matching fall back to `InfNorm`.
    Mc64,
    /// MC64 first, then ∞-norm equilibration of the matched matrix.
    Mc64ThenInfNorm,
}

/// Which pivot rule [`SparseLu::factor`](super::SparseLu::factor) uses.
///
/// The two rules differ in *when* the column order is chosen, which is why
/// they are a parameter rather than two unrelated entry points:
///
/// - [`GilbertPeierls`](LuPivoting::GilbertPeierls) fixes the column order up
///   front from the caller's [`SparseLuSymbolic`](super::SparseLuSymbolic) and
///   then pivots for stability within it. This is the same algorithm class as
///   SuperLU/COLAMD.
/// - [`Markowitz`](LuPivoting::Markowitz) chooses each pivot `(i, j)` during
///   the factorization to minimise `(r_i - 1) * (c_j - 1)` subject to
///   `|a_ij| >= markowitz_threshold * max_k |a_kj|`, so the ordering responds
///   to the fill the factorization actually creates.
///
/// - [`MarkowitzSuhl`](LuPivoting::MarkowitzSuhl) is the same threshold
///   rule and cost, organised as Suhl and Suhl (1990) do for LP bases: a
///   count-only peel of the triangular part, then a kernel searched through
///   count lists. Faster on near-triangular bases, with a different pivot
///   order from `Markowitz`.
///
/// **`Markowitz` ignores the `symbolic` argument**, because it does not use a
/// precomputed column order. Code that compares orderings must therefore pin
/// `GilbertPeierls` explicitly, and [`SparseLu::used_markowitz`] reports which
/// rule actually ran so a measurement can assert on it rather than infer it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LuPivoting {
    /// Caller-supplied column order (AMD/METIS/AMF/...) + partial pivoting.
    GilbertPeierls,
    /// Threshold-Markowitz: the column order is chosen during factorization.
    ///
    /// Its pivot order is held bit-identical to 0.22 (pounce's active-set QP
    /// uses this factorization as a rank-reveal probe), which is what keeps
    /// its search on a lazy heap.
    Markowitz,
    /// Threshold-Markowitz in the Suhl-Suhl layout (issue #232): column and
    /// row singletons peeled by counts on the input, then the remaining
    /// kernel factored with the rows and columns in linked lists by count.
    ///
    /// Same threshold test (`markowitz_threshold`), cost
    /// `(r_i - 1)(c_j - 1)`, search budget (`markowitz_max_search`, here
    /// counting rows and columns), zero tolerance and singular handling as
    /// [`LuPivoting::Markowitz`], and the same `SparseLu` output. The search
    /// order and tie-breaks differ, so the pivot order and fill differ.
    /// **Its pivot order carries no compatibility promise**: it may change
    /// between releases. Use it where refactorization speed matters (simplex
    /// bases); keep `Markowitz` where the pivot sequence itself is relied on.
    MarkowitzSuhl,
}

impl LuPivoting {
    /// Whether this rule chooses its pivots during the factorization
    /// (either Markowitz rule), and so ignores a `SparseLuSymbolic` order.
    pub fn is_markowitz(self) -> bool {
        matches!(self, LuPivoting::Markowitz | LuPivoting::MarkowitzSuhl)
    }
}

/// Tuning parameters for the LU factorization and its updates.
///
/// Mirrors the shape of [`crate::dense::factor::BunchKaufmanParams`].
#[derive(Debug, Clone)]
pub struct LuParams {
    /// Threshold partial-pivoting parameter `u ∈ (0, 1]`. `1.0` is strict
    /// partial pivoting (max stability); smaller values permit a sparser /
    /// closer-to-diagonal pivot when it is within `u·max` of the column max.
    ///
    /// Governs the **initial factorization** (both the dense and sparse paths
    /// honor it: the sparse path prefers the within-threshold diagonal row,
    /// matching CSparse `cs_lu`). The Forrest–Tomlin bump elimination in
    /// `update()` does not consult it: the default FT sweep keeps the retained
    /// pivot order (there is no pivot choice to threshold), and the opt-in
    /// pivot-searching variant ([`LuParams::update_pivot_search`]) uses
    /// strict-larger interchanges (`u = 1`) for maximum stability.
    pub pivot_threshold: f64,
    /// A pivot column with all candidates `≤ zero_pivot_tol` is singular.
    pub zero_pivot_tol: f64,
    /// Action on a singular pivot column.
    pub on_singular: LuSingularAction,
    /// `update()` returns `NeedsRefactor` when the growth monitor exceeds this.
    pub max_growth: f64,
    /// Hard cap on `updates_since_refactor` before `update()` returns
    /// `NeedsRefactor`.
    pub max_updates: usize,
    /// Bases with `m` at or below this use the dense path unconditionally.
    pub dense_threshold: usize,
    /// Pivot rule for [`SparseLu::factor`](super::SparseLu::factor).
    ///
    /// Defaults to [`LuPivoting::Markowitz`] (issue #171). On the 16-basis LP
    /// corpus that default gives `factor_nnz()/nnz(B)` geomean 1.06x against
    /// 2.77x for `GilbertPeierls` on AMD, and is faster on 15 of the 16.
    /// Set `GilbertPeierls` to factor in a caller-chosen column order.
    pub pivoting: LuPivoting,
    /// Maximum dimension of a post-triangularization **bump** that
    /// [`SparseLu::factor`](super::SparseLu::factor) routes through the dense
    /// kernel instead of the sparse scatter kernel. `0` (the default) disables
    /// the route entirely.
    ///
    /// After a Suhl–Suhl peel the residual bump is small but its *factor* is
    /// dense — 42% on a measured QPLIB simplex basis whose bump was 566x566 at
    /// 2.2% **input** density — which is the worst case for a scalar sparse
    /// scatter kernel and the best case for a blocked dense one (6.05 ms vs
    /// 27.3 ms on that block). [`Self::dense_threshold`] cannot express this:
    /// it keys on input density and on the dimension of the *whole* basis.
    ///
    /// Cost of being wrong is bounded by memory: the route packs a `b*b`
    /// `f64` buffer, so `b = 1024` is 8 MB and `b = 4096` is 134 MB. Set this
    /// to the largest bump worth that allocation, or `0` to stay sparse.
    ///
    /// **Requires [`SparseLuSymbolic::analyze_triangularized`].** Only a
    /// symbolic that actually peeled
    /// ([`triangularized`](super::SparseLuSymbolic::triangularized)) can take
    /// this route. [`SparseLuSymbolic::analyze`] (the default),
    /// [`SparseLuSymbolic::natural`], [`SparseLuSymbolic::with_order`] and
    /// [`SparseLuSymbolic::analyze_amd_only`] report the whole basis as bump
    /// because they never looked for structure, so setting this cap alongside
    /// any of them is a no-op however large it is.
    ///
    /// **And since 0.16.0 it requires [`Self::pivoting`] pinned to
    /// [`LuPivoting::GilbertPeierls`].** The default
    /// [`LuPivoting::Markowitz`] chooses its own column order and never reads
    /// the symbolic, so there is no peeled bump for this route to pack — under
    /// the shipped defaults the cap is inert twice over. Reaching it takes all
    /// three: `GilbertPeierls`, `analyze_triangularized`, and a non-zero cap
    /// (issue #171). [`used_dense_bump`](super::SparseLu::used_dense_bump)
    /// reports whether it fired.
    ///
    /// Opting into the peel is worth having on its own — it is 4.2–9.8x on the
    /// symbolic step, which a simplex pays on every refactorization — but it
    /// also changes the rounding trajectory, and that is not free: see
    /// [`SparseLuSymbolic::analyze`] for both halves, including the
    /// ill-conditioned LP where it cost a downstream simplex its dual bound
    /// (issue #163) and the instance where it is a 2.6x slowdown. This cap is
    /// the other 4.28x, on the numeric side, and it needs the peel to fire.
    ///
    /// **Setting this cap does not buy that dual bound back.** Because the route
    /// reorders the bump's arithmetic again, it is tempting to assume it lands
    /// back on a certifying path; it does not. With the cap at `4096` and the
    /// peel on, that LP still returns `Numerical`, in an arm where the route is
    /// instrumented and proven to have fired 26 times (issue #168). There is no
    /// cap-without-peel configuration either — `want_dense_bump` is gated on a
    /// triangularized symbolic — so the speedup and the trajectory change are
    /// one lever, not two.
    ///
    /// When `analyze_triangularized` peels nothing and the bump *is* the whole
    /// basis, this cap does not apply either — such a basis is bounded by
    /// [`Self::dense_threshold`] instead. The case for the dense kernel rests on
    /// the peel having stripped the structure and left an irreducible core; with
    /// nothing stripped, whole-basis dense is `dense_threshold`'s call, and it
    /// weighs density rather than dimension alone.
    ///
    /// [`SparseLuSymbolic::natural`]: super::SparseLuSymbolic::natural
    /// [`SparseLuSymbolic::with_order`]: super::SparseLuSymbolic::with_order
    /// [`SparseLuSymbolic::analyze_amd_only`]: super::SparseLuSymbolic::analyze_amd_only
    /// [`SparseLuSymbolic::analyze`]: super::SparseLuSymbolic::analyze
    /// [`SparseLuSymbolic::analyze_triangularized`]: super::SparseLuSymbolic::analyze_triangularized
    pub dense_bump_max_dim: usize,
    /// Scaling strategy applied before factorization.
    pub scaling: LuScaling,
    /// Maximum iterative-refinement steps in `ftran_refined`/`btran_refined`.
    pub refine_steps: usize,
    /// Stop refinement when `‖r‖/‖a‖ < refine_tol`.
    pub refine_tol: f64,
    /// Run the sparse `update()` bump elimination with Bartels–Golub row
    /// interchanges (strict-larger pivot search) instead of the fixed
    /// Forrest–Tomlin pivot order (issue #112). With it on, every elimination
    /// multiplier is bounded by 1 (the classic BG stability guarantee), which
    /// keeps element growth bounded across long update chains at the cost of
    /// extra fill in the rows the interchanges rewrite. Off (the default),
    /// updates keep the plain FT order — cheapest, and already protected
    /// against the issue #112 cancellation-to-exact-zero by the always-on
    /// compensated accumulation in the sweep. Note a pivot search can only
    /// *prevent* instability from building up; it cannot recover a pivot the
    /// fixed order has already cancelled (any interchange order's working row
    /// is exactly proportional to the fixed order's — see
    /// `dev/research/issue-112-bg-update.md`), which is why this is a
    /// trajectory choice rather than a failure rescue. Sparse path only; the
    /// dense update is unaffected.
    pub update_pivot_search: bool,
    /// Density cap for the reach-limited ("hyper-sparse") triangular solves in
    /// the sparse `ftran`/`btran` (issue #161B, Hall & McKinnon 2005).
    ///
    /// The gather-form halves of the solve (`U w = s` in `ftran`, `Lᵀ v = s` in
    /// `btran`) read every row of `U` / every column of `L` on every call, so
    /// their cost tracks `nnz(factor)` rather than the number of nonzeros the
    /// solution actually has. With this set, a solve first computes the reach
    /// of the right-hand side's pattern in the factor's DAG and sweeps only
    /// those positions — the work a simplex `ftran`/`btran` against a
    /// near-unit-vector rhs actually needs.
    ///
    /// The value is the fraction of `m` at or below which the reach-limited
    /// route is taken; a reach larger than `hyper_sparse_max_density · m`
    /// aborts back to the dense sweep, so a *sparse rhs whose solution fills
    /// in* pays up to this fraction of a wasted sweep on top of the dense one.
    /// That bounded downside is the price of routing on solution density, which
    /// cannot be known without computing part of the reach.
    ///
    /// # Why the default is 0.10 and not higher
    ///
    /// **The reach DFS costs about what the sweep it replaces costs.** Walking
    /// the graph to find the reach traverses the same factor entries the numeric
    /// sweep then traverses again, so the route pays roughly twice to avoid
    /// paying once. That is a fine trade when the reach is small and a losing
    /// one when it is a sizeable fraction of `m`.
    ///
    /// Measured on QPLIB_1157 (`tests/data/lu_bases/`): at a cap of 0.25 the
    /// `btran` reach walks **68,925 graph edges per sweep against
    /// `nnz(L) = 75,084`** — 92% of what the dense `Lᵀ` sweep traverses — and
    /// the numeric sweep then walks the reached columns on top of that. At 0.10
    /// the same figure is 5%. (The `O(r log r)` sort is *not* the cost: sorting
    /// even 2000 positions is ~18 us against a ~105 us per-solve regression.)
    ///
    /// Measured on the real QPLIB_1157 simplex basis (`m = 3937`, 7.46 nnz/col,
    /// fill 6.76x), sweeping only this cap:
    ///
    /// | cap | `ftran` | `btran` | route fired |
    /// |---|---|---|---|
    /// | 0.05 | 10.59x | 0.98x | 1195 |
    /// | **0.10** | **10.81x** | **0.97x** | **1195** |
    /// | 0.25 | 11.01x | **0.69x** | 2370 |
    /// | 1.00 | 10.75x | **0.69x** | 2560 |
    ///
    /// `ftran` is flat across the whole range; `btran` falls off a cliff
    /// between 0.10 and 0.25, and the fired count nearly doubles over the same
    /// step. That basis's `btran` reaches sit between 10% and 25% of `m`, so a
    /// cap of 0.25 admits exactly the population the sort loses on — a 1.45x
    /// regression bought for no `ftran` gain.
    ///
    /// 0.10 is therefore the largest cap measured that still excludes that
    /// band. Raising it needs evidence from a basis whose solutions actually
    /// live there and *win*, not a synthetic fixture: this effect is invisible
    /// unless the solution-density profile straddles the cap, which is why the
    /// in-tree generator could not show it and the shipped default was wrong
    /// until real bases were measured.
    ///
    /// `0.0` disables the route entirely — every solve takes the dense sweep,
    /// exactly as before issue #161, and the `L` row index and reach workspace
    /// are not even allocated. Valid range `[0, 1]`.
    pub hyper_sparse_max_density: f64,

    /// Density cap for the **sparse-in / sparse-out** entry points
    /// [`SparseLu::ftran_sparse`] / [`SparseLu::btran_sparse`] (issue #164).
    ///
    /// Those solves are reach-based by construction, which is a win only while
    /// the solution stays sparse: a reach that covers most of the basis still
    /// has to be built by a depth-first walk and sorted into topological order,
    /// where the dense sweep just walks the factor as stored. Once the pattern
    /// grows past `sparse_rhs_max_density · m` the walk is abandoned and the
    /// sweep runs over the whole basis in natural order — the same work the
    /// dense entry points would have done, with the sparse signature preserved.
    ///
    /// This is a **separate knob from [`Self::hyper_sparse_max_density`]** even
    /// though both default to `0.10`, because they answer different questions.
    /// That one asks whether a caller holding a dense vector should pay for a
    /// reach at all; this one asks whether a caller who has already committed to
    /// the sparse signature should keep using it for an answer that turned out
    /// dense. A caller can want the reach route off and this on, or the reverse.
    ///
    /// The default comes from 14 QPLIB relaxations driven by a dual simplex,
    /// comparing the sparse entry points against the dense ones by the mean
    /// density of the solution: under 10% dense the sparse API is **1.167x**
    /// (n = 10), at or above 10% it is **0.837x** (n = 4, worst 0.711x), with
    /// log-log `r(density, speedup) = -0.944`. Every instance that regressed sat
    /// above this cap. It is deliberately the same 0.10 that the dense route
    /// uses, from the same measurement.
    ///
    /// The fallback exists because the caller that needs it *cannot supply it*:
    /// a dual simplex does not know the density of `B⁻¹A_q` until the solve that
    /// produces it has run, so "route on what you know about your right-hand
    /// sides" is not advice it can take.
    ///
    /// `1.0` disables the fallback — the solves stay strictly work-proportional
    /// no matter how dense the answer, which is the behaviour issue #161B
    /// shipped. `0.0` forces the dense sweep on every nonempty right-hand side.
    /// Valid range `[0, 1]`.
    pub sparse_rhs_max_density: f64,

    /// Relative pivot threshold for the threshold-Markowitz path
    /// ([`SparseLu::factor_markowitz`], issue #167). A pivot is admissible when
    /// `|a_ij| >= markowitz_threshold * max_k |a_kj|`, which bounds `max|L|` by
    /// its reciprocal. It does **not** affect [`SparseLu::factor`], which pivots
    /// with [`LuParams::pivot_threshold`] inside a static column order.
    ///
    /// Default `0.1`, the value the fill measurement was taken at. Loosening it
    /// to `0.01` bought 0.4% of fill for 353x element growth on QPLIB_1157 and is
    /// not worth taking; `1.0` degenerates to partial pivoting within the chosen
    /// column and gives most of the fill back.
    pub markowitz_threshold: f64,

    /// Suhl search cutoff: stop examining candidate columns once this many have
    /// been examined *and* an admissible pivot is in hand.
    ///
    /// Markowitz's cost is the search, not the arithmetic — an exhaustive scan of
    /// the active submatrix at every step is quadratic. Columns are examined in
    /// increasing count order and the scan also stops on the valid lower bound
    /// `(c-1)(min_i r_i - 1) > best`, so this cutoff only binds when many columns
    /// tie. Default `8`.
    pub markowitz_max_search: usize,
}

impl LuParams {
    /// Reject parameters outside their documented ranges before any
    /// factorization consumes them. `pivot_threshold` must lie in `(0, 1]` (its
    /// documented `u` range): `0` would disable pivoting (always prefer the
    /// diagonal), `> 1` is meaningless, and `NaN` poisons every threshold
    /// comparison. `zero_pivot_tol` is a relative floor and must be finite and
    /// in `[0, 1)`: negative is nonsensical and `≥ 1` would declare every
    /// pivot singular. `max_growth` must be `> 1.0` (finite or `+∞`; `NaN` or
    /// `≤ 1.0` rejected) and `refine_tol` finite and `> 0` — both otherwise
    /// silently disable a guard (issue #122C). Validating here keeps the dense
    /// and sparse factor paths from drifting on the same bad input.
    pub(crate) fn validate(&self) -> Result<(), crate::error::FeralError> {
        use crate::error::FeralError;
        if !(self.pivot_threshold > 0.0 && self.pivot_threshold <= 1.0) {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::pivot_threshold must be in (0, 1], got {}",
                self.pivot_threshold
            )));
        }
        // Same interval as `pivot_threshold`, and for the same reason: the
        // reciprocal is the `max|L|` bound, so `0` gives no bound at all and a
        // value above `1` can reject every entry in a column and report a healthy
        // basis singular.
        if !(self.markowitz_threshold > 0.0 && self.markowitz_threshold <= 1.0) {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::markowitz_threshold must be in (0, 1], got {}",
                self.markowitz_threshold
            )));
        }
        // A zero cutoff would stop the search before it examined anything, so the
        // path would report every basis singular.
        if self.markowitz_max_search == 0 {
            return Err(FeralError::InvalidInput(
                "LuParams::markowitz_max_search must be >= 1".to_string(),
            ));
        }
        if !(self.zero_pivot_tol >= 0.0 && self.zero_pivot_tol < 1.0) {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::zero_pivot_tol must be in [0, 1), got {}",
                self.zero_pivot_tol
            )));
        }
        // `max_growth` gates the update refactor trigger (`growth > max_growth`).
        // A `NaN` makes that comparison always false, silently disabling the
        // growth guard in the update paths (which — unlike `should_refactor_growth`
        // — do not defend with `is_finite`); `≤ 1.0` rejects every update since
        // the monitored growth is ≥ 1. `+∞` is the documented "never trigger on
        // growth" opt-out and passes (`+∞ > 1.0`); `NaN` does not (`NaN > 1.0`
        // is false). Issue #122C.
        if self.max_growth.is_nan() || self.max_growth <= 1.0 {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::max_growth must be > 1.0 (finite or +inf), got {}",
                self.max_growth
            )));
        }
        // `refine_tol` is the relative-residual stop for iterative refinement.
        // `NaN` breaks the `‖r‖/‖a‖ < refine_tol` convergence check (always
        // false → refinement runs to `refine_steps` doing no useful work or
        // spinning); `≤ 0` can never be met; `+∞` would accept any residual.
        // Require finite and strictly positive. Issue #122C.
        if !self.refine_tol.is_finite() || self.refine_tol <= 0.0 {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::refine_tol must be finite and > 0, got {}",
                self.refine_tol
            )));
        }
        // `hyper_sparse_max_density` scales to a node budget `d·m`. A negative
        // or `NaN` value makes that budget meaningless (`NaN as usize` is 0 in
        // Rust, which would silently disable the route rather than error);
        // above 1.0 the cap exceeds `m` and can never abort, which defeats the
        // fallback the route relies on. `0.0` is the documented off switch.
        if !(self.hyper_sparse_max_density >= 0.0 && self.hyper_sparse_max_density <= 1.0) {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::hyper_sparse_max_density must be in [0, 1], got {}",
                self.hyper_sparse_max_density
            )));
        }
        // `sparse_rhs_max_density` scales to the same kind of node budget, with
        // the same `NaN as usize == 0` hazard — except here a silent `0` would
        // route *every* sparse solve to the dense sweep, turning the
        // work-proportional entry points into `O(m)` ones without a word.
        // `1.0` (no fallback) and `0.0` (always fall back) are both documented.
        if !(self.sparse_rhs_max_density >= 0.0 && self.sparse_rhs_max_density <= 1.0) {
            return Err(FeralError::InvalidInput(format!(
                "LuParams::sparse_rhs_max_density must be in [0, 1], got {}",
                self.sparse_rhs_max_density
            )));
        }
        Ok(())
    }
}

impl Default for LuParams {
    fn default() -> Self {
        LuParams {
            pivot_threshold: 1.0,
            zero_pivot_tol: 1e-13,
            on_singular: LuSingularAction::Fail,
            max_growth: 1e8,
            max_updates: 64,
            dense_threshold: 128,
            pivoting: LuPivoting::Markowitz,
            dense_bump_max_dim: 0,
            scaling: LuScaling::None,
            refine_steps: 0,
            refine_tol: 1e-12,
            update_pivot_search: false,
            hyper_sparse_max_density: 0.10,
            sparse_rhs_max_density: 0.10,
            markowitz_threshold: 0.1,
            markowitz_max_search: 8,
        }
    }
}

/// Auto dense/sparse routing for an `m`×`m` basis with `nnz` stored entries.
///
/// Mirrors `crate::numeric::factorize::should_use_dense_fast_path`: tiny bases
/// always go dense; small dense-enough bases (density ≥ 1/4) go dense; the rest
/// go sparse. `dense_threshold` is the upper `m` bound for the density test.
pub fn should_use_dense_lu(m: usize, nnz: usize, params: &LuParams) -> bool {
    const M_TINY: usize = 16;
    if m == 0 {
        return false;
    }
    if m <= M_TINY {
        return true;
    }
    if m > params.dense_threshold {
        return false;
    }
    // Density gate: dense when at least a quarter of the cells are nonzero.
    // Saturating arithmetic so a caller-set large `dense_threshold` (which bounds
    // `m` above) can't overflow `usize` on `m*m` or `nnz*4`.
    let cells = m.saturating_mul(m);
    nnz.saturating_mul(4) >= cells
}

/// Issue #262: refuse a non-finite right-hand side for an LU solve.
pub(crate) fn check_lu_rhs_finite(rhs: &[f64]) -> Result<(), crate::error::FeralError> {
    match crate::numeric::solver::first_non_finite(rhs) {
        Some(i) => Err(crate::error::FeralError::InvalidInput(format!(
            "LU right-hand side entry {i} is non-finite ({})",
            rhs[i]
        ))),
        None => Ok(()),
    }
}

/// Issue #262: refuse an LU solve result with a non-finite entry. The
/// factor and the right-hand side are finite, so the substitution
/// overflowed. The output buffer holds the partial result.
pub(crate) fn check_lu_solution_finite(x: &[f64]) -> Result<(), crate::error::FeralError> {
    match crate::numeric::solver::first_non_finite(x) {
        Some(i) => Err(crate::error::FeralError::NumericalOverflow(format!(
            "LU solve produced a non-finite value at entry {i} ({}) from a finite factor \
             and right-hand side; the solution, or an intermediate, exceeds the double range",
            x[i]
        ))),
        None => Ok(()),
    }
}

/// Issue #262: refuse an LU factor with a non-finite entry. The basis was
/// checked finite on entry, so the elimination overflowed; the error names
/// that instead of a later `SingularBasis` from the solve.
pub(crate) fn check_lu_factor_finite(
    values: impl IntoIterator<Item = f64>,
) -> Result<(), crate::error::FeralError> {
    for v in values {
        if !v.is_finite() {
            return Err(crate::error::FeralError::NumericalOverflow(format!(
                "LU factorization produced a non-finite value ({v}) from a finite basis; \
                 the elimination overflowed (LuScaling::InfNorm keeps it in range)"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_tiny_is_dense() {
        let p = LuParams::default();
        assert!(should_use_dense_lu(8, 0, &p));
        assert!(should_use_dense_lu(16, 0, &p));
    }

    #[test]
    fn router_large_is_sparse() {
        let p = LuParams::default();
        assert!(!should_use_dense_lu(1000, 1000 * 1000, &p));
    }

    #[test]
    fn router_density_gate() {
        let p = LuParams::default();
        // 64x64 = 4096 cells; dense iff nnz >= 1024.
        assert!(!should_use_dense_lu(64, 1023, &p));
        assert!(should_use_dense_lu(64, 1024, &p));
    }

    /// Issue #122C: `validate()` must reject `max_growth` and `refine_tol`
    /// values that silently disable a guard, and accept the documented
    /// boundary/opt-out values. The default is valid.
    #[test]
    fn validate_max_growth_and_refine_tol() {
        use crate::error::FeralError;
        assert!(LuParams::default().validate().is_ok());

        let bad_growth = |g: f64| LuParams {
            max_growth: g,
            ..LuParams::default()
        };
        // NaN disables `growth > max_growth` silently → reject.
        assert!(matches!(
            bad_growth(f64::NAN).validate(),
            Err(FeralError::InvalidInput(_))
        ));
        // ≤ 1.0 rejects every update (growth ≥ 1) → reject.
        assert!(matches!(
            bad_growth(1.0).validate(),
            Err(FeralError::InvalidInput(_))
        ));
        assert!(matches!(
            bad_growth(0.5).validate(),
            Err(FeralError::InvalidInput(_))
        ));
        // Just past 1.0 and the +∞ opt-out are both documented-valid.
        assert!(bad_growth(1.0 + 1e-12).validate().is_ok());
        assert!(bad_growth(f64::INFINITY).validate().is_ok());

        let bad_tol = |t: f64| LuParams {
            refine_tol: t,
            ..LuParams::default()
        };
        // NaN / ≤ 0 / +∞ all break the convergence check → reject.
        for t in [f64::NAN, 0.0, -1e-12, f64::INFINITY] {
            assert!(
                matches!(bad_tol(t).validate(), Err(FeralError::InvalidInput(_))),
                "refine_tol {t} must be rejected"
            );
        }
        // A small positive finite tol is valid.
        assert!(bad_tol(1e-14).validate().is_ok());
    }
}
