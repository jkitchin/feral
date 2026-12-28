pub mod column_counts;
pub mod ldlt_compress;
pub mod profiler;
pub mod small_leaf;
pub mod supernode;

use crate::error::FeralError;
use crate::numeric::memory_model;
use crate::ordering::amd::permute_pattern;
use crate::ordering::elimination_tree::EliminationTree;
use crate::ordering::postorder::{biased_postorder, postorder};
use crate::sparse::csc::{CscMatrix, CscPattern};

pub use column_counts::{column_counts, column_counts_gnp, total_factor_nnz};
pub use ldlt_compress::{build_supermap, compress_pattern, expand_permutation, SuperMap};
pub use profiler::{record_stage, StagePct, StageTiming, SymbolicProfileReport, SymbolicProfiler};
pub use small_leaf::{find_small_leaf_groups, SmallLeafGroup, SmallLeafParams};
pub use supernode::{
    find_supernodes, pick_amalgamation_strategy, AmalgamationStrategy, OrderingPreprocess,
    Supernode, SupernodeParams, AUTO_MULTI_CHILD_FRAC_THRESHOLD,
};

/// Which fill-reducing ordering to use in [`symbolic_factorize_with_method`].
///
/// All methods produce a permutation; the downstream postorder
/// composition, etree construction, column counts, supernode detection,
/// and memory planning are identical regardless of method.
/// Note: this enum is `Clone` but **not** `Copy` — the `External` variant
/// carries a `Vec<usize>`. This mirrors [`crate::scaling::ScalingStrategy`],
/// whose `External(Vec<f64>)` variant is likewise `Clone`-only. Callers that
/// previously relied on implicit copies now `.clone()` explicitly.
#[derive(Default, Clone, PartialEq, Eq)]
pub enum OrderingMethod {
    /// Approximate Minimum Degree (`feral-amd` crate: approximate
    /// external degree with aggressive element absorption and
    /// supervariable detection, per Amestoy/Davis/Duff 1996+2004).
    /// Default. Matches SuiteSparse/faer on the oracle fixture suite.
    ///
    /// The simplified exact-external-degree implementation at
    /// `src/ordering/amd.rs` remains on disk as a reference for the
    /// algorithm's skeleton but is no longer reachable from the
    /// symbolic pipeline. See
    /// `dev/journal/2026-04-18-03.org` for the retirement evidence
    /// (34-matrix bakeoff: geomean fill tied on parity, crate
    /// 17-23% better and 18-88× faster on large).
    #[default]
    Amd,
    /// Approximate Minimum Fill (`feral-amf` crate: HAMF4 variant
    /// of Amestoy 1999 — quotient-graph elimination scored by
    /// approximate fill `RMF(i) = (deg(i)·(deg(i)-1+2·degme) -
    /// WF(i)) / (nv(i)+1)` rather than approximate degree).
    /// Same downstream pipeline as `Amd`.
    ///
    /// Default for `n <= 10_000` per `pick_default_method`,
    /// matching MUMPS's `ana_set_ordering.F` rule for SYM=2 small
    /// matrices. Validated against MUMPS HAMF4 on the 183_293-
    /// sidecar corpus by `tests/amf_corpus_oracle.rs`: feral nnz_L
    /// is within 1.10× MUMPS HAMF4 nnz_L on 183_277 matrices, with
    /// CHARDIS1_0000 the lone documented metric-divergence skip.
    Amf,
    /// feral-metis multilevel nested dissection.
    MetisND,
    /// feral-scotch nested dissection.
    ScotchND,
    /// feral-kahip flow-based nested dissection.
    ///
    /// Includes K1 (Ost-Schulz-Strash 2021 Rule 1, conservative
    /// termination) preprocessing inside the KaHIP pipeline. Wired
    /// at `crates/feral-kahip/src/node_nd.rs`.
    ///
    /// **Not selected by `pick_default_method`.** The session 08
    /// 41-matrix bake-off (`dev/research/ordering-kahip-driver-
    /// integration.md`) showed `KahipND` ties `MetisND` on fill
    /// geomean (1.023 vs 1.024 relative to AMD) at 4-6× the per-call
    /// symbolic-time cost (81s vs 68s vs AMD 14s, total).
    /// Reachable explicitly via `symbolic_factorize_with_method`
    /// for callers who want it.
    KahipND,
    /// Adaptive dispatcher: picks a concrete method per-matrix from
    /// cheap pattern features (n and average degree nnz/n).
    ///
    /// Issue #50 plus its F11 follow-up (2026-05-23) collapsed the
    /// per-shape branches to one very-large-and-sparse catch on top
    /// of [`pick_default_method`]:
    ///   - very-large-and-sparse (n > 100_000, full nnz/n < 5) → `Amf`
    ///     (issue #246; `Amd` from #50 until then)
    ///   - everything else delegates to [`pick_default_method`]
    ///     (`n <= 10_000 → Amf`, `n > 10_000 → MetisND`).
    ///
    /// **Opt-in only.** The 154k-matrix IPM bench (2026-04-18) showed
    /// `Auto` regresses sparse factor/MUMPS geomean from 0.44 (AMD)
    /// to 0.58 because the (pre-F11) small-and-sparse branch routed
    /// thousands of n<500 IPM iteration dumps to KaHIP, where K1 +
    /// multilevel setup cost 2-3× per call vs AMD. That branch is
    /// gone — `Auto`'s small-and-sparse path is now AMF via the
    /// default — but the original `Auto` warning is preserved here
    /// since the historical-bench regression evidence remains a
    /// reason to default to `Amd` outside known IPM workloads.
    ///
    /// Use `Auto` only when the workload is known to be dominated by
    /// large or `cresc132`-class matrices where the per-call setup
    /// cost amortizes. The default `symbolic_factorize` keeps `Amd`.
    /// See `dev/tried-and-rejected.md` for the full evidence.
    ///
    /// Applying `Auto` to `Auto` loops once through the dispatcher and
    /// then runs the chosen concrete method.
    Auto,
    /// Race-based dispatcher: runs full symbolic factorization on each
    /// concrete candidate in [`RACE_CANDIDATES`] and returns the one
    /// with the smallest `factor_nnz_estimate`.
    ///
    /// Unlike [`Auto`], which guesses the winner from cheap pattern
    /// features, `AutoRace` measures the actual symbolic outcome. Cost
    /// is ~3× a single symbolic pass, paid
    /// once per problem because symbolic factorization is reused across
    /// numeric refactorizations with the same sparsity pattern.
    ///
    /// Motivated by issue #8: on `pinene_3200_0009` the
    /// [`pick_default_method`] heuristic picks `MetisND` (88 s numeric
    /// factor), but `Amd` factors in 19.5 s on the same matrix — a 4.5×
    /// win that the cheap predicate misses. Racing eliminates the
    /// guess: whichever candidate wins on this matrix is the one we
    /// use, no calibration required.
    ///
    /// Candidates that fail (e.g. external crate returns an error) are
    /// skipped; the race succeeds as long as at least one candidate
    /// produces a valid symbolic factorization. `resolved_method` on
    /// the returned `SymbolicFactorization` records the actual winner.
    AutoRace,
    /// Caller-supplied fill-reducing permutation (issue #107). The vector
    /// is a **0-based, new-to-old permutation of `0..n`** — the same
    /// convention FERAL returns in [`SymbolicFactorization::perm`]:
    /// `perm[k]` is the original column that becomes column `k`. Length
    /// must equal the matrix dimension.
    ///
    /// Use this to inject an ordering that a generic algorithm cannot see —
    /// block-triangular / Schur KKT reuse (Parker, Garcia & Bent,
    /// arXiv:2602.17968) or tearing orderings from equation-oriented
    /// decomposition (Baharev et al., ACM JEA 26, 2021). The supplied
    /// permutation replaces the internal AMD/METIS/etc. pass; the downstream
    /// postorder composition, etree, column counts, and supernode detection
    /// are identical to every other method, so a *valid but poor* ordering
    /// only costs fill/time, never correctness.
    ///
    /// The permutation is validated as a bijection of `0..n` at the top of
    /// [`symbolic_factorize_with_method`]; a wrong length, out-of-range
    /// index, or duplicate returns [`FeralError::InvalidInput`] (never a
    /// panic).
    ///
    /// **Programmatic-only** — the string option `feral_ordering` cannot
    /// express a vector, exactly as with `ScalingStrategy::External`.
    ///
    /// **Forces [`OrderingPreprocess::None`].** The `LdltCompress`
    /// preprocessor reorders an MC64-compressed super-graph of dimension
    /// `ncmp ≤ n`, which cannot consume a full-length user permutation, so
    /// `External` always runs the ordering directly on the full pattern
    /// regardless of the requested (or default `Auto`) preprocess. Scaling
    /// is unaffected — it is computed independently in the numeric phase.
    External(Vec<usize>),
}

impl core::fmt::Debug for OrderingMethod {
    /// Hand-written so the `External` arm prints compactly
    /// (`External { len: N }`) instead of dumping the whole permutation into
    /// diagnostic one-liners such as `NumericFactorization::summary`. The
    /// unit variants match the names `#[derive(Debug)]` would produce.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            OrderingMethod::Amd => f.write_str("Amd"),
            OrderingMethod::Amf => f.write_str("Amf"),
            OrderingMethod::MetisND => f.write_str("MetisND"),
            OrderingMethod::ScotchND => f.write_str("ScotchND"),
            OrderingMethod::KahipND => f.write_str("KahipND"),
            OrderingMethod::Auto => f.write_str("Auto"),
            OrderingMethod::AutoRace => f.write_str("AutoRace"),
            OrderingMethod::External(perm) => {
                write!(f, "External {{ len: {} }}", perm.len())
            }
        }
    }
}

/// Validate that `perm` is a bijection of `0..n` (a valid permutation).
/// Used by [`symbolic_factorize_with_method`] for
/// [`OrderingMethod::External`], by [`run_external_ordering`] on every
/// ordering-crate result (issue #122A), and by `ordering::schur::run_amd`.
/// Returns [`FeralError::InvalidInput`] on any violation — never panics.
pub(crate) fn validate_external_perm(perm: &[usize], n: usize) -> Result<(), FeralError> {
    if perm.len() != n {
        return Err(FeralError::InvalidInput(format!(
            "external ordering has length {} but matrix has n={}",
            perm.len(),
            n
        )));
    }
    let mut seen = vec![false; n];
    for &p in perm {
        if p >= n {
            return Err(FeralError::InvalidInput(format!(
                "external ordering index {} out of range for n={}",
                p, n
            )));
        }
        if seen[p] {
            return Err(FeralError::InvalidInput(format!(
                "external ordering is not a permutation: index {} repeated",
                p
            )));
        }
        seen[p] = true;
    }
    Ok(())
}

/// Resolve an `Auto` ordering to a concrete method from cheap pattern
/// features. Non-`Auto` inputs pass through unchanged.
///
/// The rule set adds shape-bakeoff branches on top of
/// [`pick_default_method`]:
///   - very-large-and-sparse (`n > 100_000`, full avg_deg < 5.0) → `Amf`
///     (issue #246; `Amd` from #50 until then)
///   - arrow/bordered (issue #64): whenever the size rule would pick
///     `MetisND` (`n > 10_000`) but [`is_arrow_bordered`] detects a
///     dense border concentrating the nonzeros, override to `Amf`.
///   - thin-large (issues #67 + #73): whenever the size rule would still
///     pick `MetisND` (after the avg_deg<5 → AMF and arrow → AMF catches),
///     override to `Amf` at every `n`. Corpus A/Bs on real factor+solve
///     wall-time found AMF wins or ties MetisND across the whole population
///     — 36/36 in the `(10_000, 100_000]` band (#67) and every measured
///     `n > 100_000 && avg_deg >= 5` non-arrow family (#73), including the
///     one matrix (nql180) where MetisND has smaller fill but AMF is still
///     2× faster on the real factor+solve.
///
/// Anything else delegates to [`pick_default_method`]. `symbolic_factorize`
/// routes through `Auto`, so the no-arg default and `Auto` resolve to the
/// same concrete method on every matrix (issue #64 unified the two paths;
/// previously the no-arg default skipped the very-large-and-sparse and
/// arrow catches).
///
/// The large-and-sparse branch swap from `ScotchND` to `Amd` is the
/// issue #50 fix (2026-05-23). On `powerflow22` (n=2.8 M,
/// full_avg_deg ≈ 3.7) the prior ScotchND route took 113.8 s
/// symbolic (15.8 M nnz_L); MetisND was 117.4 s (20.5 M nnz_L); AMD
/// was 55 s (10.4 M nnz_L). The ScotchND advantage at very large n
/// was load-bearing against the same BK pivoting cascade that
/// motivated `pick_default_method`'s chain catches; issue #46 (see
/// `pick_default_method`'s doc comment) eliminated that amplifier in
/// May 2026 and removed the justification for routing very-large
/// sparse matrices through nested dissection at all. Numeric
/// inventory: `dev/research/issue-50-numeric-inventory.csv` shows
/// the IPM corpus's [100k, 200k) bucket has AMD/MetisND num_nnz_l
/// ratio 1.00 on both representatives. See
/// `dev/research/issue-50-metisnd-symbolic-cost.md` §F7–F8.
///
/// The small-and-sparse branch (`n < 10_000 && avg_deg < 15 →
/// KahipND`) was deleted by the F11 side finding from issue #50
/// (2026-05-23). The corpus inventory in
/// `dev/research/small-sparse-inventory.csv` (838 IPM-corpus
/// matrices factored under AMD/AMF/MetisND/KahipND) shows AMF
/// dominates this population: AMF wins 169/838 per-matrix
/// (vs KahipND's 16), aggregate AMF fill is 0.87× AMD vs KahipND's
/// 0.98×, aggregate AMF time is 0.83× AMD vs KahipND's 0.99×. After
/// deletion these matrices fall through to `pick_default_method`'s
/// `n ≤ 10_000 → Amf` rule. KahipND retains 20 strict wins
/// concentrated on high-avg-deg cases (STEENBRD, HADAMARD, TABLE8),
/// all sub-22k nnz_L absolute and reachable explicitly via
/// `OrderingMethod::KahipND` for callers who want them.
///
/// `pattern` is expected to be the matrix's full-symmetric pattern (the
/// shape produced by `CscMatrix::symmetric_pattern`); the
/// `pick_default_method` call below converts to a stored-nnz
/// equivalent assuming the diagonal is included.
fn choose_adaptive(pattern: &CscPattern, method: OrderingMethod) -> OrderingMethod {
    if method != OrderingMethod::Auto {
        return method;
    }
    let n = pattern.n;
    let full_nnz = pattern.row_idx.len();
    if n == 0 {
        return OrderingMethod::Amd;
    }
    let avg_deg = full_nnz as f64 / n as f64;
    // Issue #246 (accepted after the powerflow22 / PDE2_0000 A/B): very-
    // large-and-sparse routes to AMF, not AMD. With AMF's score quantization
    // monotone (0f6eb9c), AMF's fill is <= AMD's on every measured member
    // of this regime and far lower on LP KKTs: Primal2_1000 nnz(L)
    // 1.80e8 vs 3.19e8 (flop proxy 4.1e11 vs 2.4e12), dlr1 1.18e8 vs
    // 1.90e8, and lo10 / long15 / netlarge2 within 0.6%. The ordering costs
    // 1.3-1.6x AMD's (seconds). The issue #50 rationale (avoid nested
    // dissection's symbolic cost) is kept: AMF is a local ordering too.
    // See `dev/research/issue-246-low-degree-routing.md`.
    if n > 100_000 && avg_deg < 5.0 {
        return OrderingMethod::Amf;
    }
    // Convert full-symmetric nnz back to a stored-lower-triangle
    // equivalent so `pick_default_method`'s thresholds (calibrated on
    // stored nnz) apply: stored = (full + n) / 2 when the diagonal is
    // included once on each row of the symmetric pattern.
    let stored_nnz = (full_nnz + n) / 2;
    let base = pick_default_method(n, stored_nnz);
    // Issue #64 arrow/bordered-KKT catch. The size-only
    // `pick_default_method` routes every `n > 10_000` matrix to MetisND,
    // but nested dissection cannot isolate a dense border (a handful of
    // very-high-degree columns concentrating the nonzeros) and the LDLᵀ
    // factor blows up ~7-9× vs AMF/AMD. Override MetisND → AMF on the
    // arrow signature. Only the would-be-MetisND decision is touched;
    // the `n <= 10_000 → AMF` and `n > 100_000 && avg_deg < 5 → AMF` (#246)
    // (returned above) paths are untouched. See
    // `dev/research/issue-64-arrow-bordered-ordering.md`.
    if base == OrderingMethod::MetisND && is_arrow_bordered(pattern) {
        return OrderingMethod::Amf;
    }
    // Issue #67 + #73 thin-large catch. The size-only `pick_default_method`
    // routes every `n > 10_000` matrix to MetisND, but corpus A/Bs on real
    // factor+solve wall-time (not nnz_L alone) show AMF wins or ties MetisND
    // across the whole would-be-MetisND population:
    //   - #67: 36/36 in-scope `(10_000, 100_000]` families, worst case 0.99×
    //     (noise), median ~1.5×, up to 4.5×.
    //   - #73: the `n > 100_000 && avg_deg >= 5` non-arrow families — dtoc2
    //     2.49×, pinene 1.18×, cont5_1_l 2.75×, nql180 2.05×, YATP1NE 2.13× —
    //     AMF wins factor+solve on every measured matrix. Critically nql180 is
    //     the lone case where MetisND has *smaller* symbolic fill (nnz_L 0.98×)
    //     yet AMF is still 2.05× faster on real factor+solve, so fill (nnz_L /
    //     flop_proxy) is NOT a reliable speed predictor and a fill-guarded race
    //     would wrongly demote nql180. The simple unconditional reroute is the
    //     one the evidence supports — see `dev/research/issue-73-n100k-thin-
    //     regime.md` and `dev/research/issue-67-thin-large-ordering.md`.
    //
    // MetisND's separators do not pay off on these uniformly-thin discretization
    // patterns, and its symbolic ordering is 2–5× more expensive than AMF's, so
    // racing the two is a net loss. Route every would-be-MetisND decision to AMF
    // outright. Only the would-be-MetisND decision is touched; the earlier
    // `n > 100_000 && avg_deg < 5 → Amf` (#50, #246) and arrow → AMF (#64)
    // catches fire first and are untouched.
    if base == OrderingMethod::MetisND {
        return OrderingMethod::Amf;
    }
    base
}

/// Detect the **arrow / bordered-KKT** sparsity signature on a full
/// symmetric pattern: a *small set* of very-high-degree "border" columns
/// carrying a *large share* of the nonzeros, over an otherwise thin body.
///
/// This is the structural fingerprint of an IPM augmented system whose
/// inequality block has a few dense constraint rows (issue #64: r05's
/// iter-0 KKT has 171 of 14 842 columns at degree 502, carrying 38.5% of
/// the nonzeros). On such patterns nested dissection smears the dense
/// border across its separators and the factor blows up, whereas
/// minimum-degree / min-fill orderings (AMD/AMF) defer the border to the
/// end of the elimination where it costs one dense trailing block.
///
/// Predicate (all O(n), allocation-free), on the full symmetric pattern:
///
/// ```text
/// avg_deg   = full_nnz / n
/// heavy_thr = max(HEAVY_DEG_FLOOR, HEAVY_AVG_MULT * avg_deg)
/// heavy     = { columns with degree > heavy_thr }
/// arrow iff  1 <= heavy.count < ARROW_COUNT_FRAC * n   (a *small* set)
///        AND heavy.nnz >= ARROW_NNZ_SHARE * full_nnz   (a *large* share)
/// ```
///
/// The `ARROW_NNZ_SHARE` guard is the discriminating test: it fires on
/// r05 (38.5% share) and rejects bcsstk38 (0.3% share, despite two
/// degree-614 columns). The `ARROW_COUNT_FRAC` guard rejects "many hub"
/// patterns where a large fraction of columns are high-degree (the matrix
/// is then just dense and nested dissection is appropriate). Uniformly
/// thin matrices (PoissonControl, powerflow22, bratu3d, cont-201) have no
/// column above `heavy_thr` and are never flagged. Calibration and the
/// false-positive table are in
/// `dev/research/issue-64-arrow-bordered-ordering.md`.
fn is_arrow_bordered(pattern: &CscPattern) -> bool {
    /// A "heavy" column has degree above this absolute floor regardless
    /// of `avg_deg`, so genuinely dense small matrices (high uniform
    /// degree) are not flagged.
    const HEAVY_DEG_FLOOR: usize = 64;
    /// ...or above this multiple of the average degree.
    const HEAVY_AVG_MULT: f64 = 8.0;
    /// The heavy set must be a *handful* of columns: strictly fewer than
    /// this fraction of `n`.
    const ARROW_COUNT_FRAC: f64 = 0.05;
    /// ...that *concentrate* at least this fraction of the nonzeros.
    const ARROW_NNZ_SHARE: f64 = 0.20;

    let n = pattern.n;
    if n == 0 {
        return false;
    }
    let full_nnz = pattern.row_idx.len();
    if full_nnz == 0 {
        return false;
    }
    let avg_deg = full_nnz as f64 / n as f64;
    let heavy_thr = (HEAVY_AVG_MULT * avg_deg).ceil() as usize;
    let heavy_thr = heavy_thr.max(HEAVY_DEG_FLOOR);

    let mut heavy_count = 0usize;
    let mut heavy_nnz = 0usize;
    for j in 0..n {
        let deg = pattern.col_ptr[j + 1] - pattern.col_ptr[j];
        if deg > heavy_thr {
            heavy_count += 1;
            heavy_nnz += deg;
        }
    }

    if heavy_count == 0 {
        return false;
    }
    let count_ok = (heavy_count as f64) < ARROW_COUNT_FRAC * n as f64;
    let share_ok = (heavy_nnz as f64) >= ARROW_NNZ_SHARE * full_nnz as f64;
    count_ok && share_ok
}

/// The complete output of symbolic factorization.
///
/// Produced before any numeric work begins. Contains everything needed
/// to allocate memory and drive the numeric factorization.
#[derive(Debug)]
pub struct SymbolicFactorization {
    /// Matrix dimension.
    pub n: usize,

    /// Fill-reducing permutation (new-to-old mapping).
    /// Column `perm[k]` of the original matrix becomes column k.
    pub perm: Vec<usize>,

    /// Inverse permutation (old-to-new mapping).
    pub perm_inv: Vec<usize>,

    /// Supernodes in postorder (children before parents).
    pub supernodes: Vec<Supernode>,

    /// Estimated total NNZ in the L factor across all supernodes.
    pub factor_nnz_estimate: usize,

    /// Slack factor applied to factor_nnz_estimate. Default 1.2.
    pub factor_slack: f64,

    /// For each supernode: the size (in f64s) of its contribution block.
    pub contrib_sizes: Vec<usize>,

    /// Peak contribution pool depth (sum of all live contribution blocks
    /// at the deepest point of the tree traversal).
    pub peak_contrib_bytes: usize,

    /// Nonzeros in `L`: the sum of its column counts, before
    /// amalgamation and without slack. The counts themselves, the
    /// elimination tree and the permuted pattern come from
    /// [`Self::column_structure`] (issue #268).
    pub factor_nnz: usize,

    /// Entries in the full symmetric pattern (both triangles).
    pub pattern_nnz: usize,

    /// Predicted heap high-water of the analysis itself, its working
    /// arrays and the raced alternatives included (see
    /// [`WorkEstimate::analysis_peak_bytes`]).
    pub analysis_peak_bytes: usize,

    /// Phase 2.9 small-leaf-subtree groups (`dev/plans/phase-2.9-
    /// small-leaf-subtree.md`). Populated unconditionally at
    /// symbolic time; used at numeric time only when
    /// `NumericParams::small_leaf == SmallLeafBatch::On`.
    pub small_leaf_groups: Vec<SmallLeafGroup>,

    /// For each supernode index, `Some(g)` if the supernode is a
    /// member of `small_leaf_groups[g]`, else `None`. Length
    /// `supernodes.len()`.
    pub snode_group: Vec<Option<usize>>,

    /// Issue #125: precomputed static frontal row layout per supernode,
    /// stored CSR-style as `static_row_flat[static_row_offsets[i] ..
    /// static_row_offsets[i + 1]]`. Each slice is `[own columns |
    /// sorted trailing rows]` — bit-for-bit the output of the numeric
    /// `build_row_indices` **when no pivots are delayed into this node**
    /// (`n_delayed_in == 0`). The numeric phase reads these directly
    /// instead of re-scanning the pattern and re-sorting the trailing set
    /// every factorization; for delayed-pivot fronts it inserts the
    /// delayed columns after the own columns (issue #268). Computed
    /// in one postorder pass (supernodes are child-before-parent). See
    /// `dev/research/issue-131-parallelism-design-2026-07-10.md`.
    pub static_row_offsets: Vec<usize>,
    /// Flat backing store for [`Self::static_row_offsets`]; length
    /// `static_row_offsets.last()`.
    pub static_row_flat: Vec<usize>,

    /// Cached MC64 matching produced by the `LdltCompress`
    /// preprocessor. When `Some`, the numeric phase reuses it to
    /// derive the `Mc64Symmetric` scaling vector in O(n) instead of
    /// rerunning the Hungarian kernel. `None` when no MC64 matching
    /// was computed during symbolic factorization.
    pub(crate) cached_mc64: Option<crate::scaling::Mc64Cache>,

    /// Concrete ordering method actually dispatched. Records the
    /// `OrderingMethod::Auto → AMD/MetisND/ScotchND/KahipND`
    /// resolution made by `choose_adaptive`. For non-`Auto` callers
    /// this is identical to the requested method.
    pub resolved_method: OrderingMethod,
    /// Concrete amalgamation strategy actually used.
    /// `AmalgamationStrategy::Auto` is resolved by
    /// `pick_amalgamation_strategy` before supernode detection; this
    /// field records the resolved value.
    pub resolved_amalgamation: supernode::AmalgamationStrategy,
    /// Concrete ordering preprocessor actually used.
    /// `OrderingPreprocess::Auto` is resolved by
    /// `pick_ordering_preprocess`; this field records `None` or
    /// `LdltCompress` after that dispatch.
    pub resolved_preprocess: supernode::OrderingPreprocess,

    /// F3.2: When this factorization was produced by
    /// [`symbolic_factorize_with_schur`], records the size of the Schur
    /// tail. The last `n_schur` columns of `perm` correspond to the
    /// user-supplied `schur_indices` in the supplied order. `None` for
    /// factorizations produced by [`symbolic_factorize`] or
    /// [`symbolic_factorize_with_method`]. The numeric phase reads this
    /// to enforce the per-front NPIV ≤ NASS − NVSCHUR stopping rule
    /// (F3.2b).
    pub is_schur_tail: Option<usize>,
}

impl SymbolicFactorization {
    /// Issue #125: the precomputed static frontal row layout for
    /// supernode `i` (`[own columns | sorted trailing rows]`). Valid to
    /// use directly at numeric time only when `n_delayed_in == 0` for
    /// that node; see [`Self::static_row_offsets`]. Returns an empty
    /// slice if the maps were not populated (older ad-hoc constructors).
    #[inline]
    pub fn static_rows(&self, i: usize) -> &[usize] {
        if i + 1 < self.static_row_offsets.len() {
            let start = self.static_row_offsets[i];
            let end = self.static_row_offsets[i + 1];
            &self.static_row_flat[start..end]
        } else {
            &[]
        }
    }

    /// The trailing part of [`Self::static_rows`]: the rows supernode `i`
    /// passes up in its contribution block, ascending. Empty if the
    /// analysis has no static rows.
    #[inline]
    pub(crate) fn static_trailing_rows(&self, i: usize) -> &[usize] {
        self.static_rows(i)
            .get(self.supernodes[i].ncol()..)
            .unwrap_or(&[])
    }

    /// The accumulators `EarlyAssembly::WideParents` opens (`least_ratio` 0)
    /// or, with [`AUTO_LEAST_RATIO`], `EarlyAssembly::Auto`: `(parent, child
    /// position)` pairs ascending by parent, as [`Self::accumulator_plan`]
    /// yields them with `accumulate_from`. Each factorization that asks
    /// derives them afresh (`numeric::contrib::Accumulators::new`), in
    /// `O(supernodes + children)` time and no allocation, so they always
    /// match the analysis as it is.
    pub(crate) fn wide_parent_plan(
        &self,
        least_ratio: usize,
    ) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.accumulator_plan(move |p| {
            let order = |s| self.static_rows(s).len();
            accumulate_from(&self.supernodes, order, p, least_ratio)
        })
    }

    /// `(parent, child position)` for every parent `open_at` gives a
    /// position, ascending by parent. A parent qualifies only if the
    /// analysis has its static rows (an accumulator's layout) and its
    /// children are ascending supernodes below it, so the sequential
    /// drivers deposit them in `children` order.
    pub(crate) fn accumulator_plan<'a>(
        &'a self,
        open_at: impl Fn(usize) -> Option<usize> + 'a,
    ) -> impl Iterator<Item = (usize, usize)> + 'a {
        self.supernodes
            .iter()
            .enumerate()
            .filter(|(p, sn)| {
                sn.children.windows(2).all(|w| w[0] < w[1])
                    && sn.children.last().is_some_and(|&c| c < *p)
                    && !self.static_rows(*p).is_empty()
            })
            .filter_map(move |(p, _)| open_at(p).map(|at| (p, at)))
    }
}

/// Issue #125: precompute each supernode's static frontal row layout —
/// `[own columns | sorted trailing rows]` — matching the numeric
/// `build_row_indices` output for the no-delay case bit-for-bit.
///
/// Runs one postorder pass over `supernodes` (already ordered
/// child-before-parent). For each node the trailing set is the
/// seen-deduped union of (a) the node's own columns' reach in the
/// symmetric `permuted_pattern` and (b) each child's static separator
/// (the child's own trailing slice), both filtered to rows `>= own_last`
/// and then sorted — identical to `build_row_indices`, whose trailing
/// set is likewise a sorted seen-dedup independent of numeric pivot
/// order. Returned CSR-style as `(offsets, flat)`.
fn compute_static_row_indices(
    supernodes: &[Supernode],
    permuted_pattern: &CscPattern,
) -> (Vec<usize>, Vec<usize>) {
    let n = permuted_pattern.n;
    let n_snodes = supernodes.len();
    let mut offsets: Vec<usize> = Vec::with_capacity(n_snodes + 1);
    offsets.push(0);
    let mut flat: Vec<usize> = Vec::new();
    // Start of each node's trailing (separator) slice within `flat`, so a
    // parent reads a child's separator without recomputing it.
    let mut sep_start: Vec<usize> = vec![0; n_snodes];
    // Shared seen-bitmap, maintained all-`false` between nodes (mirrors
    // `build_seen` in `build_row_indices`).
    let mut seen: Vec<bool> = vec![false; n];
    let mut trailing: Vec<usize> = Vec::new();

    for (idx, snode) in supernodes.iter().enumerate() {
        let first_col = snode.first_col;
        let own_ncol = snode.ncol();
        let own_last = first_col + own_ncol;

        // Mark own columns "fully summed" so the trailing scan skips them.
        for seen_c in seen.iter_mut().skip(first_col).take(own_ncol) {
            *seen_c = true;
        }

        trailing.clear();
        // (a) Own columns' reach in the symmetric pattern.
        for j in first_col..own_last {
            for &r in &permuted_pattern.row_idx
                [permuted_pattern.col_ptr[j]..permuted_pattern.col_ptr[j + 1]]
            {
                if r < own_last {
                    continue;
                }
                if !seen[r] {
                    seen[r] = true;
                    trailing.push(r);
                }
            }
        }
        // (b) Each child's static separator (its trailing slice).
        for &child_idx in &snode.children {
            if child_idx >= n_snodes {
                continue;
            }
            let cs = sep_start[child_idx];
            let ce = offsets[child_idx + 1];
            for &r in &flat[cs..ce] {
                if r < own_last {
                    continue;
                }
                if !seen[r] {
                    seen[r] = true;
                    trailing.push(r);
                }
            }
        }
        trailing.sort_unstable();

        // Emit `[own columns | sorted trailing]`.
        flat.extend(first_col..own_last);
        sep_start[idx] = flat.len();
        flat.extend_from_slice(&trailing);
        offsets.push(flat.len());

        // Restore the all-`false` invariant on `seen`.
        for seen_c in seen.iter_mut().skip(first_col).take(own_ncol) {
            *seen_c = false;
        }
        for &r in &trailing {
            seen[r] = false;
        }
    }

    (offsets, flat)
}

/// Size-only base ordering rule from cheap matrix dimensions (no pattern
/// walk). Narrow on purpose — see comment on `Auto` for why a broad
/// dispatcher regressed the IPM bench. `choose_adaptive` calls this for
/// the bulk of patterns, then layers the pattern-aware catches on top
/// (very-large-and-sparse → AMF (#246); arrow/bordered → AMF, issue #64).
///
/// Current rule (mirrors MUMPS's `ana_set_ordering.F` AMF-vs-METIS
/// heuristic):
///   - `n == 0`                                        → `Amd`
///     (avoids /0 and external-crate weirdness on the empty pattern)
///   - `n <= 10_000`                                   → `Amf`
///     (MUMPS-style "small symmetric" rule: HAMF4 fill metric is
///     within 1.10× of MUMPS HAMF4 on 183_277 of 183_293 sidecar'd
///     matrices in `tests/amf_corpus_oracle.rs`, and the in-tree
///     audit (`diag_amf_vs_amd`) shows AMF strictly better than AMD
///     on 83/782 matrices, tied on 589, AMD better on 110, geomean
///     ratio 1.003. ORBIT2_0000 alone goes from AMD's 1.4M nnz_L
///     down to AMF's 32_105.)
///   - everything else (`n > 10_000`)                  → `MetisND`
///     (large patterns where nested dissection is the standard win.)
///
/// `nnz` here is the matrix's *stored* nnz (lower triangle for
/// symmetric matrices), not the symmetric pattern's.
///
/// Issue #50 (2026-05-23) deleted two prior escape hatches:
///   - `n >= 5000 && nnz/n < 6 → MetisND` (bordered-KKT catch, CRESC132);
///   - `n >= 2000 && nnz/n < 4 → MetisND` (chain-pattern catch,
///     CHAINWOO/HYDROELL/DIXMAANH/VESUVIO).
///
/// Both were calibrated on 2026-04-27 against a Bunch-Kaufman
/// pivoting cascade that fattened the AMD-ordered factor by up to
/// 7.5× on CHAINWOO_0000 and produced a near-dense root frontal on
/// CRESC132_0000. Issue #46's fixes (`42434a5` fine-grained delayed
/// pivoting, `070840b` two-tier 2×2 partner selection) eliminated
/// the amplifier in May 2026: CHAINWOO_0000 now produces 22.9k
/// num_nnz_l with AMD vs the 2.10M it produced before, and the
/// numeric inventory in `dev/research/issue-50-numeric-inventory.csv`
/// shows zero of 250 chain-catch-class corpus matrices have
/// AMD/MetisND num_nnz_l ratio ≥ 1.5×. The catches now route 113-s
/// nested-dissection symbolic on `powerflow22` (n=2.8 M, stored
/// avg_deg ≈ 2.4) where AMD does the same job in 55 s with smaller
/// fill. See `dev/research/issue-50-metisnd-symbolic-cost.md` §F7–F8.
fn pick_default_method(n: usize, _stored_nnz: usize) -> OrderingMethod {
    if n == 0 {
        return OrderingMethod::Amd;
    }
    if n <= 10_000 {
        OrderingMethod::Amf
    } else {
        OrderingMethod::MetisND
    }
}

/// Resolve [`OrderingPreprocess::Auto`] to a concrete preprocessor
/// choice based on cheap O(nnz) shape predicates.
///
/// Returns [`OrderingPreprocess::LdltCompress`] when two conditions hold:
///
/// 1. `n >= MIN_N_FOR_COMPRESSION` (size floor). Below this, numeric
///    factor time is in the sub-ms range and the ~100-400μs compression
///    symbolic overhead dominates. Calibrated from the 154 588-matrix
///    bench: geomean regressed 0.36 → 0.48 with unconditional
///    compression, driven by small-matrix symbolic overhead.
///
/// 2. `low_degree_cols / n >= LOW_DEGREE_THRESHOLD` (arrow-KKT
///    signature). Columns with stored degree ≤ 2 (the diagonal plus at
///    most one off-diagonal) are the structural fingerprint of IPM KKT
///    slack blocks (`IpStdAugSystemSolver.cpp:250-305`: `Σ_s + δ_s I`
///    coupled to the d-row by a single identity off-diagonal). Many
///    such columns means the MC64 matching has abundant 2-cycle
///    structure for compression to exploit. This broadens the
///    `diag_only / n` predicate from `pick_scaling_strategy` because
///    Ipopt slack columns are degree-2, not degree-1.
///
/// Otherwise returns [`OrderingPreprocess::None`].
///
/// Parallels [`crate::scaling::pick_scaling_strategy`] in spirit.
/// Both predicates are O(nnz) and allocation-free.
///
/// No published compression-benefit predictor exists in the MUMPS /
/// SPRAL literature (see consult of 2026-04-23). These thresholds are
/// calibrated against the feral corpus and documented in
/// `dev/journal/2026-04-23-02.org`.
pub fn pick_ordering_preprocess(matrix: &CscMatrix) -> OrderingPreprocess {
    const MIN_N_FOR_COMPRESSION: usize = 128;
    const LOW_DEGREE_THRESHOLD: f64 = 0.30;

    let n = matrix.n;
    if n < MIN_N_FOR_COMPRESSION {
        return OrderingPreprocess::None;
    }

    let mut low_degree = 0usize;
    for j in 0..n {
        let nnz_col = matrix.col_ptr[j + 1] - matrix.col_ptr[j];
        if nnz_col <= 2 {
            low_degree += 1;
        }
    }

    if low_degree as f64 / n as f64 >= LOW_DEGREE_THRESHOLD {
        OrderingPreprocess::LdltCompress
    } else {
        OrderingPreprocess::None
    }
}

/// Perform symbolic factorization of a sparse symmetric matrix.
///
/// Picks the fill-reducing ordering adaptively via [`OrderingMethod::Auto`]
/// (resolved by [`choose_adaptive`]): AMF for n ≤ 10_000 or arrow/bordered
/// patterns, AMD for very-large-and-sparse, MetisND otherwise. Routing
/// through `Auto` keeps this no-arg default and the explicit `Auto` caller
/// in exact agreement (issue #64). Callers who want a specific ordering
/// with no dispatcher should call `symbolic_factorize_with_method` with an
/// explicit `OrderingMethod`.
///
/// Steps:
/// 1. Pick fill-reducing ordering (resolved from `Auto` by `choose_adaptive`)
/// 2. Build elimination tree of the permuted matrix
/// 3. Compute column counts (fill prediction)
/// 4. Detect and amalgamate supernodes
/// 5. Compute MemoryPlan (factor NNZ, contribution sizes, peak memory)
pub fn symbolic_factorize(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
) -> Result<SymbolicFactorization, FeralError> {
    symbolic_factorize_with_method(matrix, snode_params, OrderingMethod::Auto)
}

/// Convert an owned-`usize` `CscPattern` into the contract's borrowed-`i32`
/// shape used by `feral-metis` / `feral-scotch`. Returns buffers the
/// caller must keep alive for the lifetime of the produced `CscPattern<'_>`.
fn to_contract_pattern_bufs(pattern: &CscPattern) -> Result<(Vec<i32>, Vec<i32>), FeralError> {
    let col_ptr: Result<Vec<i32>, _> = pattern.col_ptr.iter().map(|&x| i32::try_from(x)).collect();
    let col_ptr = col_ptr.map_err(|_| {
        FeralError::InvalidInput("matrix too large for i32-indexed ordering crates".to_string())
    })?;
    let row_idx: Result<Vec<i32>, _> = pattern.row_idx.iter().map(|&x| i32::try_from(x)).collect();
    let row_idx = row_idx.map_err(|_| {
        FeralError::InvalidInput("matrix too large for i32-indexed ordering crates".to_string())
    })?;
    Ok((col_ptr, row_idx))
}

/// Run an external (contract-conforming) ordering crate on `pattern` and
/// return the permutation as `Vec<usize>` in the in-tree convention
/// (new-to-old: `perm[k]` is the original column that became column `k`),
/// along with the concrete `OrderingMethod` actually dispatched (matters
/// when `method == Auto` is resolved adaptively).
fn run_external_ordering(
    pattern: &CscPattern,
    method: &OrderingMethod,
) -> Result<(Vec<usize>, OrderingMethod), FeralError> {
    // Caller-supplied ordering (issue #107): no ordering-crate call. The
    // permutation is validated as a bijection of `0..n` by
    // `symbolic_factorize_with_method` before it reaches here; re-check the
    // length defensively (it must match the pattern being ordered, which for
    // `External` is always the full uncompressed pattern).
    if let OrderingMethod::External(perm) = method {
        if perm.len() != pattern.n {
            return Err(FeralError::InvalidInput(format!(
                "external ordering has length {} but pattern has n={}",
                perm.len(),
                pattern.n
            )));
        }
        return Ok((perm.clone(), OrderingMethod::External(perm.clone())));
    }
    let (col_buf, row_buf) = to_contract_pattern_bufs(pattern)?;
    let pat = feral_ordering_core::CscPattern::new(pattern.n, &col_buf, &row_buf)
        .ok_or_else(|| FeralError::InvalidInput("malformed CSC pattern".to_string()))?;
    // `method` is expected to be concrete here — `Auto` is resolved
    // upstream by `symbolic_factorize_with_method` against the
    // original matrix's pattern, before any preprocessing.
    debug_assert!(!matches!(method, OrderingMethod::Auto));
    // `actual` diverges from `method` only when ScotchND silently
    // falls back to amd_leaf for every recursion (issue #3): the
    // returned permutation is bit-identical to AMD's, so the
    // `resolved_method` field must report Amd, not ScotchND.
    let mut actual = method.clone();
    let perm_i32 = match method {
        OrderingMethod::Amd => feral_amd::amd_order(&pat),
        OrderingMethod::Amf => feral_amf::amf_order(&pat),
        OrderingMethod::MetisND => feral_metis::metis_order(&pat),
        OrderingMethod::ScotchND => {
            let opts = feral_scotch::ScotchOptions::default();
            feral_scotch::scotch_order_full(&pat, &opts).map(|(perm, _, sstats)| {
                if sstats.n_separator_vertices == 0 {
                    actual = OrderingMethod::Amd;
                }
                perm
            })
        }
        OrderingMethod::KahipND => feral_kahip::kahip_order(&pat),
        OrderingMethod::External(_) => {
            unreachable!("External is returned before this match")
        }
        OrderingMethod::Auto => {
            unreachable!("Auto is resolved by symbolic_factorize_with_method")
        }
        OrderingMethod::AutoRace => {
            unreachable!("AutoRace is resolved by symbolic_factorize_with_method")
        }
    };
    let perm_i32 = perm_i32.map_err(map_ordering_error)?;
    if perm_i32.len() != pattern.n {
        return Err(FeralError::InvalidInput(format!(
            "external ordering returned {} entries for n={}",
            perm_i32.len(),
            pattern.n
        )));
    }
    let mut out: Vec<usize> = Vec::with_capacity(perm_i32.len());
    for x in perm_i32 {
        let u = usize::try_from(x).map_err(|_| {
            FeralError::InvalidInput("external ordering returned negative index".to_string())
        })?;
        if u >= pattern.n {
            return Err(FeralError::InvalidInput(
                "external ordering returned out-of-range index".to_string(),
            ));
        }
        out.push(u);
    }
    // Bijectivity guard (issue #122A): the loop above range-checks each
    // element but not "no duplicates". A duplicate/missing pair from a
    // trusted ordering backend would flow into `permute_pattern`, whose
    // count pass *assigns* per column, so one column's counts overwrite
    // another's — a structurally wrong pattern, wrong etree, and possibly
    // wrong inertia, silently. One O(n) seen-bitmap on an O(nnz·α) path
    // closes it, matching the full check user-supplied `External` perms get.
    validate_external_perm(&out, pattern.n)?;
    Ok((out, actual))
}

/// A-priori memory and work estimate for a factorization, read off the
/// symbolic analysis (issue #204).
///
/// Every field is structural — it comes from the supernode tree, so
/// producing it costs nothing beyond the analysis that has already run.
/// The point is to let a deadline- or memory-bounded host decide
/// *before* committing to a numeric factorization, rather than learning
/// the cost by overrunning once.
///
/// **Sizes assume `f64` values.** feral has no other value type today;
/// if one is added, the `*_bytes` fields are the places that change.
///
/// **There is deliberately no `est_runtime_ms`.** Converting
/// [`WorkEstimate::factor_flops`] into a time needs a
/// machine-calibrated rate, and a flop proxy is a poor predictor of
/// wall-clock on its own: measured on this repo's corpus, two orderings
/// within 1.5% of each other on `nnz_L` differed by 3.5x in factor
/// time, and the `ncol·nrow²` proxy had the wrong *sign* on a third
/// matrix (`dev/research/issue-203-auto-routing-2026-09-17.md`). A host
/// that calibrates `factor_flops` against its own observed rate will do
/// better than any constant this crate could ship, which is what
/// POUNCE's `predict_factor_overshoot` already does.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkEstimate {
    /// Order of the matrix.
    pub n: usize,
    /// Number of supernodes in the elimination tree.
    pub n_supernodes: usize,
    /// **True** nonzeros in `L`: the sum of its column counts, with no
    /// slack. This is the fill number to compare against another
    /// solver's, and it is *not* the same as
    /// [`SymbolicFactorization::factor_nnz_estimate`], which carries a
    /// 1.2x allocation slack (see [`Self::factor_alloc_nnz`]).
    pub factor_nnz: usize,
    /// The slacked figure feral sizes its allocation against —
    /// `factor_nnz * factor_slack`, slack 1.2 by default. This is the
    /// number to budget memory with; `factor_nnz` is the number to
    /// compare fill with. Conflating the two overstates feral's fill by
    /// 20% against any solver that reports an unslacked count.
    pub factor_alloc_nnz: usize,
    /// [`Self::factor_alloc_nnz`] in bytes — i.e. what feral will try to
    /// allocate for the factor, not the information-theoretic size.
    pub factor_bytes: usize,
    /// Peak bytes held in *transient* contribution blocks, simulated
    /// over the postorder traversal with children freed as they are
    /// assembled. This is the multifrontal working set that sits on top
    /// of the resident factor and is invisible to a caller who only
    /// measures the factor. Blocks are counted square under the classic
    /// scheme: without delayed pivots this bounds every driver under
    /// `EarlyAssembly::Off`, `Auto` and `WideParents` (every
    /// driver holds packed blocks, about half as large; the parallel one
    /// since issue #249). [`Self::numeric_peak_bytes`] models the packed
    /// blocks.
    pub peak_contrib_bytes: usize,
    /// Bytes the numeric phase stores for the factor values (issue #249):
    /// each supernode keeps a dense `nrow × ncol` block, so this is
    /// `Σ nrow·ncol · 8` over the supernodes, absent delayed pivots.
    /// Larger than [`Self::factor_bytes`] whenever amalgamation adds
    /// explicit zeros beyond the 1.2 slack: 1.25× on the Primal2_1000 KKT.
    pub factor_stored_bytes: usize,
    /// Bytes the numeric phase stores per supernode beside the values:
    /// row indices, the in-front pivot permutation and its inverse (each
    /// `nrow` long), the `D` vectors and the node record (issue #249).
    pub factor_index_bytes: usize,
    /// Heap bytes of the analysis itself, which a `Solver` keeps cached
    /// (issue #249). Exact: read off this analysis by capacity.
    pub analysis_bytes: usize,
    /// High-water of the analysis while it runs: its working arrays, freed
    /// before the numeric phase, and what its ordering and preprocessing
    /// races hold. Counted from array sizes, except the scratch of the
    /// nested-dissection orderings, which is a measured allowance.
    pub analysis_peak_bytes: usize,
    /// High-water of the first value permutation of a `Solver`, analysis
    /// included: the permuted matrix is rebuilt from triplets once per
    /// pattern.
    pub first_permute_peak_bytes: usize,
    /// High-water of a later `Solver::factor` on the same pattern, analysis
    /// and caches included. The previous factor's buffers are reused, so the
    /// whole factor is live from the start of the call. Usually the largest
    /// stage.
    pub repeat_peak_bytes: usize,
    /// Numeric workspace and `Solver` caches of the sequential path,
    /// proportional to the input: the permuted copy of the matrix, the
    /// permute cache, the pattern kept for the fingerprint check, `O(n)`
    /// scratch (issue #249), and the factor's copies of the permutations.
    /// The input matrix itself is the caller's and is not counted.
    pub workspace_bytes: usize,
    /// Predicted high-water of the sequential numeric phase over the
    /// analysis and workspace: a postorder walk adding each node's stored
    /// factor ([`Self::factor_stored_bytes`] +
    /// [`Self::factor_index_bytes`]), its contribution block (packed
    /// lower triangle, as every driver holds it) and the
    /// frontal pool, freeing blocks as their parents assemble them, and
    /// keeping the largest total.
    pub numeric_peak_bytes: usize,
    /// Predicted high-water of `Solver::factor` under the sequential driver,
    /// over the first and later calls on one pattern: the largest of
    /// `analysis_bytes + workspace_bytes + numeric_peak_bytes`,
    /// [`Self::analysis_peak_bytes`], [`Self::first_permute_peak_bytes`] and
    /// [`Self::repeat_peak_bytes`], plus 4 KB for small fixed allocations.
    /// The first three bound a first call, the last a later one.
    /// The headline number to compare against a memory budget; for the
    /// parallel driver use [`Self::peak_bytes_parallel`]. Before issue
    /// #249 this was `factor_bytes + peak_contrib_bytes`, which ran
    /// 1.4–2.6× below the measured high-water on large KKTs.
    ///
    /// Assumes no delayed pivots, which move columns into larger parent
    /// fronts; and `Solver` use (a direct driver caller holds no
    /// fingerprint pattern or permute cache).
    pub peak_bytes: usize,
    /// The parallel task-graph driver's frontier (issue #249): the largest
    /// total of finished subtree tasks' contribution blocks that can wait
    /// for their parent task at once, under any schedule. `None` when the
    /// tree has too little task parallelism and the parallel driver would
    /// run the sequential path.
    pub parallel_frontier_bytes: Option<usize>,
    /// The parallel driver's running-task bytes:
    /// `parallel_running_bytes[k]` bounds what `k + 1` workers hold
    /// beside the factor and the frontier (each worker's fixed workspace,
    /// plus the `k + 1` largest per-task pools, frontal and dense-kernel
    /// scratch, and live-block peaks). At most 1024 entries; empty when
    /// [`Self::parallel_frontier_bytes`] is `None`.
    pub parallel_running_bytes: Vec<usize>,
    /// One parallel worker's fixed workspace (`row_map`, `build_seen`,
    /// its contribution-slot vector): what a worker beyond
    /// [`Self::parallel_running_bytes`] adds. Zero when
    /// [`Self::parallel_frontier_bytes`] is `None`.
    pub parallel_worker_bytes: usize,
    /// The parallel driver's thread-independent bytes beside the factor:
    /// its shared slot vectors and the task plan. Zero when
    /// [`Self::parallel_frontier_bytes`] is `None`.
    pub parallel_shared_bytes: usize,
    /// Rows in the largest frontal matrix. Bounds the biggest dense
    /// block the numeric phase will work on.
    pub max_front_rows: usize,
    /// Bytes in the largest frontal matrix (`max_front_rows²`).
    pub max_front_bytes: usize,
    /// Geometric work proxy, `Σ ncol · nrow²` over supernodes — the
    /// dominant term in dense multifrontal factorization cost. See the
    /// struct docs for why this is not converted to a time.
    pub factor_flops: f64,
}

/// Per-column structure behind an analysis, in its permuted order. An
/// analysis does not keep these arrays (issue #268);
/// [`SymbolicFactorization::column_structure`] rebuilds them.
#[derive(Debug, Clone)]
pub struct ColumnStructure {
    /// Full symmetric pattern of the permuted matrix, columns sorted.
    pub permuted_pattern: CscPattern,
    /// Elimination tree of `permuted_pattern`.
    pub etree: EliminationTree,
    /// Nonzeros in each column of `L`, diagonal included, before
    /// amalgamation. They sum to [`SymbolicFactorization::factor_nnz`].
    pub col_counts: Vec<usize>,
}

impl SymbolicFactorization {
    /// Rebuild the permuted pattern, elimination tree and column counts
    /// of `matrix`, the matrix this analysis was computed from (only its
    /// pattern is read). Close to linear in the number of nonzeros, and
    /// no factorization or solve needs it. A `Solver` user without the
    /// matrix at hand can call `Solver::column_structure`.
    ///
    /// Errors when `matrix` differs from the analysed one in order or
    /// number of nonzeros. A different pattern of the same size is not
    /// detected.
    pub fn column_structure(&self, matrix: &CscMatrix) -> Result<ColumnStructure, FeralError> {
        self.column_structure_of(matrix.n, &matrix.col_ptr, &matrix.row_idx)
    }

    pub(crate) fn column_structure_of(
        &self,
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
    ) -> Result<ColumnStructure, FeralError> {
        if n != self.n {
            return Err(FeralError::InvalidInput(format!(
                "column_structure: matrix has order {n}, the analysis {}",
                self.n
            )));
        }
        let full = crate::sparse::csc::full_symmetric_pattern(n, col_ptr, row_idx);
        if full.row_idx.len() != self.pattern_nnz {
            return Err(FeralError::InvalidInput(format!(
                "column_structure: matrix pattern has {} entries, the analysed one {}",
                full.row_idx.len(),
                self.pattern_nnz
            )));
        }
        let permuted_pattern = permute_pattern(&full, &self.perm);
        let etree = EliminationTree::from_pattern(&permuted_pattern);
        let col_counts = column_counts_gnp(&permuted_pattern, &etree);
        Ok(ColumnStructure {
            permuted_pattern,
            etree,
            col_counts,
        })
    }

    /// Read an a-priori [`WorkEstimate`] off this analysis (issue #204).
    ///
    /// `O(n_supernodes)`, allocation-free.
    pub fn work_estimate(&self) -> WorkEstimate {
        let vb = std::mem::size_of::<f64>();
        let mut flops = 0.0f64;
        let mut max_front_rows = 0usize;
        for sn in &self.supernodes {
            let nrow = sn.nrow as f64;
            flops += sn.ncol as f64 * nrow * nrow;
            max_front_rows = max_front_rows.max(sn.nrow);
        }
        let factor_bytes = self.factor_nnz_estimate * vb;
        use memory_model as mm;
        let factor_stored_bytes = self.supernodes.iter().map(mm::node_value_bytes).sum();
        let factor_index_bytes = self.supernodes.iter().map(mm::node_index_bytes).sum();
        let analysis_bytes = mm::analysis_heap_bytes(self);
        let workspace_bytes = mm::workspace_bytes(self);
        let numeric_peak_bytes = mm::sequential_numeric_peak(self);
        let first_permute_peak_bytes = mm::first_permute_peak(self);
        let repeat_peak_bytes = mm::repeat_peak(self);
        let par = crate::numeric::factorize::parallel_memory_model(self);
        WorkEstimate {
            n: self.n,
            n_supernodes: self.supernodes.len(),
            factor_nnz: self.factor_nnz,
            factor_alloc_nnz: self.factor_nnz_estimate,
            factor_bytes,
            peak_contrib_bytes: self.peak_contrib_bytes,
            factor_stored_bytes,
            factor_index_bytes,
            analysis_bytes,
            workspace_bytes,
            numeric_peak_bytes,
            analysis_peak_bytes: self.analysis_peak_bytes,
            first_permute_peak_bytes,
            repeat_peak_bytes,
            peak_bytes: (analysis_bytes + workspace_bytes + numeric_peak_bytes)
                .max(self.analysis_peak_bytes)
                .max(first_permute_peak_bytes)
                .max(repeat_peak_bytes)
                + mm::FIXED_BYTES,
            parallel_frontier_bytes: par.as_ref().map(|p| p.frontier_bytes),
            parallel_worker_bytes: par.as_ref().map_or(0, |p| p.worker_fixed_bytes),
            parallel_shared_bytes: par.as_ref().map_or(0, |p| p.shared_bytes),
            parallel_running_bytes: par.map(|p| p.running_bytes).unwrap_or_default(),
            max_front_rows,
            max_front_bytes: max_front_rows * max_front_rows * vb,
            factor_flops: flops,
        }
    }
}

impl WorkEstimate {
    /// Predicted high-water of `Solver::factor` under the parallel driver
    /// with `threads` worker threads (issue #249): the analysis, the
    /// workspace, the whole stored factor, the driver's shared vectors,
    /// its frontier ([`Self::parallel_frontier_bytes`]) and
    /// [`Self::parallel_running_bytes`] for `threads + 1` running tasks
    /// (the workers and the calling thread). Never below
    /// [`Self::peak_bytes`]. A parallel `Solver` holds two things more even
    /// when the driver runs the sequential path, so they are always added:
    /// the thread pool's own few kilobytes per thread, and, with fronts wide
    /// enough to split across the pool, one set of pack buffers per worker
    /// (about `64 · max_front_rows` values each).
    ///
    /// The frontier term is a bound over every schedule, so this is
    /// conservative: on the Primal2_1000 KKT with 4 threads it is 1.7×
    /// the measured heap high-water under AMF and 3.0× under AMD, whose
    /// many large fronts each charge a worker a frontal pool. A parallel
    /// `Solver` over budget on this figure runs the sequential driver
    /// rather than refusing. It assumes at most `threads + 1` tasks
    /// run at once (a task stolen inside a wide front's intra-front
    /// parallel loop can add one more), and no delayed pivots.
    pub fn peak_bytes_parallel(&self, threads: usize) -> usize {
        // Below `N_PAR_MIN` supernodes a `Solver` never enters the parallel
        // driver, so no front is split.
        let split = if self.n_supernodes >= crate::numeric::factorize::N_PAR_MIN {
            memory_model::split_update_bytes(self.max_front_rows, threads)
        } else {
            0
        };
        let pool = memory_model::thread_pool_bytes(threads).saturating_add(split);
        let Some(frontier) = self.parallel_frontier_bytes else {
            return self.peak_bytes.saturating_add(pool);
        };
        // The workers plus the calling thread, which also runs tasks.
        let running = threads.max(1).saturating_add(1);
        let held = match self.parallel_running_bytes.len() {
            0 => running.saturating_mul(self.parallel_worker_bytes),
            len if running <= len => self.parallel_running_bytes[running - 1],
            len => self.parallel_running_bytes[len - 1]
                .saturating_add((running - len).saturating_mul(self.parallel_worker_bytes)),
        };
        let par = self
            .analysis_bytes
            .saturating_add(self.workspace_bytes)
            .saturating_add(self.factor_stored_bytes)
            .saturating_add(self.factor_index_bytes)
            .saturating_add(self.parallel_shared_bytes)
            .saturating_add(frontier)
            .saturating_add(held);
        par.max(self.peak_bytes).saturating_add(pool)
    }
}

/// Predicted dense-front work of an analysis (issue #227):
/// `Σ_supernodes F(ncol, nrow)` with `F(c, r) = Σ_{k<c} (r − k)²`, the
/// rank-1-update count of eliminating `c` columns from an `r`-row front.
///
/// An exact integer, so it is identical across runs and thread counts.
/// Compare it with [`SparseFactors::actual_front_flops`] of a factor
/// computed under this analysis: the two agree when no pivot is delayed,
/// and delayed pivots move work from child fronts to larger parent
/// fronts. This is *not* [`WorkEstimate::factor_flops`] (the
/// `Σ ncol·nrow²` proxy), which is kept as is for existing readers.
///
/// [`SparseFactors::actual_front_flops`]: crate::numeric::factorize::SparseFactors::actual_front_flops
pub fn predicted_front_flops(sym: &SymbolicFactorization) -> u128 {
    sym.supernodes
        .iter()
        .map(|sn| supernode::front_flops(sn.ncol, sn.nrow))
        .sum()
}

/// `Err(FeralError::Interrupted { stage })` when the active interrupt
/// (installed by [`symbolic_factorize_with_method`] from
/// [`SupernodeParams::interrupt`]) has triggered (issue #246).
fn interrupt_check(stage: &'static str) -> Result<(), FeralError> {
    if feral_ordering_core::interrupt::poll() {
        Err(FeralError::Interrupted { stage })
    } else {
        Ok(())
    }
}

/// Map an ordering-crate error: an interrupt stays an interrupt, anything
/// else is reported as a failed ordering.
fn map_ordering_error(e: feral_ordering_core::OrderingError) -> FeralError {
    match e {
        feral_ordering_core::OrderingError::Interrupted => {
            FeralError::Interrupted { stage: "ordering" }
        }
        e => FeralError::InvalidInput(format!("external ordering failed: {}", e)),
    }
}

/// Concrete candidates raced by [`OrderingMethod::AutoRace`].
///
/// Public so callers (and tests) can see what the race covers without
/// duplicating the list and letting the copy rot.
///
/// **Changing this list changes solver outcomes, not just timing.**
/// `AutoRace` ranks on `factor_nnz_estimate`, and least fill is not the
/// same as most numerically sound. On a near-singular KKT — pounce's
/// `laptime` collocation model has iterates at condition 3.4e20, where
/// different orderings report inertias differing by ~22 — the arm the
/// race keeps decides which inertia an interior-point host sees, and so
/// which trajectory it takes. Treat an edit here as a behavioural
/// change and re-run a real solve, not just a fill comparison.
///
/// **History.** Through 0.17.0 this was
/// `{Amd, MetisND, ScotchND, KahipND}`. It briefly became
/// `{Amd, Amf, MetisND}` before 0.18.0 shipped, and adding `Amf` made
/// pounce's `laptime` exit "converged to a point of local
/// infeasibility" where every other candidate set solved it
/// (issue #208). Bisected: dropping `ScotchND` / `KahipND` was safe and
/// is what made the race cheaper; adding `Amf` was the regression.
///
/// The current pair was measured as both correct and the fastest of the
/// three sets, over four real KKT patterns costed as first-`factor()`
/// plus steady state across 180 factorizations of one pattern:
///
/// | candidate set | geomean vs `Auto` | worst |
/// |---|---|---|
/// | `{Amd, MetisND, ScotchND, KahipND}` | 1.222 | 0.778 |
/// | `{Amd, Amf, MetisND}` (regressed) | 1.374 | 0.861 |
/// | `{Amd, MetisND}` | **1.401** | **0.869** |
///
/// `Amf` is deliberately absent: it cost a symbolic pass, rarely won the
/// fill ranking (`Amd`'s fill is usually close), and changed an outcome.
/// `ScotchND` / `KahipND` are absent because they never won on the
/// measured set and are the most expensive candidates to analyse.
pub const RACE_CANDIDATES: &[OrderingMethod] = &[OrderingMethod::Amd, OrderingMethod::MetisND];

/// Matrix order at and above which [`OrderingMethod::AutoRace`] also races
/// [`RACE_CANDIDATES_LARGE`] (issue #246, PR #247 review). Matches pounce's
/// `CONVEX_AUTO_RACE_MIN_DIM`. Below it, every pounce fixture and #208's
/// laptime keep the measured [`RACE_CANDIDATES`] pair.
pub const RACE_LARGE_N: usize = 1_000_000;

/// The [`OrderingMethod::AutoRace`] candidates for `n >= RACE_LARGE_N`:
/// [`RACE_CANDIDATES`] plus `ScotchND` and `Amf`.
///
/// At this size the analysis is cheap next to one factorization, and the
/// winner varies by matrix. With the monotone AMF quantization (0f6eb9c),
/// AMF wins on fhnw-binschedule1 (nnz(L) 1.84e8 vs AMD 2.51e8). pounce
/// measured SCOTCH as best on L1_sixm250obs (158 GB predicted vs METIS 187,
/// AMD 544). The #208 laptime regression that removed `Amf` from the race
/// was on a mid-sized collocation KKT, below this threshold. A slow arm
/// (METIS on L2CTA3D) can be cut off with [`SupernodeParams::interrupt`].
pub const RACE_CANDIDATES_LARGE: &[OrderingMethod] = &[
    OrderingMethod::Amd,
    OrderingMethod::MetisND,
    OrderingMethod::ScotchND,
    OrderingMethod::Amf,
];

/// The candidates [`OrderingMethod::AutoRace`] races for a matrix of order
/// `n`: [`RACE_CANDIDATES_LARGE`] when `n >= RACE_LARGE_N`, else
/// [`RACE_CANDIDATES`]. Ties go to the earlier entry, so adding arms at the
/// end never displaces an existing winner on a tie.
pub fn race_candidates(n: usize) -> &'static [OrderingMethod] {
    if n >= RACE_LARGE_N {
        RACE_CANDIDATES_LARGE
    } else {
        RACE_CANDIDATES
    }
}

/// Race the [`RACE_CANDIDATES`] orderings at symbolic time and return the
/// `SymbolicFactorization` with the smallest `factor_nnz_estimate`.
///
/// Implements the [`OrderingMethod::AutoRace`] dispatcher. Candidates
/// that error out (e.g. external crate failure) are skipped; the race
/// succeeds as long as at least one candidate produces a valid result.
/// Returns an error only if every candidate fails.
fn symbolic_factorize_race(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
) -> Result<SymbolicFactorization, FeralError> {
    symbolic_factorize_race_over(matrix, snode_params, race_candidates(matrix.n))
}

/// [`symbolic_factorize_race`] over an explicit candidate list, so tests
/// can race [`RACE_CANDIDATES_LARGE`] without an n ≥ 1M matrix.
fn symbolic_factorize_race_over(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    candidates: &[OrderingMethod],
) -> Result<SymbolicFactorization, FeralError> {
    // Issue #127: race only each candidate's *prefix* (through the
    // `factor_nnz_estimate` the decision uses) and finish just the winner,
    // so the losers never pay the tail (`find_supernodes`, small-leaf,
    // peak-contrib, static rows). Selection is bit-identical to finishing
    // every candidate: the same `factor_nnz_estimate` and the same `<`
    // (first-wins on ties) as before.
    let mut best: Option<SymbolicPrefix> = None;
    let mut peak_bytes = 0usize;
    // S7: when a symbolic profiler is attached, give each candidate its
    // own fresh profiler instead of letting all RACE_CANDIDATES append
    // into the caller's shared one. Sharing accumulated one full stage
    // list per candidate (~4x) against a single candidate's `total_us`,
    // tripping the "stage sum exceeds total" warning and inflating every
    // pct_of_total. The winner's profiler (with the tail appended by
    // `finish_and_copy`) is copied into the caller's shared profiler, so
    // the report reflects exactly one ordering run.
    let mut last_err: Option<FeralError> = None;
    // Issue #248: the MC64 matching behind every arm's `LdltCompress`
    // prefix depends only on the matrix, not on the ordering, so compute
    // it once per race and hand the same matching to every arm. Each arm
    // then compresses to the identical super-graph it built before, so
    // the selection is bit-identical.
    let mc64 = Mc64Memo::new();
    for cand in candidates {
        interrupt_check("race")?;
        let cand_prof = snode_params
            .symbolic_profiler
            .as_ref()
            .map(|_| std::sync::Arc::new(std::sync::Mutex::new(SymbolicProfiler::new())));
        let cand_params = SupernodeParams {
            symbolic_profiler: cand_prof,
            ..snode_params.clone()
        };
        // `cand: &OrderingMethod` — `OrderingMethod` is no longer `Copy`
        // (the `External` variant carries a `Vec`); clone the concrete
        // candidate (all `RACE_CANDIDATES` are payload-free unit variants).
        match resolve_prefix(matrix, &cand_params, cand.clone(), &mc64) {
            Ok(prefix) => {
                let held = best.as_ref().map_or(0, SymbolicPrefix::held_bytes);
                peak_bytes = peak_bytes.max(held + prefix.peak_bytes);
                let is_better = best
                    .as_ref()
                    .map(|b| prefix.factor_nnz_estimate < b.factor_nnz_estimate)
                    .unwrap_or(true);
                if is_better {
                    best = Some(prefix);
                }
            }
            // An interrupt ends the whole race; other failures skip the arm.
            Err(e @ FeralError::Interrupted { .. }) => return Err(e),
            Err(e) => {
                last_err = Some(e);
            }
        }
    }
    let mut best = best.ok_or_else(|| {
        last_err.unwrap_or_else(|| {
            FeralError::InvalidInput("AutoRace: no candidates available".to_string())
        })
    })?;
    best.peak_bytes = peak_bytes;
    finish_checked(best, snode_params)
}

/// Resolve [`OrderingPreprocess::Auto`] by verifying fill rather than
/// trusting [`pick_ordering_preprocess`] alone.
///
/// The predicate is a structural one-way proxy and can recommend
/// `LdltCompress` on patterns where MC64 symmetric-matching compression
/// *inflates* fill instead of reducing it (issue #91). To make `Auto`
/// safe on every input we:
///
/// - keep `None` with no extra work when the predicate declines — `None`
///   is the baseline, so no regression is possible; and
/// - when the predicate recommends `LdltCompress`, run the symbolic
///   pipeline both ways and keep whichever has the smaller
///   `factor_nnz_estimate`.
///
/// This guarantees `Auto` fill ≤ `None` fill for every matrix while
/// preserving `LdltCompress`'s wins where it genuinely helps (cf. MUMPS
/// `ICNTL(12)=2`). The extra pipeline runs only when `LdltCompress` was
/// going to be applied anyway; its MC64 matching (the dominant cost)
/// runs regardless.
///
/// Profiler handling mirrors [`symbolic_factorize_race`]: each arm gets a
/// fresh profiler carried in the returned prefix; [`finish_and_copy`] copies
/// the winner's (with the tail appended) into the caller's shared profiler,
/// so the report reflects exactly one run.
///
/// Issue #127: returns the winning *prefix* rather than a finished
/// factorization, so the losing arm never pays the tail. Selection is
/// bit-identical — same predicate, same `factor_nnz_estimate` comparison and
/// `PREPROCESS_FILL_INFLATION_LIMIT` as before.
fn symbolic_prefix_preprocess_auto(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    method: OrderingMethod,
    mc64: &Mc64Memo,
) -> Result<SymbolicPrefix, FeralError> {
    debug_assert_eq!(snode_params.preprocess, OrderingPreprocess::Auto);

    // Run one concrete preprocessor's prefix with an isolated profiler
    // (carried in the returned prefix's `effective_params`).
    let run = |pp: OrderingPreprocess| -> Result<SymbolicPrefix, FeralError> {
        let cand_prof = snode_params
            .symbolic_profiler
            .as_ref()
            .map(|_| std::sync::Arc::new(std::sync::Mutex::new(SymbolicProfiler::new())));
        let cand_params = SupernodeParams {
            preprocess: pp,
            symbolic_profiler: cand_prof,
            ..snode_params.clone()
        };
        // `method` is captured by this closure and used across up to two
        // runs (None vs LdltCompress); `OrderingMethod` is no longer `Copy`,
        // so clone. `External` never reaches here — it is guarded to
        // `OrderingPreprocess::None` before the preprocess-`Auto` race.
        symbolic_prefix_concrete(matrix, &cand_params, method.clone(), mc64)
    };

    // The predicate is the *only* thing that could recommend compression;
    // when it declines, `None` is the baseline and there is nothing to
    // verify against.
    if pick_ordering_preprocess(matrix) == OrderingPreprocess::None {
        return run(OrderingPreprocess::None);
    }

    // Predicate recommends compression — honor it *unless* it inflates
    // fill catastrophically. LdltCompress (MUMPS ICNTL(12)=2 for SYM=2)
    // carries a numerical benefit — MC64-matched 2×2 pivots that give the
    // oracle-correct inertia on near-singular KKTs (e.g. twirism1, where
    // LdltCompress is +15 % fill but its ordering is the inertia-correct
    // one) — that symbolic `factor_nnz_estimate` does not capture. So a
    // modest fill increase keeps it; only a runaway inflation (the qap15
    // pathology: 6.3× fill, 20× slower factor) overrides the predicate and
    // falls back to None. `PREPROCESS_FILL_INFLATION_LIMIT` sits well above
    // the normal ~1.1–1.2× compression overhead and well below qap15's
    // 6.3×. Validated by the full corpus suite (no inertia regression) plus
    // `tests/issue91_preprocess_misfire.rs`.
    let mut none = run(OrderingPreprocess::None)?;
    interrupt_check("race")?;
    let none_limit = (none.factor_nnz_estimate as f64) * PREPROCESS_FILL_INFLATION_LIMIT;
    match run(OrderingPreprocess::LdltCompress) {
        // Issue #246: an interrupt in the second arm must not be mistaken for
        // a failed LdltCompress and silently fall back to `None`.
        Err(e @ FeralError::Interrupted { .. }) => Err(e),
        Ok(mut comp) => {
            let peak = none.peak_bytes.max(none.held_bytes() + comp.peak_bytes);
            if (comp.factor_nnz_estimate as f64) <= none_limit {
                comp.peak_bytes = peak;
                Ok(comp)
            } else {
                // LdltCompress inflates fill past the catastrophe limit.
                none.peak_bytes = peak;
                Ok(none)
            }
        }
        // LdltCompress failed: use None.
        Err(_) => Ok(none),
    }
}

/// Fill-inflation ceiling for the [`OrderingPreprocess::Auto`] race. When
/// the structural predicate recommends `LdltCompress`, the verified race
/// keeps it unless its symbolic `factor_nnz_estimate` exceeds this
/// multiple of the `None` baseline — i.e. compression must not more than
/// double the fill. Above this it is treated as a predicate misfire
/// (issue #91: qap15 conic KKT inflates 6.3×) and `None` is used instead.
/// Set generously above the normal ~1.1–1.2× compression overhead so the
/// inertia benefit of `LdltCompress` on near-singular KKTs is preserved.
const PREPROCESS_FILL_INFLATION_LIMIT: f64 = 2.0;

/// Like [`symbolic_factorize`] but lets the caller pick the
/// fill-reducing ordering via [`OrderingMethod`].
///
/// `symbolic_factorize(m, p) == symbolic_factorize_with_method(m, p,
/// OrderingMethod::Amd)`.
pub fn symbolic_factorize_with_method(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    method: OrderingMethod,
) -> Result<SymbolicFactorization, FeralError> {
    // Issue #246: install the caller's interrupt (if any) for the whole
    // analysis, so every ordering crate and MC64 below can poll it.
    feral_ordering_core::interrupt::scope_if(snode_params.interrupt.as_ref(), || {
        interrupt_check("entry")?;
        symbolic_factorize_with_method_inner(matrix, snode_params, method)
    })
}

/// [`symbolic_factorize_with_method`] with the interrupt scope already open.
fn symbolic_factorize_with_method_inner(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    method: OrderingMethod,
) -> Result<SymbolicFactorization, FeralError> {
    // AutoRace is resolved here by racing each concrete candidate's
    // *prefix* (issue #127) and finishing only the winner. The recursive
    // call passes a concrete `OrderingMethod`, so there is no infinite loop.
    if method == OrderingMethod::AutoRace {
        return symbolic_factorize_race(matrix, snode_params);
    }
    // Issue #127: split the pipeline into a cheap "prefix" (ordering →
    // column counts → `factor_nnz`) and the "finish" (supernodes, small-leaf,
    // peak-contrib, static rows, struct assembly). The preprocess-`Auto` and
    // `AutoRace` races decide on `factor_nnz_estimate` alone, so they race
    // prefixes and finish only the winner — the losers never pay the tail.
    let prefix = resolve_prefix(matrix, snode_params, method, &Mc64Memo::new())?;
    finish_checked(prefix, snode_params)
}

/// The intermediate produced by the symbolic pipeline *prefix* (issue
/// #127): everything computed up to and including `factor_nnz`, i.e. all
/// the state the `factor_nnz_estimate`-based races decide on, without any
/// of the tail work ([`symbolic_finish`]). Carries the effective
/// [`SupernodeParams`] it ran under (hence the profiler arc for its prefix
/// stages) and `t_total`, so the finish records the tail into the same
/// profiler and sets a total spanning prefix+finish.
struct SymbolicPrefix {
    n: usize,
    perm: Vec<usize>,
    perm_inv: Vec<usize>,
    permuted_pattern: CscPattern,
    etree: EliminationTree,
    col_counts: Vec<usize>,
    factor_nnz_estimate: usize,
    factor_slack: f64,
    cached_mc64: Option<crate::scaling::Mc64Cache>,
    resolved_method: OrderingMethod,
    resolved_preprocess: supernode::OrderingPreprocess,
    /// The effective params (amalgamation `Auto` already resolved). Its
    /// `symbolic_profiler` is the arc the prefix recorded stages into.
    effective_params: SupernodeParams,
    /// Wall-clock start captured at prefix entry (Some iff a profiler is
    /// attached); [`symbolic_finish`] uses it for `set_total`.
    t_total: Option<std::time::Instant>,
    /// Predicted heap high-water of the analysis so far. A race raises its
    /// winner's to cover the prefixes it held side by side.
    peak_bytes: usize,
}

impl SymbolicPrefix {
    /// Heap bytes this prefix holds while a race runs another one.
    fn held_bytes(&self) -> usize {
        memory_model::pattern_bytes(&self.permuted_pattern)
            + memory_model::prefix_arrays(self.n)
            + self
                .cached_mc64
                .as_ref()
                .map_or(0, memory_model::mc64_bytes)
    }
}

// Per-thread count of `symbolic_finish` calls — a `#[cfg(test)]` probe
// proving the #127 property that race losers never reach the tail (exactly
// one finish per top-level factorization regardless of candidate count).
// Thread-local, not a global atomic: symbolic factorization runs
// single-threaded per call, so a test resets and reads its own thread's
// count without interference from other tests running concurrently.
#[cfg(test)]
thread_local! {
    static FINISH_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Resolve external validation and the preprocess-`Auto` fill race into a
/// [`SymbolicPrefix`] (no tail work). `method` must be concrete (the
/// `AutoRace` sentinel is handled by [`symbolic_factorize_with_method`]).
fn resolve_prefix(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    method: OrderingMethod,
    mc64: &Mc64Memo,
) -> Result<SymbolicPrefix, FeralError> {
    // Issue #107: a caller-supplied external ordering. Validate the
    // permutation is a bijection of `0..n` up front (a wrong length /
    // out-of-range / duplicate is `InvalidInput`, never a panic). `External`
    // forces `OrderingPreprocess::None` (see the variant docs and the
    // `resolved_preprocess` computation below), so it also bypasses the
    // preprocess-`Auto` fill race — that race would reorder a compressed
    // super-graph, which cannot consume a full-length user permutation.
    let is_external = matches!(method, OrderingMethod::External(_));
    if let OrderingMethod::External(perm) = &method {
        validate_external_perm(perm, matrix.n)?;
    }
    // `OrderingPreprocess::Auto` is resolved by *verifying* fill, not by
    // trusting the structural predicate alone. `pick_ordering_preprocess`
    // is a one-way proxy ("many low-degree columns ⇒ compression helps")
    // that mis-fires on regularized quasi-definite IPM KKTs — their
    // diagonal regularization rows are degree-≤2 columns, so the proxy
    // recommends `LdltCompress` exactly where MC64 compression *inflates*
    // fill (issue #91: qap15 conic KKT, 7.16M → 45.4M, 0.77s → 15.4s).
    // Race None vs LdltCompress on symbolic fill and keep the smaller.
    if snode_params.preprocess == OrderingPreprocess::Auto && !is_external {
        return symbolic_prefix_preprocess_auto(matrix, snode_params, method, mc64);
    }
    symbolic_prefix_concrete(matrix, snode_params, method, mc64)
}

// Per-thread count of MC64 matchings computed through [`Mc64Memo`] — a
// `#[cfg(test)]` probe for issue #248 (one matching per race, not one per
// arm). Thread-local for the same reason as `FINISH_RUNS`.
#[cfg(test)]
thread_local! {
    static MEMO_MC64_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The MC64 matching for one matrix, computed on first use and shared by
/// every `LdltCompress` prefix of one symbolic call (issue #248).
///
/// The matching depends only on the matrix values and pattern, never on
/// the ordering or the profiler, so every arm of the `AutoRace` race (and
/// of the preprocess-`Auto` race inside it) can reuse the first arm's.
/// Only a complete, uninterrupted `Ok` matching is stored: an interrupted
/// call ends the race anyway, and a failure is recomputed (and fails the
/// same way) by the next arm, exactly as before.
struct Mc64Memo(std::cell::RefCell<Option<crate::scaling::Mc64Cache>>);

impl Mc64Memo {
    fn new() -> Self {
        Mc64Memo(std::cell::RefCell::new(None))
    }

    /// The memoized matching, computing it on first use. Checks the
    /// interrupt *before* looking at the result (issue #246): MC64 stops
    /// early with an incomplete matching when interrupted, and that must
    /// neither surface as a "structurally singular" error nor be stored.
    fn get_or_compute(&self, matrix: &CscMatrix) -> Result<crate::scaling::Mc64Cache, FeralError> {
        if let Some(cache) = self.0.borrow().as_ref() {
            return Ok(cache.clone());
        }
        #[cfg(test)]
        MEMO_MC64_RUNS.with(|c| c.set(c.get() + 1));
        let cache = crate::scaling::compute_mc64_cache(matrix);
        interrupt_check("ldlt_compress")?;
        let cache = cache?;
        *self.0.borrow_mut() = Some(cache.clone());
        Ok(cache)
    }

    /// Heap bytes of the stored matching.
    fn held_bytes(&self) -> usize {
        self.0.borrow().as_ref().map_or(0, memory_model::mc64_bytes)
    }
}

/// The concrete symbolic pipeline *prefix* (issue #127): runs ordering →
/// column counts → `factor_nnz` and returns a [`SymbolicPrefix`], doing
/// none of the tail work. `method` and `preprocess` are concrete here
/// (`AutoRace` and preprocess-`Auto` are resolved by the callers above).
fn symbolic_prefix_concrete(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    method: OrderingMethod,
    mc64: &Mc64Memo,
) -> Result<SymbolicPrefix, FeralError> {
    let is_external = matches!(method, OrderingMethod::External(_));
    let n = matrix.n;

    // Phase 2.13b per-stage profiler. Every timer is `Some` only when
    // `snode_params.symbolic_profiler.is_some()`; the `None` path
    // does no `Instant::now()` calls. See
    // `dev/research/phase-2.13b-symbolic-profiler.md`.
    let prof = snode_params.symbolic_profiler.as_ref();
    let t_total = prof.map(|_| std::time::Instant::now());

    // β refactor: scaling is no longer computed here. It moved to
    // `factorize_multifrontal` so that `SymbolicFactorization`
    // depends only on the matrix pattern (not its values) and can
    // be reused across multiple numeric factorizations of
    // structurally identical KKTs. See
    // `dev/plans/scaling-in-numeric.md`.

    // Step 1: Fill-reducing ordering. Dispatch on `method`. The
    // downstream pipeline (postorder composition, etree, column counts,
    // supernode amalgamation, memory plan) is identical regardless of
    // which ordering produced `initial_perm`.
    //
    // If `snode_params.preprocess == LdltCompress`, run MC64 symmetric
    // matching, build the super-variable map, order the compressed
    // graph, and expand the resulting super-permutation back to
    // length `n` before handing it to the rest of the pipeline. See
    // `src/symbolic/ldlt_compress.rs` and
    // `dev/plans/phase-2.6.5-ldlt-compressed-graph.md`.
    let t_sym = prof.map(|_| std::time::Instant::now());
    let full_pattern = matrix.symmetric_pattern();
    if let Some(t) = t_sym {
        record_stage(prof, "symmetric_pattern", t);
    }

    // Resolve `OrderingMethod::Auto` against the original matrix's
    // pattern *before* preprocessing. If we resolved against the
    // compressed pattern below, Auto would see a different `n` /
    // `avg_deg` and reach a different conclusion than
    // `symbolic_factorize` (which uses `pick_default_method` on the
    // matrix directly). Issue #3.
    let method = choose_adaptive(&full_pattern, method);

    let mut cached_mc64: Option<crate::scaling::Mc64Cache> = None;
    // Resolve `Auto` to `None` or `LdltCompress` before entering the
    // dispatch. Keeps the match below exhaustive on the two concrete
    // variants and keeps the dispatcher logic in one testable place.
    let t_pick = prof.map(|_| std::time::Instant::now());
    // Issue #107: `External` forces `None` — its full-length permutation
    // cannot be applied to a compressed super-graph. Any other requested
    // preprocess is honored; `Auto` resolves via the structural predicate.
    let resolved_preprocess = if is_external {
        OrderingPreprocess::None
    } else {
        match snode_params.preprocess {
            OrderingPreprocess::Auto => pick_ordering_preprocess(matrix),
            other => other,
        }
    };
    if let Some(t) = t_pick {
        record_stage(prof, "pick_preprocess", t);
    }
    // The fill-reducing ordering and (when enabled) the LdltCompress
    // preprocessor are timed under *separate* stages. The preprocessor's
    // MC64 matching can dwarf the ordering itself — on the pf22 powerflow
    // KKT (n=2.8M) MC64 is ~53s while `feral_amd::amd_order` is ~0.3s — so
    // folding both into one "ordering" stage mis-attributes the cost and
    // led to the wrong diagnosis in issue #80. `record_ordering` wraps the
    // actual `run_external_ordering` call so every path records exactly one
    // `ordering` stage.
    let record_ordering = |pat: &CscPattern| -> Result<(Vec<usize>, OrderingMethod), FeralError> {
        let t_ord = prof.map(|_| std::time::Instant::now());
        let r = run_external_ordering(pat, &method)?;
        if let Some(t) = t_ord {
            record_stage(prof, "ordering", t);
        }
        Ok(r)
    };
    // Heap high-water of the ordering stage over `full_pattern`.
    let mut ordering_peak = memory_model::ordering_scratch(&method, &full_pattern);
    let (amd_perm, resolved_method): (Vec<usize>, OrderingMethod) = match resolved_preprocess {
        OrderingPreprocess::None => record_ordering(&full_pattern)?,
        OrderingPreprocess::Auto => unreachable!("resolved above"),
        OrderingPreprocess::LdltCompress => {
            // Run the full MC64 pipeline once and keep the cache so the
            // numeric phase can reuse it for `Mc64Symmetric` scaling
            // (Phase 2.4.4: eliminates ~70% of compression symbolic
            // overhead on matrices where scaling also runs MC64). MC64 is
            // the expensive part — record it under its own `ldlt_compress`
            // stage (issue #80).
            let t_pre = prof.map(|_| std::time::Instant::now());
            // Issue #248: shared across the arms of a race via `mc64`, so
            // only the first `LdltCompress` arm pays for the matching (the
            // later arms record a near-zero `ldlt_compress` stage). The
            // interrupt handling of issue #246 lives in `get_or_compute`.
            let cache = mc64.get_or_compute(matrix)?;
            let map = build_supermap(&cache.perm);
            if let Some(t) = t_pre {
                record_stage(prof, "ldlt_compress", t);
            }
            let pair = if map.ncmp() == n {
                // Matching gives no compression leverage; fall through
                // to the uncompressed path rather than build and walk
                // an identical-size graph.
                record_ordering(&full_pattern)?
            } else {
                let t_cmp = prof.map(|_| std::time::Instant::now());
                let cpat = compress_pattern(&full_pattern, &map);
                if let Some(t) = t_cmp {
                    record_stage(prof, "compress_pattern", t);
                }
                // The super-variable map takes at most four words a column.
                ordering_peak = memory_model::pattern_bytes(&cpat)
                    + 4 * n * std::mem::size_of::<usize>()
                    + memory_model::ordering_scratch(&method, &cpat);
                let (super_perm, resolved) = record_ordering(&cpat)?;
                let t_exp = prof.map(|_| std::time::Instant::now());
                let expanded = expand_permutation(&super_perm, &map);
                if let Some(t) = t_exp {
                    record_stage(prof, "expand_perm", t);
                }
                (expanded, resolved)
            };
            cached_mc64 = Some(cache);
            pair
        }
    };

    // Step 2: Build the etree on the permuted pattern. This etree is
    // intermediate — we use it to compute the postorder and then discard it.
    // The local name `amd_*` is kept from the AMD-only era to minimise the
    // diff; semantically these are now "ordering output" and "permuted
    // pattern from that ordering", regardless of method.
    let t_perm1 = prof.map(|_| std::time::Instant::now());
    let amd_pattern = permute_pattern(&full_pattern, &amd_perm);
    if let Some(t) = t_perm1 {
        record_stage(prof, "permute1", t);
    }
    let t_etree0 = prof.map(|_| std::time::Instant::now());
    let amd_etree = EliminationTree::from_pattern(&amd_pattern);
    if let Some(t) = t_etree0 {
        record_stage(prof, "etree_initial", t);
    }

    // Step 3: Postorder the etree (CHOLMOD-style composition).
    // Without this step, supernode amalgamation merges columns whose indices
    // are not consecutive in the column numbering, and downstream code that
    // assumes `first_col..first_col+ncol` is the eliminated set silently
    // factors the wrong columns. See dev/research/postorder-pipeline.md.
    let t_post = prof.map(|_| std::time::Instant::now());
    let (post, post_inv) = postorder(&amd_etree);
    if let Some(t) = t_post {
        record_stage(prof, "postorder", t);
    }

    // Step 4: Compose AMD perm with the postorder.
    //   final_perm[k] = amd_perm[post[k]]
    // The composition maps postorder position k to the original column.
    let t_compose = prof.map(|_| std::time::Instant::now());
    let perm: Vec<usize> = post.iter().map(|&p| amd_perm[p]).collect();
    let mut perm_inv = vec![0usize; n];
    for (new, &old) in perm.iter().enumerate() {
        perm_inv[old] = new;
    }
    if let Some(t) = t_compose {
        record_stage(prof, "perm_compose", t);
    }

    // Step 5: Re-permute the matrix on the composed permutation.
    let t_perm2 = prof.map(|_| std::time::Instant::now());
    let permuted_pattern = permute_pattern(&full_pattern, &perm);
    if let Some(t) = t_perm2 {
        record_stage(prof, "permute2", t);
    }

    // Step 5b: Build the final elimination tree by renumbering `amd_etree`
    // through the postorder. Postorder is a topological relabeling of the
    // elimination tree nodes, so `etree(P·A·Pᵀ) = post-renumbering of
    // etree(A)` when P is a postorder of etree(A) — the tree structure is
    // preserved and only the node labels change. This lets us produce the
    // final etree in O(n) instead of re-running `from_pattern` at
    // O(nnz · α(n)). A 3-run bench shows ~3% small-frontal p90 improvement
    // over the old two-from_pattern approach.
    let t_relabel = prof.map(|_| std::time::Instant::now());
    let final_parent: Vec<Option<usize>> = (0..n)
        .map(|new| {
            let old_amd = post[new];
            amd_etree.parent[old_amd].map(|old_par| post_inv[old_par])
        })
        .collect();
    let etree = EliminationTree {
        parent: final_parent,
        n,
    };
    if let Some(t) = t_relabel {
        record_stage(prof, "etree_relabel", t);
    }

    // Step 6: Column counts on the final pattern + etree.
    // Phase 2.5.1 switched this from the O(n²) elimination simulation
    // (still available as `column_counts`) to Gilbert-Ng-Peyton at
    // O(nnz(A) + n·α(n)). Bit-exact equivalence verified on 169585
    // KKT matrices — see `dev/validation/phase-2.5.1-*`.
    let t_cc = prof.map(|_| std::time::Instant::now());
    interrupt_check("ordering")?;
    let mut col_counts = column_counts_gnp(&permuted_pattern, &etree);
    interrupt_check("column_counts")?;
    // Held through the whole prefix: the unpermuted pattern and the MC64
    // matching (this prefix's copy and the one shared across a race).
    let pattern = memory_model::pattern_bytes(&full_pattern);
    let mc64_held = mc64.held_bytes() + cached_mc64.as_ref().map_or(0, memory_model::mc64_bytes);
    // Three patterns of one size: as given, and permuted twice.
    let counts_peak = 3 * pattern + memory_model::count_arrays(n);
    let mut peak_bytes = mc64_held + counts_peak.max(pattern + ordering_peak);
    if let Some(t) = t_cc {
        record_stage(prof, "col_counts", t);
    }

    // Phase 2.12: optional SSIDS-style merge-biased postorder.
    // Predict desired merges using only the etree + column counts,
    // then re-postorder the etree so desired-merge children are
    // emitted adjacent to their parents. The downstream
    // `find_supernodes` adjacency check then succeeds for those
    // merges naturally.
    //
    // Rebuild path: compose perm with the bias-driven post2,
    // re-permute the matrix, rebuild etree and col_counts. The
    // structural properties are invariant under within-subtree
    // relabeling (CHOLMOD/SSIDS observation, see
    // `dev/research/phase-2.12-column-renumbering.md` §5.1).
    //
    // Fast-path: when no bias is requested (no desired merges, OR
    // the strategy is `Adjacency`), the second pass is skipped and
    // the pipeline behaves identically to pre-Phase-2.12.
    let mut permuted_pattern = permuted_pattern;
    let mut perm = perm;
    let mut etree = etree;

    // Phase 2.13a: resolve `Auto` to a concrete strategy via a cheap
    // O(n) etree shape predicate. The downstream Renumber gate and
    // `find_supernodes` reverse-iteration check need a concrete
    // variant — `Auto` is a top-level dispatch sentinel only.
    let mut effective_params = snode_params.clone();
    if matches!(
        effective_params.amalgamation_strategy,
        supernode::AmalgamationStrategy::Auto
    ) {
        effective_params.amalgamation_strategy = supernode::pick_amalgamation_strategy(&etree);
    }
    let snode_params: &SupernodeParams = &effective_params;

    let t_renumber = prof.map(|_| std::time::Instant::now());
    if matches!(
        snode_params.amalgamation_strategy,
        supernode::AmalgamationStrategy::Renumber
    ) {
        let bias = supernode::predict_merges(&etree, &col_counts, snode_params);
        if bias.iter().any(|&b| b) {
            let (post2, _post2_inv) = biased_postorder(&etree, &bias);
            // Compose: perm₂[k] = perm[post2[k]]; the existing
            // `perm` already encodes AMD ∘ post1.
            let new_perm: Vec<usize> = post2.iter().map(|&p| perm[p]).collect();
            let mut new_perm_inv = vec![0usize; n];
            for (new, &old) in new_perm.iter().enumerate() {
                new_perm_inv[old] = new;
            }
            let new_permuted_pattern = permute_pattern(&full_pattern, &new_perm);
            // Rebuild the etree on the renumbered pattern. We could
            // relabel the existing etree through post2 in O(n) (as
            // Step 5b does for the postorder), but since the
            // permutation invariant is critical and post2 is a
            // postorder of `etree`, the relabeled tree is equivalent
            // by construction. Re-derive from scratch as a defense
            // against the etree-invariance claim being subtly wrong;
            // O(nnz · α(n)) is small for the matrices we target.
            let new_etree = EliminationTree::from_pattern(&new_permuted_pattern);
            let new_col_counts = column_counts_gnp(&new_permuted_pattern, &new_etree);
            peak_bytes = peak_bytes
                .max(mc64_held + counts_peak + pattern + memory_model::renumber_arrays(n));

            perm = new_perm;
            perm_inv = new_perm_inv;
            permuted_pattern = new_permuted_pattern;
            etree = new_etree;
            col_counts = new_col_counts;
        }
    }
    if let Some(t) = t_renumber {
        record_stage(prof, "renumber", t);
    }
    let factor_nnz = total_factor_nnz(&col_counts);
    let factor_slack = 1.2;
    let factor_nnz_estimate = (factor_nnz as f64 * factor_slack) as usize;

    // `snode_params` here is `&effective_params` (amalgamation `Auto`
    // resolved above). Move the owned `effective_params` into the prefix so
    // the finish can consult its amalgamation strategy, small-leaf params,
    // and profiler arc. This is the last use of the borrow.
    Ok(SymbolicPrefix {
        n,
        perm,
        perm_inv,
        permuted_pattern,
        etree,
        col_counts,
        factor_nnz_estimate,
        factor_slack,
        cached_mc64,
        resolved_method,
        resolved_preprocess,
        effective_params,
        t_total,
        peak_bytes,
    })
}

/// The symbolic pipeline *finish* (issue #127): the tail stages a race
/// runs only for the winning [`SymbolicPrefix`] — supernode detection,
/// small-leaf grouping, peak-memory accounting, static row indices (#125),
/// and struct assembly. Records the tail stages into the prefix's profiler
/// and sets the run total spanning prefix+finish.
fn symbolic_finish(prefix: SymbolicPrefix) -> SymbolicFactorization {
    #[cfg(test)]
    FINISH_RUNS.with(|c| c.set(c.get() + 1));

    let SymbolicPrefix {
        n,
        perm,
        perm_inv,
        permuted_pattern,
        etree,
        col_counts,
        factor_nnz_estimate,
        factor_slack,
        cached_mc64,
        resolved_method,
        resolved_preprocess,
        effective_params,
        t_total,
        peak_bytes,
    } = prefix;
    let snode_params = &effective_params;
    let prof = snode_params.symbolic_profiler.as_ref();

    // Step 7: Supernode detection on the postordered etree
    let t_find = prof.map(|_| std::time::Instant::now());
    let mut supernodes = find_supernodes(&etree, &col_counts, snode_params);
    // Issue #55 Phase B2: assign per-supernode incoming-delay budget.
    // Bounded-cost postorder pass; runs once per symbolic factor and
    // is cached in `SymbolicFactorization` for reuse across numeric
    // refactors. No effect until the numeric-time enforcement (B3)
    // and CB-rewire (B5) check `Supernode::delayed_capacity`.
    supernode::assign_delayed_capacities(&mut supernodes);
    if let Some(t) = t_find {
        record_stage(prof, "find_supernodes", t);
    }

    // Step 7b: Phase 2.9 small-leaf grouping. Runs unconditionally;
    // the groups are consumed at numeric time only when the
    // `small_leaf` gate is `On`. O(n_snodes), no allocations beyond
    // the groups themselves.
    let t_slg = prof.map(|_| std::time::Instant::now());
    let (small_leaf_groups, snode_group) = small_leaf::group_small_leaves(
        &supernodes,
        &permuted_pattern,
        &snode_params.small_leaf,
        false,
    );
    if let Some(t) = t_slg {
        record_stage(prof, "small_leaf_groups", t);
    }

    // Step 5: Compute contribution sizes and peak memory
    let t_pk = prof.map(|_| std::time::Instant::now());
    let contrib_sizes: Vec<usize> = supernodes.iter().map(|s| s.contrib_size()).collect();

    let peak_contrib_bytes = compute_peak_contrib(&supernodes, &contrib_sizes);
    if let Some(t) = t_pk {
        record_stage(prof, "peak_contrib", t);
    }

    // Issue #125: static frontal row layout (numeric no-delay fast path).
    let t_sr = prof.map(|_| std::time::Instant::now());
    let (static_row_offsets, static_row_flat) =
        compute_static_row_indices(&supernodes, &permuted_pattern);
    if let Some(t) = t_sr {
        record_stage(prof, "static_row_indices", t);
    }

    if let (Some(arc), Some(t)) = (prof, t_total)
        && let Ok(mut p) = arc.lock()
    {
        p.set_total(t.elapsed().as_micros() as u64);
    }

    let mut sym = SymbolicFactorization {
        n,
        perm,
        perm_inv,
        supernodes,
        factor_nnz_estimate,
        factor_slack,
        contrib_sizes,
        peak_contrib_bytes,
        factor_nnz: total_factor_nnz(&col_counts),
        pattern_nnz: permuted_pattern.row_idx.len(),
        analysis_peak_bytes: peak_bytes,
        small_leaf_groups,
        snode_group,
        static_row_offsets,
        static_row_flat,
        cached_mc64,
        resolved_method,
        resolved_amalgamation: snode_params.amalgamation_strategy,
        resolved_preprocess,
        is_schur_tail: None,
    };
    raise_to_finish_peak(&mut sym, &permuted_pattern);
    sym
}

/// Raise `analysis_peak_bytes` to what the end of the analysis holds: the
/// result, the arrays it is built from (pattern, tree, counts), and one
/// word per column for the static rows' scratch.
fn raise_to_finish_peak(sym: &mut SymbolicFactorization, permuted_pattern: &CscPattern) {
    let word = std::mem::size_of::<usize>();
    let finish = memory_model::analysis_heap_bytes(sym)
        + memory_model::pattern_bytes(permuted_pattern)
        + (2 + 1 + 1) * sym.n * word;
    sym.analysis_peak_bytes = sym.analysis_peak_bytes.max(finish);
}

/// Finish the winning prefix and reconcile the profiler. When the prefix
/// recorded into a *detached* profiler (a raced arm/candidate got its own
/// fresh one so losers don't pollute the shared report), copy the winner's
/// completed run into the caller's `shared` profiler; when the prefix
/// already used the shared arc (the concrete top-level path), the arcs are
/// identical and the copy is skipped.
fn finish_and_copy(
    prefix: SymbolicPrefix,
    shared: Option<&std::sync::Arc<std::sync::Mutex<SymbolicProfiler>>>,
) -> SymbolicFactorization {
    let used = prefix.effective_params.symbolic_profiler.clone();
    let sym = symbolic_finish(prefix);
    if let (Some(shared), Some(used)) = (shared, used.as_ref())
        && !std::sync::Arc::ptr_eq(shared, used)
        && let (Ok(u), Ok(mut s)) = (used.lock(), shared.lock())
    {
        *s = u.clone();
    }
    sym
}

/// [`finish_and_copy`] guarded by [`SupernodeParams::max_factor_bytes`]
/// (issue #246). Check 1 runs on the prefix, *before* the finish: the
/// predicted factor bytes are `factor_nnz_estimate · size_of::<f64>()`,
/// exactly [`WorkEstimate::factor_bytes`] of the eventual analysis. This
/// stops a bad ordering before `symbolic_finish` allocates O(factor)
/// structure. Check 2 runs after the finish, against
/// [`WorkEstimate::peak_bytes`].
///
/// The budget is read from `budget_params` (the caller's params), not the
/// prefix's `effective_params`, so a raced arm cannot shadow it.
fn finish_checked(
    prefix: SymbolicPrefix,
    budget_params: &SupernodeParams,
) -> Result<SymbolicFactorization, FeralError> {
    let budget = budget_params.max_factor_bytes;
    if let Some(budget_bytes) = budget {
        let predicted_bytes = prefix
            .factor_nnz_estimate
            .saturating_mul(std::mem::size_of::<f64>());
        if predicted_bytes > budget_bytes {
            return Err(FeralError::MemoryBudgetExceeded {
                predicted_bytes,
                budget_bytes,
                stage: "factor",
            });
        }
    }
    interrupt_check("finish")?;
    let sym = finish_and_copy(prefix, budget_params.symbolic_profiler.as_ref());
    interrupt_check("finish")?;
    if let Some(budget_bytes) = budget {
        let predicted_bytes = sym.work_estimate().peak_bytes;
        if predicted_bytes > budget_bytes {
            return Err(FeralError::MemoryBudgetExceeded {
                predicted_bytes,
                budget_bytes,
                stage: "peak",
            });
        }
    }
    Ok(sym)
}

/// Symbolic factorization with a user-supplied Schur tail (F3.2a).
///
/// Like [`symbolic_factorize_with_method`] except the last `n_schur`
/// columns of the produced permutation are pinned to `schur_indices` in
/// the supplied order — i.e. `perm[n - n_schur + i] == schur_indices[i]`
/// for every `i`. This is the symbolic side of the Schur-complement API
/// described in `dev/research/schur-complement.md` (F3.0).
///
/// The pipeline diverges from [`symbolic_factorize_with_method`] in
/// three places:
///
/// 1. **Ordering.** The fill-reducing ordering is fixed to AMD on the
///    non-Schur subgraph, via [`crate::ordering::schur::compute_schur_aware_perm`]
///    (F3.1). Other methods are not yet wired in for the Schur path
///    because each external ordering crate would need a "constrained
///    ordering" or subgraph hook to honour the Schur tail invariant.
///    See `dev/research/schur-complement.md` D3.
///
/// 2. **Postorder.** Standard CHOLMOD postorder is replaced by
///    [`crate::ordering::postorder::schur_constrained_postorder`], which
///    pins Schur nodes to their etree-index positions. The Schur subset
///    forms a top-forest of the etree (parent always strictly greater
///    than child, and Schur indices occupy `[n - n_schur, n)`), so the
///    constraint is satisfiable.
///
/// 3. **Preprocessor / amalgamation strategy.** The
///    [`OrderingPreprocess::LdltCompress`] preprocessor and the
///    [`AmalgamationStrategy::Renumber`] reorderer both rewrite the
///    column numbering and would break the tail invariant. The Schur
///    path forces `preprocess == None` and `amalgamation_strategy ==
///    Adjacency` regardless of what the caller passed in
///    `snode_params`.
///
/// Empty `schur_indices` ⇒ returns the same result as
/// [`symbolic_factorize_with_method`] with `OrderingMethod::Amd`.
///
/// `schur_indices.len() == n` ⇒ `InvalidInput` (the elimination set
/// would be empty; almost certainly an upstream logic bug).
///
/// Returns `is_schur_tail = Some(n_schur)` so the numeric phase (F3.2b)
/// can enforce the per-front `NPIV ≤ NASS − NVSCHUR` stopping rule.
pub fn symbolic_factorize_with_schur(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    schur_indices: &[usize],
) -> Result<SymbolicFactorization, FeralError> {
    // Issue #246: same interrupt scope as `symbolic_factorize_with_method`
    // (nested scopes of the same interrupt are harmless).
    feral_ordering_core::interrupt::scope_if(snode_params.interrupt.as_ref(), || {
        interrupt_check("entry")?;
        symbolic_factorize_with_schur_inner(matrix, snode_params, schur_indices)
    })
}

fn symbolic_factorize_with_schur_inner(
    matrix: &CscMatrix,
    snode_params: &SupernodeParams,
    schur_indices: &[usize],
) -> Result<SymbolicFactorization, FeralError> {
    let n = matrix.n;
    let n_schur = schur_indices.len();

    if n_schur == 0 {
        // Empty Schur ⇒ standard symbolic factorization with AMD.
        return symbolic_factorize_with_method(matrix, snode_params, OrderingMethod::Amd);
    }

    // Force the preprocessor and amalgamation strategy to values that
    // preserve the column numbering. LdltCompress rewrites columns via
    // the MC64 supermap; Renumber re-postorders. Both would break the
    // Schur tail invariant.
    let mut effective_params = snode_params.clone();
    effective_params.preprocess = OrderingPreprocess::None;
    effective_params.amalgamation_strategy = supernode::AmalgamationStrategy::Adjacency;

    // Step 1: Schur-aware ordering. AMD on the non-Schur subgraph,
    // followed by the Schur tail in user-supplied order. Validates
    // schur_indices (duplicates / out-of-range / full-n).
    let initial_perm = crate::ordering::schur::compute_schur_aware_perm(matrix, schur_indices)?;

    // Step 2: build full symmetric pattern + permute.
    let full_pattern = matrix.symmetric_pattern();
    let initial_permuted = permute_pattern(&full_pattern, &initial_perm);

    // Step 3: etree of permuted pattern. By construction Schur columns
    // sit at indices [n - n_schur, n); etree.parent[j] > j for every j,
    // so the Schur subset is closed under `parent` (top-forest).
    let initial_etree = EliminationTree::from_pattern(&initial_permuted);

    // Step 4: Schur-constrained postorder. Non-Schur descendants of
    // Schur nodes emit first (subtree-size order); Schur nodes emit at
    // their etree-index positions, preserving the user's input order.
    // Mark the highest n_schur indices in the etree as Schur. By
    // construction (compute_schur_aware_perm appends the Schur tail at
    // the end of initial_perm), these positions correspond to the user's
    // schur_indices in user-supplied order.
    let mut is_schur = vec![false; n];
    for slot in is_schur.iter_mut().skip(n - n_schur) {
        *slot = true;
    }
    let (post, post_inv) =
        crate::ordering::postorder::schur_constrained_postorder(&initial_etree, &is_schur);

    // Postorder identity check on the Schur tail (defensive — the
    // top-forest invariant should make this hold by construction).
    for (k, &p) in post.iter().enumerate().skip(n - n_schur) {
        debug_assert_eq!(
            p, k,
            "schur_constrained_postorder violated tail identity at k={}",
            k
        );
    }

    // Step 5: compose perm₀ with the postorder.
    let perm: Vec<usize> = post.iter().map(|&p| initial_perm[p]).collect();
    let mut perm_inv = vec![0usize; n];
    for (new, &old) in perm.iter().enumerate() {
        perm_inv[old] = new;
    }

    // Tail-invariant assertion: this is the F3.2a contract.
    debug_assert_eq!(
        &perm[n - n_schur..],
        schur_indices,
        "Schur tail invariant violated"
    );

    // Step 6: re-permute and rebuild etree on the final pattern.
    let permuted_pattern = permute_pattern(&full_pattern, &perm);
    let final_parent: Vec<Option<usize>> = (0..n)
        .map(|new| {
            let old_initial = post[new];
            initial_etree.parent[old_initial].map(|old_par| post_inv[old_par])
        })
        .collect();
    let etree = EliminationTree {
        parent: final_parent,
        n,
    };

    // Step 7: column counts on the final pattern + etree.
    let col_counts = column_counts::column_counts_gnp(&permuted_pattern, &etree);
    let factor_nnz = column_counts::total_factor_nnz(&col_counts);

    // Step 8: supernode detection. Adjacency strategy only — Renumber
    // would re-postorder and break the tail invariant.
    let mut supernodes = supernode::find_supernodes(&etree, &col_counts, &effective_params);

    // Step 8b (F3.2b multi-supernode tail): force-merge any Schur-bearing
    // supernodes into a single tail supernode. This mirrors MUMPS's
    // HALO-SCHUR amalgamation (`PE[schur[i]] = -schur[0]`,
    // `ana_orderings.F:9187-9220`), where all Schur variables collapse
    // into one supervariable so the numeric stopping rule lives in one
    // place. feral's adjacency-only amalgamation (size_based with
    // nemin=32, trivial_chain) does not always merge the Schur tail —
    // when the Schur block is large or the row patterns of constituent
    // Schur cols differ enough, multiple supernodes carry Schur cols,
    // and the F3.2b numeric driver would reject. The merge here keeps
    // the design contract from `dev/research/schur-complement.md` D4
    // ("the only front with nvschur > 0 is the root") satisfied without
    // requiring a multi-supernode numeric path.
    //
    // Safety: the F3.2a postorder pins Schur cols to `[n - n_schur, n)`
    // and the supernode column ranges are contiguous in this numbering,
    // so the merged supernode covers the contiguous range
    // `[n - n_schur, n)` — preserving the find_supernodes contiguity
    // invariant downstream code relies on.
    merge_schur_tail_supernodes(&mut supernodes, n, n_schur)?;

    // Issue #55 Phase B2: assign per-supernode incoming-delay budget.
    // Runs after the Schur-tail merge so the surviving root supernode
    // gets a single budget computed from its post-merge subtree.
    supernode::assign_delayed_capacities(&mut supernodes);

    // Step 9: small-leaf grouping (consumed at numeric time only when
    // the small_leaf gate is On). Same as the standard pipeline.
    let (small_leaf_groups, snode_group) = small_leaf::group_small_leaves(
        &supernodes,
        &permuted_pattern,
        &effective_params.small_leaf,
        false,
    );

    // Step 10: contribution sizes + peak memory.
    let contrib_sizes: Vec<usize> = supernodes.iter().map(|s| s.contrib_size()).collect();
    let peak_contrib_bytes = compute_peak_contrib(&supernodes, &contrib_sizes);

    let factor_slack = 1.2;

    // Issue #125: static frontal row layout (numeric no-delay fast path).
    let (static_row_offsets, static_row_flat) =
        compute_static_row_indices(&supernodes, &permuted_pattern);

    let mut sym = SymbolicFactorization {
        n,
        perm,
        perm_inv,
        supernodes,
        factor_nnz_estimate: (factor_nnz as f64 * factor_slack) as usize,
        factor_slack,
        contrib_sizes,
        peak_contrib_bytes,
        factor_nnz: total_factor_nnz(&col_counts),
        pattern_nnz: permuted_pattern.row_idx.len(),
        analysis_peak_bytes: 3 * memory_model::pattern_bytes(&permuted_pattern)
            + memory_model::count_arrays(n)
            + n,
        small_leaf_groups,
        snode_group,
        static_row_offsets,
        static_row_flat,
        cached_mc64: None,
        resolved_method: OrderingMethod::Amd,
        resolved_amalgamation: effective_params.amalgamation_strategy,
        resolved_preprocess: OrderingPreprocess::None,
        is_schur_tail: Some(n_schur),
    };
    raise_to_finish_peak(&mut sym, &permuted_pattern);
    Ok(sym)
}

/// F3.2b helper: collapse all Schur-bearing supernodes (those whose
/// column range intersects `[n - n_schur, n)`) into a single tail
/// supernode. Mirrors MUMPS's HALO-SCHUR amalgamation
/// (`ana_orderings.F:9187-9220`).
///
/// Returns `InvalidInput` if the Schur-bearing supernodes are not
/// contiguous at the tail of the supernode list (would only arise from
/// a reducible matrix where the Schur set spans multiple etree roots —
/// not encountered in the KKT use cases this API targets).
fn merge_schur_tail_supernodes(
    supernodes: &mut Vec<Supernode>,
    n: usize,
    n_schur: usize,
) -> Result<(), FeralError> {
    let schur_lo = n - n_schur;

    // Step 0: split any supernode that straddles `schur_lo` into a
    // non-Schur half and a Schur half. This restores the invariant that
    // no supernode mixes eliminated-set columns with Schur-tail columns,
    // which the merge logic below assumes. The straddle case occurs
    // when adjacency-only amalgamation merges a small non-Schur
    // fundamental supernode into the first Schur fundamental supernode
    // via the size-based rule (both `< nemin`); without this split the
    // resulting compound supernode crosses `schur_lo` and the F3.2b
    // numeric driver would mis-locate the Schur columns.
    split_straddling_supernode(supernodes, schur_lo)?;

    // Identify Schur-bearing supernodes. Walk forward and find the
    // contiguous tail run; verify no Schur-bearing supernode lives
    // below that run (which would indicate a forest-structured Schur
    // set incompatible with F3.2a's postorder contract).
    let mut tail_start: Option<usize> = None;
    for (s, snode) in supernodes.iter().enumerate().rev() {
        let col_lo = snode.first_col;
        let col_hi = col_lo + snode.ncol();
        let intersects = col_hi > schur_lo && col_lo < n;
        if intersects {
            tail_start = Some(s);
        } else {
            // First non-Schur supernode walking back from the end
            // marks the boundary; nothing below should be Schur.
            break;
        }
    }
    // Verify nothing below `tail_start` is Schur-bearing (would imply
    // forest Schur structure).
    if let Some(start) = tail_start {
        for (s, snode) in supernodes.iter().enumerate().take(start) {
            let col_lo = snode.first_col;
            let col_hi = col_lo + snode.ncol();
            let intersects = col_hi > schur_lo && col_lo < n;
            if intersects {
                return Err(FeralError::InvalidInput(format!(
                    "Schur-bearing supernodes are not contiguous at the \
                     tail (snode {} bears Schur cols but lies below \
                     non-Schur supernode(s) preceding the tail run \
                     starting at index {}). This requires a forest- \
                     structured Schur set; see \
                     dev/research/schur-complement.md F3.2b.",
                    s, start
                )));
            }
        }
    }

    let Some(start) = tail_start else {
        return Err(FeralError::InvalidInput(
            "F3.2b merge: no Schur-bearing supernodes found despite \
             n_schur > 0 (symbolic invariant broken)"
                .to_string(),
        ));
    };
    if start == supernodes.len() - 1 {
        // Already a single Schur supernode at the tail — nothing to do.
        // Verify it covers the full Schur range.
        let last = &supernodes[start];
        let col_lo = last.first_col;
        let col_hi = col_lo + last.ncol();
        if col_lo > schur_lo || col_hi != n {
            return Err(FeralError::InvalidInput(format!(
                "F3.2b merge: single Schur supernode at index {} does not \
                 cover the full Schur tail [{}, {}) (covers [{}, {}))",
                start, schur_lo, n, col_lo, col_hi
            )));
        }
        return Ok(());
    }

    // Multi-supernode Schur tail: merge supernodes[start..] into one.
    // The merged supernode replaces supernodes[start] in place, and all
    // higher-indexed Schur supernodes are dropped from the list.
    //
    // Invariants on the merge set (verified):
    //   - Column ranges are contiguous and together cover [schur_lo, n).
    //   - Their union of children, minus the merge set itself, becomes
    //     the new merged supernode's children. (No merged supernode can
    //     be a child of another since they all bear Schur cols and the
    //     etree forces parent > child in the postordered numbering, but
    //     a child relationship would still place both in the merge set.)
    //   - nrow is bumped to cover the row pattern union; we use a
    //     conservative upper bound `(merged_first_col..n).len()` because
    //     all merged supernodes share rows in `[merged_first_col, n)`.
    let merged_first_col = supernodes[start].first_col;
    if merged_first_col != schur_lo {
        return Err(FeralError::InvalidInput(format!(
            "F3.2b merge: tail run starts at col {} but Schur tail \
             begins at {}",
            merged_first_col, schur_lo
        )));
    }

    // Verify contiguity of the column ranges.
    let mut expected = merged_first_col;
    for (s, snode) in supernodes.iter().enumerate().skip(start) {
        if snode.first_col != expected {
            return Err(FeralError::InvalidInput(format!(
                "F3.2b merge: supernode {} starts at col {} but expected {} \
                 (Schur supernode column ranges must be contiguous)",
                s, snode.first_col, expected
            )));
        }
        expected = snode.first_col + snode.ncol();
    }
    if expected != n {
        return Err(FeralError::InvalidInput(format!(
            "F3.2b merge: tail run ends at col {} but Schur tail ends at {}",
            expected, n
        )));
    }

    // Conservative nrow: max over merged supernodes of
    // `(s.first_col + s.nrow) - merged_first_col`. Each constituent
    // supernode's row pattern starts at its own first_col (in the
    // find_supernodes layout) and extends `nrow` rows. The merged
    // supernode starts at `merged_first_col`, so its row count must be
    // at least the largest constituent extent above `merged_first_col`.
    let mut merged_nrow = 0usize;
    let merge_indices: std::collections::HashSet<usize> = (start..supernodes.len()).collect();
    let mut merged_children: Vec<usize> = Vec::new();
    for snode in supernodes.iter().skip(start) {
        let extent = (snode.first_col + snode.nrow) - merged_first_col;
        if extent > merged_nrow {
            merged_nrow = extent;
        }
        for &c in &snode.children {
            if !merge_indices.contains(&c) {
                merged_children.push(c);
            }
        }
    }
    let merged_ncol = n_schur;
    if merged_nrow < merged_ncol {
        merged_nrow = merged_ncol;
    }

    // Replace supernodes[start] with the merged supernode and drop the
    // rest. Children indices in the surviving supernodes don't shift —
    // all merged supernodes are at the tail, so their indices were the
    // largest in the old list.
    supernodes[start] = Supernode {
        first_col: merged_first_col,
        ncol: merged_ncol,
        nrow: merged_nrow,
        children: merged_children,
        // B1: merged supernode inherits the unbounded sentinel; the
        // B2 capacity-estimate pass runs after all merges complete
        // so it sees the post-merge tree and assigns a single
        // estimate per surviving supernode.
        delayed_capacity: usize::MAX,
    };
    supernodes.truncate(start + 1);
    Ok(())
}

/// F3.2b helper: split a supernode that straddles the Schur boundary
/// (`first_col < schur_lo < first_col + ncol`) into a non-Schur half
/// `[first_col, schur_lo)` and a Schur half `[schur_lo, first_col + ncol)`.
/// The Schur half inherits the original supernode's etree-parent slot
/// (the topmost cols of the original); the non-Schur half becomes the
/// only child of the Schur half.
///
/// At most one straddler can exist after `find_supernodes` (column
/// ranges are disjoint), so we either split exactly one or no-op.
///
/// Re-indexing rule: the new Schur half is inserted at position `b + 1`
/// where `b` is the original index. Any reference to a child index `> b`
/// shifts to `+1`; any reference `== b` (i.e., a parent that listed the
/// original as a child) remaps to `b + 1` since the Schur half now
/// occupies the original's etree role.
fn split_straddling_supernode(
    supernodes: &mut Vec<Supernode>,
    schur_lo: usize,
) -> Result<(), FeralError> {
    let mut straddle_idx: Option<usize> = None;
    for (s, snode) in supernodes.iter().enumerate() {
        let lo = snode.first_col;
        let hi = lo + snode.ncol;
        if lo < schur_lo && hi > schur_lo {
            if straddle_idx.is_some() {
                return Err(FeralError::InvalidInput(format!(
                    "F3.2b split: multiple supernodes straddle schur_lo={} \
                     (impossible after find_supernodes — column ranges are disjoint)",
                    schur_lo
                )));
            }
            straddle_idx = Some(s);
        }
    }
    let Some(b) = straddle_idx else {
        return Ok(());
    };

    let original = supernodes[b].clone();
    let ncol_ns = schur_lo - original.first_col;
    let ncol_sc = original.ncol - ncol_ns;
    let nrow_total = original.nrow;

    // Rewrite all child references before insertion. Indices > b shift
    // up by one; index == b (the original) remaps to b + 1 (the Schur
    // half) since the Schur half occupies the original's parental
    // position in the etree.
    for snode in supernodes.iter_mut() {
        for c in snode.children.iter_mut() {
            if *c == b {
                *c = b + 1;
            } else if *c > b {
                *c += 1;
            }
        }
    }

    // Non-Schur half replaces the original at index b. It keeps the
    // original's children (etree-children all have indices < b, so they
    // are unaffected by the shift above and still point at the right
    // supernodes after the split). Row pattern stays full nrow_total
    // because the contribution block of the non-Schur half feeds into
    // the Schur half above it.
    let non_schur = Supernode {
        first_col: original.first_col,
        ncol: ncol_ns,
        nrow: nrow_total,
        children: original.children,
        // B1: inherit the unbounded sentinel. The split happens
        // before the B2 capacity-estimate pass, so the post-split
        // supernodes get their real estimates uniformly.
        delayed_capacity: usize::MAX,
    };
    let schur_half = Supernode {
        first_col: schur_lo,
        ncol: ncol_sc,
        nrow: nrow_total - ncol_ns,
        children: vec![b],
        delayed_capacity: usize::MAX,
    };
    supernodes[b] = non_schur;
    supernodes.insert(b + 1, schur_half);
    Ok(())
}

/// Entries of the packed lower triangle of supernode `s`'s contribution
/// block, given its front `order`.
fn packed_block(supernodes: &[Supernode], order: usize, s: usize) -> usize {
    let c = order.saturating_sub(supernodes[s].ncol());
    crate::dense::factor::packed_lower_len(c, c)
}

/// `EarlyAssembly::Auto` plans a parent only if its children's blocks add up
/// to this many times its front (issue #278). An accumulator costs its parent a
/// fixed amount of time and saves some per block added to it: on forests of
/// equal parents the two balance near 5, and from 8 up the factorization is
/// 5 to 19% faster (`dev/research/issue-278-automatic-wide-parents.md`).
pub(crate) const AUTO_LEAST_RATIO: usize = 8;

/// The position in supernode `p`'s `children` at which the sequential
/// numeric drivers open an accumulator for `p` under
/// `EarlyAssembly::WideParents` and, with a `least_ratio`, `Auto`: a buffer
/// in `p`'s frontal layout, over its static rows (`order(p)²` entries), into
/// which that child and the siblings held before it are extend-added, and
/// every later sibling as it is deposited, instead of every block being held until `p` is
/// assembled. `None` keeps the classic scheme. `order(s)` is supernode
/// `s`'s front order without delays. Also `None` if the blocks add up to
/// less than `least_ratio` times the accumulator; everything below holds for
/// each planned parent on its own, so whichever others are planned.
///
/// It is the first child `j` at which both hold, with `B(i)` the packed
/// block of child `i` and `A = order(p)²`:
///
/// - `Σ_{i≤j} B(i) > A`: the blocks held for `p` would outgrow its
///   accumulator, so from `j` on every moment holds less with it;
/// - `Σ_{i>j} B(i) ≥ A`: the blocks still to come are at least the
///   accumulator, so even the moment it opens (the accumulator, the
///   blocks held so far and the idle frontal pool, all live) holds no
///   more than the classic scheme holds when `p` is assembled (every
///   block, and the frontal pool grown to `p`'s front).
///
/// The drivers keep everything else as the classic scheme has it: the
/// frontal pool grows by one rule (`dense::matrix::grow_pooled_front`)
/// whether or not a front was an accumulator, and an absorbed block is
/// freed, not pooled. While `p`'s own front is factored the adopted
/// accumulator, the idle pool and the kernel's outputs (`L`, the
/// packed block: at most `A + O(order(p))` entries) are live together,
/// which the classic assembly moment (`≥ 2A` of blocks) covers to within
/// `O(order(p))` words. So the plan's peak live heap is the classic
/// scheme's plus its bookkeeping (a few words per planned parent, for the
/// length of a factorization), a scratch map of one block's rows and those
/// `O(order)` words; delayed pivots only enlarge the classic scheme's
/// blocks. A parent whose children's blocks add up to less than `2A`
/// stays classic. Time is not bounded by construction: the same
/// extend-adds, one per child cell, plus `O(A)` to lay out the
/// accumulator and a binary search per block row to place it
/// (`numeric::contrib`).
pub(crate) fn accumulate_from(
    supernodes: &[Supernode],
    order: impl Fn(usize) -> usize,
    p: usize,
    least_ratio: usize,
) -> Option<usize> {
    let n = order(p);
    let accumulator = n.checked_mul(n)?;
    if accumulator == 0 {
        return None;
    }
    let children = &supernodes[p].children;
    let block = |&c: &usize| packed_block(supernodes, order(c), c);
    let total = children
        .iter()
        .map(block)
        .fold(0usize, usize::saturating_add);
    if total < accumulator.saturating_mul(least_ratio) {
        return None;
    }
    let mut held = 0usize;
    children.iter().map(block).position(|b| {
        held = held.saturating_add(b);
        held > accumulator && total - held >= accumulator
    })
}

/// Compute the peak contribution pool size needed during postorder traversal.
///
/// At any point during traversal, the live contribution blocks are those
/// of nodes that have been factored but whose contribution has not yet
/// been assembled into their parent. In serial postorder, a node's
/// contribution is consumed when its parent is factored.
fn compute_peak_contrib(supernodes: &[Supernode], contrib_sizes: &[usize]) -> usize {
    let n_snodes = supernodes.len();
    if n_snodes == 0 {
        return 0;
    }

    // Simulate the postorder traversal:
    // - When we process supernode k: allocate contrib[k], free contrib[child] for each child
    // - Track peak allocation
    let mut live = vec![false; n_snodes];
    let mut current_size = 0usize;
    let mut peak = 0usize;

    for k in 0..n_snodes {
        // Allocate this node's contribution block
        current_size += contrib_sizes[k];
        live[k] = true;

        if current_size > peak {
            peak = current_size;
        }

        // Free children's contribution blocks (they've been assembled)
        for &child in &supernodes[k].children {
            if live[child] {
                current_size -= contrib_sizes[child];
                live[child] = false;
            }
        }
    }

    peak * std::mem::size_of::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small tridiagonal SPD matrix for the finish-count probes.
    fn tridiag(n: usize) -> CscMatrix {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(4.0);
            if i + 1 < n {
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
        }
        CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("tridiag")
    }

    /// Issue #127: the preprocess-`Auto` race finishes exactly one prefix
    /// (the winner), never the losing arm.
    #[test]
    fn finish_runs_once_under_preprocess_auto() {
        let m = tridiag(40);
        // Default params → `Auto` preprocess, `Auto` (non-race) method.
        FINISH_RUNS.with(|c| c.set(0));
        let _ = symbolic_factorize(&m, &SupernodeParams::default()).expect("factor");
        assert_eq!(
            FINISH_RUNS.with(|c| c.get()),
            1,
            "preprocess-Auto must finish exactly one prefix",
        );
    }

    /// Issue #127: `AutoRace` finishes exactly one prefix regardless of the
    /// candidate count (4 ordering candidates × up to 2 preprocess arms).
    #[test]
    fn finish_runs_once_under_autorace() {
        let m = tridiag(40);
        let params = SupernodeParams::default();
        FINISH_RUNS.with(|c| c.set(0));
        let _ = symbolic_factorize_with_method(&m, &params, OrderingMethod::AutoRace)
            .expect("autorace");
        assert_eq!(
            FINISH_RUNS.with(|c| c.get()),
            1,
            "AutoRace must finish exactly one prefix (the winner)",
        );
    }

    /// A small saddle-point KKT `[[I, Aᵀ], [A, 0]]` whose zero (2,2) block
    /// forces MC64 to match off-diagonal pairs, so `LdltCompress` really
    /// compresses (ncmp < n) and the preprocess-`Auto` predicate picks it
    /// (every lower-triangle column has ≤ 2 entries). Constraint `j` couples
    /// variables `2j`, `2j + 1` and (when present) `2j + 2`.
    fn saddle_kkt(m: usize) -> CscMatrix {
        let nv = 2 * m + 1;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..nv {
            rows.push(i);
            cols.push(i);
            vals.push(1.0 + i as f64 * 1e-3);
        }
        for j in 0..m {
            for (k, v) in [(2 * j, 1.0), (2 * j + 1, -2.0), (2 * j + 2, 0.5)] {
                rows.push(nv + j);
                cols.push(k);
                vals.push(v);
            }
        }
        CscMatrix::from_triplets(nv + m, &rows, &cols, &vals).expect("saddle_kkt")
    }

    /// Issue #248: one race computes the MC64 matching once, however many
    /// arms take the `LdltCompress` path (before: once per arm).
    #[test]
    fn autorace_computes_mc64_once_per_race() {
        let m = saddle_kkt(100);
        assert_eq!(
            pick_ordering_preprocess(&m),
            OrderingPreprocess::LdltCompress,
            "fixture must exercise the LdltCompress arm",
        );
        let params = SupernodeParams::default();
        for cands in [RACE_CANDIDATES, RACE_CANDIDATES_LARGE] {
            MEMO_MC64_RUNS.with(|c| c.set(0));
            symbolic_factorize_race_over(&m, &params, cands).expect("race");
            assert_eq!(
                MEMO_MC64_RUNS.with(|c| c.get()),
                1,
                "{cands:?}: MC64 must run once per race",
            );
        }
    }

    /// Issue #248: sharing the matching leaves the selection bit-identical.
    /// Oracle: each candidate factorized on its own (its own matching, the
    /// pre-#248 behaviour), then the smallest `factor_nnz_estimate` with
    /// first-wins on ties — the race's documented rule.
    #[test]
    fn autorace_shared_mc64_selection_matches_independent_arms() {
        for m in [saddle_kkt(100), saddle_kkt(257), tridiag(300)] {
            let params = SupernodeParams::default();
            for cands in [RACE_CANDIDATES, RACE_CANDIDATES_LARGE] {
                let raced = symbolic_factorize_race_over(&m, &params, cands).expect("race");
                let mut best: Option<SymbolicFactorization> = None;
                for c in cands {
                    let s = symbolic_factorize_with_method(&m, &params, c.clone())
                        .expect("independent arm");
                    if best
                        .as_ref()
                        .map(|b| s.factor_nnz_estimate < b.factor_nnz_estimate)
                        .unwrap_or(true)
                    {
                        best = Some(s);
                    }
                }
                let best = best.expect("at least one arm");
                assert_eq!(raced.perm, best.perm, "n={} {cands:?}", m.n);
                assert_eq!(raced.factor_nnz_estimate, best.factor_nnz_estimate);
                assert_eq!(raced.supernodes.len(), best.supernodes.len());
            }
        }
    }

    /// Issue #246 step 3: `max_factor_bytes` check 1 fires on the prefix,
    /// before the finish. Oracle (hand arithmetic): a path graph has no
    /// fill under any ordering, so Σ colcount = 2n − 1 = 19 for n = 10,
    /// `factor_nnz_estimate = floor(19 · 1.2) = 22`, factor bytes = 176.
    #[test]
    fn max_factor_bytes_check1_fires_before_finish() {
        let m = tridiag(10);
        for method in [
            OrderingMethod::Amd,
            OrderingMethod::Amf,
            OrderingMethod::AutoRace,
        ] {
            let params = SupernodeParams {
                max_factor_bytes: Some(175),
                ..Default::default()
            };
            FINISH_RUNS.with(|c| c.set(0));
            match symbolic_factorize_with_method(&m, &params, method.clone()) {
                Err(FeralError::MemoryBudgetExceeded {
                    predicted_bytes,
                    budget_bytes,
                    stage,
                }) => {
                    assert_eq!(predicted_bytes, 176, "{method:?}");
                    assert_eq!(budget_bytes, 175, "{method:?}");
                    assert_eq!(stage, "factor", "{method:?}");
                }
                other => panic!("{method:?}: expected MemoryBudgetExceeded, got {other:?}"),
            }
            assert_eq!(
                FINISH_RUNS.with(|c| c.get()),
                0,
                "{method:?}: check 1 must reject before symbolic_finish runs"
            );
        }
    }

    /// Issue #246 step 3: a budget at exactly the factor bytes passes
    /// check 1; `None` and `usize::MAX` leave the analysis unchanged.
    #[test]
    fn max_factor_bytes_generous_budget_is_a_no_op() {
        let m = tridiag(10);
        let base =
            symbolic_factorize_with_method(&m, &SupernodeParams::default(), OrderingMethod::Amd)
                .expect("unbudgeted");
        let w = base.work_estimate();
        assert_eq!(w.factor_bytes, 176, "hand oracle: 22 slacked entries x 8 B");
        for budget in [Some(usize::MAX), Some(w.peak_bytes)] {
            let params = SupernodeParams {
                max_factor_bytes: budget,
                ..Default::default()
            };
            let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::Amd)
                .expect("within budget");
            assert_eq!(sym.perm, base.perm);
            assert_eq!(sym.work_estimate(), w);
        }
    }

    /// Issue #246 step 3: check 2 compares the full predicted peak
    /// (factor + contribution blocks). With `nemin = 1` every column of a
    /// path is its own supernode and passes a 1x1 contribution block up,
    /// so `peak_bytes > factor_bytes`; a budget equal to `factor_bytes`
    /// passes check 1 and must fail check 2.
    #[test]
    fn max_factor_bytes_check2_uses_peak_bytes() {
        let m = tridiag(10);
        let p0 = SupernodeParams {
            nemin: 1,
            ..Default::default()
        };
        let w = symbolic_factorize_with_method(&m, &p0, OrderingMethod::Amd)
            .expect("unbudgeted")
            .work_estimate();
        assert!(
            w.peak_bytes > w.factor_bytes,
            "fixture must have a contribution block: {w:?}"
        );
        let params = SupernodeParams {
            max_factor_bytes: Some(w.factor_bytes),
            ..p0
        };
        match symbolic_factorize_with_method(&m, &params, OrderingMethod::Amd) {
            Err(FeralError::MemoryBudgetExceeded {
                predicted_bytes,
                budget_bytes,
                stage,
            }) => {
                assert_eq!(predicted_bytes, w.peak_bytes);
                assert_eq!(budget_bytes, w.factor_bytes);
                assert_eq!(stage, "peak");
            }
            other => panic!("expected a peak-stage MemoryBudgetExceeded, got {other:?}"),
        }
    }

    /// Issue #246 / PR #247 review: an already-expired interrupt stops the
    /// symbolic phase before any result, for every ordering method, both
    /// races and the forced-LdltCompress (MC64) path, and never reaches the
    /// finish.
    #[test]
    fn expired_interrupt_stops_every_method_before_finish() {
        use crate::Interrupt;
        let m = tridiag(400);
        let expired = Interrupt::at(std::time::Instant::now() - std::time::Duration::from_secs(1));
        let methods = [
            OrderingMethod::Amd,
            OrderingMethod::Amf,
            OrderingMethod::MetisND,
            OrderingMethod::ScotchND,
            OrderingMethod::KahipND,
            OrderingMethod::Auto,
            OrderingMethod::AutoRace,
        ];
        for pre in [
            OrderingPreprocess::None,
            OrderingPreprocess::LdltCompress,
            OrderingPreprocess::Auto,
        ] {
            for method in methods.iter() {
                let params = SupernodeParams {
                    preprocess: pre,
                    interrupt: Some(expired.clone()),
                    ..Default::default()
                };
                FINISH_RUNS.with(|c| c.set(0));
                match symbolic_factorize_with_method(&m, &params, method.clone()) {
                    Err(FeralError::Interrupted { .. }) => {}
                    other => panic!("{method:?}/{pre:?}: expected Interrupted, got {other:?}"),
                }
                assert_eq!(FINISH_RUNS.with(|c| c.get()), 0, "{method:?}/{pre:?}");
            }
        }
        // No interrupt, and an inert one, change nothing.
        let base =
            symbolic_factorize_with_method(&m, &SupernodeParams::default(), OrderingMethod::Auto)
                .expect("base");
        let params = SupernodeParams {
            interrupt: Some(Interrupt::after(std::time::Duration::from_secs(3600))),
            ..Default::default()
        };
        let far = symbolic_factorize_with_method(&m, &params, OrderingMethod::Auto).expect("far");
        assert_eq!(far.perm, base.perm);
        assert_eq!(far.work_estimate(), base.work_estimate());
    }

    /// Issue #246 / PR #247 review: AutoRace widens only at n >= 1M.
    #[test]
    fn race_candidates_widen_only_at_large_n() {
        assert_eq!(race_candidates(0), RACE_CANDIDATES);
        assert_eq!(race_candidates(RACE_LARGE_N - 1), RACE_CANDIDATES);
        assert_eq!(
            race_candidates(RACE_LARGE_N),
            &[
                OrderingMethod::Amd,
                OrderingMethod::MetisND,
                OrderingMethod::ScotchND,
                OrderingMethod::Amf
            ]
        );
        // The small set is a prefix of the large one, so ties at large n
        // still resolve the way they did before widening.
        assert_eq!(
            &RACE_CANDIDATES_LARGE[..RACE_CANDIDATES.len()],
            RACE_CANDIDATES
        );
    }

    #[test]
    fn test_symbolic_factorize_basic() {
        // Simple tridiagonal
        let m =
            CscMatrix::from_triplets(4, &[0, 1, 1, 2, 2, 3, 3], &[0, 0, 1, 1, 2, 2, 3], &[1.0; 7])
                .unwrap();

        let params = SupernodeParams {
            nemin: 32,
            ..Default::default()
        };
        let sym = symbolic_factorize(&m, &params).unwrap();

        assert_eq!(sym.n, 4);
        assert_eq!(sym.perm.len(), 4);
        assert_eq!(sym.perm_inv.len(), 4);

        // Permutation should be valid
        let mut sorted_perm = sym.perm.clone();
        sorted_perm.sort();
        assert_eq!(sorted_perm, vec![0, 1, 2, 3]);

        // Factor NNZ estimate should be >= actual NNZ
        assert!(sym.factor_nnz_estimate > 0);

        // Total supernode columns = n
        let total_cols: usize = sym.supernodes.iter().map(|s| s.ncol()).sum();
        assert_eq!(total_cols, 4);
    }

    #[test]
    fn autorace_does_not_quadruple_symbolic_profiler_stages() {
        // S7 (repo-review-2026-06-09.md): AutoRace runs every
        // RACE_CANDIDATE against the *same* profiler Arc. Because
        // `SymbolicProfiler::record` appends and `set_total` overwrites,
        // the shared profiler ends with one full stage list per candidate
        // (~4x) measured against a single candidate's total. That yields
        // duplicate stage names and a spurious "stage sum exceeds total"
        // warning, and percentages that sum past 100%. The fix isolates
        // each candidate's profiler and copies only the winner's run into
        // the caller's shared profiler.
        let n = 16;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for j in 0..n {
            rows.push(j);
            cols.push(j);
            vals.push(2.0);
            if j + 1 < n {
                rows.push(j + 1);
                cols.push(j);
                vals.push(-1.0);
            }
        }
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();

        let prof = std::sync::Arc::new(std::sync::Mutex::new(SymbolicProfiler::new()));
        let params = SupernodeParams {
            symbolic_profiler: Some(prof.clone()),
            ..Default::default()
        };
        let _ = symbolic_factorize_with_method(&m, &params, OrderingMethod::AutoRace).unwrap();

        let report = prof.lock().unwrap().report();

        // Timing-independent invariant: the shared profiler must reflect
        // exactly one ordering run, so each instrumented stage name must
        // appear at most once. Pre-fix, ~RACE_CANDIDATES.len() copies of
        // each common-path stage are present regardless of how fast the
        // machine is (record() pushes even for 0 µs samples).
        let mut seen = std::collections::HashSet::new();
        for s in &report.stages {
            assert!(
                seen.insert(s.name),
                "stage '{}' recorded more than once — AutoRace leaked {} candidates' \
                 stages into the shared profiler (stages: {:?})",
                s.name,
                RACE_CANDIDATES.len(),
                report.stages.iter().map(|s| s.name).collect::<Vec<_>>(),
            );
        }
        // The stage-sum-exceeds-total warning must not fire for a single
        // ordering run.
        assert!(
            report.validation_warnings.is_empty(),
            "spurious profiler warnings: {:?}",
            report.validation_warnings
        );
    }

    #[test]
    fn test_symbolic_factorize_dense() {
        let m = CscMatrix::from_triplets(3, &[0, 1, 2, 1, 2, 2], &[0, 0, 0, 1, 1, 2], &[1.0; 6])
            .unwrap();

        let params = SupernodeParams {
            nemin: 1,
            ..Default::default()
        };
        let sym = symbolic_factorize(&m, &params).unwrap();

        // For a dense matrix, factor NNZ = n*(n+1)/2 = 6
        assert!(sym.factor_nnz_estimate >= 6);
    }

    #[test]
    fn test_symbolic_factorize_kkt() {
        // Small KKT matrix
        let m = CscMatrix::from_triplets(
            3,
            &[0, 1, 2, 2, 2],
            &[0, 1, 0, 1, 2],
            &[2.0, 3.0, 1.0, 1.0, -1e-8],
        )
        .unwrap();

        let params = SupernodeParams::default();
        let sym = symbolic_factorize(&m, &params).unwrap();

        assert_eq!(sym.n, 3);
        let total_cols: usize = sym.supernodes.iter().map(|s| s.ncol()).sum();
        assert_eq!(total_cols, 3);
    }

    #[test]
    fn test_perm_inverse_consistency() {
        let m = CscMatrix::from_triplets(
            5,
            &[0, 1, 2, 3, 4, 1, 2, 3, 4],
            &[0, 0, 0, 0, 0, 1, 2, 3, 4],
            &[1.0; 9],
        )
        .unwrap();

        let params = SupernodeParams::default();
        let sym = symbolic_factorize(&m, &params).unwrap();

        // perm and perm_inv are inverses
        for i in 0..5 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
            assert_eq!(sym.perm_inv[sym.perm[i]], i);
        }
    }

    /// A star of `leaves` one-column leaves, each passing a block of
    /// order 4 (10 packed entries) to a root front of order 4 (an
    /// accumulator of 16 entries). Front orders are passed explicitly.
    fn star_tree(leaves: usize) -> (Vec<Supernode>, Vec<usize>) {
        let node = |first_col, ncol, children| Supernode {
            first_col,
            ncol,
            nrow: 0,
            children,
            delayed_capacity: usize::MAX,
        };
        let mut tree: Vec<Supernode> = (0..leaves).map(|i| node(i, 1, Vec::new())).collect();
        tree.push(node(leaves, 4, (0..leaves).collect()));
        let mut order = vec![5; leaves];
        order.push(4);
        (tree, order)
    }

    /// The plan opens where the held blocks outgrow the accumulator and
    /// the blocks still to come are at least the accumulator, and not at
    /// all when no such child exists.
    #[test]
    fn accumulator_plan_on_a_star() {
        let (five, order5) = star_tree(5);
        // Held 10, 20 > 16 at child 1; still to come 30 >= 16. With the
        // accumulator open, at most 36 entries are live (leaves 0 and 1
        // held, the accumulator); the classic scheme holds all 50.
        assert_eq!(accumulate_from(&five, |s| order5[s], 5, 0), Some(1));

        let (three, order3) = star_tree(3);
        // Held 20 > 16 at child 1, but only 10 still to come: classic.
        assert_eq!(accumulate_from(&three, |s| order3[s], 3, 0), None);
    }

    /// With a least ratio of 8 the blocks must reach 8 * 16 = 128 entries:
    /// 12 leaves pass up 120, 13 pass up 130. The opening child is the same.
    #[test]
    fn accumulator_plan_needs_the_least_ratio() {
        let (twelve, order12) = star_tree(12);
        assert_eq!(accumulate_from(&twelve, |s| order12[s], 12, 0), Some(1));
        assert_eq!(accumulate_from(&twelve, |s| order12[s], 12, 8), None);
        let (thirteen, order13) = star_tree(13);
        assert_eq!(accumulate_from(&thirteen, |s| order13[s], 13, 8), Some(1));
    }

    #[test]
    fn test_contrib_sizes_nonnegative() {
        let m = CscMatrix::from_triplets(
            5,
            &[0, 1, 2, 3, 4, 1, 2, 3, 4],
            &[0, 0, 0, 0, 0, 1, 2, 3, 4],
            &[1.0; 9],
        )
        .unwrap();

        let params = SupernodeParams {
            nemin: 1,
            ..Default::default()
        };
        let sym = symbolic_factorize(&m, &params).unwrap();

        for &cs in &sym.contrib_sizes {
            // Contribution sizes should be non-negative (they're usize, always >= 0)
            // and for the root node it should be 0
            assert!(cs < 100000, "unreasonable contrib size: {}", cs);
        }

        // Root supernode should have 0 contribution block
        if let Some(last) = sym.supernodes.last() {
            assert_eq!(
                last.contrib_size(),
                0,
                "root should have no contribution block"
            );
        }
    }

    fn small_grid_5x5() -> CscMatrix {
        // 5x5 grid graph stored as CscMatrix (full symmetric, lower
        // triangle only). Used as a structurally non-trivial test
        // case where AMD, METIS, and SCOTCH all produce permutations
        // and the downstream pipeline must accept any of them.
        let m = 5;
        let n = 5;
        let idx = |r: usize, c: usize| r * n + c;
        let mut rows: Vec<usize> = Vec::new();
        let mut cols: Vec<usize> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        for r in 0..m {
            for c in 0..n {
                let k = idx(r, c);
                rows.push(k);
                cols.push(k);
                vals.push(4.0);
                if r + 1 < m {
                    rows.push(idx(r + 1, c));
                    cols.push(k);
                    vals.push(-1.0);
                }
                if c + 1 < n {
                    rows.push(idx(r, c + 1));
                    cols.push(k);
                    vals.push(-1.0);
                }
            }
        }
        CscMatrix::from_triplets(m * n, &rows, &cols, &vals).unwrap()
    }

    #[test]
    fn symbolic_factorize_amf_produces_valid_perm() {
        // Phase D wire-up smoke test: OrderingMethod::Amf must
        // produce a valid permutation through the full symbolic
        // pipeline (postorder composition, etree, column counts,
        // supernodes). This pins the dispatch wiring; bit-parity vs
        // MUMPS HAMF4 is the job of tests/amf_corpus_oracle.rs.
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::Amf).unwrap();
        assert_eq!(sym.n, 25);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..25).collect::<Vec<_>>(), "perm is a bijection");
        for i in 0..25 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
        }
        assert_eq!(sym.resolved_method, OrderingMethod::Amf);
    }

    #[test]
    fn symbolic_factorize_metis_produces_valid_perm() {
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::MetisND).unwrap();
        assert_eq!(sym.n, 25);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..25).collect::<Vec<_>>(), "perm is a bijection");
        for i in 0..25 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
        }
    }

    #[test]
    fn symbolic_factorize_scotch_produces_valid_perm() {
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::ScotchND).unwrap();
        assert_eq!(sym.n, 25);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..25).collect::<Vec<_>>(), "perm is a bijection");
        for i in 0..25 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
        }
    }

    #[test]
    fn symbolic_factorize_kahip_produces_valid_perm() {
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::KahipND).unwrap();
        assert_eq!(sym.n, 25);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..25).collect::<Vec<_>>(), "perm is a bijection");
        for i in 0..25 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
        }
    }

    #[test]
    fn symbolic_factorize_external_produces_valid_perm() {
        // Issue #107: a caller-supplied permutation must flow through the
        // full pipeline (postorder composition, etree, column counts,
        // supernodes) and yield a valid bijection perm, and must force
        // `OrderingPreprocess::None` even though the default params request
        // `Auto`.
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        assert_eq!(params.preprocess, OrderingPreprocess::Auto);
        // A non-identity valid permutation (reverse).
        let rev: Vec<usize> = (0..25).rev().collect();
        let sym =
            symbolic_factorize_with_method(&m, &params, OrderingMethod::External(rev)).unwrap();
        assert_eq!(sym.n, 25);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..25).collect::<Vec<_>>(), "perm is a bijection");
        for i in 0..25 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
        }
        assert!(matches!(sym.resolved_method, OrderingMethod::External(_)));
        assert_eq!(
            sym.resolved_preprocess,
            OrderingPreprocess::None,
            "External must force preprocess None"
        );
    }

    #[test]
    fn external_perm_validation_rejects_bad_input() {
        // Length mismatch, out-of-range, and duplicate are all InvalidInput.
        assert!(validate_external_perm(&[0, 1], 3).is_err());
        assert!(validate_external_perm(&[0, 1, 3], 3).is_err());
        assert!(validate_external_perm(&[0, 1, 1], 3).is_err());
        // A valid bijection passes.
        assert!(validate_external_perm(&[2, 0, 1], 3).is_ok());
        assert!(validate_external_perm(&[], 0).is_ok());
    }

    #[test]
    fn ordering_method_external_debug_is_compact() {
        // The hand-written Debug must not dump the whole permutation.
        let m = OrderingMethod::External(vec![0; 1000]);
        assert_eq!(format!("{:?}", m), "External { len: 1000 }");
        // Unit variants still print their bare name.
        assert_eq!(format!("{:?}", OrderingMethod::Amd), "Amd");
    }

    #[test]
    fn symbolic_factorize_auto_produces_valid_perm() {
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::Auto).unwrap();
        assert_eq!(sym.n, 25);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..25).collect::<Vec<_>>(), "perm is a bijection");
        for i in 0..25 {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
        }
    }

    #[test]
    fn choose_adaptive_rules() {
        // Pattern helper: diagonal pattern with n cols, nnz = density*n.
        fn pat_bufs(n: usize, avg_deg: usize) -> (Vec<usize>, Vec<usize>) {
            let total = n * avg_deg.max(1);
            let mut col_ptr = Vec::with_capacity(n + 1);
            let mut row_idx = Vec::with_capacity(total);
            let per = avg_deg.max(1);
            for j in 0..n {
                col_ptr.push(row_idx.len());
                for t in 0..per {
                    row_idx.push((j + t) % n.max(1));
                }
            }
            col_ptr.push(row_idx.len());
            (col_ptr, row_idx)
        }
        // Very-large-and-sparse (n > 100_000, avg_deg < 5.0) → AMF.
        // Issue #50 swap (2026-05-23) made this ScotchND → AMD; issue
        // #246 made it AMD → AMF. See choose_adaptive's doc comment.
        let (cp, ri) = pat_bufs(200_000, 3);
        let p = CscPattern {
            n: 200_000,
            col_ptr: cp,
            row_idx: ri,
        };
        assert_eq!(
            choose_adaptive(&p, OrderingMethod::Auto),
            OrderingMethod::Amf
        );
        // Small-and-sparse (n<10_000, avg_deg<15) → delegates to
        // pick_default_method, which routes n≤10_000 to AMF. The F11
        // follow-up to issue #50 (2026-05-23) deleted the previous
        // small-and-sparse KahipND branch after the 838-matrix
        // inventory showed AMF aggregate fill 0.870× AMD vs KahipND
        // 0.984× and AMF aggregate time 0.832× AMD vs KahipND 0.990×
        // on that population; KahipND won only 16/838 matrices (1.9%)
        // vs AMF's 169/838 (20.2%). See choose_adaptive's doc comment
        // and dev/research/issue-50-metisnd-symbolic-cost.md §F12.
        let (cp, ri) = pat_bufs(500, 6);
        let p = CscPattern {
            n: 500,
            col_ptr: cp,
            row_idx: ri,
        };
        assert_eq!(
            choose_adaptive(&p, OrderingMethod::Auto),
            OrderingMethod::Amf
        );
        // Thin-large band (issue #67): n in (10_000, 100_000] that the
        // size rule would send to MetisND is overridden to AMF. The corpus
        // A/B (dev/research/issue-67-thin-large-ordering.md) found AMF wins
        // or ties MetisND on factor+solve across this whole band. Here
        // (n=50_000, avg_deg=20, uniform → not arrow) → AMF.
        let (cp, ri) = pat_bufs(50_000, 20);
        let p = CscPattern {
            n: 50_000,
            col_ptr: cp,
            row_idx: ri,
        };
        assert_eq!(
            choose_adaptive(&p, OrderingMethod::Auto),
            OrderingMethod::Amf
        );
        // Large-dense (n > 100_000, avg_deg >= 5, non-arrow) now also routes
        // to AMF (issue #73): the real factor+solve A/B found AMF wins on
        // every measured matrix in this regime, so the would-be-MetisND
        // decision is overridden to AMF at every n. The avg_deg < 5 catch (AMF since #246)
        // catch fires first and is unaffected. (n=150_000, avg_deg=10, uniform
        // → not arrow.)
        let (cp, ri) = pat_bufs(150_000, 10);
        let p = CscPattern {
            n: 150_000,
            col_ptr: cp,
            row_idx: ri,
        };
        assert_eq!(
            choose_adaptive(&p, OrderingMethod::Auto),
            OrderingMethod::Amf
        );
        // Non-Auto passes through.
        let (cp, ri) = pat_bufs(500, 6);
        let p = CscPattern {
            n: 500,
            col_ptr: cp,
            row_idx: ri,
        };
        assert_eq!(
            choose_adaptive(&p, OrderingMethod::MetisND),
            OrderingMethod::MetisND
        );
    }

    /// Build a synthetic full-symmetric `CscPattern` with a prescribed
    /// per-column degree distribution. Connectivity is irrelevant to the
    /// degree-only arrow predicate, so row indices are filled with valid
    /// in-range values without forming a true symmetric pattern.
    fn pattern_with_degrees(degrees: &[usize]) -> CscPattern {
        let n = degrees.len();
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        for (j, &d) in degrees.iter().enumerate() {
            col_ptr.push(row_idx.len());
            for t in 0..d {
                row_idx.push((j + t) % n.max(1));
            }
        }
        col_ptr.push(row_idx.len());
        CscPattern {
            n,
            col_ptr,
            row_idx,
        }
    }

    #[test]
    fn is_arrow_bordered_fires_on_synthetic_arrow() {
        // Issue #64: a small set of very-high-degree border columns
        // carrying a large nnz share = arrow. 11_900 body columns of
        // degree 6 (71_400 nnz) + 100 border columns of degree 600
        // (60_000 nnz). avg_deg≈10.95, heavy_thr=max(64,88)=88; border
        // exceeds it. heavy_count=100 (0.83% of n < 5%); heavy_nnz share
        // 60_000/131_400 = 45.7% >= 20% → arrow.
        let mut degrees = vec![6usize; 11_900];
        degrees.extend(std::iter::repeat_n(600usize, 100));
        let pat = pattern_with_degrees(&degrees);
        assert!(is_arrow_bordered(&pat), "r05-shaped arrow must be detected");
    }

    #[test]
    fn is_arrow_bordered_rejects_uniform_sparse() {
        // Uniformly thin (PoissonControl / powerflow22 / bratu3d shape):
        // no column exceeds heavy_thr → not an arrow.
        let pat = pattern_with_degrees(&vec![8usize; 12_000]);
        assert!(
            !is_arrow_bordered(&pat),
            "uniform-sparse pattern must not be flagged as arrow"
        );
    }

    #[test]
    fn is_arrow_bordered_rejects_many_hubs() {
        // Exercises the count guard: 1000 columns of degree 1000 (10% of
        // n) carry 99% of the nnz, but a heavy set this large is not a
        // thin border — nested dissection is not obviously wrong, so the
        // arrow override must NOT fire. heavy_count=1000 = 10% > 5%.
        let mut degrees = vec![1000usize; 1000];
        degrees.extend(std::iter::repeat_n(1usize, 9000));
        let pat = pattern_with_degrees(&degrees);
        assert!(
            !is_arrow_bordered(&pat),
            "a large heavy set (10% of n) must be rejected by the count guard"
        );
    }

    #[test]
    fn is_arrow_bordered_rejects_low_nnz_share_border() {
        // bcsstk38 shape: 2 very-high-degree columns but they carry a
        // tiny nnz share (0.3%). The share guard rejects it. n must be
        // small enough that 2 cols < 5%, which is always true here.
        let mut degrees = vec![44usize; 8030];
        degrees.extend([614usize, 614usize]);
        let pat = pattern_with_degrees(&degrees);
        // heavy_thr = max(64, 8*~44) = ~355; the two 614-degree columns
        // are heavy but carry 1228 of ~354_548 nnz = 0.35% << 20%.
        assert!(
            !is_arrow_bordered(&pat),
            "a heavy set carrying a tiny nnz share must be rejected by the share guard"
        );
    }

    #[test]
    fn choose_adaptive_routes_arrow_to_amf() {
        // Issue #64: an arrow pattern with n>10_000 (which would
        // otherwise route to MetisND via pick_default_method) must be
        // overridden to Amf. Mirror the synthetic-arrow degree shape.
        let mut degrees = vec![6usize; 11_900];
        degrees.extend(std::iter::repeat_n(600usize, 100));
        let pat = pattern_with_degrees(&degrees);
        assert_eq!(
            choose_adaptive(&pat, OrderingMethod::Auto),
            OrderingMethod::Amf,
            "arrow/bordered pattern (n>10_000) must route to Amf, not MetisND"
        );
        // A uniform large-dense pattern (n > 100_000, avg_deg >= 5,
        // non-arrow) now routes to AMF via the #73 thin-large catch (the
        // would-be-MetisND decision is overridden to AMF at every n). This
        // does not exercise the arrow catch — the point is only that a
        // non-arrow shape still lands on AMF, just through #73 rather than
        // #64.
        let uniform = pattern_with_degrees(&vec![16usize; 120_000]);
        assert_eq!(
            choose_adaptive(&uniform, OrderingMethod::Auto),
            OrderingMethod::Amf,
            "uniform large-dense non-arrow pattern routes to AMF via the #73 catch"
        );
        // The arrow override must NOT fire below the size floor: a small
        // arrow already routes to Amf via the n<=10_000 rule, but assert
        // the override doesn't accidentally change a non-MetisND base.
        let mut small_arrow = vec![6usize; 4900];
        small_arrow.extend(std::iter::repeat_n(600usize, 100));
        let small = pattern_with_degrees(&small_arrow);
        assert_eq!(
            choose_adaptive(&small, OrderingMethod::Auto),
            OrderingMethod::Amf
        );
    }

    #[test]
    fn symbolic_factorize_default_uses_amf_for_small_matrices() {
        // Per Phase D of dev/plans/amf-clean-room.md: small matrices
        // (n <= 10_000) default to AMF, mirroring MUMPS's
        // ana_set_ordering.F rule for SYM=2 N≤10000.
        let m = small_grid_5x5();
        let params = SupernodeParams::default();
        let a = symbolic_factorize(&m, &params).unwrap();
        let b = symbolic_factorize_with_method(&m, &params, OrderingMethod::Amf).unwrap();
        assert_eq!(
            a.perm, b.perm,
            "symbolic_factorize on small dense matrices must equal \
             symbolic_factorize_with_method(Amf)"
        );
        assert_eq!(a.factor_nnz_estimate, b.factor_nnz_estimate);
        assert_eq!(a.resolved_method, OrderingMethod::Amf);
    }

    #[test]
    fn pick_default_method_rules() {
        // Issue #50 (2026-05-23): the bordered-KKT and chain-pattern
        // catches that previously routed CRESC132/CHAINWOO/HYDROELL/
        // DIXMAANH/VESUVIO to MetisND were removed after the BK
        // pivoting cascade they defended against was killed by
        // issue #46's fixes (42434a5, 070840b). The numeric
        // inventory in dev/research/issue-50-numeric-inventory.csv
        // shows zero of 250 chain-catch-class matrices now have
        // AMD/MetisND num_nnz_l ratio ≥ 1.5×.
        //
        // The remaining rule is the MUMPS-style "small symmetric"
        // dispatch: n <= 10_000 → AMF, n > 10_000 → MetisND, with
        // the n == 0 sentinel returning AMD.

        // Empty matrix: AMD (avoids /0 and external-crate weirdness).
        assert_eq!(pick_default_method(0, 0), OrderingMethod::Amd);

        // Small matrices (n <= 10_000) → AMF regardless of avg_deg.
        assert_eq!(pick_default_method(715, 2839), OrderingMethod::Amf); // HAHN1
        assert_eq!(pick_default_method(3000, 8999), OrderingMethod::Amf); // DIXMAANH
        assert_eq!(pick_default_method(3000, 13_000), OrderingMethod::Amf);
        assert_eq!(pick_default_method(3083, 9484), OrderingMethod::Amf); // VESUVIO
        assert_eq!(pick_default_method(4000, 7999), OrderingMethod::Amf); // CHAINWOO
        assert_eq!(pick_default_method(5000, 20_000), OrderingMethod::Amf);
        assert_eq!(pick_default_method(5314, 22566), OrderingMethod::Amf); // CRESC132
        assert_eq!(pick_default_method(10_000, 100_000), OrderingMethod::Amf);

        // Large matrices (n > 10_000) → MetisND.
        assert_eq!(
            pick_default_method(20_000, 200_000),
            OrderingMethod::MetisND
        );
        // n=2_813_976, stored_nnz=6_622_463 (powerflow22 from #50):
        // → MetisND now (was → ScotchND via choose_adaptive's deleted
        // n>100k branch before #50). Issue #50's IPM-loop validation
        // is what justifies the deletion at this size.
        assert_eq!(
            pick_default_method(2_813_976, 6_622_463),
            OrderingMethod::MetisND
        );
    }

    #[test]
    fn pick_default_method_never_returns_kahip() {
        // Pins the session-08 driver-integration decision: KaHIP is
        // reachable only via explicit `with_method` or `Auto`. The
        // dispatcher must never return it on its own. See
        // `dev/research/ordering-kahip-driver-integration.md` for
        // the bake-off evidence (KaHIP ties METIS on fill at 4-6×
        // the per-call cost on 41 matrices). If a future change wants
        // to route some pattern to KaHIP by default, the maintainer
        // must consciously update this test and the research note.
        let shapes: &[(usize, usize)] = &[
            (0, 0),
            (10, 30),
            (500, 1500),
            (3083, 13333), // VESUVIOU
            (5314, 22566), // CRESC132
            (10_000, 50_000),
            (100_000, 500_000),
            (345_241, 1_343_126), // c-big from the shape bake-off
        ];
        for &(n, nnz) in shapes {
            let m = pick_default_method(n, nnz);
            assert_ne!(
                m,
                OrderingMethod::KahipND,
                "pick_default_method({}, {}) returned KahipND; \
                 see dev/research/ordering-kahip-driver-integration.md",
                n,
                nnz
            );
        }
    }

    /// 6×6 KKT-shaped matrix: leading 4×4 identity-like block, dense
    /// trailing 2×2 Schur, with off-diagonal coupling A_FS connecting
    /// rows {0..4} to columns {4,5}. Same structure used in the F3.1
    /// schur.rs unit tests.
    fn small_kkt_6x6() -> CscMatrix {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        // Diagonal in non-Schur block (1..=4 along positions 0..4).
        for i in 0..4 {
            rows.push(i);
            cols.push(i);
            vals.push((i + 1) as f64);
        }
        // Coupling A_FS: column 4 connects to rows 0,2; column 5 connects to rows 1,3.
        rows.push(4);
        cols.push(0);
        vals.push(0.5);
        rows.push(4);
        cols.push(2);
        vals.push(0.7);
        rows.push(5);
        cols.push(1);
        vals.push(0.3);
        rows.push(5);
        cols.push(3);
        vals.push(0.9);
        // Trailing 2×2 Schur block, dense.
        rows.push(4);
        cols.push(4);
        vals.push(1.5);
        rows.push(5);
        cols.push(4);
        vals.push(0.2);
        rows.push(5);
        cols.push(5);
        vals.push(2.5);
        CscMatrix::from_triplets(6, &rows, &cols, &vals).unwrap()
    }

    #[test]
    fn schur_symbolic_tail_invariant_user_order() {
        // schur_indices = [4, 5] in user order.
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_schur(&m, &params, &[4, 5]).unwrap();
        assert_eq!(sym.n, 6);
        assert_eq!(sym.is_schur_tail, Some(2));
        assert_eq!(&sym.perm[4..], &[4, 5]);
    }

    #[test]
    fn schur_symbolic_tail_invariant_reversed_user_order() {
        // schur_indices = [5, 4] — user-supplied order MUST be preserved
        // exactly, not sorted.
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_schur(&m, &params, &[5, 4]).unwrap();
        assert_eq!(sym.is_schur_tail, Some(2));
        assert_eq!(&sym.perm[4..], &[5, 4]);
    }

    #[test]
    fn schur_symbolic_perm_is_valid_permutation() {
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_schur(&m, &params, &[4, 5]).unwrap();
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5]);
        // perm_inv consistency.
        for (new, &old) in sym.perm.iter().enumerate() {
            assert_eq!(sym.perm_inv[old], new);
        }
    }

    #[test]
    fn schur_symbolic_empty_falls_back_to_standard() {
        // Empty schur_indices must produce a SymbolicFactorization with
        // is_schur_tail = None (delegates to symbolic_factorize_with_method).
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_schur(&m, &params, &[]).unwrap();
        assert_eq!(sym.is_schur_tail, None);
    }

    #[test]
    fn schur_symbolic_full_n_rejected() {
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let result = symbolic_factorize_with_schur(&m, &params, &[0, 1, 2, 3, 4, 5]);
        assert!(matches!(result, Err(FeralError::InvalidInput(_))));
    }

    #[test]
    fn schur_symbolic_duplicate_rejected() {
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let result = symbolic_factorize_with_schur(&m, &params, &[4, 4]);
        assert!(matches!(result, Err(FeralError::InvalidInput(_))));
    }

    #[test]
    fn schur_symbolic_supernodes_cover_n() {
        // Sanity check: the supernode layout still covers all n columns.
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_schur(&m, &params, &[4, 5]).unwrap();
        let total: usize = sym.supernodes.iter().map(|s| s.ncol()).sum();
        assert_eq!(total, 6);
    }

    #[test]
    fn schur_symbolic_single_schur_index() {
        let m = small_kkt_6x6();
        let params = SupernodeParams::default();
        let sym = symbolic_factorize_with_schur(&m, &params, &[5]).unwrap();
        assert_eq!(sym.is_schur_tail, Some(1));
        assert_eq!(sym.perm[5], 5);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5]);
    }

    /// PoissonControl KKT lower-triangle CSC, mirrors
    /// `src/bin/diag_poisson_kkt.rs`. n_kkt = 3K². K=20 → n=1200,
    /// large enough to exceed amd_switch=120 (so SCOTCH actually
    /// runs the multilevel pipeline) but small enough to be cheap.
    fn poisson_kkt_csc(k: usize) -> CscMatrix {
        let m = k * k;
        let n_kkt = 3 * m;
        let h = 1.0 / (k as f64 + 1.0);
        let alpha = 0.01;
        let inv_h2 = 1.0 / (h * h);

        let mut rows: Vec<usize> = Vec::new();
        let mut cols: Vec<usize> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        for i in 0..m {
            rows.push(i);
            cols.push(i);
            vals.push(h * h);
        }
        for i in 0..m {
            rows.push(m + i);
            cols.push(m + i);
            vals.push(alpha * h * h);
        }
        for i in 0..k {
            for j in 0..k {
                let c = i * k + j;
                let con_row = 2 * m + c;
                rows.push(con_row);
                cols.push(c);
                vals.push(4.0 * inv_h2);
                if i > 0 {
                    rows.push(con_row);
                    cols.push((i - 1) * k + j);
                    vals.push(-inv_h2);
                }
                if i + 1 < k {
                    rows.push(con_row);
                    cols.push((i + 1) * k + j);
                    vals.push(-inv_h2);
                }
                if j > 0 {
                    rows.push(con_row);
                    cols.push(i * k + (j - 1));
                    vals.push(-inv_h2);
                }
                if j + 1 < k {
                    rows.push(con_row);
                    cols.push(i * k + (j + 1));
                    vals.push(-inv_h2);
                }
                rows.push(con_row);
                cols.push(m + c);
                vals.push(-1.0);
            }
        }
        CscMatrix::from_triplets(n_kkt, &rows, &cols, &vals).expect("kkt csc")
    }

    #[test]
    fn issue_3_scotchnd_on_kkt_recurses_after_o13() {
        // History: SCOTCH bisection used to produce no separator on
        // bordered-KKT patterns — its vertex-separator FM stopped the
        // whole pass the first time both PQ heads were imbalance-
        // rejected, abandoning feasible queued moves — so the recursion
        // collapsed into amd_leaf for the entire graph and
        // `resolved_method` reported `Amd`.
        //
        // Finding O13 fixed that early stop. SCOTCH now finds a real
        // separator on this KKT pattern (verified directly in
        // `crates/feral-scotch/tests/issue_3_kkt_repro.rs`:
        // `issue_3_scotch_recurses_on_kkt_after_o13`), so ScotchND no
        // longer degenerates: `resolved_method` reports the requested
        // ScotchND, and the ordering is genuinely SCOTCH's — not a
        // relabelled AMD leaf. This test guards that post-O13 behavior
        // at the `feral` symbolic boundary.
        //
        // Preprocess is pinned to None so SCOTCH sees the raw KKT
        // pattern (LdltCompress would shrink it past the point the
        // degeneracy ever exercised).
        let m = poisson_kkt_csc(20);
        let params = SupernodeParams {
            preprocess: OrderingPreprocess::None,
            ..SupernodeParams::default()
        };
        let sym = symbolic_factorize_with_method(&m, &params, OrderingMethod::ScotchND).unwrap();
        assert_eq!(
            sym.resolved_method,
            OrderingMethod::ScotchND,
            "post-O13 SCOTCH recurses on this KKT pattern; resolved_method \
             must report ScotchND, not the AMD-leaf fallback"
        );

        // The permutation must be a valid bijection over 0..n.
        let n = m.n;
        assert_eq!(sym.perm.len(), n);
        let mut seen = vec![false; n];
        for &p in &sym.perm {
            assert!(p < n, "perm entry out of range");
            assert!(!seen[p], "perm is not a bijection");
            seen[p] = true;
        }

        // And it must differ from AMD's ordering — proof the recursion
        // ran SCOTCH nested dissection rather than collapsing to the
        // AMD leaf (which would return AMD's permutation verbatim).
        let amd = symbolic_factorize_with_method(&m, &params, OrderingMethod::Amd).unwrap();
        assert_ne!(
            sym.perm, amd.perm,
            "ScotchND ordering must not be bit-identical to AMD's; \
             that would indicate the degenerate AMD-leaf fallback"
        );
    }

    #[test]
    fn issue_3_auto_on_kkt_routes_via_pick_default_method() {
        // Issue #3 invariant: the `Auto` path and the no-arg
        // `symbolic_factorize` default must resolve to the *same* concrete
        // ordering on every matrix. PoissonControl K=58 (n=10092, stored
        // avg_deg≈2.67) is a uniformly-thin KKT just inside the #67
        // thin-large AMF band ((10_000, 100_000], non-arrow), so both paths
        // now resolve to AMF. (Before #67 this matrix resolved to MetisND
        // via pick_default_method's n>10_000 rule; the MetisND delegation is
        // still covered by the `choose_adaptive_rules` n=150_000 case.)
        let m = poisson_kkt_csc(58);
        let params = SupernodeParams::default();
        let auto = symbolic_factorize_with_method(&m, &params, OrderingMethod::Auto).unwrap();
        let default = symbolic_factorize(&m, &params).unwrap();
        assert_eq!(
            auto.resolved_method, default.resolved_method,
            "Auto must resolve to the same concrete method as \
             `symbolic_factorize` (which also routes through choose_adaptive)"
        );
        assert_eq!(auto.resolved_method, OrderingMethod::Amf);
    }
}
