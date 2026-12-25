use crate::ordering::elimination_tree::EliminationTree;
use crate::symbolic::profiler::SymbolicProfiler;
use crate::symbolic::small_leaf::SmallLeafParams;
use std::sync::{Arc, Mutex};

/// Parameters controlling supernode amalgamation.
///
/// β refactor (`dev/plans/scaling-in-numeric.md`): the
/// `scaling_strategy` field used to live here, but scaling is a
/// numeric-time concern and now lives on
/// [`crate::numeric::factorize::NumericParams`]. This struct
/// covers only the symbolic phase.
#[derive(Clone)]
pub struct SupernodeParams {
    /// Minimum number of eliminated columns in a supernode. Nodes with
    /// fewer eliminations are candidates for merging with their parent.
    /// Default: 32 (matching SSIDS). MUMPS uses 5.
    /// Setting nemin=1 effectively disables amalgamation.
    pub nemin: usize,

    /// Opt-in ordering preprocessing. Default `None`.
    ///
    /// Set to `OrderingPreprocess::LdltCompress` to run MC64 symmetric
    /// matching and collapse each matched pair into one super-variable
    /// before handing the graph to AMD/METIS/SCOTCH. Matches MUMPS's
    /// `ICNTL(12) = 2` for SYM=2. Opt-in while the corpus bench is
    /// collected; see `dev/plans/phase-2.6.5-ldlt-compressed-graph.md`.
    pub preprocess: OrderingPreprocess,

    /// Small-leaf-subtree grouping parameters (Phase 2.9). Controls
    /// which true-leaf supernodes are packed into batch groups for
    /// the numeric small-leaf fast path. The detection runs
    /// unconditionally at symbolic time; whether the numeric phase
    /// uses the groups is gated by
    /// [`crate::numeric::factorize::NumericParams::small_leaf`].
    /// See `dev/research/phase-2.9-small-leaf-subtree.md`.
    pub small_leaf: SmallLeafParams,

    /// Phase 2.12 amalgamation strategy: controls whether
    /// `find_supernodes`'s adjacency check is enforced naturally by
    /// the existing postorder (`Adjacency`) or by an SSIDS-style
    /// column renumbering that emits a merge-biased postorder
    /// (`Renumber`, default since Phase 2.12).
    ///
    /// `Adjacency` rejects all sibling-merges that would require the
    /// merged supernode to span non-adjacent columns. On bushy
    /// IPM-KKT trees this leaves dozens of small leaves un-amalgamated
    /// (see `dev/research/phase-2.12-column-renumbering.md`).
    ///
    /// `Renumber` runs a merge prediction pass, then re-postorders
    /// the etree to place desired-merge children adjacent to their
    /// parents. The downstream `find_supernodes` adjacency check
    /// then succeeds naturally for every desired merge. SSIDS
    /// `core_analyse.f90:644-685` is the reference.
    pub amalgamation_strategy: AmalgamationStrategy,

    /// Opt-in cost-model guard on amalgamation. `None` (the default)
    /// reproduces the historical size-only merge rule exactly.
    ///
    /// The size rule (`child_ncol < nemin && parent_ncol < nemin`) asks
    /// only whether two supernodes are *small*, never what merging them
    /// costs. On chain-shaped KKTs that is badly wrong: a front's height
    /// is `col_counts[first_col].max(ncol)`, so once the merged width
    /// exceeds the natural row count every extra column adds a triangle
    /// of pure fill. clnlbeam's chain links have `col_counts = 2`, so at
    /// `nemin = 16` sixteen 4-flop fronts merge into one 1496-flop front
    /// — a 23x inflation the size rule cannot see.
    ///
    /// When `Some(budget)`, a merge is additionally required to add no
    /// more than `budget` flops to the factorization:
    ///
    /// ```text
    ///   flops(ncol, nrow) = sum_{k<ncol} (nrow-k)^2
    ///   dflops = flops(merged) - flops(child) - flops(parent) <= budget
    /// ```
    ///
    /// `budget` is the flop-equivalent of one front's fixed overhead
    /// (`Omega/tau` in `T ~ tau*flops + Omega*n_fronts`), so it is a
    /// hardware constant rather than a per-matrix shape heuristic:
    /// merging is worth it exactly when the flops it adds cost less than
    /// the one front's overhead it removes. It subsumes the
    /// `trivial_chain` rule, whose `dflops` is ~0 by construction.
    ///
    /// **Not recommended.** Measured (2026-08-09): budget 30–60 buys
    /// 5.5–6.5% factor time and 38–45% fill on structured KKTs, and
    /// costs up to **seven digits of residual** on ill-conditioned
    /// fixtures — HATFLDG 7.1e-15 → 7.4e-08, VESUVIOU_0030 1.9e-06 →
    /// 5.4e-03 — with fill and inertia *unchanged* on exactly those
    /// matrices. Thinner supernodes give Bunch-Kaufman a smaller pivot
    /// candidate pool inside each front. The same effect is present in
    /// `nemin` at 4 and 8, so it is a property of the direction, not of
    /// this rule.
    ///
    /// Kept as the reproduction apparatus for that result and as a
    /// memory knob for callers who know their problems are well
    /// conditioned. Changing it changes fill and numerics, so the
    /// default stays `None`. See
    /// `dev/research/amalgamation-cost-model-2026-08-09.md`.
    pub merge_flop_budget: Option<u128>,

    /// Also merge an adjacent child whose contribution rows are exactly
    /// its parent's rows, whatever the widths (issue #266). Default `true`.
    ///
    /// Such a merge adds no explicit zero and no flops, and saves copying
    /// the child's contribution block out and adding it back in. The pairs
    /// it affects are few but are the large fronts near the root. The root
    /// width cap and [`Self::merge_flop_budget`] still apply.
    ///
    /// The rule only joins supernodes that the other rules leave, so no
    /// column loses pivot candidates to it. In 0.28.0 it could prevent
    /// size merges (issue #275).
    ///
    /// `false` gives the merge rule of 0.27.0 and earlier, bit for bit.
    /// See `dev/research/issue-266-zero-fill-merge.md` and
    /// `dev/research/issue-275-zero-fill-displaces-size-merges.md`.
    pub merge_zero_fill: bool,

    /// Phase 2.13b per-stage symbolic profiler. When `Some`, the
    /// `symbolic_factorize_with_method` driver records elapsed time
    /// per stage (ordering, etree, postorder, col_counts, renumber,
    /// find_supernodes, etc.). When `None`, every timer is bypassed
    /// — zero overhead. See
    /// `dev/research/phase-2.13b-symbolic-profiler.md`.
    pub symbolic_profiler: Option<Arc<Mutex<SymbolicProfiler>>>,

    /// Memory budget for the analysis, in bytes (issue #246). `None`
    /// (default) means unlimited.
    ///
    /// When set, the symbolic phase returns
    /// [`FeralError::MemoryBudgetExceeded`] instead of a result whose
    /// factorization would not fit. There are two checks:
    /// 1. after ordering and column counts, *before* the supernodal
    ///    finish, against the predicted factor bytes
    ///    ([`WorkEstimate::factor_bytes`]). This stops a bad ordering
    ///    before the finish's O(factor) allocations;
    /// 2. after the finish, against the full predicted peak of the
    ///    sequential driver ([`WorkEstimate::peak_bytes`]: the analysis,
    ///    workspace, stored factor and contribution blocks; issue #249).
    ///
    /// With its parallel driver on, `Solver` also compares
    /// `WorkEstimate::peak_bytes_parallel` with the budget and runs the
    /// sequential driver when only the sequential prediction fits.
    ///
    /// The prediction assumes no delayed pivots. Numeric delays can grow
    /// fronts past it, so leave headroom against physical memory.
    ///
    /// [`FeralError::MemoryBudgetExceeded`]: crate::error::FeralError::MemoryBudgetExceeded
    /// [`WorkEstimate::factor_bytes`]: crate::symbolic::WorkEstimate::factor_bytes
    /// [`WorkEstimate::peak_bytes`]: crate::symbolic::WorkEstimate::peak_bytes
    pub max_factor_bytes: Option<usize>,

    /// Deadline and/or cancel flag for the symbolic phase (issue #246).
    /// `None` (default) means it runs to completion.
    ///
    /// When set, `symbolic_factorize_with_method` installs it for the whole
    /// call and polls it at safe points: inside the AMD/AMF elimination loop
    /// (every 64 pivots), inside METIS/SCOTCH (per recursion node, coarsening
    /// level, trial and refinement pass), inside the MC64 matching used by
    /// `LdltCompress` (every 64 columns), and between pipeline stages and
    /// race arms. A trigger returns [`FeralError::Interrupted`] and no
    /// partial result. The overshoot past a deadline is bounded by the work
    /// between two safe points, not by the whole analysis. KaHIP polls only
    /// per recursion node.
    ///
    /// [`FeralError::Interrupted`]: crate::error::FeralError::Interrupted
    pub interrupt: Option<crate::Interrupt>,
}

/// Phase 2.12 amalgamation strategy selector. See
/// [`SupernodeParams::amalgamation_strategy`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum AmalgamationStrategy {
    /// Reject merges whose merged supernode would span non-adjacent
    /// columns. Default before Phase 2.12; kept for parity tests
    /// and as the explicit escape hatch when the merge prediction
    /// pass would over-merge a path-like etree (e.g. MUONSINE).
    Adjacency,
    /// Re-postorder the etree to place desired-merge children
    /// adjacent to their parents, then run the standard
    /// adjacency-checked merge. SSIDS-style column renumbering.
    /// Default behavior of [`AmalgamationStrategy::Auto`] on bushy
    /// IPM-KKT etrees: cuts factor time 30-67% on
    /// ACOPR30/CRESC100/LAKES/NELSON/SWOPF.
    /// See `dev/decisions.md` (Phase 2.12 entries).
    Renumber,
    /// Phase 2.13a: shape-dispatched. A cheap O(n) etree predicate
    /// picks `Adjacency` for path / near-path elimination trees and
    /// `Renumber` for bushy ones, eliminating Renumber's
    /// over-merging regression on path-like trees (MUONSINE_0000:
    /// 5.5× → 1.4× MUMPS) while keeping the IPM-KKT tail wins.
    /// Default since Phase 2.13a. See
    /// `dev/research/phase-2.13a-amalgamation-auto.md`.
    #[default]
    Auto,
}

/// Ordering-stage preprocessing flag.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum OrderingPreprocess {
    /// No preprocessing. The fill-reducing ordering runs directly on
    /// the symmetric pattern.
    None,
    /// Duff-Pralet symmetric matching + quotient-graph compression.
    /// See `crate::symbolic::ldlt_compress`.
    LdltCompress,
    /// Shape-dispatched: run `LdltCompress` when cheap shape predicates
    /// predict a benefit, else run `None`. See
    /// `crate::symbolic::pick_ordering_preprocess` for the rule.
    ///
    /// Parallels `ScalingStrategy::Auto`. Default since Phase 2.4.4.
    #[default]
    Auto,
}

impl Default for SupernodeParams {
    fn default() -> Self {
        Self {
            nemin: 16,
            preprocess: OrderingPreprocess::Auto,
            merge_flop_budget: None,
            merge_zero_fill: true,
            small_leaf: SmallLeafParams::default(),
            amalgamation_strategy: AmalgamationStrategy::default(),
            symbolic_profiler: None,
            max_factor_bytes: None,
            interrupt: None,
        }
    }
}

/// A supernode in the assembly tree.
#[derive(Debug, Clone)]
pub struct Supernode {
    /// Range of columns eliminated in this supernode (in the postordered numbering).
    /// The number of eliminated columns is `cols.end - cols.start`.
    pub first_col: usize,
    pub ncol: usize,
    /// Total number of rows in the frontal matrix (nrow >= ncol).
    pub nrow: usize,
    /// Children supernode indices.
    pub children: Vec<usize>,
    /// Issue #55 Phase B1: column-count budget for *incoming* delayed
    /// pivots from descendants at numeric time. The numeric phase
    /// enforces `n_delayed_in <= delayed_capacity` per supernode; on
    /// overflow it can return `FeralError::DelayBudgetExceeded` (B3)
    /// or — under the rewired CB trigger (B5) — fall back to
    /// MUMPS-style static perturbation as a last-resort recovery.
    ///
    /// `usize::MAX` is the sentinel for "unbounded" — equivalent to
    /// the pre-Phase-B behavior where the numeric phase grew its
    /// frontal in place to accommodate any number of delays. The
    /// symbolic phase replaces this with a finite estimate during
    /// `find_supernodes` (Phase B2); any code path that constructs
    /// a `Supernode` directly (tests, ad-hoc binary entrypoints) can
    /// leave it at `usize::MAX` and observe pre-Phase-B behavior.
    pub delayed_capacity: usize,
}

impl Supernode {
    /// Number of eliminated columns.
    #[inline]
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    /// Number of rows in the contribution block.
    #[inline]
    pub fn contrib_nrow(&self) -> usize {
        self.nrow - self.ncol
    }

    /// Size of the contribution block in f64 entries.
    #[inline]
    pub fn contrib_size(&self) -> usize {
        let cn = self.contrib_nrow();
        cn * cn
    }
}

/// Phase 2.13a — shape predicate threshold.
///
/// `multi_child_frac < THRESH` ⇒ path / near-path tree, dispatch to
/// `Adjacency`. Otherwise dispatch to `Renumber`. Threshold chosen
/// from the etree-shape probe (`src/bin/diag_etree_shape.rs`) on
/// the 7 known-answer matrices. MUONSINE (the only Renumber-loses
/// case in the probe) sits at 0.002; the next-lowest matrix
/// (SWOPF, Renumber-wins) sits at 0.20. 0.05 is comfortably in the
/// gap. See `dev/research/phase-2.13a-amalgamation-auto.md`.
pub const AUTO_MULTI_CHILD_FRAC_THRESHOLD: f64 = 0.05;

/// Phase 2.13a — pick `Adjacency` vs `Renumber` from the etree
/// shape. O(n) on the etree; called once per
/// `symbolic_factorize_with_method` invocation.
///
/// Returns `Adjacency` when the etree is path / near-path
/// (Renumber would over-merge), otherwise `Renumber`. Never returns
/// `Auto`; this function is the resolver for the `Auto` variant.
pub fn pick_amalgamation_strategy(etree: &EliminationTree) -> AmalgamationStrategy {
    let n = etree.n;
    if n == 0 {
        return AmalgamationStrategy::Adjacency;
    }
    let mut child_count = vec![0usize; n];
    for &p in &etree.parent {
        if let Some(par) = p {
            child_count[par] += 1;
        }
    }
    let n_leaves = child_count.iter().filter(|&&c| c == 0).count();
    let n_internal = n - n_leaves;
    if n_internal == 0 {
        // Forest of isolated nodes — no amalgamation opportunities
        // either way. `Adjacency` is the cheap default.
        return AmalgamationStrategy::Adjacency;
    }
    let n_multi_child = child_count.iter().filter(|&&c| c >= 2).count();
    let multi_child_frac = n_multi_child as f64 / n_internal as f64;
    if multi_child_frac < AUTO_MULTI_CHILD_FRAC_THRESHOLD {
        AmalgamationStrategy::Adjacency
    } else {
        AmalgamationStrategy::Renumber
    }
}

/// Detect fundamental supernodes and apply amalgamation.
///
/// A fundamental supernode is a maximal set of consecutive columns j, j+1, ..., j+k
/// where each column's row structure is identical (the same set of row indices,
/// minus the column being eliminated). This is detected by checking that:
/// 1. Column j+1 has exactly one more nonzero than column j (the new diagonal).
/// 2. The parent of j in the elimination tree is j+1.
///
/// After detecting fundamental supernodes, amalgamation merges small nodes
/// using the SSIDS merge rule:
/// 1. Trivial chain: parent has exactly 1 column AND parent nrow == child nrow - child ncol + parent ncol.
///    (i.e., same row structure minus the eliminated columns)
/// 2. Size-based: both parent AND child have < nemin columns.
///
/// FERAL adds a third (issue #266, `SupernodeParams::merge_zero_fill`),
/// applied to the groups the first two leave:
/// 3. Zero fill: the child's contribution rows are exactly the parent's
///    rows, whatever the widths.
///
/// `col_row_indices` provides the actual row indices for each column of L
/// (used to build correct frontal row index sets).
///
/// Returns supernodes in postorder (children before parents).
pub fn find_supernodes(
    etree: &EliminationTree,
    col_counts: &[usize],
    params: &SupernodeParams,
) -> Vec<Supernode> {
    let n = etree.n;
    if n == 0 {
        return Vec::new();
    }

    // Step 1: Find fundamental supernodes (shared with predict_merges)
    let fund = find_fundamental_supernodes(etree, col_counts);
    let snode_starts = fund.snode_starts;
    let mut snode_ncols = fund.snode_ncols;
    let snode_parent = fund.snode_parent;
    let n_snodes = snode_starts.len();

    // Step 2: Amalgamation
    // Track which supernodes are merged (absorbed into parent)
    let mut merged_into = vec![None::<usize>; n_snodes];
    // Track the actual first column of each supernode (may change during merging)
    let mut snode_first_col: Vec<usize> = snode_starts.clone();
    // Running front height per surviving group (issue #128 item E). For a
    // *fundamental* supernode the columns are nested, so the height is exactly
    // `col_counts[first_col]` — but after a merge the group's first column is
    // the child's, and `col_counts[child_first]` misses the rows only the
    // parent's pattern contributes. Maintained incrementally instead:
    //
    //   struct(L[*, j]) \ {j} ⊆ struct(L[*, parent(j)]) ∪ {parent(j)}
    //
    // (Liu, "The role of elimination trees in sparse factorization"), so a
    // merged group's row set is exactly the child's own column block
    // `[child_first, parent_first)` — dense, and disjoint from the parent's
    // rows — united with the parent group's row set. Hence
    //
    //   merged_nrow = child_group_ncol + parent_group_nrow
    //
    // which is the union cardinality, not a bound. The rule composes for
    // chains under both iteration orders below: a group that later merges
    // upward contributes its whole accumulated `ncol` to the next parent.
    let mut snode_nrow: Vec<usize> = (0..n_snodes)
        .map(|s| col_counts[snode_starts[s]].max(snode_ncols[s]))
        .collect();

    // Iteration order: forward (legacy / `Adjacency` strategy) is the
    // historical behavior — children processed in increasing postorder
    // index. On a multi-child parent only the highest-index child is
    // adjacent to the parent, so only one child merges per multi-child
    // parent (this is what `dev/research/phase-2.12-column-renumbering.md`
    // §2 documents).
    //
    // Reverse iteration (`Renumber` strategy) processes the parent
    // first, then descends to children in decreasing index order.
    // Each merge shrinks the parent's effective `first_col` to the
    // newly-merged child's first_col, opening adjacency for the
    // next-lower-index child. Combined with the merge-biased
    // postorder (which places desired-merge children adjacent to
    // their parent in the column numbering), every desired merge
    // succeeds.
    let reverse = matches!(params.amalgamation_strategy, AmalgamationStrategy::Renumber);

    // The size rules run to completion before the zero-fill rule looks at
    // the groups they leave (issue #275). In one pass, a zero-fill merge
    // could widen a parent past `nemin` and so cost its other children, or
    // the parent itself, a size merge. Those columns were then eliminated
    // in a small front of their own, with fewer pivots to choose from.
    let passes = if params.merge_zero_fill { 2 } else { 1 };
    for visit in 0..passes * n_snodes {
        let zero_fill_pass = visit >= n_snodes;
        let k = visit % n_snodes;
        let s = if reverse { n_snodes - 1 - k } else { k };
        let sp = snode_parent[s];
        if let Some(p) = sp {
            if find_root(s, &merged_into) != s {
                continue; // already merged into another node
            }

            let root_s = find_root(s, &merged_into);
            let root_p = find_root(p, &merged_into);
            if root_s == root_p {
                continue;
            }

            // Adjacency check: merging is only valid when the child's
            // effective column range [s_first, s_first+s_ncol) is
            // immediately followed by the parent's column range
            // [p_first, p_first+p_ncol). Otherwise the merged
            // supernode's `first_col..first_col+ncol` would no longer
            // be a contiguous block of the column numbering, and
            // downstream code (row-index construction, A-assembly, L
            // storage, solve gather/scatter) would silently claim
            // columns that belong to *other* supernodes.
            //
            // In a postorder-column-numbered elimination tree every
            // parent's columns come after all its descendants', so in
            // a multi-child parent at most one child is adjacent —
            // the one whose last column is parent_first - 1. Merging
            // any other child breaks contiguity. The arrow matrix
            // (variables 0..n-2 all parented by variable n-1) is the
            // archetype: only child n-2 is adjacent to parent n-1.
            //
            // SSIDS side-steps this by emitting a permutation that
            // renumbers columns so merged supernodes are contiguous
            // by construction (`core_analyse.f90:644-685`). That's a
            // strictly better amalgamation policy (merges more
            // children, reduces fill on arrow-like trees) but is a
            // larger refactor. For now the adjacency check is the
            // minimal correctness fix; see
            // `dev/research/phase-2.2.3-plateau.md` for the full
            // analysis.
            let s_first = snode_first_col[root_s];
            let s_ncol = snode_ncols[root_s];
            let p_first = snode_first_col[root_p];
            if s_first + s_ncol != p_first {
                continue;
            }

            let child_ncol = snode_ncols[root_s];
            let parent_ncol = snode_ncols[root_p];

            // SSIDS merge rule:
            // 1. Trivial chain: parent has exactly 1 col AND parent's column
            //    count == child's last column count - 1 (same row structure
            //    minus one eliminated column)
            let trivial_chain = parent_ncol == 1 && {
                let child_last = s_first + s_ncol - 1;
                col_counts[p_first] + 1 == col_counts[child_last]
            };

            // 2. Size-based: both have < nemin columns
            let size_based = child_ncol < params.nemin && parent_ncol < params.nemin;

            // 3. Zero fill (issue #266), in the second pass only: the
            //    child's rows past its own columns are always a subset of
            //    the parent group's rows, so equal counts mean equal sets,
            //    and the merged front holds no explicit zero.
            let zero_fill = snode_nrow[root_s] - child_ncol == snode_nrow[root_p];

            let wanted = if zero_fill_pass {
                zero_fill
            } else {
                trivial_chain || size_based
            };

            // Phase B4 (issue #55): defensive root-supernode width cap.
            // On IPM-KKT matrices with a wide top-level Schur complement
            // (e.g. nql180, pinene_3200), unrestricted amalgamation can
            // grow the root supernode to many thousands of columns. The
            // root frontal is then effectively dense AND receives all
            // delayed-pivot catchment from the subtree — the worst
            // possible combination for memory.
            //
            // The cap applies only above `ROOT_CAP_MIN_N` (small
            // problems can amalgamate freely; the wide-front pathology
            // only manifests at scale and the existing `nemin` logic
            // is the right constraint for small trees). Above the
            // threshold the merged root is capped at
            // `min(0.05 * n, 2048)` columns — loose enough not to
            // disturb non-pathological problems, tight enough that
            // nql180-class KKTs cannot grow back to a dense root.
            const ROOT_CAP_MIN_N: usize = 1024;
            let parent_is_root = snode_parent[root_p].is_none();
            let merged_ncol = child_ncol + parent_ncol;
            let root_cap = if n >= ROOT_CAP_MIN_N {
                (n / 20).min(2048)
            } else {
                usize::MAX
            };
            let root_cap_exceeded = parent_is_root && merged_ncol > root_cap;

            // Cost-model guard (opt-in; `None` leaves the historical
            // rule bit-identical). Front heights follow the same model
            // the rest of this function uses for `nrow` (see step 3 and
            // `snode_nrow` above), so the estimate is self-consistent
            // with what the merge actually produces. Before issue #128
            // item E the merged height here was
            // `col_counts[s_first].max(merged_ncol)`, which understated
            // it exactly as `nrow` did — and understating the merged
            // front makes a merge look cheaper than it is, which is the
            // wrong direction for a guard meant to *reject* expensive
            // merges.
            let budget_ok = match params.merge_flop_budget {
                None => true,
                Some(budget) => {
                    let nrow_c = snode_nrow[root_s];
                    let nrow_p = snode_nrow[root_p];
                    let nrow_m = child_ncol + nrow_p;
                    let added = front_flops(merged_ncol, nrow_m)
                        .saturating_sub(front_flops(child_ncol, nrow_c))
                        .saturating_sub(front_flops(parent_ncol, nrow_p));
                    added <= budget
                }
            };

            if wanted && budget_ok && !root_cap_exceeded {
                merged_into[root_s] = Some(root_p);
                // Transfer columns to parent and update first column.
                // Adjacency invariant guarantees s_first < p_first,
                // so the merged range is [s_first, p_first+p_ncol).
                snode_ncols[root_p] = merged_ncol;
                snode_first_col[root_p] = s_first;
                // The merged front gains exactly the child's own column
                // block; every other child row already lies in the
                // parent's row set (issue #128 item E, see `snode_nrow`).
                snode_nrow[root_p] += child_ncol;
            }
        }
    }

    // Step 3: Build final supernode list
    // Collect non-merged supernodes
    let mut final_snodes: Vec<Supernode> = Vec::new();
    let mut new_snode_id = vec![0usize; n_snodes]; // old → new supernode index

    for s in 0..n_snodes {
        if merged_into[s].is_some() {
            continue;
        }

        let first_col = snode_first_col[s];
        let ncol = snode_ncols[s];
        // Frontal matrix height. For an unmerged (fundamental) supernode this
        // is `col_counts[first_col]` — the number of rows in L for its first
        // column, whose pattern contains every later column's. For a merged
        // group it is the accumulated union cardinality tracked in
        // `snode_nrow` during amalgamation; `col_counts[first_col]` alone
        // undercounts there by up to 40% (issue #128 item E), which skewed
        // `contrib_size`, `peak_contrib_bytes`, the `PAR_MIN_FLOPS` parallel
        // dispatch, and the profiler's front-size buckets.
        let nrow = snode_nrow[s].max(ncol);

        new_snode_id[s] = final_snodes.len();

        final_snodes.push(Supernode {
            first_col,
            ncol,
            nrow,
            children: Vec::new(),
            // B1: pre-populate with the unbounded sentinel; B2 patches
            // this with a real estimate after the supernode list is
            // built and the tree relationships are wired.
            delayed_capacity: usize::MAX,
        });
    }

    // Set children relationships
    for s in 0..n_snodes {
        if merged_into[s].is_some() {
            continue;
        }
        if let Some(p) = snode_parent[s] {
            let root_p = find_root(p, &merged_into);
            if root_p != s {
                let new_child = new_snode_id[s];
                let new_parent = new_snode_id[root_p];
                final_snodes[new_parent].children.push(new_child);
            }
        }
    }

    final_snodes
}

/// Issue #215: per-supernode delay budget, as a bound on front growth.
///
/// `delayed_capacity(s) = min(subtree_ncol - own_ncol,
///                            max(DELAY_GROWTH_ROWS * nrow,
///                                DELAY_FRONT_ROW_FLOOR - nrow))`.
///
/// Each delayed column adds a row to the front, so with
/// `DELAY_GROWTH_ROWS = 3` the front can reach `4 * nrow` rows (16x its
/// symbolic area) before cascade-break engages. Fronts that stay under
/// `DELAY_FRONT_ROW_FLOOR` rows (16M entries, ~134 MB dense) are never
/// capped below the worst-case bound.
///
/// History: issue #55 introduced the budget as `max(4 * own_ncol, 16)`
/// to stop unbounded delay from building near-dense root fronts
/// (pinene_3200, nql180; `dev/research/symbolic-delay-budget-2026-05-27.md`).
/// That bound scales with the supernode's *width*, which on thin
/// supernodes of IPM KKTs is far tighter than any memory concern: a
/// 16-column, 256-row front was capped at 64 delays. Over-budget fronts
/// floor threshold-failing pivots to `sign(d) * eps`, and when `|d|` is
/// round-off the inertia count goes wrong (issue #215: column25 under
/// inertia-preserving congruences, 3 of 9 wrong). The growth bound
/// clears every delayed front in the kkt-mittelmann corpus, column25
/// and qcqp1500-1nc (largest observed growth 2.87 * nrow, on a front
/// under 200 rows), so cascade-break is now a memory backstop rather
/// than the normal overflow path. See
/// `dev/research/issue-215-delay-budget-exact-inertia.md`.
pub const DELAY_GROWTH_ROWS: usize = 3;

/// Issue #215: fronts up to this many rows may absorb delays up to the
/// worst-case bound regardless of [`DELAY_GROWTH_ROWS`]. A dense front
/// of 4096 rows is 16M entries (~134 MB), small enough that capping it
/// buys nothing and risks an inertia-unsafe cascade-break.
pub const DELAY_FRONT_ROW_FLOOR: usize = 4096;

/// Assign the per-supernode incoming-delay budget
/// (`Supernode::delayed_capacity`) to a freshly-built supernode list
/// (issue #55 Phase B2; growth form from issue #215).
///
/// For each supernode `s`, sets
/// `delayed_capacity(s) = min(subtree_ncol(s) - own_ncol(s),
///                            max(DELAY_GROWTH_ROWS * nrow(s),
///                                DELAY_FRONT_ROW_FLOOR - nrow(s)))`
/// where `subtree_ncol(s)` is the total `ncol` summed across `s`
/// and all its descendants.
///
/// Rationale:
/// - The first term is the hard upper bound: at most one delay per
///   eliminable column anywhere below `s` can reach `s` (delays are
///   1-for-1 fully-summed columns that children failed to eliminate).
/// - The second term bounds the front's growth: every delay adds a row
///   and a column to the `nrow x nrow` front, so it caps the expanded
///   front at `max(4 * nrow, DELAY_FRONT_ROW_FLOOR)` rows.
///
/// The `min` of the two is the cap actually enforced. Leaves (no
/// children, `subtree_ncol == own_ncol`) get `delayed_capacity == 0`,
/// which is trivially correct.
///
/// Pre-condition: `snodes` is in postorder (children before parents),
/// per [`find_supernodes`]'s contract.
///
/// Cost: two linear passes over `snodes`. O(n_snodes + sum of
/// children-list lengths) = O(n_snodes) since children lists are a
/// disjoint partition of non-root supernodes.
pub fn assign_delayed_capacities(snodes: &mut [Supernode]) {
    let n = snodes.len();
    // Bottom-up subtree ncol sum. snodes[s].children are all strictly
    // less than s in postorder, so one forward pass suffices.
    let mut subtree_ncol: Vec<usize> = vec![0; n];
    for s in 0..n {
        let mut sum = snodes[s].ncol;
        for &c in &snodes[s].children {
            sum += subtree_ncol[c];
        }
        subtree_ncol[s] = sum;
    }
    for s in 0..n {
        let own = snodes[s].ncol;
        let worst = subtree_ncol[s].saturating_sub(own);
        let nrow = snodes[s].nrow;
        let growth = DELAY_GROWTH_ROWS
            .saturating_mul(nrow)
            .max(DELAY_FRONT_ROW_FLOOR.saturating_sub(nrow));
        snodes[s].delayed_capacity = worst.min(growth);
    }
}

/// Find the root of the merge chain for supernode s.
fn find_root(s: usize, merged_into: &[Option<usize>]) -> usize {
    let mut node = s;
    while let Some(parent) = merged_into[node] {
        node = parent;
    }
    node
}

/// Output of `find_fundamental_supernodes`.
pub(crate) struct FundamentalSupernodes {
    /// First column of each fundamental supernode.
    pub(crate) snode_starts: Vec<usize>,
    /// Number of columns in each fundamental supernode.
    pub(crate) snode_ncols: Vec<usize>,
    /// Parent fundamental supernode of each fundamental supernode
    /// (the supernode containing the etree-parent of its last column),
    /// or `None` for roots.
    pub(crate) snode_parent: Vec<Option<usize>>,
}

/// Detect *fundamental* supernodes only (no amalgamation, no merging).
///
/// A fundamental supernode is a maximal set of consecutive columns
/// j, j+1, ..., j+k where each column has the same row structure
/// minus the eliminated columns. This is the structural Step 1 of
/// `find_supernodes`, factored out so `predict_merges` can reuse it.
///
/// Conditions for `j` to extend the supernode of `j-1`:
///   1. `parent[j-1] == j` in the etree
///   2. `col_counts[j] + 1 == col_counts[j-1]`
///   3. `j` has exactly one child in the etree (= `j-1`)
pub(crate) fn find_fundamental_supernodes(
    etree: &EliminationTree,
    col_counts: &[usize],
) -> FundamentalSupernodes {
    let n = etree.n;
    if n == 0 {
        return FundamentalSupernodes {
            snode_starts: Vec::new(),
            snode_ncols: Vec::new(),
            snode_parent: Vec::new(),
        };
    }

    let mut snode_id = vec![0usize; n];
    let mut snode_starts: Vec<usize> = Vec::new();

    let mut n_children = vec![0usize; n];
    for &p in etree.parent.iter().flatten() {
        n_children[p] += 1;
    }

    snode_starts.push(0);
    snode_id[0] = 0;
    for j in 1..n {
        let same_snode = etree.parent[j - 1] == Some(j)
            && col_counts[j] + 1 == col_counts[j - 1]
            && n_children[j] == 1;
        if same_snode {
            snode_id[j] = snode_id[j - 1];
        } else {
            snode_id[j] = snode_starts.len();
            snode_starts.push(j);
        }
    }

    let n_snodes = snode_starts.len();
    let mut snode_ncols = vec![0usize; n_snodes];
    let mut snode_parent: Vec<Option<usize>> = vec![None; n_snodes];
    for j in 0..n {
        snode_ncols[snode_id[j]] += 1;
    }
    for s in 0..n_snodes {
        let last_col = snode_starts[s] + snode_ncols[s] - 1;
        if let Some(p) = etree.parent[last_col] {
            snode_parent[s] = Some(snode_id[p]);
        }
    }

    FundamentalSupernodes {
        snode_starts,
        snode_ncols,
        snode_parent,
    }
}

/// Dense-LDLᵀ flop count for a trapezoidal front of `ncol` eliminated
/// columns and `nrow` total rows:
/// `Σ_{k=0}^{ncol-1} (nrow-k)² = S(nrow) - S(nrow-ncol)` with
/// `S(x) = x(x+1)(2x+1)/6`.
///
/// Used only by the opt-in `SupernodeParams::merge_flop_budget` guard,
/// where the absolute scale is irrelevant — only differences between
/// candidate merges matter. `u128` because `S(x)` is cubic and `nrow`
/// reaches the thousands on wide Schur complements.
pub(crate) fn front_flops(ncol: usize, nrow: usize) -> u128 {
    // `nrow >= ncol` holds for every front the caller constructs
    // (`nrow` is built with `.max(ncol)`), but clamp rather than
    // underflow if that ever stops being true.
    let s = |x: u128| x * (x + 1) * (2 * x + 1) / 6;
    let nrow = nrow as u128;
    let ncol = (ncol as u128).min(nrow);
    s(nrow) - s(nrow - ncol)
}

/// Predict desired merges (Phase 2.12) for the SSIDS-style column
/// renumbering. Runs the same fundamental-supernode detection and
/// SSIDS size rule as `find_supernodes`, but **does not enforce
/// adjacency** — the caller uses the merge predictions to drive a
/// merge-biased postorder that *makes* the merges adjacent in the
/// re-postordered numbering.
///
/// Returns a vector `desired_merges` of length `n` where, for each
/// column `c`, `desired_merges[c] = Some(parent_first_col)` indicates
/// that the fundamental supernode containing `c` should be merged
/// into its parent fundamental supernode (whose first column is
/// `parent_first_col`). Columns belonging to non-merging
/// supernodes — and the parent supernode of every merge — get `None`.
///
/// The encoding is per-column (not per-supernode) so the caller can
/// drive a per-node bias on the etree directly.
pub(crate) fn predict_merges(
    etree: &EliminationTree,
    col_counts: &[usize],
    params: &SupernodeParams,
) -> Vec<bool> {
    let n = etree.n;
    let mut bias = vec![false; n];
    if n == 0 {
        return bias;
    }
    let fund = find_fundamental_supernodes(etree, col_counts);
    let n_snodes = fund.snode_starts.len();

    // Children to place next to their parent, as `(child, parent)`, and
    // the parents that keep that place for a child merged by size.
    let mut zero_fill_children: Vec<(usize, usize)> = Vec::new();
    let mut has_size_child = vec![false; n_snodes];

    // For each fundamental supernode, decide whether it would merge
    // into its parent under the SSIDS size rule.
    for s in 0..n_snodes {
        let p = match fund.snode_parent[s] {
            Some(p) => p,
            None => continue,
        };
        let child_ncol = fund.snode_ncols[s];
        let parent_ncol = fund.snode_ncols[p];

        // SSIDS rule (mirrors find_supernodes Step 2):
        // 1. Trivial chain: parent has 1 col, parent.col_count + 1 == child.last_col_count
        let s_first = fund.snode_starts[s];
        let p_first = fund.snode_starts[p];
        let child_last = s_first + child_ncol - 1;
        let trivial_chain = parent_ncol == 1 && col_counts[p_first] + 1 == col_counts[child_last];
        // 2. Size-based: both < nemin
        let size_based = child_ncol < params.nemin && parent_ncol < params.nemin;

        // 3. Zero fill, as in `find_supernodes` (issue #266).
        let zero_fill = params.merge_zero_fill
            && col_counts[s_first].max(child_ncol) - child_ncol
                == col_counts[p_first].max(parent_ncol);

        // Same cost-model guard as `find_supernodes`. It has to be
        // mirrored here or the `Renumber` strategy would bias the
        // postorder towards merges that the guard then rejects,
        // producing a column numbering optimized for a merge set that
        // never happens.
        let budget_ok = match params.merge_flop_budget {
            None => true,
            Some(budget) => {
                let merged_ncol = child_ncol + parent_ncol;
                // Fundamental supernodes here, so each individual height is
                // exactly `col_counts[first]`; only the *merged* height needs
                // the issue #128 item E union rule (`child_ncol + nrow_p`),
                // kept identical to the `find_supernodes` guard above.
                let nrow_c = col_counts[s_first].max(child_ncol);
                let nrow_p = col_counts[p_first].max(parent_ncol);
                let nrow_m = child_ncol + nrow_p;
                front_flops(merged_ncol, nrow_m)
                    .saturating_sub(front_flops(child_ncol, nrow_c))
                    .saturating_sub(front_flops(parent_ncol, nrow_p))
                    <= budget
            }
        };

        if (trivial_chain || size_based) && budget_ok {
            // Mark every column of this child supernode as "biased
            // late" — its subtree should be emitted adjacent to its
            // parent in the merge-biased postorder.
            bias[s_first..s_first + child_ncol].fill(true);
            has_size_child[p] = true;
        } else if zero_fill && budget_ok {
            zero_fill_children.push((s, p));
        }
    }

    // A zero-fill child must not take the place of a size merge (issue
    // #275). It could not merge after one either: the parent then has the
    // sibling's columns, which the child does not reach.
    for (s, p) in zero_fill_children {
        if !has_size_child[p] {
            let first = fund.snode_starts[s];
            bias[first..first + fund.snode_ncols[s]].fill(true);
        }
    }

    bias
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::csc::CscMatrix;
    use crate::symbolic::column_counts::column_counts;

    fn snode(ncol: usize, nrow: usize, children: Vec<usize>) -> Supernode {
        Supernode {
            first_col: 0,
            ncol,
            nrow,
            children,
            delayed_capacity: usize::MAX,
        }
    }

    /// Issue #215. Oracle: capacities computed by hand from
    /// `min(subtree_ncol − own_ncol, max(3·nrow, 4096 − nrow))`.
    /// The old K·own_ncol cap gives 64, 400 and 16 at nodes 2, 4 and 6.
    #[test]
    fn delayed_capacity_bounds_front_growth_not_own_width() {
        let mut s = vec![
            snode(16, 256, vec![]),      // 0: leaf
            snode(300, 400, vec![]),     // 1: leaf
            snode(16, 256, vec![0, 1]),  // 2: worst 316 binds
            snode(20000, 20000, vec![]), // 3: leaf
            snode(100, 2000, vec![3]),   // 4: 3·2000 = 6000 binds
            snode(10000, 10000, vec![]), // 5: leaf
            snode(4, 50, vec![5]),       // 6: 4096 − 50 = 4046 binds
        ];
        assign_delayed_capacities(&mut s);
        let caps: Vec<usize> = s.iter().map(|n| n.delayed_capacity).collect();
        assert_eq!(caps, vec![0, 0, 316, 0, 6000, 0, 4046]);
    }

    /// A front wider than the row floor gets the 3·nrow regime, and the
    /// floor term must not underflow.
    #[test]
    fn delayed_capacity_floor_term_saturates_on_wide_fronts() {
        let mut s = vec![snode(9000, 9000, vec![]), snode(10, 5000, vec![0])];
        assign_delayed_capacities(&mut s);
        assert_eq!(s[1].delayed_capacity, 9000); // min(9000, 15000)
    }

    /// Oracle: hand-summed `Σ_{k=0}^{ncol-1} (nrow-k)²`. Written out
    /// term by term so the closed form is checked against arithmetic
    /// done independently of it.
    #[test]
    fn front_flops_matches_hand_summation() {
        assert_eq!(front_flops(1, 2), 4); // 2²
        assert_eq!(front_flops(2, 2), 5); // 2² + 1²
        assert_eq!(front_flops(3, 5), 50); // 5² + 4² + 3²
        assert_eq!(front_flops(4, 4), 30); // 4² + 3² + 2² + 1²
                                           // Σ_{j=1}^{16} j² = 16·17·33/6 = 1496 — the clnlbeam case in
                                           // dev/research/amalgamation-cost-model-2026-08-09.md §4.
        assert_eq!(front_flops(16, 16), 1496);
        assert_eq!(front_flops(0, 9), 0);
        // Brute-force agreement over a range, independent of the closed form.
        for nrow in 0..40usize {
            for ncol in 0..=nrow {
                let brute: u128 = (0..ncol).map(|k| ((nrow - k) as u128).pow(2)).sum();
                assert_eq!(front_flops(ncol, nrow), brute, "ncol={ncol} nrow={nrow}");
            }
        }
    }

    /// The clnlbeam pathology in miniature: a chain whose `col_counts`
    /// are 2, so amalgamating under the size rule builds fronts far
    /// wider than the pattern justifies. `merge_flop_budget = Some(0)`
    /// must reject exactly those merges, while `None` must reproduce
    /// the historical rule bit-for-bit.
    #[test]
    fn merge_flop_budget_rejects_fill_inflating_chain_merges() {
        let n = 12;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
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
        let m = CscMatrix::from_triplets(n, &rows, &cols, &vals).expect("csc");
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let base = SupernodeParams {
            nemin: 16,
            ..Default::default()
        };
        let guarded = SupernodeParams {
            nemin: 16,
            merge_flop_budget: Some(0),
            ..Default::default()
        };

        let unguarded = find_supernodes(&etree, &counts, &base);
        let capped = find_supernodes(&etree, &counts, &guarded);

        // Column coverage is a conservation law: the guard changes how
        // columns are grouped, never how many there are.
        let total = |s: &[Supernode]| s.iter().map(|x| x.ncol).sum::<usize>();
        assert_eq!(total(&unguarded), n);
        assert_eq!(total(&capped), n);

        // nemin=16 > n, so the size rule merges the whole chain into one
        // wide front; the budget must refuse and leave it fragmented.
        assert!(
            capped.len() > unguarded.len(),
            "budget=0 did not suppress any merge: {} vs {} supernodes",
            capped.len(),
            unguarded.len()
        );
        let widest_capped = capped.iter().map(|s| s.ncol).max().unwrap_or(0);
        let widest_unguarded = unguarded.iter().map(|s| s.ncol).max().unwrap_or(0);
        assert!(
            widest_capped < widest_unguarded,
            "budget=0 left a front as wide as the unguarded rule ({widest_capped})"
        );

        // A budget far above any merge this fixture can propose must be
        // indistinguishable from the historical rule.
        let generous = SupernodeParams {
            nemin: 16,
            merge_flop_budget: Some(u128::MAX),
            ..Default::default()
        };
        let wide_open = find_supernodes(&etree, &counts, &generous);
        assert_eq!(wide_open.len(), unguarded.len());
        for (a, b) in wide_open.iter().zip(unguarded.iter()) {
            assert_eq!((a.first_col, a.ncol, a.nrow), (b.first_col, b.ncol, b.nrow));
        }
    }

    #[test]
    fn test_supernodes_tridiagonal() {
        // Tridiagonal 4x4: col_counts = [2, 2, 2, 1]
        // Columns 2,3 form a fundamental supernode (parent[2]=3, counts[3]+1=counts[2])
        // Columns 0 and 1 are singletons
        let m =
            CscMatrix::from_triplets(4, &[0, 1, 1, 2, 2, 3, 3], &[0, 0, 1, 1, 2, 2, 3], &[1.0; 7])
                .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        // With nemin=1, we get 3 supernodes: {0}, {1}, {2,3}
        let params = SupernodeParams {
            nemin: 1,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);
        assert_eq!(snodes.len(), 3);

        let total_cols: usize = snodes.iter().map(|s| s.ncol()).sum();
        assert_eq!(total_cols, 4);
    }

    #[test]
    fn test_supernodes_tridiagonal_amalgamated() {
        // With large nemin, all singletons should be amalgamated into one
        let m =
            CscMatrix::from_triplets(4, &[0, 1, 1, 2, 2, 3, 3], &[0, 0, 1, 1, 2, 2, 3], &[1.0; 7])
                .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = SupernodeParams {
            nemin: 32,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);

        // All 4 columns should be amalgamated into 1 supernode
        let total_cols: usize = snodes.iter().map(|s| s.ncol()).sum();
        assert_eq!(total_cols, 4);
        assert_eq!(snodes.len(), 1);
    }

    /// Issue #128 item E: after a size-based merge, `nrow` must be the
    /// cardinality of the *union* of the merged supernodes' row sets. The old
    /// proxy `col_counts[first_col].max(ncol)` sees only the child's column
    /// pattern and misses rows that only the parent contributes.
    ///
    /// Fixture (lower triangle stored; `x` = structural entry):
    ///
    /// ```text
    ///        c0 c1 c2 c3 c4
    ///   r0    x
    ///   r1    x  x
    ///   r2       x  x
    ///   r3          x  x
    ///   r4          x  x  x
    /// ```
    ///
    /// Hand-computed symbolic factor (no fill beyond the pattern here):
    ///
    /// - `struct(L[*,0]) = {0,1}`  (column 0's entries)
    /// - `struct(L[*,1]) = {1,2}`  (column 1's entries; the update from
    ///   child 0 contributes `{1}`, already present)
    /// - `struct(L[*,2]) = {2,3,4}`, `struct(L[*,3]) = {3,4}`,
    ///   `struct(L[*,4]) = {4}`
    ///
    /// so `col_counts = [2, 2, 3, 2, 1]` and the etree is the chain
    /// `0 -> 1 -> 2 -> 3 -> 4`. Columns 2,3,4 are nested, forming one
    /// fundamental supernode; columns 0 and 1 are singletons.
    ///
    /// At `nemin = 2` the two singletons merge. The merged supernode spans
    /// columns `{0,1}` and its row set is
    /// `struct(L[*,0]) union struct(L[*,1]) = {0,1} union {1,2} = {0,1,2}`
    /// — **three** rows, where the old proxy gave `col_counts[0].max(2) = 2`.
    #[test]
    fn issue_128e_merged_nrow_is_union_cardinality() {
        let rows = [0usize, 1, 1, 2, 2, 3, 4, 3, 4, 4];
        let cols = [0usize, 0, 1, 1, 2, 2, 2, 3, 3, 4];
        let m = CscMatrix::from_triplets(5, &rows, &cols, &[1.0; 10]).unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        // Guard the oracle's premises, so a change to the etree or the count
        // algorithm fails here loudly rather than silently invalidating the
        // hand computation above.
        assert_eq!(counts, vec![2, 2, 3, 2, 1], "column counts changed");
        assert_eq!(
            etree.parent,
            vec![Some(1), Some(2), Some(3), Some(4), None],
            "elimination tree changed"
        );

        // Unmerged: nrow is exactly col_counts[first_col] for every
        // fundamental supernode. This is the case the old proxy got right.
        let singles = find_supernodes(
            &etree,
            &counts,
            &SupernodeParams {
                nemin: 1,
                ..Default::default()
            },
        );
        assert_eq!(
            singles
                .iter()
                .map(|s| (s.first_col, s.ncol(), s.nrow))
                .collect::<Vec<_>>(),
            vec![(0, 1, 2), (1, 1, 2), (2, 3, 3)],
            "fundamental supernode layout changed"
        );

        // Merged: nemin=2 amalgamates the {0} and {1} singletons.
        let merged = find_supernodes(
            &etree,
            &counts,
            &SupernodeParams {
                nemin: 2,
                ..Default::default()
            },
        );
        let low = merged
            .iter()
            .find(|s| s.first_col == 0)
            .expect("a supernode must start at column 0");
        assert_eq!(low.ncol(), 2, "columns 0 and 1 should have merged");
        assert_eq!(
            low.nrow, 3,
            "merged nrow must be the union cardinality |{{0,1,2}}| = 3"
        );

        // And the fixture really does exercise the undercount: the proxy this
        // replaces would have produced 2 here, so a revert fails the test.
        let old_proxy = counts[low.first_col].max(low.ncol());
        assert_eq!(old_proxy, 2, "fixture no longer triggers the undercount");
        assert!(
            low.nrow > old_proxy,
            "issue #128 item E: nrow {} must exceed the old proxy {old_proxy}",
            low.nrow
        );
    }
}
