//! Sparse unsymmetric LU factorization (left-looking, Gilbert–Peierls style).
//!
//! Factors `P A Q = L U` with threshold partial pivoting. `Q` is the
//! fill-reducing column ordering from [`SparseLuSymbolic`]; `P` is the row
//! permutation from pivoting. `L` is unit lower triangular (strict-lower stored
//! CSC, unit diagonal implicit); `U` is upper triangular stored row-wise (CSR,
//! strict-upper, plus an explicit diagonal) so the Forrest–Tomlin update can do
//! row operations on it. Both are in pivot-position coordinates.
//!
//! Each column `k` (processing original column `qcol[k]`) is computed by a
//! forward substitution `L w = A(:,qcol[k])`, output-sensitive via a
//! Gilbert–Peierls depth-first reach: the numeric solve runs only over the
//! pivot positions reachable from the nonzeros of `A(:,qcol[k])`.

use super::row_store::RowStore;
use super::scaling::{compute_lu_scale, LuScale};
use super::sparse_symbolic::SparseLuSymbolic;
use super::{LuParams, LuPivoting, LuScaling, LuSingularAction, RefactorCause};
use crate::error::FeralError;
use crate::lu::sparse_matrix::SparseColMatrix;

/// One elementary operation of a Forrest–Tomlin update's row elimination,
/// recorded so it can be replayed on a solve vector (and transposed for btran).
/// The logical permutation lives in `uperm`, not here. The plain FT pass emits
/// only `Axpy`s; the pivot-searching rescue pass (issue #112) additionally
/// emits `Swap`s for its Bartels–Golub row interchanges.
#[derive(Debug, Clone)]
pub(super) enum FtOp {
    /// `target_row -= mult · src_row` (Gauss elimination of a sub-diagonal).
    Axpy {
        target: usize,
        src: usize,
        mult: f64,
    },
    /// Rows `a` and `b` of `U` exchanged contents (a Bartels–Golub
    /// interchange): the matching solve-vector entries swap with them. A
    /// transposition is its own transpose, so `apply_transpose` performs the
    /// same swap (in the reversed op walk).
    Swap { a: usize, b: usize },
}

/// One Forrest–Tomlin column-replacement update: the sequence of elementary row
/// operations (partial-pivot swaps + eliminations) that re-triangularized `U`
/// after the spike was inserted. The base `L` is never touched; these ops are
/// replayed on the solve vector between the `L`-solve and the `U`-solve in
/// `ftran` (transposed, in reverse, between `Uᵀ` and `Lᵀ` in `btran`). Because
/// the bump is local and sparse, each eta is `O(bump)` — no dense `τ`.
#[derive(Debug, Clone)]
pub(super) struct FtEta {
    pub ops: Vec<FtOp>,
}

impl FtEta {
    /// Apply this elimination `E` forward to `y` (`y ← E y`).
    pub(super) fn apply_forward(&self, y: &mut [f64]) {
        for op in self.ops.iter() {
            match *op {
                FtOp::Axpy { target, src, mult } => y[target] -= mult * y[src],
                FtOp::Swap { a, b } => y.swap(a, b),
            }
        }
    }

    /// Apply `Eᵀ` to `y` (reverse the ops, transpose each).
    pub(super) fn apply_transpose(&self, y: &mut [f64]) {
        for op in self.ops.iter().rev() {
            match *op {
                FtOp::Axpy { target, src, mult } => y[src] -= mult * y[target],
                FtOp::Swap { a, b } => y.swap(a, b),
            }
        }
    }
}

/// Sparse LU factorization of a square basis.
#[derive(Debug, Clone)]
pub struct SparseLu {
    pub(super) m: usize,
    // L: unit lower triangular, strict-lower stored CSC, pivot-position rows.
    pub(super) l_col_ptr: Vec<usize>,
    pub(super) l_row_idx: Vec<usize>,
    pub(super) l_val: Vec<f64>,
    // U: upper triangular, one sorted row per pivot position, each row a list
    // of `(column_position, value)` with column >= row and the diagonal entry
    // FIRST (column == row). Mutable per-row storage so the Forrest–Tomlin
    // update can do in-place row operations; packed in one buffer so passes
    // over the rows read memory in order (issue #232).
    pub(super) u_rows: RowStore<(usize, f64)>,
    /// `perm[k]` = original row in pivot position `k` (`(P a)[k] = a[perm[k]]`).
    pub(super) perm: Vec<usize>,
    /// Inverse of `perm`: `perm_inv[orig_row] = pivot_position`. Used to seed the
    /// sparse spike solve in the Forrest–Tomlin update.
    pub(super) perm_inv: Vec<usize>,
    /// Forrest–Tomlin triangular order. `U` is upper triangular **in `uperm`
    /// order**: `uperm_inv[rank]` is the pivot position at triangular rank `rank`.
    /// Identity at factor time (so the whole pre-update world is byte-identical);
    /// each column-replacement update composes one cyclic shift of a bump's rank
    /// range into it (`dev/research/ft-row-elimination-design-2026-06-21.md`). The
    /// solves walk `U` in `uperm_inv` order; `L`, `P`, `Q`, and the etas stay in
    /// fixed pivot-position coordinates and are never relabeled.
    pub(super) uperm_inv: Vec<usize>,
    /// Forward triangular order: `uperm[pos]` is the rank of pivot position `pos`
    /// (inverse of `uperm_inv`). The update reads it to place the leaving column
    /// and the spike support in rank space. Identity at factor time.
    pub(super) uperm: Vec<usize>,
    /// Column order: factorization column `k` is original column `qcol[k]`.
    pub(super) qcol: Vec<usize>,
    /// Inverse of `qcol`: `qcol_inv[original_col] = column_position`.
    pub(super) qcol_inv: Vec<usize>,
    /// Column-wise index of `U`'s off-diagonal entries: `u_above[c]` is the
    /// sorted list of pivot positions `i != c` with `U[i,c] != 0`. Lets the FT
    /// update find column `r`'s existing entries (for in-place replacement)
    /// without scanning all rows. Indexes *all* off-diagonal holders (not just
    /// rows `i < c`): after a Forrest–Tomlin symmetric permutation a column can
    /// hold entries at positions whose rank is above it but whose position index
    /// is below it. Maintained across updates; not used by the solves.
    pub(super) u_above: RowStore<usize>,
    /// Forrest–Tomlin column-replacement updates applied since the last
    /// factor/refactor. Each is a replayable bump elimination (`O(bump)`), so
    /// warm solves stay sparse (no dense eta chain).
    pub(super) etas: Vec<FtEta>,
    /// Running growth monitor: the ‖U‖∞ element-growth high-water ratio
    /// (largest `max|U|` over the updates ÷ [`Self::u_max0`]). Compounds across
    /// a chain of updates, unlike a max-single-multiplier monitor (L5).
    pub(super) growth: f64,
    /// `max|U|` immediately after factor — denominator of the element-growth
    /// monitor. Floored away from zero.
    pub(super) u_max0: f64,
    /// `max|A|` of the (scaled) factored matrix — the same singularity-tolerance
    /// reference the factor uses (`zero_pivot_tol · a_max`). The update anchors
    /// its bump-pivot ztol here, **not** to `u_max0`: on high-growth bases
    /// `u_max0 ≫ a_max`, so a `u_max0`-anchored ztol spuriously rejects healthy
    /// `O(a_max)` bump pivots — and since `refactor()` reproduces the same
    /// high-growth factor, update→refactor→retry livelocks (issue #118).
    pub(super) a_max: f64,
    /// Row-wise column index of `L`: `l_row_cols[l_row_ptr[i]..l_row_ptr[i+1]]`
    /// lists the columns `k` with `L[i,k] != 0`. `L` is stored CSC, which gives
    /// the rows of a column but not the columns of a row — and the columns of a
    /// row are exactly the edges the reach-limited `Lᵀ` solve walks
    /// (issue #161B). Built once at factor time and valid for the life of the
    /// factor, because the Forrest–Tomlin update never touches the base `L`.
    /// **Empty** unless [`LuParams::hyper_sparse_max_density`] is nonzero, so
    /// the feature-off path allocates nothing for it.
    pub(super) l_row_ptr: Vec<usize>,
    pub(super) l_row_cols: Vec<usize>,
    /// Workspace for the sparse-in / sparse-out solves
    /// ([`SparseLu::ftran_sparse`]). Allocated lazily on first use, so a caller
    /// that only uses the dense entry points never pays for it.
    pub(super) hyper: super::sparse_hyper::HyperWork,
    /// Scratch for the reach-limited triangular sweeps. Empty (and unusable,
    /// which [`SparseLu::reach_cap`] detects) unless the route is enabled.
    pub(super) reach: super::sparse_solve::ReachWork,
    /// Total Gilbert–Peierls reach nodes visited during the factor — a
    /// structural scalability witness (`O(nnz(U))`, not `O(n²)`).
    pub(super) reach_visits: usize,
    /// True when the post-triangularization bump was factored by the dense
    /// kernel (`LuParams::dense_bump_max_dim`). The route falls back to the
    /// sparse kernel silently whenever its structural preconditions do not
    /// hold, so a caller measuring it must read this rather than infer it from
    /// the parameter.
    pub(super) used_dense_bump: bool,
    /// True when the factorization used threshold-Markowitz pivoting rather
    /// than the caller's column order. Like `used_dense_bump`, this exists so
    /// a measurement can assert which route ran instead of inferring it from
    /// the parameter.
    pub(super) used_markowitz: bool,
    /// Dimension of the residual bump after triangularization.
    pub(super) bump_dim: usize,
    pub(super) params: LuParams,
    /// Two-sided scaling of the factored matrix (identity when unscaled).
    pub(super) scale: LuScale,
    /// `scale.is_identity()`, computed once per factor. Every `ftran` and
    /// `btran` branches on it; recomputing it there read all three scale
    /// vectors (`3m` values) per solve, about a third of a solve's
    /// instructions at m = 17 470 (issue #232).
    pub(super) scale_identity: bool,
    /// Inverse of `scale.rperm` (original row -> scaled-row position), so the
    /// sparse FT update can map an entering column's nonzeros into spike space
    /// without an `O(n)` scan.
    pub(super) scale_rperm_inv: Vec<usize>,
    pub(super) scratch: Vec<f64>,
    /// Reusable length-`m` boolean marker for the FT update's sparse spike
    /// (tracks touched positions so they can be cleared in `O(touched)`).
    pub(super) scratch_mark: Vec<bool>,
    /// Dedicated length-`m` work buffer for the FT update's sparse spike, kept
    /// zeroed between updates. Separate from `scratch` (which the solves dirty),
    /// so `compute_spike`'s sparse scatter can assume a clean buffer.
    pub(super) ft_work: Vec<f64>,
    /// Pooled length-`m` buffer for the scaled `ftran`/`btran` wrappers' inner
    /// RHS (`bt`); distinct from `scratch`, which the core solve dirties (L3).
    pub(super) scratch_b: Vec<f64>,
    /// Pooled length-`m` residual buffer for iterative refinement (`r`);
    /// distinct from `scratch`/`scratch_b`, which the inner solve uses (L3).
    pub(super) scratch_c: Vec<f64>,
    /// Pooled length-`m` buffer holding the refinement's original-RHS snapshot
    /// (`a`); live across the whole refine loop, so it cannot reuse the others.
    pub(super) scratch_d: Vec<f64>,
    /// FT-update row-elimination scratch (see
    /// `dev/research/ft-row-elimination-design-2026-06-21.md`). `ft_rw` is a
    /// length-`m` dense scatter of the pivotal row during the single-row
    /// elimination, kept zeroed between updates (cleared via `targets_scratch`,
    /// which doubles as its touched-position list). `row_pool` is a free-list of
    /// `U`-row buffers recycled when rebuilding changed rows. All are *churn*
    /// buffers: taken via `mem::take` into locals at the top of the update and
    /// restored on every return path; contents are cleared and refilled, never
    /// read across calls.
    pub(super) ft_rw: Vec<f64>,
    /// Neumaier (Kahan–Babuška) compensation terms for `ft_rw`: `ft_rw[c] +
    /// ft_rw_comp[c]` is the working-row value. The FT sweep's fixed pivot
    /// order can cancel the bump diagonal to exactly `0.0` on a nonsingular
    /// basis when an intermediate grows past `|true value|/ε` — the absorbed
    /// low-order bits are unrecoverable by any pivot re-ordering (issue #112,
    /// `dev/research/issue-112-bg-update.md` §UPDATE), so the scatter adds are
    /// compensated instead. Kept zeroed between updates, like `ft_rw`.
    pub(super) ft_rw_comp: Vec<f64>,
    pub(super) targets_scratch: Vec<usize>,
    /// Length-`m` membership marker for `targets_scratch` (the `ft_rw` touched
    /// list), keeping that list duplicate-free — the pivot-searching rescue
    /// gathers the working row straight out of `ft_rw`, which a
    /// duplicate-tolerant touched list would make ambiguous. All-false between
    /// updates, like `scratch_mark`.
    pub(super) ft_touch_mark: Vec<bool>,
    pub(super) row_pool: Vec<Vec<(usize, f64)>>,
    /// FT-update rollback/reindex snapshot pools. `saved_scratch` is the reused
    /// outer `(row, old_content)` vec; `saved_pool` is a free-list of the inner
    /// row buffers. The per-changed-row clone at the top of `update_sparse` was
    /// the dominant remaining per-update allocation after the bump-loop pools;
    /// recycling these buffers across updates removes it. On the rare rollback
    /// path the saved buffers move back into `u_rows` and a `NeedsRefactor`
    /// rebuilds the whole `SparseLu` (pools included), so no leak accumulates.
    pub(super) saved_scratch: Vec<(usize, Vec<(usize, f64)>)>,
    pub(super) saved_pool: Vec<Vec<(usize, f64)>>,
    /// True per-update **build** cost (scalar multiply-adds) of the most recent
    /// committed column-replacement update: the spike solve (`compute_spike`)
    /// plus the row-elimination scatters (`eliminate_pivot_row`). Unlike
    /// [`Self::last_eta_ops`] (a *solve-replay* op count, O(1) per op), this
    /// tracks the work proportional to the factor fill — the cost that grows
    /// O(factor_nnz) on dense-inverse bases (issue #89). Zero after factor.
    pub(super) last_update_work: usize,
    /// Cumulative [`Self::last_update_work`] across all updates since the last
    /// factor/refactor. The signal callers use to schedule refactorization
    /// (`update_work() >= factor_nnz()` ⇒ the update chain has cost about one
    /// refactor; see [`Self::should_refactor`]). Reset to zero by factor.
    pub(super) update_work_total: usize,
    /// Cause + magnitude of the most recent [`SparseLu::update`] that returned
    /// [`FeralError::NeedsRefactor`]. `None` after a fresh factor/refactor;
    /// untouched by a successful update (read only after an `Err`). The magnitude
    /// is a growth ratio, update count, or `|pivot|` per the cause. See issue #95.
    pub(super) last_refactor: Option<(RefactorCause, f64)>,
    /// Total Bartels–Golub row interchanges performed by committed updates
    /// since the last factor/refactor (only nonzero when
    /// [`LuParams::update_pivot_search`] is enabled; issue #112). Zero after
    /// factor/refactor.
    pub(super) pivot_search_swaps: usize,
    /// The threshold-Markowitz elimination's working storage, kept only by
    /// [`SparseLu::refactor_markowitz`] so the next in-place refactor reuses
    /// it (issue #232). Empty after a fresh factor, so a factor that is only
    /// held does not carry it. Never read across calls: it is a source of
    /// buffers, not state.
    pub(super) markowitz_work: super::markowitz::MarkowitzWork,
}

impl SparseLu {
    /// A 0x0 factorization holding no memory: the shell [`assemble_into`]
    /// fills. Never handed to a caller as-is.
    fn empty() -> Self {
        SparseLu {
            m: 0,
            l_col_ptr: Vec::new(),
            l_row_idx: Vec::new(),
            l_val: Vec::new(),
            u_rows: RowStore::default(),
            perm: Vec::new(),
            perm_inv: Vec::new(),
            uperm_inv: Vec::new(),
            uperm: Vec::new(),
            qcol: Vec::new(),
            qcol_inv: Vec::new(),
            u_above: RowStore::default(),
            etas: Vec::new(),
            growth: 1.0,
            u_max0: f64::MIN_POSITIVE,
            a_max: 0.0,
            l_row_ptr: Vec::new(),
            l_row_cols: Vec::new(),
            hyper: super::sparse_hyper::HyperWork::default(),
            reach: super::sparse_solve::ReachWork::disabled(),
            reach_visits: 0,
            used_dense_bump: false,
            used_markowitz: false,
            bump_dim: 0,
            params: LuParams::default(),
            scale: LuScale::identity(0),
            scale_identity: true,
            scale_rperm_inv: Vec::new(),
            scratch: Vec::new(),
            scratch_mark: Vec::new(),
            ft_work: Vec::new(),
            scratch_b: Vec::new(),
            scratch_c: Vec::new(),
            scratch_d: Vec::new(),
            ft_rw: Vec::new(),
            ft_rw_comp: Vec::new(),
            targets_scratch: Vec::new(),
            ft_touch_mark: Vec::new(),
            row_pool: Vec::new(),
            saved_scratch: Vec::new(),
            saved_pool: Vec::new(),
            last_update_work: 0,
            update_work_total: 0,
            last_refactor: None,
            pivot_search_swaps: 0,
            markowitz_work: super::markowitz::MarkowitzWork::default(),
        }
    }

    /// Issue #262: every stored L and U value must be finite.
    fn check_factor_finite(&self) -> Result<(), FeralError> {
        super::check_lu_factor_finite(
            self.l_val
                .iter()
                .copied()
                .chain(self.u_rows.iter().flat_map(|r| r.iter().map(|&(_, v)| v))),
        )
    }

    /// Factor `a` using the column ordering in `symbolic`.
    pub fn factor(
        a: &SparseColMatrix,
        symbolic: &SparseLuSymbolic,
        params: LuParams,
    ) -> Result<Self, FeralError> {
        let lu = Self::factor_unchecked(a, symbolic, params)?;
        lu.check_factor_finite()?;
        Ok(lu)
    }

    fn factor_unchecked(
        a: &SparseColMatrix,
        symbolic: &SparseLuSymbolic,
        params: LuParams,
    ) -> Result<Self, FeralError> {
        params.validate()?;
        let m = a.m;
        // Checked before the dispatch below, not after: `Markowitz` ignores
        // `symbolic`, but a caller who hands us a symbolic for the wrong
        // dimension has a bug either way and should hear about it on both
        // routes rather than only on one.
        if symbolic.m != m {
            return Err(FeralError::DimensionMismatch {
                expected: m,
                got: symbolic.m,
            });
        }
        // `Markowitz` chooses its own column order, so `symbolic` carries no
        // ordering information on that route and is deliberately unused beyond
        // the dimension check. The default is `Markowitz` (#171); callers
        // comparing orderings must pin `GilbertPeierls`. `used_markowitz()`
        // reports which rule ran.
        if params.pivoting.is_markowitz() {
            return Self::factor_markowitz_unchecked(a, params);
        }
        // Scaling: factor Ã = D_row Π A D_col (pattern is invariant under row
        // permutation/scaling, so the column ordering `symbolic` still applies).
        let (scale, scaled) = if params.scaling == LuScaling::None {
            (LuScale::identity(m), None)
        } else {
            let scale = compute_lu_scale(a, params.scaling)?;
            let mat = scale.apply_sparse(a)?;
            (scale, Some(mat))
        };
        let a: &SparseColMatrix = scaled.as_ref().unwrap_or(a);

        let qcol = symbolic.qcol.clone();
        let qcol_inv = symbolic.qcol_inv.clone();

        let mut w = vec![0.0_f64; m];
        let mut mark = vec![false; m];
        let mut touched: Vec<usize> = Vec::new();
        let mut pinv: Vec<isize> = vec![-1; m];
        let mut perm = vec![0usize; m]; // pivot pos -> orig row

        let mut l_col_ptr = Vec::with_capacity(m + 1);
        let mut l_row_idx: Vec<usize> = Vec::new(); // original rows, remapped later
        let mut l_val: Vec<f64> = Vec::new();
        l_col_ptr.push(0);
        let mut u_col_ptr = Vec::with_capacity(m + 1);
        let mut u_row_idx: Vec<usize> = Vec::new();
        let mut u_val: Vec<f64> = Vec::new();
        u_col_ptr.push(0);
        let mut u_diag = vec![0.0_f64; m];

        // Gilbert–Peierls symbolic workspace: depth-first reach of each column.
        let mut reach_mark = vec![false; m];
        let mut reach: Vec<usize> = Vec::new();
        let mut dfs_stack: Vec<usize> = Vec::new();

        let utol = params.pivot_threshold;
        // L6 (dev/research/repo-review-2026-06-09.md): scale the zero-pivot
        // tolerance by the matrix magnitude, matching the dense path. An absolute
        // `zero_pivot_tol` declared a uniformly small but perfectly conditioned
        // basis singular and gave a large-magnitude basis effectively no
        // singularity detection. `a_max == 0` only for the (genuinely singular)
        // zero matrix, where the exact-zero test still fires.
        let a_max = a.values.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        let ztol = params.zero_pivot_tol * a_max;
        let mut reach_visits = 0usize;

        // Post-triangularization dense-bump route (opt-in via
        // `dense_bump_max_dim`). The peel leaves a small bump whose *factor* is
        // dense even when its input is sparse; a blocked dense kernel beats the
        // sparse scatter kernel there by a wide margin. Taken only if the front
        // block really did emit an empty `L` — see `bump_dense_ok` below.
        let bump_lo = symbolic.bump_lo;
        let bump_hi = symbolic.bump_hi;
        let bump_dim = bump_hi.saturating_sub(bump_lo);
        // Two guards, because "bump == whole basis" arises two ways and only one
        // of them is a bump.
        //
        // 1. `natural`, `with_order`, `analyze` and `analyze_amd_only` claim
        //    `(0, m)` without ever triangularizing. Their "bump" is a default,
        //    not a measurement, so they are never eligible.
        // 2. `analyze_triangularized` reports `(0, m)` when a basis has nothing
        //    to peel. That
        //    *is* a measurement, but it says the peel failed to expose anything
        //    — so the argument for the dense kernel does not apply. The reason a
        //    peeled bump's factor is dense is that the peel already stripped the
        //    structure and left the irreducible core; with nothing stripped,
        //    ordinary sparsity still governs. Such a basis may go dense only
        //    within `dense_threshold`, the bound that governs whole-basis dense
        //    decisions (and which weighs density, not just dimension).
        //
        // Without guard 2 a `natural`-ordered *or* unpeelable tridiagonal
        // 3000x3000 under the cap goes 1.06 ms -> 100.1 ms and allocates a
        // 72 MB `m²` buffer.
        let peeled = bump_lo > 0 || bump_hi < m;
        let want_dense_bump = symbolic.triangularized
            && (peeled || bump_dim <= params.dense_threshold)
            && bump_dim >= 2
            && params.dense_bump_max_dim > 0
            && bump_dim <= params.dense_bump_max_dim
            && bump_hi <= m;
        // Bump rows, ascending — the complement of the peeled rows. Only needed
        // on the dense route.
        let mut bump_rows: Vec<usize> = Vec::new();
        let mut dense_done = false;

        let mut k = 0usize;
        while k < m {
            // --- dense bump splice -------------------------------------------
            // At the first bump position, factor the whole block at once and
            // emit every bump column's L/U, then jump past the block.
            if want_dense_bump && k == bump_lo && !dense_done {
                // The splice is valid only if every peeled position ahead of the
                // bump produced an EMPTY L column: that is the structural claim
                // that makes the bump block of `A` equal to the bump block of
                // `L^-1 A` (Suhl & Suhl). It holds for a correct peel, but a
                // numerically singular singleton routed through
                // `LuSingularAction::PerturbToEps` can pivot on some other row
                // and break it, so it is checked, never assumed.
                let front_l_empty = l_col_ptr.last() == Some(&0);
                if front_l_empty {
                    bump_rows = (0..m).filter(|&i| pinv[i] < 0).collect();
                    debug_assert_eq!(bump_rows.len(), m - bump_lo);
                    // Rows still unpivoted include the back block; keep only the
                    // ones whose column position lands in the bump. A back row's
                    // sole entry is in its own back column, so it is exactly the
                    // rows appearing in bump columns that matter — but the
                    // cheapest exact test is structural: a bump row is one with
                    // an entry in some bump column.
                    let mut in_bump = vec![false; m];
                    for &qj in &qcol[bump_lo..bump_hi] {
                        let (rows, _) = a.column(qj);
                        for &i in rows.iter() {
                            if pinv[i] < 0 {
                                in_bump[i] = true;
                            }
                        }
                    }
                    bump_rows.retain(|&i| in_bump[i]);
                }
                if front_l_empty && bump_rows.len() == bump_dim {
                    factor_bump_dense(
                        a,
                        &qcol,
                        &bump_rows,
                        bump_lo,
                        bump_hi,
                        &mut pinv,
                        &mut perm,
                        &mut u_diag,
                        &mut u_col_ptr,
                        &mut u_row_idx,
                        &mut u_val,
                        &mut l_col_ptr,
                        &mut l_row_idx,
                        &mut l_val,
                        a_max,
                        &params,
                    )?;
                    reach_visits += bump_dim * (bump_dim - 1) / 2;
                    dense_done = true;
                    k = bump_hi;
                    continue;
                }
                // Otherwise fall through to the sparse path for the whole bump.
            }

            // Scatter A(:, qcol[k]) into w.
            let (rows, vals) = a.column(qcol[k]);
            for (&i, &v) in rows.iter().zip(vals.iter()) {
                w[i] = v;
                if !mark[i] {
                    mark[i] = true;
                    touched.push(i);
                }
            }

            // Symbolic: depth-first reach of column k over the graph of L.
            // A pivot position p < k contributes to column k iff its pivot row
            // is reachable from the nonzeros of A(:,qcol[k]); edges run from a
            // column to the pivot positions of its (already-pivoted) rows. All
            // edges point to strictly larger positions, so ascending position
            // order is a valid topological order for the numeric solve.
            reach.clear();
            for &i in rows.iter() {
                let pp = pinv[i];
                if pp >= 0 && !reach_mark[pp as usize] {
                    reach_mark[pp as usize] = true;
                    reach.push(pp as usize);
                    dfs_stack.push(pp as usize);
                }
            }
            while let Some(p) = dfs_stack.pop() {
                let (ls, le) = (l_col_ptr[p], l_col_ptr[p + 1]);
                for idx in ls..le {
                    let pp = pinv[l_row_idx[idx]];
                    if pp >= 0 && !reach_mark[pp as usize] {
                        reach_mark[pp as usize] = true;
                        reach.push(pp as usize);
                        dfs_stack.push(pp as usize);
                    }
                }
            }
            reach.sort_unstable();
            reach_visits += reach.len();

            // Numeric forward substitution over the reach; collect U(:,k).
            let mut u_entries: Vec<(usize, f64)> = Vec::with_capacity(reach.len());
            for &p in reach.iter() {
                reach_mark[p] = false; // clear for the next column
                let r = perm[p];
                let xp = w[r];
                if xp == 0.0 {
                    continue;
                }
                u_entries.push((p, xp));
                let (ls, le) = (l_col_ptr[p], l_col_ptr[p + 1]);
                for idx in ls..le {
                    let i = l_row_idx[idx];
                    w[i] -= xp * l_val[idx];
                    if !mark[i] {
                        mark[i] = true;
                        touched.push(i);
                    }
                }
            }

            // Pivot selection among unpivoted touched rows (partial pivoting).
            let mut amax = 0.0_f64;
            let mut ipiv: isize = -1;
            for &i in touched.iter() {
                if pinv[i] < 0 {
                    let av = w[i].abs();
                    if av > amax {
                        amax = av;
                        ipiv = i as isize;
                    }
                }
            }

            let mut piv;
            let pivot_row: usize;
            if amax <= ztol {
                match params.on_singular {
                    LuSingularAction::Fail => {
                        // L9 (dev/research/repo-review-2026-06-09.md): report the
                        // ORIGINAL basis column `qcol[k]`, not the internal
                        // factorization position `k`. The caller (e.g. a simplex
                        // driver) knows original columns, not the AMD-dependent
                        // processing order, so `qcol[k]` is the index it can act on.
                        return Err(FeralError::SingularBasis { column: qcol[k] });
                    }
                    LuSingularAction::PerturbToEps { abs_floor } => {
                        // L13 (dev/research/repo-review-2026-06-09.md): perturb the
                        // largest-|w| unpivoted row `ipiv` (the same row threshold
                        // partial pivoting would select), matching the dense path,
                        // which perturbs its partial-pivoting-selected row — not the
                        // index-first unpivoted row. Reusing `ipiv` also avoids the
                        // O(m) scan whenever the column has any touched unpivoted
                        // entry; the scan remains only as the fallback for a column
                        // that is structurally empty in every unpivoted row
                        // (`ipiv < 0`), where `w` is zero and any row will do.
                        let r = if ipiv >= 0 {
                            ipiv as usize
                        } else {
                            (0..m)
                                .find(|&i| pinv[i] < 0)
                                .ok_or(FeralError::SingularBasis { column: qcol[k] })?
                        };
                        pivot_row = r;
                        let s = if w[r] < 0.0 { -1.0 } else { 1.0 };
                        piv = s * abs_floor.max(w[r].abs());
                    }
                }
            } else {
                // L2 (dev/research/repo-review-2026-06-09.md): threshold partial
                // pivoting. The strict max-magnitude row `ipiv` is the stability
                // baseline; but if the natural diagonal of this column — original
                // row `qcol[k]` — is still unpivoted and is within `utol·amax` of
                // that max, prefer it. The diagonal pivot preserves structure
                // (less fill) without sacrificing more than a factor `utol` of
                // stability. `utol == 1.0` (the default) recovers strict partial
                // pivoting, since the diagonal must then equal the max to qualify.
                // This matches CSparse `cs_lu` (Davis, *Direct Methods for Sparse
                // Linear Systems*, §6.3): `if (pinv[col] < 0 && |x[col]| >= a*tol)
                // ipiv = col`.
                let diag = qcol[k];
                // The diagonal must also clear the singularity floor `ztol`,
                // not merely the threshold `utol·amax` (repo-review verification
                // residual #2). With a loose `utol` (≤ `zero_pivot_tol`) a
                // sub-`ztol` diagonal could otherwise satisfy `|w[diag]| ≥
                // utol·amax` and be preferred over the sound max-magnitude row
                // (`amax > ztol` always holds in this branch), then be silently
                // clamped below — a sub-tolerance perturbation that bypasses
                // `on_singular`. The dense path carries the same `&& diag > ztol`
                // conjunct (`dense_factor.rs`); this keeps the two paths in step.
                pivot_row =
                    if pinv[diag] < 0 && w[diag].abs() >= utol * amax && w[diag].abs() > ztol {
                        diag
                    } else {
                        ipiv as usize
                    };
                piv = w[pivot_row];
                // With the `> ztol` conjunct above and `amax > ztol` in this
                // branch, both pivot choices satisfy `|piv| > ztol`, so this
                // guard is unreachable in practice. It remains as defensive
                // parity with the dense path: should the invariant ever be
                // broken by a future change, a sub-floor pivot is routed through
                // `on_singular` (a loud `SingularBasis` under `Fail`, or an
                // accountable perturbation) rather than silently clamped.
                if piv.abs() <= ztol {
                    match params.on_singular {
                        LuSingularAction::Fail => {
                            return Err(FeralError::SingularBasis { column: qcol[k] });
                        }
                        LuSingularAction::PerturbToEps { abs_floor } => {
                            let s = if piv < 0.0 { -1.0 } else { 1.0 };
                            piv = s * abs_floor.max(piv.abs());
                        }
                    }
                }
            }

            pinv[pivot_row] = k as isize;
            perm[k] = pivot_row;
            u_diag[k] = piv;
            for (p, v) in u_entries.into_iter() {
                u_row_idx.push(p);
                u_val.push(v);
            }
            u_col_ptr.push(u_row_idx.len());

            // L(:,k): unpivoted touched rows (excluding the pivot) / piv.
            let inv = 1.0 / piv;
            for &i in touched.iter() {
                if pinv[i] < 0 && w[i] != 0.0 {
                    l_row_idx.push(i); // original row, remapped after the loop
                    l_val.push(w[i] * inv);
                }
            }
            l_col_ptr.push(l_row_idx.len());

            // Clear w / mark for the next column.
            for &i in touched.iter() {
                w[i] = 0.0;
                mark[i] = false;
            }
            touched.clear();
            k += 1;
        }

        // Remap L's stored original rows to pivot positions, then sort columns.
        let perm_inv: Vec<usize> = pinv.iter().map(|&p| p as usize).collect();
        remap_and_sort_l(&l_col_ptr, &mut l_row_idx, &mut l_val, &perm_inv, m);

        // Transpose U from column-wise (built above) to row-wise CSR, then into
        // per-row vectors with the diagonal entry first. Columns were emitted in
        // increasing order, so each row's strict-upper entries are sorted.
        let (u_row_ptr, u_col_idx, u_val) = transpose_to_csr(&u_col_ptr, &u_row_idx, &u_val, m);
        let mut u_ptr: Vec<usize> = Vec::with_capacity(m + 1);
        let mut u_ent: Vec<(usize, f64)> = Vec::with_capacity(m + u_val.len());
        u_ptr.push(0);
        for i in 0..m {
            u_ent.push((i, u_diag[i])); // diagonal first
            for idx in u_row_ptr[i]..u_row_ptr[i + 1] {
                u_ent.push((u_col_idx[idx], u_val[idx]));
            }
            u_ptr.push(u_ent.len());
        }
        Ok(assemble(
            m,
            l_col_ptr,
            l_row_idx,
            l_val,
            &u_ptr,
            &mut u_ent,
            perm,
            perm_inv,
            qcol,
            qcol_inv,
            params,
            scale,
            a_max,
            bump_dim,
            dense_done,
            false,
            reach_visits,
        ))
    }

    /// Factor `a` with **threshold-Markowitz** pivoting: no symbolic phase, no
    /// static column order (issue #167).
    ///
    /// [`Self::factor`] takes a column order fixed ahead of the numbers and
    /// pivots for stability inside it. This picks each pivot `(i, j)` from the
    /// active submatrix to minimise `(r_i - 1)(c_j - 1)` subject to
    /// `|a_ij| >= LuParams::markowitz_threshold * max_k |a_kj|`. On 16 real
    /// discopt LP bases the static path reaches geomean fill 3.00x and a
    /// Markowitz order reaches 1.11x — and SuperLU/COLAMD, the same algorithm
    /// class as the static path, is 3.24x, which is why a SuperLU comparison
    /// could not detect the headroom
    /// (`dev/research/lu-fill-markowitz-2026-08-13.md`).
    ///
    /// The result is an ordinary [`SparseLu`]: same `L`/`U`/`P`/`Q` coordinates,
    /// so the solves, the hyper-sparse route, and the Forrest–Tomlin update work
    /// on it unchanged.
    ///
    /// **What it costs.** A non-maximal pivot is accepted, so the `max|L| <= 1/u`
    /// bound replaces partial pivoting's `max|L| <= 1`, and element growth is
    /// bounded far more weakly. Measured on QPLIB_1157 at `u = 0.1`:
    /// `max|U|/max|B| = 81.8` against SuperLU's 2.56. Callers that cannot absorb
    /// that should stay on [`Self::factor`] or watch
    /// [`Self::should_refactor_growth`].
    ///
    /// The Suhl-Suhl peel ([`SparseLuSymbolic::analyze_triangularized`]) is a
    /// special case of this rule rather than a preliminary step: a column
    /// singleton has cost 0 and is taken first.
    pub fn factor_markowitz(a: &SparseColMatrix, params: LuParams) -> Result<Self, FeralError> {
        let lu = Self::factor_markowitz_unchecked(a, params)?;
        lu.check_factor_finite()?;
        Ok(lu)
    }

    fn factor_markowitz_unchecked(
        a: &SparseColMatrix,
        params: LuParams,
    ) -> Result<Self, FeralError> {
        let mut lu = SparseLu::empty();
        lu.markowitz_into(a, params, false)?;
        Ok(lu)
    }

    /// Re-factor in place with threshold-Markowitz pivoting, reusing this
    /// factorization's memory (issue #232).
    ///
    /// On success `self` is exactly what [`Self::factor_markowitz`]`(a, params)`
    /// returns: same pivots, same `L`/`U` bits, pending updates discarded, every
    /// counter reset. Both run the same code, a fresh factor being this call on
    /// an empty `SparseLu`. What differs is where the memory comes from: the
    /// outgoing `U` rows, the `u_above` lists and the length-`m` work arrays are
    /// cleared and refilled instead of freed and allocated again. On a
    /// near-triangular LP basis with m = 17 470 that is ~35k allocations and
    /// frees per factorization, about a third of its time.
    ///
    /// `a` may have a different dimension from the previous factor.
    ///
    /// On `Err` (a singular basis under `LuSingularAction::Fail`, invalid
    /// `params`, a scaling failure) `self` is left as it was: the previous
    /// factorization, updates included, is still valid and can still solve.
    pub fn refactor_markowitz(
        &mut self,
        a: &SparseColMatrix,
        params: LuParams,
    ) -> Result<(), FeralError> {
        self.refactor_markowitz_unchecked(a, params)?;
        self.check_factor_finite()
    }

    fn refactor_markowitz_unchecked(
        &mut self,
        a: &SparseColMatrix,
        params: LuParams,
    ) -> Result<(), FeralError> {
        self.markowitz_into(a, params, true)
    }

    /// Shared body of [`Self::factor_markowitz`] and
    /// [`Self::refactor_markowitz`]. Nothing in `self` is modified until the
    /// elimination has succeeded, except that `markowitz_work` may be emptied
    /// (a buffer source whose contents are never read). `keep_work` keeps the
    /// elimination's storage on `self` for the next call, together with the
    /// outgoing factor's `perm`, `qcol`, `L` and `U` buffers as the next
    /// call's output buffers.
    fn markowitz_into(
        &mut self,
        a: &SparseColMatrix,
        params: LuParams,
        keep_work: bool,
    ) -> Result<(), FeralError> {
        params.validate()?;
        let m = a.m;

        // Same scaling contract as `factor`: factor D_row Pi A D_col. The
        // identity scale is made after the elimination succeeds, so it can
        // take over the outgoing factor's when that was the identity too.
        let (scale, scaled) = if params.scaling == LuScaling::None {
            (None, None)
        } else {
            let scale = compute_lu_scale(a, params.scaling)?;
            let mat = scale.apply_sparse(a)?;
            (Some(scale), Some(mat))
        };
        let a: &SparseColMatrix = scaled.as_ref().unwrap_or(a);

        // `MarkowitzSuhl` has its own elimination; every other value of
        // `pivoting` means the 0.22 rule here, as it always has on this entry
        // point.
        let mk = if params.pivoting == LuPivoting::MarkowitzSuhl {
            super::markowitz_suhl::suhl_factor(
                a,
                params.markowitz_threshold,
                params.markowitz_max_search,
                params.zero_pivot_tol,
                params.on_singular,
                self.l_val.len(),
                self.markowitz_work.suhl_mut(),
            )?
        } else {
            super::markowitz::markowitz_factor(
                a,
                params.markowitz_threshold,
                params.markowitz_max_search,
                params.zero_pivot_tol,
                params.on_singular,
                self.l_val.len(),
                &mut self.markowitz_work,
            )?
        };
        if !keep_work {
            self.markowitz_work = super::markowitz::MarkowitzWork::default();
        }

        // ---- success: from here on `self` is overwritten ------------------
        let scale = match scale {
            Some(s) => s,
            // Every factor made with `LuScaling::None` holds the identity.
            None if self.params.scaling == LuScaling::None && self.scale.d_row.len() == m => {
                std::mem::replace(&mut self.scale, LuScale::identity(0))
            }
            None => LuScale::identity(m),
        };
        // The outgoing factor's buffers become the next factor's output
        // buffers (they are overwritten below either way).
        if keep_work {
            let w = self.markowitz_work.suhl_mut();
            w.perm = std::mem::take(&mut self.perm);
            w.qcol = std::mem::take(&mut self.qcol);
            w.l_col_ptr = std::mem::take(&mut self.l_col_ptr);
            w.l_row_idx = std::mem::take(&mut self.l_row_idx);
            w.l_val = std::mem::take(&mut self.l_val);
        }
        // `perm` and `qcol` are permutations of `0..m`, so every slot of their
        // inverses is written: resized, not cleared first.
        let mut perm_inv = std::mem::take(&mut self.perm_inv);
        perm_inv.resize(m, 0);
        for (k, &i) in mk.perm.iter().enumerate() {
            perm_inv[i] = k;
        }
        let mut qcol_inv = std::mem::take(&mut self.qcol_inv);
        qcol_inv.resize(m, 0);
        for (k, &j) in mk.qcol.iter().enumerate() {
            qcol_inv[j] = k;
        }

        let mut l_row_idx = mk.l_row_idx;
        let mut l_val = mk.l_val;
        remap_and_sort_l(&mk.l_col_ptr, &mut l_row_idx, &mut l_val, &perm_inv, m);

        // U rows carry original column indices; remap to positions and sort. A
        // pivot's own column is eliminated at its own step and every other entry
        // in the row sits in a column eliminated later, so position `k` is the
        // smallest in row `k` and sorting puts the diagonal first — which is the
        // storage contract the Forrest-Tomlin update reads.
        //
        // The rows are packed (CSR over pivot positions) before this pass, so
        // it and every later pass read memory in order; the same pass gathers
        // `assemble_into`'s `UStats` (issue #232).
        let (u_ptr, mut u_ent) = (mk.u_ptr, mk.u_ent);
        let mut above_cnt = std::mem::take(&mut self.markowitz_work.suhl_mut().above_cnt);
        above_cnt.clear();
        above_cnt.resize(m, 0);
        let mut stats = UStats {
            above_cnt,
            u_max: 0.0,
        };
        for k in 0..m {
            let r = &mut u_ent[u_ptr[k]..u_ptr[k + 1]];
            for e in r.iter_mut() {
                e.0 = qcol_inv[e.0];
                stats.u_max = stats.u_max.max(e.1.abs());
                if e.0 != k {
                    stats.above_cnt[e.0] += 1;
                }
            }
            // Most rows here have one to three entries, often already in
            // order; the check is cheaper than the sort's call.
            if !r.is_sorted_by_key(|&(c, _)| c) {
                r.sort_unstable_by_key(|&(c, _)| c);
            }
            debug_assert_eq!(r.first().map(|&(c, _)| c), Some(k));
        }

        assemble_into(
            self,
            m,
            mk.l_col_ptr,
            l_row_idx,
            l_val,
            &u_ptr,
            &mut u_ent,
            mk.perm,
            perm_inv,
            mk.qcol,
            qcol_inv,
            params,
            scale,
            mk.a_max,
            0,
            false,
            true,
            0,
            Some(&stats),
        );
        // The CSR index and the outgoing U's entry buffer are the next
        // factor's output buffers.
        if keep_work {
            let w = self.markowitz_work.suhl_mut();
            w.u_ptr = u_ptr;
            w.u_ent = u_ent;
            w.above_cnt = stats.above_cnt;
        }
        Ok(())
    }

    /// Convenience: analyze + factor from dense columns.
    pub fn factor_dense_columns(
        m: usize,
        cols: &[Vec<f64>],
        params: LuParams,
    ) -> Result<Self, FeralError> {
        let a = SparseColMatrix::from_dense_columns(m, cols)?;
        let symbolic = SparseLuSymbolic::analyze(&a)?;
        SparseLu::factor(&a, &symbolic, params)
    }

    /// Basis dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        self.m
    }

    /// Row permutation: `perm[k]` = original row in pivot position `k`.
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Column order: `qcol[k]` = original column in position `k`.
    #[inline]
    pub fn qcol(&self) -> &[usize] {
        &self.qcol
    }

    /// Whether the bump was factored by the dense kernel on this call.
    ///
    /// The [`LuParams::dense_bump_max_dim`] route falls back to the sparse path
    /// silently when the peel's structural precondition does not hold, so this
    /// is what a benchmark or differential test must assert on to avoid passing
    /// vacuously against the fallback.
    pub fn used_dense_bump(&self) -> bool {
        self.used_dense_bump
    }

    /// True when threshold-Markowitz pivoting produced this factorization.
    ///
    /// [`LuParams::pivoting`] defaults to [`LuPivoting::Markowitz`], and the
    /// `GilbertPeierls` route is also reachable by explicit request, so a
    /// measurement that cares which rule ran must read this rather than infer
    /// it from the parameter it passed.
    pub fn used_markowitz(&self) -> bool {
        self.used_markowitz
    }

    /// Dimension of the residual bump left by triangularization.
    pub fn bump_dim(&self) -> usize {
        self.bump_dim
    }

    /// Total stored nonzeros in `L` and `U` (including the `U` diagonal).
    ///
    /// The fill measure: `factor_nnz() / nnz(basis)`. Grows across
    /// Forrest–Tomlin updates only through the `U` rows they rewrite — the base
    /// `L` is never touched.
    pub fn factor_nnz(&self) -> usize {
        self.l_val.len() + self.u_rows.nnz()
    }

    /// Total elementary operations across all Forrest–Tomlin update etas — the
    /// work a warm solve replays for the update chain. For bump-local updates
    /// this stays `O(Σ bump)`, not `O(k·n)` (the structural FT witness).
    pub fn eta_ops(&self) -> usize {
        self.etas.iter().map(|e| e.ops.len()).sum()
    }

    /// Operations in the most recent update's eta (its bump cost).
    pub fn last_eta_ops(&self) -> usize {
        self.etas.last().map(|e| e.ops.len()).unwrap_or(0)
    }

    /// True **build** cost (scalar multiply-adds) of the most recent committed
    /// column-replacement update: the spike solve plus the row-elimination
    /// scatters. Unlike [`Self::last_eta_ops`] (the O(1)-per-op *solve-replay*
    /// count), this is proportional to the factor fill and grows O(factor_nnz)
    /// on dense-inverse bases — the cost the warm `update()` path actually pays
    /// (issue #89). Zero immediately after a factor/refactor.
    pub fn last_update_work(&self) -> usize {
        self.last_update_work
    }

    /// Cumulative [`Self::last_update_work`] over all updates since the last
    /// factor/refactor. This — not [`Self::eta_ops`] — is the signal for
    /// scheduling refactorization: it tracks the real work the update chain has
    /// spent, which on dense-inverse bases climbs far faster than the eta op
    /// count. See [`Self::should_refactor`].
    pub fn update_work(&self) -> usize {
        self.update_work_total
    }

    /// Advisory: has the update chain since the last factor/refactor cost about
    /// as much as a fresh factorization? True once cumulative
    /// [`Self::update_work`] reaches [`Self::factor_nnz`] — the point past which
    /// continuing to update is no cheaper than refactoring (and keeps getting
    /// more expensive as the bumps fill). Purely advisory: it does **not** change
    /// [`SparseLu::update`]'s behaviour; callers decide when to call
    /// [`SparseLu::refactor`]. On sparse bases (where updates stay cheap) this
    /// stays `false` for many updates; on dense-inverse bases it trips quickly.
    pub fn should_refactor(&self) -> bool {
        self.update_work_total >= self.factor_nnz()
    }

    /// Cause + magnitude of the most recent [`SparseLu::update`] that returned
    /// [`FeralError::NeedsRefactor`], or `None` if no update has failed since the
    /// last factor/refactor. `update()` itself still returns the payload-free
    /// `Err(NeedsRefactor)`; this accessor carries the *why* (issue #95).
    ///
    /// The `f64` is a cause-specific magnitude: the growth ratio
    /// ([`RefactorCause::Growth`]), the update count that hit the cap
    /// ([`RefactorCause::UpdateBudget`]), the offending `|pivot|`
    /// ([`RefactorCause::TinyPivot`]), or `0.0` for a dependent replacement
    /// ([`RefactorCause::Singular`]).
    #[inline]
    pub fn last_refactor(&self) -> Option<(RefactorCause, f64)> {
        self.last_refactor
    }

    /// Total Bartels–Golub row interchanges performed by committed updates
    /// since the last factor/refactor — the telemetry counterpart of
    /// [`LuParams::update_pivot_search`] (issue #112). Always zero with the
    /// pivot search disabled (the default) and after a fresh factor/refactor.
    /// Lets a driver observe how often the threshold interchanges actually
    /// deviate from the plain Forrest–Tomlin order.
    #[inline]
    pub fn pivot_search_swaps(&self) -> usize {
        self.pivot_search_swaps
    }

    /// Advisory (growth-aware): is the element-growth high-water close enough to
    /// [`LuParams::max_growth`] that the next update is at risk of tripping it?
    /// True once [`Self::growth`] reaches the geometric midpoint (log-space)
    /// between `1` and `max_growth`, i.e. `growth >= sqrt(max_growth)` (only when
    /// `max_growth` is finite and `> 1`). Complements the cost-based
    /// [`Self::should_refactor`]: it lets a caller refactor pre-emptively instead
    /// of discovering the growth trip on the update that fails (issue #95).
    #[inline]
    pub fn should_refactor_growth(&self) -> bool {
        let cap = self.params.max_growth;
        cap.is_finite() && cap > 1.0 && self.growth >= cap.sqrt()
    }

    /// Total Gilbert–Peierls reach nodes visited during the factorization.
    /// This is `O(nnz(U))` (output-sensitive); it would be `O(n²)` if the
    /// factor scanned all prior columns. Used by the scalability guard test.
    pub fn reach_visits(&self) -> usize {
        self.reach_visits
    }

    /// How many gather-form triangular sweeps have taken the reach-limited
    /// ("hyper-sparse") route since this factor was built — one per `U`-solve in
    /// `ftran` and one per `Lᵀ`-solve in `btran` that stayed under
    /// [`LuParams::hyper_sparse_max_density`] (issue #161B).
    ///
    /// The route is a silent fallback: a solve whose reach overruns the cap
    /// produces exactly the same answer by the dense sweep. So a benchmark or
    /// differential test that does not assert on this counter can pass
    /// vacuously, having never exercised the code it means to test. Zero when
    /// the route is disabled, and zero after a fresh factor or `refactor`.
    pub fn hyper_sparse_sweeps(&self) -> usize {
        self.reach.sweeps()
    }

    /// Build the row-wise index of `L` if it is not already present.
    ///
    /// The eager build at factor time is gated on
    /// [`LuParams::hyper_sparse_max_density`], because that is what decides
    /// whether the *dense* `btran` will ever want it. The sparse entry points
    /// want it unconditionally, and they have `&mut self`, so they call this
    /// instead of forcing every factor to carry the index. `L` never changes
    /// after the factor, so building it late is as valid as building it early.
    pub(super) fn ensure_l_row_index(&mut self) {
        if self.l_row_ptr.len() == self.m + 1 {
            return;
        }
        let (ptr, cols) = build_l_row_index(&self.l_col_ptr, &self.l_row_idx, self.m);
        self.l_row_ptr = ptr;
        self.l_row_cols = cols;
    }

    /// Total positions visited by those reach-limited sweeps. Divided by
    /// [`Self::hyper_sparse_sweeps`] this is the average solution support the
    /// route actually swept — the quantity that says whether a basis is
    /// hyper-sparse at all, and the one to look at first when the route is on
    /// but the solves have not got faster.
    pub fn hyper_sparse_nodes(&self) -> usize {
        self.reach.nodes()
    }

    /// Current ‖U‖∞ element-growth high-water ratio since the last factorize:
    /// the largest `max|U|` seen across all updates divided by [`Self::u_max0`].
    /// A continuous conditioning signal (`1.0` on a fresh factor); tripping
    /// `params.max_growth` is what forces [`SparseLu::update`] to return
    /// `NeedsRefactor`.
    pub fn growth(&self) -> f64 {
        self.growth
    }

    /// Reference `max|U|` captured immediately after the last factor/refactor —
    /// the denominator of [`Self::growth`]. Floored away from zero.
    pub fn u_max0(&self) -> f64 {
        self.u_max0
    }

    /// Reconstruct dense entry `(i, j)` of `L` (pivot-position coordinates).
    pub fn l_dense(&self, i: usize, j: usize) -> f64 {
        if i == j {
            return 1.0;
        }
        let (s, e) = (self.l_col_ptr[j], self.l_col_ptr[j + 1]);
        for idx in s..e {
            if self.l_row_idx[idx] == i {
                return self.l_val[idx];
            }
        }
        0.0
    }

    /// Reconstruct dense entry `(i, j)` of `U` (pivot-position coordinates).
    pub fn u_dense(&self, i: usize, j: usize) -> f64 {
        if i > j {
            return 0.0;
        }
        for &(c, v) in self.u_rows[i].iter() {
            if c == j {
                return v;
            }
        }
        0.0
    }
}

/// Assemble the finished [`SparseLu`] from the pieces every factorization path
/// produces: `L` in CSC over pivot positions (already remapped and sorted), `U`
/// as per-row `(column position, value)` with the diagonal first, and the two
/// permutations. Shared by the Gilbert–Peierls path and the threshold-Markowitz
/// path (issue #167) so the two cannot drift in what they hand downstream — the
/// solves, the hyper-sparse route, and the Forrest–Tomlin update all read these
/// fields and none of them knows which path built them.
#[allow(clippy::too_many_arguments)]
fn assemble(
    m: usize,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_val: Vec<f64>,
    u_ptr: &[usize],
    u_ent: &mut Vec<(usize, f64)>,
    perm: Vec<usize>,
    perm_inv: Vec<usize>,
    qcol: Vec<usize>,
    qcol_inv: Vec<usize>,
    params: LuParams,
    scale: LuScale,
    a_max: f64,
    bump_dim: usize,
    used_dense_bump: bool,
    used_markowitz: bool,
    reach_visits: usize,
) -> SparseLu {
    let mut lu = SparseLu::empty();
    assemble_into(
        &mut lu,
        m,
        l_col_ptr,
        l_row_idx,
        l_val,
        u_ptr,
        u_ent,
        perm,
        perm_inv,
        qcol,
        qcol_inv,
        params,
        scale,
        a_max,
        bump_dim,
        used_dense_bump,
        used_markowitz,
        reach_visits,
        None,
    );
    lu
}

/// What [`assemble_into`] needs from a whole pass over the `U` rows: per
/// column, how many rows hold it off the diagonal (to size `u_above`), and
/// `max|U|`. A caller that already walks the rows passes it in.
struct UStats {
    above_cnt: Vec<usize>,
    u_max: f64,
}

impl UStats {
    fn of(u_rows: &RowStore<(usize, f64)>, m: usize) -> Self {
        let mut st = UStats {
            above_cnt: vec![0usize; m],
            u_max: 0.0,
        };
        for (i, row) in u_rows.iter().enumerate() {
            for &(c, v) in row.iter() {
                st.u_max = st.u_max.max(v.abs());
                if c != i {
                    st.above_cnt[c] += 1;
                }
            }
        }
        st
    }
}

/// [`assemble`] into an existing `SparseLu`, overwriting every field and
/// reusing allocations where it can (issue #232). Fresh factors call this on
/// [`SparseLu::empty`], so a fresh factor and an in-place refactor run the
/// same code and cannot drift. The destructuring below is exhaustive on
/// purpose: a field added to `SparseLu` and not reset here is a compile
/// error, not a stale value carried into the next factorization.
#[allow(clippy::too_many_arguments)]
fn assemble_into(
    lu: &mut SparseLu,
    m: usize,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_val: Vec<f64>,
    u_ptr: &[usize],
    u_ent: &mut Vec<(usize, f64)>,
    perm: Vec<usize>,
    perm_inv: Vec<usize>,
    qcol: Vec<usize>,
    qcol_inv: Vec<usize>,
    params: LuParams,
    scale: LuScale,
    a_max: f64,
    bump_dim: usize,
    used_dense_bump: bool,
    used_markowitz: bool,
    reach_visits: usize,
    u_stats: Option<&UStats>,
) {
    let SparseLu {
        m: f_m,
        l_col_ptr: f_l_col_ptr,
        l_row_idx: f_l_row_idx,
        l_val: f_l_val,
        u_rows: f_u_rows,
        perm: f_perm,
        perm_inv: f_perm_inv,
        uperm_inv,
        uperm,
        qcol: f_qcol,
        qcol_inv: f_qcol_inv,
        u_above,
        etas,
        growth,
        u_max0: f_u_max0,
        a_max: f_a_max,
        l_row_ptr,
        l_row_cols,
        hyper,
        reach,
        reach_visits: f_reach_visits,
        used_dense_bump: f_used_dense_bump,
        used_markowitz: f_used_markowitz,
        bump_dim: f_bump_dim,
        params: f_params,
        scale: f_scale,
        scale_identity: f_scale_identity,
        scale_rperm_inv,
        scratch,
        scratch_mark,
        ft_work,
        scratch_b,
        scratch_c,
        scratch_d,
        ft_rw,
        ft_rw_comp,
        targets_scratch,
        ft_touch_mark,
        row_pool,
        saved_scratch,
        saved_pool,
        last_update_work,
        update_work_total,
        last_refactor,
        pivot_search_swaps,
        // Elimination scratch, not factor state: `markowitz_into` decides
        // whether it stays.
        markowitz_work: _,
    } = lu;

    // Row-wise index of L and the reach workspace: built only when the
    // reach-limited solve route is enabled, so the off path is byte-for-byte
    // the pre-#161 allocation profile. When off, the index is emptied so
    // `ensure_l_row_index` rebuilds it for *this* L rather than reading the
    // previous factor's.
    let hyper_on = params.hyper_sparse_max_density > 0.0;
    if hyper_on {
        build_l_row_index_into(&l_col_ptr, &l_row_idx, m, l_row_ptr, l_row_cols);
    } else {
        l_row_ptr.clear();
        l_row_cols.clear();
    }
    reach.recycle(m, hyper_on);
    hyper.recycle(m);

    // Column-wise index of U's off-diagonal entries (rows added in
    // increasing order, so each `u_above[c]` is sorted ascending). At factor
    // time U is upper triangular, so this is exactly the strict-upper rows;
    // it widens to all off-diagonal holders only as FT updates permute U.
    // Lists are cleared and refilled, keeping their buffers; a count pass
    // sizes each one up front.
    // The new U takes over the store's index arrays; its old entry buffer is
    // handed back through `u_ent` for the caller to recycle.
    f_u_rows.assign_csr(u_ptr, u_ent);
    let u_rows: &RowStore<(usize, f64)> = f_u_rows;
    let owned_stats;
    let UStats {
        above_cnt: u_above_cnt,
        u_max,
    } = match u_stats {
        Some(s) => s,
        None => {
            owned_stats = UStats::of(u_rows, m);
            &owned_stats
        }
    };
    // One buffer, each column's slot sized from the counts: filling it
    // writes memory in order instead of into ~m separate lists.
    u_above.reset_with_caps(u_above_cnt);
    for (i, row) in u_rows.iter().enumerate() {
        for &(c, _) in row.iter() {
            if c != i {
                u_above.push(c, i);
            }
        }
    }

    // Inverse of the scaling row permutation, for sparse-spike seeding.
    // `rperm` is a permutation: every slot is written.
    scale_rperm_inv.resize(m, 0);
    for (i, &o) in scale.rperm.iter().enumerate() {
        scale_rperm_inv[o] = i;
    }

    // `max|U|` at factor: denominator of the element-growth monitor (L5).
    *f_u_max0 = u_max.max(f64::MIN_POSITIVE);

    // Bounded so a long-lived factor whose dimension shrinks does not hoard
    // row buffers.
    row_pool.truncate(m);
    saved_pool.truncate(m);

    fn refill<T: Copy>(v: &mut Vec<T>, m: usize, x: T) {
        v.clear();
        v.resize(m, x);
    }
    // The solve buffers only need length `m`: the solves overwrite `scratch`
    // before reading it and zero `scratch_b`/`c`/`d` on use (`take_zeroed`),
    // which is why a solve after a solve is correct. Zeroing them here was
    // 0.56 MB of memory traffic per factor at m = 17 470 (issue #232).
    scratch.resize(m, 0.0);
    scratch_b.resize(m, 0.0);
    scratch_c.resize(m, 0.0);
    scratch_d.resize(m, 0.0);
    // The update buffers below must be all-zero / all-false between calls.
    refill(scratch_mark, m, false);
    refill(ft_work, m, 0.0);
    refill(ft_rw, m, 0.0);
    refill(ft_rw_comp, m, 0.0);
    refill(ft_touch_mark, m, false);
    targets_scratch.clear();
    saved_scratch.clear();

    uperm_inv.clear();
    uperm_inv.extend(0..m);
    uperm.clear();
    uperm.extend(0..m);
    etas.clear();

    *f_m = m;
    *f_l_col_ptr = l_col_ptr;
    *f_l_row_idx = l_row_idx;
    *f_l_val = l_val;
    *f_perm = perm;
    *f_perm_inv = perm_inv;
    *f_qcol = qcol;
    *f_qcol_inv = qcol_inv;
    *growth = 1.0;
    *f_a_max = a_max;
    *f_reach_visits = reach_visits;
    *f_used_dense_bump = used_dense_bump;
    *f_used_markowitz = used_markowitz;
    *f_bump_dim = bump_dim;
    *f_params = params;
    *f_scale_identity = scale.is_identity();
    *f_scale = scale;
    *last_update_work = 0;
    *update_work_total = 0;
    *last_refactor = None;
    *pivot_search_swaps = 0;
}

/// Transpose a strict-upper `U` from column-wise CSC (`col_ptr` over columns,
/// `row_idx` = pivot-row positions) to row-wise CSR. Columns are assumed
/// emitted in ascending order, so each output row is column-sorted.
fn transpose_to_csr(
    col_ptr: &[usize],
    row_idx: &[usize],
    val: &[f64],
    m: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = val.len();
    let mut row_cnt = vec![0usize; m];
    for &r in row_idx.iter() {
        row_cnt[r] += 1;
    }
    let mut row_ptr = vec![0usize; m + 1];
    for i in 0..m {
        row_ptr[i + 1] = row_ptr[i] + row_cnt[i];
    }
    let mut col_idx = vec![0usize; nnz];
    let mut out_val = vec![0.0; nnz];
    let mut next: Vec<usize> = row_ptr[..m].to_vec();
    for k in 0..m {
        for idx in col_ptr[k]..col_ptr[k + 1] {
            let r = row_idx[idx];
            let dst = next[r];
            next[r] += 1;
            col_idx[dst] = k;
            out_val[dst] = val[idx];
        }
    }
    (row_ptr, col_idx, out_val)
}

/// Build the row-wise column index of the strict-lower `L` from its CSC
/// storage (`col_ptr` over columns, `row_idx` = pivot-row positions, already
/// remapped). Only the indices are transposed — the reach-limited `Lᵀ` sweep
/// walks this for its edges but reads its *values* out of the CSC, so a second
/// copy of `l_val` would be dead weight.
///
/// Counting sort, the same shape as [`transpose_to_csr`]: count per row, prefix
/// sum, then place with a per-row cursor. Columns are emitted in ascending `k`,
/// so each output row comes out sorted.
fn build_l_row_index(col_ptr: &[usize], row_idx: &[usize], m: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut ptr, mut cols) = (Vec::new(), Vec::new());
    build_l_row_index_into(col_ptr, row_idx, m, &mut ptr, &mut cols);
    (ptr, cols)
}

/// [`build_l_row_index`] into existing buffers (cleared first).
fn build_l_row_index_into(
    col_ptr: &[usize],
    row_idx: &[usize],
    m: usize,
    row_ptr: &mut Vec<usize>,
    cols: &mut Vec<usize>,
) {
    row_ptr.clear();
    row_ptr.resize(m + 1, 0);
    for &i in row_idx.iter() {
        row_ptr[i + 1] += 1;
    }
    for i in 0..m {
        row_ptr[i + 1] += row_ptr[i];
    }
    cols.clear();
    cols.resize(row_idx.len(), 0);
    let mut next: Vec<usize> = row_ptr[..m].to_vec();
    for k in 0..m {
        for &i in row_idx[col_ptr[k]..col_ptr[k + 1]].iter() {
            cols[next[i]] = k;
            next[i] += 1;
        }
    }
}

/// Remap L's original row indices to pivot positions and sort each column.
fn remap_and_sort_l(
    col_ptr: &[usize],
    row_idx: &mut [usize],
    val: &mut [f64],
    perm_inv: &[usize],
    m: usize,
) {
    for r in row_idx.iter_mut() {
        *r = perm_inv[*r];
    }
    // One reused buffer, and columns that are already sorted (every column of
    // length < 2 among them) are left alone: on a near-triangular LP basis most
    // `L` columns are empty, and two fresh `Vec`s per column were ~35k
    // allocations per factorization at m = 17 470 (issue #232). Stable sort,
    // as before, so the result is the same permutation of the column.
    let mut buf: Vec<(usize, f64)> = Vec::new();
    for j in 0..m {
        let (s, e) = (col_ptr[j], col_ptr[j + 1]);
        if row_idx[s..e].windows(2).all(|w| w[0] <= w[1]) {
            continue;
        }
        buf.clear();
        buf.extend(row_idx[s..e].iter().copied().zip(val[s..e].iter().copied()));
        buf.sort_by_key(|&(r, _)| r);
        for (k, &(r, v)) in buf.iter().enumerate() {
            row_idx[s + k] = r;
            val[s + k] = v;
        }
    }
}

/// Factor the post-triangularization bump with the dense kernel and emit its
/// `L`/`U` into the sparse builders, in pivot-position order.
///
/// Preconditions (checked by the caller): every position `< bump_lo` is a peeled
/// singleton that produced an empty `L` column, so `L` is the identity above the
/// bump and the bump block of `L⁻¹A` equals the bump block of `A`. That is what
/// lets the block be factored in isolation.
///
/// `a` is the already-scaled matrix; `factorize_packed` does no scaling of its
/// own, so the two paths stay in the same units.
#[allow(clippy::too_many_arguments)]
fn factor_bump_dense(
    a: &SparseColMatrix,
    qcol: &[usize],
    bump_rows: &[usize],
    bump_lo: usize,
    bump_hi: usize,
    pinv: &mut [isize],
    perm: &mut [usize],
    u_diag: &mut [f64],
    u_col_ptr: &mut Vec<usize>,
    u_row_idx: &mut Vec<usize>,
    u_val: &mut Vec<f64>,
    l_col_ptr: &mut Vec<usize>,
    l_row_idx: &mut Vec<usize>,
    l_val: &mut Vec<f64>,
    a_max: f64,
    params: &LuParams,
) -> Result<(), FeralError> {
    let m = a.m;
    let b = bump_hi - bump_lo;

    // Local row coordinates for the block.
    let mut local = vec![usize::MAX; m];
    for (n, &i) in bump_rows.iter().enumerate() {
        local[i] = n;
    }

    // Pack the block column-major, and stash each bump column's entries that
    // live in already-pivoted (front) rows — those are `U` entries above the
    // bump and are copied straight through, since `L` is the identity there.
    let mut packed = vec![0.0_f64; b * b];
    let mut above: Vec<Vec<(usize, f64)>> = vec![Vec::new(); b];
    let mut bump_a_max = 0.0_f64;
    for jj in 0..b {
        let (rows, vals) = a.column(qcol[bump_lo + jj]);
        for (&i, &v) in rows.iter().zip(vals.iter()) {
            let li = local[i];
            if li != usize::MAX {
                packed[li + jj * b] = v;
                bump_a_max = bump_a_max.max(v.abs());
            } else {
                let p = pinv[i];
                debug_assert!(p >= 0, "bump column touches an unpivoted non-bump row");
                if p >= 0 {
                    above[jj].push((p as usize, v));
                }
            }
        }
        // The sparse path emits each column's `U` entries in ascending pivot
        // position; front pivot positions come out of `pinv` unordered.
        above[jj].sort_unstable_by_key(|&(p, _)| p);
    }

    // Keep singularity detection identical to the sparse path, which measures
    // `ztol` against the whole matrix: `factorize_packed` scales `zero_pivot_tol`
    // by the *block's* max, so pre-divide to cancel that out.
    let mut bparams = params.clone();
    if bump_a_max > 0.0 {
        bparams.zero_pivot_tol = params.zero_pivot_tol * a_max / bump_a_max;
    }
    let mut dperm: Vec<usize> = (0..b).collect();
    // `factorize_packed` names the *block-local* column in `SingularBasis`;
    // local column `jj` is basis column `qcol[bump_lo + jj]`. Without this remap
    // the two routes report different columns for the same singular basis (the
    // sparse path emits `qcol[k]` throughout), and a simplex driver — which
    // knows original basis columns, not internal positions — would repair the
    // wrong one. Same contract as
    // `tests/lu_sparse.rs::singular_basis_reports_original_column_not_factorization_position`.
    super::dense_factor::factorize_packed(&mut packed, &mut dperm, b, &bparams).map_err(
        |e| match e {
            FeralError::SingularBasis { column } if column < b => FeralError::SingularBasis {
                column: qcol[bump_lo + column],
            },
            other => other,
        },
    )?;

    // `dperm[n]` is the local row now in local pivot position `n`.
    for n in 0..b {
        let orig = bump_rows[dperm[n]];
        perm[bump_lo + n] = orig;
        pinv[orig] = (bump_lo + n) as isize;
    }

    // Emit column by column, in pivot-position order. `packed[i + j*b]` holds
    // `U` for `i <= j` and strict `L` for `i > j` (unit diagonal implicit) — the
    // same in-place convention `split_packed` reads.
    for jj in 0..b {
        for &(p, v) in above[jj].iter() {
            u_row_idx.push(p);
            u_val.push(v);
        }
        for n in 0..jj {
            let v = packed[n + jj * b];
            if v != 0.0 {
                u_row_idx.push(bump_lo + n);
                u_val.push(v);
            }
        }
        u_col_ptr.push(u_row_idx.len());
        u_diag[bump_lo + jj] = packed[jj + jj * b];

        for n in (jj + 1)..b {
            let v = packed[n + jj * b];
            if v != 0.0 {
                // Original row: remapped to a pivot position after the loop.
                l_row_idx.push(bump_rows[dperm[n]]);
                l_val.push(v);
            }
        }
        l_col_ptr.push(l_row_idx.len());
    }
    Ok(())
}
