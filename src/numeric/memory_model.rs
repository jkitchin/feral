//! A-priori memory model of `Solver::factor` (issue #249).
//!
//! [`crate::symbolic::WorkEstimate::peak_bytes`] used to be the slacked
//! column-count factor size plus the simulated contribution-block peak.
//! Measured on the Primal2_1000 LP KKT (n = 3.86M) that left out, in
//! order of size (`dev/research/issue-249-memory-gap.md`):
//!
//! 1. **amalgamation fill.** Each supernode stores a dense `nrow × ncol`
//!    block, `Σ nrow·ncol` entries. The column counts are taken before
//!    amalgamation; on Primal2 (AMF) the stored block sum is 1.50× their
//!    total, more than the 1.2 slack covers.
//! 2. **per-node index data.** Row indices, the in-front BK permutation
//!    and its inverse (all of length `nrow`), the `D` vectors, and the
//!    `NodeFactors` record itself: 0.78 GB on Primal2.
//! 3. **the analysis**, which the `Solver` keeps cached (0.77 GB).
//! 4. **numeric workspace and `Solver` caches**, proportional to the
//!    input: the permuted copy of the matrix, the permute cache, the
//!    pattern kept for the fingerprint check, `row_map`, scaling vectors.
//! 5. **under the parallel driver,** the blocks of finished subtree tasks
//!    that wait for their parent task (the frontier), and one workspace
//!    per worker.
//!
//! On a matrix with little fill the first factorization peaks elsewhere, and
//! `peak_bytes` is the largest of four figures (review of issue #268):
//! the sum of the terms above, the analysis's own working arrays
//! ([`count_arrays`] and below, recorded while it runs), the triplet rebuild of the
//! first value permutation ([`first_permute_peak`]), and a later call on the
//! same pattern ([`repeat_peak`]).
//!
//! Every term assumes no delayed pivots: a delay moves columns into a
//! larger parent front and grows the factor beyond this model.

use std::mem::size_of;
use std::sync::Mutex;

use crate::dense::factor::{recycle_cap_limit, recycled_block_cap};
use crate::numeric::contrib::{ContribBlock, Packed};
use crate::numeric::factorize::{NodeFactors, RecycledNode};
use crate::sparse::csc::CscPattern;
use crate::symbolic::supernode::Supernode;
use crate::symbolic::{OrderingMethod, SymbolicFactorization};

const VB: usize = size_of::<f64>();
const IB: usize = size_of::<usize>();
/// Size of one index stored in a front.
const FIB: usize = size_of::<u32>();

fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

/// Bytes the numeric phase keeps for one supernode's factor values: the
/// dense `nrow × ncol` block, absent delayed pivots.
pub(crate) fn node_value_bytes(sn: &Supernode) -> usize {
    sn.nrow.saturating_mul(sn.ncol).saturating_mul(VB)
}

/// Bytes the numeric phase keeps for one supernode beside its values:
/// the front's row indices, the in-front BK permutation and its inverse
/// (each of length `nrow`), `d_diag` / `d_subdiag` (length `ncol`), and
/// the `NodeFactors` record in the factor's node vector.
pub(crate) fn node_index_bytes(sn: &Supernode) -> usize {
    3 * sn.nrow * FIB + 2 * sn.ncol * VB + size_of::<NodeFactors>()
}

/// What the allocator adds to one node's short vectors: a growing `Vec`
/// starts at four entries. Affects the row indices, the pivot permutation
/// and its inverse, `l` and the `D` vectors of a front with fewer than
/// four; it matters when such fronts come by the thousand. Kept out of
/// [`node_index_bytes`], which counts entries.
pub(crate) fn node_rounding_bytes(sn: &Supernode) -> usize {
    let short = |len: usize| 4usize.saturating_sub(len);
    3 * short(sn.nrow) * FIB + (short(sn.nrow.saturating_mul(sn.ncol)) + 2 * short(sn.ncol)) * VB
}

pub(crate) fn pattern_bytes(p: &CscPattern) -> usize {
    vec_bytes(&p.col_ptr) + vec_bytes(&p.row_idx)
}

pub(crate) fn mc64_bytes(c: &crate::scaling::Mc64Cache) -> usize {
    vec_bytes(&c.perm) + vec_bytes(&c.u) + vec_bytes(&c.v) + vec_bytes(&c.cmax)
}

/// Heap bytes the analysis of a matrix of order `n` holds when the column
/// counts are computed, its usual high-water mark, besides the patterns:
/// the ordering, its elimination tree (`Option<usize>` parents, two
/// words each), the postorder and its inverse, the permutation and its
/// inverse and the final tree; and `column_counts_gnp`'s own arrays:
/// postorder, first descendants, a child list per column (a three-word
/// header, and at most four entries of capacity per child), four
/// scratch vectors and the result.
pub(crate) fn count_arrays(n: usize) -> usize {
    const PIPELINE: usize = 1 + 2 + 2 + 2 + 2;
    const GNP: usize = 1 + 1 + (3 + 4) + 4 + 1;
    (PIPELINE + GNP) * n * IB
}

/// Held on top when the columns are renumbered and the counts taken
/// again, besides the second permuted pattern: the first counts, the
/// biased postorder and its inverse, the new permutation and its
/// inverse, the new tree, and a flag per column.
pub(crate) fn renumber_arrays(n: usize) -> usize {
    (1 + 2 + 2 + 2) * n * IB + n
}

/// What a raced prefix keeps besides its permuted pattern: the
/// permutation and its inverse, the tree and the column counts.
pub(crate) fn prefix_arrays(n: usize) -> usize {
    (2 + 2 + 1) * n * IB
}

/// Scratch of the ordering itself. Zero for the quotient-graph
/// orderings, whose workspace (about two words per entry and per
/// column) stays below the column-count stage. The nested-dissection
/// crates hold a hierarchy of coarsened graphs and an AMD workspace.
/// That allowance is measured, not derived: bands of half-width 3 to
/// 40 and random graphs peak at 6 to 7 words per pattern entry, dense
/// matrices just under 8.
pub(crate) fn ordering_scratch(method: &OrderingMethod, p: &CscPattern) -> usize {
    match method {
        OrderingMethod::MetisND | OrderingMethod::ScotchND | OrderingMethod::KahipND => {
            (8 * p.row_idx.len() + 8 * p.n) * IB
        }
        _ => 0,
    }
}

/// High-water of the first value permutation of a `Solver`: its cache is
/// empty, so `P·A·Pᵀ` is rebuilt from triplets. Live then, over the
/// analysis: the input pattern, `row_map`, the two scaling vectors, the
/// triplets (as tuples and as three arrays), the matrix under construction
/// with its column counts and offsets, the sorted copy, and the longest
/// column as (row, value) pairs, which is at most the largest front.
pub(crate) fn first_permute_peak(sym: &SymbolicFactorization) -> usize {
    let nnz = input_stored_nnz(sym);
    let held = (4 * sym.n + 1 + nnz) * IB;
    let rebuild = (4 * sym.n + 2) * IB + (3 + 3 + 2 + 2) * nnz * VB;
    let longest = sym.supernodes.iter().map(|sn| sn.nrow).max().unwrap_or(0);
    analysis_heap_bytes(sym) + held + rebuild + longest * (IB + VB)
}

/// Allowance for the small fixed-size allocations of a first factorization
/// (measured: 2 to 3 KB, whatever the matrix). It decides only for tiny
/// matrices and exact ties.
pub(crate) const FIXED_BYTES: usize = 4 * 1024;

/// Allowance for a rayon pool of `threads` workers (queues, sleep state,
/// thread handles). Measured at 6 to 9 KB per thread for 1 to 64 threads.
pub(crate) fn thread_pool_bytes(threads: usize) -> usize {
    threads.max(1).saturating_add(1).saturating_mul(8 * 1024)
}

/// Heap bytes held by an analysis, by capacity. A `Solver` keeps its
/// analysis cached for the next factorization of the same pattern.
pub(crate) fn analysis_heap_bytes(sym: &SymbolicFactorization) -> usize {
    let mut b = vec_bytes(&sym.perm) + vec_bytes(&sym.perm_inv) + vec_bytes(&sym.supernodes);
    for sn in &sym.supernodes {
        b += vec_bytes(&sn.children);
    }
    b += vec_bytes(&sym.contrib_sizes)
        + vec_bytes(&sym.small_leaf_groups)
        + vec_bytes(&sym.snode_group)
        + vec_bytes(&sym.static_row_offsets)
        + vec_bytes(&sym.static_row_flat);
    for g in &sym.small_leaf_groups {
        b += vec_bytes(&g.members) + vec_bytes(&g.member_rows) + vec_bytes(&g.offsets);
        for r in &g.member_rows {
            b += vec_bytes(r);
        }
    }
    if let crate::symbolic::OrderingMethod::External(p) = &sym.resolved_method {
        b += vec_bytes(p);
    }
    if let Some(c) = &sym.cached_mc64 {
        b += mc64_bytes(c);
    }
    b
}

/// Stored entries of the input matrix, recovered from the analysis:
/// `pattern_nnz` counts both triangles, so a lower-triangle input with
/// a full diagonal stores `(nnz_full + n) / 2`.
fn input_stored_nnz(sym: &SymbolicFactorization) -> usize {
    (sym.pattern_nnz + sym.n) / 2
}

/// Numeric workspace and `Solver` caches of the sequential path, sized
/// from the input: the permuted copy `P·A·Pᵀ` (kept by the permute cache
/// after the call), the input pattern (held once, by the `Solver` and the
/// cache together: issue #268), the cache's inverse permutation and value
/// route, `row_map`, `build_seen`, the two scaling vectors,
/// the per-supernode contribution-slot vector and `is_root`; and what the
/// returned factor holds once per factorization, its copies of the
/// permutation and its inverse and the assembly-tree parents.
pub(crate) fn workspace_bytes(sym: &SymbolicFactorization) -> usize {
    let n = sym.n;
    let s = sym.supernodes.len();
    let nnz = input_stored_nnz(sym);
    let csc_pattern = (n + 1) * IB + nnz * IB;
    let permuted = csc_pattern + nnz * VB;
    let permute_cache = csc_pattern + n * IB + nnz * IB;
    let scratch = n * IB + n + 2 * n * VB;
    let slots = s * (size_of::<Option<ContribBlock<Packed>>>() + 1);
    let factor_arrays = 2 * n * IB + s * size_of::<Option<usize>>();
    permuted + permute_cache + scratch + slots + factor_arrays
}

/// The pooled frontal buffer's capacity (entries) after a sequence of
/// fronts, by the one growth rule of `dense::matrix::grow_pooled_front`.
fn grow_pool(cap: usize, nrow: usize) -> usize {
    let needed = nrow * nrow;
    if cap < needed {
        needed.max(2 * cap)
    } else {
        cap
    }
}

/// Panel width of the blocked dense kernel (`BkParams::block_size`
/// default).
const PANEL: usize = 64;

/// The dense kernel's pooled scratch once it has factored a front of
/// order `r`: the packed trailing update's A and two B panels, up to
/// `r × PANEL` entries each, the working subdiagonal of `D` and the panel
/// `D` values, none of which grows past its need
/// (`dense::factor::zeroed_exact`); and the driver's list of a child's
/// positions in the front.
fn kernel_scratch_bytes(r: usize) -> usize {
    (3 * r * PANEL + r + PANEL) * VB + positions_bytes(r)
}

/// Pack buffers of trailing updates split across a pool of `threads`
/// workers, in fronts of order up to `r`. On top of
/// [`kernel_scratch_bytes`], which the workers keep from other panels.
pub(crate) fn split_update_bytes(r: usize, threads: usize) -> usize {
    crate::dense::factor::intrafront_pack_bytes(r, PANEL, threads)
}

/// Scratch for the positions of a child block's rows in a front of order
/// `r` (`FactorWorkspace::positions`), by the growth rule of a `Vec`.
fn positions_bytes(r: usize) -> usize {
    2 * r.max(4) * FIB
}

/// Packed value entries of a node's contribution block.
fn packed_len(sn: &Supernode) -> usize {
    let c = sn.contrib_nrow();
    c * (c + 1) / 2
}

/// Largest bytes one live block of `sn` can hold whatever buffer it was
/// recycled from: values up to `recycle_cap_limit` entries. Its rows are
/// the analysis's (issue #267).
fn block_bytes_bound(sn: &Supernode) -> usize {
    match packed_len(sn) {
        0 => 0,
        len => recycle_cap_limit(len) * VB,
    }
}

/// Sequential driver's numeric peak: walk the postorder as the driver
/// does, adding each node's stored factor, its contribution block and the
/// frontal pool's capacity, and keep the largest total. Children's blocks
/// are consumed at their parent's assembly, each buffer passing into the
/// single-slot contribution pool (dropping the one there); the node's own
/// block is then extracted into the pooled buffer, keeping its capacity,
/// so block capacities are simulated, not just their lengths.
pub(crate) fn sequential_numeric_peak(sym: &SymbolicFactorization) -> usize {
    walk_fronts(sym, None).peak
}

/// High-water of a repeat `Solver::factor` on the same pattern, analysis and
/// caches included (issue #268 review). The previous factor's buffers are
/// handed back to the driver, which takes them one node at a time, so the
/// whole stored factor is live from the start, with the frontal buffer, the
/// kernel scratch and the recycled block at their final size. Two peaks:
///
/// - the second call permutes the values from triplets once more, because
///   the first does not build the permute cache (a one-shot caller would
///   not use it);
/// - the numeric phase, over the full factor instead of a growing one.
///
/// A call that reuses an MC64 scaling also holds the cached vector with its
/// mask, the copy handed to the driver, and the driver's own copy of its
/// parameters.
pub(crate) fn repeat_peak(sym: &SymbolicFactorization) -> usize {
    let first = walk_fronts(sym, None);
    let stored: usize = sym
        .supernodes
        .iter()
        .map(|sn| node_value_bytes(sn) + node_index_bytes(sn) + node_rounding_bytes(sn))
        .sum();
    let scaling = sym.n * (3 * VB + 1);
    let recycled = sym.supernodes.len() * size_of::<Option<RecycledNode>>();
    let permute = first_permute_peak(sym) + stored + first.kept();
    let numeric = analysis_heap_bytes(sym)
        + workspace_bytes(sym)
        + stored
        + walk_fronts(sym, Some(&first)).peak;
    permute.max(numeric) + scaling + recycled
}

/// What [`walk_fronts`] reports: the high-water, and the buffers the
/// workspace keeps for the next call.
struct FrontWalk {
    peak: usize,
    front_cap: usize,
    pool: Option<usize>,
    max_rows: usize,
}

impl FrontWalk {
    fn kept(&self) -> usize {
        (self.front_cap + self.pool.unwrap_or(0)) * VB + kernel_scratch_bytes(self.max_rows)
    }
}

/// The postorder walk of the sequential driver. With `prev`, the walk of a
/// repeat call: it starts from the buffers `prev` left and does not count
/// the stored factor, which the caller adds whole.
fn walk_fronts(sym: &SymbolicFactorization, prev: Option<&FrontWalk>) -> FrontWalk {
    let sns = &sym.supernodes;
    let mut cap_of = vec![0usize; sns.len()];
    let mut stored = 0usize;
    let mut live = 0usize;
    let mut front_cap = prev.map_or(0, |p| p.front_cap);
    let mut pool = prev.and_then(|p| p.pool);
    let mut max_rows = prev.map_or(0, |p| p.max_rows);
    let mut peak = 0usize;
    for (k, sn) in sns.iter().enumerate() {
        front_cap = grow_pool(front_cap, sn.nrow);
        max_rows = max_rows.max(sn.nrow);
        let scratch = kernel_scratch_bytes(max_rows);
        let held = |pool: Option<usize>| pool.map_or(0, |c| c * VB) + scratch;
        // Assembly: the front and every child's block are live.
        peak = peak.max(stored + live + front_cap * VB + held(pool));
        for &c in &sn.children {
            if let Some(child) = sns.get(c) {
                if packed_len(child) > 0 {
                    live -= cap_of[c] * VB;
                    pool = Some(cap_of[c]);
                }
            }
        }
        if prev.is_none() {
            stored += node_value_bytes(sn) + node_index_bytes(sn) + node_rounding_bytes(sn);
        }
        let len = packed_len(sn);
        if len > 0 {
            cap_of[k] = recycled_block_cap(pool.take(), len);
            live += cap_of[k] * VB;
        }
        peak = peak.max(stored + live + front_cap * VB + held(pool));
    }
    FrontWalk {
        peak,
        front_cap,
        pool,
        max_rows,
    }
}

/// The parallel task-graph driver's extra memory over the factor.
pub(crate) struct ParallelModel {
    /// Held once whatever the thread count: the shared contribution-slot
    /// and result-slot vectors, the task plan, allocator rounding.
    pub shared_bytes: usize,
    /// Largest total of task-root contribution blocks that can be
    /// finished and waiting at once: the maximum-weight antichain of the
    /// task tree. Bounds the frontier under any schedule.
    pub frontier_bytes: usize,
    /// `running_bytes[k]` bounds what `k + 1` workers hold beside the
    /// factor and the frontier: each its fixed workspace (`row_map`,
    /// `build_seen`, its contribution-slot vector), plus the `k + 1`
    /// largest task pools (frontal pool and kernel scratch) and the
    /// `k + 1` largest live-block peaks inside one task. A worker's pools
    /// only grow to the largest front of the tasks it ran, so distinct
    /// workers' pools are bounded by distinct tasks'. Truncated to
    /// [`MAX_RUNNING`] entries.
    pub running_bytes: Vec<usize>,
    /// One worker's fixed workspace, for workers beyond `running_bytes`.
    pub worker_fixed_bytes: usize,
}

/// Length cap of [`ParallelModel::running_bytes`].
pub(crate) const MAX_RUNNING: usize = 1024;

/// Build the parallel model from the task plan's shape. `tasks` lists,
/// for each task root, its inline nodes in postorder followed by the
/// root itself; `parent_task[t]` is the task that consumes `t`'s block.
pub(crate) fn parallel_model(
    sym: &SymbolicFactorization,
    tasks: &[(usize, &[usize])],
    parent_task: &[Option<usize>],
) -> ParallelModel {
    let sns = &sym.supernodes;
    let s = sns.len();

    // Per task: the live-block peak inside its inline subtree (in
    // postorder, freeing a child's block once its parent has run;
    // children that are task roots are frontier blocks, counted there),
    // and the frontal pool and kernel scratch its largest front needs
    // (the pool under twice that front, by its doubling rule). Each block
    // is counted at its largest possible capacity ([`block_bytes_bound`]): which buffer a
    // worker recycles depends on the schedule.
    let mut is_inline_of = vec![false; s];
    let mut task_peaks = Vec::with_capacity(tasks.len());
    let mut task_pools = Vec::with_capacity(tasks.len());
    for &(root, owned) in tasks {
        for &k in owned {
            is_inline_of[k] = true;
        }
        let mut live = 0usize;
        let mut peak = 0usize;
        let mut max_rows = 0usize;
        for &k in owned.iter().chain(std::iter::once(&root)) {
            let sn = &sns[k];
            max_rows = max_rows.max(sn.nrow);
            live += block_bytes_bound(sn);
            peak = peak.max(live);
            for &c in &sn.children {
                if c < s && is_inline_of[c] {
                    live -= block_bytes_bound(&sns[c]);
                }
            }
        }
        for &k in owned {
            is_inline_of[k] = false;
        }
        task_peaks.push(peak);
        task_pools.push(2 * max_rows * max_rows * VB + kernel_scratch_bytes(max_rows));
    }

    // Maximum-weight antichain of task-root blocks over the task tree:
    // best(t) = max(block(t), Σ best(child tasks)). Task roots appear in
    // ascending (post)order, so children precede parents.
    let mut child_sum = vec![0usize; s];
    let mut frontier = 0usize;
    for &(root, _) in tasks {
        let best = block_bytes_bound(&sns[root]).max(child_sum[root]);
        match parent_task.get(root).copied().flatten() {
            Some(p) if p < s => child_sum[p] += best,
            _ => frontier += best,
        }
    }

    let slot = size_of::<Option<ContribBlock<Packed>>>();
    let worker_fixed = sym.n * IB + sym.n + s * slot;
    task_peaks.sort_unstable_by(|a, b| b.cmp(a));
    task_pools.sort_unstable_by(|a, b| b.cmp(a));
    let mut running = Vec::with_capacity(tasks.len().min(MAX_RUNNING));
    let mut acc = 0usize;
    for (peak, pool) in task_peaks.iter().zip(&task_pools).take(MAX_RUNNING) {
        acc += worker_fixed + peak + pool;
        running.push(acc);
    }
    // Shared: contribution slots, result slots, the task plan (owned
    // lists, parent/pending/flop arrays, is_root), the previous factor's
    // buffers waiting to be reused (their contents are the stored factor),
    // and the rounding of the stored factor's short vectors.
    let shared = s * (slot + size_of::<Option<NodeFactors>>())
        + s * size_of::<Mutex<Option<RecycledNode>>>()
        + s * (3 * IB + 2 * IB + 1 + 8)
        + sns.iter().map(node_rounding_bytes).sum::<usize>();

    ParallelModel {
        shared_bytes: shared,
        frontier_bytes: frontier,
        running_bytes: running,
        worker_fixed_bytes: worker_fixed,
    }
}
