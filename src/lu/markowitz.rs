//! Threshold-Markowitz LU: the pivot order is chosen from the numbers, not ahead
//! of them (issue #167).
//!
//! The shipped sparse path splits into [`SparseLuSymbolic::analyze`] (a static
//! fill-reducing column permutation, AMD on the AᵀA pattern) and
//! [`SparseLu::factor`] (Gilbert–Peierls with partial pivoting inside that
//! order). On real LP bases that split is expensive: measured on 16 discopt
//! simplex bases, the static order reaches geomean fill 3.00x where a Markowitz
//! order reaches 1.11x, and SuperLU/COLAMD — the same algorithm class — is 3.24x,
//! which is why comparing against it could not detect the headroom
//! (`dev/research/lu-fill-markowitz-2026-08-13.md`).
//!
//! This module is the other half: a right-looking factorization that picks each
//! pivot `(i, j)` to minimise the Markowitz count `(r_i - 1)(c_j - 1)` over the
//! *active* submatrix, subject to the relative-magnitude threshold
//! `|a_ij| ≥ u · max_k |a_kj|`. It is not an ordering — the pivot depends on
//! values that only exist part-way through the elimination — so it replaces both
//! phases rather than slotting into either.
//!
//! **The Suhl–Suhl peel (#160) is a special case of this, not a separate step.**
//! A column singleton has Markowitz count 0 and is therefore taken immediately,
//! so a triangularizable basis is triangularized here with no peel code at all.
//! That is why the oracle reaches 1.00x fill on the 93–99% triangularizable
//! bases in the corpus.
//!
//! # Storage
//!
//! The active submatrix is **column-major with values** (`cols[j]`), plus a
//! row-wise *index-only* list (`row_cols[i]`) that is allowed to carry stale and
//! duplicate entries and is deduplicated with a mark array when a pivot row is
//! gathered. Both are packed into one buffer each ([`Lists`]) rather than one
//! `Vec` per column or row (issue #232). Each column entry knows the slot of
//! its record in its row's list, and each row record the entry's position in
//! its column, so gathering a pivot row reads its entries directly instead
//! of searching each column for them ([`CEnt`]).
//!
//! The count heaps that drive the general pivot search are built only when the
//! singleton stacks first run dry, from a log of what they would have held, so
//! the pivots are exactly those of eagerly maintained heaps (issue #232). The rank-1 update runs column-oriented — for each alive column `j`
//! in the pivot row, `col_j ← col_j − u_j · l` — so finding `u_j` costs a scan of
//! `col_j`, which that column's rebuild pays for anyway. The pivot search reads
//! column values directly, which is what it needs: both `max_k|a_kj|` and the
//! threshold test are per column.
//!
//! `rcnt` / `ccnt` are maintained exactly. They are not a heuristic cache — a
//! drifted count makes every subsequent Markowitz cost a cost of the wrong
//! matrix.
//!
//! # Stability
//!
//! Accepting a non-maximal pivot bounds `max|L| ≤ 1/u` and bounds element growth
//! much more weakly than partial pivoting does. On QPLIB_1157 at `u = 0.1` the
//! oracle measured `max|U|/max|B| = 81.8` and `max|L| = 9.70` against SuperLU's
//! 2.56 and 1.00. That is the trade this path makes; `LuParams::max_growth` and
//! [`SparseLu::should_refactor_growth`] are the existing instruments for it.

use super::sparse_matrix::SparseColMatrix;
use crate::error::FeralError;
use crate::lu::LuSingularAction;

/// Raw output of the elimination, in **original** row/column indices. The caller
/// remaps to pivot positions and assembles the [`SparseLu`](super::SparseLu).
pub(super) struct MarkowitzFactor {
    /// `perm[k]` = original row of pivot `k`.
    pub perm: Vec<usize>,
    /// `qcol[k]` = original column of pivot `k`.
    pub qcol: Vec<usize>,
    /// `L` in CSC over pivot positions; `l_row_idx` holds **original** rows.
    pub l_col_ptr: Vec<usize>,
    pub l_row_idx: Vec<usize>,
    pub l_val: Vec<f64>,
    /// `U` row per pivot position, entries `(original column, value)`, the
    /// diagonal included but not necessarily first, the rows packed in one
    /// buffer: row `k` is `u_ent[u_ptr[k]..u_ptr[k + 1]]`.
    pub u_ptr: Vec<usize>,
    pub u_ent: Vec<(usize, f64)>,
    /// `max|A|` of the factored (possibly scaled) matrix.
    pub a_max: f64,
}

/// Variable-length lists, one per column (or row), packed in one buffer.
///
/// Replaces `Vec<Vec<T>>` for the active submatrix (issue #232): on a
/// near-triangular LP basis with m = 17 470 the per-list `Vec`s were ~35k small
/// allocations per factorization, most of them for lists that are consumed at
/// a singleton step and never grow. A list that outgrows its slot moves to the
/// end of the buffer with doubled capacity, so total storage stays within a
/// constant factor of the largest size each list ever reaches; the abandoned
/// slots are not reclaimed, which is fine for a buffer that lives for one
/// factorization.
///
/// `push` and `swap_remove` reproduce `Vec`'s element order exactly, so the
/// pivot search's tie-breaks (which depend on that order) are those of the
/// `Vec<Vec<T>>` it replaced.
#[derive(Debug, Clone, Default)]
struct Lists<T> {
    start: Vec<usize>,
    len: Vec<usize>,
    cap: Vec<usize>,
    data: Vec<T>,
}

impl<T: Copy + Default> Lists<T> {
    /// Empty lists, list `j` with room for `caps[j]` entries before it has to
    /// move. Filled with [`Self::push`].
    #[cfg(test)]
    fn with_capacities(caps: &[usize]) -> Self {
        let mut l = Self {
            start: Vec::new(),
            len: Vec::new(),
            cap: Vec::new(),
            data: Vec::new(),
        };
        l.reset(caps);
        l
    }

    /// Make these the lists [`Self::with_capacities`] would build, reusing
    /// the buffers (issue #232: in-place refactorization). The elimination
    /// builds its lists with [`Self::reset_full`]; this is the oracle the
    /// tests compare that against.
    #[cfg(test)]
    fn reset(&mut self, caps: &[usize]) {
        self.start.clear();
        let mut total = 0usize;
        for &c in caps {
            self.start.push(total);
            total += c;
        }
        self.len.clear();
        self.len.resize(caps.len(), 0);
        self.cap.clear();
        self.cap.extend_from_slice(caps);
        self.data.clear();
        self.data.resize(total, T::default());
    }

    /// Lists `0..caps.len()` laid out back to back, list `j` already
    /// holding `caps[j]` entries, with `data` left empty: the caller writes
    /// the entries itself, list after list (`data.extend`), or sizes `data`
    /// and writes them in place. Either way each entry is written once,
    /// instead of zero-filled by [`Self::reset`] and written again by a
    /// `push` (issue #232). The result equals [`Self::reset`] followed by a
    /// `push` of each entry into its list.
    fn reset_full(&mut self, caps: &[usize]) -> usize {
        self.start.clear();
        let mut total = 0usize;
        for &c in caps {
            self.start.push(total);
            total += c;
        }
        self.len.clear();
        self.len.extend_from_slice(caps);
        self.cap.clear();
        self.cap.extend_from_slice(caps);
        self.data.clear();
        total
    }

    #[inline]
    fn get(&self, j: usize) -> &[T] {
        let s = self.start[j];
        &self.data[s..s + self.len[j]]
    }

    #[inline]
    fn get_mut(&mut self, j: usize) -> &mut [T] {
        let s = self.start[j];
        let l = self.len[j];
        &mut self.data[s..s + l]
    }

    #[inline]
    fn push(&mut self, j: usize, x: T) {
        if self.len[j] == self.cap[j] {
            self.grow(j);
        }
        let at = self.start[j] + self.len[j];
        self.data[at] = x;
        self.len[j] += 1;
    }

    #[cold]
    fn grow(&mut self, j: usize) {
        let (s, l, c) = (self.start[j], self.len[j], self.cap[j]);
        let new_cap = (2 * c).max(4);
        if s + c == self.data.len() {
            // Already the last slot: extend in place.
            self.data.resize(s + new_cap, T::default());
        } else {
            let ns = self.data.len();
            self.data.extend_from_within(s..s + l);
            self.data.resize(ns + new_cap, T::default());
            self.start[j] = ns;
        }
        self.cap[j] = new_cap;
    }

    /// `Vec::swap_remove`: the last element takes position `k`.
    #[inline]
    fn swap_remove(&mut self, j: usize, k: usize) {
        let s = self.start[j];
        let last = s + self.len[j] - 1;
        self.data.swap(s + k, last);
        self.len[j] -= 1;
    }

    #[inline]
    fn clear(&mut self, j: usize) {
        self.len[j] = 0;
    }
}

/// Column-heap entry `(count, column)` as one `u64`: `count << 32 | column`.
/// Ordering equals the tuple's while both are below 2^32, which
/// `markowitz_factor` checks (`count <= m` always).
#[inline]
fn ckey(count: usize, col: usize) -> u64 {
    ((count as u64) << 32) | col as u64
}

#[inline]
fn ckey_count(key: u64) -> usize {
    (key >> 32) as usize
}

#[inline]
fn ckey_col(key: u64) -> usize {
    (key & 0xFFFF_FFFF) as usize
}

/// Min-heap of `u64` keys with four children per node (issue #232).
///
/// Replaces `BinaryHeap<Reverse<u64>>` for the column counts. A priority
/// queue over totally ordered keys pops the same sequence whatever its shape:
/// equal keys are equal values, so no tie can be broken differently. The
/// search therefore sees exactly what the binary heap gave it; what changes
/// is the cost. Four children per node halve the depth, and on the
/// piperout-d27 basis the search pops ~32k entries (~23k of them stale) per
/// factorization, which made the binary heap's sift-downs most of the
/// kernel's search time.
#[derive(Debug, Clone, Default)]
struct MinHeap4 {
    data: Vec<u64>,
}

impl MinHeap4 {
    /// Heapify `data` in place, reusing its buffer.
    fn from_vec(data: Vec<u64>) -> Self {
        let mut h = Self { data };
        h.heapify();
        h
    }

    /// Restore the heap order over whatever `data` holds.
    fn heapify(&mut self) {
        let n = self.data.len();
        if n > 1 {
            let mut i = (n - 2) / 4 + 1;
            while i > 0 {
                i -= 1;
                self.sift_down(i);
            }
        }
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    /// Drop every key `keep` rejects and re-heapify, in place.
    fn retain(&mut self, keep: impl FnMut(&u64) -> bool) {
        let mut data = std::mem::take(&mut self.data);
        data.retain(keep);
        *self = Self::from_vec(data);
    }

    #[inline]
    fn peek(&self) -> Option<u64> {
        self.data.first().copied()
    }

    #[inline]
    fn push(&mut self, key: u64) {
        let mut i = self.data.len();
        self.data.push(key);
        while i > 0 {
            let p = (i - 1) / 4;
            let pk = self.data[p];
            if pk <= key {
                break;
            }
            self.data[i] = pk;
            i = p;
        }
        self.data[i] = key;
    }

    /// Remove the smallest key (no-op on an empty heap).
    #[inline]
    fn pop(&mut self) {
        let Some(last) = self.data.pop() else {
            return;
        };
        if !self.data.is_empty() {
            self.data[0] = last;
            self.sift_down(0);
        }
    }

    #[inline]
    fn sift_down(&mut self, mut i: usize) {
        let n = self.data.len();
        let key = self.data[i];
        loop {
            let c0 = 4 * i + 1;
            if c0 >= n {
                break;
            }
            let end = (c0 + 4).min(n);
            let mut best = c0;
            let mut bk = self.data[c0];
            for (c, &ck) in self.data[c0 + 1..end].iter().enumerate() {
                if ck < bk {
                    best = c0 + 1 + c;
                    bk = ck;
                }
            }
            if bk >= key {
                break;
            }
            self.data[i] = bk;
            i = best;
        }
        self.data[i] = key;
    }
}

/// The column-count priority queue: one [`MinHeap4`] per count (issue #232).
///
/// Keys are `count << 32 | column` (`ckey`), so the smallest key lives in the
/// lowest non-empty bucket and is that bucket's smallest: popping from there
/// gives the sequence one heap over all keys gives, duplicates included. What
/// changes is depth. Most entries are old, larger counts of live columns
/// (kept because a fill can bring a column back to them); here they sit in
/// buckets the search rarely reaches instead of deepening every pop.
#[derive(Debug, Clone, Default)]
struct CountBuckets {
    b: Vec<MinHeap4>,
    /// No bucket below this one holds a key.
    lo: usize,
    len: usize,
}

impl CountBuckets {
    /// Empty, keeping the buckets' buffers.
    fn clear(&mut self) {
        for h in self.b.iter_mut() {
            h.data.clear();
        }
        self.lo = 0;
        self.len = 0;
    }

    #[inline]
    fn bucket(&mut self, c: usize) -> &mut MinHeap4 {
        if c >= self.b.len() {
            self.b.resize_with(c + 1, MinHeap4::default);
        }
        &mut self.b[c]
    }

    /// Replace the contents with `keys`.
    fn build(&mut self, keys: impl Iterator<Item = u64>) {
        self.clear();
        for k in keys {
            self.bucket(ckey_count(k)).data.push(k);
            self.len += 1;
        }
        for h in self.b.iter_mut() {
            h.heapify();
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push(&mut self, k: u64) {
        let c = ckey_count(k);
        self.bucket(c).push(k);
        self.len += 1;
        self.lo = self.lo.min(c);
    }

    /// Smallest key.
    #[inline]
    fn peek(&mut self) -> Option<u64> {
        while let Some(h) = self.b.get(self.lo) {
            if let Some(k) = h.peek() {
                return Some(k);
            }
            self.lo += 1;
        }
        None
    }

    /// Remove the smallest key (no-op when empty).
    #[inline]
    fn pop(&mut self) {
        if self.peek().is_some() {
            self.b[self.lo].pop();
            self.len -= 1;
        }
    }

    /// Drop every key `keep` rejects.
    fn retain(&mut self, mut keep: impl FnMut(&u64) -> bool) {
        self.len = 0;
        for h in self.b.iter_mut() {
            if !h.data.is_empty() {
                h.retain(&mut keep);
                self.len += h.len();
            }
        }
        self.lo = 0;
    }
}

/// How many live rows have each count: the smallest live row count in O(1)
/// amortised, without a heap (issue #232).
///
/// The search only needs `min_i r_i` over live rows (as a lower bound), and
/// duplicates cannot change a minimum, so unlike the column heap this one
/// has no hidden state to preserve: it reports exactly what the lazy row heap
/// it replaces reported. Each live row is registered under the count it had
/// when last [`Self::set`]; the caller re-registers every row whose count
/// changed before the next query, and [`Self::remove`]s a row as it is
/// eliminated.
#[derive(Debug, Clone, Default)]
struct RowCounts {
    hist: Vec<usize>,
    reg: Vec<usize>,
    /// No live row has a count below this.
    lo: usize,
}

impl RowCounts {
    #[cfg(test)]
    fn new(rcnt: &[usize]) -> Self {
        let mut r = Self::default();
        r.reset(rcnt);
        r
    }

    /// Register every row under `rcnt`, reusing the buffers.
    fn reset(&mut self, rcnt: &[usize]) {
        self.hist.clear();
        self.hist.resize(rcnt.len() + 1, 0);
        for &c in rcnt {
            self.hist[c] += 1;
        }
        self.reg.clear();
        self.reg.extend_from_slice(rcnt);
        self.lo = 0;
    }

    fn set(&mut self, i: usize, c: usize) {
        self.hist[self.reg[i]] -= 1;
        if c >= self.hist.len() {
            self.hist.resize(c + 1, 0);
        }
        self.hist[c] += 1;
        self.reg[i] = c;
        self.lo = self.lo.min(c);
    }

    fn remove(&mut self, i: usize) {
        self.hist[self.reg[i]] -= 1;
    }

    /// Smallest count among live rows, `None` when no row is live.
    fn min(&mut self) -> Option<usize> {
        while self.lo < self.hist.len() && self.hist[self.lo] == 0 {
            self.lo += 1;
        }
        (self.lo < self.hist.len()).then_some(self.lo)
    }
}

/// The elimination's working storage, kept between in-place refactorizations
/// so they reset buffers instead of allocating them (issue #232). Every field
/// is fully re-initialised at the start of [`markowitz_factor`]; nothing is
/// read across calls, so a reused `MarkowitzWork` and a fresh one give the
/// same factorization.
#[derive(Debug, Clone, Default)]
pub(super) struct MarkowitzWork {
    ccnt: Vec<usize>,
    rcnt: Vec<usize>,
    cols: Lists<CEnt>,
    row_cols: Lists<(u32, u32)>,
    alive_r: Vec<bool>,
    alive_c: Vec<bool>,
    col_singletons: Vec<usize>,
    row_singletons: Vec<usize>,
    cheap_log: Vec<u64>,
    cheap: CountBuckets,
    row_counts: RowCounts,
    lscat: Vec<f64>,
    lmark: Vec<bool>,
    seen_mark: Vec<bool>,
    seen_list: Vec<usize>,
    row_seen: Vec<bool>,
    dirty_rows: Vec<usize>,
    dirty_mark: Vec<bool>,
    lvec: Vec<(usize, f64)>,
    uvec: Vec<(usize, f64)>,
    upos: Vec<usize>,
    scanned: Vec<usize>,
    heap_cnt: Vec<u32>,
    rfill: Vec<u32>,
    /// Storage for [`super::markowitz_suhl`], kept with the rest so an
    /// in-place refactor reuses it whichever rule runs.
    suhl: super::markowitz_suhl::SuhlWork,
}

impl MarkowitzWork {
    pub(super) fn suhl_mut(&mut self) -> &mut super::markowitz_suhl::SuhlWork {
        &mut self.suhl
    }
}

/// One entry of the active submatrix's column lists: its row, the slot of
/// its record in that row's list (`row_cols[row][rslot] = (column,
/// position)`), and its value. The two indices let the pivot-row gather
/// read an entry directly instead of searching its column (issue #232).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CEnt {
    row: u32,
    rslot: u32,
    val: f64,
}

/// `cols[j].swap_remove(k)`, keeping the moved entry's row record pointing
/// at its new position.
#[inline]
fn col_swap_remove(cols: &mut Lists<CEnt>, row_cols: &mut Lists<(u32, u32)>, j: usize, k: usize) {
    cols.swap_remove(j, k);
    if k < cols.len[j] {
        let e = cols.get(j)[k];
        if let Some(rec) = row_cols.get_mut(e.row as usize).get_mut(e.rslot as usize) {
            rec.1 = k as u32;
        }
    }
}

/// Append `(i, v)` to column `j` and its record to row `i`.
#[inline]
fn col_push(cols: &mut Lists<CEnt>, row_cols: &mut Lists<(u32, u32)>, j: usize, i: usize, v: f64) {
    let rslot = row_cols.len[i] as u32;
    let pos = cols.len[j] as u32;
    cols.push(
        j,
        CEnt {
            row: i as u32,
            rslot,
            val: v,
        },
    );
    row_cols.push(i, (j as u32, pos));
}

/// `v` becomes `n` copies of `x`, keeping its allocation.
fn refill<T: Clone>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

/// Right-looking threshold-Markowitz LU of `a`.
///
/// `u_thresh` is the relative pivot threshold (`0 < u ≤ 1`; `1.0` degenerates to
/// partial pivoting within the chosen column). `max_search` is the Suhl cutoff:
/// stop examining candidate columns once this many heap entries have been
/// examined and a candidate is in hand. `zero_pivot_tol` is scaled by `max|A|`
/// exactly as the Gilbert–Peierls path scales it.
///
/// `l_nnz_hint` pre-sizes the `L` arrays, and `work` is the elimination's own
/// storage, including spare output buffers (the outgoing factor's, on
/// [`SparseLu::refactor_markowitz`](super::SparseLu::refactor_markowitz)).
/// Both only change where memory comes from, never the result (issue #232).
#[allow(clippy::too_many_arguments)]
pub(super) fn markowitz_factor(
    a: &SparseColMatrix,
    u_thresh: f64,
    max_search: usize,
    zero_pivot_tol: f64,
    on_singular: LuSingularAction,
    l_nnz_hint: usize,
    work: &mut MarkowitzWork,
) -> Result<MarkowitzFactor, FeralError> {
    // Taken out for the duration and put back on success; on `Err` the caller
    // is left with an empty `MarkowitzWork`, which is still valid.
    let MarkowitzWork {
        mut ccnt,
        mut rcnt,
        mut cols,
        mut row_cols,
        mut alive_r,
        mut alive_c,
        mut col_singletons,
        mut row_singletons,
        mut cheap_log,
        mut cheap,
        mut row_counts,
        mut lscat,
        mut lmark,
        mut seen_mark,
        mut seen_list,
        mut row_seen,
        mut dirty_rows,
        mut dirty_mark,
        mut lvec,
        mut uvec,
        mut upos,
        mut scanned,
        mut heap_cnt,
        mut rfill,
        mut suhl,
    } = std::mem::take(work);
    let m = a.m;
    // Heap keys and the list records store row and column indices (and
    // positions within a row or column, which are below `m`) as `u32`.
    if m > u32::MAX as usize {
        return Err(FeralError::InvalidInput(format!(
            "threshold-Markowitz LU supports dimension up to {}, got {m}",
            u32::MAX
        )));
    }

    let mut a_max = 0.0_f64;
    for &v in a.values.iter() {
        a_max = a_max.max(v.abs());
    }
    let ztol = zero_pivot_tol * a_max;

    // ---- active submatrix ------------------------------------------------
    // Explicit zeros are dropped, so count the stored nonzeros first and size
    // the packed lists exactly.
    refill(&mut ccnt, m, 0);
    refill(&mut rcnt, m, 0);
    for (j, cj) in ccnt.iter_mut().enumerate() {
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.values[idx] != 0.0 {
                *cj += 1;
                rcnt[a.row_idx[idx]] += 1;
            }
        }
    }
    // One pass builds both sides. Column lists are laid out in input order,
    // so they are a straight copy. Row lists are filled in the same order, so
    // an entry's slot in its row's list is that row's running count
    // (`rfill`), and the row record lands at `start + slot`: one scatter
    // pass, the same lists `reset` + `push` would build (issue #232).
    refill(&mut rfill, m, 0);
    let cols_total = cols.reset_full(&ccnt);
    cols.data.reserve(cols_total);
    let rows_total = row_cols.reset_full(&rcnt);
    row_cols.data.resize(rows_total, (0, 0));
    for j in 0..m {
        let mut pos = 0u32;
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            let (i, v) = (a.row_idx[idx], a.values[idx]);
            if v != 0.0 {
                let rslot = rfill[i];
                rfill[i] += 1;
                row_cols.data[row_cols.start[i] + rslot as usize] = (j as u32, pos);
                cols.data.push(CEnt {
                    row: i as u32,
                    rslot,
                    val: v,
                });
                pos += 1;
            }
        }
    }
    debug_assert_eq!(cols.data.len(), cols_total);
    refill(&mut alive_r, m, true);
    refill(&mut alive_c, m, true);

    // Suhl-Suhl inside the Markowitz loop. A column with one live entry has
    // Markowitz cost 0 and is always taken; so is a row with one live entry
    // whose value passes the threshold. Handling those two off a stack instead
    // of through the count heaps is what makes this competitive on
    // near-triangular LP bases, where 93-99% of the columns peel and the heap
    // traffic would otherwise dominate the whole factorization
    // (`dev/research/lu-fill-markowitz-2026-08-13.md`). It changes cost, not the
    // pivot rule: these are exactly the pivots the general search would pick.
    col_singletons.clear();
    col_singletons.extend((0..m).filter(|&j| ccnt[j] == 1));
    row_singletons.clear();
    row_singletons.extend((0..m).filter(|&i| rcnt[i] == 1));

    // Lazy min-heap over the column counts; stale pairs are discarded on pop.
    // (The row side only needs the smallest live row count: `RowCounts`.)
    //
    // **The heap contents are part of the pivot rule.** The heap can hold
    // several live copies of `(c, j)` (a column re-pushed without its count
    // changing, or a count returning to an earlier value), the search scans
    // and counts each copy against `max_search`, so how far it looks depends
    // on the multiset of entries. pounce's active-set QP uses this
    // factorization as a rank-reveal probe, and a search that examined each
    // column once instead (an earlier revision of #232) changed which rows it
    // declared dependent and made QGFRDXPN cycle to the iteration cap
    // (PR #234). So the multiset is reproduced exactly, not approximated.
    //
    // Nothing pops the heap until the first step with no singleton pivot, so
    // up to that step it is just "initial entries + every push", in
    // order-free form. During the singleton peel those entries go into a
    // plain log (an append, not a sift), and the heap is built from the log by
    // one heapify when the stacks first run dry. A min-heap's sequence of
    // popped values depends only on its multiset (equal entries are equal
    // values), so the search then sees exactly what the eagerly maintained
    // heap would have held. Entries for columns already eliminated are left
    // out of the build: they are discarded on every pop and a dead column
    // never comes back, so dropping them changes nothing but cost. On a
    // near-triangular LP basis that is ~17k entries the eager heap sifted in
    // and then popped one at a time (issue #232).
    let mut heaps_built = false;
    // Entries are `(count, column)` packed as `count << 32 | column`
    // (`ckey`), which orders exactly like the tuple for values below 2^32 and
    // makes each heap comparison and move one `u64` (issue #232).
    cheap_log.clear();
    cheap_log.extend((0..m).map(|j| ckey(ccnt[j], j)));
    row_counts.reset(&rcnt);
    // `heap_cnt[j]`: entries of column `j` in `cheap` once it is built;
    // `dead_in_heap`: entries of eliminated columns still in it. Those are
    // skipped on every pop and a dead column never comes back, so dropping
    // them changes nothing the search sees. On piperout-d27 they were 22k of
    // the 22.6k stale pops, each a full sift-down of a ~13k-entry heap
    // (issue #232); they are now removed in bulk once they are half the
    // heap, at O(1) amortised each.
    refill(&mut heap_cnt, m, 0);
    let mut dead_in_heap = 0usize;
    cheap.clear();

    // ---- workspaces ------------------------------------------------------
    refill(&mut lscat, m, 0.0);
    refill(&mut lmark, m, false);
    refill(&mut seen_mark, m, false);
    seen_list.clear();
    refill(&mut row_seen, m, false);
    dirty_rows.clear();
    refill(&mut dirty_mark, m, false);
    lvec.clear();
    uvec.clear();
    // `upos[t]`: position of the pivot-row entry in column `uvec[t].0`, found
    // by the gather. Still valid when that column's update runs: each column
    // is updated once per step and only its own update moves its entries.
    upos.clear();
    scanned.clear();

    // ---- output ----------------------------------------------------------
    fn spare<T>(v: &mut Vec<T>, cap: usize) -> Vec<T> {
        let mut v = std::mem::take(v);
        v.clear();
        v.reserve(cap);
        v
    }
    let mut perm = spare(&mut suhl.perm, m);
    let mut qcol = spare(&mut suhl.qcol, m);
    let mut l_col_ptr = spare(&mut suhl.l_col_ptr, m + 1);
    let mut l_row_idx = spare(&mut suhl.l_row_idx, l_nnz_hint);
    let mut l_val = spare(&mut suhl.l_val, l_nnz_hint);
    l_col_ptr.push(0);
    // U rows in pivot order, back to back (see `MarkowitzFactor::u_ptr`).
    let mut u_ptr = spare(&mut suhl.u_ptr, m + 1);
    let mut u_ent = spare(&mut suhl.u_ent, a.values.len());
    u_ptr.push(0);

    for _step in 0..m {
        // ---- pivot search ------------------------------------------------
        // Singleton fast path first (cost 0, no heap traffic).
        let mut fast: Option<(usize, usize)> = None;
        while let Some(j) = col_singletons.pop() {
            if !alive_c[j] || ccnt[j] != 1 {
                continue;
            }
            let e = cols.get(j)[0];
            if e.val.abs() > ztol {
                fast = Some((e.row as usize, j));
                break;
            }
        }
        if fast.is_none() {
            while let Some(i) = row_singletons.pop() {
                if !alive_r[i] || rcnt[i] != 1 {
                    continue;
                }
                // Find the one live column holding it. `row_cols` carries stale
                // entries, so this is a search, not a lookup.
                let mut found = None;
                for &(j, _) in row_cols.get(i).iter() {
                    let j = j as usize;
                    if !alive_c[j] {
                        continue;
                    }
                    if let Some(e) = cols.get(j).iter().find(|e| e.row as usize == i) {
                        found = Some((j, e.val));
                        break;
                    }
                }
                // A row singleton still has to pass the threshold against its
                // own column — it is a cheap pivot, not a free one.
                if let Some((j, v)) = found {
                    let colmax = cols.get(j).iter().fold(0.0_f64, |a, e| a.max(e.val.abs()));
                    if v.abs() > ztol && v.abs() >= u_thresh * colmax {
                        fast = Some((i, j));
                        break;
                    }
                }
            }
        }

        if fast.is_none() && !heaps_built {
            cheap.build(
                cheap_log
                    .drain(..)
                    .filter(|&k| alive_c[ckey_col(k)])
                    .inspect(|&k| heap_cnt[ckey_col(k)] += 1),
            );
            heaps_built = true;
        }

        // Smallest live row count, a valid lower bound on `r_i` for the
        // remaining columns: no column can beat `(c-1)(minr-1)`.
        let minr = if fast.is_some() {
            1
        } else {
            row_counts.min().map_or(1, |c| c.max(1))
        };

        let mut best: Option<(usize, f64, usize, usize)> = None; // cost, |v|, i, j
        let mut singular_col: Option<usize> = None;
        scanned.clear();
        let mut examined = 0usize;
        if fast.is_none() && dead_in_heap > 64 && 2 * dead_in_heap > cheap.len() {
            cheap.retain(|&k| alive_c[ckey_col(k)]);
            dead_in_heap = 0;
        }
        while fast.is_none() {
            let Some(key) = cheap.peek() else {
                break;
            };
            let (c, j) = (ckey_count(key), ckey_col(key));
            if !alive_c[j] || ccnt[j] != c {
                cheap.pop();
                heap_cnt[j] -= 1;
                if !alive_c[j] {
                    dead_in_heap -= 1;
                }
                continue;
            }
            if let Some((bc, _, _, _)) = best {
                if c.saturating_sub(1) * minr.saturating_sub(1) > bc {
                    break;
                }
            }
            cheap.pop();
            heap_cnt[j] -= 1;
            // A column with several live copies is scanned once per copy and
            // each scan counts against `max_search`: see the heap comment above
            // for why that is kept.
            scanned.push(j);

            let colmax = cols
                .get(j)
                .iter()
                .fold(0.0_f64, |acc, e| acc.max(e.val.abs()));
            if colmax <= ztol {
                // Numerically empty column: not a pivot candidate, and the
                // reason this basis is singular if nothing else is left.
                singular_col = Some(singular_col.map_or(j, |p: usize| p.min(j)));
                continue;
            }
            let bar = u_thresh * colmax;
            for e in cols.get(j).iter() {
                let (i, v) = (e.row as usize, e.val);
                if v.abs() < bar {
                    continue;
                }
                let cost = rcnt[i].saturating_sub(1) * c.saturating_sub(1);
                let better = match best {
                    None => true,
                    Some((bc, bv, _, _)) => cost < bc || (cost == bc && v.abs() > bv),
                };
                if better {
                    best = Some((cost, v.abs(), i, j));
                }
            }
            examined += 1;
            if let Some((0, _, _, _)) = best {
                break;
            }
            if examined >= max_search && best.is_some() {
                break;
            }
        }
        for &j in scanned.iter() {
            if alive_c[j] {
                cheap.push(ckey(ccnt[j], j));
                heap_cnt[j] += 1;
            }
        }

        let (pi, pj) = match fast.or(best.map(|(_, _, i, j)| (i, j))) {
            Some((i, j)) => (i, j),
            None => {
                // Nothing acceptable anywhere: the remaining active submatrix has
                // no pivot above `ztol`.
                let col = singular_col
                    .or_else(|| (0..m).find(|&j| alive_c[j]))
                    .unwrap_or(0);
                match on_singular {
                    LuSingularAction::Fail => {
                        return Err(FeralError::SingularBasis { column: col });
                    }
                    LuSingularAction::PerturbToEps { abs_floor } => {
                        // Perturb in place: give the column an entry on some live
                        // row and let the normal path consume it.
                        let row = match (0..m).find(|&i| alive_r[i]) {
                            Some(r) => r,
                            None => return Err(FeralError::SingularBasis { column: col }),
                        };
                        let mag = abs_floor.max(f64::MIN_POSITIVE);
                        match cols.get_mut(col).iter_mut().find(|e| e.row as usize == row) {
                            Some(e) => e.val = if e.val < 0.0 { -mag } else { mag },
                            None => {
                                col_push(&mut cols, &mut row_cols, col, row, mag);
                                rcnt[row] += 1;
                                ccnt[col] += 1;
                                // Reached only with no fast pivot, so the
                                // heaps are built.
                                cheap.push(ckey(ccnt[col], col));
                                heap_cnt[col] += 1;
                                row_counts.set(row, rcnt[row]);
                            }
                        }
                        (row, col)
                    }
                }
            }
        };

        let pv = cols
            .get(pj)
            .iter()
            .find(|e| e.row as usize == pi)
            .map(|e| e.val)
            .ok_or(FeralError::SingularBasis { column: pj })?;

        // ---- gather the pivot column (→ L) and pivot row (→ U) ------------
        lvec.clear();
        let inv = 1.0 / pv;
        for e in cols.get(pj).iter() {
            if e.row as usize != pi {
                lvec.push((e.row as usize, e.val * inv));
            }
        }
        uvec.clear();
        upos.clear();
        for &(j, cpos) in row_cols.get(pi).iter() {
            let j = j as usize;
            if j == pj || !alive_c[j] || row_seen[j] {
                continue;
            }
            row_seen[j] = true;
            // The record's position is current unless the entry was taken
            // out by a cancellation (then it is stale, and the row check or
            // the bound fails). A column holds each row at most once, so an
            // entry that passes the check is the one the search would find.
            let col = cols.get(j);
            let k = match col.get(cpos as usize) {
                Some(e) if e.row as usize == pi => Some(cpos as usize),
                _ => col.iter().position(|e| e.row as usize == pi),
            };
            if let Some(k) = k {
                uvec.push((j, col[k].val));
                upos.push(k);
            }
        }
        for &(j, _) in row_cols.get(pi).iter() {
            row_seen[j as usize] = false;
        }

        alive_r[pi] = false;
        row_counts.remove(pi);
        alive_c[pj] = false;
        if heaps_built {
            dead_in_heap += heap_cnt[pj] as usize;
        }
        perm.push(pi);
        qcol.push(pj);

        // U row: diagonal plus the surviving row entries. This buffer becomes
        // the `SparseLu` U-row storage itself (the caller remaps it in place),
        // so it comes from the pool when one is supplied.
        u_ent.push((pj, pv));
        u_ent.extend_from_slice(&uvec);
        u_ptr.push(u_ent.len());

        // L column: the multipliers, in original rows.
        for &(i, mult) in lvec.iter() {
            l_row_idx.push(i);
            l_val.push(mult);
        }
        l_col_ptr.push(l_row_idx.len());

        // Every live row in the pivot column loses its `pj` entry.
        dirty_rows.clear();
        for &(i, _) in lvec.iter() {
            rcnt[i] -= 1;
            if !dirty_mark[i] {
                dirty_mark[i] = true;
                dirty_rows.push(i);
            }
        }
        cols.clear(pj);
        row_cols.clear(pi);

        // ---- rank-1 update, column-oriented ------------------------------
        // In place: each column is walked once, existing entries updated where
        // the pivot column touches them and swap-removed on exact cancellation,
        // and the rows the walk did not meet appended as fill.
        for &(i, lv) in lvec.iter() {
            lscat[i] = lv;
            lmark[i] = true;
        }
        for (&(j, uval), &pos) in uvec.iter().zip(upos.iter()) {
            if lvec.is_empty() || uval == 0.0 {
                // Nothing to subtract: the walk below would only take out the
                // pivot-row entry (every other entry fails its `lmark` test),
                // and it would do so with this same `swap_remove` at this same
                // position. Every column-singleton pivot lands here, so on a
                // near-triangular basis this skips most column walks
                // (issue #232).
                col_swap_remove(&mut cols, &mut row_cols, j, pos);
            } else {
                let mut k = 0;
                while k < cols.len[j] {
                    let e = cols.get(j)[k];
                    let (i, v) = (e.row as usize, e.val);
                    if i == pi {
                        col_swap_remove(&mut cols, &mut row_cols, j, k); // consumed into the U row
                        continue;
                    }
                    if uval != 0.0 && lmark[i] {
                        let nv = v - uval * lscat[i];
                        seen_mark[i] = true;
                        seen_list.push(i);
                        if nv == 0.0 {
                            // Exact cancellation: drop it, and keep the counts exact.
                            rcnt[i] -= 1;
                            if !dirty_mark[i] {
                                dirty_mark[i] = true;
                                dirty_rows.push(i);
                            }
                            col_swap_remove(&mut cols, &mut row_cols, j, k);
                            continue;
                        }
                        cols.get_mut(j)[k].val = nv;
                    }
                    k += 1;
                }
                if uval != 0.0 {
                    for &(i, lv) in lvec.iter() {
                        if seen_mark[i] {
                            continue;
                        }
                        let nv = -uval * lv;
                        if nv != 0.0 {
                            col_push(&mut cols, &mut row_cols, j, i, nv);
                            rcnt[i] += 1;
                            if !dirty_mark[i] {
                                dirty_mark[i] = true;
                                dirty_rows.push(i);
                            }
                        }
                    }
                }
                for &i in seen_list.iter() {
                    seen_mark[i] = false;
                }
                seen_list.clear();
            }
            ccnt[j] = cols.len[j];
            // Into the heap as well (or its log, before it exists): the stack
            // is a fast path, not an alternative index. A column that stops
            // being a singleton is dropped from the stack, and if it were not
            // in `cheap` too it would be invisible to the general search and
            // reported singular.
            if heaps_built {
                cheap.push(ckey(ccnt[j], j));
                heap_cnt[j] += 1;
            } else {
                cheap_log.push(ckey(ccnt[j], j));
            }
            if ccnt[j] == 1 {
                col_singletons.push(j);
            }
        }
        for &(i, _) in lvec.iter() {
            lmark[i] = false;
        }

        for &i in dirty_rows.iter() {
            dirty_mark[i] = false;
            if alive_r[i] {
                if rcnt[i] == 1 {
                    row_singletons.push(i);
                }
                row_counts.set(i, rcnt[i]);
            }
        }
    }

    *work = MarkowitzWork {
        ccnt,
        rcnt,
        cols,
        row_cols,
        alive_r,
        alive_c,
        col_singletons,
        row_singletons,
        cheap_log,
        cheap,
        row_counts,
        lscat,
        lmark,
        seen_mark,
        seen_list,
        row_seen,
        dirty_rows,
        dirty_mark,
        lvec,
        uvec,
        upos,
        scanned,
        heap_cnt,
        rfill,
        suhl,
    };

    Ok(MarkowitzFactor {
        perm,
        qcol,
        l_col_ptr,
        l_row_idx,
        l_val,
        u_ptr,
        u_ent,
        a_max,
    })
}

#[cfg(test)]
mod tests {
    use super::{ckey, ckey_col, CountBuckets, Lists, MinHeap4, RowCounts};

    /// `CountBuckets` must pop exactly what one `BinaryHeap` over the same
    /// keys pops (the oracle), under random builds, pushes, pops and
    /// `retain`s, keys packed by `ckey` as in the elimination.
    #[test]
    fn count_buckets_match_binary_heap() {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let mut seed: u64 = 0x0DDB_A11C_0FFE_E123;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut q = CountBuckets::default();
        for round in 0..20 {
            let init: Vec<u64> = (0..next(300))
                .map(|_| ckey(next(12) as usize, next(40) as usize))
                .collect();
            q.build(init.iter().copied());
            let mut o: BinaryHeap<Reverse<u64>> = init.into_iter().map(Reverse).collect();
            for step in 0..3_000 {
                match next(10) {
                    0..=3 => {
                        assert_eq!(q.peek(), o.peek().map(|r| r.0), "round {round} step {step}");
                        q.pop();
                        o.pop();
                    }
                    4 => {
                        let drop = next(40) as usize;
                        q.retain(|&k| ckey_col(k) != drop);
                        o.retain(|r| ckey_col(r.0) != drop);
                    }
                    _ => {
                        let k = ckey(next(12) as usize, next(40) as usize);
                        q.push(k);
                        o.push(Reverse(k));
                    }
                }
                assert_eq!(q.len(), o.len(), "round {round} step {step}");
            }
            let mut rest = Vec::new();
            while let Some(k) = q.peek() {
                rest.push(k);
                q.pop();
            }
            let want: Vec<u64> = std::iter::from_fn(|| o.pop().map(|r| r.0)).collect();
            assert_eq!(rest, want, "round {round}");
        }
    }

    /// `MinHeap4` must pop exactly the sequence `std`'s `BinaryHeap` pops
    /// (the oracle), duplicates included, under random pushes, pops and
    /// rebuilds from a vector: the pivot search's budget depends on it.
    #[test]
    fn min_heap4_matches_binary_heap() {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let mut seed: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for round in 0..20 {
            let init: Vec<u64> = (0..next(200)).map(|_| next(64)).collect();
            let mut h = MinHeap4::from_vec(init.clone());
            let mut o: BinaryHeap<Reverse<u64>> = init.into_iter().map(Reverse).collect();
            for step in 0..3_000 {
                if next(3) == 0 {
                    assert_eq!(h.peek(), o.peek().map(|r| r.0), "round {round} step {step}");
                    h.pop();
                    o.pop();
                } else {
                    let k = next(64);
                    h.push(k);
                    o.push(Reverse(k));
                }
            }
            let mut rest = Vec::new();
            while let Some(k) = h.peek() {
                rest.push(k);
                h.pop();
            }
            let want: Vec<u64> = std::iter::from_fn(|| o.pop().map(|r| r.0)).collect();
            assert_eq!(rest, want, "round {round}");
        }
    }

    /// `RowCounts::min` against a brute-force minimum over the live rows,
    /// under random re-registrations and removals.
    #[test]
    fn row_counts_min_matches_brute_force() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let n = 50;
        let mut cnt: Vec<usize> = (0..n).map(|_| next(8)).collect();
        let mut live = vec![true; n];
        let mut rc = RowCounts::new(&cnt);
        for step in 0..5_000 {
            let i = next(n);
            if live[i] {
                if next(25) == 0 {
                    live[i] = false;
                    rc.remove(i);
                } else {
                    // Counts can exceed the initial histogram length.
                    cnt[i] = next(n + 20);
                    rc.set(i, cnt[i]);
                }
            }
            let brute = (0..n).filter(|&r| live[r]).map(|r| cnt[r]).min();
            assert_eq!(rc.min(), brute, "step {step}");
        }
    }

    /// `Lists` must behave exactly like `Vec<Vec<T>>` under the operations the
    /// elimination uses — element order included, since the pivot search's
    /// tie-breaks read it. The oracle is `std`'s `Vec`.
    /// `reset_full` plus the entries written in order must leave exactly the
    /// state `reset` plus one `push`
    /// per item leaves (every field, so every later operation agrees too),
    /// including over a buffer that held something else before.
    #[test]
    fn lists_reset_full_equals_reset_then_push() {
        let caps = [0usize, 3, 1, 0, 2, 5, 0];
        let items: Vec<(usize, f64)> = (0..caps.iter().sum::<usize>())
            .map(|k| (k * 7 % 5, k as f64 - 2.5))
            .collect();
        let mut pushed: Lists<(usize, f64)> = Lists::with_capacities(&[4, 4]);
        pushed.push(1, (9, 9.0));
        pushed.reset(&caps);
        let mut it = items.iter();
        for (j, &c) in caps.iter().enumerate() {
            for _ in 0..c {
                if let Some(&x) = it.next() {
                    pushed.push(j, x);
                }
            }
        }
        let mut filled: Lists<(usize, f64)> = Lists::with_capacities(&[1, 6, 2]);
        filled.push(0, (3, 3.0));
        filled.reset_full(&caps);
        filled.data.extend(items.iter().copied());
        assert_eq!(filled.start, pushed.start);
        assert_eq!(filled.len, pushed.len);
        assert_eq!(filled.cap, pushed.cap);
        assert_eq!(filled.data, pushed.data);
    }

    #[test]
    fn lists_match_vec_of_vecs_under_random_ops() {
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let n = 37;
        let init: Vec<Vec<(usize, f64)>> = (0..n)
            .map(|j| (0..(j % 5)).map(|k| (k, (j * 10 + k) as f64)).collect())
            .collect();
        let caps: Vec<usize> = init.iter().map(|v| v.len()).collect();
        let mut lists: Lists<(usize, f64)> = Lists::with_capacities(&caps);
        for (j, v) in init.iter().enumerate() {
            for &x in v {
                lists.push(j, x);
            }
        }
        let mut oracle = init;
        for step in 0..20_000 {
            let j = next(n);
            match next(10) {
                0..=5 => {
                    let x = (step, step as f64 * 0.5);
                    lists.push(j, x);
                    oracle[j].push(x);
                }
                6..=8 => {
                    if !oracle[j].is_empty() {
                        let k = next(oracle[j].len());
                        lists.swap_remove(j, k);
                        oracle[j].swap_remove(k);
                    }
                }
                _ => {
                    if next(8) == 0 {
                        lists.clear(j);
                        oracle[j].clear();
                    } else if !oracle[j].is_empty() {
                        let k = next(oracle[j].len());
                        lists.get_mut(j)[k].1 = -1.0;
                        oracle[j][k].1 = -1.0;
                    }
                }
            }
            assert_eq!(lists.get(j), oracle[j].as_slice(), "step {step}, list {j}");
        }
        for (j, v) in oracle.iter().enumerate() {
            assert_eq!(lists.get(j), v.as_slice(), "final, list {j}");
        }
    }
}
