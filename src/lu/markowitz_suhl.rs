//! Threshold-Markowitz LU in the Suhl-Suhl layout ([`LuPivoting::MarkowitzSuhl`],
//! issue #232).
//!
//! Same pivot rule family as [`super::markowitz`]: a pivot `(i, j)` must
//! satisfy `|a_ij| >= u max_k |a_kj|` over the live part of column `j`, and
//! among acceptable candidates the search prefers the smallest Markowitz cost
//! `(r_i - 1)(c_j - 1)`. What differs is how the candidates are found, and
//! therefore which one wins a tie and how far the search looks. That rule's
//! pivot order is a compatibility contract (decisions.md 2026-11-13); this
//! one's is not.
//!
//! Following Suhl and Suhl (1990), the factorization runs in two stages.
//!
//! **Triangular part, by counts only.** Column singletons first, then row
//! singletons. No matrix entry changes in this stage:
//!
//! - a column singleton `(i, j)` has an empty `L` column, and removing row
//!   `i` only lowers the counts of the columns in row `i`;
//! - a row singleton `(i, j)` has a one-entry `U` row, and removing column
//!   `j` only lowers the counts of the rows in column `j`.
//!
//! So column singletons only make more column singletons and row singletons
//! only make more row singletons, and the two stacks run one after the other.
//! Both read `A` directly (columns from the input, rows from one row-wise
//! copy); `L` and `U` entries are copied out of `A` as they are found. A row
//! singleton must still pass the threshold against the live part of its
//! column. One that fails stays for the kernel: no later step of this stage
//! removes a row from its column, so it would fail again.
//!
//! **Kernel.** The rows and columns left are renumbered `0..nk` and loaded
//! into column lists `(row, value)` and row lists (pattern only). Rows and
//! columns sit in doubly linked lists by count. The search walks counts
//! `c = 1, 2, ...`, columns of count `c` then rows of count `c`. Every
//! candidate at level `c` or later costs at least `(c - 1)^2`, so the search
//! stops once its best is that cheap, after finishing a level whose next
//! level cannot beat its best, or after `max_search` rows and columns once
//! it has a candidate. The update is the column-oriented rank-1 update of
//! [`super::markowitz`], exact cancellations dropped.
//!
//! The output is the same [`MarkowitzFactor`], assembled into a `SparseLu` by
//! the shared path.
//!
//! [`LuPivoting::MarkowitzSuhl`]: super::LuPivoting::MarkowitzSuhl

use super::markowitz::MarkowitzFactor;
use super::sparse_matrix::SparseColMatrix;
use super::LuSingularAction;
use crate::error::FeralError;

const NIL: u32 = u32::MAX;

/// The kernel finishes with dense elimination once the live block of
/// dimension `d` holds at least `DENSE_FRAC * d^2` entries, for
/// `DENSE_MIN <= d <= DENSE_MAX` (`DENSE_MAX` bounds the `d^2` buffer:
/// 2048^2 doubles is 32 MiB).
const DENSE_FRAC: f64 = 0.5;
const DENSE_MIN: usize = 16;
const DENSE_MAX: usize = 2048;

/// Variable-length lists packed in one buffer; a list that outgrows its slot
/// moves to the end with doubled capacity. The kernel's active matrix.
#[derive(Debug, Clone, Default)]
struct Pool<T> {
    start: Vec<usize>,
    len: Vec<u32>,
    cap: Vec<u32>,
    data: Vec<T>,
}

impl<T: Copy + Default> Pool<T> {
    /// `n` empty lists; list `j` has room for `caps(j)` entries.
    fn reset(&mut self, n: usize, mut caps: impl FnMut(usize) -> usize) {
        self.start.clear();
        self.len.clear();
        self.cap.clear();
        let mut total = 0usize;
        for j in 0..n {
            let c = caps(j);
            self.start.push(total);
            self.len.push(0);
            self.cap.push(c as u32);
            total += c;
        }
        self.data.clear();
        self.data.resize(total, T::default());
    }

    #[inline]
    fn len(&self, j: usize) -> usize {
        self.len[j] as usize
    }

    #[inline]
    fn get(&self, j: usize) -> &[T] {
        let s = self.start[j];
        &self.data[s..s + self.len[j] as usize]
    }

    #[inline]
    fn get_mut(&mut self, j: usize) -> &mut [T] {
        let s = self.start[j];
        let l = self.len[j] as usize;
        &mut self.data[s..s + l]
    }

    #[inline]
    fn push(&mut self, j: usize, x: T) {
        if self.len[j] == self.cap[j] {
            self.grow(j);
        }
        let at = self.start[j] + self.len[j] as usize;
        self.data[at] = x;
        self.len[j] += 1;
    }

    #[cold]
    fn grow(&mut self, j: usize) {
        let (s, l, c) = (self.start[j], self.len[j] as usize, self.cap[j] as usize);
        let new_cap = (2 * c).max(4);
        if s + c == self.data.len() {
            self.data.resize(s + new_cap, T::default());
        } else {
            let ns = self.data.len();
            self.data.extend_from_within(s..s + l);
            self.data.resize(ns + new_cap, T::default());
            self.start[j] = ns;
        }
        self.cap[j] = new_cap as u32;
    }

    #[inline]
    fn swap_remove(&mut self, j: usize, k: usize) {
        let s = self.start[j];
        let last = s + self.len[j] as usize - 1;
        self.data.swap(s + k, last);
        self.len[j] -= 1;
    }

    #[inline]
    fn clear(&mut self, j: usize) {
        self.len[j] = 0;
    }
}

/// Doubly linked lists of items (rows or columns) by count.
#[derive(Debug, Clone, Default)]
struct CountLists {
    head: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    /// Count each item is filed under, `NIL` when not filed.
    at: Vec<u32>,
    /// No count below this has a non-empty list (count 0 excepted).
    lo: usize,
}

impl CountLists {
    fn reset(&mut self, n: usize) {
        self.head.clear();
        self.head.resize(n + 1, NIL);
        self.next.clear();
        self.next.resize(n, NIL);
        self.prev.clear();
        self.prev.resize(n, NIL);
        self.at.clear();
        self.at.resize(n, NIL);
        self.lo = 1;
    }

    #[inline]
    fn link(&mut self, x: usize, c: usize) {
        if c >= self.head.len() {
            self.head.resize(c + 1, NIL);
        }
        let h = self.head[c];
        self.next[x] = h;
        self.prev[x] = NIL;
        if h != NIL {
            self.prev[h as usize] = x as u32;
        }
        self.head[c] = x as u32;
        self.at[x] = c as u32;
        if c >= 1 && c < self.lo {
            self.lo = c;
        }
    }

    #[inline]
    fn unlink(&mut self, x: usize) {
        let c = self.at[x];
        if c == NIL {
            return;
        }
        let (p, n) = (self.prev[x], self.next[x]);
        if p != NIL {
            self.next[p as usize] = n;
        } else {
            self.head[c as usize] = n;
        }
        if n != NIL {
            self.prev[n as usize] = p;
        }
        self.at[x] = NIL;
    }

    /// File `x` under count `c`, moving it if it was filed elsewhere.
    #[inline]
    fn set(&mut self, x: usize, c: usize) {
        if self.at[x] != c as u32 {
            self.unlink(x);
            self.link(x, c);
        }
    }

    #[inline]
    fn first(&self, c: usize) -> u32 {
        self.head.get(c).copied().unwrap_or(NIL)
    }
}

/// Kernel column entry.
#[derive(Debug, Clone, Copy, Default)]
struct KEnt {
    row: u32,
    val: f64,
}

/// Working storage, reused across in-place refactorizations. Every field is
/// re-initialised by [`suhl_factor`]; nothing is read across calls.
#[derive(Debug, Clone, Default)]
pub(super) struct SuhlWork {
    // Triangular stage, original indices.
    ccnt: Vec<u32>,
    rcnt: Vec<u32>,
    rptr: Vec<usize>,
    rfill: Vec<usize>,
    rcol: Vec<u32>,
    rval: Vec<f64>,
    alive_r: Vec<bool>,
    alive_c: Vec<bool>,
    stack: Vec<u32>,
    // Kernel, renumbered `0..nk`.
    k_row_orig: Vec<u32>,
    k_col_orig: Vec<u32>,
    k_of_row: Vec<u32>,
    cols: Pool<KEnt>,
    rows: Pool<u32>,
    col_lists: CountLists,
    row_lists: CountLists,
    cmax: Vec<f64>,
    cmax_ok: Vec<bool>,
    lscat: Vec<f64>,
    lmark: Vec<bool>,
    /// `seen[r] == stamp`: row `r` met in the column being updated.
    seen: Vec<u32>,
    lvec: Vec<(u32, f64)>,
    uvec: Vec<(u32, f64)>,
    /// Dense tail: the live block, column-major, and its kernel rows and
    /// columns.
    dense: Vec<f64>,
    drow: Vec<u32>,
    dcol: Vec<u32>,
    /// Spare output buffers, handed back by the caller once the factor is
    /// assembled (the outgoing factor's, on an in-place refactor), so a
    /// refactor writes into memory it already owns.
    pub(super) u_ptr: Vec<usize>,
    pub(super) u_ent: Vec<(usize, f64)>,
    pub(super) perm: Vec<usize>,
    pub(super) qcol: Vec<usize>,
    pub(super) l_col_ptr: Vec<usize>,
    pub(super) l_row_idx: Vec<usize>,
    pub(super) l_val: Vec<f64>,
    /// `UStats::above_cnt` buffer of the caller.
    pub(super) above_cnt: Vec<usize>,
}

#[inline]
fn refill<T: Clone>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

/// Live max `|a_kj|` of kernel column `j`, cached until the column changes.
#[inline]
fn colmax(cols: &Pool<KEnt>, cmax: &mut [f64], cmax_ok: &mut [bool], j: usize) -> f64 {
    if !cmax_ok[j] {
        cmax[j] = cols
            .get(j)
            .iter()
            .fold(0.0_f64, |acc, e| acc.max(e.val.abs()));
        cmax_ok[j] = true;
    }
    cmax[j]
}

/// Factor `a` (square, CSC) with threshold `u_thresh`; see the module docs.
#[allow(clippy::too_many_arguments)]
pub(super) fn suhl_factor(
    a: &SparseColMatrix,
    u_thresh: f64,
    max_search: usize,
    zero_pivot_tol: f64,
    on_singular: LuSingularAction,
    l_nnz_hint: usize,
    work: &mut SuhlWork,
) -> Result<MarkowitzFactor, FeralError> {
    let m = a.m;
    if m >= NIL as usize {
        return Err(FeralError::InvalidInput(format!(
            "threshold-Markowitz LU supports dimension below {NIL}, got {m}"
        )));
    }
    let SuhlWork {
        ccnt,
        rcnt,
        rptr,
        rfill,
        rcol,
        rval,
        alive_r,
        alive_c,
        stack,
        k_row_orig,
        k_col_orig,
        k_of_row,
        cols,
        rows,
        col_lists,
        row_lists,
        cmax,
        cmax_ok,
        lscat,
        lmark,
        seen,
        lvec,
        uvec,
        dense,
        drow,
        dcol,
        u_ptr,
        u_ent,
        perm: spare_perm,
        qcol: spare_qcol,
        l_col_ptr: spare_l_col_ptr,
        l_row_idx: spare_l_row_idx,
        l_val: spare_l_val,
        above_cnt: _,
    } = work;

    let mut a_max = 0.0_f64;
    for &v in a.values.iter() {
        a_max = a_max.max(v.abs());
    }
    let ztol = zero_pivot_tol * a_max;

    // ---- counts and the row-wise copy (explicit zeros dropped) -----------
    refill(ccnt, m, 0);
    refill(rcnt, m, 0);
    for (j, cj) in ccnt.iter_mut().enumerate() {
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.values[idx] != 0.0 {
                *cj += 1;
                rcnt[a.row_idx[idx]] += 1;
            }
        }
    }
    rptr.clear();
    rptr.push(0);
    for i in 0..m {
        let last = rptr[i];
        rptr.push(last + rcnt[i] as usize);
    }
    let nnz = rptr[m];
    rfill.clear();
    rfill.extend_from_slice(&rptr[..m]);
    // Every slot is written by the scatter below, so a reused buffer is
    // resized, not cleared: zeroing it first is about 0.6 MB of memory
    // traffic per factor at m = 17 470 (issue #232).
    rcol.resize(nnz, 0);
    rval.resize(nnz, 0.0);
    for j in 0..m {
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            let v = a.values[idx];
            if v != 0.0 {
                let i = a.row_idx[idx];
                let at = rfill[i];
                rcol[at] = j as u32;
                rval[at] = v;
                rfill[i] = at + 1;
            }
        }
    }
    refill(alive_r, m, true);
    refill(alive_c, m, true);

    fn spare<T>(v: &mut Vec<T>, cap: usize) -> Vec<T> {
        let mut v = std::mem::take(v);
        v.clear();
        v.reserve(cap);
        v
    }
    let mut perm = spare(spare_perm, m);
    let mut qcol = spare(spare_qcol, m);
    let mut l_col_ptr = spare(spare_l_col_ptr, m + 1);
    let mut l_row_idx = spare(spare_l_row_idx, l_nnz_hint);
    let mut l_val = spare(spare_l_val, l_nnz_hint);
    l_col_ptr.push(0);
    // U rows in pivot order, back to back: row `k` is
    // `u_ent[u_ptr[k]..u_ptr[k + 1]]` (original columns, pivot first).
    let mut u_ptr = std::mem::take(u_ptr);
    let mut u_ent = std::mem::take(u_ent);
    u_ptr.clear();
    u_ent.clear();
    u_ptr.reserve(m + 1);
    u_ent.reserve(a.values.len());
    u_ptr.push(0);

    // ---- stage 1a: column singletons --------------------------------------
    stack.clear();
    stack.extend((0..m as u32).rev().filter(|&j| ccnt[j as usize] == 1));
    while let Some(j) = stack.pop() {
        let j = j as usize;
        if !alive_c[j] || ccnt[j] != 1 {
            continue;
        }
        let mut hit = None;
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            let (i, v) = (a.row_idx[idx], a.values[idx]);
            if v != 0.0 && alive_r[i] {
                hit = Some((i, v));
                break;
            }
        }
        let Some((i, v)) = hit else { continue };
        if v.abs() <= ztol {
            continue; // numerically empty: the kernel reports it
        }
        alive_r[i] = false;
        alive_c[j] = false;
        perm.push(i);
        qcol.push(j);
        l_col_ptr.push(l_row_idx.len());
        u_ent.push((j, v));
        for t in rptr[i]..rptr[i + 1] {
            let k = rcol[t] as usize;
            if alive_c[k] {
                u_ent.push((k, rval[t]));
                ccnt[k] -= 1;
                if ccnt[k] == 1 {
                    stack.push(k as u32);
                }
            }
        }
        u_ptr.push(u_ent.len());
    }

    // ---- stage 1b: row singletons -----------------------------------------
    // Removing a column-singleton pivot's column touched no live row, so the
    // live rows' counts are still exact.
    stack.clear();
    stack.extend(
        (0..m as u32)
            .rev()
            .filter(|&i| alive_r[i as usize] && rcnt[i as usize] == 1),
    );
    while let Some(i) = stack.pop() {
        let i = i as usize;
        if !alive_r[i] || rcnt[i] != 1 {
            continue;
        }
        let mut hit = None;
        for t in rptr[i]..rptr[i + 1] {
            let j = rcol[t] as usize;
            if alive_c[j] {
                hit = Some((j, rval[t]));
                break;
            }
        }
        let Some((j, v)) = hit else { continue };
        let mut cm = 0.0_f64;
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            if alive_r[a.row_idx[idx]] {
                cm = cm.max(a.values[idx].abs());
            }
        }
        if v.abs() <= ztol || v.abs() < u_thresh * cm {
            continue; // fails the threshold: left for the kernel
        }
        alive_r[i] = false;
        alive_c[j] = false;
        perm.push(i);
        qcol.push(j);
        let inv = 1.0 / v;
        for idx in a.col_ptr[j]..a.col_ptr[j + 1] {
            let (r, w) = (a.row_idx[idx], a.values[idx]);
            if w != 0.0 && alive_r[r] {
                l_row_idx.push(r);
                l_val.push(w * inv);
                rcnt[r] -= 1;
                if rcnt[r] == 1 {
                    stack.push(r as u32);
                }
            }
        }
        l_col_ptr.push(l_row_idx.len());
        u_ent.push((j, v));
        u_ptr.push(u_ent.len());
    }

    // ---- stage 2: the kernel ----------------------------------------------
    k_row_orig.clear();
    k_col_orig.clear();
    refill(k_of_row, m, NIL);
    for i in 0..m {
        if alive_r[i] {
            k_of_row[i] = k_row_orig.len() as u32;
            k_row_orig.push(i as u32);
        }
    }
    k_col_orig.extend((0..m as u32).filter(|&j| alive_c[j as usize]));
    let nk = k_col_orig.len();
    if nk > 0 {
        kernel(
            a,
            u_thresh,
            max_search,
            ztol,
            on_singular,
            KernelBufs {
                k_row_orig,
                k_col_orig,
                k_of_row,
                cols,
                rows,
                col_lists,
                row_lists,
                cmax,
                cmax_ok,
                lscat,
                lmark,
                seen,
                lvec,
                uvec,
                dense,
                drow,
                dcol,
            },
            KernelOut {
                perm: &mut perm,
                qcol: &mut qcol,
                l_col_ptr: &mut l_col_ptr,
                l_row_idx: &mut l_row_idx,
                l_val: &mut l_val,
                u_ptr: &mut u_ptr,
                u_ent: &mut u_ent,
            },
        )?;
    }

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

struct KernelBufs<'a> {
    k_row_orig: &'a mut Vec<u32>,
    k_col_orig: &'a mut Vec<u32>,
    k_of_row: &'a mut Vec<u32>,
    cols: &'a mut Pool<KEnt>,
    rows: &'a mut Pool<u32>,
    col_lists: &'a mut CountLists,
    row_lists: &'a mut CountLists,
    cmax: &'a mut Vec<f64>,
    cmax_ok: &'a mut Vec<bool>,
    lscat: &'a mut Vec<f64>,
    lmark: &'a mut Vec<bool>,
    seen: &'a mut Vec<u32>,
    lvec: &'a mut Vec<(u32, f64)>,
    uvec: &'a mut Vec<(u32, f64)>,
    dense: &'a mut Vec<f64>,
    drow: &'a mut Vec<u32>,
    dcol: &'a mut Vec<u32>,
}

struct KernelOut<'a> {
    perm: &'a mut Vec<usize>,
    qcol: &'a mut Vec<usize>,
    l_col_ptr: &'a mut Vec<usize>,
    l_row_idx: &'a mut Vec<usize>,
    l_val: &'a mut Vec<f64>,
    u_ptr: &'a mut Vec<usize>,
    u_ent: &'a mut Vec<(usize, f64)>,
}

/// What the dense tail reads of the sparse kernel's state.
struct LiveBlock<'a> {
    k_row_orig: &'a [u32],
    k_col_orig: &'a [u32],
    cols: &'a Pool<KEnt>,
    alive_r: &'a [bool],
    alive_c: &'a [bool],
}

/// Finish the kernel densely: the `d` live rows and columns are gathered
/// into a column-major `d x d` block and eliminated right-looking with
/// partial pivoting by rows. The pivot is its column's maximum, so it
/// passes the threshold test for any `u <= 1`. Each step takes the
/// remaining column with the fewest live entries among those whose live
/// maximum exceeds `ztol` (fill: a sparse column first); when no column
/// qualifies, the
/// sparse kernel's singular rule applies unchanged (smallest original
/// column; `PerturbToEps` pivots it at the live row with the smallest
/// kernel index). Output is written exactly as the sparse kernel writes
/// it; exact zeros are not stored.
fn dense_tail(
    blk: LiveBlock<'_>,
    d: usize,
    ztol: f64,
    on_singular: LuSingularAction,
    bufs: (&mut Vec<f64>, &mut Vec<u32>, &mut Vec<u32>),
    out: KernelOut<'_>,
) -> Result<(), FeralError> {
    let (a, drow, dcol) = bufs;
    let nk = blk.k_col_orig.len();
    drow.clear();
    drow.extend((0..nk as u32).filter(|&i| blk.alive_r[i as usize]));
    dcol.clear();
    dcol.extend((0..nk as u32).filter(|&j| blk.alive_c[j as usize]));
    if drow.len() != d || dcol.len() != d {
        return Err(FeralError::InvalidInput(format!(
            "MarkowitzSuhl dense tail: {} live rows and {} live columns, expected {d}",
            drow.len(),
            dcol.len()
        )));
    }
    let mut rmap = vec![NIL; nk];
    for (t, &i) in drow.iter().enumerate() {
        rmap[i as usize] = t as u32;
    }
    a.clear();
    a.resize(d * d, 0.0);
    for (c, &j) in dcol.iter().enumerate() {
        let colv = &mut a[c * d..(c + 1) * d];
        for e in blk.cols.get(j as usize).iter() {
            let t = rmap[e.row as usize];
            if t != NIL {
                colv[t as usize] = e.val;
            }
        }
    }

    // Live count and maximum of each column over the rows not yet pivoted,
    // refreshed in the same pass as each column's update.
    let mut ccnt: Vec<u32> = Vec::with_capacity(d);
    let mut cmx: Vec<f64> = Vec::with_capacity(d);
    for c in 0..d {
        let col = &a[c * d..(c + 1) * d];
        ccnt.push(col.iter().filter(|&&v| v != 0.0).count() as u32);
        cmx.push(col.iter().fold(0.0_f64, |m, &v| m.max(v.abs())));
    }

    for k in 0..d {
        // ---- column: the sparsest remaining one with a usable maximum ----
        let mut chosen: Option<usize> = None;
        for c in k..d {
            if cmx[c] > ztol && chosen.is_none_or(|b| ccnt[c] < ccnt[b]) {
                chosen = Some(c);
            }
        }
        let (c, p) = match chosen {
            Some(c) => {
                // The first row holding the column maximum (partial pivoting).
                let col = &a[c * d..(c + 1) * d];
                let mut p = k;
                let mut best = 0.0_f64;
                for (i, &v) in col.iter().enumerate().skip(k) {
                    if v.abs() > best {
                        best = v.abs();
                        p = i;
                    }
                }
                (c, p)
            }
            None => {
                // Every remaining column is at or below `ztol`.
                let col = (k..d)
                    .min_by_key(|&c| blk.k_col_orig[dcol[c] as usize])
                    .unwrap_or(k);
                match on_singular {
                    LuSingularAction::Fail => {
                        return Err(FeralError::SingularBasis {
                            column: blk.k_col_orig[dcol[col] as usize] as usize,
                        });
                    }
                    LuSingularAction::PerturbToEps { abs_floor } => {
                        let row = (k..d).min_by_key(|&i| drow[i]).unwrap_or(k);
                        let mag = abs_floor.max(f64::MIN_POSITIVE);
                        let x = &mut a[col * d + row];
                        *x = if *x < 0.0 { -mag } else { mag };
                        (col, row)
                    }
                }
            }
        };
        if c != k {
            for i in 0..d {
                a.swap(k * d + i, c * d + i);
            }
            dcol.swap(k, c);
            ccnt.swap(k, c);
            cmx.swap(k, c);
        }
        if p != k {
            for j in 0..d {
                a.swap(j * d + k, j * d + p);
            }
            drow.swap(k, p);
        }

        // ---- write row k of U and column k of L --------------------------
        let pv = a[k * d + k];
        out.perm.push(blk.k_row_orig[drow[k] as usize] as usize);
        out.qcol.push(blk.k_col_orig[dcol[k] as usize] as usize);
        let inv = 1.0 / pv;
        for i in k + 1..d {
            let l = a[k * d + i] * inv;
            a[k * d + i] = l;
            if l != 0.0 {
                out.l_row_idx
                    .push(blk.k_row_orig[drow[i] as usize] as usize);
                out.l_val.push(l);
            }
        }
        out.l_col_ptr.push(out.l_row_idx.len());
        out.u_ent
            .push((blk.k_col_orig[dcol[k] as usize] as usize, pv));
        for j in k + 1..d {
            let v = a[j * d + k];
            if v != 0.0 {
                out.u_ent
                    .push((blk.k_col_orig[dcol[j] as usize] as usize, v));
            }
        }
        out.u_ptr.push(out.u_ent.len());

        // ---- rank-1 update of the trailing block -------------------------
        let (head, tail) = a.split_at_mut((k + 1) * d);
        let lcol = &head[k * d + k + 1..k * d + d];
        for j in 0..d - k - 1 {
            let col = &mut tail[j * d..(j + 1) * d];
            let ukj = col[k];
            if ukj == 0.0 {
                // Row `k` held no entry here: count and maximum over the
                // remaining rows are unchanged.
                continue;
            }
            let mut cnt = 0u32;
            let mut mx = 0.0_f64;
            for (x, &l) in col[k + 1..].iter_mut().zip(lcol.iter()) {
                *x -= l * ukj;
                cnt += (*x != 0.0) as u32;
                mx = mx.max(x.abs());
            }
            ccnt[k + 1 + j] = cnt;
            cmx[k + 1 + j] = mx;
        }
    }
    Ok(())
}

/// Remove `x` from list `j` of a pattern pool (it must be there at most once).
#[inline]
fn remove_from(rows: &mut Pool<u32>, j: usize, x: u32) {
    if let Some(k) = rows.get(j).iter().position(|&y| y == x) {
        rows.swap_remove(j, k);
    }
}

#[allow(clippy::too_many_arguments)]
fn kernel(
    a: &SparseColMatrix,
    u_thresh: f64,
    max_search: usize,
    ztol: f64,
    on_singular: LuSingularAction,
    b: KernelBufs<'_>,
    out: KernelOut<'_>,
) -> Result<(), FeralError> {
    let KernelBufs {
        k_row_orig,
        k_col_orig,
        k_of_row,
        cols,
        rows,
        col_lists,
        row_lists,
        cmax,
        cmax_ok,
        lscat,
        lmark,
        seen,
        lvec,
        uvec,
        dense,
        drow,
        dcol,
    } = b;
    let nk = k_col_orig.len();

    // ---- load the active matrix -------------------------------------------
    // Column lengths first (live rows only), then rows from the columns.
    let live_len = |j: usize| -> usize {
        let oj = k_col_orig[j] as usize;
        (a.col_ptr[oj]..a.col_ptr[oj + 1])
            .filter(|&idx| a.values[idx] != 0.0 && k_of_row[a.row_idx[idx]] != NIL)
            .count()
    };
    let col_len: Vec<usize> = (0..nk).map(live_len).collect();
    cols.reset(nk, |j| col_len[j] + 4);
    let mut row_len = vec![0usize; nk];
    for (j, &oj) in k_col_orig.iter().enumerate() {
        let oj = oj as usize;
        for idx in a.col_ptr[oj]..a.col_ptr[oj + 1] {
            let v = a.values[idx];
            let r = k_of_row[a.row_idx[idx]];
            if v != 0.0 && r != NIL {
                cols.push(j, KEnt { row: r, val: v });
                row_len[r as usize] += 1;
            }
        }
    }
    rows.reset(nk, |i| row_len[i] + 4);
    for j in 0..nk {
        for t in 0..cols.len(j) {
            let r = cols.get(j)[t].row as usize;
            rows.push(r, j as u32);
        }
    }
    col_lists.reset(nk);
    row_lists.reset(nk);
    for j in (0..nk).rev() {
        col_lists.link(j, cols.len(j));
    }
    for i in (0..nk).rev() {
        row_lists.link(i, rows.len(i));
    }
    refill(cmax, nk, 0.0);
    refill(cmax_ok, nk, false);
    refill(lscat, nk, 0.0);
    refill(lmark, nk, false);
    refill(seen, nk, 0);
    let mut stamp = 0u32;
    let mut alive_c = vec![true; nk];
    let mut alive_r = vec![true; nk];

    // Live entries of the active block, kept current through the
    // elimination so the dense switch costs nothing to test.
    let mut live: usize = (0..nk).map(|j| cols.len(j)).sum();
    for step in 0..nk {
        let d = nk - step;
        if (DENSE_MIN..=DENSE_MAX).contains(&d) && live as f64 >= DENSE_FRAC * (d * d) as f64 {
            let block = LiveBlock {
                k_row_orig,
                k_col_orig,
                cols,
                alive_r: &alive_r,
                alive_c: &alive_c,
            };
            return dense_tail(block, d, ztol, on_singular, (dense, drow, dcol), out);
        }
        // ---- search ---------------------------------------------------------
        // best = (cost, |v|, row, col)
        let mut best: Option<(u64, f64, usize, usize)> = None;
        let mut searched = 0usize;
        // Lowest count with a live row or column: links lower it, and
        // emptied levels are skipped here, once.
        let top = col_lists.head.len().max(row_lists.head.len());
        let mut lo = col_lists.lo.min(row_lists.lo).max(1);
        while lo < top && col_lists.first(lo) == NIL && row_lists.first(lo) == NIL {
            lo += 1;
        }
        col_lists.lo = lo;
        row_lists.lo = lo;
        'levels: for c in lo..top {
            let floor = ((c - 1) * (c - 1)) as u64;
            let mut j = col_lists.first(c);
            while j != NIL {
                let jj = j as usize;
                let cm = colmax(cols, cmax, cmax_ok, jj);
                if cm > ztol {
                    let bar = u_thresh * cm;
                    for e in cols.get(jj).iter() {
                        let av = e.val.abs();
                        if av < bar {
                            continue;
                        }
                        let cost = (rows.len(e.row as usize) as u64 - 1) * (c as u64 - 1);
                        let better = match best {
                            None => true,
                            Some((bc, bv, _, _)) => cost < bc || (cost == bc && av > bv),
                        };
                        if better {
                            best = Some((cost, av, e.row as usize, jj));
                        }
                    }
                }
                searched += 1;
                if let Some((bc, _, _, _)) = best {
                    if bc <= floor || searched >= max_search {
                        break 'levels;
                    }
                }
                j = col_lists.next[jj];
            }
            let mut i = row_lists.first(c);
            while i != NIL {
                let ii = i as usize;
                for &jc in rows.get(ii).iter() {
                    let jj = jc as usize;
                    let cm = colmax(cols, cmax, cmax_ok, jj);
                    if cm <= ztol {
                        continue;
                    }
                    let Some(e) = cols.get(jj).iter().find(|e| e.row == i) else {
                        continue;
                    };
                    let av = e.val.abs();
                    if av < u_thresh * cm {
                        continue;
                    }
                    let cost = (c as u64 - 1) * (cols.len(jj) as u64 - 1);
                    let better = match best {
                        None => true,
                        Some((bc, bv, _, _)) => cost < bc || (cost == bc && av > bv),
                    };
                    if better {
                        best = Some((cost, av, ii, jj));
                    }
                }
                searched += 1;
                if let Some((bc, _, _, _)) = best {
                    if bc <= floor || searched >= max_search {
                        break 'levels;
                    }
                }
                i = row_lists.next[ii];
            }
            // Everything at the next level costs at least c^2.
            if let Some((bc, _, _, _)) = best {
                if bc <= (c * c) as u64 {
                    break;
                }
            }
        }

        let (pi, pj) = match best {
            Some((_, _, i, j)) => (i, j),
            None => {
                // No acceptable pivot anywhere: every live column is empty or
                // below `ztol`. Report the smallest such original column.
                let mut col: Option<usize> = None;
                for j in 0..nk {
                    if alive_c[j] && colmax(cols, cmax, cmax_ok, j) <= ztol {
                        let oj = k_col_orig[j] as usize;
                        if col.is_none_or(|c: usize| oj < k_col_orig[c] as usize) {
                            col = Some(j);
                        }
                    }
                }
                let col = match col.or_else(|| (0..nk).find(|&j| alive_c[j])) {
                    Some(c) => c,
                    None => return Err(FeralError::SingularBasis { column: 0 }),
                };
                match on_singular {
                    LuSingularAction::Fail => {
                        return Err(FeralError::SingularBasis {
                            column: k_col_orig[col] as usize,
                        });
                    }
                    LuSingularAction::PerturbToEps { abs_floor } => {
                        let row = match (0..nk).find(|&i| alive_r[i]) {
                            Some(r) => r,
                            None => {
                                return Err(FeralError::SingularBasis {
                                    column: k_col_orig[col] as usize,
                                })
                            }
                        };
                        let mag = abs_floor.max(f64::MIN_POSITIVE);
                        match cols.get_mut(col).iter_mut().find(|e| e.row as usize == row) {
                            Some(e) => e.val = if e.val < 0.0 { -mag } else { mag },
                            None => {
                                cols.push(
                                    col,
                                    KEnt {
                                        row: row as u32,
                                        val: mag,
                                    },
                                );
                                rows.push(row, col as u32);
                                live += 1;
                                col_lists.set(col, cols.len(col));
                                row_lists.set(row, rows.len(row));
                            }
                        }
                        cmax_ok[col] = false;
                        (row, col)
                    }
                }
            }
        };

        // ---- eliminate (pi, pj) -------------------------------------------
        let pv = cols
            .get(pj)
            .iter()
            .find(|e| e.row as usize == pi)
            .map(|e| e.val)
            .ok_or(FeralError::SingularBasis {
                column: k_col_orig[pj] as usize,
            })?;
        let inv = 1.0 / pv;
        lvec.clear();
        for e in cols.get(pj).iter() {
            if e.row as usize != pi {
                lvec.push((e.row, e.val * inv));
            }
        }
        uvec.clear();
        for t in 0..rows.len(pi) {
            let jc = rows.get(pi)[t] as usize;
            if jc == pj {
                continue;
            }
            if let Some(k) = cols.get(jc).iter().position(|e| e.row as usize == pi) {
                uvec.push((jc as u32, cols.get(jc)[k].val));
                cols.swap_remove(jc, k);
                cmax_ok[jc] = false;
            }
        }
        live -= cols.len(pj) + uvec.len();
        for &(r, _) in lvec.iter() {
            remove_from(rows, r as usize, pj as u32);
        }
        alive_r[pi] = false;
        alive_c[pj] = false;
        col_lists.unlink(pj);
        row_lists.unlink(pi);
        cols.clear(pj);
        rows.clear(pi);

        out.perm.push(k_row_orig[pi] as usize);
        out.qcol.push(k_col_orig[pj] as usize);
        for &(r, l) in lvec.iter() {
            out.l_row_idx.push(k_row_orig[r as usize] as usize);
            out.l_val.push(l);
        }
        out.l_col_ptr.push(out.l_row_idx.len());
        out.u_ent.push((k_col_orig[pj] as usize, pv));
        for &(jc, v) in uvec.iter() {
            out.u_ent.push((k_col_orig[jc as usize] as usize, v));
        }
        out.u_ptr.push(out.u_ent.len());

        // ---- rank-1 update, column by column -------------------------------
        if !lvec.is_empty() {
            for &(r, l) in lvec.iter() {
                lscat[r as usize] = l;
                lmark[r as usize] = true;
            }
            for &(jc, uval) in uvec.iter() {
                let jc = jc as usize;
                if uval == 0.0 {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seen.fill(0);
                    stamp = 1;
                }
                // The column walked as one slice of the pool; a cancelled
                // entry is replaced by the last one (`swap_remove`).
                let s0 = cols.start[jc];
                let mut len = cols.len[jc] as usize;
                let mut k = 0;
                while k < len {
                    let e = cols.data[s0 + k];
                    let r = e.row as usize;
                    if lmark[r] {
                        seen[r] = stamp;
                        let nv = e.val - uval * lscat[r];
                        if nv == 0.0 {
                            len -= 1;
                            live -= 1;
                            cols.data[s0 + k] = cols.data[s0 + len];
                            remove_from(rows, r, jc as u32);
                            continue;
                        }
                        cols.data[s0 + k].val = nv;
                    }
                    k += 1;
                }
                cols.len[jc] = len as u32;
                for &(r, l) in lvec.iter() {
                    if seen[r as usize] == stamp {
                        continue;
                    }
                    let nv = -uval * l;
                    if nv != 0.0 {
                        cols.push(jc, KEnt { row: r, val: nv });
                        rows.push(r as usize, jc as u32);
                        live += 1;
                    }
                }
                cmax_ok[jc] = false;
            }
            for &(r, _) in lvec.iter() {
                lmark[r as usize] = false;
                row_lists.set(r as usize, rows.len(r as usize));
            }
        }
        for &(jc, _) in uvec.iter() {
            col_lists.set(jc as usize, cols.len(jc as usize));
        }
    }
    Ok(())
}
