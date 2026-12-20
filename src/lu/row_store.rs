//! Packed variable-length rows in one buffer.
//!
//! [`RowStore`] keeps `n` rows back to back in a single `data` vector, each
//! row a slot `start..start + cap` of which the first `len` entries are live.
//! It replaces `Vec<Vec<T>>` where the rows are read far more often than
//! they change: walking rows that sit next to each other in memory avoids a
//! cache miss per row (issue #232: on a basis with m = 17 470 the per-row
//! allocations cost about 18 ns a row on every pass).
//!
//! A row that outgrows its slot moves to the end of `data`, leaving its old
//! slot dead; [`RowStore::compact`] packs the live rows again. Entry order
//! inside a row is whatever the caller wrote: no operation here reorders a
//! row, so code that walks a row sees the same sequence it would in a `Vec`.

use std::ops::{Index, IndexMut};

/// `n` variable-length rows of `T` in one buffer. See the module docs.
#[derive(Debug, Clone, Default)]
pub(crate) struct RowStore<T> {
    start: Vec<usize>,
    len: Vec<u32>,
    cap: Vec<u32>,
    data: Vec<T>,
    /// Entries of `data` in no row's slot (left behind by relocations).
    dead: usize,
}

impl<T: Copy + Default> RowStore<T> {
    /// Number of rows.
    pub(crate) fn n_rows(&self) -> usize {
        self.start.len()
    }

    /// Total live entries over all rows.
    pub(crate) fn nnz(&self) -> usize {
        self.len.iter().map(|&l| l as usize).sum()
    }

    /// Rows in order, as slices.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[T]> + '_ {
        (0..self.n_rows()).map(move |i| &self[i])
    }

    /// Replace the whole store with the rows of a CSR pair: row `i` is
    /// `ent[ptr[i]..ptr[i + 1]]`. `ptr` must be non-decreasing with
    /// `ptr[0] == 0` and `ptr[n] == ent.len()`. Slots get no slack. `ent`'s
    /// buffer becomes the store's, and the store's old entry buffer is handed
    /// back (emptied) through `ent`, so a caller can keep recycling it.
    pub(crate) fn assign_csr(&mut self, ptr: &[usize], ent: &mut Vec<T>) {
        let n = ptr.len().saturating_sub(1);
        self.start.clear();
        self.len.clear();
        self.cap.clear();
        self.start.extend_from_slice(&ptr[..n]);
        for i in 0..n {
            let l = (ptr[i + 1] - ptr[i]) as u32;
            self.len.push(l);
            self.cap.push(l);
        }
        std::mem::swap(&mut self.data, ent);
        ent.clear();
        self.dead = 0;
    }

    /// Replace the whole store with copies of `rows`.
    #[cfg(test)]
    pub(crate) fn assign_rows<R: AsRef<[T]>>(&mut self, rows: &[R]) {
        self.start.clear();
        self.len.clear();
        self.cap.clear();
        self.data.clear();
        for r in rows.iter() {
            let r = r.as_ref();
            self.start.push(self.data.len());
            self.len.push(r.len() as u32);
            self.cap.push(r.len() as u32);
            self.data.extend_from_slice(r);
        }
        self.dead = 0;
    }

    /// Make `caps.len()` empty rows, row `i` with a slot of `caps[i]`
    /// entries laid out back to back, so filling each row up to its slot
    /// with [`Self::push`] writes `data` without moving anything.
    pub(crate) fn reset_with_caps(&mut self, caps: &[usize]) {
        self.start.clear();
        self.len.clear();
        self.cap.clear();
        let mut total = 0usize;
        for &c in caps.iter() {
            self.start.push(total);
            self.len.push(0);
            self.cap.push(c as u32);
            total += c;
        }
        // Every slot entry below `len` is written before it is read, so a
        // reused buffer is resized, not cleared.
        self.data.resize(total, T::default());
        self.dead = 0;
    }

    /// Empty row `i`, keeping its slot.
    pub(crate) fn clear_row(&mut self, i: usize) {
        self.len[i] = 0;
    }

    /// Give row `i` room for `need` entries, moving it to the end of `data`
    /// (with doubling slack) when its slot is too small.
    fn reserve_row(&mut self, i: usize, need: usize) {
        if need <= self.cap[i] as usize {
            return;
        }
        let l = self.len[i] as usize;
        let new_cap = need.max(2 * self.cap[i] as usize).max(4);
        let s = self.start[i];
        let ns = self.data.len();
        self.data.resize(ns + new_cap, T::default());
        self.data.copy_within(s..s + l, ns);
        self.dead += self.cap[i] as usize;
        self.start[i] = ns;
        self.cap[i] = new_cap as u32;
        if self.dead > 64 && self.dead > self.data.len() - self.dead {
            self.compact();
        }
    }

    /// Overwrite row `i` with `src`.
    pub(crate) fn set(&mut self, i: usize, src: &[T]) {
        self.reserve_row(i, src.len());
        let s = self.start[i];
        self.data[s..s + src.len()].copy_from_slice(src);
        self.len[i] = src.len() as u32;
    }

    /// Copy row `i` into `buf` (cleared first) and leave row `i` empty, its
    /// slot kept for the next [`Self::set`].
    pub(crate) fn take_into(&mut self, i: usize, buf: &mut Vec<T>) {
        buf.clear();
        buf.extend_from_slice(&self[i]);
        self.len[i] = 0;
    }

    /// Insert `x` at position `at` of row `i` (as `Vec::insert`).
    pub(crate) fn insert(&mut self, i: usize, at: usize, x: T) {
        let l = self.len[i] as usize;
        debug_assert!(at <= l, "RowStore::insert out of range");
        self.reserve_row(i, l + 1);
        let s = self.start[i];
        self.data.copy_within(s + at..s + l, s + at + 1);
        self.data[s + at] = x;
        self.len[i] += 1;
    }

    /// Append `x` to row `i`.
    #[inline]
    pub(crate) fn push(&mut self, i: usize, x: T) {
        let l = self.len[i];
        if l < self.cap[i] {
            self.data[self.start[i] + l as usize] = x;
            self.len[i] = l + 1;
        } else {
            self.insert(i, l as usize, x);
        }
    }

    /// Remove position `at` of row `i`, keeping the order of the rest (as
    /// `Vec::remove`).
    pub(crate) fn remove(&mut self, i: usize, at: usize) {
        let l = self.len[i] as usize;
        debug_assert!(at < l, "RowStore::remove out of range");
        let s = self.start[i];
        self.data.copy_within(s + at + 1..s + l, s + at);
        self.len[i] -= 1;
    }

    /// Pack the live rows back to back in row order, with no slack.
    pub(crate) fn compact(&mut self) {
        let mut out: Vec<T> = Vec::with_capacity(self.nnz());
        for i in 0..self.n_rows() {
            let s = self.start[i];
            let l = self.len[i] as usize;
            self.start[i] = out.len();
            self.cap[i] = l as u32;
            out.extend_from_slice(&self.data[s..s + l]);
        }
        self.data = out;
        self.dead = 0;
    }
}

impl<T> Index<usize> for RowStore<T> {
    type Output = [T];
    #[inline]
    fn index(&self, i: usize) -> &[T] {
        let s = self.start[i];
        &self.data[s..s + self.len[i] as usize]
    }
}

impl<T> IndexMut<usize> for RowStore<T> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut [T] {
        let s = self.start[i];
        let l = self.len[i] as usize;
        &mut self.data[s..s + l]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(s: &RowStore<u32>) -> Vec<Vec<u32>> {
        s.iter().map(|r| r.to_vec()).collect()
    }

    #[test]
    fn mirrors_vec_of_vec_under_random_edits() {
        // Reference: a plain Vec<Vec<u32>> receiving the same edits.
        let mut refv: Vec<Vec<u32>> = vec![vec![1, 2], vec![], vec![3], vec![4, 5, 6]];
        let mut s = RowStore::default();
        s.assign_rows(&refv);
        assert_eq!(rows(&s), refv);
        let mut state = 12345u64;
        let mut rnd = |k: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % k.max(1)
        };
        let mut buf = Vec::new();
        for step in 0..5000u32 {
            let i = rnd(refv.len());
            match rnd(5) {
                0 => {
                    let at = rnd(refv[i].len() + 1);
                    refv[i].insert(at, step);
                    s.insert(i, at, step);
                }
                1 if !refv[i].is_empty() => {
                    let at = rnd(refv[i].len());
                    refv[i].remove(at);
                    s.remove(i, at);
                }
                2 => {
                    let n = rnd(9);
                    let v: Vec<u32> = (0..n as u32).map(|k| k + step).collect();
                    s.set(i, &v);
                    refv[i] = v;
                }
                3 => {
                    s.take_into(i, &mut buf);
                    assert_eq!(buf, refv[i]);
                    refv[i].clear();
                }
                _ => {
                    refv[i].push(step);
                    s.push(i, step);
                }
            }
            assert_eq!(&s[i], refv[i].as_slice());
        }
        assert_eq!(rows(&s), refv);
        assert_eq!(s.nnz(), refv.iter().map(|r| r.len()).sum::<usize>());
        s.compact();
        assert_eq!(rows(&s), refv);
        assert_eq!(s.dead, 0);
    }

    #[test]
    fn dead_space_stays_bounded() {
        let mut s: RowStore<u32> = RowStore::default();
        s.assign_rows(&[vec![0u32; 3], vec![0; 3]]);
        for k in 0..10_000u32 {
            let i = (k % 2) as usize;
            s.push(i, k);
            if s[i].len() > 50 {
                s.set(i, &[k]);
            }
            // Dead space never exceeds the live slots (plus the 64-entry
            // floor below which compaction is not worth it), and each live
            // slot is at most double its row's peak length.
            let slots: usize = s.cap.iter().map(|&c| c as usize).sum();
            assert!(
                s.dead <= slots.max(64) + 64,
                "dead {} slots {slots}",
                s.dead
            );
            assert!(slots <= 2 * 2 * 51, "slots {slots}");
        }
    }

    #[test]
    fn reset_with_caps_then_fill() {
        let mut s: RowStore<u32> = RowStore::default();
        s.assign_rows(&[vec![9u32; 7]]);
        s.reset_with_caps(&[2, 0, 3]);
        s.push(2, 5);
        s.push(0, 1);
        s.push(2, 6);
        s.push(0, 2);
        assert_eq!(rows(&s), vec![vec![1, 2], vec![], vec![5, 6]]);
        assert_eq!(s.data.len(), 5);
        s.push(1, 4); // past its slot: relocates
        s.clear_row(0);
        assert_eq!(rows(&s), vec![vec![], vec![4], vec![5, 6]]);
    }

    #[test]
    fn assign_csr_then_edit() {
        let mut s: RowStore<u32> = RowStore::default();
        let mut ent = vec![1, 2, 3, 4, 5];
        s.assign_csr(&[0, 2, 2, 5], &mut ent);
        assert_eq!(rows(&s), vec![vec![1, 2], vec![], vec![3, 4, 5]]);
        assert!(ent.is_empty());
        s.push(1, 9);
        assert_eq!(rows(&s), vec![vec![1, 2], vec![9], vec![3, 4, 5]]);
        s[0][1] = 7;
        assert_eq!(&s[0], &[1, 7]);
    }
}
