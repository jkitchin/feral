# Plan: 12-byte U entries in SparseLu (issue #232)

## Why
piperout-d27 MarkowitzSuhl refactor is ~0.2 ms (5-10%) behind HiGHS
`HFactor::build`. The remaining phases are memory-bound (journal
2026-12-20-03 20:10): U remap 0.30 ms, U column index 0.24 ms, plus the
U writes in stage 1 and the kernel. A U entry is `(usize, f64)`, 16
bytes; the column index `u_above` holds `usize`, 8 bytes.

## Change
- `UEnt { c: u32, v: f64 }`, `#[repr(C, packed(4))]`: 12 bytes, align 4.
  Fields are only ever copied (a reference to the under-aligned `v` is a
  compile error, so no unaligned reference can exist; x86-64 and aarch64
  load unaligned f64 natively).
- `u_rows: RowStore<UEnt>`, factor outputs `u_ent: Vec<UEnt>`, FT update
  buffers `Vec<UEnt>`. `u_above: RowStore<u32>`.
- Column indices fit: every factor entry point rejects m > u32::MAX
  (Markowitz and MarkowitzSuhl already do; the GP path gets the same
  check).

## Alternatives
- Separate index and value arrays (SoA): also 12 bytes per entry and
  4-byte index-only reads, but every row access becomes a pair of slices
  and RowStore needs two buffers. Larger change; try only if the packed
  entry shows the traffic matters but leaves the gap.

## Gate
- Pivots and factors bit-identical: Markowitz and MarkowitzSuhl digests
  on piperout, QPLIB_1157, QPLIB_3852, bchoco06 unchanged; golden test.
- cargo test, clippy 1.100.
- Interleaved A/B vs the pre-change binary and HiGHS on piperout;
  ftran/btran bench. Keep only if the refactor is faster.

## Outcome (2026-12-20)
Rejected: bit-identical but ~1% on the refactor and nothing on solves;
the targeted phases did not move. See tried-and-rejected.md 2026-12-20
and journal 2026-12-20-03 21:20.
