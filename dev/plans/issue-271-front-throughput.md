# Plan: front throughput on the condensed AC-OPF KKT (issue #271)

Research: `dev/research/issue-271-condensed-acopf-spd.md`.

Every step keeps `L`, `D`, the permutation and the inertia bit for bit.

1. Tests first (`tests/issue271_front_fast_paths.rs`): the blocked kernel
   against `factor_frontal`, the scalar reference, over every `(nrow, ncol)` up
   to a size that crosses all tile edges, for SPD, indefinite, weak-diagonal
   and zero-heavy fronts, both delay modes and several parameter sets.
   `factor_frontal` must not use the new kernels.
2. Packed tiles: full 8x4 tiles below the diagonal load and store whole
   vectors. Diagonal and edge tiles keep the guarded copy. Same for packing.
3. `schur_kernel::panel_run_1x1`: one dispatch that processes consecutive
   panel columns while every pivot is a plain 1x1 accept (apply the earlier
   pivots to the column, find its maximum, test, scale). It stops at the first
   column where any other branch applies and leaves it updated and unscaled,
   which is the state `lblt_panel_frontal` works on.
4. Fronts with fewer than 8 pivots start with the same kernel, flush, and fall
   back to the scalar loop at the stopping column.
5. Small trailing updates run on tiles that read `L` in place, not packed.
6. Extraction writes `L` once. Extend-add maps a child's rows once and adds
   columns directly when the map is increasing.
7. AVX-512 dispatch behind an opt-in cargo feature (MSRV stays 1.85).
8. Outside the front loop: tolerance norm and value permutation.

Accept a step if the digests of the 69 in-repo matrices (five option sets, cold
and warm) and of the AC-OPF matrices are unchanged and the refactor time drops
by more than the noise. Drop it otherwise and record it.

## Status

Done, with these differences from the list above:

- Steps 2, 3 and 5 became one new file, `src/dense/front_kernel.rs`
  (`panel_run`, `trailing_update`). `PackedTiles` is unchanged and still serves
  panels with a 2x2 or zero pivot.
- Added: a 1x1 pivot taken by the scalar step starts the next panel instead of
  paying its own rank-1 pass.
- Added: `sqd_mode` runs in blocks on the same kernels.
- Step 7 (AVX-512) was prototyped and dropped: 4%.
- Step 8: only the norm changed (a store-to-load dependency removed).
