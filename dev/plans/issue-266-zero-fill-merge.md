# Plan: zero-fill merge rule (issue #266)

Research: `dev/research/issue-266-zero-fill-merge.md`.

1. `SupernodeParams::merge_zero_fill: bool`, default `true`. `false` gives the
   0.27.0 rule bit for bit.
2. Tests first: hand-built trees (merge, no merge when one row is missing, root
   cap refuses); on the parity corpus with `nemin = 1`, the merged trapezoids
   hold exactly the column-count total.
3. Rule in `find_supernodes`, mirrored in `predict_merges`.
4. The tests pinned to digests of earlier releases (`issue227_never_golden`,
   `early_assembly_parity`) set the switch to `false`; the digests stay.
5. Measure factor time, critical path, residual and inertia with the switch on
   and off on OPF-shaped KKTs and the parity corpus.

Accept if inertia agrees everywhere, no residual gets materially worse, and
large OPF-shaped KKTs get faster in both drivers with no parity regression
beyond noise.
