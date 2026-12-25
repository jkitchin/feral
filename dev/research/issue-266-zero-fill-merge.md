# Merge a child that adds no explicit zeros (issue #266)

> Corrected by `issue-275-zero-fill-displaces-size-merges.md`. As released in
> 0.28.0 the rule could prevent size merges, so "the pivot pool grows" below did
> not hold, and the flop ratios under 1 in the table are those lost merges.

## The gap

`find_supernodes` merges an adjacent child into its parent on one of two
conditions: `trivial_chain` (the parent has exactly one column and the
structures match) or `size_based` (both narrower than `nemin`). A child whose
contribution rows are exactly the rows of a *wider* parent is therefore kept
apart, although the merge costs nothing. Fundamental supernodes do not cover
the case either: a parent column with two or more children always starts a new
one.

Keeping them apart copies the child's whole contribution block out of one front
and adds it back into the next. The few pairs concerned are the large fronts
near the root.

## The criterion

For a child group C and its parent group P,

    struct(C) \ cols(C)  is a subset of  rows(P)

(Liu, "The role of elimination trees in sparse factorization"; already the
basis of the `snode_nrow` recurrence from issue #128 item E). So equality of
the sets is equality of their sizes:

    nrow(C) - ncol(C) == nrow(P)

`snode_nrow` is exact for merged groups, so the test is exact for them too, in
both iteration orders. With equality,

- lower-triangle entries: trap(C) + trap(P) = trap(C u P), no explicit zero;
- flops: the sum over k of (nrow-k)^2 splits at ncol(C), so `front_flops` adds
  up exactly and a `merge_flop_budget` of 0 still accepts the merge;
- `trivial_chain` is the special case ncol(P) = 1 for an unmerged child.

Storage is not quite free: the factor stores `nrow x ncol` rectangles, so the
merged front keeps `ncol(C) * ncol(P)` extra slots above the diagonal.

This is the first of the two CHOLMOD-style relaxations. The second (accept a
small share of explicit zeros) is not done here.

## What can go wrong

- **Tree parallelism.** C now waits for its former siblings. Measured below.
- **Wide root.** The root cap (`min(n/20, 2048)`, issue #55) still applies.
- **Numerics.** The pivot pool grows, the opposite direction from the
  `merge_flop_budget` accuracy loss. Pivots change, so factors are not
  bit-identical to 0.27.0.

`predict_merges` has to mirror the rule, or `Renumber` would not place the
child next to its parent.

## Results

`diag_zero_fill_merge`, x86_64, 4 cores, 2026-12-24; ratio is rule on / rule
off, medians of alternating pairs. The p/a matrices are AC-OPF KKTs built on
the MATPOWER grids of that size (polar form, branch-flow variables, slacks;
13659 buses gives n = 349,358 against 349,359 in the issue), with made-up
barrier terms. They are not POUNCE dumps. The `grid` rows are 2D lattices with
two states and two balance equations per node.

| matrix | n | CB entries | flops | critical path | serial | parallel |
|---|---:|---:|---:|---:|---:|---:|
| case2869pegase | 76,644 | 0.995 | 0.999 | 1.007 | 0.997 | 0.991 |
| case13659pegase | 349,358 | 0.978 | 0.997 | 0.993 | 0.999 | 1.003 |
| case_ACTIVSg25k (25 pairs) | 558,764 | 0.905 | 0.994 | 0.987 | 1.013 | 0.980 |
| case_ACTIVSg70k (14 pairs serial, 40 parallel) | 1,531,112 | 0.866 | 0.986 | 0.978 | 0.936 | 0.985 |
| grid 200x200, 35% of vertical edges | 240,000 | 0.522 | 0.931 | 0.919 | 0.944 | 0.896 |
| grid 160x160, all edges | 153,600 | 0.198 | 0.956 | 0.983 | 0.774 | 0.719 |

An A/A run on case_ACTIVSg25k (rule off in both arms, 25 pairs) gave medians
1.001 serial and 0.978 parallel and minima 1.026 in both. So:

- **The four real-topology grids show no measurable time change.** On 70k the
  parallel median was 1.052 over 4 pairs, 1.048 over 14 (minimum 0.984, 4 wins)
  and 0.985 over 40 (minimum 0.988, 23 wins); the serial 0.936 came with only
  8 wins in 14 and a minimum of 0.989. The plan's criterion "large
  OPF-shaped KKTs get faster" is not met on them.
- **Matrices with large separators get clearly faster** (8/9 to 9/9 pairs).
- The critical path did not grow by more than 0.7%, so the lost tree
  parallelism does not show.
- Inertia agrees on every matrix, and backward error stays below 5e-15 on
  these six.
- Parity corpus (61 matrices, 25 pairs): 4 partitions change, serial geomean
  0.980 on those and 1.001 on the unchanged ones. Inertia is the same on all;
  no backward error grew tenfold.
- Stored factor slots: +4.3% on the full grid, within 0.1% elsewhere.

The issue reports a larger share of zero-fill pairs on 30000_goc and
78484_epigrids (28-31% of contribution entries) than on these grids, so those
two could behave more like the lattices. Not tested here. Its flop share
column counts a front once per pair, so chains are counted twice (the same
formula gives 157% on the full lattice).

Kept on by default: it is free in fill and flops, not measurably slower on any matrix here, and
up to 28% faster where large fronts chain.
