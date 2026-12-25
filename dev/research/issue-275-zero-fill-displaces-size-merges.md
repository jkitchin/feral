# The zero-fill merge rule displaced size merges (issue #275)

## Symptom

POUNCE solved two fixtures less reliably with `merge_zero_fill` (#266) on.
150 starts with `mu_init = 0.1 (1 + i 1e-6)`, reproduced on x86_64 with POUNCE
42bbfd2 on FERAL c41d8b2:

| model | rule off | rule on (0.28.0) | rule on (fixed) |
|---|---|---|---|
| pooling_rt2stp, solved | 149 | 126 | 149 |
| pooling_rt2stp, mean iterations | 490 | 1686 | 571 |
| eigena2, solved / acceptable level only | 150 / 0 | 54 / 96 | 42 / 108 |
| discs, solved | 149 | 150 | 150 |

Of the 24 `pooling_rt2stp` runs that 0.28.0 does not solve, 23 hit the iteration
limit and one stops at the acceptable level (the issue counts 24 and 1). From the
default start (`mu_init = 0.1`) `eigena2` solves in 27 iterations with the fixed
rule and with the rule off, and stops at the acceptable level in 0.28.0.

The two models have different causes. The first is in FERAL and fixed; the
second is not caused by the rule.

## Cause 1: the rule prevented merges

`find_supernodes` tried all three rules in one pass. A zero-fill merge could
make a parent wider than `nemin` before the size rule had seen the parent's
other children, or the parent's own parent. Those merges were then refused, and
the small supernode was eliminated in a front of its own. `predict_merges` did
the same to the numbering: it could put the zero-fill child in the place next
to the parent that a size merge needed.

End of the first partition of pooling_rt2stp (`columns/rows`):

    rule off    ... 18/21  4/4            the root holds a 1-column leaf
    0.28.0      ... 1/2 ... 21/21         the leaf is left alone

On the same first KKT the smallest pivot falls from 4.0e-4 to 3.9e-7 and
max |L| grows from 2.5e3 to 1.1e6: alone in its front, the leaf's column has no
partner for a 2x2 pivot and passes the 1e-8 threshold with a small diagonal.
This is the loss that `merge_flop_budget` and small `nemin` showed before. The
#266 note claimed the opposite direction ("the pivot pool grows"); that holds
only if no merge is lost.

Other signs of the same defect, visible in the #266 data:

- Its merges add no flops, yet the table shows flop ratios of 0.931 to 0.999.
  The difference is the size merges that were lost. With the fix it is 1.000.
- The number of supernodes *rose* on CERI651A_0165, CERI651A_0166 (73 to 75)
  and CRESC100_0000 (230 to 231).
- In the 1500-leaf star of `tests/wide_tree_memory.rs` the last leaf was split
  into fronts of 1 and 2 columns and a 97-column root.

How the worse factor turns into an iteration limit was not followed step by
step. The failing runs take full steps damped by an inertia correction of about
1e3, and the objective falls by 0.1 per iteration until the limit.

## Fix

Two passes over the supernodes. The first applies the 0.27.0 rules and ends
with exactly the 0.27.0 partition. The second applies the zero-fill rule to the
groups that are left. `predict_merges` places a zero-fill child next to its
parent only if no size merge wants a place there. Nothing is lost by that:
after a size merge the parent has the sibling's columns, which the zero-fill
child does not reach, so the two could not merge without explicit zeros.

Hence every supernode with the rule on is a union of supernodes with it off.
`rule_only_coarsens_the_partition_on_the_parity_corpus` checks this for
`nemin` 1, 4, 8, 16, 32 and both strategies; the oracle is the 0.27.0 partition.
0.28.0 fails it.

## Cause 2: eigena2 depends on the ordering, not on the rule

- The model has no bounds, so `mu_init` does not enter its first 17 iterations:
  all 150 starts are identical up to there. They are not 150 samples.
- Independent starts (`x0` perturbed at random by 1e-6, 200 each): solved 108
  with the rule off, 109 with the 0.28.0 rule, 108 with the fixed rule.
- Random tie-breaking in the ordering, 100 orderings with 5 starts each: not
  solved 135 of 500 with the rule off (in 48 orderings) and 119 of 500 with the
  fixed rule (in 41). The shipped ordering with the rule off is a lucky one.

Near its solution the constraint Jacobian loses rank (POUNCE's
`dev-notes/issue-540-eigena2-inertia-noise.md`), about 50 pivots are at 1e-16,
and the negative count is rounding noise. POUNCE checks the pivot floor only
when the count is *wrong*. When the noise happens to give the expected 55, the
factor is accepted, the step has length 21, and the run stops at the
acceptable level. On the KKT of that iteration both settings return 55.

Experiment in POUNCE: also report `Singular` when the count matches but the
smallest pivot is under the floor. Not solved then: 0 of 500 random orderings
with either setting, and 0 of 150 of the issue's starts. As written it is no
fix: over the 159 fixtures, both Hessian legs, 3 statuses change and total
iterations rise from 27,768 to 40,076. That belongs in POUNCE.

For pooling_rt2stp, random orderings show no effect of the rule either: not
solved 5 of 1000 off against 1 of 1000 with 0.28.0, and 3 against 2 of 480 with
the fix.

## POUNCE fixtures

159 models, exact and L-BFGS, default options (318 lines), against rule off:

| | status changes | total iterations |
|---|---:|---:|
| rule off | | 27,034 |
| 0.28.0 | 1 (eigena2) | 30,478 |
| fixed | 0 | 27,768 |

With the fix iteration counts move on `convex_qp_qpilotno` (82 to 83, both
legs), `pooling_rt2stp` (379 to 381) and `discs` (177 to 907; its mean over 150
starts is 166 off and 171 on). Any change of rounding moves these.

## Is it still worth having?

`diag_zero_fill_merge`, rule on / rule off, x86_64, 4 vCPU (noisy VM):

| matrix | pairs | 0.28.0 serial | parallel | fixed serial | parallel |
|---|---:|---:|---:|---:|---:|
| lattice 160x160, all edges | 11 | 0.679 | 0.596 | 0.644 | 0.660 |
| lattice 200x200, 35% of vertical edges | 11 | 0.991 | 0.985 | 0.971 | 0.945 |
| case13659pegase | 25, twice | | | 0.991, 0.992 | 1.023, 1.007 |
| case_ACTIVSg25k | 9 | 0.997 | 1.022 | 0.996 | 0.981 |

The lattices are rebuilt from the #266 description; contribution entries fall
to 0.205 and 0.530 of rule off (0.198 and 0.522 in that note). Parity corpus: 5
of 61 partitions change, inertia agrees on all, serial ratio 0.96 to 1.007 over
601 pairs on the four checked. So the gain stays and nothing gets measurably
slower.
