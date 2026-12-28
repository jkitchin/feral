# Plan: `EarlyAssembly::Auto` (issue #278)

**Research note:** dev/research/issue-278-automatic-wide-parents.md

1. Tests first.
   - `symbolic`: the hand-built star at the boundary (12 leaves 120 < 128 entries, no
     plan; 13 leaves 130 >= 128, opens at child 1 like `WideParents`).
   - `tests/early_assembly_parity.rs`: `Auto` among the schemes, and pinned to the
     parent release's digests.
   - `tests/wide_tree_memory.rs`: `Auto` within the bookkeeping allowance of `Off` on the
     generated trees; a `Solver` that sets nothing peaks as low as `WideParents` on the
     star.
2. `symbolic::accumulate_from` takes the least `B / A`; `wide_parent_plan` passes it on.
3. `EarlyAssembly::Auto`, the default of the enum and of `NumericParams`. The enum is
   `#[non_exhaustive]`, so this is an addition.
4. Docs, CHANGELOG, decisions.
5. Time `Auto` against `Off` on every matrix in the repository and the synthetic ones.
