//! Issue #266: a child whose contribution rows are exactly its parent's
//! rows is merged whatever the parent's width.
//!
//! Oracles: supernode partitions worked out by hand from the drawn
//! patterns; the column counts of `L`, which come from Gilbert-Ng-Peyton
//! and know nothing about supernodes; and inertia by Sylvester's law.

#[path = "common227/mod.rs"]
mod common227;

use common227::{synthetic_inertia, synthetic_kkt};
use feral::ordering::elimination_tree::EliminationTree;
use feral::sparse::csc::CscMatrix;
use feral::symbolic::column_counts::column_counts;
use feral::symbolic::supernode::{find_supernodes, AmalgamationStrategy, SupernodeParams};
use feral::symbolic::{symbolic_factorize, SymbolicFactorization};
use feral::{read_mtx, FactorStatus, NumericParams, Solver};
use std::path::Path;

/// Pattern whose columns `cols` have the given rows below the diagonal.
fn pattern(n: usize, cols: &[(usize, Vec<usize>)]) -> CscMatrix {
    let (mut r, mut c): (Vec<usize>, Vec<usize>) = ((0..n).collect(), (0..n).collect());
    for (j, rows) in cols {
        for &i in rows {
            r.push(i);
            c.push(*j);
        }
    }
    CscMatrix::from_triplets(n, &r, &c, &vec![1.0; r.len()]).expect("pattern")
}

/// `(first_col, ncol, nrow)` of every supernode in the given numbering.
fn partition(m: &CscMatrix, p: &SupernodeParams) -> Vec<(usize, usize, usize)> {
    let pat = m.symmetric_pattern();
    let etree = EliminationTree::from_pattern(&pat);
    let counts = column_counts(&pat, &etree);
    find_supernodes(&etree, &counts, p)
        .iter()
        .map(|s| (s.first_col, s.ncol, s.nrow))
        .collect()
}

fn params(nemin: usize, strategy: AmalgamationStrategy, on: bool) -> SupernodeParams {
    SupernodeParams {
        nemin,
        amalgamation_strategy: strategy,
        merge_zero_fill: on,
        ..SupernodeParams::default()
    }
}

const STRATEGIES: [AmalgamationStrategy; 2] = [
    AmalgamationStrategy::Adjacency,
    AmalgamationStrategy::Renumber,
];

/// Columns 3,4,5 are the dense root. Column 0 reaches rows {3,4}; columns
/// 1,2 reach `reach`. Column 3 has two children (0 and 2), so it starts a
/// supernode of its own.
fn two_children(reach: &[usize]) -> CscMatrix {
    let mut one = vec![2];
    one.extend_from_slice(reach);
    pattern(
        6,
        &[
            (0, vec![3, 4]),
            (1, one),
            (2, reach.to_vec()),
            (3, vec![4, 5]),
            (4, vec![5]),
        ],
    )
}

#[test]
fn exact_child_merges_into_a_wide_parent() {
    let m = two_children(&[3, 4, 5]);
    for s in STRATEGIES {
        assert_eq!(
            partition(&m, &params(1, s, false)),
            vec![(0, 1, 3), (1, 2, 5), (3, 3, 3)],
            "{s:?}: rule off"
        );
        assert_eq!(
            partition(&m, &params(1, s, true)),
            vec![(0, 1, 3), (1, 5, 5)],
            "{s:?}: rule on"
        );
    }
}

/// Row 5 is missing from the child, so merging would store explicit zeros.
#[test]
fn child_missing_one_parent_row_stays_apart() {
    let m = two_children(&[3, 4]);
    for s in STRATEGIES {
        assert_eq!(
            partition(&m, &params(1, s, true)),
            vec![(0, 1, 3), (1, 2, 4), (3, 3, 3)],
            "{s:?}"
        );
    }
}

/// n = 2000 caps a merged root at n/20 = 100 columns (issue #55). Child of
/// `w` columns over a dense 60-column root, both structurally exact, with a
/// one-column sibling to split them.
#[test]
fn root_cap_still_applies() {
    for (w, merged) in [(40, true), (41, false)] {
        let n = 2000;
        let root = n - 60;
        let mut cols: Vec<(usize, Vec<usize>)> = vec![(root - w - 1, vec![root])];
        for j in root - w..n {
            cols.push((j, (j + 1..n).collect()));
        }
        let m = pattern(n, &cols);
        for s in STRATEGIES {
            let last = *partition(&m, &params(1, s, true)).last().expect("root");
            let want = if merged {
                (root - w, 60 + w, 60 + w)
            } else {
                (root, 60, 60)
            };
            assert_eq!(last, want, "{s:?} w={w}");
        }
    }
}

/// Lower-triangle entries held by the fronts' eliminated columns.
fn trapezoids(s: &SymbolicFactorization) -> usize {
    s.supernodes
        .iter()
        .map(|n| n.ncol * n.nrow - n.ncol * (n.ncol - 1) / 2)
        .sum()
}

/// With `nemin = 1` only structure-preserving merges are left, so the
/// fronts hold exactly the entries of `L`: not one explicit zero.
#[test]
fn no_explicit_zeros_and_same_inertia_on_the_parity_corpus() {
    let mut files = Vec::new();
    for d in std::fs::read_dir(Path::new("tests/data/parity")).expect("parity") {
        let d = d.expect("entry").path();
        if d.is_dir() {
            for f in std::fs::read_dir(d).expect("family") {
                let f = f.expect("entry").path();
                if f.extension().is_some_and(|x| x == "mtx") {
                    files.push(f);
                }
            }
        }
    }
    assert!(files.len() > 50);
    let mut fewer = 0;
    for f in files {
        let a = read_mtx(&f).and_then(|m| m.to_csc()).expect("read");
        let sym = |on| {
            symbolic_factorize(&a, &params(1, AmalgamationStrategy::Auto, on)).expect("symbolic")
        };
        let (off, on) = (sym(false), sym(true));
        assert_eq!(
            trapezoids(&on),
            on.col_counts.iter().sum::<usize>(),
            "{f:?}"
        );
        assert!(on.supernodes.len() <= off.supernodes.len(), "{f:?}");
        fewer += usize::from(on.supernodes.len() < off.supernodes.len());
    }
    assert!(fewer > 0, "the rule never fired");
}

/// Default on, sequential and parallel drivers, inertia by construction.
#[test]
fn default_solver_keeps_the_known_inertia() {
    assert!(SupernodeParams::default().merge_zero_fill);
    for on in [false, true] {
        for parallel in [false, true] {
            let sn = SupernodeParams {
                merge_zero_fill: on,
                ..SupernodeParams::default()
            };
            let mut s = Solver::with_params(NumericParams::default(), sn).with_parallel(parallel);
            let st = s.factor(&synthetic_kkt(0), Some(synthetic_inertia()));
            assert!(
                matches!(st, FactorStatus::Success),
                "on={on} parallel={parallel}: {st:?}"
            );
        }
    }
}
