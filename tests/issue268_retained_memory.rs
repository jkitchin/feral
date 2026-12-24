//! Issue #268: the analysis no longer stores small-leaf row lists, which
//! duplicated `static_rows`. The batched path must still see the same
//! rows and produce the same factors.
//!
//!
//! The analysis also no longer stores the permuted pattern, elimination
//! tree and column counts: `column_structure` rebuilds them, and fronts
//! with delayed pivots take their rows from `static_rows`.
//!
//! Oracles: `find_small_leaf_groups`, which derives the rows from the
//! pattern on its own, and the unbatched driver, bit for
//! bit; elimination of the pattern by definition (dense, small matrices);
//! and `use_static_row_indices = false`, which scans the pattern.

#[path = "common227/mod.rs"]
mod common227;

use common227::{factor_digest, synthetic_kkt};
use feral::numeric::factorize::{
    factorize_multifrontal_supernodal, factorize_multifrontal_supernodal_parallel, SmallLeafBatch,
};
use feral::symbolic::{
    find_small_leaf_groups, symbolic_factorize, SmallLeafParams, SupernodeParams,
};
use feral::{read_mtx, CscMatrix, NumericParams};
use std::path::Path;

fn matrices() -> Vec<(String, CscMatrix)> {
    let mut out = vec![("synthetic".to_string(), synthetic_kkt(0))];
    for d in std::fs::read_dir(Path::new("tests/data/parity")).expect("parity") {
        let d = d.expect("entry").path();
        if d.is_dir() {
            for f in std::fs::read_dir(d).expect("family") {
                let f = f.expect("entry").path();
                if f.extension().is_some_and(|x| x == "mtx") {
                    let a = read_mtx(&f).and_then(|m| m.to_csc()).expect("read");
                    out.push((f.display().to_string(), a));
                }
            }
        }
    }
    assert!(out.len() > 50);
    out
}

#[test]
fn small_leaf_rows_are_not_stored_twice_and_batching_is_bit_identical() {
    let mut leaves = 0;
    for (name, a) in matrices() {
        let sym = symbolic_factorize(&a, &SupernodeParams::default()).expect("symbolic");
        let (want, want_group) = find_small_leaf_groups(
            &sym.supernodes,
            &sym.column_structure(&a).expect("columns").permuted_pattern,
            &SmallLeafParams::default(),
        );
        assert_eq!(sym.snode_group, want_group, "{name}");
        assert_eq!(sym.small_leaf_groups.len(), want.len(), "{name}");
        for (g, w) in sym.small_leaf_groups.iter().zip(&want) {
            assert!(g.member_rows.is_empty(), "{name}: rows stored twice");
            assert_eq!(g.members, w.members, "{name}");
            assert_eq!(g.offsets, w.offsets, "{name}");
            assert_eq!(g.arena_size, w.arena_size, "{name}");
            for (&m, rows) in w.members.iter().zip(&w.member_rows) {
                assert_eq!(sym.static_rows(m), rows.as_slice(), "{name}: leaf {m}");
                leaves += 1;
            }
        }
        let run = |small_leaf| {
            let p = NumericParams {
                small_leaf,
                ..NumericParams::default()
            };
            factorize_multifrontal_supernodal(&a, &sym, &p).map(|(f, i)| factor_digest(&f, &i))
        };
        match (run(SmallLeafBatch::Off), run(SmallLeafBatch::On)) {
            (Ok(x), Ok(y)) => assert_eq!(x, y, "{name}: batched factor differs"),
            (x, y) => assert_eq!(x.is_err(), y.is_err(), "{name}"),
        }
    }
    assert!(leaves > 1000, "only {leaves} batched leaves");
}

/// `(parent, count)` per column of `L` by eliminating the permuted
/// pattern one column at a time: the definition of fill.
fn eliminate(a: &CscMatrix, perm_inv: &[usize]) -> (Vec<Option<usize>>, Vec<usize>) {
    let n = a.n;
    let mut l = vec![std::collections::BTreeSet::new(); n];
    for j in 0..n {
        for &i in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
            let (p, q) = (perm_inv[i], perm_inv[j]);
            if p != q {
                l[p.min(q)].insert(p.max(q));
            }
        }
    }
    let mut parent = vec![None; n];
    for j in 0..n {
        parent[j] = l[j].first().copied();
        if let Some(p) = parent[j] {
            let rest: Vec<usize> = l[j].iter().copied().filter(|&r| r > p).collect();
            l[p].extend(rest);
        }
    }
    (parent, l.iter().map(|c| c.len() + 1).collect())
}

#[test]
fn column_structure_matches_elimination_by_definition() {
    let mut checked = 0;
    for (name, a) in matrices() {
        if a.n > 600 {
            continue;
        }
        let sym = symbolic_factorize(&a, &SupernodeParams::default()).expect("symbolic");
        let c = sym.column_structure(&a).expect("columns");
        let (parent, counts) = eliminate(&a, &sym.perm_inv);
        assert_eq!(c.etree.parent, parent, "{name}");
        assert_eq!(c.col_counts, counts, "{name}");
        assert_eq!(sym.factor_nnz, counts.iter().sum::<usize>(), "{name}");
        assert_eq!(sym.pattern_nnz, c.permuted_pattern.row_idx.len(), "{name}");
        checked += 1;
    }
    assert!(checked > 40, "only {checked} matrices");
}

#[test]
fn column_structure_rejects_a_matrix_of_another_size() {
    let diag = |n: usize| {
        let ix: Vec<usize> = (0..n).collect();
        CscMatrix::from_triplets(n, &ix, &ix, &vec![1.0; n]).expect("diagonal")
    };
    let sym = symbolic_factorize(&diag(5), &SupernodeParams::default()).expect("symbolic");
    assert!(sym.column_structure(&diag(5)).is_ok());
    assert!(sym.column_structure(&diag(6)).is_err());
    let extra = CscMatrix::from_triplets(5, &[0, 1, 2, 3, 4, 4], &[0, 1, 2, 3, 4, 0], &[1.0; 6])
        .expect("one off-diagonal");
    assert!(sym.column_structure(&extra).is_err());
}

#[test]
fn solver_column_structure_follows_symbolic() {
    let a = synthetic_kkt(0);
    let mut s = feral::Solver::new();
    assert!(s.column_structure().is_none());
    s.factor(&a, None);
    let want = s.symbolic().expect("symbolic").column_structure(&a);
    let (got, want) = (
        s.column_structure().expect("columns"),
        want.expect("columns"),
    );
    assert_eq!(got.etree.parent, want.etree.parent);
    assert_eq!(got.col_counts, want.col_counts);
    s.invalidate_symbolic_cache();
    assert!(s.column_structure().is_none());
}

/// Fronts that receive delayed pivots: the static layout with the delayed
/// columns inserted equals the one scanned from the pattern, in both
/// drivers. A pivot threshold of 0.5 makes delays common.
#[test]
fn delayed_fronts_match_the_pattern_built_layout() {
    let (mut delaying, mut moved) = (0, 0);
    for (name, a) in matrices() {
        let sym = symbolic_factorize(&a, &SupernodeParams::default()).expect("symbolic");
        for parallel in [false, true] {
            let run = |use_static_row_indices| {
                let mut p = NumericParams {
                    use_static_row_indices,
                    ..NumericParams::default()
                };
                p.bk.pivot_threshold = 0.5;
                if parallel {
                    factorize_multifrontal_supernodal_parallel(&a, &sym, &p)
                } else {
                    factorize_multifrontal_supernodal(&a, &sym, &p)
                }
            };
            match (run(true), run(false)) {
                (Ok((f, i)), Ok((g, j))) => {
                    assert_eq!(factor_digest(&f, &i), factor_digest(&g, &j), "{name}");
                    for (x, y) in f.node_factors.iter().zip(&g.node_factors) {
                        assert_eq!(x.row_indices, y.row_indices, "{name}");
                        delaying += usize::from(x.nelim < x.ncol);
                        let ff = &x.frontal_factors;
                        for i in 0..x.nrow {
                            let local = ff.perm[i] as usize;
                            assert_eq!(ff.perm_inv[local] as usize, i, "{name}");
                            assert_eq!(x.pivot_row(i), x.row_indices[local] as usize, "{name}");
                        }
                        moved += (x.nelim..x.nrow)
                            .filter(|&i| ff.perm[i] as usize != i)
                            .count();
                    }
                }
                (x, y) => assert_eq!(x.is_err(), y.is_err(), "{name}"),
            }
        }
    }
    // Delayed columns are swapped behind the pivots, so `perm` is not the
    // identity there.
    assert!(moved > 0);
    assert!(delaying > 1000, "only {delaying} delaying fronts");
}
