//! Issue #268: the analysis no longer stores small-leaf row lists, which
//! duplicated `static_rows`. The batched path must still see the same
//! rows and produce the same factors.
//!
//! Oracles: `find_small_leaf_groups`, which derives the rows from the
//! pattern on its own, and the unbatched driver, bit for bit.

#[path = "common227/mod.rs"]
mod common227;

use common227::{factor_digest, synthetic_kkt};
use feral::numeric::factorize::{factorize_multifrontal_supernodal, SmallLeafBatch};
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
            &sym.permuted_pattern,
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
