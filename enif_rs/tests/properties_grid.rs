//! Executable mathematical specifications for k-hop lower-triangular CSR
//! sparsity construction matching `fit_precision_cholesky_approximate`.

use enif_rs::{build_grid_lower_csr, expand_graph_lower_csr, EnifError};
use proptest::prelude::*;

fn grid_1hop_adjacency_csr(nx: usize, ny: usize, nz: usize) -> (Vec<i64>, Vec<i32>) {
    let p = nx * ny * nz;
    let mut indptr = Vec::with_capacity(p + 1);
    let mut indices = Vec::new();
    indptr.push(0i64);
    for k in 0..p {
        let iz = (k / (nx * ny)) as isize;
        let rem = k % (nx * ny);
        let iy = (rem / nx) as isize;
        let ix = (rem % nx) as isize;
        let mut nbrs = Vec::new();
        for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
            let (x, y, z) = (ix + dx, iy + dy, iz + dz);
            if x >= 0 && x < nx as isize && y >= 0 && y < ny as isize && z >= 0 && z < nz as isize {
                nbrs.push(((z as usize) * (nx * ny) + (y as usize) * nx + (x as usize)) as i32);
            }
        }
        nbrs.sort_unstable();
        indices.extend(nbrs);
        indptr.push(indices.len() as i64);
    }
    (indptr, indices)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, failure_persistence: None, .. ProptestConfig::default() })]

    /// `build_grid_lower_csr` equals general `expand_graph_lower_csr` on the
    /// 6-neighbour Cartesian grid graph, is strictly lower-triangular with
    /// sorted ascending column indices, and includes every diagonal entry.
    #[test]
    fn prop_grid_and_general_khop_expansion_match(
        nx in 2usize..=6,
        ny in 2usize..=6,
        nz in 1usize..=3,
        hops in 0usize..=3,
    ) {
        let p = nx * ny * nz;
        let (g_ptr, g_idx) = build_grid_lower_csr(nx, ny, nz, hops).unwrap();
        let (adj_ptr, adj_idx) = grid_1hop_adjacency_csr(nx, ny, nz);
        let (e_ptr, e_idx) = expand_graph_lower_csr(p, &adj_ptr, &adj_idx, hops).unwrap();

        prop_assert_eq!(&g_ptr, &e_ptr);
        prop_assert_eq!(&g_idx, &e_idx);

        for k in 0..p {
            let row = &g_idx[g_ptr[k] as usize..g_ptr[k + 1] as usize];
            prop_assert!(!row.is_empty());
            prop_assert_eq!(*row.last().unwrap(), k as i32);
            for w in row.windows(2) {
                prop_assert!(w[0] < w[1]);
            }
        }
    }
}

#[test]
fn grid_rejects_zero_dimension() {
    assert!(matches!(
        build_grid_lower_csr(0, 4, 1, 2),
        Err(EnifError::InvalidParameter { name: "grid", .. })
    ));
}
