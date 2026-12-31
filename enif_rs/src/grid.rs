//! Lower-triangular `k`-hop CSR sparsity builders matching
//! `iterative_ensemble_smoother.enif_precision_estimation.fit_precision_cholesky_approximate`.
//!
//! # Mathematical Governance
//!
//! In `iterative_ensemble_smoother` (`main`), approximate sparse Cholesky
//! precision estimation takes a conditional-independence graph `Graph_u`,
//! expands every node's neighbourhood to all nodes within `hops` graph steps
//! (`nx.power(Graph_u, k=hops)`), adds self-loops, and keeps the lower triangle
//! `j <= k` for each row `k` of the sparse reverse-Cholesky factor `C`
//! satisfying `C^T C = Lambda_x` (Lunde, 2026, Sec. 4.1).
//!
//! Two parallel CSR builders are provided:
//!
//! - [`build_grid_lower_csr`]: Direct `O(p)` Manhattan `k`-hop builder for
//!   2D and 3D Cartesian grids without materialising an intermediate graph.
//! - [`expand_graph_lower_csr`]: General parallel `k`-hop BFS expander for
//!   arbitrary undirected graphs supplied in CSR adjacency form.

use rayon::prelude::*;

use crate::csr::flatten_pattern_rows;
use crate::error::{validate_cs_structure, EnifError, EnifResult};

/// Builds the lower-triangular CSR sparsity pattern for a 2D or 3D Cartesian grid.
///
/// Cells are indexed with `x` fastest, then `y`, then `z`
/// (`k = z * (nx * ny) + y * nx + x`), giving total dimension `p = nx * ny * nz`.
/// Each row `k` contains sorted ascending column indices `j <= k` within
/// Manhattan distance `hops` of cell `k`, ending at the diagonal entry `k`.
///
/// Returns `(indptr, indices)` in CSR format, where `indptr` has length `p + 1`.
///
/// # Errors
///
/// Returns [`EnifError::InvalidParameter`] if any of `nx`, `ny`, or `nz` is zero,
/// if `nx * ny * nz` overflows `usize`, or if `p > i32::MAX as usize`.
///
/// # Examples
///
/// ```
/// use enif_rs::build_grid_lower_csr;
///
/// let (indptr, indices) = build_grid_lower_csr(2, 2, 1, 1).unwrap();
/// assert_eq!(indptr, vec![0, 1, 3, 5, 8]);
/// assert_eq!(indices, vec![0, 0, 1, 0, 2, 1, 2, 3]);
/// ```
pub fn build_grid_lower_csr(
    nx: usize,
    ny: usize,
    nz: usize,
    hops: usize,
) -> EnifResult<(Vec<i64>, Vec<i32>)> {
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(EnifError::InvalidParameter {
            name: "grid",
            reason: "grid dimensions (nx, ny, nz) must all be positive".to_string(),
        });
    }
    let p = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| EnifError::InvalidParameter {
            name: "grid",
            reason: "grid size overflows usize".to_string(),
        })?;
    if p > i32::MAX as usize {
        return Err(EnifError::InvalidParameter {
            name: "grid",
            reason: format!("grid size {p} exceeds i32 index capacity"),
        });
    }

    let h = hops as isize;
    let mut offsets: Vec<(isize, isize, isize)> = Vec::new();
    for dz in -h..=h {
        for dy in -h..=h {
            for dx in -h..=h {
                if dx.abs() + dy.abs() + dz.abs() > h {
                    continue;
                }
                let delta = dz * (nx * ny) as isize + dy * nx as isize + dx;
                if delta <= 0 {
                    offsets.push((dx, dy, dz));
                }
            }
        }
    }
    offsets.sort_unstable_by_key(|&(dx, dy, dz)| dz * (nx * ny) as isize + dy * nx as isize + dx);

    let rows: Vec<Vec<i32>> = (0..p)
        .into_par_iter()
        .map(|k| {
            let iz = (k / (nx * ny)) as isize;
            let rem = k % (nx * ny);
            let iy = (rem / nx) as isize;
            let ix = (rem % nx) as isize;
            let mut r = Vec::with_capacity(offsets.len());
            for &(dx, dy, dz) in &offsets {
                let (x, y, z) = (ix + dx, iy + dy, iz + dz);
                if x >= 0
                    && x < nx as isize
                    && y >= 0
                    && y < ny as isize
                    && z >= 0
                    && z < nz as isize
                {
                    let j = (z as usize) * (nx * ny) + (y as usize) * nx + (x as usize);
                    r.push(j as i32);
                }
            }
            r
        })
        .collect();

    Ok(flatten_pattern_rows(rows))
}

/// Expands an undirected CSR adjacency graph by `hops` steps into a lower-triangular CSR pattern.
///
/// Takes a `p x p` undirected graph given by `(adj_indptr, adj_indices)` and
/// collects all nodes within `hops` graph steps of each node `k` (matching
/// `nx.power(Graph_u, k=hops)` with self-loops). Returns `(indptr, indices)`
/// where each row `k` holds sorted ascending column indices `j <= k`, always
/// ending at the diagonal `k`. When `p == 0`, returns `(vec![0], Vec::new())`.
///
/// # Errors
///
/// Returns [`EnifError::DimensionMismatch`] or [`EnifError::InvalidSparsity`]
/// if `(adj_indptr, adj_indices)` is not a valid `p x p` CSR structure.
///
/// # Examples
///
/// ```
/// use enif_rs::expand_graph_lower_csr;
///
/// // Path graph 0 - 1 - 2
/// let adj_indptr = vec![0, 1, 3, 4];
/// let adj_indices = vec![1, 0, 2, 1];
///
/// let (indptr, indices) = expand_graph_lower_csr(3, &adj_indptr, &adj_indices, 2).unwrap();
/// assert_eq!(indptr, vec![0, 1, 3, 6]);
/// assert_eq!(indices, vec![0, 0, 1, 0, 1, 2]);
/// ```
pub fn expand_graph_lower_csr(
    p: usize,
    adj_indptr: &[i64],
    adj_indices: &[i32],
    hops: usize,
) -> EnifResult<(Vec<i64>, Vec<i32>)> {
    validate_cs_structure(p, p, adj_indptr, adj_indices, None)?;
    if p == 0 {
        return Ok((vec![0i64], Vec::new()));
    }

    let rows: Vec<Vec<i32>> = (0..p)
        .into_par_iter()
        .map(|k| {
            if hops == 0 {
                return vec![k as i32];
            }
            let mut frontier = vec![k];
            let mut visited = vec![k];
            let mut next_frontier = Vec::new();
            for _ in 0..hops {
                next_frontier.clear();
                for &u in &frontier {
                    for pos in adj_indptr[u] as usize..adj_indptr[u + 1] as usize {
                        let v = adj_indices[pos] as usize;
                        if !visited.contains(&v) {
                            visited.push(v);
                            next_frontier.push(v);
                        }
                    }
                }
                if next_frontier.is_empty() {
                    break;
                }
                std::mem::swap(&mut frontier, &mut next_frontier);
            }
            let mut row: Vec<i32> = visited
                .into_iter()
                .filter(|&v| v <= k)
                .map(|v| v as i32)
                .collect();
            row.sort_unstable();
            row
        })
        .collect();

    Ok(flatten_pattern_rows(rows))
}
