//! Parallel sparse reverse-Cholesky precision-factor estimation matching
//! `iterative_ensemble_smoother.enif_precision_estimation` (`main`).
//!
//! # Mathematical Governance
//!
//! Estimates a lower-triangular sparse factor `C` satisfying
//! `C^T C = Lambda_x` from a prior ensemble `U` of shape `(n, p)` following:
//!
//! - **Affine Knothe--Rosenblatt / sparse Cholesky NLL**: Lunde (2026,
//!   arXiv:2501.09016v2, Secs. 2.2--2.3 and Sec. 4.1) minimises the row-wise
//!   Gaussian negative log-likelihood
//!   `f(c_k) = 0.5 * ||U_k c_k||_2^2 - n * log(c_{kk}) + 0.5 * lambda_k * ||c_{k,off}||_2^2`.
//! - **Analytic closed-form row solve**: `iterative_ensemble_smoother`
//!   (`docs/source/ClosedFormRowSolver.md`, rev. `c02ddc2e19`) factors out
//!   `c_{kk} > 0` via `beta = -c_{k,off} / c_{kk}`, giving the `d x d` ridge
//!   system `(X^T X + lambda_k I) beta = X^T z`, quadratic form
//!   `alpha = ||z||_2^2 - (X^T z)^T beta`, and `c_{kk} = sqrt(n / alpha)`.
//!   Columns are standardised with `ddof = 0`, and the row penalty is
//!   `lambda_k = 2 * (d + 1)`, where `d` is the number of active off-diagonal
//!   neighbours in row `k` (equivalently twice the number of active entries in
//!   row `k`, including the diagonal).

use faer::dyn_stack::MemBuffer;
use rayon::prelude::*;

use crate::csr::{flatten_weighted_rows, transpose_csr_slices};
use crate::error::{validate_all_finite, validate_cs_structure, EnifError, EnifResult};
use crate::math::{
    cholesky_solve_lower_inplace, cholesky_solve_scratch, dot_f64, standardize_transposed,
};

fn validate_fit_inputs(
    u: &[f64],
    n: usize,
    p: usize,
    indptr: &[i64],
    indices: &[i32],
) -> EnifResult<usize> {
    if n < 2 {
        return Err(EnifError::InvalidParameter {
            name: "u_samples",
            reason: format!("at least 2 realisations are required, got {n}"),
        });
    }
    if u.len() != n * p {
        return Err(EnifError::DimensionMismatch {
            context: "u_samples",
            expected: n * p,
            got: u.len(),
        });
    }
    validate_all_finite(u, "u_samples")?;
    validate_cs_structure(p, p, indptr, indices, None)
}

/// Partitions `values` into disjoint mutable per-row slices for lock-free parallel writes.
fn split_csr_row_slices<'a>(values: &'a mut [f64], indptr: &[i64], p: usize) -> Vec<&'a mut [f64]> {
    let mut row_slices = Vec::with_capacity(p);
    let mut rest = values;
    for k in 0..p {
        let len = (indptr[k + 1] - indptr[k]) as usize;
        let (head, tail) = rest.split_at_mut(len);
        row_slices.push(head);
        rest = tail;
    }
    row_slices
}

struct ClosedFormScratch {
    nbr_cols: Vec<usize>,
    nbr_pos: Vec<usize>,
    gram: Vec<f64>,
    rhs: Vec<f64>,
    beta: Vec<f64>,
    mem: MemBuffer,
    mem_dim: usize,
}

impl ClosedFormScratch {
    fn new(initial_dim: usize) -> Self {
        Self {
            nbr_cols: Vec::with_capacity(initial_dim),
            nbr_pos: Vec::with_capacity(initial_dim),
            gram: Vec::with_capacity(initial_dim * initial_dim),
            rhs: Vec::with_capacity(initial_dim),
            beta: Vec::with_capacity(initial_dim),
            mem: MemBuffer::new(cholesky_solve_scratch(initial_dim)),
            mem_dim: initial_dim,
        }
    }

    fn ensure_mem(&mut self, d: usize) {
        if d > self.mem_dim {
            self.mem = MemBuffer::new(cholesky_solve_scratch(d));
            self.mem_dim = d;
        }
    }
}

/// Fits the sparse lower-triangular reverse-Cholesky factor `C` in CSR format.
///
/// The prior ensemble `u` has shape `(n, p)` in row-major order, with
/// realisations along rows and state parameters along columns. The `p x p`
/// lower-triangular sparsity pattern `(indptr, indices)` can be constructed
/// with [`crate::build_grid_lower_csr`] or [`crate::expand_graph_lower_csr`].
///
/// Returns the fitted nonzero values of `C`, aligned one-to-one with
/// `(indptr, indices)`. Columns are standardised with `ddof = 0`, and each row
/// `k` is solved independently in closed form with penalty `2 * (d + 1)`, where
/// `d` is the number of active strictly lower-triangular neighbours (`col < k`
/// with positive sample standard deviation). Columns with zero standard
/// deviation receive a unit diagonal entry and zero off-diagonal entries.
/// Returns an empty vector when `p == 0`.
///
/// # Errors
///
/// Returns [`EnifError::InvalidParameter`] if `n < 2`,
/// [`EnifError::DimensionMismatch`] if `u.len() != n * p` or CSR array lengths
/// disagree, [`EnifError::NonFiniteInput`] if `u` contains non-finite values,
/// or [`EnifError::InvalidSparsity`] if `(indptr, indices)` violates `p x p`
/// CSR invariants.
///
/// # Examples
///
/// ```
/// use enif_rs::{build_grid_lower_csr, fit_cholesky_factor_csr};
///
/// let (indptr, indices) = build_grid_lower_csr(2, 1, 1, 1).unwrap();
/// // 4 realisations of 2 parameters, stored row-major.
/// let u = vec![
///     -1.0, -0.8,
///      0.0,  0.1,
///      0.5,  0.4,
///      1.5,  1.3,
/// ];
/// let values = fit_cholesky_factor_csr(&u, 4, 2, &indptr, &indices).unwrap();
/// assert_eq!(values.len(), indices.len());
/// assert!(values[0] > 0.0 && values[2] > 0.0);
/// ```
pub fn fit_cholesky_factor_csr(
    u: &[f64],
    n: usize,
    p: usize,
    indptr: &[i64],
    indices: &[i32],
) -> EnifResult<Vec<f64>> {
    let nnz = validate_fit_inputs(u, n, p, indptr, indices)?;
    if p == 0 {
        return Ok(Vec::new());
    }

    let (u_t, sigma) = standardize_transposed(u, n, p);
    let mut values = vec![0.0f64; nnz];
    let row_slices = split_csr_row_slices(&mut values, indptr, p);
    let n_f64 = n as f64;

    row_slices
        .into_par_iter()
        .enumerate()
        .for_each_init(
            || ClosedFormScratch::new(64),
            |sc, (k, row_out)| {
                let row_cols = &indices[indptr[k] as usize..indptr[k + 1] as usize];
                fit_single_row_closed_form(
                    k, row_cols, row_out, &u_t, &sigma, n, n_f64, sc,
                );
            },
        );

    Ok(values)
}

#[allow(clippy::too_many_arguments)]
fn fit_single_row_closed_form(
    k: usize,
    row_cols: &[i32],
    row_out: &mut [f64],
    u_t: &[f64],
    sigma: &[f64],
    n: usize,
    n_f64: f64,
    sc: &mut ClosedFormScratch,
) {
    sc.nbr_cols.clear();
    sc.nbr_pos.clear();
    let mut diag_pos: Option<usize> = None;
    for (pos, &col_i32) in row_cols.iter().enumerate() {
        let col = col_i32 as usize;
        if col == k {
            diag_pos = Some(pos);
        } else if col < k && sigma[col] > 0.0 {
            sc.nbr_cols.push(col);
            sc.nbr_pos.push(pos);
        }
    }
    let diag_slot = match diag_pos {
        Some(slot) => slot,
        None => return,
    };

    if sigma[k] <= 0.0 {
        row_out[diag_slot] = 1.0;
        return;
    }

    let z = &u_t[k * n..(k + 1) * n];
    let d = sc.nbr_cols.len();
    if d == 0 {
        let alpha = dot_f64(z, z).max(1e-12);
        row_out[diag_slot] = (n_f64 / alpha).sqrt() / sigma[k];
        return;
    }

    // Stock iterative_ensemble_smoother row penalty: lambda = 2 * (d + 1).
    let lam = 2.0 * (d + 1) as f64;
    sc.gram.resize(d * d, 0.0);
    sc.rhs.resize(d, 0.0);
    sc.beta.resize(d, 0.0);
    sc.ensure_mem(d);

    // Fill lower triangle of column-major `d x d` Gram matrix for faer LLT.
    for a in 0..d {
        let xa = &u_t[sc.nbr_cols[a] * n..(sc.nbr_cols[a] + 1) * n];
        sc.rhs[a] = dot_f64(xa, z);
        for b in 0..=a {
            let xb = &u_t[sc.nbr_cols[b] * n..(sc.nbr_cols[b] + 1) * n];
            let mut v = dot_f64(xa, xb);
            if a == b {
                v += lam;
            }
            sc.gram[b * d + a] = v;
        }
    }

    let ok = cholesky_solve_lower_inplace(&mut sc.gram, &sc.rhs, &mut sc.beta, d, &mut sc.mem);
    let z_dot_z = dot_f64(z, z);
    let alpha = if ok {
        (z_dot_z - dot_f64(&sc.rhs, &sc.beta)).max(1e-12)
    } else {
        z_dot_z.max(1e-12)
    };
    let diag_std = (n_f64 / alpha).sqrt();
    row_out[diag_slot] = diag_std / sigma[k];
    if ok {
        for a in 0..d {
            let col = sc.nbr_cols[a];
            let pos = sc.nbr_pos[a];
            row_out[pos] = (-diag_std * sc.beta[a]) / sigma[col];
        }
    }
}

/// Computes the sparse Gram matrix `C^T C` in CSR format in parallel.
///
/// Takes a square `p x p` CSR matrix `(indptr, indices, data)` and accumulates
/// each row of `C^T C` using thread-local sort-and-merge buffers with
/// `O(row_nnz)` scratch memory per thread (zero `O(p)` per-thread allocations).
///
/// Returns `(out_indptr, out_indices, out_data)` in CSR format with strictly
/// ascending column indices in every row.
///
/// # Errors
///
/// Returns [`EnifError::DimensionMismatch`] or [`EnifError::InvalidSparsity`]
/// if `(indptr, indices, data)` is not a valid `p x p` CSR matrix, or
/// [`EnifError::NonFiniteInput`] if `data` contains non-finite values.
///
/// # Examples
///
/// ```
/// use enif_rs::sparse_ct_c;
///
/// // C = [[2.0, 0.0], [1.0, 3.0]] -> C^T C = [[5.0, 3.0], [3.0, 9.0]]
/// let (ptr, idx, val) = sparse_ct_c(2, &[0, 1, 3], &[0, 0, 1], &[2.0, 1.0, 3.0]).unwrap();
/// assert_eq!(ptr, vec![0, 2, 4]);
/// assert_eq!(idx, vec![0, 1, 0, 1]);
/// assert_eq!(val, vec![5.0, 3.0, 3.0, 9.0]);
/// ```
pub fn sparse_ct_c(
    p: usize,
    indptr: &[i64],
    indices: &[i32],
    data: &[f64],
) -> EnifResult<(Vec<i64>, Vec<i32>, Vec<f64>)> {
    validate_cs_structure(p, p, indptr, indices, Some(data.len()))?;
    validate_all_finite(data, "data")?;

    let (ct_indptr, ct_indices, ct_data) = transpose_csr_slices(p, p, indptr, indices, data);

    let rows: Vec<(Vec<i32>, Vec<f64>)> = (0..p)
        .into_par_iter()
        .map_init(
            || Vec::<(i32, f64)>::with_capacity(256),
            |buf, i| {
                buf.clear();
                for idx_a in ct_indptr[i]..ct_indptr[i + 1] {
                    let r = ct_indices[idx_a] as usize;
                    let a_val = ct_data[idx_a];
                    for idx_b in indptr[r] as usize..indptr[r + 1] as usize {
                        buf.push((indices[idx_b], a_val * data[idx_b]));
                    }
                }
                buf.sort_unstable_by_key(|&(col, _)| col);
                let mut cols = Vec::with_capacity(buf.len());
                let mut vals = Vec::with_capacity(buf.len());
                for &(col, val) in buf.iter() {
                    if let Some(&last_col) = cols.last() {
                        if last_col == col {
                            *vals.last_mut().unwrap() += val;
                            continue;
                        }
                    }
                    cols.push(col);
                    vals.push(val);
                }
                (cols, vals)
            },
        )
        .collect();

    Ok(flatten_weighted_rows(rows))
}
