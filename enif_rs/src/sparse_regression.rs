//! Exact `f64` tiled batched BLAS-3 sparse boosted linear regression matching
//! `iterative_ensemble_smoother.enif_linear_regression.linear_boost_ic_regression` (`main`).
//!
//! # Mathematical Governance
//!
//! Learns a sparse linearised observation operator `H` of shape `(m, p)`
//! mapping ensemble states `U` of shape `(n, p)` to simulated responses `Y` of
//! shape `(n, m)` (`Y ~= U H^T + r`) following:
//!
//! - **Sparse forward-map linearisation**: Lunde (2026, arXiv:2501.09016v2,
//!   Sec. 4.3, Eq. (41), and App. E, Algorithm 1), regressing each response
//!   column independently on `ddof = 0` standardised predictors using greedy
//!   coordinate-wise boosting with leave-one-out (LOO) loss stopping.
//! - **Influence-function LOO update**: For a standardised predictor column `x`
//!   of length `n` (`||x||_2^2 / n = 1`) and current residual `r`, the ordinary
//!   least-squares step is `beta = (x^T r) / n` and the first-order LOO step is
//!   `beta_loo[i] = beta - (r[i] - beta * x[i]) * x[i] / n`.
//! - **Post-hoc sparsity cutoff**: After LOO MSE stops decreasing (or
//!   `|eta * beta| < tol`), standardised coefficients with
//!   `|c_j| < 2 * eta / sqrt(n)` are pruned and rescaled to original units via
//!   `H[i, j] = (sigma_y[i] / sigma_u[j]) * c[i, j]`.
//!
//! Continuous-batching tiled BLAS-3 GEMM (`faer::linalg::matmul::matmul`)
//! evaluates the exact same global correlation `argmax` over all `p` features
//! as `iterative_ensemble_smoother` while raising arithmetic intensity from
//! memory-bound `dgemv` to cache-resident `dgemm`.

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

use crate::error::{validate_all_finite, EnifError, EnifResult};
use crate::math::{dot_f64, standardize_transposed};

/// Hyperparameters controlling boosted sparse linear regression.
#[derive(Debug, Clone, Copy)]
pub struct SparseRegressionConfig {
    /// Step size `eta > 0` for coordinate-wise linear boosting (default `0.5`,
    /// matching `iterative_ensemble_smoother`).
    pub learning_rate: f64,
    /// Minimum absolute standardised coefficient update before stopping (default `1e-6`).
    pub tol: f64,
    /// Maximum boosting iterations per response column (default `10_000`).
    pub max_iter: usize,
}

impl Default for SparseRegressionConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.5,
            tol: 1e-6,
            max_iter: 10_000,
        }
    }
}

impl SparseRegressionConfig {
    fn validate(&self) -> EnifResult<()> {
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "learning_rate",
                reason: format!(
                    "learning_rate must be finite and > 0, got {}",
                    self.learning_rate
                ),
            });
        }
        if !(self.tol.is_finite() && self.tol >= 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "tol",
                reason: format!("tol must be finite and >= 0, got {}", self.tol),
            });
        }
        Ok(())
    }
}

/// Sparse CSR representation of the fitted linearised forward operator `H` of shape `(m, p)`.
#[derive(Debug, Clone)]
pub struct SparseRegressionResult {
    /// CSR row pointers of length `m + 1`.
    pub indptr: Vec<i64>,
    /// CSR column indices of length `nnz`.
    pub indices: Vec<i32>,
    /// CSR nonzero entries rescaled to original `(u, y)` units.
    pub data: Vec<f64>,
    /// Total boosting iterations summed across all `m` response columns.
    pub total_iterations: usize,
}

#[inline(always)]
fn add_sparse_coef(coefs: &mut Vec<(u32, f64)>, feat: u32, delta: f64) {
    match coefs.binary_search_by_key(&feat, |&(k, _)| k) {
        Ok(pos) => coefs[pos].1 += delta,
        Err(pos) => coefs.insert(pos, (feat, delta)),
    }
}

/// Executes one leave-one-out coordinate-wise boosting update for a single
/// response given `best_feat`.
///
/// Returns `true` if the step reduced LOO squared error and had magnitude at
/// least `cfg.tol`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_stagewise_step(
    x_best: &[f64],
    residuals: &mut [f64],
    residuals_loo: &mut [f64],
    ss_loo: &mut f64,
    coefs: &mut Vec<(u32, f64)>,
    best_feat: u32,
    beta: f64,
    cfg: SparseRegressionConfig,
) -> bool {
    let n = residuals.len();
    let inv_n = 1.0 / (n as f64);
    let lr = cfg.learning_rate;

    let mut next_ss_loo = 0.0f64;
    for s in 0..n {
        let xb = x_best[s];
        let beta_loo = beta - ((residuals[s] - beta * xb) * xb) * inv_n;
        let nl = residuals_loo[s] - lr * beta_loo * xb;
        next_ss_loo += nl * nl;
    }

    if *ss_loo < next_ss_loo {
        return false;
    }

    let step = beta * lr;
    if step.abs() < cfg.tol {
        return false;
    }

    for s in 0..n {
        let xb = x_best[s];
        let beta_loo = beta - ((residuals[s] - beta * xb) * xb) * inv_n;
        residuals_loo[s] -= lr * beta_loo * xb;
        residuals[s] -= step * xb;
    }
    *ss_loo = next_ss_loo;
    add_sparse_coef(coefs, best_feat, step);
    true
}

#[inline(always)]
fn update_best_pair(best: &mut (f64, u32), abs_val: f64, idx: u32) {
    if abs_val > best.0 || (abs_val == best.0 && idx < best.1) {
        *best = (abs_val, idx);
    }
}

fn merge_best_pairs(mut a: Vec<(f64, u32)>, b: Vec<(f64, u32)>) -> Vec<(f64, u32)> {
    for (pa, pb) in a.iter_mut().zip(b) {
        update_best_pair(pa, pb.0, pb.1);
    }
    a
}

fn fit_continuous_batch(
    u_t_f64: &[f64],
    y_cols: &[f64],
    y_sd: &[f64],
    n: usize,
    p: usize,
    m: usize,
    cfg: SparseRegressionConfig,
) -> (Vec<Vec<(u32, f64)>>, usize) {
    const BATCH: usize = 256;
    let n_threads = rayon::current_num_threads().max(1);
    let p_blk = p.div_ceil(2 * n_threads).clamp(256, 2048);
    let n_tiles = p.div_ceil(p_blk);
    let inv_n = 1.0 / (n as f64);
    let cutoff = 2.0 * cfg.learning_rate / (n as f64).sqrt();

    struct Slot {
        resp_idx: usize,
        iters: usize,
        residuals: Vec<f64>,
        residuals_loo: Vec<f64>,
        ss_loo: f64,
        coefs: Vec<(u32, f64)>,
    }

    let mut all_coefs: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
    let mut total_iters = 0usize;
    let mut next_resp = 0usize;
    let mut slots: Vec<Slot> = Vec::with_capacity(BATCH);

    let refill = |next_resp: &mut usize, slots: &mut Vec<Slot>| {
        while slots.len() < BATCH && *next_resp < m {
            let g = *next_resp;
            *next_resp += 1;
            if y_sd[g] <= 0.0 {
                continue;
            }
            let y_g = y_cols[g * n..(g + 1) * n].to_vec();
            let ss = dot_f64(&y_g, &y_g);
            slots.push(Slot {
                resp_idx: g,
                iters: 0,
                residuals_loo: y_g.clone(),
                residuals: y_g,
                ss_loo: ss,
                coefs: Vec::with_capacity(32),
            });
        }
    };
    refill(&mut next_resp, &mut slots);

    let mut r_pack_f64 = Vec::with_capacity(n * BATCH);

    while !slots.is_empty() {
        let b_act = slots.len();
        total_iters += b_act;

        let best_pairs: Vec<(f64, u32)> = if b_act <= 4 {
            (0..n_tiles)
                .into_par_iter()
                .map(|tile_idx| {
                    let p_s = tile_idx * p_blk;
                    let p_e = (p_s + p_blk).min(p);
                    let mut best = vec![(-1.0f64, 0u32); b_act];
                    for gidx in p_s..p_e {
                        let row = &u_t_f64[gidx * n..(gidx + 1) * n];
                        for (ai, sl) in slots.iter().enumerate() {
                            update_best_pair(
                                &mut best[ai],
                                dot_f64(row, &sl.residuals).abs(),
                                gidx as u32,
                            );
                        }
                    }
                    best
                })
                .reduce(|| vec![(-1.0f64, 0u32); b_act], merge_best_pairs)
        } else {
            r_pack_f64.clear();
            r_pack_f64.reserve(n * b_act);
            for sl in &slots {
                r_pack_f64.extend_from_slice(&sl.residuals);
            }
            (0..n_tiles)
                .into_par_iter()
                .fold(
                    || (vec![(-1.0f64, 0u32); b_act], vec![0.0f64; p_blk * b_act]),
                    |(mut best, mut buf64), tile_idx| {
                        let p_s = tile_idx * p_blk;
                        let p_e = (p_s + p_blk).min(p);
                        let p_len = p_e - p_s;

                        let lhs =
                            MatRef::from_row_major_slice(&u_t_f64[p_s * n..p_e * n], p_len, n);
                        let rhs = MatRef::from_column_major_slice(&r_pack_f64, n, b_act);
                        let dst = MatMut::from_column_major_slice_mut(
                            &mut buf64[..p_len * b_act],
                            p_len,
                            b_act,
                        );
                        matmul(dst, Accum::Replace, lhs, rhs, 1.0f64, Par::Seq);

                        for ai in 0..b_act {
                            let col = &buf64[ai * p_len..(ai + 1) * p_len];
                            for (li, &v) in col.iter().enumerate() {
                                update_best_pair(&mut best[ai], v.abs(), (p_s + li) as u32);
                            }
                        }
                        (best, buf64)
                    },
                )
                .map(|(best, _)| best)
                .reduce(|| vec![(-1.0f64, 0u32); b_act], merge_best_pairs)
        };

        let mut next_slots = Vec::with_capacity(BATCH);
        for (ai, mut sl) in slots.into_iter().enumerate() {
            let best_feat = best_pairs[ai].1;
            let x_best = &u_t_f64[(best_feat as usize) * n..(best_feat as usize + 1) * n];
            let beta = dot_f64(x_best, &sl.residuals) * inv_n;
            let keep = sl.iters < cfg.max_iter
                && apply_stagewise_step(
                    x_best,
                    &mut sl.residuals,
                    &mut sl.residuals_loo,
                    &mut sl.ss_loo,
                    &mut sl.coefs,
                    best_feat,
                    beta,
                    cfg,
                );
            if keep {
                sl.iters += 1;
                if sl.iters < cfg.max_iter {
                    next_slots.push(sl);
                    continue;
                }
            }
            sl.coefs.retain(|&(_, v)| v.abs() >= cutoff);
            all_coefs[sl.resp_idx] = sl.coefs;
        }
        slots = next_slots;
        refill(&mut next_resp, &mut slots);
    }

    (all_coefs, total_iters)
}

/// Fits the sparse linearised observation operator `H` of shape `(m, p)` from
/// ensemble predictors and responses.
///
/// Both `u` (shape `(n, p)`) and `y` (shape `(n, m)`) are stored in row-major
/// order with realisations along rows. Each response column is regressed
/// independently on `ddof = 0` standardised predictors using coordinate-wise
/// boosting controlled by `cfg` ([`SparseRegressionConfig`]). Iteration stops
/// when leave-one-out squared error ceases to decrease, the standardised step
/// falls below `cfg.tol`, or `cfg.max_iter` steps are reached. Standardised
/// coefficients smaller than `2 * cfg.learning_rate / sqrt(n)` are pruned
/// before rescaling to original `(u, y)` units.
///
/// Returns a [`SparseRegressionResult`] containing the `m x p` CSR matrix `H`
/// and the total iteration count across all `m` responses. When `p == 0` or
/// `m == 0`, returns an empty CSR structure with zero iterations.
///
/// # Errors
///
/// Returns [`EnifError::InvalidParameter`] if `cfg.learning_rate` is non-finite
/// or `<= 0`, `cfg.tol` is non-finite or `< 0`, `n < 2`, or
/// `p > i32::MAX as usize`.
///
/// Returns [`EnifError::DimensionMismatch`] if `u.len() != n * p` or
/// `y.len() != n * m`.
///
/// Returns [`EnifError::NonFiniteInput`] if `u` or `y` contains non-finite values.
///
/// # Examples
///
/// ```
/// use enif_rs::{linear_boost_ic_regression, SparseRegressionConfig};
///
/// // 8 realisations, 2 predictors, 1 response with y = 2.0 * u[:, 0].
/// let u = vec![
///     -2.0,  0.5,
///     -1.5, -0.8,
///     -0.5,  1.2,
///      0.0, -0.3,
///      0.5,  0.9,
///      1.0, -1.1,
///      1.5,  0.4,
///      2.0, -0.6,
/// ];
/// let y: Vec<f64> = u.chunks_exact(2).map(|row| 2.0 * row[0]).collect();
/// let res = linear_boost_ic_regression(&u, &y, 8, 2, 1, SparseRegressionConfig::default()).unwrap();
/// assert_eq!(res.indices, vec![0]);
/// assert!((res.data[0] - 2.0).abs() < 1e-4);
/// ```
pub fn linear_boost_ic_regression(
    u: &[f64],
    y: &[f64],
    n: usize,
    p: usize,
    m: usize,
    cfg: SparseRegressionConfig,
) -> EnifResult<SparseRegressionResult> {
    cfg.validate()?;
    if u.len() != n * p {
        return Err(EnifError::DimensionMismatch {
            context: "u_samples",
            expected: n * p,
            got: u.len(),
        });
    }
    if y.len() != n * m {
        return Err(EnifError::DimensionMismatch {
            context: "y_samples",
            expected: n * m,
            got: y.len(),
        });
    }
    if n < 2 {
        return Err(EnifError::InvalidParameter {
            name: "n",
            reason: format!("at least 2 realisations are required, got {n}"),
        });
    }
    if p == 0 || m == 0 {
        return Ok(SparseRegressionResult {
            indptr: vec![0; m + 1],
            indices: Vec::new(),
            data: Vec::new(),
            total_iterations: 0,
        });
    }
    if p > i32::MAX as usize {
        return Err(EnifError::InvalidParameter {
            name: "p",
            reason: format!("parameter dimension {p} exceeds i32 index capacity"),
        });
    }
    validate_all_finite(u, "u_samples")?;
    validate_all_finite(y, "y_samples")?;

    let (u_t_f64, u_sd) = standardize_transposed(u, n, p);
    let (y_cols, y_sd) = standardize_transposed(y, n, m);
    let (all_coefs, total_iterations) =
        fit_continuous_batch(&u_t_f64, &y_cols, &y_sd, n, p, m, cfg);

    let mut indptr = Vec::with_capacity(m + 1);
    indptr.push(0i64);
    let mut nnz = 0usize;
    for row in &all_coefs {
        nnz += row.len();
        indptr.push(nnz as i64);
    }
    let mut indices = Vec::with_capacity(nnz);
    let mut data = Vec::with_capacity(nnz);
    for (j, row) in all_coefs.into_iter().enumerate() {
        let ys = y_sd[j];
        for (col, val) in row {
            let us = u_sd[col as usize];
            indices.push(col as i32);
            data.push(if us > 0.0 { ys * val / us } else { 0.0 });
        }
    }

    Ok(SparseRegressionResult {
        indptr,
        indices,
        data,
        total_iterations,
    })
}
