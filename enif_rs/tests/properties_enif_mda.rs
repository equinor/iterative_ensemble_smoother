//! Executable mathematical specifications and linear-Gaussian KL convergence
//! tests for end-to-end Ensemble Information Filtering with Multiple Data
//! Assimilation (EnIF-MDA) in pure Rust (Lunde, 2026, arXiv:2501.09016v2,
//! Secs. 2--4 and App. F).
//!
//! Together with `examples/linear_gaussian_enif_mda.rs`, this suite both
//! verifies full-pipeline correctness and documents how all four stages of
//! `enif_rs` compose:
//!
//! 1. Stage 1 ([`build_grid_lower_csr`]): $k$-hop lower-triangular CSR
//!    sparsity pattern on a Cartesian grid.
//! 2. Stage 2 ([`fit_cholesky_factor_csr`], [`LowerTriangularFactor::from_csr`],
//!    [`sparse_ct_c`]): sparse reverse-Cholesky prior precision factorisation
//!    `Lambda_x = C^T C` from a row-major `(n_ens, p)` prior ensemble.
//! 3. Stage 3 ([`linear_boost_ic_regression`]): sparse linearised forward
//!    operator `H_l` (`m x p`) and per-observation linearisation residual
//!    variance `C_{r,l}` from `(n_ens, p)` states and `(n_ens, m)` responses.
//! 4. Stage 4 ([`solve_cholesky_precond_multi_rhs_cg`] and
//!    [`solve_jacobi_multi_rhs_cg`]): accumulated multi-step perturbed
//!    Block-CG transport with row-major `(p, n_ens)` right-hand sides.

mod common;

use common::csr_to_dense;
use enif_rs::{
    build_grid_lower_csr, fit_cholesky_factor_csr, linear_boost_ic_regression,
    solve_cholesky_precond_multi_rhs_cg, solve_jacobi_multi_rhs_cg, sparse_ct_c, CgConfig,
    CsrMatrix, LowerTriangularFactor, ObsPrecisionTerm, ObservationTerm, SparseRegressionConfig,
};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt;
use faer::{Mat, Par};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

/// Choice of Stage 4 CG backend and prior representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CgBackend {
    /// Keep the factorised reverse-Cholesky factor `C` without forming `C^T C`.
    PriorCholesky,
    /// Materialise `Lambda_x = C^T C` via `sparse_ct_c` and use Jacobi PCG.
    ExplicitJacobi,
}

/// Observation-error covariance model `R` (either diagonal or dense SPD).
#[derive(Debug, Clone)]
enum ObsCovariance {
    /// Diagonal observation variances of length `m`.
    Diagonal(Vec<f64>),
    /// Dense SPD observation covariance matrix of shape `(m, m)` in row-major order.
    Dense { m: usize, data: Vec<f64> },
}

impl ObsCovariance {
    fn dim(&self) -> usize {
        match self {
            Self::Diagonal(v) => v.len(),
            Self::Dense { m, .. } => *m,
        }
    }

    fn to_dense_row_major(&self) -> Vec<f64> {
        match self {
            Self::Diagonal(v) => {
                let m = v.len();
                let mut out = vec![0.0; m * m];
                for i in 0..m {
                    out[i * m + i] = v[i];
                }
                out
            }
            Self::Dense { data, .. } => data.clone(),
        }
    }

    /// Lower-triangular Cholesky factor `L_R` (`L_R L_R^T = R`) in row-major order.
    fn cholesky_lower_row_major(&self) -> Vec<f64> {
        match self {
            Self::Diagonal(v) => {
                let m = v.len();
                let mut out = vec![0.0; m * m];
                for i in 0..m {
                    out[i * m + i] = v[i].sqrt();
                }
                out
            }
            Self::Dense { m, data } => dense_cholesky_lower(*m, data),
        }
    }

    /// Sample `n_ens` i.i.d. perturbations from `N(0, alpha * R)` in `(m, n_ens)` row-major layout.
    fn sample_perturbations(&self, alpha: f64, n_ens: usize, rng: &mut StdRng) -> Vec<f64> {
        let m = self.dim();
        let scale = alpha.sqrt();
        match self {
            Self::Diagonal(v) => {
                let mut out = vec![0.0; m * n_ens];
                for i in 0..m {
                    let sd = scale * v[i].sqrt();
                    for s in 0..n_ens {
                        out[i * n_ens + s] = sd * rng.sample::<f64, _>(StandardNormal);
                    }
                }
                out
            }
            Self::Dense { .. } => {
                let l_r = self.cholesky_lower_row_major();
                let mut z = vec![0.0; m * n_ens];
                for val in &mut z {
                    *val = rng.sample(StandardNormal);
                }
                let mut out = vec![0.0; m * n_ens];
                for i in 0..m {
                    for k in 0..=i {
                        let lik = scale * l_r[i * m + k];
                        for s in 0..n_ens {
                            out[i * n_ens + s] += lik * z[k * n_ens + s];
                        }
                    }
                }
                out
            }
        }
    }

    /// Build `Lambda_{eps+r} = (alpha * R + diag(res_var))^{-1}` as an [`ObsPrecisionTerm`].
    fn step_precision_term(&self, alpha: f64, res_var: &[f64]) -> ObsPrecisionTerm {
        match self {
            Self::Diagonal(v) => {
                let inv_diag = v
                    .iter()
                    .zip(res_var)
                    .map(|(&rv, &cr)| 1.0 / (alpha * rv + cr))
                    .collect();
                ObsPrecisionTerm::Diagonal(inv_diag)
            }
            Self::Dense { m, data } => {
                let mut total = vec![0.0; m * m];
                for i in 0..*m {
                    for j in 0..*m {
                        total[i * m + j] = alpha * data[i * m + j];
                    }
                    total[i * m + i] += res_var[i];
                }
                let inv = dense_spd_inverse(*m, &total);
                ObsPrecisionTerm::Dense { m: *m, data: inv }
            }
        }
    }
}

/// Exact Gaussian KL divergence diagnostics mirroring `gaussian_kl.py`.
#[derive(Debug, Clone, Copy)]
struct GaussianKl {
    kl_total: f64,
    kl_per_state: f64,
    kl_mean_per_state: f64,
    kl_cov_per_state: f64,
    mean_rel_err: f64,
    cov_rel_err: f64,
}

/// Normalise MDA inflation weights so that `sum_l (1 / alpha_l) == 1`.
fn normalize_alphas(raw: &[f64]) -> Vec<f64> {
    let inv_sum: f64 = raw.iter().map(|&w| 1.0 / w).sum();
    raw.iter().map(|&w| w * inv_sum).collect()
}

/// Dense lower-triangular Cholesky factor `L` (`L L^T = A`) in row-major order via `faer`.
fn dense_cholesky_lower(n: usize, a_row_major: &[f64]) -> Vec<f64> {
    let mut mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            mat[(i, j)] = 0.5 * (a_row_major[i * n + j] + a_row_major[j * n + i]);
        }
    }
    let req = llt::factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
    let mut mem = MemBuffer::new(req);
    llt::factor::cholesky_in_place(
        mat.as_mut(),
        Default::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .expect("matrix must be symmetric positive definite");

    let mut l_rm = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            l_rm[i * n + j] = mat[(i, j)];
        }
    }
    l_rm
}

/// Solve `A X = B` for SPD `A` (`n x n` row-major) and `B` (`n x k` row-major) via `faer` LLT.
fn dense_spd_solve(n: usize, k: usize, a_row_major: &[f64], b_row_major: &[f64]) -> Vec<f64> {
    let mut a_mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a_mat[(i, j)] = 0.5 * (a_row_major[i * n + j] + a_row_major[j * n + i]);
        }
    }
    let mut b_mat = Mat::<f64>::zeros(n, k);
    for i in 0..n {
        for j in 0..k {
            b_mat[(i, j)] = b_row_major[i * k + j];
        }
    }
    let req = llt::factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default())
        .or(llt::solve::solve_in_place_scratch::<f64>(n, k, Par::Seq));
    let mut mem = MemBuffer::new(req);
    llt::factor::cholesky_in_place(
        a_mat.as_mut(),
        Default::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .expect("SPD Cholesky factorisation failed");
    llt::solve::solve_in_place(a_mat.as_ref(), b_mat.as_mut(), Par::Seq, MemStack::new(&mut mem));

    let mut out = vec![0.0; n * k];
    for i in 0..n {
        for j in 0..k {
            out[i * k + j] = b_mat[(i, j)];
        }
    }
    out
}

/// Exact inverse of an `n x n` SPD matrix stored in row-major order.
fn dense_spd_inverse(n: usize, a_row_major: &[f64]) -> Vec<f64> {
    let mut eye = vec![0.0; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    let inv = dense_spd_solve(n, n, a_row_major, &eye);
    let mut sym = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym[i * n + j] = 0.5 * (inv[i * n + j] + inv[j * n + i]);
        }
    }
    sym
}

/// Forward substitution solving `L x = b` for dense lower-triangular `L` (`n x n` row-major).
fn forward_sub_dense(n: usize, l_rm: &[f64], b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut acc = b[i];
        for j in 0..i {
            acc -= l_rm[i * n + j] * x[j];
        }
        x[i] = acc / l_rm[i * n + i];
    }
    x
}

/// Exact linear-Gaussian Bayesian posterior `(mu_post, cov_post)` in information form.
fn exact_gaussian_posterior_from_precision(
    p: usize,
    m: usize,
    prior_mean: &[f64],
    prior_prec_rm: &[f64],
    h_rm: &[f64],
    r_cov_rm: &[f64],
    obs: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    // R^{-1} H  (m x p)
    let r_inv_h = dense_spd_solve(m, p, r_cov_rm, h_rm);

    // Lambda_post = Lambda_x + H^T R^{-1} H  (p x p)
    let mut post_prec = prior_prec_rm.to_vec();
    for i in 0..p {
        for j in 0..p {
            let mut acc = 0.0;
            for k in 0..m {
                acc += h_rm[k * p + i] * r_inv_h[k * p + j];
            }
            post_prec[i * p + j] += acc;
        }
    }
    let post_cov = dense_spd_inverse(p, &post_prec);

    // innov = d - H mu_0
    let mut innov = vec![0.0; m];
    for i in 0..m {
        let mut h_mu = 0.0;
        for j in 0..p {
            h_mu += h_rm[i * p + j] * prior_mean[j];
        }
        innov[i] = obs[i] - h_mu;
    }
    let r_inv_innov = dense_spd_solve(m, 1, r_cov_rm, &innov);

    // rhs = H^T R^{-1} (d - H mu_0)
    let mut rhs = vec![0.0; p];
    for j in 0..p {
        let mut acc = 0.0;
        for i in 0..m {
            acc += h_rm[i * p + j] * r_inv_innov[i];
        }
        rhs[j] = acc;
    }
    let delta_mu = dense_spd_solve(p, 1, &post_prec, &rhs);
    let post_mean = prior_mean
        .iter()
        .zip(&delta_mu)
        .map(|(a, b)| a + b)
        .collect();
    (post_mean, post_cov)
}

/// Exact Gaussian KL divergence `D_KL(N(mu_p, cov_p) || N(mu_q, cov_q))` via Cholesky factors.
fn gaussian_kl_diagnostics(
    p: usize,
    mu_p: &[f64],
    cov_p: &[f64],
    mu_q: &[f64],
    cov_q: &[f64],
) -> GaussianKl {
    let l_p = dense_cholesky_lower(p, cov_p);
    let l_q = dense_cholesky_lower(p, cov_q);

    // trace(Sigma_Q^{-1} Sigma_P) = ||L_Q^{-1} L_P||_F^2
    let mut trace_term = 0.0;
    let mut col_lp = vec![0.0; p];
    for col in 0..p {
        for row in 0..p {
            col_lp[row] = l_p[row * p + col];
        }
        let w = forward_sub_dense(p, &l_q, &col_lp);
        trace_term += w.iter().map(|v| v * v).sum::<f64>();
    }

    // (mu_Q - mu_P)^T Sigma_Q^{-1} (mu_Q - mu_P) = ||L_Q^{-1} (mu_Q - mu_P)||_2^2
    let diff: Vec<f64> = mu_q.iter().zip(mu_p).map(|(q, pr)| q - pr).collect();
    let z = forward_sub_dense(p, &l_q, &diff);
    let mean_quad: f64 = z.iter().map(|v| v * v).sum();

    let logdet_p: f64 = 2.0 * (0..p).map(|i| l_p[i * p + i].ln()).sum::<f64>();
    let logdet_q: f64 = 2.0 * (0..p).map(|i| l_q[i * p + i].ln()).sum::<f64>();

    let kl_mean = 0.5 * mean_quad;
    let kl_cov = 0.5 * (trace_term - (p as f64) + logdet_q - logdet_p);
    let kl_total = kl_mean + kl_cov;

    let mu_p_norm = mu_p.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mean_err = diff.iter().map(|v| v * v).sum::<f64>().sqrt();
    let cov_p_norm = cov_p.iter().map(|v| v * v).sum::<f64>().sqrt();
    let cov_err = cov_q
        .iter()
        .zip(cov_p)
        .map(|(q, pr)| (q - pr).powi(2))
        .sum::<f64>()
        .sqrt();

    GaussianKl {
        kl_total,
        kl_per_state: kl_total / (p as f64),
        kl_mean_per_state: kl_mean / (p as f64),
        kl_cov_per_state: kl_cov / (p as f64),
        mean_rel_err: mean_err / mu_p_norm.max(1.0),
        cov_rel_err: cov_err / cov_p_norm.max(1.0),
    }
}

/// Sample mean and unbiased (`ddof = 1`) sample covariance from an `(n_ens, p)` row-major ensemble.
fn ensemble_mean_and_cov(x_rm: &[f64], n_ens: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; p];
    for s in 0..n_ens {
        let row = &x_rm[s * p..(s + 1) * p];
        for j in 0..p {
            mean[j] += row[j];
        }
    }
    let inv_n = 1.0 / (n_ens as f64);
    for m in &mut mean {
        *m *= inv_n;
    }

    let mut cov = vec![0.0; p * p];
    for s in 0..n_ens {
        let row = &x_rm[s * p..(s + 1) * p];
        for i in 0..p {
            let di = row[i] - mean[i];
            for j in 0..=i {
                cov[i * p + j] += di * (row[j] - mean[j]);
            }
        }
    }
    let inv_dof = 1.0 / ((n_ens - 1) as f64);
    for i in 0..p {
        for j in 0..=i {
            let v = cov[i * p + j] * inv_dof;
            cov[i * p + j] = v;
            cov[j * p + i] = v;
        }
    }
    (mean, cov)
}

/// Construct a true sparse lower-triangular reverse-Cholesky factor `C_true`
/// supported on the `k`-hop 2D Cartesian grid pattern `(nx, ny, hops)`.
///
/// Because `supp(C_true)` is contained in `build_grid_lower_csr(nx, ny, 1, hops)`,
/// Stage 2 (`fit_cholesky_factor_csr`) is asymptotically unbiased as `n_ens -> inf`.
fn build_grid_true_cholesky_factor(
    nx: usize,
    ny: usize,
    hops: usize,
    rng: &mut StdRng,
) -> (Vec<i64>, Vec<i32>, Vec<f64>) {
    let p = nx * ny;
    let (ptr, idx) = build_grid_lower_csr(nx, ny, 1, hops).unwrap();
    let mut data = vec![0.0; idx.len()];
    for r in 0..p {
        let start = ptr[r] as usize;
        let end = ptr[r + 1] as usize;
        let deg = (end - start).saturating_sub(1);
        let scale = if deg > 0 { 0.45 / (deg as f64).sqrt() } else { 0.0 };
        for pos in start..end {
            let col = idx[pos] as usize;
            if col == r {
                data[pos] = rng.gen_range(1.4f64..2.1f64);
            } else {
                // Negative off-diagonals on a GMRF yield positive spatial correlation.
                let sgn = if rng.gen_bool(0.75) { -1.0 } else { 1.0 };
                data[pos] = sgn * scale * rng.gen_range(0.5f64..1.0f64);
            }
        }
    }
    (ptr, idx, data)
}

/// Sample `n_ens` exact i.i.d. draws from `N(mu_0, (C^T C)^{-1})` into a row-major
/// `(n_ens, p)` buffer via lower-triangular forward substitution `C (x - mu_0) = z`.
fn sample_prior_from_reverse_cholesky(
    p: usize,
    n_ens: usize,
    mu0: &[f64],
    c_ptr: &[i64],
    c_idx: &[i32],
    c_dat: &[f64],
    rng: &mut StdRng,
) -> Vec<f64> {
    let mut x_rm = vec![0.0; n_ens * p];
    let mut u = vec![0.0; p];
    for s in 0..n_ens {
        for r in 0..p {
            let mut sum: f64 = rng.sample(StandardNormal);
            let mut diag = 0.0;
            for pos in c_ptr[r] as usize..c_ptr[r + 1] as usize {
                let col = c_idx[pos] as usize;
                if col < r {
                    sum -= c_dat[pos] * u[col];
                } else {
                    debug_assert_eq!(col, r);
                    diag = c_dat[pos];
                }
            }
            u[r] = sum / diag;
            x_rm[s * p + r] = mu0[r] + u[r];
        }
    }
    x_rm
}

/// Construct a sparse linear forward operator `H_true` (`m x p`) whose nonzero
/// entries are bounded away from zero so they clear the boosting cutoff at moderate `N`.
fn build_sparse_linear_operator(m: usize, p: usize, rng: &mut StdRng) -> CsrMatrix {
    let mut indptr = Vec::with_capacity(m + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0i64);
    for row in 0..m {
        let mut cols = vec![(row * 2) % p, (row * 2 + 1) % p];
        if p >= 4 && row % 2 == 0 {
            cols.push((row * 2 + 3) % p);
        }
        cols.sort_unstable();
        cols.dedup();
        for col in cols {
            let sign = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            let mag = rng.gen_range(0.65f64..1.45f64);
            indices.push(col as i32);
            data.push(sign * mag);
        }
        indptr.push(indices.len() as i64);
    }
    CsrMatrix::from_raw(m, p, &indptr, &indices, &data).unwrap()
}

/// Construct a correlated SPD observation covariance matrix `R` (`m x m`) with
/// AR(1) correlation plus nugget variance.
fn build_correlated_obs_covariance(m: usize, rng: &mut StdRng) -> ObsCovariance {
    let sigmas: Vec<f64> = (0..m).map(|_| rng.gen_range(0.35f64..0.75f64)).collect();
    let phi = 0.65f64;
    let eta = 0.75f64;
    let mut data = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let lag = i.abs_diff(j) as i32;
            let corr = if i == j {
                1.0
            } else {
                eta * phi.powi(lag)
            };
            data[i * m + j] = sigmas[i] * sigmas[j] * corr;
        }
    }
    ObsCovariance::Dense { m, data }
}

/// Evaluate `Y = X H^T` where `X` is `(n_ens, p)` row-major and `H` is `m x p` CSR,
/// returning `(n_ens, m)` row-major responses.
fn eval_forward_row_major(x_rm: &[f64], n_ens: usize, p: usize, h: &CsrMatrix) -> Vec<f64> {
    let m = h.nrows;
    let mut y_rm = vec![0.0; n_ens * m];
    for s in 0..n_ens {
        let x_s = &x_rm[s * p..(s + 1) * p];
        let y_s = &mut y_rm[s * m..(s + 1) * m];
        for i in 0..m {
            let mut acc = 0.0;
            for pos in h.indptr[i]..h.indptr[i + 1] {
                acc += h.data[pos] * x_s[h.indices[pos] as usize];
            }
            y_s[i] = acc;
        }
    }
    y_rm
}

/// Compute per-observation linearisation residual variance `Var(Y - X H_hat^T)` (`ddof = 1`).
fn compute_residual_variance(
    x_rm: &[f64],
    y_rm: &[f64],
    n_ens: usize,
    p: usize,
    h_hat: &CsrMatrix,
) -> Vec<f64> {
    let m = h_hat.nrows;
    let y_hat = eval_forward_row_major(x_rm, n_ens, p, h_hat);
    let mut res_var = vec![0.0; m];
    for i in 0..m {
        let mut mean = 0.0;
        for s in 0..n_ens {
            mean += y_rm[s * m + i] - y_hat[s * m + i];
        }
        mean /= n_ens as f64;
        let mut ss = 0.0;
        for s in 0..n_ens {
            let d = (y_rm[s * m + i] - y_hat[s * m + i]) - mean;
            ss += d * d;
        }
        res_var[i] = ss / ((n_ens - 1) as f64);
    }
    res_var
}

/// Build the Stage 4 CG right-hand side `H^T Lambda_{eps+r} (d + E - Y^T)` in
/// row-major `(p, n_ens)` layout (realisations along columns).
fn build_stage4_rhs(
    ht: &CsrMatrix,
    prec: &ObsPrecisionTerm,
    obs: &[f64],
    pert_m_by_n: &[f64],
    y_rm_n_by_m: &[f64],
    p: usize,
    m: usize,
    n_ens: usize,
) -> Vec<f64> {
    // 1. Innovation Delta_D = d * 1^T + E - Y^T, stored in (m, n_ens) row-major.
    let mut innov = vec![0.0; m * n_ens];
    for i in 0..m {
        for s in 0..n_ens {
            innov[i * n_ens + s] = obs[i] + pert_m_by_n[i * n_ens + s] - y_rm_n_by_m[s * m + i];
        }
    }

    // 2. Apply observation precision: W = Lambda_{eps+r} * Delta_D  (m, n_ens).
    let mut weighted = vec![0.0; m * n_ens];
    match prec {
        ObsPrecisionTerm::Diagonal(inv_d) => {
            for i in 0..m {
                let d_i = inv_d[i];
                for s in 0..n_ens {
                    weighted[i * n_ens + s] = d_i * innov[i * n_ens + s];
                }
            }
        }
        ObsPrecisionTerm::Dense { m: dm, data } => {
            debug_assert_eq!(*dm, m);
            for i in 0..m {
                for k in 0..m {
                    let a_ik = data[i * m + k];
                    for s in 0..n_ens {
                        weighted[i * n_ens + s] += a_ik * innov[k * n_ens + s];
                    }
                }
            }
        }
    }

    // 3. Project into parameter space: RHS = H^T * W  (p, n_ens) row-major.
    let mut rhs = vec![0.0; p * n_ens];
    for r in 0..p {
        for pos in ht.indptr[r]..ht.indptr[r + 1] {
            let col = ht.indices[pos] as usize;
            let val = ht.data[pos];
            for s in 0..n_ens {
                rhs[r * n_ens + s] += val * weighted[col * n_ens + s];
            }
        }
    }
    rhs
}

/// Output diagnostics from one full 4-stage pure-Rust EnIF-MDA assimilation run.
struct EnifMdaRunOutput {
    /// Updated posterior ensemble in `(n_ens, p)` row-major layout.
    x_post_rm: Vec<f64>,
    /// Fitted Stage 2 precision `C_hat^T C_hat` as dense `(p, p)` row-major.
    fitted_prec_dense: Vec<f64>,
    /// First-step fitted Stage 3 operator `H_hat` as dense `(m, p)` row-major.
    fitted_h_first_dense: Vec<f64>,
    /// Whether every CG solve across all MDA steps converged for all realisations.
    all_cg_converged: bool,
}

/// Execute the complete 4-stage pure-Rust EnIF-MDA pipeline on a linear forward model.
#[allow(clippy::too_many_arguments)]
fn run_full_enif_mda(
    nx: usize,
    ny: usize,
    hops: usize,
    x_prior_rm: &[f64],
    n_ens: usize,
    h_true: &CsrMatrix,
    obs: &[f64],
    r_cov: &ObsCovariance,
    alphas: &[f64],
    step_perts: &[Vec<f64>],
    backend: CgBackend,
) -> EnifMdaRunOutput {
    let p = nx * ny;
    let m = h_true.nrows;

    // --- Stage 1: k-hop lower-triangular Cartesian grid sparsity ---
    let (c_ptr, c_idx) = build_grid_lower_csr(nx, ny, 1, hops).unwrap();

    // --- Stage 2: Sparse reverse-Cholesky prior precision estimation ---
    // Input layout: (n_ens, p) row-major (realisations along rows).
    let c_data = fit_cholesky_factor_csr(x_prior_rm, n_ens, p, &c_ptr, &c_idx).unwrap();
    let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_data).unwrap();
    let fitted_prec_dense = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);

    let prior_factor =
        LowerTriangularFactor::from_csr(CsrMatrix::from_raw(p, p, &c_ptr, &c_idx, &c_data).unwrap())
            .unwrap();
    let prior_prec = CsrMatrix::from_raw(p, p, &px_ptr, &px_idx, &px_dat).unwrap();

    let reg_cfg = SparseRegressionConfig::default();
    let cg_cfg = CgConfig {
        rtol: 1e-9,
        atol: 0.0,
        maxiter: 500,
    };

    let mut x_cur = x_prior_rm.to_vec();
    let mut terms: Vec<ObservationTerm> = Vec::with_capacity(alphas.len());
    let mut fitted_h_first_dense = Vec::new();
    let mut all_cg_converged = true;

    for (step, (&alpha, pert)) in alphas.iter().zip(step_perts).enumerate() {
        // Forward model evaluation: Y = X H_true^T in (n_ens, m) row-major layout.
        let y_cur = eval_forward_row_major(&x_cur, n_ens, p, h_true);

        // --- Stage 3: Boosted sparse linearisation of forward operator ---
        let h_res = linear_boost_ic_regression(&x_cur, &y_cur, n_ens, p, m, reg_cfg).unwrap();
        if step == 0 {
            fitted_h_first_dense =
                csr_to_dense(m, p, &h_res.indptr, &h_res.indices, &h_res.data);
        }
        let h_hat = CsrMatrix::from_raw(m, p, &h_res.indptr, &h_res.indices, &h_res.data).unwrap();
        let ht_hat = h_hat.transpose();
        let res_var = compute_residual_variance(&x_cur, &y_cur, n_ens, p, &h_hat);

        // Build and accumulate observation precision term for step l.
        let prec = r_cov.step_precision_term(alpha, &res_var);
        let rhs = build_stage4_rhs(&ht_hat, &prec, obs, pert, &y_cur, p, m, n_ens);
        terms.push(ObservationTerm {
            h: h_hat,
            ht: ht_hat,
            prec,
        });

        // --- Stage 4: Accumulated multi-RHS Block-CG transport ---
        // RHS and solution have shape (p, n_ens) row-major (realisations along columns).
        let cg_out = match backend {
            CgBackend::PriorCholesky => {
                solve_cholesky_precond_multi_rhs_cg(&prior_factor, &terms, &rhs, p, n_ens, cg_cfg)
                    .unwrap()
            }
            CgBackend::ExplicitJacobi => {
                solve_jacobi_multi_rhs_cg(&prior_prec, &terms, &rhs, p, n_ens, cg_cfg).unwrap()
            }
        };
        all_cg_converged &= cg_out.converged.iter().all(|&c| c);

        // Transpose increment from (p, n_ens) back into (n_ens, p) row-major ensemble.
        for s in 0..n_ens {
            for r in 0..p {
                x_cur[s * p + r] += cg_out.solution[r * n_ens + s];
            }
        }
    }

    EnifMdaRunOutput {
        x_post_rm: x_cur,
        fitted_prec_dense,
        fitted_h_first_dense,
        all_cg_converged,
    }
}

fn rel_frob_error(approx: &[f64], truth: &[f64]) -> f64 {
    let diff = approx
        .iter()
        .zip(truth)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm = truth.iter().map(|b| b * b).sum::<f64>().sqrt();
    diff / norm.max(1e-12)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 1 (Exact Finite-N Perturbed Multi-Realisation EnIF-MDA Telescoping)**
    ///
    /// For any valid MDA schedule (`sum_l 1/alpha_l == 1`), nonzero prior mean,
    /// arbitrary per-step perturbations `E_l`, and either diagonal or dense SPD `R`,
    /// the multi-step EnIF-MDA ensemble `X^(L)` satisfies the exact algebraic
    /// telescoping identity (Lunde, 2026, App. F):
    ///
    /// `(Lambda_x + H^T R^{-1} H) X^(L) = Lambda_x X^(0) + H^T R^{-1} (d 1^T + sum_l E_l / alpha_l)`
    ///
    /// simultaneously across all realisations and identically under both
    /// factorised prior-Cholesky PCG and explicit `C^T C` Jacobi CG.
    #[test]
    fn prop_perturbed_enif_mda_exact_multi_realisation_telescoping(
        seed in 1u64..100_000,
        nx in 2usize..=4,
        ny in 2usize..=3,
        m in 3usize..=9,
        n_ens in 4usize..=14,
        use_dense_r in any::<bool>(),
        raw_weights in prop::collection::vec(0.5f64..12.0f64, 2..=4),
    ) {
        let p = nx * ny;
        let alphas = normalize_alphas(&raw_weights);
        let mut rng = StdRng::seed_from_u64(seed);

        let (c_ptr, c_idx, c_dat) = build_grid_true_cholesky_factor(nx, ny, 2, &mut rng);
        let c_csr = CsrMatrix::from_raw(p, p, &c_ptr, &c_idx, &c_dat).unwrap();
        let factor = LowerTriangularFactor::from_csr(c_csr).unwrap();
        let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_dat).unwrap();
        let prec_x = CsrMatrix::from_raw(p, p, &px_ptr, &px_idx, &px_dat).unwrap();
        let prec_x_dense = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);

        let h_csr = build_sparse_linear_operator(m, p, &mut rng);
        let ht_csr = h_csr.transpose();
        let h_dense = csr_to_dense(
            m,
            p,
            &h_csr.indptr.iter().map(|&v| v as i64).collect::<Vec<_>>(),
            &h_csr.indices,
            &h_csr.data,
        );

        let r_cov = if use_dense_r {
            build_correlated_obs_covariance(m, &mut rng)
        } else {
            ObsCovariance::Diagonal((0..m).map(|_| rng.gen_range(0.2f64..1.5f64)).collect())
        };
        let r_dense = r_cov.to_dense_row_major();

        let mu0: Vec<f64> = (0..p).map(|_| rng.gen_range(-2.0f64..2.0f64)).collect();
        let x0_rm = sample_prior_from_reverse_cholesky(
            p, n_ens, &mu0, &c_ptr, &c_idx, &c_dat, &mut rng,
        );
        let obs: Vec<f64> = (0..m).map(|_| rng.gen_range(-3.0f64..3.0f64)).collect();
        let step_perts: Vec<Vec<f64>> = alphas
            .iter()
            .map(|&a| r_cov.sample_perturbations(a, n_ens, &mut rng))
            .collect();

        let cg_cfg = CgConfig {
            rtol: 1e-11,
            atol: 0.0,
            maxiter: 500,
        };
        let zero_res = vec![0.0; m];

        // Run multi-step perturbed EnIF-MDA with both CG backends.
        let mut x_chol = x0_rm.clone();
        let mut x_jac = x0_rm.clone();
        let mut terms: Vec<ObservationTerm> = Vec::with_capacity(alphas.len());
        for (&alpha, pert) in alphas.iter().zip(&step_perts) {
            let y_chol = eval_forward_row_major(&x_chol, n_ens, p, &h_csr);
            let y_jac = eval_forward_row_major(&x_jac, n_ens, p, &h_csr);
            let prec = r_cov.step_precision_term(alpha, &zero_res);
            let rhs_chol = build_stage4_rhs(&ht_csr, &prec, &obs, pert, &y_chol, p, m, n_ens);
            let rhs_jac = build_stage4_rhs(&ht_csr, &prec, &obs, pert, &y_jac, p, m, n_ens);
            terms.push(ObservationTerm {
                h: h_csr.clone(),
                ht: ht_csr.clone(),
                prec,
            });

            let out_c = solve_cholesky_precond_multi_rhs_cg(&factor, &terms, &rhs_chol, p, n_ens, cg_cfg)
                .unwrap();
            let out_j = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &rhs_jac, p, n_ens, cg_cfg)
                .unwrap();
            prop_assert!(out_c.converged.iter().all(|&c| c));
            prop_assert!(out_j.converged.iter().all(|&c| c));

            for s in 0..n_ens {
                for r in 0..p {
                    x_chol[s * p + r] += out_c.solution[r * n_ens + s];
                    x_jac[s * p + r] += out_j.solution[r * n_ens + s];
                }
            }
        }

        // Compute exact closed-form telescoping target for all N realisations simultaneously.
        let mut d_eff = vec![0.0; m * n_ens];
        for i in 0..m {
            for s in 0..n_ens {
                let mut e_acc = 0.0;
                for (&alpha, pert) in alphas.iter().zip(&step_perts) {
                    e_acc += pert[i * n_ens + s] / alpha;
                }
                d_eff[i * n_ens + s] = obs[i] + e_acc;
            }
        }
        let r_inv_d = dense_spd_solve(m, n_ens, &r_dense, &d_eff);
        let r_inv_h = dense_spd_solve(m, p, &r_dense, &h_dense);

        let mut lhs = prec_x_dense.clone();
        for i in 0..p {
            for j in 0..p {
                let mut acc = 0.0;
                for k in 0..m {
                    acc += h_dense[k * p + i] * r_inv_h[k * p + j];
                }
                lhs[i * p + j] += acc;
            }
        }

        let mut rhs_exact = vec![0.0; p * n_ens];
        for r in 0..p {
            for s in 0..n_ens {
                let mut acc = 0.0;
                for k in 0..p {
                    acc += prec_x_dense[r * p + k] * x0_rm[s * p + k];
                }
                for i in 0..m {
                    acc += h_dense[i * p + r] * r_inv_d[i * n_ens + s];
                }
                rhs_exact[r * n_ens + s] = acc;
            }
        }
        let x_exact_p_by_n = dense_spd_solve(p, n_ens, &lhs, &rhs_exact);

        for s in 0..n_ens {
            let mut err_c = 0.0;
            let mut err_j = 0.0;
            let mut err_cj = 0.0;
            let mut norm = 0.0;
            for r in 0..p {
                let ex = x_exact_p_by_n[r * n_ens + s];
                let xc = x_chol[s * p + r];
                let xj = x_jac[s * p + r];
                err_c += (xc - ex).powi(2);
                err_j += (xj - ex).powi(2);
                err_cj += (xc - xj).powi(2);
                norm += ex * ex;
            }
            let scale = 1.0 + norm.sqrt();
            prop_assert!(err_c.sqrt() <= 1e-8 * scale);
            prop_assert!(err_j.sqrt() <= 1e-8 * scale);
            prop_assert!(err_cj.sqrt() <= 1e-8 * scale);
        }
    }
}

/// **End-to-End Test (Multi-N Gaussian KL Convergence for Diagonal and Correlated R)**
///
/// Runs the complete 4-stage pure-Rust EnIF-MDA pipeline across increasing
/// ensemble sizes `N in {128, 512, 2048}` on a 3x3 2-hop GMRF linear-Gaussian
/// problem with a geometric MDA schedule `[15.0, 7.5, 3.75, 1.875]`, verifying:
///
/// 1. Exact Gaussian KL divergence `D_KL(P_exact || Q_N)` decreases strictly
///    with `N` and reaches a tight bound at `N = 2048`.
/// 2. Stage 2 prior precision error (`C_hat^T C_hat`) shrinks monotonically
///    with `N`, and Stage 3 recovers the noiseless sparse linear operator
///    `H_true` down to `O(tol)`.
/// 3. Both Stage 4 CG backends (prior-Cholesky PCG and explicit `C^T C` Jacobi
///    CG) produce matching posterior ensembles.
#[test]
fn end_to_end_enif_mda_converges_in_kl_diagonal_and_dense_r() {
    let (nx, ny, hops) = (3usize, 3usize, 2usize);
    let p = nx * ny;
    let m = 6usize;
    let alphas = normalize_alphas(&[15.0, 7.5, 3.75, 1.875]);
    let ensemble_sizes = [128usize, 512usize, 2048usize];

    for use_dense_r in [false, true] {
        let mut rng_model = StdRng::seed_from_u64(if use_dense_r { 2026_02 } else { 2026_01 });
        let (c_ptr, c_idx, c_dat) = build_grid_true_cholesky_factor(nx, ny, hops, &mut rng_model);
        let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_dat).unwrap();
        let true_prec_dense = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);
        let true_prior_cov = dense_spd_inverse(p, &true_prec_dense);

        let h_true = build_sparse_linear_operator(m, p, &mut rng_model);
        let h_true_dense = csr_to_dense(
            m,
            p,
            &h_true.indptr.iter().map(|&v| v as i64).collect::<Vec<_>>(),
            &h_true.indices,
            &h_true.data,
        );
        let r_cov = if use_dense_r {
            build_correlated_obs_covariance(m, &mut rng_model)
        } else {
            ObsCovariance::Diagonal((0..m).map(|_| rng_model.gen_range(0.3f64..0.7f64)).collect())
        };
        let r_dense = r_cov.to_dense_row_major();

        let mu0: Vec<f64> = (0..p).map(|_| rng_model.gen_range(-1.5f64..1.5f64)).collect();
        let x_true =
            sample_prior_from_reverse_cholesky(p, 1, &mu0, &c_ptr, &c_idx, &c_dat, &mut rng_model);
        let y_true = eval_forward_row_major(&x_true, 1, p, &h_true);
        let eps = r_cov.sample_perturbations(1.0, 1, &mut rng_model);
        let obs: Vec<f64> = y_true.iter().zip(&eps).map(|(y, e)| y + e).collect();

        let (exact_mean, exact_cov) = exact_gaussian_posterior_from_precision(
            p,
            m,
            &mu0,
            &true_prec_dense,
            &h_true_dense,
            &r_dense,
            &obs,
        );
        let prior_kl =
            gaussian_kl_diagnostics(p, &exact_mean, &exact_cov, &mu0, &true_prior_cov);

        let mut kl_history = Vec::with_capacity(ensemble_sizes.len());
        let mut prec_err_history = Vec::with_capacity(ensemble_sizes.len());
        let mut h_err_history = Vec::with_capacity(ensemble_sizes.len());

        for (idx_n, &n_ens) in ensemble_sizes.iter().enumerate() {
            let mut rng_run = StdRng::seed_from_u64(
                90_000 + (use_dense_r as u64) * 1000 + (idx_n as u64) * 37,
            );
            let x_prior = sample_prior_from_reverse_cholesky(
                p, n_ens, &mu0, &c_ptr, &c_idx, &c_dat, &mut rng_run,
            );
            let step_perts: Vec<Vec<f64>> = alphas
                .iter()
                .map(|&a| r_cov.sample_perturbations(a, n_ens, &mut rng_run))
                .collect();

            let out = run_full_enif_mda(
                nx,
                ny,
                hops,
                &x_prior,
                n_ens,
                &h_true,
                &obs,
                &r_cov,
                &alphas,
                &step_perts,
                CgBackend::PriorCholesky,
            );
            assert!(
                out.all_cg_converged,
                "CG failed to converge for dense_r={use_dense_r}, n_ens={n_ens}"
            );

            // At N = 512, also confirm exact parity with explicit C^T C Jacobi CG.
            if n_ens == 512 {
                let out_jac = run_full_enif_mda(
                    nx,
                    ny,
                    hops,
                    &x_prior,
                    n_ens,
                    &h_true,
                    &obs,
                    &r_cov,
                    &alphas,
                    &step_perts,
                    CgBackend::ExplicitJacobi,
                );
                assert!(out_jac.all_cg_converged);
                let parity_err = rel_frob_error(&out.x_post_rm, &out_jac.x_post_rm);
                assert!(
                    parity_err < 1e-7,
                    "Cholesky PCG vs Jacobi CG mismatch ({parity_err:.3e}) for dense_r={use_dense_r}"
                );
            }

            let (post_mean, post_cov) = ensemble_mean_and_cov(&out.x_post_rm, n_ens, p);
            let kl = gaussian_kl_diagnostics(p, &exact_mean, &exact_cov, &post_mean, &post_cov);
            let prec_err = rel_frob_error(&out.fitted_prec_dense, &true_prec_dense);
            let h_err = rel_frob_error(&out.fitted_h_first_dense, &h_true_dense);

            kl_history.push(kl);
            prec_err_history.push(prec_err);
            h_err_history.push(h_err);
        }

        // Strict monotonic decay in KL divergence and Stage 2 precision error.
        for w in kl_history.windows(2) {
            assert!(
                w[1].kl_total < w[0].kl_total,
                "KL did not decrease (dense_r={use_dense_r}): {:.4e} -> {:.4e}",
                w[0].kl_total,
                w[1].kl_total
            );
        }
        for w in prec_err_history.windows(2) {
            assert!(
                w[1] < w[0],
                "Stage 2 precision error did not decrease (dense_r={use_dense_r}): {:.4e} -> {:.4e}",
                w[0],
                w[1]
            );
        }
        // On a noiseless sparse linear forward map, Stage 3 recovers H_true down to O(tol).
        for (&n_ens, &h_err) in ensemble_sizes.iter().zip(&h_err_history) {
            assert!(
                h_err < 1e-4,
                "Stage 3 H error too large (dense_r={use_dense_r}, n_ens={n_ens}): {h_err:.4e}"
            );
        }

        let final_kl = kl_history.last().unwrap();
        assert!(
            final_kl.kl_per_state < 0.015,
            "final per-state KL too large (dense_r={use_dense_r}): {:?}",
            final_kl
        );
        assert!(
            final_kl.kl_mean_per_state < 0.005,
            "final mean KL too large (dense_r={use_dense_r}): {:?}",
            final_kl
        );
        assert!(
            final_kl.kl_cov_per_state < 0.012,
            "final covariance KL too large (dense_r={use_dense_r}): {:?}",
            final_kl
        );
        assert!(
            final_kl.mean_rel_err < 0.04 && final_kl.cov_rel_err < 0.08,
            "final posterior moment errors too large (dense_r={use_dense_r}): {:?}",
            final_kl
        );
        assert!(
            final_kl.kl_total < 0.05 * prior_kl.kl_total,
            "posterior KL ({:.4e}) did not strongly improve on prior KL ({:.4e})",
            final_kl.kl_total,
            prior_kl.kl_total
        );
        assert!(
            *prec_err_history.last().unwrap() < 0.12,
            "Stage 2 precision error too large (dense_r={use_dense_r}): prec={:?}",
            prec_err_history
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 6, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 2 (Randomized End-to-End Linear-Gaussian Posterior Consistency)**
    ///
    /// Across randomly generated `k`-hop GMRF priors, sparse linear observation
    /// operators, diagonal or correlated `R`, and arbitrary MDA schedules, the
    /// full 4-stage EnIF-MDA pipeline at `N = 1000` achieves small per-state
    /// Gaussian KL divergence against the exact Bayesian posterior.
    #[test]
    fn prop_end_to_end_enif_mda_random_linear_gaussian_kl_bounded(
        seed in 1u64..100_000,
        ny in 2usize..=3,
        hops in 1usize..=2,
        m in 4usize..=7,
        use_dense_r in any::<bool>(),
        raw_weights in prop::collection::vec(1.0f64..10.0f64, 2..=4),
    ) {
        let nx = 3usize;
        let p = nx * ny;
        let n_ens = 1000usize;
        let alphas = normalize_alphas(&raw_weights);
        let mut rng = StdRng::seed_from_u64(seed);

        let (c_ptr, c_idx, c_dat) = build_grid_true_cholesky_factor(nx, ny, hops, &mut rng);
        let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_dat).unwrap();
        let true_prec_dense = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);

        let h_true = build_sparse_linear_operator(m, p, &mut rng);
        let h_true_dense = csr_to_dense(
            m,
            p,
            &h_true.indptr.iter().map(|&v| v as i64).collect::<Vec<_>>(),
            &h_true.indices,
            &h_true.data,
        );
        let r_cov = if use_dense_r {
            build_correlated_obs_covariance(m, &mut rng)
        } else {
            ObsCovariance::Diagonal((0..m).map(|_| rng.gen_range(0.3f64..0.8f64)).collect())
        };
        let r_dense = r_cov.to_dense_row_major();

        let mu0: Vec<f64> = (0..p).map(|_| rng.gen_range(-1.5f64..1.5f64)).collect();
        let x_true =
            sample_prior_from_reverse_cholesky(p, 1, &mu0, &c_ptr, &c_idx, &c_dat, &mut rng);
        let y_true = eval_forward_row_major(&x_true, 1, p, &h_true);
        let eps = r_cov.sample_perturbations(1.0, 1, &mut rng);
        let obs: Vec<f64> = y_true.iter().zip(&eps).map(|(y, e)| y + e).collect();

        let x_prior =
            sample_prior_from_reverse_cholesky(p, n_ens, &mu0, &c_ptr, &c_idx, &c_dat, &mut rng);
        let step_perts: Vec<Vec<f64>> = alphas
            .iter()
            .map(|&a| r_cov.sample_perturbations(a, n_ens, &mut rng))
            .collect();

        let out = run_full_enif_mda(
            nx,
            ny,
            hops,
            &x_prior,
            n_ens,
            &h_true,
            &obs,
            &r_cov,
            &alphas,
            &step_perts,
            CgBackend::PriorCholesky,
        );
        prop_assert!(out.all_cg_converged);

        let (exact_mean, exact_cov) = exact_gaussian_posterior_from_precision(
            p,
            m,
            &mu0,
            &true_prec_dense,
            &h_true_dense,
            &r_dense,
            &obs,
        );
        let (post_mean, post_cov) = ensemble_mean_and_cov(&out.x_post_rm, n_ens, p);
        let kl = gaussian_kl_diagnostics(p, &exact_mean, &exact_cov, &post_mean, &post_cov);

        // At p <= 9 and N = 1000, the pure Monte Carlo expectation is (p + 3)/(4 N) <= 0.003.
        prop_assert!(
            kl.kl_per_state < 0.04
                && kl.kl_mean_per_state < 0.015
                && kl.kl_cov_per_state < 0.03,
            "per-state KL exceeded bound: {:?}",
            kl
        );
        prop_assert!(
            kl.mean_rel_err < 0.12 && kl.cov_rel_err < 0.22,
            "posterior moment error exceeded bound: {:?}",
            kl
        );
    }
}

/// Sanity check for the exact Gaussian posterior and KL divergence test helpers.
#[test]
fn gaussian_kl_oracle_matches_closed_form_identities() {
    // 1. Self-KL is identically zero, and 1D KL matches the scalar formula.
    let self_kl = gaussian_kl_diagnostics(1, &[2.5], &[1.7], &[2.5], &[1.7]);
    assert!(self_kl.kl_total.abs() < 1e-14);

    let (mu_p, var_p, mu_q, var_q) = (1.25f64, 0.8f64, -0.4f64, 1.9f64);
    let expected_1d =
        0.5 * (var_p / var_q + (mu_q - mu_p).powi(2) / var_q - 1.0 + (var_q / var_p).ln());
    let got_1d = gaussian_kl_diagnostics(1, &[mu_p], &[var_p], &[mu_q], &[var_q]);
    assert!((got_1d.kl_total - expected_1d).abs() < 1e-13);

    // 2. Information-form posterior matches covariance-form Kalman update.
    let mut rng = StdRng::seed_from_u64(42);
    let (nx, ny) = (2usize, 2usize);
    let p = nx * ny;
    let m = 3usize;
    let (c_ptr, c_idx, c_dat) = build_grid_true_cholesky_factor(nx, ny, 1, &mut rng);
    let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_dat).unwrap();
    let prec_x = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);
    let cov_x = dense_spd_inverse(p, &prec_x);
    let h = build_sparse_linear_operator(m, p, &mut rng);
    let h_dense = csr_to_dense(
        m,
        p,
        &h.indptr.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &h.indices,
        &h.data,
    );
    let r_dense = build_correlated_obs_covariance(m, &mut rng).to_dense_row_major();
    let mu0 = vec![0.4, -0.9, 1.1, -0.2];
    let obs = vec![0.7, -0.5, 1.3];

    let (post_mean_info, post_cov_info) =
        exact_gaussian_posterior_from_precision(p, m, &mu0, &prec_x, &h_dense, &r_dense, &obs);

    // Covariance form: S = H Sigma_x H^T + R, K = Sigma_x H^T S^{-1},
    // Sigma_post = Sigma_x - K H Sigma_x, mu_post = mu_0 + K (d - H mu_0).
    let mut ph_t = vec![0.0; p * m];
    for i in 0..p {
        for j in 0..m {
            ph_t[i * m + j] = (0..p).map(|k| cov_x[i * p + k] * h_dense[j * p + k]).sum();
        }
    }
    let mut s_mat = r_dense.clone();
    for i in 0..m {
        for j in 0..m {
            s_mat[i * m + j] += (0..p).map(|k| h_dense[i * p + k] * ph_t[k * m + j]).sum::<f64>();
        }
    }
    let mut h_cov_x = vec![0.0; m * p];
    for i in 0..m {
        for j in 0..p {
            h_cov_x[i * p + j] = ph_t[j * m + i];
        }
    }
    let s_inv_h_cov_x = dense_spd_solve(m, p, &s_mat, &h_cov_x);
    let mut post_cov_kalman = cov_x.clone();
    for i in 0..p {
        for j in 0..p {
            post_cov_kalman[i * p + j] -=
                (0..m).map(|k| ph_t[i * m + k] * s_inv_h_cov_x[k * p + j]).sum::<f64>();
        }
    }
    let innov: Vec<f64> = (0..m)
        .map(|i| obs[i] - (0..p).map(|j| h_dense[i * p + j] * mu0[j]).sum::<f64>())
        .collect();
    let s_inv_innov = dense_spd_solve(m, 1, &s_mat, &innov);
    let post_mean_kalman: Vec<f64> = (0..p)
        .map(|i| mu0[i] + (0..m).map(|k| ph_t[i * m + k] * s_inv_innov[k]).sum::<f64>())
        .collect();

    assert!(rel_frob_error(&post_mean_info, &post_mean_kalman) < 1e-12);
    assert!(rel_frob_error(&post_cov_info, &post_cov_kalman) < 1e-12);
}
