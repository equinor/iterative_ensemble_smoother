//! End-to-end pure-Rust EnIF-MDA example on a linear-Gaussian 2D GMRF benchmark.
//!
//! Demonstrates how to compose all four stages of `enif_rs` without Python:
//!
//! 1. Stage 1 ([`enif_rs::build_grid_lower_csr`]): construct the $k$-hop
//!    lower-triangular sparsity pattern of a 2D Cartesian grid.
//! 2. Stage 2 ([`enif_rs::fit_cholesky_factor_csr`],
//!    [`enif_rs::LowerTriangularFactor::from_csr`]): estimate the sparse
//!    reverse-Cholesky prior precision factor `C` (`Lambda_x = C^T C`) from a
//!    row-major `(n_ens, p)` prior ensemble.
//! 3. Stage 3 ([`enif_rs::linear_boost_ic_regression`]): fit the sparse
//!    linearised forward operator `H_l` (`m x p`) and per-observation residual
//!    variance `C_{r,l}` at each MDA step.
//! 4. Stage 4 ([`enif_rs::solve_cholesky_precond_multi_rhs_cg`]): solve the
//!    accumulated multi-RHS posterior precision system with row-major
//!    `(p, n_ens)` right-hand sides and update the ensemble.
//!
//! Run with:
//!
//! ```sh
//! cargo run --release --example linear_gaussian_enif_mda
//! ```

#![forbid(unsafe_code)]

use enif_rs::{
    build_grid_lower_csr, fit_cholesky_factor_csr, linear_boost_ic_regression,
    solve_cholesky_precond_multi_rhs_cg, sparse_ct_c, CgConfig, CsrMatrix, LowerTriangularFactor,
    ObsPrecisionTerm, ObservationTerm, SparseRegressionConfig,
};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt;
use faer::{Mat, Par};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

fn main() {
    let (nx, ny, hops) = (3usize, 3usize, 2usize);
    let p = nx * ny;
    let m = 6usize;
    let alphas = normalize_alphas(&[15.0, 7.5, 3.75, 1.875]);

    // 1. Define a synthetic linear-Gaussian ground truth whose true prior
    //    reverse-Cholesky factor C_true matches the 2-hop grid sparsity pattern.
    let mut rng_model = StdRng::seed_from_u64(2026);
    let (c_ptr, c_idx, c_true_dat) = build_true_grid_cholesky(nx, ny, hops, &mut rng_model);
    let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_true_dat).unwrap();
    let true_prec = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);
    let true_prior_cov = dense_spd_inverse(p, &true_prec);

    let h_true = build_sparse_operator(m, p, &mut rng_model);
    let h_true_dense = csr_to_dense(
        m,
        p,
        &h_true.indptr.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &h_true.indices,
        &h_true.data,
    );
    let obs_var: Vec<f64> = (0..m).map(|_| rng_model.gen_range(0.3f64..0.7f64)).collect();
    let r_dense = diag_to_dense(&obs_var);

    let mu0: Vec<f64> = (0..p).map(|_| rng_model.gen_range(-1.5f64..1.5f64)).collect();
    let x_true =
        sample_prior(p, 1, &mu0, &c_ptr, &c_idx, &c_true_dat, &mut rng_model);
    let y_true = eval_forward(&x_true, 1, p, &h_true);
    let obs: Vec<f64> = y_true
        .iter()
        .zip(&obs_var)
        .map(|(&y, &v)| y + v.sqrt() * rng_model.sample::<f64, _>(StandardNormal))
        .collect();

    // 2. Analytic Gaussian Bayesian posterior N(mu_post, cov_post).
    let (exact_mean, exact_cov) = exact_gaussian_posterior(
        p,
        m,
        &mu0,
        &true_prec,
        &h_true_dense,
        &r_dense,
        &obs,
    );
    let (prior_kl_total, _, _) =
        gaussian_kl(p, &exact_mean, &exact_cov, &mu0, &true_prior_cov);

    println!("Linear-Gaussian 2D GMRF EnIF-MDA convergence (p={p}, m={m}, steps={})", alphas.len());
    println!("Prior-to-posterior KL per state: {:.5}", prior_kl_total / (p as f64));
    println!(
        "{:>6}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>8}",
        "N", "KL/p", "KL_mean/p", "KL_cov/p", "mean_rel", "cov_rel", "prec_rel", "avg_cg"
    );

    // 3. Run full 4-stage EnIF-MDA across increasing ensemble sizes.
    for &n_ens in &[128usize, 512, 2048, 8192] {
        let mut rng_run = StdRng::seed_from_u64(10_000 + n_ens as u64);
        let x_prior = sample_prior(p, n_ens, &mu0, &c_ptr, &c_idx, &c_true_dat, &mut rng_run);

        let (x_post, fitted_prec, avg_cg) = run_enif_mda_example(
            nx,
            ny,
            hops,
            &x_prior,
            n_ens,
            &h_true,
            &obs,
            &obs_var,
            &alphas,
            &mut rng_run,
        );

        let (post_mean, post_cov) = ensemble_mean_and_cov(&x_post, n_ens, p);
        let (kl_total, kl_mean, kl_cov) =
            gaussian_kl(p, &exact_mean, &exact_cov, &post_mean, &post_cov);
        let mean_rel = rel_l2(&post_mean, &exact_mean);
        let cov_rel = rel_l2(&post_cov, &exact_cov);
        let prec_rel = rel_l2(&fitted_prec, &true_prec);

        println!(
            "{:>6}  {:>10.5}  {:>10.5}  {:>10.5}  {:>10.5}  {:>10.5}  {:>10.5}  {:>8.2}",
            n_ens,
            kl_total / (p as f64),
            kl_mean / (p as f64),
            kl_cov / (p as f64),
            mean_rel,
            cov_rel,
            prec_rel,
            avg_cg
        );
    }
}

/// Complete 4-stage pure-Rust EnIF-MDA assimilation loop.
///
/// Layout summary:
/// - `x_prior_rm` has shape `(n_ens, p)` in row-major order (realisations along rows),
///   which matches Stages 2 and 3 directly.
/// - Stage 4 Block-CG takes `rhs` and returns `solution` in `(p, n_ens)` row-major
///   order (realisations along columns).
#[allow(clippy::too_many_arguments)]
fn run_enif_mda_example(
    nx: usize,
    ny: usize,
    hops: usize,
    x_prior_rm: &[f64],
    n_ens: usize,
    h_true: &CsrMatrix,
    obs: &[f64],
    obs_var: &[f64],
    alphas: &[f64],
    rng: &mut StdRng,
) -> (Vec<f64>, Vec<f64>, f64) {
    let p = nx * ny;
    let m = h_true.nrows;

    // Stage 1: build the k-hop lower-triangular Cartesian grid sparsity pattern.
    let (c_ptr, c_idx) = build_grid_lower_csr(nx, ny, 1, hops).unwrap();

    // Stage 2: fit the sparse reverse-Cholesky prior precision factor C.
    // Keeping C factorised avoids fill-in in C^T C and unlocks exact prior-Cholesky PCG.
    let c_data = fit_cholesky_factor_csr(x_prior_rm, n_ens, p, &c_ptr, &c_idx).unwrap();
    let prior_factor =
        LowerTriangularFactor::from_csr(CsrMatrix::from_raw(p, p, &c_ptr, &c_idx, &c_data).unwrap())
            .unwrap();

    // Materialise C^T C only for reporting the Stage 2 diagnostic error in this example.
    let (px_ptr, px_idx, px_dat) = sparse_ct_c(p, &c_ptr, &c_idx, &c_data).unwrap();
    let fitted_prec = csr_to_dense(p, p, &px_ptr, &px_idx, &px_dat);

    let reg_cfg = SparseRegressionConfig::default();
    let cg_cfg = CgConfig {
        rtol: 1e-7,
        atol: 0.0,
        maxiter: 500,
    };

    let mut x_cur = x_prior_rm.to_vec();
    let mut terms: Vec<ObservationTerm> = Vec::with_capacity(alphas.len());
    let mut cg_iters_sum = 0usize;
    let mut cg_iters_count = 0usize;

    for &alpha in alphas {
        // Evaluate the forward model on the current ensemble: Y has shape (n_ens, m).
        let y_cur = eval_forward(&x_cur, n_ens, p, h_true);

        // Stage 3: fit the sparse linearised observation operator H_l (m x p)
        // and estimate its per-observation linearisation residual variance C_{r,l}.
        let h_res = linear_boost_ic_regression(&x_cur, &y_cur, n_ens, p, m, reg_cfg).unwrap();
        let h_hat = CsrMatrix::from_raw(m, p, &h_res.indptr, &h_res.indices, &h_res.data).unwrap();
        let ht_hat = h_hat.transpose();
        let res_var = residual_variance(&x_cur, &y_cur, n_ens, p, &h_hat);

        // Diagonal step observation precision: (alpha * R + C_{r,l})^{-1}.
        let inv_diag: Vec<f64> = obs_var
            .iter()
            .zip(&res_var)
            .map(|(&rv, &cr)| 1.0 / (alpha * rv + cr))
            .collect();

        // Draw observation perturbations E_l ~ N(0, alpha * R) and assemble
        // RHS = H_l^T (alpha * R + C_{r,l})^{-1} (d + E_l - Y^T) in (p, n_ens) layout.
        let mut weighted_innov = vec![0.0; m * n_ens];
        for i in 0..m {
            let pert_sd = (alpha * obs_var[i]).sqrt();
            let prec_i = inv_diag[i];
            for s in 0..n_ens {
                let pert = pert_sd * rng.sample::<f64, _>(StandardNormal);
                weighted_innov[i * n_ens + s] = prec_i * (obs[i] + pert - y_cur[s * m + i]);
            }
        }
        let mut rhs = vec![0.0; p * n_ens];
        for r in 0..p {
            for pos in ht_hat.indptr[r]..ht_hat.indptr[r + 1] {
                let col = ht_hat.indices[pos] as usize;
                let val = ht_hat.data[pos];
                for s in 0..n_ens {
                    rhs[r * n_ens + s] += val * weighted_innov[col * n_ens + s];
                }
            }
        }

        // Accumulate observation term and solve the Stage 4 Block-CG system.
        terms.push(ObservationTerm {
            h: h_hat,
            ht: ht_hat,
            prec: ObsPrecisionTerm::Diagonal(inv_diag),
        });
        let cg = solve_cholesky_precond_multi_rhs_cg(&prior_factor, &terms, &rhs, p, n_ens, cg_cfg)
            .unwrap();
        assert!(cg.converged.iter().all(|&c| c), "Block-CG failed to converge");
        cg_iters_sum += cg.iterations.iter().sum::<usize>();
        cg_iters_count += cg.iterations.len();

        // Apply increment Delta_X (p, n_ens) back onto the (n_ens, p) ensemble.
        for s in 0..n_ens {
            for r in 0..p {
                x_cur[s * p + r] += cg.solution[r * n_ens + s];
            }
        }
    }

    (x_cur, fitted_prec, (cg_iters_sum as f64) / (cg_iters_count as f64))
}

fn normalize_alphas(raw: &[f64]) -> Vec<f64> {
    let inv_sum: f64 = raw.iter().map(|&w| 1.0 / w).sum();
    raw.iter().map(|&w| w * inv_sum).collect()
}

fn build_true_grid_cholesky(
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
                let sgn = if rng.gen_bool(0.75) { -1.0 } else { 1.0 };
                data[pos] = sgn * scale * rng.gen_range(0.5f64..1.0f64);
            }
        }
    }
    (ptr, idx, data)
}

fn sample_prior(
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
                    diag = c_dat[pos];
                }
            }
            u[r] = sum / diag;
            x_rm[s * p + r] = mu0[r] + u[r];
        }
    }
    x_rm
}

fn build_sparse_operator(m: usize, p: usize, rng: &mut StdRng) -> CsrMatrix {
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
            indices.push(col as i32);
            data.push(sign * rng.gen_range(0.65f64..1.45f64));
        }
        indptr.push(indices.len() as i64);
    }
    CsrMatrix::from_raw(m, p, &indptr, &indices, &data).unwrap()
}

/// Evaluates the linear forward operator `y_s = h * x_s` for each ensemble member `s`
fn eval_forward(x_rm: &[f64], n_ens: usize, p: usize, h: &CsrMatrix) -> Vec<f64> {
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

fn residual_variance(
    x_rm: &[f64],
    y_rm: &[f64],
    n_ens: usize,
    p: usize,
    h_hat: &CsrMatrix,
) -> Vec<f64> {
    let m = h_hat.nrows;
    let y_hat = eval_forward(x_rm, n_ens, p, h_hat);
    let mut res_var = vec![0.0; m];
    for i in 0..m {
        let mean: f64 = (0..n_ens)
            .map(|s| y_rm[s * m + i] - y_hat[s * m + i])
            .sum::<f64>()
            / (n_ens as f64);
        let ss: f64 = (0..n_ens)
            .map(|s| ((y_rm[s * m + i] - y_hat[s * m + i]) - mean).powi(2))
            .sum();
        res_var[i] = ss / ((n_ens - 1) as f64);
    }
    res_var
}

fn csr_to_dense(nrows: usize, ncols: usize, ptr: &[i64], idx: &[i32], data: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        for pos in ptr[r] as usize..ptr[r + 1] as usize {
            out[r * ncols + idx[pos] as usize] += data[pos];
        }
    }
    out
}

fn diag_to_dense(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = v[i];
    }
    out
}

fn dense_cholesky_lower(n: usize, a_rm: &[f64]) -> Vec<f64> {
    let mut mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            mat[(i, j)] = 0.5 * (a_rm[i * n + j] + a_rm[j * n + i]);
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
    .expect("matrix must be SPD");
    let mut l_rm = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            l_rm[i * n + j] = mat[(i, j)];
        }
    }
    l_rm
}

fn dense_spd_solve(n: usize, k: usize, a_rm: &[f64], b_rm: &[f64]) -> Vec<f64> {
    let mut a_mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a_mat[(i, j)] = 0.5 * (a_rm[i * n + j] + a_rm[j * n + i]);
        }
    }
    let mut b_mat = Mat::<f64>::zeros(n, k);
    for i in 0..n {
        for j in 0..k {
            b_mat[(i, j)] = b_rm[i * k + j];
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

fn dense_spd_inverse(n: usize, a_rm: &[f64]) -> Vec<f64> {
    let eye = diag_to_dense(&vec![1.0; n]);
    let inv = dense_spd_solve(n, n, a_rm, &eye);
    let mut sym = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym[i * n + j] = 0.5 * (inv[i * n + j] + inv[j * n + i]);
        }
    }
    sym
}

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

fn exact_gaussian_posterior(
    p: usize,
    m: usize,
    mu0: &[f64],
    prior_prec: &[f64],
    h_rm: &[f64],
    r_cov: &[f64],
    obs: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let r_inv_h = dense_spd_solve(m, p, r_cov, h_rm);
    let mut post_prec = prior_prec.to_vec();
    for i in 0..p {
        for j in 0..p {
            post_prec[i * p + j] +=
                (0..m).map(|k| h_rm[k * p + i] * r_inv_h[k * p + j]).sum::<f64>();
        }
    }
    let post_cov = dense_spd_inverse(p, &post_prec);
    let innov: Vec<f64> = (0..m)
        .map(|i| obs[i] - (0..p).map(|j| h_rm[i * p + j] * mu0[j]).sum::<f64>())
        .collect();
    let r_inv_innov = dense_spd_solve(m, 1, r_cov, &innov);
    let rhs: Vec<f64> = (0..p)
        .map(|j| (0..m).map(|i| h_rm[i * p + j] * r_inv_innov[i]).sum())
        .collect();
    let delta = dense_spd_solve(p, 1, &post_prec, &rhs);
    let post_mean = mu0.iter().zip(&delta).map(|(a, b)| a + b).collect();
    (post_mean, post_cov)
}

fn ensemble_mean_and_cov(x_rm: &[f64], n_ens: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; p];
    for s in 0..n_ens {
        for j in 0..p {
            mean[j] += x_rm[s * p + j];
        }
    }
    for m in &mut mean {
        *m /= n_ens as f64;
    }
    let mut cov = vec![0.0; p * p];
    for s in 0..n_ens {
        for i in 0..p {
            let di = x_rm[s * p + i] - mean[i];
            for j in 0..=i {
                cov[i * p + j] += di * (x_rm[s * p + j] - mean[j]);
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

fn gaussian_kl(
    p: usize,
    mu_p: &[f64],
    cov_p: &[f64],
    mu_q: &[f64],
    cov_q: &[f64],
) -> (f64, f64, f64) {
    let l_p = dense_cholesky_lower(p, cov_p);
    let l_q = dense_cholesky_lower(p, cov_q);
    let mut trace_term = 0.0;
    let mut col_lp = vec![0.0; p];
    for col in 0..p {
        for row in 0..p {
            col_lp[row] = l_p[row * p + col];
        }
        let w = forward_sub_dense(p, &l_q, &col_lp);
        trace_term += w.iter().map(|v| v * v).sum::<f64>();
    }
    let diff: Vec<f64> = mu_q.iter().zip(mu_p).map(|(q, pr)| q - pr).collect();
    let z = forward_sub_dense(p, &l_q, &diff);
    let kl_mean = 0.5 * z.iter().map(|v| v * v).sum::<f64>();
    let logdet_p = 2.0 * (0..p).map(|i| l_p[i * p + i].ln()).sum::<f64>();
    let logdet_q = 2.0 * (0..p).map(|i| l_q[i * p + i].ln()).sum::<f64>();
    let kl_cov = 0.5 * (trace_term - (p as f64) + logdet_q - logdet_p);
    (kl_mean + kl_cov, kl_mean, kl_cov)
}

fn rel_l2(approx: &[f64], truth: &[f64]) -> f64 {
    let diff = approx
        .iter()
        .zip(truth)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm = truth.iter().map(|b| b * b).sum::<f64>().sqrt();
    diff / norm.max(1e-12)
}
