//! Executable mathematical specifications for sparse reverse-Cholesky
//! precision-factor estimation matching `iterative_ensemble_smoother` (`main`)
//! (Lunde, 2026, Secs. 2.2--2.3 and 4.1; `ClosedFormRowSolver.md`).

mod common;

use common::{csr_to_dense, seeded_normal};
use enif_rs::{build_grid_lower_csr, fit_cholesky_factor_csr, sparse_ct_c, EnifError};
use proptest::prelude::*;

fn correlated_ensemble(seed: u64, n: usize, p: usize) -> Vec<f64> {
    let z = seeded_normal(seed, n * (p + 2));
    let mut u = vec![0.0f64; n * p];
    for s in 0..n {
        for j in 0..p {
            let base = s * (p + 2) + j;
            u[s * p + j] = 0.6 * z[base] + 0.8 * z[base + 1] + 0.4 * z[base + 2];
        }
    }
    u
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 1 (Exact Affine Equivariance — Shift Invariance and Scale Equivariance)**
    ///
    /// Transforming `U' = (U + 1 * mu^T) * diag(sigma)` with arbitrary shifts `mu`
    /// and strictly positive scales `sigma > 0` yields `C(U') = C(U) * diag(sigma)^{-1}`.
    #[test]
    fn prop_affine_equivariance(
        seed in 1u64..100_000,
        side in 3usize..=5,
        n in 18usize..=45,
        shifts in prop::collection::vec(-50.0f64..50.0f64, 25),
        scales in prop::collection::vec(0.2f64..8.0f64, 25),
    ) {
        let p = side * side;
        let (ptr, idx) = build_grid_lower_csr(side, side, 1, 2).unwrap();
        let u = correlated_ensemble(seed, n, p);

        let mut u_aff = vec![0.0f64; n * p];
        for s in 0..n {
            for j in 0..p {
                u_aff[s * p + j] = (u[s * p + j] + shifts[j]) * scales[j];
            }
        }

        let c_base = fit_cholesky_factor_csr(&u, n, p, &ptr, &idx).unwrap();
        let c_aff = fit_cholesky_factor_csr(&u_aff, n, p, &ptr, &idx).unwrap();

        for r in 0..p {
            for pos in ptr[r] as usize..ptr[r + 1] as usize {
                let col = idx[pos] as usize;
                let expected = c_base[pos] / scales[col];
                prop_assert!(
                    (c_aff[pos] - expected).abs() <= 1e-8 * (1.0 + expected.abs()),
                    "row={r}, col={col}: got {}, expected {}", c_aff[pos], expected
                );
            }
        }
    }

    /// **Property 2 (First-Order KKT Optimality for `lambda_k = 2 d_k`, Strict SPD,
    /// and Exact `C^T C` SpGEMM)**
    #[test]
    fn prop_closed_form_kkt_stationarity_and_spd(
        seed in 1u64..100_000,
        side in 3usize..=4,
        n in 20usize..=40,
    ) {
        let p = side * side;
        let (ptr, idx) = build_grid_lower_csr(side, side, 1, 2).unwrap();
        let u = correlated_ensemble(seed, n, p);

        let mut u_std = vec![0.0f64; n * p];
        let mut sigma = vec![0.0f64; p];
        for j in 0..p {
            let mean = (0..n).map(|s| u[s * p + j]).sum::<f64>() / (n as f64);
            let sd = ((0..n).map(|s| (u[s * p + j] - mean).powi(2)).sum::<f64>() / (n as f64)).sqrt();
            sigma[j] = sd;
            for s in 0..n {
                u_std[s * p + j] = (u[s * p + j] - mean) / sd;
            }
        }

        let vals = fit_cholesky_factor_csr(&u, n, p, &ptr, &idx).unwrap();

        for k in 0..p {
            let s = ptr[k] as usize;
            let e = ptr[k + 1] as usize;
            let row_cols = &idx[s..e];
            let row_vals = &vals[s..e];
            let lambda = 2.0 * (row_cols.len() as f64);

            let diag_pos = row_cols.iter().position(|&c| c as usize == k).unwrap();
            let c_d = row_vals[diag_pos] * sigma[k];
            prop_assert!(c_d > 0.0 && c_d.is_finite());

            let mut w = vec![0.0f64; n];
            for (pos, &col_i32) in row_cols.iter().enumerate() {
                let col = col_i32 as usize;
                let c_std = row_vals[pos] * sigma[col];
                for sample in 0..n {
                    w[sample] += u_std[sample * p + col] * c_std;
                }
            }

            // Off-diagonal KKT stationarity: X^T w + lambda * c_off == 0
            for (pos, &col_i32) in row_cols.iter().enumerate() {
                let col = col_i32 as usize;
                if col < k {
                    let c_std = row_vals[pos] * sigma[col];
                    let grad_j: f64 = (0..n).map(|sample| u_std[sample * p + col] * w[sample]).sum::<f64>()
                        + lambda * c_std;
                    prop_assert!(grad_j.abs() <= 1e-8 * (1.0 + lambda));
                }
            }

            // Diagonal KKT stationarity: z^T w - N / c_d == 0
            let z_dot_w: f64 = (0..n).map(|sample| u_std[sample * p + k] * w[sample]).sum();
            prop_assert!((z_dot_w - (n as f64) / c_d).abs() <= 1e-8 * (n as f64));
        }

        // Exact symmetry and dense match of sparse_ct_c(C)
        let (p_ptr, p_idx, p_dat) = sparse_ct_c(p, &ptr, &idx, &vals).unwrap();
        let prec_sp = csr_to_dense(p, p, &p_ptr, &p_idx, &p_dat);
        let c_dense = csr_to_dense(p, p, &ptr, &idx, &vals);
        for i in 0..p {
            for j in 0..p {
                let expected: f64 = (0..p).map(|r| c_dense[r * p + i] * c_dense[r * p + j]).sum();
                prop_assert!((prec_sp[i * p + j] - expected).abs() <= 1e-10 * (1.0 + expected.abs()));
                prop_assert!((prec_sp[i * p + j] - prec_sp[j * p + i]).abs() <= 1e-11);
            }
        }
    }
}

#[test]
fn fit_cholesky_rejects_invalid_inputs() {
    let (ptr, idx) = build_grid_lower_csr(2, 2, 1, 1).unwrap();
    let u = vec![0.0; 4];
    assert!(matches!(
        fit_cholesky_factor_csr(&u, 1, 4, &ptr, &idx),
        Err(EnifError::InvalidParameter { name: "u_samples", .. })
    ));
    let mut u_nan = vec![0.0; 4 * 4];
    u_nan[0] = f64::NAN;
    assert!(matches!(
        fit_cholesky_factor_csr(&u_nan, 4, 4, &ptr, &idx),
        Err(EnifError::NonFiniteInput { name: "u_samples" })
    ));
}
