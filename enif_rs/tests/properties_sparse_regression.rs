//! Executable mathematical specifications for boosted sparse linear regression
//! matching `iterative_ensemble_smoother` (`main`)
//! (Lunde, 2026, Sec. 4.3 Eq. (41) and App. E Algorithm 1).

mod common;

use common::{csr_to_dense, seeded_normal};
use enif_rs::{linear_boost_ic_regression, EnifError, SparseRegressionConfig};
use proptest::prelude::*;

fn synthetic_sparse_regression(seed: u64, n: usize, p: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let u = seeded_normal(seed, n * p);
    let noise = seeded_normal(seed ^ 0xA5A5, n * m);
    let mut y = vec![0.0f64; n * m];
    for j in 0..m {
        let c0 = (j * 3) % p;
        let c1 = (j * 3 + 1) % p;
        for s in 0..n {
            y[s * m + j] = 1.5 * u[s * p + c0] - 0.9 * u[s * p + c1] + 0.25 * noise[s * m + j];
        }
    }
    (u, y)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 1 (Exact Shift Invariance and Equivariant Diagonal Scaling)**
    #[test]
    fn prop_shift_invariance_and_equivariant_scaling(
        seed in 1u64..100_000,
        n in 24usize..=48,
        p in 8usize..=20,
        m in 3usize..=10,
        lr in prop_oneof![Just(0.5f64), Just(0.2f64)],
        a_shift in prop::collection::vec(-30.0f64..30.0f64, 20),
        b_shift in prop::collection::vec(-30.0f64..30.0f64, 10),
        su in prop::collection::vec(0.25f64..6.0f64, 20),
        sy in prop::collection::vec(0.25f64..6.0f64, 10),
    ) {
        let (u, y) = synthetic_sparse_regression(seed, n, p, m);
        let mut u_t = vec![0.0f64; n * p];
        let mut y_t = vec![0.0f64; n * m];
        for s in 0..n {
            for col in 0..p {
                u_t[s * p + col] = (u[s * p + col] + a_shift[col]) * su[col];
            }
            for col in 0..m {
                y_t[s * m + col] = (y[s * m + col] + b_shift[col]) * sy[col];
            }
        }

        let cfg = SparseRegressionConfig {
            learning_rate: lr,
            ..SparseRegressionConfig::default()
        };
        let h_base = linear_boost_ic_regression(&u, &y, n, p, m, cfg).unwrap();
        let h_tr = linear_boost_ic_regression(&u_t, &y_t, n, p, m, cfg).unwrap();

        let d_base = csr_to_dense(m, p, &h_base.indptr, &h_base.indices, &h_base.data);
        let d_tr = csr_to_dense(m, p, &h_tr.indptr, &h_tr.indices, &h_tr.data);

        for i in 0..m {
            for j in 0..p {
                let expected = d_base[i * p + j] * sy[i] / su[j];
                prop_assert!(
                    (d_tr[i * p + j] - expected).abs() <= 1e-8 * (1.0 + expected.abs()),
                    "H[{i},{j}] mismatch: got {}, expected {}", d_tr[i * p + j], expected
                );
            }
        }
    }

    /// **Property 2 (Response Independence Under Continuous Batching & Cutoff Guarantee)**
    #[test]
    fn prop_response_independence_and_cutoff_guarantee(
        seed in 1u64..100_000,
        n in 25usize..=45,
        p in 10usize..=24,
        m in 4usize..=12,
    ) {
        let (u, y) = synthetic_sparse_regression(seed, n, p, m);
        let mut y_rev = vec![0.0f64; n * m];
        for s in 0..n {
            for j in 0..m {
                y_rev[s * m + j] = y[s * m + (m - 1 - j)];
            }
        }

        let cfg = SparseRegressionConfig::default();
        let h1 = linear_boost_ic_regression(&u, &y, n, p, m, cfg).unwrap();
        let h2 = linear_boost_ic_regression(&u, &y_rev, n, p, m, cfg).unwrap();

        let d1 = csr_to_dense(m, p, &h1.indptr, &h1.indices, &h1.data);
        let d2 = csr_to_dense(m, p, &h2.indptr, &h2.indices, &h2.data);
        for i in 0..m {
            for j in 0..p {
                prop_assert!((d1[i * p + j] - d2[(m - 1 - i) * p + j]).abs() <= 1e-11);
            }
        }

        let cutoff = 2.0 * cfg.learning_rate / (n as f64).sqrt();
        let col_sd = |mat: &[f64], ncols: usize, c: usize| -> f64 {
            let mu = (0..n).map(|s| mat[s * ncols + c]).sum::<f64>() / (n as f64);
            ((0..n).map(|s| (mat[s * ncols + c] - mu).powi(2)).sum::<f64>() / (n as f64)).sqrt()
        };
        for i in 0..m {
            let sy_i = col_sd(&y, m, i);
            for pos in h1.indptr[i] as usize..h1.indptr[i + 1] as usize {
                let j = h1.indices[pos] as usize;
                let su_j = col_sd(&u, p, j);
                let c_std = (h1.data[pos] * su_j / sy_i).abs();
                prop_assert!(c_std >= cutoff - 1e-12);
            }
        }
    }
}

#[test]
fn noiseless_sparse_support_recovery_and_input_validation() {
    let (n, p, m) = (80, 40, 4);
    let u = seeded_normal(42, n * p);
    let mut y = vec![0.0f64; n * m];
    let true_cols = [(2usize, 11usize), (5, 19), (8, 27), (14, 35)];
    for (j, &(c0, c1)) in true_cols.iter().enumerate() {
        for s in 0..n {
            y[s * m + j] = 2.0 * u[s * p + c0] - 1.5 * u[s * p + c1];
        }
    }
    let cfg = SparseRegressionConfig::default();
    let h = linear_boost_ic_regression(&u, &y, n, p, m, cfg).unwrap();
    for (j, &(c0, c1)) in true_cols.iter().enumerate() {
        let row_cols = &h.indices[h.indptr[j] as usize..h.indptr[j + 1] as usize];
        assert!(row_cols.contains(&(c0 as i32)));
        assert!(row_cols.contains(&(c1 as i32)));
    }

    let bad_cfg = SparseRegressionConfig {
        learning_rate: 0.0,
        ..SparseRegressionConfig::default()
    };
    assert!(matches!(
        linear_boost_ic_regression(&u, &y, n, p, m, bad_cfg),
        Err(EnifError::InvalidParameter { name: "learning_rate", .. })
    ));
    let mut u_nan = u.clone();
    u_nan[0] = f64::NAN;
    assert!(matches!(
        linear_boost_ic_regression(&u_nan, &y, n, p, m, cfg),
        Err(EnifError::NonFiniteInput { name: "u_samples" })
    ));
}
