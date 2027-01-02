//! Executable mathematical specifications for Block-Diverse Coarse-to-Fine
//! Ridge-HOLP screening and local Ridge-OMP with Extended BIC stopping
//! (Wang & Leng, 2016, *JRSS-B* 78(3), Sec. 2.1 Eq. (1) & Sec. 3.2 Thm. 3;
//! corrigendum Wang, Leng & Boot, 2021, *JRSS-B* 83(4):880–881;
//! Chen & Chen, 2008; Pati et al., 1993).

mod common;

use common::{csr_to_dense, seeded_normal};
use enif_rs::{holp_omp_regression, BlockPartition, EnifError, HolpOmpConfig};
use proptest::prelude::*;

fn synthetic_sparse_problem(seed: u64, n: usize, p: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let u = seeded_normal(seed, n * p);
    let noise = seeded_normal(seed ^ 0x5A5A, n * m);
    let mut y = vec![0.0f64; n * m];
    for j in 0..m {
        let c0 = (j * 5) % p;
        let c1 = (j * 5 + 3) % p;
        for s in 0..n {
            y[s * m + j] = 1.6 * u[s * p + c0] - 1.1 * u[s * p + c1] + 0.15 * noise[s * m + j];
        }
    }
    (u, y)
}

fn col_mean_sd(mat: &[f64], n: usize, ncols: usize, col: usize) -> (f64, f64) {
    let mu = (0..n).map(|s| mat[s * ncols + col]).sum::<f64>() / (n as f64);
    let var = (0..n)
        .map(|s| (mat[s * ncols + col] - mu).powi(2))
        .sum::<f64>()
        / (n as f64);
    (mu, var.sqrt())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 1 (Shift Invariance, Equivariant Diagonal Scaling, and Local Ridge KKT Stationarity)**
    #[test]
    fn prop_shift_scaling_and_local_kkt(
        seed in 1u64..100_000,
        n in 32usize..=52,
        nx in 4usize..=6,
        ny in 4usize..=6,
        m in 3usize..=8,
        use_blocks in any::<bool>(),
        a_shift in prop::collection::vec(-20.0f64..20.0f64, 36),
        b_shift in prop::collection::vec(-20.0f64..20.0f64, 8),
        su in prop::collection::vec(0.25f64..5.0f64, 36),
        sy in prop::collection::vec(0.25f64..5.0f64, 8),
    ) {
        let p = nx * ny;
        let (u, y) = synthetic_sparse_problem(seed, n, p, m);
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

        let part = BlockPartition::from_grid(nx, ny, 1, 2, 2, 1).unwrap();
        let blocks = if use_blocks { Some(&part) } else { None };
        let cfg = HolpOmpConfig {
            q_blocks: 4,
            per_block: 2,
            global_top_k: 8,
            q_blocks_pass2: 3,
            global_top_k_pass2: 6,
            ..HolpOmpConfig::default()
        };
        let h_base = holp_omp_regression(&u, &y, n, p, m, blocks, cfg).unwrap();
        let h_tr = holp_omp_regression(&u_t, &y_t, n, p, m, blocks, cfg).unwrap();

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

        // Local KKT stationarity on each returned row's support S:
        // (X_S^T X_S + lambda I) beta_S = X_S^T y_std.
        for i in 0..m {
            let s0 = h_base.indptr[i] as usize;
            let s1 = h_base.indptr[i + 1] as usize;
            let supp = &h_base.indices[s0..s1];
            let vals = &h_base.data[s0..s1];
            if supp.is_empty() {
                continue;
            }
            // Sorted ascending indices guarantee
            for w in supp.windows(2) {
                prop_assert!(w[0] < w[1]);
            }
            let (my, sdy) = col_mean_sd(&y, n, m, i);
            let y_std: Vec<f64> = (0..n).map(|s| (y[s * m + i] - my) / sdy).collect();
            let k = supp.len();
            let mut x_cols = Vec::with_capacity(k);
            let mut beta_std = Vec::with_capacity(k);
            for (&col_i32, &val) in supp.iter().zip(vals.iter()) {
                let col = col_i32 as usize;
                let (mu, sdu) = col_mean_sd(&u, n, p, col);
                let xc: Vec<f64> = (0..n).map(|s| (u[s * p + col] - mu) / sdu).collect();
                x_cols.push(xc);
                beta_std.push(val * sdu / sdy);
            }
            let mut res = y_std.clone();
            for (xc, &b) in x_cols.iter().zip(beta_std.iter()) {
                for s in 0..n {
                    res[s] -= b * xc[s];
                }
            }
            for (xc, &b) in x_cols.iter().zip(beta_std.iter()) {
                let xtr: f64 = xc.iter().zip(res.iter()).map(|(a, r)| a * r).sum();
                let kkt_err = (xtr - cfg.ridge_lambda * b).abs();
                prop_assert!(kkt_err < 1e-8, "local ridge KKT residual too large: {kkt_err}");
            }
        }
    }

    /// **Property 2 (Exact Response-Order Independence)**
    #[test]
    fn prop_response_order_independence(
        seed in 1u64..100_000,
        n in 30usize..=48,
        m in 4usize..=10,
    ) {
        let (nx, ny, nz) = (4, 4, 2);
        let p = nx * ny * nz;
        let (u, y) = synthetic_sparse_problem(seed, n, p, m);
        let mut y_rev = vec![0.0f64; n * m];
        for s in 0..n {
            for j in 0..m {
                y_rev[s * m + j] = y[s * m + (m - 1 - j)];
            }
        }
        let part = BlockPartition::from_grid(nx, ny, nz, 2, 2, 2).unwrap();
        let cfg = HolpOmpConfig {
            q_blocks: 4,
            per_block: 2,
            q_blocks_pass2: 2,
            ..HolpOmpConfig::default()
        };
        let h1 = holp_omp_regression(&u, &y, n, p, m, Some(&part), cfg).unwrap();
        let h2 = holp_omp_regression(&u, &y_rev, n, p, m, Some(&part), cfg).unwrap();

        let d1 = csr_to_dense(m, p, &h1.indptr, &h1.indices, &h1.data);
        let d2 = csr_to_dense(m, p, &h2.indptr, &h2.indices, &h2.data);
        for i in 0..m {
            for j in 0..p {
                prop_assert!((d1[i * p + j] - d2[(m - 1 - i) * p + j]).abs() <= 1e-11);
            }
        }
    }
}

#[test]
fn grid_graph_and_global_noiseless_recovery_and_validation() {
    let (nx, ny, nz) = (9, 7, 3); // intentionally non-multiples of 4!
    let p = nx * ny * nz;
    let (n, m) = (90, 6);
    let u = seeded_normal(1337, n * p);
    let mut y = vec![0.0f64; n * m];
    let true_pairs = [(3, 140), (17, 185), (42, 99), (64, 12), (111, 175), (8, 160)];
    for (j, &(c0, c1)) in true_pairs.iter().enumerate() {
        for s in 0..n {
            y[s * m + j] = 2.0 * u[s * p + c0] - 1.5 * u[s * p + c1];
        }
    }

    let grid_blocks = BlockPartition::from_grid(nx, ny, nz, 4, 4, 4).unwrap();
    assert_eq!(grid_blocks.members.len(), p);

    // Build 1-hop 3D adjacency CSR for general graph partition test.
    let mut adj_ptr = vec![0i64; p + 1];
    let mut adj_idx = Vec::new();
    let n_xy = nx * ny;
    for k in 0..p {
        let iz = k / n_xy;
        let iy = (k % n_xy) / nx;
        let ix = k % nx;
        if ix > 0 { adj_idx.push((k - 1) as i32); }
        if ix + 1 < nx { adj_idx.push((k + 1) as i32); }
        if iy > 0 { adj_idx.push((k - nx) as i32); }
        if iy + 1 < ny { adj_idx.push((k + nx) as i32); }
        if iz > 0 { adj_idx.push((k - n_xy) as i32); }
        if iz + 1 < nz { adj_idx.push((k + n_xy) as i32); }
        adj_ptr[k + 1] = adj_idx.len() as i64;
    }
    let graph_blocks = BlockPartition::from_graph(p, &adj_ptr, &adj_idx, 32).unwrap();
    assert_eq!(graph_blocks.members.len(), p);

    let cfg = HolpOmpConfig {
        ridge_lambda: 0.5,
        ..HolpOmpConfig::default()
    };

    for blocks in [Some(&grid_blocks), Some(&graph_blocks), None] {
        let h = holp_omp_regression(&u, &y, n, p, m, blocks, cfg).unwrap();
        for (j, &(c0, c1)) in true_pairs.iter().enumerate() {
            let row_cols = &h.indices[h.indptr[j] as usize..h.indptr[j + 1] as usize];
            assert!(row_cols.contains(&(c0 as i32)), "missing {c0} in row {j}");
            assert!(row_cols.contains(&(c1 as i32)), "missing {c1} in row {j}");
        }
    }

    // Input validation checks
    assert!(matches!(
        BlockPartition::from_grid(0, 4, 1, 4, 4, 1),
        Err(EnifError::InvalidParameter { name: "grid", .. })
    ));
    let bad_cfg = HolpOmpConfig {
        max_passes: 3,
        ..HolpOmpConfig::default()
    };
    assert!(matches!(
        holp_omp_regression(&u, &y, n, p, m, Some(&grid_blocks), bad_cfg),
        Err(EnifError::InvalidParameter { name: "max_passes", .. })
    ));
    let mut u_nan = u.clone();
    u_nan[5] = f64::NAN;
    assert!(matches!(
        holp_omp_regression(&u_nan, &y, n, p, m, Some(&grid_blocks), cfg),
        Err(EnifError::NonFiniteInput { name: "u_samples" })
    ));
}

#[test]
fn holp_recovers_marginally_uncorrelated_masked_predictor() {
    // Wang & Leng (2016), Sec. 4.1 (Fig. 2): compound-symmetry predictors with
    // correlation `rho = 0.6` and response
    //   y = 5 x_0 + 5 x_1 + 5 x_2 + 5 x_3 - 20 rho x_4 + eps,
    // for which population cov(x_4, y) = 0 so marginal screening (SIS) misses
    // x_4, whereas Ridge-HOLP recovers the full support {0, 1, 2, 3, 4}.
    let (n, p, m) = (100usize, 500usize, 1usize);
    let rho = 0.6f64;
    let s1 = rho.sqrt();
    let s2 = (1.0 - rho).sqrt();

    let common = seeded_normal(0xC001_5EED, n);
    let indep = seeded_normal(0x1D39_5EED, n * p);
    let noise = seeded_normal(0x9015_5EED, n);

    let mut u = vec![0.0f64; n * p];
    for s in 0..n {
        for j in 0..p {
            u[s * p + j] = s1 * common[s] + s2 * indep[s * p + j];
        }
    }
    let mut y = vec![0.0f64; n];
    for s in 0..n {
        y[s] = 5.0 * (u[s * p] + u[s * p + 1] + u[s * p + 2] + u[s * p + 3])
            - 20.0 * rho * u[s * p + 4]
            + 0.5 * noise[s];
    }

    // Verify x_4 is indeed near-uncorrelated marginally with y.
    let (mu4, sd4) = col_mean_sd(&u, n, p, 4);
    let (muy, sdy) = col_mean_sd(&y, n, m, 0);
    let corr4: f64 = (0..n)
        .map(|s| ((u[s * p + 4] - mu4) / sd4) * ((y[s] - muy) / sdy))
        .sum::<f64>()
        / (n as f64);
    assert!(
        corr4.abs() < 0.25,
        "expected masked predictor x_4 to have small marginal correlation, got {corr4}"
    );

    // Test both the default trace-scaled ridge (0.10) and Wang & Leng's
    // r = 10 equivalent (10 / p) in single-pass global mode.
    for holp_ridge_frac in [0.10, 10.0 / (p as f64)] {
        let cfg = HolpOmpConfig {
            holp_ridge_frac,
            global_top_k: 64,
            max_passes: 1,
            ridge_lambda: 0.5,
            ..HolpOmpConfig::default()
        };
        let h = holp_omp_regression(&u, &y, n, p, m, None, cfg).unwrap();
        let row_cols = &h.indices[h.indptr[0] as usize..h.indptr[1] as usize];
        for expected in 0..5i32 {
            assert!(
                row_cols.contains(&expected),
                "missing predictor {expected} with holp_ridge_frac={holp_ridge_frac}; got {row_cols:?}"
            );
        }
    }
}

#[test]
fn small_holp_ridge_frac_stays_stable_under_large_shifts_and_validates() {
    let (nx, ny, nz) = (6, 6, 2);
    let p = nx * ny * nz;
    let (n, m) = (60, 4);
    let (u, y) = synthetic_sparse_problem(4242, n, p, m);

    // Small ridge under large constant shifts stays numerically stable due to
    // f64 re-centering of Q in `solve_holp_batch_f32`.
    let u_shift: Vec<f64> = u.iter().map(|&v| v + 1e4).collect();
    let y_shift: Vec<f64> = y.iter().map(|&v| v + 1e4).collect();
    let cfg_tiny = HolpOmpConfig {
        holp_ridge_frac: 1e-10 / (p as f64),
        global_top_k: 16,
        ridge_lambda: 0.5,
        ..HolpOmpConfig::default()
    };
    let h_tiny = holp_omp_regression(&u_shift, &y_shift, n, p, m, None, cfg_tiny).unwrap();
    for j in 0..m {
        let c0 = ((j * 5) % p) as i32;
        let c1 = ((j * 5 + 3) % p) as i32;
        let row_cols = &h_tiny.indices[h_tiny.indptr[j] as usize..h_tiny.indptr[j + 1] as usize];
        assert!(row_cols.contains(&c0), "missing {c0} in row {j}");
        assert!(row_cols.contains(&c1), "missing {c1} in row {j}");
    }

    // Invalid ridge fractions must be rejected cleanly.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let bad_cfg = HolpOmpConfig {
            holp_ridge_frac: bad,
            ..HolpOmpConfig::default()
        };
        assert!(matches!(
            holp_omp_regression(&u, &y, n, p, m, None, bad_cfg),
            Err(EnifError::InvalidParameter {
                name: "holp_ridge_frac",
                ..
            })
        ));
    }
}
