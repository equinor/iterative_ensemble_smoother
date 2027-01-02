//! Executable mathematical specifications for multi-RHS Jacobi CG and
//! EnIF-MDA linear-Gaussian telescoping (Lunde, 2026, App. F Eqs. (63)--(64)).

use enif_rs::{
    solve_cholesky_precond_multi_rhs_cg, solve_jacobi_multi_rhs_cg, sparse_ct_c, CgConfig,
    CsrMatrix, EnifError, LowerTriangularFactor, ObsPrecisionTerm, ObservationTerm,
};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn build_lower_factor_and_prec_csr(p: usize, seed: u64) -> (LowerTriangularFactor, CsrMatrix) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut indptr = Vec::with_capacity(p + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0i64);
    for r in 0..p {
        for c in r.saturating_sub(3)..r {
            indices.push(c as i32);
            data.push(0.25 * rng.gen_range(-1.0f64..1.0f64));
        }
        indices.push(r as i32);
        data.push(1.5 + 0.5 * rng.gen_range(0.0f64..1.0f64));
        indptr.push(indices.len() as i64);
    }
    let c_csr = CsrMatrix::from_raw(p, p, &indptr, &indices, &data).unwrap();
    let factor = LowerTriangularFactor::from_csr(c_csr).unwrap();
    let (g_ptr, g_idx, g_dat) = sparse_ct_c(p, &indptr, &indices, &data).unwrap();
    let prec = CsrMatrix::from_raw(p, p, &g_ptr, &g_idx, &g_dat).unwrap();
    (factor, prec)
}

fn build_spd_prec_csr(p: usize, seed: u64) -> CsrMatrix {
    build_lower_factor_and_prec_csr(p, seed).1
}

fn build_sparse_h_csr(m: usize, p: usize, seed: u64) -> CsrMatrix {
    let mut rng = StdRng::seed_from_u64(seed ^ 0xA24B_AED4_963E_E407);
    let mut indptr = Vec::with_capacity(m + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0i64);
    for _ in 0..m {
        let mut cols: Vec<i32> = (0..3.min(p)).map(|_| rng.gen_range(0..p) as i32).collect();
        cols.sort_unstable();
        cols.dedup();
        for c in cols {
            indices.push(c);
            data.push(0.8 * rng.gen_range(-1.0f64..1.0f64));
        }
        indptr.push(indices.len() as i64);
    }
    CsrMatrix::from_raw(m, p, &indptr, &indices, &data).unwrap()
}

fn csr_matvec(a: &CsrMatrix, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; a.nrows];
    for r in 0..a.nrows {
        let mut acc = 0.0;
        for idx in a.indptr[r]..a.indptr[r + 1] {
            acc += a.data[idx] * x[a.indices[idx] as usize];
        }
        y[r] = acc;
    }
    y
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 1 (Exact Multi-RHS Convergence on Accumulated Diagonal & Dense MDA Systems)**
    #[test]
    fn prop_jacobi_cg_solves_accumulated_mda_system(
        seed in 1u64..100_000,
        p in 6usize..=20,
        m in 4usize..=14,
        n_rhs in 1usize..=11,
        n_steps in 1usize..=3,
        use_dense in any::<bool>(),
    ) {
        let prec_x = build_spd_prec_csr(p, seed);
        let mut terms = Vec::new();
        for step in 0..n_steps {
            let h = build_sparse_h_csr(m, p, seed + 100 * (step as u64 + 1));
            let prec = if use_dense {
                // Tridiagonal SPD dense precision matrix.
                let mut mat = vec![0.0f64; m * m];
                for i in 0..m {
                    mat[i * m + i] = 2.0 + 0.2 * ((i + step) % 4) as f64;
                    if i + 1 < m {
                        mat[i * m + (i + 1)] = -0.35;
                        mat[(i + 1) * m + i] = -0.35;
                    }
                }
                ObsPrecisionTerm::Dense { m, data: mat }
            } else {
                let diag_prec: Vec<f64> = (0..m).map(|i| 0.5 + 0.2 * ((i + step) % 5) as f64).collect();
                ObsPrecisionTerm::Diagonal(diag_prec)
            };
            terms.push(ObservationTerm {
                ht: h.transpose(),
                h,
                prec,
            });
        }

        let rhs: Vec<f64> = (0..(p * n_rhs))
            .map(|k| ((k as f64 * 1.37 + seed as f64).sin()) * 2.0)
            .collect();
        let cfg = CgConfig {
            rtol: 1e-10,
            atol: 0.0,
            maxiter: 500,
        };

        let res = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &rhs, p, n_rhs, cfg).unwrap();
        prop_assert!(
            res.converged.iter().all(|&c| c),
            "CG did not converge: iters={:?}, conv={:?}",
            res.iterations,
            res.converged
        );

        for col in 0..n_rhs {
            let x_c: Vec<f64> = (0..p).map(|r| res.solution[r * n_rhs + col]).collect();
            let b_c: Vec<f64> = (0..p).map(|r| rhs[r * n_rhs + col]).collect();

            let mut ax = csr_matvec(&prec_x, &x_c);
            for term in &terms {
                let hv = csr_matvec(&term.h, &x_c);
                let phv: Vec<f64> = match &term.prec {
                    ObsPrecisionTerm::Diagonal(d) => hv.iter().zip(d).map(|(a, b)| a * b).collect(),
                    ObsPrecisionTerm::Dense { m: dm, data } => (0..*dm)
                        .map(|i| (0..*dm).map(|k| data[i * (*dm) + k] * hv[k]).sum())
                        .collect(),
                };
                let ht_phv = csr_matvec(&term.ht, &phv);
                for r in 0..p {
                    ax[r] += ht_phv[r];
                }
            }
            let res_norm = ax.iter().zip(&b_c).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
            let b_norm = b_c.iter().map(|b| b * b).sum::<f64>().sqrt();
            prop_assert!(res_norm <= 1e-7 * (1.0 + b_norm));
        }
    }

    /// **Property 2 (EnIF-MDA Linear-Gaussian Schedule Invariance / Telescoping)**
    #[test]
    fn prop_enif_mda_linear_gaussian_telescoping(
        seed in 1u64..100_000,
        p in 6usize..=14,
        m in 4usize..=10,
        raw_weights in prop::collection::vec(0.5f64..10.0f64, 2..=5),
    ) {
        let inv_sum: f64 = raw_weights.iter().map(|&w| 1.0 / w).sum();
        let alphas: Vec<f64> = raw_weights.iter().map(|&w| w * inv_sum).collect();

        let prec_x = build_spd_prec_csr(p, seed);
        let h_mat = build_sparse_h_csr(m, p, seed + 7);
        let ht_mat = h_mat.transpose();
        let r_inv: Vec<f64> = (0..m).map(|i| 1.0 + 0.5 * (i % 4) as f64).collect();
        let x0: Vec<f64> = (0..p).map(|i| ((i as f64 + seed as f64) * 0.7).sin()).collect();
        let obs: Vec<f64> = (0..m).map(|i| ((i as f64 + seed as f64) * 1.1).cos()).collect();
        let cfg = CgConfig {
            rtol: 1e-11,
            atol: 0.0,
            maxiter: 500,
        };

        let y0 = csr_matvec(&h_mat, &x0);
        let rhs1 = {
            let w: Vec<f64> = obs.iter().zip(&y0).zip(&r_inv).map(|((d, y), ri)| ri * (d - y)).collect();
            csr_matvec(&ht_mat, &w)
        };
        let term1 = vec![ObservationTerm {
            h: h_mat.clone(),
            ht: ht_mat.clone(),
            prec: ObsPrecisionTerm::Diagonal(r_inv.clone()),
        }];
        let dx1 = solve_jacobi_multi_rhs_cg(&prec_x, &term1, &rhs1, p, 1, cfg).unwrap();
        let x_single: Vec<f64> = x0.iter().zip(&dx1.solution).map(|(a, b)| a + b).collect();

        let mut x_mda = x0;
        let mut terms_acc = Vec::new();
        for &alpha_l in &alphas {
            let y_cur = csr_matvec(&h_mat, &x_mda);
            let step_prec: Vec<f64> = r_inv.iter().map(|&ri| ri / alpha_l).collect();
            let w: Vec<f64> = obs
                .iter()
                .zip(&y_cur)
                .zip(&step_prec)
                .map(|((d, y), sp)| sp * (d - y))
                .collect();
            let rhs_l = csr_matvec(&ht_mat, &w);
            terms_acc.push(ObservationTerm {
                h: h_mat.clone(),
                ht: ht_mat.clone(),
                prec: ObsPrecisionTerm::Diagonal(step_prec),
            });
            let dx_l = solve_jacobi_multi_rhs_cg(&prec_x, &terms_acc, &rhs_l, p, 1, cfg).unwrap();
            for i in 0..p {
                x_mda[i] += dx_l.solution[i];
            }
        }

        let err = x_mda.iter().zip(&x_single).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let norm = x_single.iter().map(|v| v * v).sum::<f64>().sqrt();
        prop_assert!(err <= 1e-8 * (1.0 + norm));
    }
}

fn apply_operator_ref(prec_x: &CsrMatrix, terms: &[ObservationTerm], x: &[f64]) -> Vec<f64> {
    let p = prec_x.nrows;
    let mut ax = csr_matvec(prec_x, x);
    for term in terms {
        let hv = csr_matvec(&term.h, x);
        let phv: Vec<f64> = match &term.prec {
            ObsPrecisionTerm::Diagonal(d) => hv.iter().zip(d).map(|(a, b)| a * b).collect(),
            ObsPrecisionTerm::Dense { m, data } => (0..*m)
                .map(|i| (0..*m).map(|k| data[i * (*m) + k] * hv[k]).sum())
                .collect(),
        };
        let ht_phv = csr_matvec(&term.ht, &phv);
        for r in 0..p {
            ax[r] += ht_phv[r];
        }
    }
    ax
}

#[test]
fn cg_enforces_per_column_tolerance_under_heterogeneous_scales_and_rank_deficiency() {
    let p = 32;
    let m = 12;
    let n_rhs = 30; // Spans multiple balanced Block-CG chunks (> MAX_BLOCK_W_JACOBI = 8).
    let prec_x = build_spd_prec_csr(p, 42);
    let h = build_sparse_h_csr(m, p, 99);
    let terms = vec![ObservationTerm {
        ht: h.transpose(),
        h,
        prec: ObsPrecisionTerm::Diagonal(vec![1.5; m]),
    }];

    // Mix extreme column scales (1e-6 .. 1e+6), exact zero, exact duplicate, and linear combination.
    let mut rhs = vec![0.0f64; p * n_rhs];
    for j in 0..n_rhs {
        let scale = 10.0f64.powi((j % 13) as i32 - 6);
        for r in 0..p {
            rhs[r * n_rhs + j] = ((r as f64 * 0.7 + j as f64 * 1.9).sin()) * scale;
        }
    }
    for r in 0..p {
        let b0 = rhs[r * n_rhs];
        let b1 = rhs[r * n_rhs + 1];
        rhs[r * n_rhs + 2] = 0.0; // exact zero column
        rhs[r * n_rhs + 3] = b0; // exact duplicate
        rhs[r * n_rhs + 4] = b0 - 3.0 * b1; // linear combination
    }

    let cfg = CgConfig {
        rtol: 1e-7,
        atol: 0.0,
        maxiter: 500,
    };
    let res = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &rhs, p, n_rhs, cfg).unwrap();
    assert!(res.converged.iter().all(|&c| c));
    assert_eq!(res.iterations[2], 0);
    assert!(res.solution.iter().all(|v| v.is_finite()));

    for col in 0..n_rhs {
        let x_c: Vec<f64> = (0..p).map(|r| res.solution[r * n_rhs + col]).collect();
        let b_c: Vec<f64> = (0..p).map(|r| rhs[r * n_rhs + col]).collect();
        let ax = apply_operator_ref(&prec_x, &terms, &x_c);
        let res_norm = ax
            .iter()
            .zip(&b_c)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let b_norm = b_c.iter().map(|b| b * b).sum::<f64>().sqrt();
        assert!(
            res_norm <= cfg.rtol * b_norm * (1.0 + 1e-6) + 1e-14,
            "column {col} failed tolerance: res_norm={res_norm:.3e}, b_norm={b_norm:.3e}"
        );
    }
}

#[test]
fn cg_handles_atol_nonconvergence_and_edge_dimensions() {
    let p = 24;
    let m = 8;
    let n_rhs = 16;
    let prec_x = build_spd_prec_csr(p, 7);
    let h = build_sparse_h_csr(m, p, 11);
    let terms = vec![ObservationTerm {
        ht: h.transpose(),
        h,
        prec: ObsPrecisionTerm::Diagonal(vec![2.0; m]),
    }];

    let mut rhs = vec![0.0f64; p * n_rhs];
    for j in 0..n_rhs {
        let scale = if j == 0 {
            0.0
        } else if j < 4 {
            1e-3
        } else {
            1.0
        };
        for r in 0..p {
            rhs[r * n_rhs + j] = ((r as f64 + 1.0) * (j as f64 + 0.5)).cos() * scale;
        }
    }

    // Pure absolute tolerance (rtol = 0, atol = 1e-5).
    let cfg_atol = CgConfig {
        rtol: 0.0,
        atol: 1e-5,
        maxiter: 500,
    };
    let res_atol = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &rhs, p, n_rhs, cfg_atol).unwrap();
    assert!(res_atol.converged.iter().all(|&c| c));
    for col in 0..n_rhs {
        let x_c: Vec<f64> = (0..p).map(|r| res_atol.solution[r * n_rhs + col]).collect();
        let b_c: Vec<f64> = (0..p).map(|r| rhs[r * n_rhs + col]).collect();
        let ax = apply_operator_ref(&prec_x, &terms, &x_c);
        let res_norm = ax
            .iter()
            .zip(&b_c)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(res_norm <= cfg_atol.atol * (1.0 + 1e-6) + 1e-14);
    }

    // Non-convergent cap: zero column stays converged, nonzero columns report false.
    let cfg_cap = CgConfig {
        rtol: 1e-12,
        atol: 0.0,
        maxiter: 1,
    };
    let res_cap = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &rhs, p, n_rhs, cfg_cap).unwrap();
    assert!(res_cap.converged[0]);
    assert_eq!(res_cap.iterations[0], 0);
    assert!(res_cap.converged[1..].iter().any(|&c| !c));
    assert!(res_cap.solution.iter().all(|v| v.is_finite()));

    // Empty RHS returns cleanly.
    let res_empty = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &[], p, 0, cfg_atol).unwrap();
    assert!(res_empty.solution.is_empty());
    assert!(res_empty.iterations.is_empty());
    assert!(res_empty.converged.is_empty());

    // Dimension mismatch in ObservationTerm is rejected cleanly.
    let bad_h = build_sparse_h_csr(m, p - 1, 13);
    let bad_terms = vec![ObservationTerm {
        ht: bad_h.transpose(),
        h: bad_h,
        prec: ObsPrecisionTerm::Diagonal(vec![1.0; m]),
    }];
    let err = solve_jacobi_multi_rhs_cg(&prec_x, &bad_terms, &rhs, p, n_rhs, cfg_atol).unwrap_err();
    assert!(matches!(err, EnifError::DimensionMismatch { .. }));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, failure_persistence: None, .. ProptestConfig::default() })]

    /// **Property 3 (Prior-Cholesky Preconditioned CG Exact Equivalence with Explicit `C^T C` Jacobi CG)**
    #[test]
    fn prop_cholesky_precond_cg_matches_jacobi_on_accumulated_mda_system(
        seed in 1u64..100_000,
        p in 6usize..=24,
        m in 4usize..=14,
        n_rhs in 1usize..=15,
        n_steps in 1usize..=3,
        use_dense in any::<bool>(),
    ) {
        let (factor, prec_x) = build_lower_factor_and_prec_csr(p, seed);
        let mut terms = Vec::new();
        for step in 0..n_steps {
            let h = build_sparse_h_csr(m, p, seed + 100 * (step as u64 + 1));
            let prec = if use_dense {
                let mut mat = vec![0.0f64; m * m];
                for i in 0..m {
                    mat[i * m + i] = 2.0 + 0.2 * ((i + step) % 4) as f64;
                    if i + 1 < m {
                        mat[i * m + (i + 1)] = -0.35;
                        mat[(i + 1) * m + i] = -0.35;
                    }
                }
                ObsPrecisionTerm::Dense { m, data: mat }
            } else {
                let diag_prec: Vec<f64> =
                    (0..m).map(|i| 0.5 + 0.2 * ((i + step) % 5) as f64).collect();
                ObsPrecisionTerm::Diagonal(diag_prec)
            };
            terms.push(ObservationTerm {
                ht: h.transpose(),
                h,
                prec,
            });
        }

        let rhs: Vec<f64> = (0..(p * n_rhs))
            .map(|k| ((k as f64 * 1.37 + seed as f64).sin()) * 2.0)
            .collect();
        let cfg = CgConfig {
            rtol: 1e-10,
            atol: 0.0,
            maxiter: 500,
        };

        let res_jac = solve_jacobi_multi_rhs_cg(&prec_x, &terms, &rhs, p, n_rhs, cfg).unwrap();
        let res_chol =
            solve_cholesky_precond_multi_rhs_cg(&factor, &terms, &rhs, p, n_rhs, cfg).unwrap();

        prop_assert!(res_chol.converged.iter().all(|&c| c));
        for col in 0..n_rhs {
            let x_c: Vec<f64> = (0..p).map(|r| res_chol.solution[r * n_rhs + col]).collect();
            let x_j: Vec<f64> = (0..p).map(|r| res_jac.solution[r * n_rhs + col]).collect();
            let b_c: Vec<f64> = (0..p).map(|r| rhs[r * n_rhs + col]).collect();
            let ax = apply_operator_ref(&prec_x, &terms, &x_c);
            let res_norm = ax
                .iter()
                .zip(&b_c)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let b_norm = b_c.iter().map(|b| b * b).sum::<f64>().sqrt();
            prop_assert!(res_norm <= 1e-7 * (1.0 + b_norm));

            let diff = x_c
                .iter()
                .zip(&x_j)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let ref_norm = x_j.iter().map(|v| v * v).sum::<f64>().sqrt();
            prop_assert!(diff <= 1e-7 * (1.0 + ref_norm));
        }
    }
}

#[test]
fn lower_triangular_factor_validates_structure_and_handles_unsorted_rows() {
    // Upper-triangular entry must be rejected.
    let upper = CsrMatrix::from_raw(2, 2, &[0, 2, 3], &[0, 1, 1], &[1.0, 0.5, 2.0]).unwrap();
    assert!(matches!(
        LowerTriangularFactor::from_csr(upper),
        Err(EnifError::InvalidSparsity { .. })
    ));

    // Missing diagonal entry must be rejected.
    let no_diag = CsrMatrix::from_raw(2, 2, &[0, 1, 2], &[0, 0], &[1.0, 0.5]).unwrap();
    assert!(matches!(
        LowerTriangularFactor::from_csr(no_diag),
        Err(EnifError::InvalidSparsity { .. })
    ));

    // Non-positive diagonal entry must be rejected.
    let zero_diag = CsrMatrix::from_raw(2, 2, &[0, 1, 2], &[0, 1], &[1.0, 0.0]).unwrap();
    assert!(matches!(
        LowerTriangularFactor::from_csr(zero_diag),
        Err(EnifError::NumericalFailure { .. })
    ));

    // Unsorted lower-triangular row (diagonal placed before off-diagonal) must still solve accurately.
    let unsorted =
        CsrMatrix::from_raw(3, 3, &[0, 1, 3, 6], &[0, 1, 0, 2, 0, 1], &[2.0, 3.0, -0.5, 2.5, 0.2, -0.4])
            .unwrap();
    let factor = LowerTriangularFactor::from_csr(unsorted).unwrap();
    assert_eq!(factor.dim(), 3);
    assert_eq!(factor.nnz(), 6);
    let rhs = vec![1.0, -2.0, 3.0, 0.5, 1.5, -1.0]; // 3 x 2
    let cfg = CgConfig {
        rtol: 1e-12,
        atol: 0.0,
        maxiter: 50,
    };
    let res = solve_cholesky_precond_multi_rhs_cg(&factor, &[], &rhs, 3, 2, cfg).unwrap();
    assert!(res.converged.iter().all(|&c| c));
    // With zero observation terms, A = C^T C = M, so prior-Cholesky PCG converges in 1 iteration!
    assert!(res.iterations.iter().all(|&it| it <= 1));
}
