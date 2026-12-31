//! Pure-Rust port of the Ensemble Information Filter (EnIF) from
//! `equinor/iterative_ensemble_smoother` (`main`).
//!
//! # Architecture
//!
//! `enif_rs` is a standalone, 100% safe-Rust scientific library
//! (`#![forbid(unsafe_code)]`) with optional Python bindings behind the
//! `python` and `extension-module` Cargo features:
//!
//! - [`grid`]: Parallel `k`-hop lower-triangular CSR sparsity construction for
//!   2D and 3D Cartesian grids and general undirected graphs, matching
//!   `fit_precision_cholesky_approximate` (`nx.power(Graph_u, k=hops)`).
//! - [`cholesky_fit`]: Parallel closed-form sparse reverse-Cholesky fitting
//!   (row penalty `2 * (d + 1)` for `d` active off-diagonal neighbours,
//!   `ddof = 0`) and sparse Gram assembly `Lambda_x = C^T C`, matching
//!   `optimize_sparse_affine_kr_map` (Lunde, 2026, Secs. 2.2--2.3 and 4.1;
//!   `ClosedFormRowSolver.md`).
//! - [`sparse_regression`]: Exact `f64` continuous-batching tiled BLAS-3 boosted
//!   sparse linear regression with leave-one-out stopping and post-hoc cutoff
//!   `2 * eta / sqrt(n)`, matching `linear_boost_ic_regression`
//!   (Lunde, 2026, Sec. 4.3 Eq. (41) and App. E Alg. 1).
//! - [`holp_omp`]: Sparse forward-operator estimation via block-diverse
//!   coarse-to-fine Ridge-HOLP screening (Wang & Leng, 2016, *JRSS-B* 78(3),
//!   Sec. 2.1 Eq. (1) & Sec. 3.2 Thm. 3; corrigendum Wang, Leng & Boot, 2021,
//!   *JRSS-B* 83(4):880–881) and local `f64` Ridge-OMP with Extended BIC
//!   stopping (Chen & Chen, 2008, *Biometrika* 95(3), Sec. 2).
//! - [`cg`]: Parallel multi-RHS Block Conjugate Gradient solvers backed by
//!   `faer::matrix_free::conjugate_gradient` for the accumulated EnIF-MDA
//!   posterior precision system, supporting both explicit `Lambda_x` with
//!   hoisted Jacobi preconditioning and factorised `C` (`Lambda_x = C^T C`)
//!   with exact prior-Cholesky preconditioning via
//!   `faer::sparse::linalg::triangular_solve` (Lunde, 2026, Sec. 4.2 and App. F).
//! - [`error`]: Structured [`EnifError`] types and boundary validation.
//!
//! # End-to-End Usage
//!
//! A pure-Rust EnIF-MDA loop composes the four stages in order:
//!
//! 1. Build the prior sparsity pattern with [`build_grid_lower_csr`] or
//!    [`expand_graph_lower_csr`].
//! 2. Fit the lower-triangular reverse-Cholesky factor `C` with
//!    [`fit_cholesky_factor_csr`] from a row-major `(n_ens, p)` prior ensemble
//!    (realisations along rows), and wrap it in [`LowerTriangularFactor::from_csr`]
//!    for matrix-free prior-Cholesky PCG (or form `C^T C` with [`sparse_ct_c`]
//!    for explicit-precision Jacobi CG).
//! 3. At each MDA step, fit the sparse linearised observation operator `H_l`
//!    (`m x p`) with [`linear_boost_ic_regression`] from `(n_ens, p)` states
//!    and `(n_ens, m)` simulated responses, estimate the per-observation
//!    linearisation residual variance, and append an [`ObservationTerm`] for
//!    `H_l` and `(alpha_l * R + C_{r,l})^{-1}`.
//! 4. Assemble the step right-hand side `H_l^T (alpha_l * R + C_{r,l})^{-1} (d + E_l - Y^T)`
//!    in row-major `(p, n_ens)` layout (realisations along columns), solve with
//!    [`solve_cholesky_precond_multi_rhs_cg`] or [`solve_jacobi_multi_rhs_cg`],
//!    and add the transposed increment back to the ensemble.
//!
//! See `examples/linear_gaussian_enif_mda.rs` for a complete runnable program
//! (`cargo run --release --example linear_gaussian_enif_mda`) and
//! `tests/properties_enif_mda.rs` for exact multi-realisation telescoping and
//! linear-Gaussian Kullback-Leibler convergence tests.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cg;
pub mod cholesky_fit;
mod csr;
pub mod error;
pub mod grid;
pub mod holp_omp;
mod math;
pub mod sparse_regression;

#[cfg(feature = "python")]
mod python;

pub use cg::{
    solve_cholesky_precond_multi_rhs_cg, solve_jacobi_multi_rhs_cg, CgConfig, CgSolveResult,
    CsrMatrix, LowerTriangularFactor, ObsPrecisionTerm, ObservationTerm,
};
pub use cholesky_fit::{fit_cholesky_factor_csr, sparse_ct_c};
pub use error::{EnifError, EnifResult};
pub use grid::{build_grid_lower_csr, expand_graph_lower_csr};
pub use holp_omp::{holp_omp_regression, BlockPartition, HolpOmpConfig, HolpOmpResult};
pub use sparse_regression::{
    linear_boost_ic_regression, SparseRegressionConfig, SparseRegressionResult,
};
