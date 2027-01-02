//! Thin PyO3 bindings exposing `enif_rs` core routines to Python/NumPy.

use std::borrow::Cow;

use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::cg::{
    self, CgConfig, CsrMatrix, LowerTriangularFactor, ObsPrecisionTerm, ObservationTerm,
};
use crate::cholesky_fit;
use crate::error::EnifError;
use crate::grid;
use crate::holp_omp::{self, BlockPartition, HolpOmpConfig};
use crate::sparse_regression::{self, SparseRegressionConfig};

fn to_py_err(err: EnifError) -> PyErr {
    match err {
        EnifError::NumericalFailure { .. } => PyRuntimeError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

/// Borrows a 1D NumPy array as a contiguous slice or raises `ValueError`.
fn contiguous_slice<'a, T: Element>(
    arr: &'a PyReadonlyArray1<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be contiguous")))
}

/// Borrows a 2D `float64` NumPy array as a C-contiguous slice when already
/// standard-layout, or copies it into row-major order when Fortran-contiguous
/// or strided.
fn as_c_contiguous_f64<'a>(arr: &'a PyReadonlyArray2<'_, f64>) -> Cow<'a, [f64]> {
    if arr.is_c_contiguous() {
        if let Ok(s) = arr.as_slice() {
            return Cow::Borrowed(s);
        }
    }
    let (buf, offset) = arr
        .as_array()
        .as_standard_layout()
        .into_owned()
        .into_raw_vec_and_offset();
    debug_assert_eq!(offset, Some(0));
    Cow::Owned(buf)
}

/// Returns the `enif_rs` package version string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Builds the lower-triangular CSR sparsity pattern `(indptr, indices)` for a
/// 2D or 3D Cartesian grid `(nx, ny, nz)` with Manhattan `hops`-neighbourhood
/// expansion (x fastest, then y, then z).
#[pyfunction]
#[pyo3(signature = (nx, ny, nz=1, hops=2))]
fn build_grid_lower_csr<'py>(
    py: Python<'py>,
    nx: usize,
    ny: usize,
    nz: usize,
    hops: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>)> {
    let (indptr, indices) = py
        .allow_threads(|| grid::build_grid_lower_csr(nx, ny, nz, hops))
        .map_err(to_py_err)?;
    Ok((indptr.into_pyarray(py), indices.into_pyarray(py)))
}

/// Expands an undirected `p x p` CSR adjacency graph `(adj_indptr, adj_indices)`
/// by `hops` steps (`nx.power(G, k=hops)`) and returns its lower-triangular CSR
/// pattern `(indptr, indices)`.
#[pyfunction]
#[pyo3(signature = (p, adj_indptr, adj_indices, hops=2))]
fn expand_graph_lower_csr<'py>(
    py: Python<'py>,
    p: usize,
    adj_indptr: PyReadonlyArray1<'py, i64>,
    adj_indices: PyReadonlyArray1<'py, i32>,
    hops: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>)> {
    let ptr_s = contiguous_slice(&adj_indptr, "adj_indptr")?;
    let idx_s = contiguous_slice(&adj_indices, "adj_indices")?;
    let (indptr, indices) = py
        .allow_threads(|| grid::expand_graph_lower_csr(p, ptr_s, idx_s, hops))
        .map_err(to_py_err)?;
    Ok((indptr.into_pyarray(py), indices.into_pyarray(py)))
}

/// Fits the lower-triangular sparse reverse-Cholesky factor `C` (CSR nonzero
/// values aligned with `(indptr, indices)`) from ensemble `u_samples` of shape `(n, p)`.
#[pyfunction]
fn fit_cholesky_factor_csr<'py>(
    py: Python<'py>,
    u_samples: PyReadonlyArray2<'py, f64>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = u_samples.shape();
    let (n, p) = (shape[0], shape[1]);
    let u_buf = as_c_contiguous_f64(&u_samples);
    let indptr_s = contiguous_slice(&indptr, "indptr")?;
    let indices_s = contiguous_slice(&indices, "indices")?;

    let vals = py
        .allow_threads(|| {
            cholesky_fit::fit_cholesky_factor_csr(u_buf.as_ref(), n, p, indptr_s, indices_s)
        })
        .map_err(to_py_err)?;
    Ok(vals.into_pyarray(py))
}

/// Computes the sparse Gram matrix `C^T C` in CSR format `(indptr, indices, data)`
/// from a `p x p` CSR factor `(indptr, indices, data)`.
#[pyfunction]
fn sparse_ct_c_csr<'py>(
    py: Python<'py>,
    p: usize,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let indptr_s = contiguous_slice(&indptr, "indptr")?;
    let indices_s = contiguous_slice(&indices, "indices")?;
    let data_s = contiguous_slice(&data, "data")?;

    let (o_ptr, o_idx, o_dat) = py
        .allow_threads(|| cholesky_fit::sparse_ct_c(p, indptr_s, indices_s, data_s))
        .map_err(to_py_err)?;
    Ok((
        o_ptr.into_pyarray(py),
        o_idx.into_pyarray(py),
        o_dat.into_pyarray(py),
    ))
}

/// Fits the sparse linearised observation operator `H` via LOO-stopped boosted
/// regression on `u_samples` (`(n, p)`) and `y_samples` (`(n, m)`), returning
/// `(indptr, indices, data, total_iterations)`.
#[pyfunction]
#[pyo3(signature = (u_samples, y_samples, learning_rate=0.5, tol=1e-6, max_iter=10000))]
fn linear_boost_ic_regression_csr<'py>(
    py: Python<'py>,
    u_samples: PyReadonlyArray2<'py, f64>,
    y_samples: PyReadonlyArray2<'py, f64>,
    learning_rate: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    usize,
)> {
    let (us, ys) = (u_samples.shape(), y_samples.shape());
    let (n, p, ny, m) = (us[0], us[1], ys[0], ys[1]);
    if n != ny {
        return Err(PyValueError::new_err(
            "u_samples and y_samples must share the same number of realisations",
        ));
    }
    let u_buf = as_c_contiguous_f64(&u_samples);
    let y_buf = as_c_contiguous_f64(&y_samples);
    let cfg = SparseRegressionConfig {
        learning_rate,
        tol,
        max_iter,
    };

    let res = py
        .allow_threads(|| {
            sparse_regression::linear_boost_ic_regression(
                u_buf.as_ref(),
                y_buf.as_ref(),
                n,
                p,
                m,
                cfg,
            )
        })
        .map_err(to_py_err)?;

    Ok((
        res.indptr.into_pyarray(py),
        res.indices.into_pyarray(py),
        res.data.into_pyarray(py),
        res.total_iterations,
    ))
}

/// Fits sparse `H` via block-diverse coarse-to-fine Ridge-HOLP screening on a
/// 2D/3D Cartesian grid `(nx, ny, nz)` followed by local `f64` Ridge-OMP with
/// Extended BIC stopping and a gated second residual pass.
#[pyfunction]
#[pyo3(signature = (
    u_samples,
    y_samples,
    nx,
    ny,
    nz=1,
    bx=4,
    by=4,
    bz=4,
    holp_ridge_frac=0.10,
    q_blocks=32,
    per_block=2,
    max_passes=2,
    q_blocks_pass2=16,
    res_gate=0.15,
    min_pass2_gain=0.03,
    ridge_lambda=3.0,
    ebic_gamma=0.5,
    ebic_gamma_pass2=0.65,
    max_k=20,
    patience=2,
))]
#[allow(clippy::too_many_arguments)]
fn holp_omp_regression_grid_csr<'py>(
    py: Python<'py>,
    u_samples: PyReadonlyArray2<'py, f64>,
    y_samples: PyReadonlyArray2<'py, f64>,
    nx: usize,
    ny: usize,
    nz: usize,
    bx: usize,
    by: usize,
    bz: usize,
    holp_ridge_frac: f64,
    q_blocks: usize,
    per_block: usize,
    max_passes: usize,
    q_blocks_pass2: usize,
    res_gate: f64,
    min_pass2_gain: f64,
    ridge_lambda: f64,
    ebic_gamma: f64,
    ebic_gamma_pass2: f64,
    max_k: usize,
    patience: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    usize,
)> {
    let (us, ys) = (u_samples.shape(), y_samples.shape());
    let (n, p, ny_s, m) = (us[0], us[1], ys[0], ys[1]);
    if n != ny_s {
        return Err(PyValueError::new_err(
            "u_samples and y_samples must share the same number of realisations",
        ));
    }
    let u_buf = as_c_contiguous_f64(&u_samples);
    let y_buf = as_c_contiguous_f64(&y_samples);
    let cfg = HolpOmpConfig {
        holp_ridge_frac,
        q_blocks,
        per_block,
        max_passes,
        q_blocks_pass2,
        res_gate,
        min_pass2_gain,
        ridge_lambda,
        ebic_gamma,
        ebic_gamma_pass2,
        max_k,
        patience,
        ..HolpOmpConfig::default()
    };

    let res = py
        .allow_threads(|| {
            let blocks = BlockPartition::from_grid(nx, ny, nz, bx, by, bz)?;
            holp_omp::holp_omp_regression(
                u_buf.as_ref(),
                y_buf.as_ref(),
                n,
                p,
                m,
                Some(&blocks),
                cfg,
            )
        })
        .map_err(to_py_err)?;

    Ok((
        res.indptr.into_pyarray(py),
        res.indices.into_pyarray(py),
        res.data.into_pyarray(py),
        res.pass2_rows,
    ))
}

/// Fits sparse `H` via block-diverse coarse-to-fine Ridge-HOLP screening on a
/// general undirected CSR graph `(adj_indptr, adj_indices)` followed by local
/// `f64` Ridge-OMP with Extended BIC stopping.
#[pyfunction]
#[pyo3(signature = (
    u_samples,
    y_samples,
    adj_indptr,
    adj_indices,
    max_block_size=64,
    holp_ridge_frac=0.10,
    q_blocks=32,
    per_block=2,
    max_passes=2,
    q_blocks_pass2=16,
    res_gate=0.15,
    min_pass2_gain=0.03,
    ridge_lambda=3.0,
    ebic_gamma=0.5,
    ebic_gamma_pass2=0.65,
    max_k=20,
    patience=2,
))]
#[allow(clippy::too_many_arguments)]
fn holp_omp_regression_graph_csr<'py>(
    py: Python<'py>,
    u_samples: PyReadonlyArray2<'py, f64>,
    y_samples: PyReadonlyArray2<'py, f64>,
    adj_indptr: PyReadonlyArray1<'py, i64>,
    adj_indices: PyReadonlyArray1<'py, i32>,
    max_block_size: usize,
    holp_ridge_frac: f64,
    q_blocks: usize,
    per_block: usize,
    max_passes: usize,
    q_blocks_pass2: usize,
    res_gate: f64,
    min_pass2_gain: f64,
    ridge_lambda: f64,
    ebic_gamma: f64,
    ebic_gamma_pass2: f64,
    max_k: usize,
    patience: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    usize,
)> {
    let (us, ys) = (u_samples.shape(), y_samples.shape());
    let (n, p, ny_s, m) = (us[0], us[1], ys[0], ys[1]);
    if n != ny_s {
        return Err(PyValueError::new_err(
            "u_samples and y_samples must share the same number of realisations",
        ));
    }
    let u_buf = as_c_contiguous_f64(&u_samples);
    let y_buf = as_c_contiguous_f64(&y_samples);
    let ptr_s = contiguous_slice(&adj_indptr, "adj_indptr")?;
    let idx_s = contiguous_slice(&adj_indices, "adj_indices")?;
    let cfg = HolpOmpConfig {
        holp_ridge_frac,
        q_blocks,
        per_block,
        max_passes,
        q_blocks_pass2,
        res_gate,
        min_pass2_gain,
        ridge_lambda,
        ebic_gamma,
        ebic_gamma_pass2,
        max_k,
        patience,
        ..HolpOmpConfig::default()
    };

    let res = py
        .allow_threads(|| {
            let blocks = BlockPartition::from_graph(p, ptr_s, idx_s, max_block_size)?;
            holp_omp::holp_omp_regression(
                u_buf.as_ref(),
                y_buf.as_ref(),
                n,
                p,
                m,
                Some(&blocks),
                cfg,
            )
        })
        .map_err(to_py_err)?;

    Ok((
        res.indptr.into_pyarray(py),
        res.indices.into_pyarray(py),
        res.data.into_pyarray(py),
        res.pass2_rows,
    ))
}

/// Fits sparse `H` via global cache-tiled `f32` Ridge-HOLP screening (no graph
/// or coordinates required) followed by local `f64` Ridge-OMP with Extended BIC.
#[pyfunction]
#[pyo3(signature = (
    u_samples,
    y_samples,
    holp_ridge_frac=0.10,
    global_top_k=64,
    max_passes=2,
    global_top_k_pass2=32,
    res_gate=0.15,
    min_pass2_gain=0.03,
    ridge_lambda=3.0,
    ebic_gamma=0.5,
    ebic_gamma_pass2=0.65,
    max_k=20,
    patience=2,
))]
#[allow(clippy::too_many_arguments)]
fn holp_omp_regression_global_csr<'py>(
    py: Python<'py>,
    u_samples: PyReadonlyArray2<'py, f64>,
    y_samples: PyReadonlyArray2<'py, f64>,
    holp_ridge_frac: f64,
    global_top_k: usize,
    max_passes: usize,
    global_top_k_pass2: usize,
    res_gate: f64,
    min_pass2_gain: f64,
    ridge_lambda: f64,
    ebic_gamma: f64,
    ebic_gamma_pass2: f64,
    max_k: usize,
    patience: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    usize,
)> {
    let (us, ys) = (u_samples.shape(), y_samples.shape());
    let (n, p, ny_s, m) = (us[0], us[1], ys[0], ys[1]);
    if n != ny_s {
        return Err(PyValueError::new_err(
            "u_samples and y_samples must share the same number of realisations",
        ));
    }
    let u_buf = as_c_contiguous_f64(&u_samples);
    let y_buf = as_c_contiguous_f64(&y_samples);
    let cfg = HolpOmpConfig {
        holp_ridge_frac,
        global_top_k,
        max_passes,
        global_top_k_pass2,
        res_gate,
        min_pass2_gain,
        ridge_lambda,
        ebic_gamma,
        ebic_gamma_pass2,
        max_k,
        patience,
        ..HolpOmpConfig::default()
    };

    let res = py
        .allow_threads(|| {
            holp_omp::holp_omp_regression(u_buf.as_ref(), y_buf.as_ref(), n, p, m, None, cfg)
        })
        .map_err(to_py_err)?;

    Ok((
        res.indptr.into_pyarray(py),
        res.indices.into_pyarray(py),
        res.data.into_pyarray(py),
        res.pass2_rows,
    ))
}

enum PriorPrecision {
    Explicit(CsrMatrix),
    Factorised(LowerTriangularFactor),
}

/// Stateful EnIF-MDA Block-CG solver caching either explicit `Prec_x`
/// (Jacobi preconditioning) or its lower-triangular factor `C` (prior-Cholesky
/// preconditioning) together with accumulated observation terms.
#[pyclass]
struct RustEnIFSolver {
    p: usize,
    prior: PriorPrecision,
    terms: Vec<ObservationTerm>,
}

#[pymethods]
impl RustEnIFSolver {
    /// Creates a solver backed by an explicit `p x p` sparse prior precision
    /// CSR matrix `(indptr, indices, data)` with Jacobi preconditioning.
    #[staticmethod]
    fn from_precision(
        py: Python<'_>,
        p: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i32>,
        data: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let ptr_s = contiguous_slice(&indptr, "indptr")?;
        let idx_s = contiguous_slice(&indices, "indices")?;
        let dat_s = contiguous_slice(&data, "data")?;
        let prec_x = py
            .allow_threads(|| CsrMatrix::from_raw(p, p, ptr_s, idx_s, dat_s))
            .map_err(to_py_err)?;
        Ok(Self {
            p,
            prior: PriorPrecision::Explicit(prec_x),
            terms: Vec::new(),
        })
    }

    /// Creates a solver backed by a validated `p x p` lower-triangular CSR
    /// reverse-Cholesky factor `(indptr, indices, data)` with exact
    /// prior-Cholesky preconditioning.
    #[staticmethod]
    fn from_cholesky_factor(
        py: Python<'_>,
        p: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i32>,
        data: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let ptr_s = contiguous_slice(&indptr, "indptr")?;
        let idx_s = contiguous_slice(&indices, "indices")?;
        let dat_s = contiguous_slice(&data, "data")?;
        let factor = py
            .allow_threads(|| {
                let c_csr = CsrMatrix::from_raw(p, p, ptr_s, idx_s, dat_s)?;
                LowerTriangularFactor::from_csr(c_csr)
            })
            .map_err(to_py_err)?;
        Ok(Self {
            p,
            prior: PriorPrecision::Factorised(factor),
            terms: Vec::new(),
        })
    }

    /// Appends one observation term `H^T diag(obs_prec_diag) H`, where `H` has
    /// shape `(m, p)` in CSR format and `obs_prec_diag` has length `m`.
    fn add_diagonal_term(
        &mut self,
        py: Python<'_>,
        m: usize,
        h_indptr: PyReadonlyArray1<'_, i64>,
        h_indices: PyReadonlyArray1<'_, i32>,
        h_data: PyReadonlyArray1<'_, f64>,
        obs_prec_diag: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let ptr_s = contiguous_slice(&h_indptr, "h_indptr")?;
        let idx_s = contiguous_slice(&h_indices, "h_indices")?;
        let dat_s = contiguous_slice(&h_data, "h_data")?;
        let d_s = contiguous_slice(&obs_prec_diag, "obs_prec_diag")?;
        if d_s.len() != m {
            return Err(PyValueError::new_err("obs_prec_diag length must equal m"));
        }
        if d_s.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(PyValueError::new_err(
                "obs_prec_diag must contain finite nonnegative values",
            ));
        }

        let p = self.p;
        let term = py
            .allow_threads(|| {
                let h = CsrMatrix::from_raw(m, p, ptr_s, idx_s, dat_s)?;
                let ht = h.transpose();
                Ok(ObservationTerm {
                    h,
                    ht,
                    prec: ObsPrecisionTerm::Diagonal(d_s.to_vec()),
                })
            })
            .map_err(to_py_err)?;
        self.terms.push(term);
        Ok(())
    }

    /// Appends one observation term `H^T obs_prec_dense H`, where `H` has shape
    /// `(m, p)` in CSR format and `obs_prec_dense` has shape `(m, m)`.
    fn add_dense_term(
        &mut self,
        py: Python<'_>,
        m: usize,
        h_indptr: PyReadonlyArray1<'_, i64>,
        h_indices: PyReadonlyArray1<'_, i32>,
        h_data: PyReadonlyArray1<'_, f64>,
        obs_prec_dense: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        let ptr_s = contiguous_slice(&h_indptr, "h_indptr")?;
        let idx_s = contiguous_slice(&h_indices, "h_indices")?;
        let dat_s = contiguous_slice(&h_data, "h_data")?;
        let ds = obs_prec_dense.shape();
        if ds[0] != m || ds[1] != m {
            return Err(PyValueError::new_err(format!(
                "obs_prec_dense must have shape ({m}, {m}), got ({}, {})",
                ds[0], ds[1]
            )));
        }
        let p_buf = as_c_contiguous_f64(&obs_prec_dense);
        if p_buf.iter().any(|&v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "obs_prec_dense must contain finite values",
            ));
        }

        let p = self.p;
        let p_vec = p_buf.into_owned();
        let term = py
            .allow_threads(|| {
                let h = CsrMatrix::from_raw(m, p, ptr_s, idx_s, dat_s)?;
                let ht = h.transpose();
                Ok(ObservationTerm {
                    h,
                    ht,
                    prec: ObsPrecisionTerm::Dense { m, data: p_vec },
                })
            })
            .map_err(to_py_err)?;
        self.terms.push(term);
        Ok(())
    }

    /// Solves the accumulated posterior precision system for `rhs` of shape
    /// `(p, n_rhs)`, returning `(solution, iterations, converged)`.
    #[pyo3(signature = (rhs, rtol=1e-5, atol=0.0, maxiter=500))]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs: PyReadonlyArray2<'py, f64>,
        rtol: f64,
        atol: f64,
        maxiter: usize,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<usize>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let shape = rhs.shape();
        if shape[0] != self.p {
            return Err(PyValueError::new_err(format!(
                "rhs must have {} rows, got {}",
                self.p, shape[0]
            )));
        }
        let n_rhs = shape[1];
        let rhs_buf = as_c_contiguous_f64(&rhs);
        let cfg = CgConfig {
            rtol,
            atol,
            maxiter,
        };

        let res = py
            .allow_threads(|| match &self.prior {
                PriorPrecision::Explicit(prec_x) => cg::solve_jacobi_multi_rhs_cg(
                    prec_x,
                    &self.terms,
                    rhs_buf.as_ref(),
                    self.p,
                    n_rhs,
                    cfg,
                ),
                PriorPrecision::Factorised(factor) => cg::solve_cholesky_precond_multi_rhs_cg(
                    factor,
                    &self.terms,
                    rhs_buf.as_ref(),
                    self.p,
                    n_rhs,
                    cfg,
                ),
            })
            .map_err(to_py_err)?;

        let sol_arr = res.solution.into_pyarray(py).reshape([self.p, n_rhs])?;
        Ok((
            sol_arr,
            res.iterations.into_pyarray(py),
            res.converged.into_pyarray(py),
        ))
    }

    /// Returns the number of accumulated observation terms currently stored in the solver.
    fn num_terms(&self) -> usize {
        self.terms.len()
    }
}

#[pymodule]
pub fn enif_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(build_grid_lower_csr, m)?)?;
    m.add_function(wrap_pyfunction!(expand_graph_lower_csr, m)?)?;
    m.add_function(wrap_pyfunction!(fit_cholesky_factor_csr, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_ct_c_csr, m)?)?;
    m.add_function(wrap_pyfunction!(linear_boost_ic_regression_csr, m)?)?;
    m.add_function(wrap_pyfunction!(holp_omp_regression_grid_csr, m)?)?;
    m.add_function(wrap_pyfunction!(holp_omp_regression_graph_csr, m)?)?;
    m.add_function(wrap_pyfunction!(holp_omp_regression_global_csr, m)?)?;
    m.add_class::<RustEnIFSolver>()?;
    Ok(())
}
