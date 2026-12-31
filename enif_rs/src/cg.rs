//! Matrix-free Block Conjugate Gradient solvers backed by
//! `faer::matrix_free::conjugate_gradient`.
//!
//! # Mathematical Governance
//!
//! Solves the accumulated EnIF-MDA posterior increment system at step `l`
//! (Lunde, 2026, arXiv:2501.09016v2, Sec. 4.2 Eqs. (36)--(39), App. A, and
//! App. F Eqs. (63)--(64)):
//!
//! ```text
//! (Lambda_x + sum_{k=1..=l} H_k^T Lambda_{eps+r,k} H_k) Delta_X = RHS
//! ```
//!
//! where `Lambda_{eps+r,k} = (alpha_k R + C_{r,k})^{-1}` is either diagonal or
//! dense (matching `SPDSolver`) and
//! `RHS = H_l^T Lambda_{eps+r,l} (D_{obs,l} - Y_{l-1})` has shape `(p, n_rhs)`.
//!
//! Two matrix-free Block-CG entry points are provided:
//!
//! - [`solve_jacobi_multi_rhs_cg`]: Uses an explicit sparse prior precision
//!   `Lambda_x` with a hoisted exact Jacobi diagonal preconditioner wrapped in
//!   `faer::diag::DiagRef`.
//! - [`solve_cholesky_precond_multi_rhs_cg`]: Keeps the Stage 2 lower-triangular
//!   reverse-Cholesky factor `C` (`Lambda_x = C^T C`) without forming `C^T C`,
//!   applies `C^T (C v)` matrix-free, and preconditions with
//!   `M^{-1} = C^{-1} C^{-T}` via `faer::sparse::linalg::triangular_solve`.
//!
//! In both paths, active right-hand sides are partitioned into deterministic
//! balanced blocks of at most 8 (Jacobi) or 4 (prior-Cholesky) columns and
//! solved in parallel across cores.
//! Each block scales column `j` by `c / tau_j`, where
//! `tau_j = max(rtol * ||b_j||_2, atol)` and `c = 1 / max_j (||b_j||_2 / tau_j)`,
//! so the Frobenius stopping criterion `||R_scaled||_F < c` guarantees
//! `||A x_j - b_j||_2 < tau_j` for every column individually.

use std::fmt;

use faer::diag::DiagRef;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::matmul;
use faer::linalg::qr::col_pivoting::factor::{qr_in_place, qr_in_place_scratch};
use faer::linalg::qr::no_pivoting::factor::recommended_block_size;
use faer::matrix_free::conjugate_gradient::{
    conjugate_gradient, conjugate_gradient_scratch, CgError, CgParams,
};
use faer::matrix_free::{InitialGuessStatus, LinOp, Precond};
use faer::reborrow::*;
use faer::sparse::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_lower_triangular_transpose_in_place,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Accum, Conj, Mat, MatMut, MatRef, Par};
use rayon::prelude::*;

pub use crate::csr::CsrMatrix;
use crate::error::{validate_all_finite, EnifError, EnifResult};

/// Maximum Block-CG width per parallel chunk for explicit-precision Jacobi solves.
///
/// Widths up to 8 amortise CSR reads of `prec_x` across SIMD lanes and reduce
/// Jacobi iterations while bounding per-thread temporary workspace on large grids.
const MAX_BLOCK_W_JACOBI: usize = 8;

/// Maximum Block-CG width per parallel chunk for factorised prior-Cholesky solves.
///
/// Prior-Cholesky preconditioning converges in roughly 7 to 12 iterations
/// regardless of grid size; width 4 matches `faer`'s 4-column sparse triangular
/// solve kernel while cutting per-thread CG workspace by 3x on large grids.
const MAX_BLOCK_W_CHOLESKY: usize = 4;

/// Stopping tolerances for multi-RHS Conjugate Gradient solves.
#[derive(Debug, Clone, Copy)]
pub struct CgConfig {
    /// Relative residual tolerance in `||r||_2 <= max(rtol * ||b||_2, atol)` (default `1e-5`).
    pub rtol: f64,
    /// Absolute residual tolerance (default `0.0`).
    pub atol: f64,
    /// Maximum CG iterations per block of right-hand sides (default `500`).
    pub maxiter: usize,
}

impl Default for CgConfig {
    fn default() -> Self {
        Self {
            rtol: 1e-5,
            atol: 0.0,
            maxiter: 500,
        }
    }
}

impl CgConfig {
    fn validate(&self) -> EnifResult<()> {
        if !(self.rtol.is_finite() && self.rtol >= 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "rtol",
                reason: format!("rtol must be finite and >= 0, got {}", self.rtol),
            });
        }
        if !(self.atol.is_finite() && self.atol >= 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "atol",
                reason: format!("atol must be finite and >= 0, got {}", self.atol),
            });
        }
        Ok(())
    }
}

/// Observation-error precision term `Lambda_{eps+r,k}` for one MDA step.
pub enum ObsPrecisionTerm {
    /// Purely diagonal observation precision vector of length `m`.
    Diagonal(Vec<f64>),
    /// Dense symmetric positive-definite observation precision matrix of shape `(m, m)` in row-major order.
    Dense {
        /// Observation count `m`.
        m: usize,
        /// Row-major matrix entries of length `m * m`.
        data: Vec<f64>,
    },
}

/// One accumulated MDA observation term `H_k^T Lambda_{eps+r,k} H_k`.
pub struct ObservationTerm {
    /// Linearised forward operator `H_k` of shape `(m, p)`.
    pub h: CsrMatrix,
    /// Precomputed transpose `H_k^T` of shape `(p, m)` (equal to `h.transpose()`)
    /// for lock-free CSR `SpMM`.
    pub ht: CsrMatrix,
    /// Effective observation precision `Lambda_{eps+r,k}`.
    pub prec: ObsPrecisionTerm,
}

impl ObservationTerm {
    fn validate(&self, p: usize) -> EnifResult<()> {
        let m = self.h.nrows;
        if self.h.ncols != p {
            return Err(EnifError::DimensionMismatch {
                context: "observation term H ncols",
                expected: p,
                got: self.h.ncols,
            });
        }
        if self.ht.nrows != p {
            return Err(EnifError::DimensionMismatch {
                context: "observation term H^T nrows",
                expected: p,
                got: self.ht.nrows,
            });
        }
        if self.ht.ncols != m {
            return Err(EnifError::DimensionMismatch {
                context: "observation term H^T ncols",
                expected: m,
                got: self.ht.ncols,
            });
        }
        match &self.prec {
            ObsPrecisionTerm::Diagonal(d) => {
                if d.len() != m {
                    return Err(EnifError::DimensionMismatch {
                        context: "diagonal observation precision",
                        expected: m,
                        got: d.len(),
                    });
                }
                validate_all_finite(d, "obs_prec_diag")?;
            }
            ObsPrecisionTerm::Dense { m: dm, data } => {
                if *dm != m {
                    return Err(EnifError::DimensionMismatch {
                        context: "dense observation precision dimension",
                        expected: m,
                        got: *dm,
                    });
                }
                if data.len() != m * m {
                    return Err(EnifError::DimensionMismatch {
                        context: "dense observation precision data",
                        expected: m * m,
                        got: data.len(),
                    });
                }
                validate_all_finite(data, "obs_prec_dense")?;
            }
        }
        Ok(())
    }

    /// Accumulates exact diagonal entries of `H_k^T Lambda_{eps+r,k} H_k`
    /// into `diag` (matching `SPDSolver._solve_cg`'s `matvec_M`).
    fn accumulate_diagonal(&self, diag: &mut [f64]) {
        match &self.prec {
            ObsPrecisionTerm::Diagonal(w) => {
                for row in 0..self.h.nrows {
                    let wr = w[row];
                    for idx in self.h.indptr[row]..self.h.indptr[row + 1] {
                        let col = self.h.indices[idx] as usize;
                        let hv = self.h.data[idx];
                        diag[col] += wr * hv * hv;
                    }
                }
            }
            ObsPrecisionTerm::Dense { m, data } => {
                // Exact diagonal: diag_j += sum_{a, b} H_{a,j} P_{a,b} H_{b,j} using H^T.
                let m_dim = *m;
                for col in 0..self.ht.nrows {
                    let s = self.ht.indptr[col];
                    let e = self.ht.indptr[col + 1];
                    let mut acc = 0.0f64;
                    for p_a in s..e {
                        let row_a = self.ht.indices[p_a] as usize;
                        let ha = self.ht.data[p_a];
                        let p_row = &data[row_a * m_dim..(row_a + 1) * m_dim];
                        for p_b in s..e {
                            let row_b = self.ht.indices[p_b] as usize;
                            acc += ha * p_row[row_b] * self.ht.data[p_b];
                        }
                    }
                    diag[col] += acc;
                }
            }
        }
    }

    fn apply_single_add(
        &self,
        x: &[f64],
        out: &mut [f64],
        hv_buf: &mut [f64],
        phv_buf: &mut [f64],
        par: Par,
    ) {
        let m = self.h.nrows;
        if m == 0 {
            return;
        }
        let hv = &mut hv_buf[..m];
        self.h.spmv(x, hv);
        match &self.prec {
            ObsPrecisionTerm::Diagonal(d) => {
                for i in 0..m {
                    hv[i] *= d[i];
                }
                self.ht.spmv_add(hv, out);
            }
            ObsPrecisionTerm::Dense { m: dm, data } => {
                debug_assert_eq!(*dm, m);
                let phv = &mut phv_buf[..m];
                let p_mat = MatRef::from_row_major_slice(data, m, m);
                let hv_mat = MatRef::from_column_major_slice(hv, m, 1);
                let phv_mat = MatMut::from_column_major_slice_mut(phv, m, 1);
                matmul(phv_mat, Accum::Replace, p_mat, hv_mat, 1.0f64, par);
                self.ht.spmv_add(phv, out);
            }
        }
    }

    fn apply_block_add(
        &self,
        x_rm: &[f64],
        y_rm: &mut [f64],
        hv_rm: &mut [f64],
        phv_rm: &mut [f64],
        k: usize,
        par: Par,
    ) {
        let m = self.h.nrows;
        if m == 0 {
            return;
        }
        let hv = &mut hv_rm[..m * k];
        self.h.spmm_row_major(x_rm, hv, k);
        match &self.prec {
            ObsPrecisionTerm::Diagonal(d) => {
                for (i, row) in hv.chunks_exact_mut(k).enumerate() {
                    let di = d[i];
                    for v in row.iter_mut() {
                        *v *= di;
                    }
                }
                self.ht.spmm_row_major_add(hv, y_rm, k);
            }
            ObsPrecisionTerm::Dense { m: dm, data } => {
                debug_assert_eq!(*dm, m);
                let phv = &mut phv_rm[..m * k];
                let p_mat = MatRef::from_row_major_slice(data, m, m);
                let hv_mat = MatRef::from_row_major_slice(hv, m, k);
                let phv_mat = MatMut::from_row_major_slice_mut(phv, m, k);
                matmul(phv_mat, Accum::Replace, p_mat, hv_mat, 1.0f64, par);
                self.ht.spmm_row_major_add(phv, y_rm, k);
            }
        }
    }
}

/// Validated lower-triangular sparse reverse-Cholesky factor `C` (`Lambda_x = C^T C`).
///
/// Caches `C` in CSR, `C^T` in CSR (equivalently `C` in CSC), and `usize` CSC
/// row indices with the strictly positive diagonal guaranteed first in every column
/// for zero-allocation calls to `faer::sparse::linalg::triangular_solve`.
#[derive(Debug, Clone)]
pub struct LowerTriangularFactor {
    /// Matrix dimension `p` of the square factor `C`.
    p: usize,
    /// Lower-triangular factor `C` in CSR format.
    c_csr: CsrMatrix,
    /// Transpose `C^T` in CSR format (equivalently `C` in CSC format).
    ct_csr: CsrMatrix,
    /// CSC row indices of `C` as `usize` for `faer::sparse::SparseColMatRef`.
    c_csc_row_idx: Vec<usize>,
}

impl LowerTriangularFactor {
    /// Validates a lower-triangular CSR factor `c_csr` and precomputes its CSC view.
    ///
    /// `c_csr` must be square (`p x p`), every stored entry must satisfy `j <= i`,
    /// and every row `i` must contain exactly one strictly positive finite diagonal
    /// entry `C[i, i] > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`EnifError::DimensionMismatch`] if `c_csr.nrows != c_csr.ncols`,
    /// [`EnifError::NonFiniteInput`] if any entry in `c_csr.data` is non-finite,
    /// [`EnifError::InvalidSparsity`] if an upper-triangular entry (`j > i`) is
    /// present or a row has missing or duplicate diagonal entries, or
    /// [`EnifError::NumericalFailure`] if any diagonal entry is `<= 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use enif_rs::{CsrMatrix, LowerTriangularFactor};
    ///
    /// let c_csr = CsrMatrix::from_raw(2, 2, &[0, 1, 3], &[0, 0, 1], &[2.0, -0.5, 3.0]).unwrap();
    /// let factor = LowerTriangularFactor::from_csr(c_csr).unwrap();
    /// assert_eq!(factor.dim(), 2);
    /// assert_eq!(factor.nnz(), 3);
    /// ```
    pub fn from_csr(c_csr: CsrMatrix) -> EnifResult<Self> {
        let p = c_csr.nrows;
        if c_csr.ncols != p {
            return Err(EnifError::DimensionMismatch {
                context: "lower-triangular factor shape",
                expected: p,
                got: c_csr.ncols,
            });
        }
        validate_all_finite(&c_csr.data, "cholesky factor data")?;

        for row in 0..p {
            let mut diag_count = 0usize;
            for idx in c_csr.indptr[row]..c_csr.indptr[row + 1] {
                let col = c_csr.indices[idx] as usize;
                if col > row {
                    return Err(EnifError::InvalidSparsity {
                        reason: format!(
                            "upper-triangular entry ({row}, {col}) in lower-triangular factor"
                        ),
                    });
                }
                if col == row {
                    diag_count += 1;
                    let val = c_csr.data[idx];
                    if !(val.is_finite() && val > 0.0) {
                        return Err(EnifError::NumericalFailure {
                            context: "LowerTriangularFactor::from_csr",
                            detail: format!(
                                "diagonal entry ({row}, {row}) must be finite and > 0, got {val}"
                            ),
                        });
                    }
                }
            }
            if diag_count == 0 {
                return Err(EnifError::InvalidSparsity {
                    reason: format!("missing diagonal entry at row {row}"),
                });
            }
            if diag_count > 1 {
                return Err(EnifError::InvalidSparsity {
                    reason: format!("duplicate diagonal entry at row {row}"),
                });
            }
        }

        // Because `c_csr` is lower-triangular with a unique diagonal per row and
        // `CsrMatrix::transpose()` visits rows `0..p` in ascending order, every
        // column `j` of CSC `C` (row `j` of `ct_csr`) automatically begins with
        // the diagonal `(j, j)` followed by rows `i > j` in non-decreasing order.
        let ct_csr = c_csr.transpose();
        let c_csc_row_idx: Vec<usize> = ct_csr.indices.iter().map(|&v| v as usize).collect();
        for j in 0..p {
            debug_assert_eq!(c_csc_row_idx[ct_csr.indptr[j]], j);
        }

        Ok(Self {
            p,
            c_csr,
            ct_csr,
            c_csc_row_idx,
        })
    }

    /// Returns the dimension `p` of the square factor.
    pub fn dim(&self) -> usize {
        self.p
    }

    /// Returns the number of stored nonzero entries in `C`.
    pub fn nnz(&self) -> usize {
        self.c_csr.data.len()
    }

    #[inline]
    fn as_csc_ref(&self) -> SparseColMatRef<'_, usize, f64> {
        let sym = SymbolicSparseColMatRef::new_unsorted_checked(
            self.p,
            self.p,
            &self.ct_csr.indptr,
            None,
            &self.c_csc_row_idx,
        );
        SparseColMatRef::new(sym, &self.ct_csr.data)
    }
}

/// Packs a column-major `(p, k)` `faer::MatRef` into a contiguous row-major buffer.
#[inline]
fn pack_col_to_row_major(rhs: MatRef<'_, f64>, x_rm: &mut [f64]) {
    let p = rhs.nrows();
    let k = rhs.ncols();
    for j in 0..k {
        if let Some(col) = rhs.col(j).try_as_col_major() {
            let slice = col.as_slice();
            for r in 0..p {
                x_rm[r * k + j] = slice[r];
            }
        } else {
            for r in 0..p {
                x_rm[r * k + j] = rhs[(r, j)];
            }
        }
    }
}

/// Unpacks a contiguous row-major `(p, k)` buffer into a column-major `faer::MatMut`.
#[inline]
fn unpack_row_to_col_major(y_rm: &[f64], mut out: MatMut<'_, f64>) {
    let p = out.nrows();
    let k = out.ncols();
    for j in 0..k {
        if let Some(col) = out.rb_mut().col_mut(j).try_as_col_major_mut() {
            let slice = col.as_slice_mut();
            for r in 0..p {
                slice[r] = y_rm[r * k + j];
            }
        } else {
            for r in 0..p {
                out[(r, j)] = y_rm[r * k + j];
            }
        }
    }
}

/// Matrix-free linear operator `A = Lambda_x + sum_k H_k^T Lambda_{eps+r,k} H_k`.
struct EnifOperator<'a> {
    p: usize,
    max_m: usize,
    prec_x: &'a CsrMatrix,
    terms: &'a [ObservationTerm],
}

impl fmt::Debug for EnifOperator<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnifOperator")
            .field("p", &self.p)
            .field("n_terms", &self.terms.len())
            .finish()
    }
}

impl<'a> EnifOperator<'a> {
    fn new(prec_x: &'a CsrMatrix, terms: &'a [ObservationTerm]) -> Self {
        let max_m = terms.iter().map(|t| t.h.nrows).max().unwrap_or(0);
        Self {
            p: prec_x.nrows,
            max_m,
            prec_x,
            terms,
        }
    }
}

impl LinOp<f64> for EnifOperator<'_> {
    fn nrows(&self) -> usize {
        self.p
    }

    fn ncols(&self) -> usize {
        self.p
    }

    fn apply_scratch(&self, rhs_ncols: usize, _par: Par) -> StackReq {
        let p_buf = StackReq::new::<f64>(self.p * rhs_ncols);
        let m_buf = StackReq::new::<f64>(self.max_m * rhs_ncols);
        StackReq::all_of(&[p_buf, p_buf, m_buf, m_buf])
    }

    fn apply(
        &self,
        mut out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        let k = rhs.ncols();
        if k == 0 || self.p == 0 {
            return;
        }
        if k == 1 {
            if let (Some(x_col), Some(y_col)) = (
                rhs.col(0).try_as_col_major(),
                out.rb_mut().col_mut(0).try_as_col_major_mut(),
            ) {
                let x_slice = x_col.as_slice();
                let y_slice = y_col.as_slice_mut();
                let (mut hv_buf, stack) = stack.make_with(self.max_m, |_| 0.0f64);
                let (mut phv_buf, _) = stack.make_with(self.max_m, |_| 0.0f64);
                self.prec_x.spmv(x_slice, y_slice);
                for term in self.terms {
                    term.apply_single_add(x_slice, y_slice, &mut hv_buf, &mut phv_buf, par);
                }
                return;
            }
        }

        // Pack column-major `(p, k)` into row-major `(p, k)` so sparse matrix-matrix
        // products stream each CSR row once across contiguous SIMD lanes.
        let (mut x_rm, stack) = stack.make_with(self.p * k, |_| 0.0f64);
        let (mut y_rm, stack) = stack.make_with(self.p * k, |_| 0.0f64);
        let (mut hv_rm, stack) = stack.make_with(self.max_m * k, |_| 0.0f64);
        let (mut phv_rm, _) = stack.make_with(self.max_m * k, |_| 0.0f64);

        pack_col_to_row_major(rhs, &mut x_rm);
        self.prec_x.spmm_row_major(&x_rm, &mut y_rm, k);
        for term in self.terms {
            term.apply_block_add(&x_rm, &mut y_rm, &mut hv_rm, &mut phv_rm, k, par);
        }
        unpack_row_to_col_major(&y_rm, out);
    }

    fn conj_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

/// Matrix-free factorised linear operator `A = C^T C + sum_k H_k^T Lambda_{eps+r,k} H_k`.
struct FactorisedEnifOperator<'a> {
    p: usize,
    max_m: usize,
    factor: &'a LowerTriangularFactor,
    terms: &'a [ObservationTerm],
}

impl fmt::Debug for FactorisedEnifOperator<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FactorisedEnifOperator")
            .field("p", &self.p)
            .field("n_terms", &self.terms.len())
            .finish()
    }
}

impl<'a> FactorisedEnifOperator<'a> {
    fn new(factor: &'a LowerTriangularFactor, terms: &'a [ObservationTerm]) -> Self {
        let max_m = terms.iter().map(|t| t.h.nrows).max().unwrap_or(0);
        Self {
            p: factor.p,
            max_m,
            factor,
            terms,
        }
    }
}

impl LinOp<f64> for FactorisedEnifOperator<'_> {
    fn nrows(&self) -> usize {
        self.p
    }

    fn ncols(&self) -> usize {
        self.p
    }

    fn apply_scratch(&self, rhs_ncols: usize, _par: Par) -> StackReq {
        let p_buf = StackReq::new::<f64>(self.p * rhs_ncols);
        let m_buf = StackReq::new::<f64>(self.max_m * rhs_ncols);
        StackReq::all_of(&[p_buf, p_buf, m_buf, m_buf])
    }

    fn apply(
        &self,
        mut out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        let k = rhs.ncols();
        if k == 0 || self.p == 0 {
            return;
        }
        if k == 1 {
            if let (Some(x_col), Some(y_col)) = (
                rhs.col(0).try_as_col_major(),
                out.rb_mut().col_mut(0).try_as_col_major_mut(),
            ) {
                let x_slice = x_col.as_slice();
                let y_slice = y_col.as_slice_mut();
                let (mut cx_buf, stack) = stack.make_with(self.p, |_| 0.0f64);
                let (mut hv_buf, stack) = stack.make_with(self.max_m, |_| 0.0f64);
                let (mut phv_buf, _) = stack.make_with(self.max_m, |_| 0.0f64);
                self.factor.c_csr.spmv(x_slice, &mut cx_buf);
                self.factor.ct_csr.spmv(&cx_buf, y_slice);
                for term in self.terms {
                    term.apply_single_add(x_slice, y_slice, &mut hv_buf, &mut phv_buf, par);
                }
                return;
            }
        }

        // Apply observation terms first, then overwrite `x_rm` in-place with `C @ x_rm`
        // (lower-triangular reverse sweep) and accumulate `C^T @ (C @ x_rm)` into `y_rm`.
        let (mut x_rm, stack) = stack.make_with(self.p * k, |_| 0.0f64);
        let (mut y_rm, stack) = stack.make_with(self.p * k, |_| 0.0f64);
        let (mut hv_rm, stack) = stack.make_with(self.max_m * k, |_| 0.0f64);
        let (mut phv_rm, _) = stack.make_with(self.max_m * k, |_| 0.0f64);

        pack_col_to_row_major(rhs, &mut x_rm);
        for term in self.terms {
            term.apply_block_add(&x_rm, &mut y_rm, &mut hv_rm, &mut phv_rm, k, par);
        }
        self.factor.c_csr.spmm_row_major_lower_inplace(&mut x_rm, k);
        self.factor.ct_csr.spmm_row_major_add(&x_rm, &mut y_rm, k);
        unpack_row_to_col_major(&y_rm, out);
    }

    fn conj_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

/// Exact prior-Cholesky preconditioner `M^{-1} = C^{-1} C^{-T}` backed by
/// `faer::sparse::linalg::triangular_solve`.
struct CholeskyPrecond<'a> {
    factor: &'a LowerTriangularFactor,
}

impl fmt::Debug for CholeskyPrecond<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CholeskyPrecond")
            .field("p", &self.factor.p)
            .finish()
    }
}

impl LinOp<f64> for CholeskyPrecond<'_> {
    fn nrows(&self) -> usize {
        self.factor.p
    }

    fn ncols(&self) -> usize {
        self.factor.p
    }

    fn apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        StackReq::EMPTY
    }

    fn apply(
        &self,
        mut out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        out.copy_from(rhs);
        self.apply_in_place(out, par, stack);
    }

    fn conj_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

impl Precond<f64> for CholeskyPrecond<'_> {
    fn apply_in_place_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        StackReq::EMPTY
    }

    fn apply_in_place(&self, mut rhs: MatMut<'_, f64>, par: Par, _stack: &mut MemStack) {
        let c = self.factor.as_csc_ref();
        solve_lower_triangular_transpose_in_place(c, Conj::No, rhs.rb_mut(), par);
        solve_lower_triangular_in_place(c, Conj::No, rhs, par);
    }

    fn conj_apply_in_place(&self, rhs: MatMut<'_, f64>, par: Par, stack: &mut MemStack) {
        self.apply_in_place(rhs, par, stack);
    }
}

/// Output of a multi-RHS Conjugate Gradient solve.
#[derive(Debug, Clone)]
pub struct CgSolveResult {
    /// Solution matrix `Delta_X` of shape `(p, n_rhs)` stored row-major.
    pub solution: Vec<f64>,
    /// CG iteration count performed for each right-hand side.
    pub iterations: Vec<usize>,
    /// Whether each right-hand side satisfied the stopping tolerance.
    pub converged: Vec<bool>,
}

/// Partitions `n_items` into deterministic balanced chunks of width at most `max_block`.
fn balanced_chunks(n_items: usize, max_block: usize) -> Vec<(usize, usize)> {
    if n_items == 0 {
        return Vec::new();
    }
    let n_chunks = n_items.div_ceil(max_block);
    let base = n_items / n_chunks;
    let rem = n_items % n_chunks;
    let mut chunks = Vec::with_capacity(n_chunks);
    let mut start = 0usize;
    for i in 0..n_chunks {
        let width = base + usize::from(i < rem);
        chunks.push((start, width));
        start += width;
    }
    chunks
}

/// Computes column scaling factors and the matching Frobenius tolerance `abs_tol`
/// so that `||R_scaled||_F <= abs_tol` implies `||A x_j - b_j||_2 <= tau[j]`
/// for every column `j` in `cols`.
fn compute_block_scaling(cols: &[usize], col_norm: &[f64], tau: &[f64]) -> (Vec<f64>, f64) {
    let mut max_ratio = 0.0f64;
    let mut any_zero_tau = false;
    for &orig_j in cols {
        if tau[orig_j] == 0.0 {
            any_zero_tau = true;
        } else {
            max_ratio = max_ratio.max(col_norm[orig_j] / tau[orig_j]);
        }
    }
    if any_zero_tau || max_ratio == 0.0 {
        let scales = cols.iter().map(|&orig_j| col_norm[orig_j]).collect();
        (scales, 0.0)
    } else {
        let abs_tol = 1.0 / max_ratio;
        let scales = cols.iter().map(|&orig_j| tau[orig_j] / abs_tol).collect();
        (scales, abs_tol)
    }
}

/// Evaluates exact per-column residuals `||A x_j - b_j||_2` and compares them against `abs_tol`.
fn evaluate_block_residuals<Op: LinOp<f64>>(
    op: &Op,
    x: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    abs_tol: f64,
    mem: &mut MemBuffer,
) -> (Vec<bool>, Vec<f64>, Vec<f64>) {
    let p = op.nrows();
    let width = x.ncols();
    let mut ax = Mat::<f64>::zeros(p, width);
    let stack = MemStack::new(mem);
    op.apply(ax.as_mut(), x, Par::Seq, stack);

    let mut conv = Vec::with_capacity(width);
    let mut r_norms = Vec::with_capacity(width);
    let mut b_norms = Vec::with_capacity(width);
    for j in 0..width {
        let mut r_sq = 0.0f64;
        let mut b_sq = 0.0f64;
        for r in 0..p {
            let d = ax[(r, j)] - b[(r, j)];
            r_sq += d * d;
            b_sq += b[(r, j)] * b[(r, j)];
        }
        let rn = r_sq.sqrt();
        let bn = b_sq.sqrt();
        conv.push(rn.is_finite() && rn <= abs_tol);
        r_norms.push(rn);
        b_norms.push(bn);
    }
    (conv, r_norms, b_norms)
}

/// Computes a column-pivoted thin QR reduction `B ~= Q_r * R_orig` for a
/// multi-column block `B` of shape `(p, k)`.
///
/// Drops numerically rank-deficient directions whose residual contribution is
/// strictly below `0.05 * abs_tol`, returning orthonormal `Q_r` (`p x r`),
/// unpermuted `R_orig` (`r x k`), and whether any column was truncated (`r < k`).
fn orthonormalize_block_rhs(b: MatRef<'_, f64>, abs_tol: f64) -> (Mat<f64>, Mat<f64>, bool) {
    let p = b.nrows();
    let k = b.ncols();
    let size = p.min(k);

    let mut qr = b.to_owned();
    let block_size = recommended_block_size::<f64>(p, k);
    let mut q_coeff = Mat::<f64>::zeros(block_size, size);
    let mut perm_fwd = vec![0usize; k];
    let mut perm_bwd = vec![0usize; k];

    let qr_req = qr_in_place_scratch::<usize, f64>(p, k, block_size, Par::Seq, Default::default());
    let mut qr_mem = MemBuffer::new(qr_req);
    qr_in_place(
        qr.as_mut(),
        q_coeff.as_mut(),
        &mut perm_fwd,
        &mut perm_bwd,
        Par::Seq,
        MemStack::new(&mut qr_mem),
        Default::default(),
    );

    let r00 = qr[(0, 0)].abs();
    let base_drop = 1e-13 * r00;
    let drop_tol = if abs_tol > 0.0 {
        base_drop.min(0.05 * abs_tol / (k as f64).sqrt())
    } else {
        1e-14 * r00
    };

    let mut rank = 0usize;
    for i in 0..size {
        if qr[(i, i)].abs() > drop_tol {
            rank += 1;
        } else {
            break;
        }
    }
    rank = rank.max(1);

    let mut q_thin = Mat::<f64>::zeros(p, size);
    for i in 0..size {
        q_thin[(i, i)] = 1.0;
    }
    let apply_req =
        apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(p, block_size, size);
    let mut apply_mem = MemBuffer::new(apply_req);
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        qr.as_ref().subcols(0, size),
        q_coeff.as_ref(),
        Conj::No,
        q_thin.as_mut(),
        Par::Seq,
        MemStack::new(&mut apply_mem),
    );

    let q_r = if rank == size {
        q_thin
    } else {
        q_thin.as_ref().subcols(0, rank).to_owned()
    };
    let mut r_orig = Mat::<f64>::zeros(rank, k);
    for c in 0..k {
        let orig_col = perm_fwd[c];
        let max_row = rank.min(c + 1);
        for row in 0..max_row {
            r_orig[(row, orig_col)] = qr[(row, c)];
        }
    }

    (q_r, r_orig, rank < k)
}

/// Fill a newly allocated column-major `(p, cols.len())` matrix with scaled RHS columns.
fn build_scaled_block(rhs: &[f64], p: usize, n_rhs: usize, cols: &[usize], col_scale: &[f64]) -> Mat<f64> {
    let mut b = Mat::<f64>::zeros(p, cols.len());
    for (local_j, &orig_j) in cols.iter().enumerate() {
        let inv_s = 1.0 / col_scale[local_j];
        let col = b
            .as_mut()
            .col_mut(local_j)
            .try_as_col_major_mut()
            .expect("newly allocated faer::Mat is column-major")
            .as_slice_mut();
        for r in 0..p {
            col[r] = rhs[r * n_rhs + orig_j] * inv_s;
        }
    }
    b
}

/// Solves a single scaled column `A x = b` via scalar (`k = 1`) `faer` CG.
///
/// Used as a breakdown-free fallback if un-reorthogonalised Block-CG loses
/// Gram-matrix rank on a small or nearly singular block.
fn solve_single_column_faer<Op: LinOp<f64>, Pc: Precond<f64>>(
    op: &Op,
    precond: &Pc,
    b_col: MatRef<'_, f64>,
    abs_tol: f64,
    maxiter: usize,
) -> EnifResult<(Mat<f64>, usize, bool)> {
    let p = op.nrows();
    let mut x = Mat::<f64>::zeros(p, 1);
    let mut params = CgParams::default();
    params.initial_guess = InitialGuessStatus::MaybeNonZero;
    params.abs_tolerance = abs_tol;
    params.rel_tolerance = 0.0;
    params.max_iters = maxiter;

    let req = conjugate_gradient_scratch(precond, op, 1, Par::Seq)
        .or(op.apply_scratch(1, Par::Seq));
    let mut mem = MemBuffer::new(req);
    let res = conjugate_gradient(
        x.as_mut(),
        precond,
        op,
        b_col,
        params,
        |_| {},
        Par::Seq,
        MemStack::new(&mut mem),
    );
    match res {
        Ok(info) => Ok((x, info.iter_count, true)),
        Err(CgError::NoConvergence { .. }) => {
            let (conv, _, _) =
                evaluate_block_residuals(op, x.as_ref(), b_col, abs_tol, &mut mem);
            Ok((x, maxiter, conv[0]))
        }
        Err(CgError::NonPositiveDefiniteOperator) => Err(EnifError::NumericalFailure {
            context: "solve_block_cg",
            detail: "system operator was detected as non-positive-definite".to_string(),
        }),
        Err(CgError::NonPositiveDefinitePreconditioner) => Err(EnifError::NumericalFailure {
            context: "solve_block_cg",
            detail: "preconditioner was detected as non-positive-definite".to_string(),
        }),
    }
}

struct ChunkOutput<'a> {
    cols: &'a [usize],
    x: Mat<f64>,
    col_scale: Vec<f64>,
    col_iters: Vec<usize>,
    col_conv: Vec<bool>,
}

/// Runs the shared parallel balanced-chunk Block-CG driver over any matrix-free
/// SPD operator `op` and preconditioner `precond`, enforcing exact per-column
/// residual bounds.
fn solve_block_cg<Op: LinOp<f64>, Pc: Precond<f64>>(
    op: &Op,
    precond: &Pc,
    rhs: &[f64],
    p: usize,
    n_rhs: usize,
    max_block: usize,
    cfg: CgConfig,
) -> EnifResult<CgSolveResult> {
    // Compute per-column norms and target tolerances tau_j = max(rtol * ||b_j||_2, atol).
    let mut col_norm_sq = vec![0.0f64; n_rhs];
    for r in 0..p {
        let row = &rhs[r * n_rhs..(r + 1) * n_rhs];
        for j in 0..n_rhs {
            col_norm_sq[j] += row[j] * row[j];
        }
    }
    let mut col_norm = vec![0.0f64; n_rhs];
    let mut tau = vec![0.0f64; n_rhs];
    let mut active_cols = Vec::with_capacity(n_rhs);
    for j in 0..n_rhs {
        let bn = col_norm_sq[j].sqrt();
        col_norm[j] = bn;
        let tj = (cfg.rtol * bn).max(cfg.atol);
        tau[j] = tj;
        if bn > tj && bn > 0.0 {
            active_cols.push(j);
        }
    }

    let mut solution = vec![0.0f64; p * n_rhs];
    let mut iterations = vec![0usize; n_rhs];
    let mut converged = vec![true; n_rhs];
    if active_cols.is_empty() {
        return Ok(CgSolveResult {
            solution,
            iterations,
            converged,
        });
    }

    let chunks = balanced_chunks(active_cols.len(), max_block);

    let chunk_results: EnifResult<Vec<ChunkOutput<'_>>> = chunks
        .into_par_iter()
        .map(|(off, width)| {
            let cols = &active_cols[off..off + width];
            let (col_scale, abs_tol) = compute_block_scaling(cols, &col_norm, &tau);

            let b = build_scaled_block(rhs, p, n_rhs, cols, &col_scale);
            if width == 1 {
                let (x, iters, ok) =
                    solve_single_column_faer(op, precond, b.as_ref(), abs_tol, cfg.maxiter)?;
                return Ok(ChunkOutput {
                    cols,
                    x,
                    col_scale,
                    col_iters: vec![iters],
                    col_conv: vec![ok],
                });
            }

            // Orthonormalise multi-column RHS via column-pivoted QR so rank-deficient
            // blocks (e.g. m < width observations or collinear ensemble draws) never
            // feed singular Gram matrices into Block-CG. Drop `b` before allocating
            // CG workspace to minimise peak memory on large grids.
            let (q_r, r_orig, truncated) = orthonormalize_block_rhs(b.as_ref(), abs_tol);
            drop(b);
            let rank = q_r.ncols();
            let q_tol = if truncated { 0.95 * abs_tol } else { abs_tol };

            let mut y = Mat::<f64>::zeros(p, rank);
            // Use `MaybeNonZero` with zero-initialised `y` to avoid upstream faer 0.24.4
            // bug #326 where `InitialGuessStatus::Zero` reads uninitialised residual memory.
            let mut params = CgParams::default();
            params.initial_guess = InitialGuessStatus::MaybeNonZero;
            params.abs_tolerance = q_tol;
            params.rel_tolerance = 0.0;
            params.max_iters = cfg.maxiter;

            let req = conjugate_gradient_scratch(precond, op, rank, Par::Seq);
            let mut mem = MemBuffer::new(req);
            let res = conjugate_gradient(
                y.as_mut(),
                precond,
                op,
                q_r.as_ref(),
                params,
                |_| {},
                Par::Seq,
                MemStack::new(&mut mem),
            );
            drop(q_r);

            match res {
                Ok(info) => {
                    drop(mem);
                    let mut x = Mat::<f64>::zeros(p, width);
                    matmul(
                        x.as_mut(),
                        Accum::Replace,
                        y.as_ref(),
                        r_orig.as_ref(),
                        1.0f64,
                        Par::Seq,
                    );
                    Ok(ChunkOutput {
                        cols,
                        x,
                        col_scale,
                        col_iters: vec![info.iter_count; width],
                        col_conv: vec![true; width],
                    })
                }
                Err(CgError::NoConvergence { .. }) => {
                    drop(mem);
                    let mut x = Mat::<f64>::zeros(p, width);
                    matmul(
                        x.as_mut(),
                        Accum::Replace,
                        y.as_ref(),
                        r_orig.as_ref(),
                        1.0f64,
                        Par::Seq,
                    );
                    drop(y);
                    let b = build_scaled_block(rhs, p, n_rhs, cols, &col_scale);
                    let mut eval_mem = MemBuffer::new(op.apply_scratch(width, Par::Seq));
                    let (mut col_conv, r_norms, b_norms) = evaluate_block_residuals(
                        op,
                        x.as_ref(),
                        b.as_ref(),
                        abs_tol,
                        &mut eval_mem,
                    );
                    drop(eval_mem);
                    let mut col_iters = vec![cfg.maxiter; width];

                    // Detect late-iteration Block-CG numerical breakdown (non-finite iterate,
                    // residual blow-up, or block Krylov dimension saturating p) and retry
                    // affected columns via breakdown-free scalar CG (`k = 1`).
                    let saturated =
                        rank > 1 && rank.saturating_mul(cfg.maxiter) >= p && cfg.maxiter > 1;
                    for j in 0..width {
                        let broke = !r_norms[j].is_finite() || r_norms[j] > b_norms[j] * 1.01;
                        if !col_conv[j] && rank > 1 && (broke || saturated) {
                            let (xj, it_j, ok_j) = solve_single_column_faer(
                                op,
                                precond,
                                b.as_ref().subcols(j, 1),
                                abs_tol,
                                cfg.maxiter,
                            )?;
                            for r in 0..p {
                                x[(r, j)] = xj[(r, 0)];
                            }
                            col_iters[j] = it_j;
                            col_conv[j] = ok_j;
                        }
                    }
                    Ok(ChunkOutput {
                        cols,
                        x,
                        col_scale,
                        col_iters,
                        col_conv,
                    })
                }
                Err(
                    CgError::NonPositiveDefiniteOperator
                    | CgError::NonPositiveDefinitePreconditioner,
                ) => {
                    drop(mem);
                    drop(y);
                    let b = build_scaled_block(rhs, p, n_rhs, cols, &col_scale);
                    // Retry each column via scalar CG (`k = 1`) to distinguish spurious
                    // Block-CG Gram-matrix cancellation from a genuinely non-SPD system.
                    let mut x = Mat::<f64>::zeros(p, width);
                    let mut col_iters = vec![0usize; width];
                    let mut col_conv = vec![false; width];
                    for j in 0..width {
                        let (xj, it_j, ok_j) = solve_single_column_faer(
                            op,
                            precond,
                            b.as_ref().subcols(j, 1),
                            abs_tol,
                            cfg.maxiter,
                        )?;
                        for r in 0..p {
                            x[(r, j)] = xj[(r, 0)];
                        }
                        col_iters[j] = it_j;
                        col_conv[j] = ok_j;
                    }
                    Ok(ChunkOutput {
                        cols,
                        x,
                        col_scale,
                        col_iters,
                        col_conv,
                    })
                }
            }
        })
        .collect();

    for chunk in chunk_results? {
        for (local_j, &orig_j) in chunk.cols.iter().enumerate() {
            iterations[orig_j] = chunk.col_iters[local_j];
            converged[orig_j] = chunk.col_conv[local_j];
            let s = chunk.col_scale[local_j];
            let col = chunk
                .x
                .as_ref()
                .col(local_j)
                .try_as_col_major()
                .expect("newly allocated faer::Mat is column-major")
                .as_slice();
            for r in 0..p {
                solution[r * n_rhs + orig_j] = col[r] * s;
            }
        }
    }

    Ok(CgSolveResult {
        solution,
        iterations,
        converged,
    })
}

fn validate_common_solve_inputs(
    terms: &[ObservationTerm],
    rhs: &[f64],
    p: usize,
    n_rhs: usize,
    cfg: CgConfig,
) -> EnifResult<()> {
    cfg.validate()?;
    for term in terms {
        term.validate(p)?;
    }
    if rhs.len() != p * n_rhs {
        return Err(EnifError::DimensionMismatch {
            context: "rhs",
            expected: p * n_rhs,
            got: rhs.len(),
        });
    }
    validate_all_finite(rhs, "rhs")?;
    Ok(())
}

/// Solves the accumulated EnIF-MDA system with Jacobi-preconditioned Block Conjugate Gradient.
///
/// Solves `(prec_x + sum_k H_k^T Lambda_{eps+r,k} H_k) X = B` for `n_rhs`
/// right-hand sides in parallel, where `prec_x` is the explicit `p x p` sparse
/// prior precision, `terms` holds the accumulated [`ObservationTerm`]s, and
/// `rhs` is the `(p, n_rhs)` row-major right-hand side matrix `B`. Hoists the
/// exact diagonal of the full system operator once as a Jacobi preconditioner.
///
/// Stopping tolerances and iteration limits are given by `cfg` ([`CgConfig`]).
/// Returns a [`CgSolveResult`] containing the `(p, n_rhs)` row-major solution,
/// per-column iteration counts, and convergence flags.
///
/// # Errors
///
/// Returns [`EnifError::DimensionMismatch`] if `prec_x` is not `p x p`, any
/// [`ObservationTerm`] disagrees with `p` or its observation count `m`, or
/// `rhs.len() != p * n_rhs`.
///
/// Returns [`EnifError::InvalidParameter`] if `cfg.rtol` or `cfg.atol` is
/// negative or non-finite.
///
/// Returns [`EnifError::NonFiniteInput`] if `rhs` or any observation precision
/// contains non-finite values.
///
/// Returns [`EnifError::NumericalFailure`] if the operator or preconditioner is
/// detected as non-positive-definite during CG.
///
/// # Examples
///
/// ```
/// use enif_rs::{solve_jacobi_multi_rhs_cg, CgConfig, CsrMatrix};
///
/// // Solve diag(2.0, 4.0) * x = [2.0, 8.0]^T.
/// let prec_x = CsrMatrix::from_raw(2, 2, &[0, 1, 2], &[0, 1], &[2.0, 4.0]).unwrap();
/// let rhs = vec![2.0, 8.0];
/// let res = solve_jacobi_multi_rhs_cg(&prec_x, &[], &rhs, 2, 1, CgConfig::default()).unwrap();
/// assert!(res.converged[0]);
/// assert!((res.solution[0] - 1.0).abs() < 1e-12);
/// assert!((res.solution[1] - 2.0).abs() < 1e-12);
/// ```
pub fn solve_jacobi_multi_rhs_cg(
    prec_x: &CsrMatrix,
    terms: &[ObservationTerm],
    rhs: &[f64],
    p: usize,
    n_rhs: usize,
    cfg: CgConfig,
) -> EnifResult<CgSolveResult> {
    if prec_x.nrows != p || prec_x.ncols != p {
        return Err(EnifError::DimensionMismatch {
            context: "prec_x shape",
            expected: p,
            got: if prec_x.nrows != p {
                prec_x.nrows
            } else {
                prec_x.ncols
            },
        });
    }
    validate_common_solve_inputs(terms, rhs, p, n_rhs, cfg)?;
    if p == 0 || n_rhs == 0 {
        return Ok(CgSolveResult {
            solution: vec![0.0f64; p * n_rhs],
            iterations: vec![0usize; n_rhs],
            converged: vec![true; n_rhs],
        });
    }

    // Compute hoisted Jacobi diagonal once before iterations.
    let mut diag = prec_x.diagonal();
    for term in terms {
        term.accumulate_diagonal(&mut diag);
    }
    let inv_diag: Vec<f64> = diag
        .into_iter()
        .map(|d| if d > 1e-15 { 1.0 / d } else { 1.0 })
        .collect();

    let op = EnifOperator::new(prec_x, terms);
    let precond = DiagRef::from_slice(&inv_diag);
    solve_block_cg(&op, &precond, rhs, p, n_rhs, MAX_BLOCK_W_JACOBI, cfg)
}

/// Solves the accumulated EnIF-MDA system with prior-Cholesky-preconditioned
/// Block Conjugate Gradient.
///
/// Solves `(C^T C + sum_k H_k^T Lambda_{eps+r,k} H_k) X = B` for `n_rhs`
/// right-hand sides in parallel without forming `C^T C` explicitly. Applies
/// `C^T (C v)` matrix-free from `factor` ([`LowerTriangularFactor`]) and
/// preconditions with `M^{-1} = C^{-1} C^{-T}` via
/// `faer::sparse::linalg::triangular_solve`, while monitoring the exact
/// unpreconditioned Euclidean residual for every column.
///
/// `terms` holds the accumulated [`ObservationTerm`]s, `rhs` is the `(p, n_rhs)`
/// row-major right-hand side matrix `B`, and `cfg` ([`CgConfig`]) controls
/// stopping tolerances and iteration limits. Returns a [`CgSolveResult`] with
/// the `(p, n_rhs)` row-major solution, per-column iteration counts, and
/// convergence flags.
///
/// # Errors
///
/// Returns [`EnifError::DimensionMismatch`] if `factor.dim() != p`, any
/// [`ObservationTerm`] disagrees with `p` or its observation count `m`, or
/// `rhs.len() != p * n_rhs`.
///
/// Returns [`EnifError::InvalidParameter`] if `cfg.rtol` or `cfg.atol` is
/// negative or non-finite.
///
/// Returns [`EnifError::NonFiniteInput`] if `rhs` or any observation precision
/// contains non-finite values.
///
/// Returns [`EnifError::NumericalFailure`] if the operator or preconditioner is
/// detected as non-positive-definite during CG.
///
/// # Examples
///
/// ```
/// use enif_rs::{
///     solve_cholesky_precond_multi_rhs_cg, CgConfig, CsrMatrix, LowerTriangularFactor,
/// };
///
/// // C = diag(2.0, 3.0) -> C^T C = diag(4.0, 9.0), solve for b = [4.0, 18.0]^T.
/// let c_csr = CsrMatrix::from_raw(2, 2, &[0, 1, 2], &[0, 1], &[2.0, 3.0]).unwrap();
/// let factor = LowerTriangularFactor::from_csr(c_csr).unwrap();
/// let rhs = vec![4.0, 18.0];
/// let res =
///     solve_cholesky_precond_multi_rhs_cg(&factor, &[], &rhs, 2, 1, CgConfig::default()).unwrap();
/// assert!(res.converged[0]);
/// assert!((res.solution[0] - 1.0).abs() < 1e-12);
/// assert!((res.solution[1] - 2.0).abs() < 1e-12);
/// ```
pub fn solve_cholesky_precond_multi_rhs_cg(
    factor: &LowerTriangularFactor,
    terms: &[ObservationTerm],
    rhs: &[f64],
    p: usize,
    n_rhs: usize,
    cfg: CgConfig,
) -> EnifResult<CgSolveResult> {
    if factor.p != p {
        return Err(EnifError::DimensionMismatch {
            context: "cholesky factor shape",
            expected: p,
            got: factor.p,
        });
    }
    validate_common_solve_inputs(terms, rhs, p, n_rhs, cfg)?;
    if p == 0 || n_rhs == 0 {
        return Ok(CgSolveResult {
            solution: vec![0.0f64; p * n_rhs],
            iterations: vec![0usize; n_rhs],
            converged: vec![true; n_rhs],
        });
    }

    let op = FactorisedEnifOperator::new(factor, terms);
    let precond = CholeskyPrecond { factor };
    solve_block_cg(&op, &precond, rhs, p, n_rhs, MAX_BLOCK_W_CHOLESKY, cfg)
}
