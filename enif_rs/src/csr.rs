//! Compact CSR sparse matrix storage and shared CSR construction utilities.

use crate::error::{validate_all_finite, validate_cs_structure, EnifResult};

/// Compact Compressed Sparse Row (CSR) matrix with `i32` column indices.
///
/// Use [`CsrMatrix::from_raw`] to construct a validated matrix whose `indptr`
/// starts at `0`, is non-decreasing with length `nrows + 1`, and whose
/// `indices` lie in `0..ncols`.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointer array of length `nrows + 1`.
    pub indptr: Vec<usize>,
    /// Column indices of length `nnz`.
    pub indices: Vec<i32>,
    /// Nonzero values of length `nnz`.
    pub data: Vec<f64>,
}

impl CsrMatrix {
    /// Constructs and validates a CSR matrix from raw `(indptr, indices, data)` slices.
    ///
    /// Copies `indptr`, `indices`, and `data` into owned storage after checking
    /// all CSR bounds and verifying that every entry in `data` is finite.
    ///
    /// # Errors
    ///
    /// Returns [`crate::EnifError::InvalidSparsity`] if `nrows` or `ncols` exceeds
    /// `i32::MAX`, `indptr[0] != 0`, `indptr` is not non-decreasing, or any column
    /// index lies outside `[0, ncols)`.
    ///
    /// Returns [`crate::EnifError::DimensionMismatch`] if `indptr.len() != nrows + 1`,
    /// `indices.len() != nnz`, or `data.len() != nnz`, where `nnz = indptr[nrows]`.
    ///
    /// Returns [`crate::EnifError::NonFiniteInput`] if `data` contains `NaN` or infinity.
    ///
    /// # Examples
    ///
    /// ```
    /// use enif_rs::CsrMatrix;
    ///
    /// // 2 x 2 matrix [[2.0, 0.0], [-1.0, 3.0]]
    /// let m = CsrMatrix::from_raw(2, 2, &[0, 1, 3], &[0, 0, 1], &[2.0, -1.0, 3.0]).unwrap();
    /// assert_eq!(m.diagonal(), vec![2.0, 3.0]);
    ///
    /// let mt = m.transpose();
    /// assert_eq!(mt.indices, vec![0, 1, 1]);
    /// assert_eq!(mt.data, vec![2.0, -1.0, 3.0]);
    /// ```
    pub fn from_raw(
        nrows: usize,
        ncols: usize,
        indptr: &[i64],
        indices: &[i32],
        data: &[f64],
    ) -> EnifResult<Self> {
        validate_cs_structure(nrows, ncols, indptr, indices, Some(data.len()))?;
        validate_all_finite(data, "sparse data")?;
        Ok(Self {
            nrows,
            ncols,
            indptr: indptr.iter().map(|&v| v as usize).collect(),
            indices: indices.to_vec(),
            data: data.to_vec(),
        })
    }

    /// Returns the transpose `self^T` in CSR format.
    ///
    /// Because rows of `self` are scanned in ascending order, column indices
    /// within each row of the returned transpose are non-decreasing.
    ///
    /// # Panics
    ///
    /// Panics if `self` violates CSR invariants (for example if public fields
    /// were mutated to contain invalid `indptr` ranges or out-of-bounds `indices`).
    pub fn transpose(&self) -> Self {
        let (indptr, indices, data) =
            transpose_csr_slices(self.nrows, self.ncols, &self.indptr, &self.indices, &self.data);
        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            indptr,
            indices,
            data,
        }
    }

    /// Extracts the main diagonal entries of `self` into a vector of length
    /// `self.nrows.min(self.ncols)`.
    ///
    /// If a row stores duplicate entries at the diagonal column, their values
    /// are summed.
    ///
    /// # Panics
    ///
    /// Panics if `self` violates CSR invariants (invalid `indptr` ranges or
    /// mismatched `indices` and `data` lengths).
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.nrows.min(self.ncols);
        let mut d = vec![0.0f64; n];
        for r in 0..n {
            for idx in self.indptr[r]..self.indptr[r + 1] {
                if self.indices[idx] as usize == r {
                    d[r] += self.data[idx];
                }
            }
        }
        d
    }

    /// Computes `y = self * x` for a single dense vector.
    #[inline]
    pub(crate) fn spmv(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        for (r, yr) in y.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for idx in self.indptr[r]..self.indptr[r + 1] {
                acc += self.data[idx] * x[self.indices[idx] as usize];
            }
            *yr = acc;
        }
    }

    /// Accumulates `y += self * x` for a single dense vector.
    #[inline]
    pub(crate) fn spmv_add(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        for (r, yr) in y.iter_mut().enumerate() {
            let mut acc = *yr;
            for idx in self.indptr[r]..self.indptr[r + 1] {
                acc += self.data[idx] * x[self.indices[idx] as usize];
            }
            *yr = acc;
        }
    }

    /// Computes `x <- self * x` in-place for a lower-triangular matrix (`col <= row`)
    /// and a single dense vector.
    #[inline]
    pub(crate) fn spmv_lower_inplace(&self, x: &mut [f64]) {
        debug_assert_eq!(self.nrows, self.ncols);
        debug_assert_eq!(x.len(), self.nrows);
        for r in (0..self.nrows).rev() {
            let mut acc = 0.0f64;
            for idx in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[idx] as usize;
                debug_assert!(c <= r);
                acc += self.data[idx] * x[c];
            }
            x[r] = acc;
        }
    }

    /// Computes `x <- self * x` in-place for a lower-triangular matrix (`col <= row`)
    /// and a row-major dense block of `k` columns.
    #[inline]
    pub(crate) fn spmm_row_major_lower_inplace(&self, x: &mut [f64], k: usize) {
        debug_assert_eq!(self.nrows, self.ncols);
        debug_assert_eq!(x.len(), self.nrows * k);
        macro_rules! dispatch {
            ($($w:literal),+) => {
                match k {
                    1 => self.spmv_lower_inplace(x),
                    $($w => self.spmm_rm_lower_inplace_const::<$w>(x),)+
                    _ => {
                        let mut acc = vec![0.0f64; k];
                        for r in (0..self.nrows).rev() {
                            acc.fill(0.0);
                            for idx in self.indptr[r]..self.indptr[r + 1] {
                                let c = self.indices[idx] as usize;
                                debug_assert!(c <= r);
                                let a = self.data[idx];
                                let x_row = &x[c * k..(c + 1) * k];
                                for j in 0..k {
                                    acc[j] += a * x_row[j];
                                }
                            }
                            x[r * k..(r + 1) * k].copy_from_slice(&acc);
                        }
                    }
                }
            };
        }
        dispatch!(2, 3, 4);
    }

    #[inline]
    fn spmm_rm_lower_inplace_const<const K: usize>(&self, x: &mut [f64]) {
        for r in (0..self.nrows).rev() {
            let mut acc = [0.0f64; K];
            for idx in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[idx] as usize;
                debug_assert!(c <= r);
                let a = self.data[idx];
                let x_row = &x[c * K..(c + 1) * K];
                for j in 0..K {
                    acc[j] += a * x_row[j];
                }
            }
            x[r * K..(r + 1) * K].copy_from_slice(&acc);
        }
    }

    /// Computes `y = self * x` for a row-major dense block of `k` columns.
    #[inline]
    pub(crate) fn spmm_row_major(&self, x: &[f64], y: &mut [f64], k: usize) {
        debug_assert_eq!(x.len(), self.ncols * k);
        debug_assert_eq!(y.len(), self.nrows * k);
        self.spmm_rm_dispatch::<false>(x, y, k);
    }

    /// Accumulates `y += self * x` for a row-major dense block of `k` columns.
    #[inline]
    pub(crate) fn spmm_row_major_add(&self, x: &[f64], y: &mut [f64], k: usize) {
        debug_assert_eq!(x.len(), self.ncols * k);
        debug_assert_eq!(y.len(), self.nrows * k);
        self.spmm_rm_dispatch::<true>(x, y, k);
    }

    #[inline]
    fn spmm_rm_const<const K: usize, const ADD: bool>(&self, x: &[f64], y: &mut [f64]) {
        for (r, y_row) in y.chunks_exact_mut(K).enumerate() {
            let mut acc = [0.0f64; K];
            if ADD {
                acc.copy_from_slice(y_row);
            }
            for idx in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[idx] as usize;
                let a = self.data[idx];
                let x_row = &x[c * K..(c + 1) * K];
                for j in 0..K {
                    acc[j] += a * x_row[j];
                }
            }
            y_row.copy_from_slice(&acc);
        }
    }

    #[inline]
    fn spmm_rm_dispatch<const ADD: bool>(&self, x: &[f64], y: &mut [f64], k: usize) {
        macro_rules! dispatch {
            ($($w:literal),+) => {
                match k {
                    1 => {
                        if ADD {
                            self.spmv_add(x, y);
                        } else {
                            self.spmv(x, y);
                        }
                    }
                    $($w => self.spmm_rm_const::<$w, ADD>(x, y),)+
                    _ => {
                        for (r, y_row) in y.chunks_exact_mut(k).enumerate() {
                            if !ADD {
                                y_row.fill(0.0);
                            }
                            for idx in self.indptr[r]..self.indptr[r + 1] {
                                let c = self.indices[idx] as usize;
                                let a = self.data[idx];
                                let x_row = &x[c * k..(c + 1) * k];
                                for j in 0..k {
                                    y_row[j] += a * x_row[j];
                                }
                            }
                        }
                    }
                }
            };
        }
        dispatch!(2, 3, 4, 5, 6, 7, 8);
    }
}

/// Transposes a validated CSR matrix represented as slices into CSR `(indptr, indices, data)`.
pub(crate) fn transpose_csr_slices<I: Copy + TryInto<usize>>(
    nrows: usize,
    ncols: usize,
    indptr: &[I],
    indices: &[i32],
    data: &[f64],
) -> (Vec<usize>, Vec<i32>, Vec<f64>) {
    let mut counts = vec![0usize; ncols];
    for &c in indices {
        counts[c as usize] += 1;
    }
    let mut t_indptr = vec![0usize; ncols + 1];
    for j in 0..ncols {
        t_indptr[j + 1] = t_indptr[j] + counts[j];
    }
    let nnz = indices.len();
    let mut t_indices = vec![0i32; nnz];
    let mut t_data = vec![0.0f64; nnz];
    let mut cursor = t_indptr[..ncols].to_vec();
    for r in 0..nrows {
        let start = indptr[r].try_into().ok().unwrap();
        let end = indptr[r + 1].try_into().ok().unwrap();
        for idx in start..end {
            let c = indices[idx] as usize;
            let dst = cursor[c];
            cursor[c] += 1;
            t_indices[dst] = r as i32;
            t_data[dst] = data[idx];
        }
    }
    (t_indptr, t_indices, t_data)
}

/// Flattens per-row column-index vectors into CSR `(indptr, indices)` arrays.
pub(crate) fn flatten_pattern_rows(rows: Vec<Vec<i32>>) -> (Vec<i64>, Vec<i32>) {
    let mut indptr = Vec::with_capacity(rows.len() + 1);
    indptr.push(0i64);
    let mut nnz = 0usize;
    for r in &rows {
        nnz += r.len();
        indptr.push(nnz as i64);
    }
    let mut indices = Vec::with_capacity(nnz);
    for r in rows {
        indices.extend_from_slice(&r);
    }
    (indptr, indices)
}

/// Flattens per-row `(indices, values)` pairs into CSR `(indptr, indices, data)` arrays.
pub(crate) fn flatten_weighted_rows(
    rows: Vec<(Vec<i32>, Vec<f64>)>,
) -> (Vec<i64>, Vec<i32>, Vec<f64>) {
    let mut indptr = Vec::with_capacity(rows.len() + 1);
    indptr.push(0i64);
    let mut nnz = 0usize;
    for (cols, _) in &rows {
        nnz += cols.len();
        indptr.push(nnz as i64);
    }
    let mut indices = Vec::with_capacity(nnz);
    let mut data = Vec::with_capacity(nnz);
    for (cols, vals) in rows {
        indices.extend_from_slice(&cols);
        data.extend_from_slice(&vals);
    }
    (indptr, indices, data)
}
