//! Structured error types and boundary input validation for `enif_rs`.

use thiserror::Error;

/// Errors returned by `enif_rs` numerical routines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum EnifError {
    /// Input array lengths or matrix dimensions do not agree.
    #[error("dimension mismatch in {context}: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Routine or argument pair where the mismatch occurred.
        context: &'static str,
        /// Expected length or size.
        expected: usize,
        /// Actual observed length or size.
        got: usize,
    },

    /// Floating-point input contains `NaN` or an unexpected infinite value.
    #[error("non-finite floating-point value in `{name}`")]
    NonFiniteInput {
        /// Name of the offending parameter.
        name: &'static str,
    },

    /// Scalar or configuration parameter lies outside its valid mathematical domain.
    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Explanation of the violated constraint.
        reason: String,
    },

    /// Compressed sparse matrix metadata violates CSR/CSC invariants.
    #[error("invalid sparse structure: {reason}")]
    InvalidSparsity {
        /// Description of the violated sparse invariant.
        reason: String,
    },

    /// Numerical degeneracy prevented a valid SPD factorization or solve.
    #[error("numerical failure in {context}: {detail}")]
    NumericalFailure {
        /// Routine where failure occurred.
        context: &'static str,
        /// Diagnostic detail.
        detail: String,
    },
}

/// Result alias using [`EnifError`] for `enif_rs` routines.
pub type EnifResult<T> = Result<T, EnifError>;

/// Checks that every element of `slice` is finite (neither `NaN` nor infinite).
pub(crate) fn validate_all_finite(slice: &[f64], name: &'static str) -> EnifResult<()> {
    if slice.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(EnifError::NonFiniteInput { name })
    }
}

/// Validates CSR or CSC pointer and index invariants once at API entry.
///
/// Returns the verified number of stored nonzeros `nnz = indptr[major_dim]`.
pub(crate) fn validate_cs_structure(
    major_dim: usize,
    minor_dim: usize,
    indptr: &[i64],
    indices: &[i32],
    data_len: Option<usize>,
) -> EnifResult<usize> {
    if minor_dim > i32::MAX as usize || major_dim > i32::MAX as usize {
        return Err(EnifError::InvalidSparsity {
            reason: format!(
                "matrix dimensions ({major_dim}, {minor_dim}) exceed i32 index capacity"
            ),
        });
    }
    if indptr.len() != major_dim + 1 {
        return Err(EnifError::DimensionMismatch {
            context: "sparse indptr",
            expected: major_dim + 1,
            got: indptr.len(),
        });
    }
    if indptr[0] != 0 {
        return Err(EnifError::InvalidSparsity {
            reason: format!("indptr[0] must be 0, got {}", indptr[0]),
        });
    }
    for w in indptr.windows(2) {
        if w[1] < w[0] {
            return Err(EnifError::InvalidSparsity {
                reason: format!("indptr must be non-decreasing, found {} > {}", w[0], w[1]),
            });
        }
    }
    let nnz = indptr[major_dim] as usize;
    if indices.len() != nnz {
        return Err(EnifError::DimensionMismatch {
            context: "sparse indices",
            expected: nnz,
            got: indices.len(),
        });
    }
    if let Some(dlen) = data_len {
        if dlen != nnz {
            return Err(EnifError::DimensionMismatch {
                context: "sparse data",
                expected: nnz,
                got: dlen,
            });
        }
    }
    let minor_i32 = minor_dim as i32;
    for &idx in indices {
        if idx < 0 || idx >= minor_i32 {
            return Err(EnifError::InvalidSparsity {
                reason: format!("sparse index {idx} out of bounds [0, {minor_dim})"),
            });
        }
    }
    Ok(nnz)
}
