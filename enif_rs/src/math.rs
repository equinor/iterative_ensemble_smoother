//! Shared numerical primitives for `enif_rs`.
//!
//! Delegates dense inner products and Cholesky solves to `faer` while providing
//! cache-friendly parallel ensemble standardisation (`ddof = 0`).

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt;
use faer::linalg::matmul::dot::inner_prod;
use faer::reborrow::*;
use faer::{ColRef, Conj, MatMut, Par};
use rayon::prelude::*;

/// Computes the SIMD-accelerated Euclidean inner product `a^T b` over equal-length `f64` slices.
#[inline(always)]
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    inner_prod(
        ColRef::from_slice(a).transpose(),
        Conj::No,
        ColRef::from_slice(b),
        Conj::No,
    )
}

/// Computes the SIMD-accelerated Euclidean inner product `a^T b` over equal-length `f32` slices.
#[inline(always)]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    inner_prod(
        ColRef::from_slice(a).transpose(),
        Conj::No,
        ColRef::from_slice(b),
        Conj::No,
    )
}

/// Returns the scratch space required by [`cholesky_solve_lower_inplace`] at dimension `d`.
pub(crate) fn cholesky_solve_scratch(d: usize) -> StackReq {
    llt::factor::cholesky_in_place_scratch::<f64>(d, Par::Seq, Default::default())
        .or(llt::solve::solve_in_place_scratch::<f64>(d, 1, Par::Seq))
}

/// Factorises the lower triangle of a column-major `d x d` SPD matrix in place
/// (`L L^T = A`) via `faer` and solves `A x = rhs`.
///
/// Returns `false` without panicking if a non-positive or non-finite pivot is
/// encountered or if the computed solution contains non-finite values.
pub(crate) fn cholesky_solve_lower_inplace(
    a_col_major: &mut [f64],
    rhs: &[f64],
    x: &mut [f64],
    d: usize,
    mem: &mut MemBuffer,
) -> bool {
    debug_assert!(a_col_major.len() >= d * d && rhs.len() >= d && x.len() >= d);

    let mut gram = MatMut::from_column_major_slice_mut(&mut a_col_major[..d * d], d, d);
    let stack = MemStack::new(mem);
    if llt::factor::cholesky_in_place(
        gram.rb_mut(),
        Default::default(),
        Par::Seq,
        stack,
        Default::default(),
    )
    .is_err()
    {
        return false;
    }

    x[..d].copy_from_slice(&rhs[..d]);
    let rhs_mat = MatMut::from_column_major_slice_mut(&mut x[..d], d, 1);
    let stack = MemStack::new(mem);
    llt::solve::solve_in_place(gram.rb(), rhs_mat, Par::Seq, stack);
    x[..d].iter().all(|v| v.is_finite())
}

/// Standardises a row-major `(n, p)` matrix into a transposed `(p, n)` buffer
/// using `ddof = 0`, matching `numpy.std` and `sklearn.preprocessing.StandardScaler`.
///
/// Returns `(u_t, sigma)`, where `u_t` holds standardised columns contiguously
/// and `sigma` holds the column standard deviations. Degenerate columns with
/// zero standard deviation are filled with zeros and given `sigma[j] == 0.0`.
pub(crate) fn standardize_transposed(u: &[f64], n: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
    let mut u_t = vec![0.0f64; p * n];
    let mut sigma = vec![0.0f64; p];
    let inv_n = 1.0 / (n as f64);

    u_t.par_chunks_mut(n)
        .zip(sigma.par_iter_mut())
        .enumerate()
        .for_each(|(j, (col_out, sig_out))| {
            let mut sum = 0.0f64;
            for s in 0..n {
                sum += u[s * p + j];
            }
            let mean = sum * inv_n;
            let mut ss = 0.0f64;
            for s in 0..n {
                let d = u[s * p + j] - mean;
                col_out[s] = d;
                ss += d * d;
            }
            let sd = (ss * inv_n).sqrt();
            *sig_out = sd;
            if sd > 0.0 {
                let inv_sd = 1.0 / sd;
                for v in col_out.iter_mut() {
                    *v *= inv_sd;
                }
            } else {
                col_out.fill(0.0);
            }
        });

    (u_t, sigma)
}
