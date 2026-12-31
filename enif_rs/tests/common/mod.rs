//! Shared random matrix and CSR helpers for `enif_rs` property tests.

#![allow(dead_code)]

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

/// Generate `len` deterministic i.i.d. standard normal draws from `seed`.
pub fn seeded_normal(seed: u64, len: usize) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.sample(StandardNormal)).collect()
}

/// Convert a rectangular `(nrows, ncols)` CSR matrix into a dense row-major buffer.
pub fn csr_to_dense(
    nrows: usize,
    ncols: usize,
    ptr: &[i64],
    idx: &[i32],
    data: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0f64; nrows * ncols];
    for r in 0..nrows {
        for pos in ptr[r] as usize..ptr[r + 1] as usize {
            out[r * ncols + idx[pos] as usize] += data[pos];
        }
    }
    out
}
