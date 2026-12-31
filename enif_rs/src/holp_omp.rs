//! Sparse forward-operator estimation via Block-Diverse Coarse-to-Fine
//! Ridge-HOLP Screening and Local Ridge-OMP with EBIC Stopping.
//!
//! # Mathematical Governance
//!
//! Learns a sparse linearised observation operator `H` of shape `(m, p)`
//! mapping ensemble states `U` (`(n, p)`) to simulated responses `Y` (`(n, m)`)
//! in `O(n^2 p + n^3)` one-time setup (amortised over all `m` responses) plus
//! `O(m n^2 + m (p / b + q b) n)` per-response coarse-to-fine screening (or
//! `O(m p n)` in global mode without a block partition), combining three
//! high-dimensional statistical components:
//!
//! - **Ridge-HOLP screening** (Wang & Leng, 2016, *JRSS-B* 78(3):589–611,
//!   Sec. 2.1 Eq. (1), Sec. 3.1, Sec. 3.2 Theorem 3, Secs. 4–5, and
//!   Supplementary Materials Part A; corrigendum Wang, Leng & Boot, 2021,
//!   *JRSS-B* 83(4):880–881): standardises `U` and `Y` column-wise to mean `0`
//!   and unit variance (Sec. 3.1), forms the shared `n x n` sample Gram matrix
//!   `G_n = U_std U_std^T` (`O(n^2 p)`, Sec. 2.1), factorises `G_n + gamma I_n`
//!   once, and solves `Q = (G_n + gamma I_n)^{-1} Y_std`. Because centering
//!   makes `G_n` rank-degenerate (`G_n 1_n = 0`), a positive ridge `gamma > 0`
//!   is required (Sec. 2.1). By the Sherman–Morrison–Woodbury identity
//!   (Sec. 2.1; SM Part A),
//!   `U_std^T Q = (U_std^T U_std + gamma I_p)^{-1} U_std^T Y_std`, which under
//!   the SVD `U_std = V D U^T` applies Tikhonov-damped whitening
//!   `U diag(d_k^2 / (d_k^2 + gamma)) U^T`, interpolating between pure HOLP
//!   (`gamma -> 0^+`, exact projection `U U^T`, Eq. (1)) and marginal SIS
//!   (`gamma -> infinity`, `U_std^T Y_std`; Fan & Lv, 2008, *JRSS-B* 70(5),
//!   Sec. 2.1 Eq. (2)).
//!   - *Ridge parameter choice*: Wang & Leng (2016, Sec. 3.2, Theorem 3; proof
//!     in SM Part C, Eqs. (36)–(46)) establish screening consistency for
//!     `r = o(n^{1 - (5/2) tau - kappa})` (e.g., fixed `r = 10` in Secs. 4–5
//!     Fig. 6 and SM Part D Fig. S.1) under feature-expansion asymptotics where
//!     `cond(Sigma) <= c_4 n^tau`. By contrast, in spatial data assimilation
//!     refining a mesh on a fixed physical domain `Omega` causes `(1 / p) G_n`
//!     to converge to a compact `L^2(Omega)` covariance operator whose
//!     eigenvalues decay rapidly; a fixed `r` would let `r / p -> 0` and
//!     amplify high-frequency noise as `p` grows. This implementation therefore
//!     uses trace-scaled `gamma = holp_ridge_frac * tr(G_n) / n = c * p_active`
//!     (regularising `(1 / p_active) G_n + c I_n`), which keeps screening
//!     invariant to mesh refinement across both rough and smooth random fields
//!     (a fixed `r` on non-degenerate inputs remains obtainable via
//!     `holp_ridge_frac = r / p_active`).
//!   - *Theoretical caveat*: Wang, Leng & Boot (2021) showed that Lemma 5 in
//!     SM Part C (on which Theorems 1–3 rely) requires an additional Gaussian
//!     precision-matrix homogeneity condition (C1) that rules out general
//!     covariance structures (including local sparse-precision GMRFs). Ridge-HOLP
//!     is therefore used here as an empirically effective whitening screener
//!     paired with local Ridge-OMP, EBIC selection, and a gated residual pass.
//! - **Coarse-to-fine block-diverse screening** (Fan & Lv, 2008, *JRSS-B*
//!   70(5), Sec. 4.1.2; Mendoza & Rusu, 2014, arXiv:1412.0680): groups the `p`
//!   parameters into contiguous blocks on the Stage 1 grid or conditional-
//!   independence graph `G` (distinct from Wang & Leng's sample-partitioning
//!   Divide-HOLP in Sec. 5), scores unit-normalised block centroids in `f32`
//!   via batched `faer` GEMM, and retains the top `per_block` cells from each
//!   of the top `q_blocks` blocks. Enforcing per-block diversity avoids
//!   correlation-blob saturation on fine 3D grids (`p >= 200_000`). Note that
//!   coarse scores evaluate `|sum_{j in B} beta_j(gamma)| / ||sum_{j in B} u_j||_2`,
//!   so sharp intra-block cancelling dipoles rely on Pass 2 or global mode
//!   (`blocks = None`).
//! - **Local Ridge-OMP with EBIC stopping and gated residual pass** (Pati,
//!   Rezaiifar & Krishnaprasad, 1993; Rubinstein, Zibulevsky & Elad, 2008;
//!   Chen & Chen, 2008, *Biometrika* 95(3), Sec. 2; Fan & Lv, 2008, *JRSS-B*
//!   70(5), Sec. 4.1.1; Wang & Leng, 2016, Sec. 4 & Sec. 4.4): fits each
//!   response in `f64` over its candidate pool using incremental Cholesky
//!   factorisation of `X_S^T X_S + lambda I_k`, exact effective degrees of
//!   freedom `df_k = k - lambda ||L^{-1}||_F^2`, and Extended BIC
//!   `n ln(RSS_k / n) + df_k ln(n) + 2 gamma_ebic k ln(p)` (using the standard
//!   `k ln(p)` upper bound for `ln C(p, k)`). Responses whose standardised
//!   residual MSE still exceeds `res_gate` run one gated second Ridge-HOLP pass
//!   on their zero-mean residuals (analogous to ISIS in Fan & Lv, 2008,
//!   Sec. 4.1.1 and Iterative-HOLP in Wang & Leng, 2016, Sec. 4) to recover
//!   masked or non-local sensitivities.

use std::cmp::Ordering;
use std::collections::VecDeque;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use rayon::prelude::*;

use crate::error::{validate_all_finite, validate_cs_structure, EnifError, EnifResult};
use crate::math::{dot_f32, dot_f64, standardize_transposed};

/// Contiguous block partition of the `p` state parameters for coarse-to-fine
/// screening.
///
/// Stored in CSR-like layout where block `b` contains parameter indices
/// `members[ptr[b]..ptr[b + 1]]`. Every parameter index in `0..num_params`
/// appears in at most one block (and exactly one block for partitions built by
/// [`BlockPartition::from_grid`] or [`BlockPartition::from_graph`]).
#[derive(Debug, Clone)]
pub struct BlockPartition {
    /// Block start offsets of length `num_blocks + 1`.
    pub ptr: Vec<usize>,
    /// Parameter indices grouped by block.
    pub members: Vec<u32>,
    /// Total parameter count `p`.
    pub num_params: usize,
}

impl BlockPartition {
    /// Partitions a 2D or 3D Cartesian grid `(nx, ny, nz)` (x fastest, then y,
    /// then z) into contiguous `(bx, by, bz)` blocks.
    ///
    /// Boundary dimensions that are not multiples of `(bx, by, bz)` produce
    /// smaller edge blocks cleanly without padding or dropping cells.
    ///
    /// # Errors
    ///
    /// Returns [`EnifError::InvalidParameter`] if any grid or block dimension
    /// is zero, if `nx * ny * nz` overflows `usize`, or if `p > i32::MAX as usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use enif_rs::BlockPartition;
    ///
    /// let part = BlockPartition::from_grid(5, 5, 2, 4, 4, 4).unwrap();
    /// assert_eq!(part.num_blocks(), 4);
    /// assert_eq!(part.members.len(), 50);
    /// ```
    pub fn from_grid(
        nx: usize,
        ny: usize,
        nz: usize,
        bx: usize,
        by: usize,
        bz: usize,
    ) -> EnifResult<Self> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(EnifError::InvalidParameter {
                name: "grid",
                reason: "grid dimensions (nx, ny, nz) must all be positive".to_string(),
            });
        }
        if bx == 0 || by == 0 || bz == 0 {
            return Err(EnifError::InvalidParameter {
                name: "block_size",
                reason: "block dimensions (bx, by, bz) must all be positive".to_string(),
            });
        }
        let p = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| EnifError::InvalidParameter {
                name: "grid",
                reason: "grid size overflows usize".to_string(),
            })?;
        if p > i32::MAX as usize {
            return Err(EnifError::InvalidParameter {
                name: "grid",
                reason: format!("grid size {p} exceeds i32 index capacity"),
            });
        }

        let n_bx = nx.div_ceil(bx);
        let n_by = ny.div_ceil(by);
        let n_bz = nz.div_ceil(bz);
        let n_blk = n_bx * n_by * n_bz;
        let n_xy = nx * ny;

        let mut ptr = Vec::with_capacity(n_blk + 1);
        let mut members = Vec::with_capacity(p);
        ptr.push(0usize);

        for ibz in 0..n_bz {
            let z0 = ibz * bz;
            let z1 = (z0 + bz).min(nz);
            for iby in 0..n_by {
                let y0 = iby * by;
                let y1 = (y0 + by).min(ny);
                for ibx in 0..n_bx {
                    let x0 = ibx * bx;
                    let x1 = (x0 + bx).min(nx);
                    for iz in z0..z1 {
                        let z_off = iz * n_xy;
                        for iy in y0..y1 {
                            let y_off = z_off + iy * nx;
                            for ix in x0..x1 {
                                members.push((y_off + ix) as u32);
                            }
                        }
                    }
                    ptr.push(members.len());
                }
            }
        }

        Ok(Self {
            ptr,
            members,
            num_params: p,
        })
    }

    /// Partitions a general undirected CSR graph `(adj_indptr, adj_indices)` on
    /// `p` vertices into contiguous BFS balls of at most `max_block_size` nodes.
    ///
    /// # Errors
    ///
    /// Returns [`EnifError::InvalidParameter`] if `max_block_size == 0`, or an
    /// [`EnifError::InvalidSparsity`] / [`EnifError::DimensionMismatch`] if the
    /// CSR adjacency structure is malformed.
    pub fn from_graph(
        p: usize,
        adj_indptr: &[i64],
        adj_indices: &[i32],
        max_block_size: usize,
    ) -> EnifResult<Self> {
        if max_block_size == 0 {
            return Err(EnifError::InvalidParameter {
                name: "max_block_size",
                reason: "max_block_size must be positive".to_string(),
            });
        }
        validate_cs_structure(p, p, adj_indptr, adj_indices, None)?;
        if p == 0 {
            return Ok(Self {
                ptr: vec![0],
                members: Vec::new(),
                num_params: 0,
            });
        }

        let mut visited = vec![false; p];
        let mut ptr = Vec::with_capacity(p.div_ceil(max_block_size) + 1);
        let mut members = Vec::with_capacity(p);
        let mut queue = VecDeque::with_capacity(max_block_size);
        ptr.push(0usize);

        for seed in 0..p {
            if visited[seed] {
                continue;
            }
            visited[seed] = true;
            queue.clear();
            queue.push_back(seed);
            let start_len = members.len();
            members.push(seed as u32);

            while let Some(u) = queue.pop_front() {
                if members.len() - start_len >= max_block_size {
                    break;
                }
                let s = adj_indptr[u] as usize;
                let e = adj_indptr[u + 1] as usize;
                for &raw_v in &adj_indices[s..e] {
                    let v = raw_v as usize;
                    if !visited[v] {
                        visited[v] = true;
                        members.push(v as u32);
                        if members.len() - start_len >= max_block_size {
                            break;
                        }
                        queue.push_back(v);
                    }
                }
            }
            ptr.push(members.len());
        }

        Ok(Self {
            ptr,
            members,
            num_params: p,
        })
    }

    /// Returns the number of coarse blocks in the partition.
    pub fn num_blocks(&self) -> usize {
        self.ptr.len().saturating_sub(1)
    }

    fn validate_for(&self, p: usize) -> EnifResult<()> {
        if self.num_params != p {
            return Err(EnifError::DimensionMismatch {
                context: "block partition num_params",
                expected: p,
                got: self.num_params,
            });
        }
        if self.ptr.is_empty() || self.ptr[0] != 0 || *self.ptr.last().unwrap() != self.members.len()
        {
            return Err(EnifError::InvalidSparsity {
                reason: "block partition ptr bounds do not match members length".to_string(),
            });
        }
        for w in self.ptr.windows(2) {
            if w[1] < w[0] {
                return Err(EnifError::InvalidSparsity {
                    reason: "block partition ptr must be non-decreasing".to_string(),
                });
            }
        }
        for &idx in &self.members {
            if (idx as usize) >= p {
                return Err(EnifError::InvalidSparsity {
                    reason: format!("block member index {idx} out of bounds [0, {p})"),
                });
            }
        }
        Ok(())
    }
}

/// Configuration for Ridge-HOLP screening and local Ridge-OMP regression.
#[derive(Debug, Clone, Copy)]
pub struct HolpOmpConfig {
    /// Relative ridge fraction `c > 0` for the trace-scaled sample-space
    /// Ridge-HOLP operator `G_n + (c * tr(G_n) / n) I_n` (default `0.10`).
    ///
    /// Because standardised columns satisfy `tr(G_n) / n = p_active`, this
    /// sets `gamma = c * p_active`, regularising `(1 / p_active) G_n + c I_n`
    /// so screening stays invariant to spatial mesh refinement across both
    /// rough and smooth random fields (rather than Wang & Leng's fixed-`r`
    /// feature-expansion regime in *JRSS-B* 78(3), Sec. 3.2 Theorem 3 &
    /// Secs. 4–5; a fixed `r` can still be matched via `c = r / p_active`).
    pub holp_ridge_frac: f64,
    /// Number of top coarse blocks expanded in Pass 1 when a [`BlockPartition`]
    /// is supplied (default `32`).
    pub q_blocks: usize,
    /// Number of top parameters retained per expanded coarse block (default `2`,
    /// giving `q_blocks * per_block = 64` diverse candidates).
    pub per_block: usize,
    /// Number of global top-`K` candidates retained in Pass 1 when no
    /// [`BlockPartition`] is supplied (default `64`).
    pub global_top_k: usize,
    /// Maximum screening passes: `1` for single-pass, `2` for a gated residual
    /// pass recovering masked or non-local sensitivities (default `2`).
    pub max_passes: usize,
    /// Number of top coarse blocks expanded in Pass 2 (default `16`).
    pub q_blocks_pass2: usize,
    /// Global top-`K` residual candidates added in Pass 2 when no block
    /// partition is supplied (default `32`).
    pub global_top_k_pass2: usize,
    /// Standardised Pass-1 residual MSE threshold above which Pass 2 is
    /// triggered for a response row (default `0.15`).
    pub res_gate: f64,
    /// Minimum standardised residual MSE drop required to accept the Pass-2 fit
    /// over the Pass-1 fit (default `0.03`).
    pub min_pass2_gain: f64,
    /// Local ridge penalty `lambda >= 0` on the selected support
    /// `(X_S^T X_S + lambda I_k)` (default `3.0`).
    pub ridge_lambda: f64,
    /// Extended BIC penalty weight `gamma_ebic >= 0` on Pass 1 (default `0.5`).
    pub ebic_gamma: f64,
    /// Extended BIC penalty weight `gamma_ebic >= 0` on Pass 2 (default `0.65`).
    pub ebic_gamma_pass2: f64,
    /// Maximum number of nonzero predictors selected per response row (default `20`).
    pub max_k: usize,
    /// Number of consecutive non-improving OMP steps tolerated before stopping
    /// (default `2`).
    pub patience: usize,
}

impl Default for HolpOmpConfig {
    fn default() -> Self {
        Self {
            holp_ridge_frac: 0.10,
            q_blocks: 32,
            per_block: 2,
            global_top_k: 64,
            max_passes: 2,
            q_blocks_pass2: 16,
            global_top_k_pass2: 32,
            res_gate: 0.15,
            min_pass2_gain: 0.03,
            ridge_lambda: 3.0,
            ebic_gamma: 0.5,
            ebic_gamma_pass2: 0.65,
            max_k: 20,
            patience: 2,
        }
    }
}

impl HolpOmpConfig {
    fn validate(&self) -> EnifResult<()> {
        if !(self.holp_ridge_frac.is_finite() && self.holp_ridge_frac > 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "holp_ridge_frac",
                reason: format!(
                    "holp_ridge_frac must be finite and > 0, got {}",
                    self.holp_ridge_frac
                ),
            });
        }
        if self.q_blocks == 0 || self.per_block == 0 || self.global_top_k == 0 {
            return Err(EnifError::InvalidParameter {
                name: "screening",
                reason: "q_blocks, per_block, and global_top_k must all be positive".to_string(),
            });
        }
        if self.max_passes == 0 || self.max_passes > 2 {
            return Err(EnifError::InvalidParameter {
                name: "max_passes",
                reason: format!("max_passes must be 1 or 2, got {}", self.max_passes),
            });
        }
        if self.max_passes == 2 && (self.q_blocks_pass2 == 0 || self.global_top_k_pass2 == 0) {
            return Err(EnifError::InvalidParameter {
                name: "pass2_screening",
                reason: "q_blocks_pass2 and global_top_k_pass2 must be positive when max_passes == 2"
                    .to_string(),
            });
        }
        if !(self.res_gate.is_finite() && self.res_gate >= 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "res_gate",
                reason: format!("res_gate must be finite and >= 0, got {}", self.res_gate),
            });
        }
        if !(self.min_pass2_gain.is_finite() && self.min_pass2_gain >= 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "min_pass2_gain",
                reason: format!(
                    "min_pass2_gain must be finite and >= 0, got {}",
                    self.min_pass2_gain
                ),
            });
        }
        if !(self.ridge_lambda.is_finite() && self.ridge_lambda >= 0.0) {
            return Err(EnifError::InvalidParameter {
                name: "ridge_lambda",
                reason: format!(
                    "ridge_lambda must be finite and >= 0, got {}",
                    self.ridge_lambda
                ),
            });
        }
        if !(self.ebic_gamma.is_finite()
            && self.ebic_gamma >= 0.0
            && self.ebic_gamma_pass2.is_finite()
            && self.ebic_gamma_pass2 >= 0.0)
        {
            return Err(EnifError::InvalidParameter {
                name: "ebic_gamma",
                reason: "ebic_gamma and ebic_gamma_pass2 must be finite and >= 0".to_string(),
            });
        }
        if self.max_k == 0 || self.patience == 0 {
            return Err(EnifError::InvalidParameter {
                name: "max_k",
                reason: "max_k and patience must be positive".to_string(),
            });
        }
        Ok(())
    }
}

/// Sparse CSR output of [`holp_omp_regression`].
#[derive(Debug, Clone)]
pub struct HolpOmpResult {
    /// CSR row pointers of length `m + 1`.
    pub indptr: Vec<i64>,
    /// CSR column indices of length `nnz` (sorted ascending within each row).
    pub indices: Vec<i32>,
    /// CSR nonzero entries rescaled to original `(u, y)` units.
    pub data: Vec<f64>,
    /// Number of response rows that triggered the gated second residual pass.
    pub pass2_rows: usize,
}

#[inline(always)]
fn cmp_desc_f32(a: &(f32, u32), b: &(f32, u32)) -> Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

/// Factors `G_n + gamma I_n` where `G_n = U_std U_std^T` (`n x n`), returning
/// the lower-triangular Cholesky factor `L_g` in a `faer::Mat<f64>`.
///
/// Uses trace-scaled `gamma = (ridge_frac * tr(G_n) / n).max(1e-12)`. A
/// strictly positive `gamma` is always required because column centering
/// renders `G_n` rank-degenerate (`G_n 1_n = 0`; Wang & Leng, 2016, *JRSS-B*
/// 78(3), Sec. 2.1).
fn factor_holp_gram(u_t_f64: &[f64], n: usize, p: usize, ridge_frac: f64) -> EnifResult<Mat<f64>> {
    let p_blk = 4096usize;
    let n_tiles = p.div_ceil(p_blk);

    let mut gram = (0..n_tiles)
        .into_par_iter()
        .fold(
            || Mat::<f64>::zeros(n, n),
            |mut acc, tile_idx| {
                let ps = tile_idx * p_blk;
                let pe = (ps + p_blk).min(p);
                let p_len = pe - ps;
                let u_tile = MatRef::from_row_major_slice(&u_t_f64[ps * n..pe * n], p_len, n);
                matmul(
                    acc.as_mut(),
                    Accum::Add,
                    u_tile.transpose(),
                    u_tile,
                    1.0f64,
                    Par::Seq,
                );
                acc
            },
        )
        .reduce(
            || Mat::<f64>::zeros(n, n),
            |mut a, b| {
                for c in 0..n {
                    for r in 0..n {
                        a[(r, c)] += b[(r, c)];
                    }
                }
                a
            },
        );

    let mut tr = 0.0f64;
    for i in 0..n {
        tr += gram[(i, i)];
    }
    let gamma = (ridge_frac * (tr / (n as f64))).max(1e-12);
    for i in 0..n {
        gram[(i, i)] += gamma;
    }

    let req = llt::factor::cholesky_in_place_scratch::<f64>(n, Par::Seq, Default::default());
    let mut mem = MemBuffer::new(req);
    llt::factor::cholesky_in_place(
        gram.as_mut(),
        Default::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .map_err(|_| EnifError::NumericalFailure {
        context: "holp_omp_regression::factor_holp_gram",
        detail: "sample-space Ridge-HOLP Gram matrix failed Cholesky factorisation".to_string(),
    })?;
    Ok(gram)
}

/// Solves `(L_g L_g^T) Q = R` for a batch of `b` zero-mean right-hand side
/// columns stored contiguously in row-major `(b, n)` slices, returning
/// column-major `(n, b)` `f32`.
///
/// Because `U_std` is column-centered (`U_std^T 1_n = 0`), the sample Gram
/// matrix satisfies `(G_n + gamma I_n)^{-1} 1_n = gamma^{-1} 1_n`, so every
/// solution column satisfies `1_n^T q = gamma^{-1} (1_n^T r) = 0` identically
/// for zero-mean `r` (and any constant offset in `q` is orthogonal to every
/// centered predictor column `u_j` and block centroid `c_b`). Re-centering
/// each column of `Q` in `f64` before casting to `f32` is exact in arithmetic
/// and prevents `gamma^{-1}` amplification of `f64` mean-drift roundoff when
/// `gamma` is very small.
fn solve_holp_batch_f32(l_g: MatRef<'_, f64>, rhs_rows: &[&[f64]], n: usize) -> Vec<f32> {
    let b = rhs_rows.len();
    if b == 0 {
        return Vec::new();
    }
    let mut sol = Mat::<f64>::zeros(n, b);
    for (j, row) in rhs_rows.iter().enumerate() {
        for s in 0..n {
            sol[(s, j)] = row[s];
        }
    }
    let req = llt::solve::solve_in_place_scratch::<f64>(n, b, Par::Seq);
    let mut mem = MemBuffer::new(req);
    llt::solve::solve_in_place(l_g, sol.as_mut(), Par::Seq, MemStack::new(&mut mem));

    let inv_n = 1.0 / (n as f64);
    let mut out = vec![0.0f32; n * b];
    for j in 0..b {
        let mut sum = 0.0f64;
        for s in 0..n {
            sum += sol[(s, j)];
        }
        let mean = sum * inv_n;
        let dst = &mut out[j * n..(j + 1) * n];
        for s in 0..n {
            dst[s] = (sol[(s, j)] - mean) as f32;
        }
    }
    out
}

/// Builds unit-normalised `f32` block centroids of shape `(n_blocks, n)` in row-major order.
fn build_block_centroids_f32(u_t_f32: &[f32], n: usize, blocks: &BlockPartition) -> Vec<f32> {
    let n_blk = blocks.num_blocks();
    let mut centroids = vec![0.0f32; n_blk * n];

    centroids
        .par_chunks_exact_mut(n)
        .enumerate()
        .for_each(|(b, cent)| {
            let s = blocks.ptr[b];
            let e = blocks.ptr[b + 1];
            let cnt = e - s;
            if cnt == 0 {
                return;
            }
            for &member in &blocks.members[s..e] {
                let row = &u_t_f32[(member as usize) * n..(member as usize + 1) * n];
                for k in 0..n {
                    cent[k] += row[k];
                }
            }
            let norm = dot_f32(cent, cent).sqrt();
            if norm > 1e-12 {
                let inv = 1.0f32 / norm;
                for v in cent.iter_mut() {
                    *v *= inv;
                }
            } else {
                cent.fill(0.0);
            }
        });

    centroids
}

/// Screens a batch of `b` responses via Block-Diverse Coarse-to-Fine `f32` GEMM,
/// returning one deduplicated candidate vector per response in the batch.
fn screen_batch_c2f(
    u_t_f32: &[f32],
    u_sd: &[f64],
    centroids_f32: &[f32],
    blocks: &BlockPartition,
    q_col_major_f32: &[f32],
    n: usize,
    p: usize,
    b_act: usize,
    q_blocks: usize,
    per_block: usize,
) -> Vec<Vec<u32>> {
    let k_target = q_blocks * per_block;
    if p <= k_target {
        let all_active: Vec<u32> = (0..p)
            .filter(|&j| u_sd[j] > 0.0)
            .map(|j| j as u32)
            .collect();
        return vec![all_active; b_act];
    }

    let n_blk = blocks.num_blocks();
    let q_use = q_blocks.min(n_blk);
    let per_use = if n_blk <= q_blocks {
        per_block.max(k_target.div_ceil(n_blk.max(1)))
    } else {
        per_block
    };

    // Coarse score matrix: (n_blk, b_act) column-major f32 via faer BLAS-3 GEMM.
    let mut coarse_scores = vec![0.0f32; n_blk * b_act];
    let lhs = MatRef::from_row_major_slice(centroids_f32, n_blk, n);
    let rhs = MatRef::from_column_major_slice(q_col_major_f32, n, b_act);
    let dst = MatMut::from_column_major_slice_mut(&mut coarse_scores, n_blk, b_act);
    matmul(dst, Accum::Replace, lhs, rhs, 1.0f32, Par::rayon(0));

    // Zero-copy parallel per-response fine selection inside top `q_use` blocks.
    (0..b_act)
        .into_par_iter()
        .map(|bi| {
            let col_scores = &coarse_scores[bi * n_blk..(bi + 1) * n_blk];
            let q_vec = &q_col_major_f32[bi * n..(bi + 1) * n];

            let mut blk_pairs: Vec<(f32, u32)> = col_scores
                .iter()
                .enumerate()
                .map(|(b_idx, &v)| (v.abs(), b_idx as u32))
                .collect();
            if q_use < n_blk {
                blk_pairs.select_nth_unstable_by(q_use - 1, cmp_desc_f32);
                blk_pairs.truncate(q_use);
            }

            let mut cands = Vec::with_capacity(q_use * per_use);
            let mut cell_pairs: Vec<(f32, u32)> = Vec::with_capacity(64);
            for &(_, b_idx) in &blk_pairs {
                let s = blocks.ptr[b_idx as usize];
                let e = blocks.ptr[b_idx as usize + 1];
                cell_pairs.clear();
                for &cell in &blocks.members[s..e] {
                    let ci = cell as usize;
                    if u_sd[ci] <= 0.0 {
                        continue;
                    }
                    let row = &u_t_f32[ci * n..(ci + 1) * n];
                    cell_pairs.push((dot_f32(row, q_vec).abs(), cell));
                }
                let take = per_use.min(cell_pairs.len());
                if take == 0 {
                    continue;
                }
                if take < cell_pairs.len() {
                    cell_pairs.select_nth_unstable_by(take - 1, cmp_desc_f32);
                    cell_pairs.truncate(take);
                }
                for &(_, cell) in &cell_pairs {
                    cands.push(cell);
                }
            }
            cands.sort_unstable();
            cands.dedup();
            cands
        })
        .collect()
}

/// Screens a batch of `b` responses globally across all `p` parameters using
/// cache-tiled `f32` `faer` GEMM with running top-`K` merge.
fn screen_batch_global(
    u_t_f32: &[f32],
    u_sd: &[f64],
    q_col_major_f32: &[f32],
    n: usize,
    p: usize,
    b_act: usize,
    top_k: usize,
) -> Vec<Vec<u32>> {
    if p <= top_k {
        let all_active: Vec<u32> = (0..p)
            .filter(|&j| u_sd[j] > 0.0)
            .map(|j| j as u32)
            .collect();
        return vec![all_active; b_act];
    }

    let p_blk = 4096usize;
    let n_tiles = p.div_ceil(p_blk);
    let k_use = top_k.min(p);

    let merged: Vec<Vec<(f32, u32)>> = (0..n_tiles)
        .into_par_iter()
        .fold(
            || {
                (
                    vec![Vec::<(f32, u32)>::with_capacity(k_use * 2); b_act],
                    vec![0.0f32; p_blk * b_act],
                )
            },
            |(mut best_per_resp, mut buf), tile_idx| {
                let ps = tile_idx * p_blk;
                let pe = (ps + p_blk).min(p);
                let p_len = pe - ps;
                let lhs = MatRef::from_row_major_slice(&u_t_f32[ps * n..pe * n], p_len, n);
                let rhs = MatRef::from_column_major_slice(q_col_major_f32, n, b_act);
                let dst = MatMut::from_column_major_slice_mut(
                    &mut buf[..p_len * b_act],
                    p_len,
                    b_act,
                );
                matmul(dst, Accum::Replace, lhs, rhs, 1.0f32, Par::Seq);

                let mut tile_pairs = Vec::with_capacity(p_len);
                for bi in 0..b_act {
                    let col = &buf[bi * p_len..(bi + 1) * p_len];
                    tile_pairs.clear();
                    for (li, &v) in col.iter().enumerate() {
                        let gi = ps + li;
                        if u_sd[gi] > 0.0 {
                            tile_pairs.push((v.abs(), gi as u32));
                        }
                    }
                    let take = k_use.min(tile_pairs.len());
                    if take < tile_pairs.len() {
                        tile_pairs.select_nth_unstable_by(take - 1, cmp_desc_f32);
                        tile_pairs.truncate(take);
                    }
                    let acc = &mut best_per_resp[bi];
                    acc.extend_from_slice(&tile_pairs);
                    if acc.len() > k_use {
                        acc.select_nth_unstable_by(k_use - 1, cmp_desc_f32);
                        acc.truncate(k_use);
                    }
                }
                (best_per_resp, buf)
            },
        )
        .map(|(best, _)| best)
        .reduce(
            || vec![Vec::new(); b_act],
            |mut a, b| {
                for (va, vb) in a.iter_mut().zip(b) {
                    va.extend(vb);
                    if va.len() > k_use {
                        va.select_nth_unstable_by(k_use - 1, cmp_desc_f32);
                        va.truncate(k_use);
                    }
                }
                a
            },
        );

    merged
        .into_iter()
        .map(|pairs| {
            let mut out: Vec<u32> = pairs.into_iter().map(|(_, idx)| idx).collect();
            out.sort_unstable();
            out
        })
        .collect()
}

/// Fitted local sparse model for one standardised response row.
struct LocalOmpFit {
    coefs: Vec<(u32, f64)>,
    residual: Vec<f64>,
    mse: f64,
}

/// Fits one standardised response vector `y_vec` over `cands` using zero-copy
/// `f64` Ridge-OMP with incremental Cholesky, incremental `||L^{-1}||_F^2`
/// effective degrees of freedom, and Extended BIC stopping.
fn local_ridge_omp_ebic(
    u_t_f64: &[f64],
    y_vec: &[f64],
    cands: &[u32],
    n: usize,
    p_global: usize,
    ridge_lambda: f64,
    ebic_gamma: f64,
    max_k: usize,
    patience: usize,
) -> LocalOmpFit {
    let k_cand = cands.len();
    let y_ss = dot_f64(y_vec, y_vec);
    let n_f = n as f64;
    let init_mse = y_ss / n_f;
    if k_cand == 0 || y_ss <= 1e-15 {
        return LocalOmpFit {
            coefs: Vec::new(),
            residual: y_vec.to_vec(),
            mse: init_mse,
        };
    }

    let max_steps = max_k.min(k_cand).min(n.saturating_sub(2).max(1));
    let log_n = n_f.ln();
    let log_p = (p_global.max(1) as f64).ln();

    // Precompute X_cand^T y once (O(K * n)); Gram entries are computed lazily
    // only for selected columns (O(k^2 * n) << O(K^2 * n)).
    let xty: Vec<f64> = cands
        .iter()
        .map(|&c| dot_f64(&u_t_f64[(c as usize) * n..(c as usize + 1) * n], y_vec))
        .collect();

    let mut used = vec![false; k_cand];
    let mut sel_global: Vec<u32> = Vec::with_capacity(max_steps);
    let mut res = y_vec.to_vec();

    // Lower-triangular Cholesky factor `L` and its inverse `L^{-1}`, stride `max_steps`.
    let stride = max_steps;
    let mut l_mat = vec![0.0f64; stride * stride];
    let mut l_inv = vec![0.0f64; stride * stride];
    let mut l_inv_frob_sq = 0.0f64;
    let mut z_vec = vec![0.0f64; max_steps];
    let mut w_vec = vec![0.0f64; max_steps];
    let mut beta = vec![0.0f64; max_steps];

    let mut best_score = n_f * init_mse.max(1e-15).ln();
    let mut best_k = 0usize;
    let mut best_beta: Vec<f64> = Vec::new();
    let mut best_res = y_vec.to_vec();
    let mut best_mse = init_mse;
    let mut stale = 0usize;

    for k in 0..max_steps {
        // Greedy selection: argmax_{c unused} |u_c^T res|.
        let mut best_abs = -1.0f64;
        let mut best_loc = 0usize;
        let mut found = false;
        for ci in 0..k_cand {
            if used[ci] {
                continue;
            }
            let g_idx = cands[ci] as usize;
            let val = dot_f64(&u_t_f64[g_idx * n..(g_idx + 1) * n], &res).abs();
            if val > best_abs || (val == best_abs && (!found || cands[ci] < cands[best_loc])) {
                best_abs = val;
                best_loc = ci;
                found = true;
            }
        }
        if !found || best_abs <= 1e-10 {
            break;
        }

        let new_global = cands[best_loc];
        let u_new = &u_t_f64[(new_global as usize) * n..(new_global as usize + 1) * n];
        let diag_val = dot_f64(u_new, u_new) + ridge_lambda;

        // Forward solve L_{0:k, 0:k} w = g_vec.
        let mut w_norm_sq = 0.0f64;
        for r in 0..k {
            let prev_g = sel_global[r] as usize;
            let u_prev = &u_t_f64[prev_g * n..(prev_g + 1) * n];
            let mut s = dot_f64(u_prev, u_new);
            let l_row = &l_mat[r * stride..r * stride + r];
            for c in 0..r {
                s -= l_row[c] * w_vec[c];
            }
            let wr = s / l_mat[r * stride + r];
            w_vec[r] = wr;
            w_norm_sq += wr * wr;
        }
        let rem = diag_val - w_norm_sq;
        if !(rem.is_finite() && rem > 1e-10) {
            break;
        }
        let l_kk = rem.sqrt();
        let inv_lkk = 1.0 / l_kk;

        used[best_loc] = true;
        sel_global.push(new_global);

        for r in 0..k {
            l_mat[k * stride + r] = w_vec[r];
        }
        l_mat[k * stride + k] = l_kk;

        // Incremental update of z = L^{-1} (X_S^T y).
        let mut z_rhs = xty[best_loc];
        for r in 0..k {
            z_rhs -= w_vec[r] * z_vec[r];
        }
        z_vec[k] = z_rhs * inv_lkk;

        // Backward solve L^T beta = z.
        let kk = k + 1;
        for r in (0..kk).rev() {
            let mut s = z_vec[r];
            for c in (r + 1)..kk {
                s -= l_mat[c * stride + r] * beta[c];
            }
            beta[r] = s / l_mat[r * stride + r];
        }

        // Incremental row `k` of L^{-1}: v_c = -inv_lkk * sum_{r=c}^{k-1} w_r * (L^{-1})_{r,c}.
        let mut row_frob_sq = inv_lkk * inv_lkk;
        for c in 0..k {
            let mut s = 0.0f64;
            for r in c..k {
                s += w_vec[r] * l_inv[r * stride + c];
            }
            let vc = -s * inv_lkk;
            l_inv[k * stride + c] = vc;
            row_frob_sq += vc * vc;
        }
        l_inv[k * stride + k] = inv_lkk;
        l_inv_frob_sq += row_frob_sq;

        // Recompute residual `y - X_S beta` and RSS.
        res.copy_from_slice(y_vec);
        for r in 0..kk {
            let br = beta[r];
            let g_idx = sel_global[r] as usize;
            let u_r = &u_t_f64[g_idx * n..(g_idx + 1) * n];
            for s in 0..n {
                res[s] -= br * u_r[s];
            }
        }
        let rss = dot_f64(&res, &res);
        let mse = rss / n_f;
        let df = ((kk as f64) - ridge_lambda * l_inv_frob_sq).clamp(0.0, kk as f64);
        let score =
            n_f * mse.max(1e-15).ln() + df * log_n + 2.0 * ebic_gamma * (kk as f64) * log_p;

        if score < best_score {
            best_score = score;
            best_k = kk;
            best_beta.clear();
            best_beta.extend_from_slice(&beta[..kk]);
            best_res.copy_from_slice(&res);
            best_mse = mse;
            stale = 0;
        } else {
            stale += 1;
            if stale >= patience {
                break;
            }
        }
    }

    let mut coefs: Vec<(u32, f64)> = (0..best_k)
        .map(|r| (sel_global[r], best_beta[r]))
        .collect();
    coefs.sort_unstable_by_key(|&(col, _)| col);

    LocalOmpFit {
        coefs,
        residual: best_res,
        mse: best_mse,
    }
}

/// Fits the sparse linearised observation operator `H` of shape `(m, p)` via
/// Ridge-HOLP screening (coarse-to-fine block-diverse when `blocks` is `Some`,
/// or cache-tiled global when `blocks` is `None`) followed by local `f64`
/// Ridge-OMP with Extended BIC stopping and an optional gated residual pass.
///
/// Both `u` (shape `(n, p)`) and `y` (shape `(n, m)`) are stored in row-major
/// order with realisations along rows.
///
/// # Errors
///
/// Returns [`EnifError::InvalidParameter`] if `n < 2`, `p > i32::MAX as usize`,
/// or any field of `cfg` is out of domain.
/// Returns [`EnifError::DimensionMismatch`] if `u.len() != n * p`,
/// `y.len() != n * m`, or `blocks` disagrees with `p`.
/// Returns [`EnifError::NonFiniteInput`] if `u` or `y` contains non-finite values.
///
/// # Examples
///
/// ```
/// use enif_rs::{holp_omp_regression, BlockPartition, HolpOmpConfig};
///
/// let u = vec![
///     -2.0,  0.5,  0.1, -0.3,
///     -1.5, -0.8,  0.4,  0.2,
///     -0.5,  1.2, -0.7,  0.5,
///      0.0, -0.3,  0.9, -0.8,
///      0.5,  0.9, -0.2,  0.6,
///      1.0, -1.1,  0.3, -0.1,
///      1.5,  0.4, -0.6,  0.7,
///      2.0, -0.6,  0.2, -0.4,
/// ];
/// let y: Vec<f64> = u.chunks_exact(4).map(|row| 2.0 * row[0]).collect();
/// let blocks = BlockPartition::from_grid(2, 2, 1, 2, 2, 1).unwrap();
/// let cfg = HolpOmpConfig { ridge_lambda: 1e-4, ..HolpOmpConfig::default() };
/// let res = holp_omp_regression(&u, &y, 8, 4, 1, Some(&blocks), cfg).unwrap();
/// assert_eq!(res.indices, vec![0]);
/// assert!((res.data[0] - 2.0).abs() < 1e-2);
/// ```
pub fn holp_omp_regression(
    u: &[f64],
    y: &[f64],
    n: usize,
    p: usize,
    m: usize,
    blocks: Option<&BlockPartition>,
    cfg: HolpOmpConfig,
) -> EnifResult<HolpOmpResult> {
    cfg.validate()?;
    if u.len() != n * p {
        return Err(EnifError::DimensionMismatch {
            context: "u_samples",
            expected: n * p,
            got: u.len(),
        });
    }
    if y.len() != n * m {
        return Err(EnifError::DimensionMismatch {
            context: "y_samples",
            expected: n * m,
            got: y.len(),
        });
    }
    if n < 2 {
        return Err(EnifError::InvalidParameter {
            name: "n",
            reason: format!("at least 2 realisations are required, got {n}"),
        });
    }
    if p > i32::MAX as usize {
        return Err(EnifError::InvalidParameter {
            name: "p",
            reason: format!("parameter dimension {p} exceeds i32 index capacity"),
        });
    }
    if let Some(part) = blocks {
        part.validate_for(p)?;
    }
    if p == 0 || m == 0 {
        return Ok(HolpOmpResult {
            indptr: vec![0; m + 1],
            indices: Vec::new(),
            data: Vec::new(),
            pass2_rows: 0,
        });
    }
    validate_all_finite(u, "u_samples")?;
    validate_all_finite(y, "y_samples")?;

    let (u_t_f64, u_sd) = standardize_transposed(u, n, p);
    let (y_t_f64, y_sd) = standardize_transposed(y, n, m);

    let mut u_t_f32 = vec![0.0f32; p * n];
    u_t_f32
        .par_iter_mut()
        .zip(u_t_f64.par_iter())
        .for_each(|(dst, &src)| *dst = src as f32);

    let l_g = factor_holp_gram(&u_t_f64, n, p, cfg.holp_ridge_frac)?;

    // Build coarse centroids once if a non-empty block partition is provided.
    let use_blocks = blocks.filter(|part| part.num_blocks() > 0 && !part.members.is_empty());
    let centroids_f32 = use_blocks.map(|part| build_block_centroids_f32(&u_t_f32, n, part));

    const BATCH: usize = 256;
    let active_resp: Vec<usize> = (0..m).filter(|&i| y_sd[i] > 0.0).collect();

    let mut all_coefs: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
    let mut pass1_cands: Vec<Vec<u32>> = if cfg.max_passes >= 2 {
        vec![Vec::new(); m]
    } else {
        Vec::new()
    };
    let mut pass1_res: Vec<Vec<f64>> = if cfg.max_passes >= 2 {
        vec![Vec::new(); m]
    } else {
        Vec::new()
    };
    let mut pass1_mse = vec![0.0f64; m];
    let mut need_pass2: Vec<usize> = Vec::new();

    // --- Pass 1: Batched Ridge-HOLP screening + parallel local Ridge-OMP ---
    for chunk in active_resp.chunks(BATCH) {
        let b_act = chunk.len();
        let rhs_slices: Vec<&[f64]> = chunk
            .iter()
            .map(|&i| &y_t_f64[i * n..(i + 1) * n])
            .collect();
        let q_f32 = solve_holp_batch_f32(l_g.as_ref(), &rhs_slices, n);

        let batch_cands = match (use_blocks, centroids_f32.as_deref()) {
            (Some(part), Some(cents)) => screen_batch_c2f(
                &u_t_f32,
                &u_sd,
                cents,
                part,
                &q_f32,
                n,
                p,
                b_act,
                cfg.q_blocks,
                cfg.per_block,
            ),
            _ => screen_batch_global(&u_t_f32, &u_sd, &q_f32, n, p, b_act, cfg.global_top_k),
        };

        let batch_fits: Vec<LocalOmpFit> = (0..b_act)
            .into_par_iter()
            .map(|bi| {
                let gi = chunk[bi];
                local_ridge_omp_ebic(
                    &u_t_f64,
                    &y_t_f64[gi * n..(gi + 1) * n],
                    &batch_cands[bi],
                    n,
                    p,
                    cfg.ridge_lambda,
                    cfg.ebic_gamma,
                    cfg.max_k,
                    cfg.patience,
                )
            })
            .collect();

        for (bi, (fit, cands)) in batch_fits.into_iter().zip(batch_cands).enumerate() {
            let gi = chunk[bi];
            all_coefs[gi] = fit.coefs;
            pass1_mse[gi] = fit.mse;
            if cfg.max_passes >= 2 && fit.mse > cfg.res_gate {
                pass1_cands[gi] = cands;
                pass1_res[gi] = fit.residual;
                need_pass2.push(gi);
            }
        }
    }

    let pass2_rows = need_pass2.len();

    // --- Pass 2 (Gated): Residual Ridge-HOLP screening + refit on merged pool ---
    if cfg.max_passes >= 2 && !need_pass2.is_empty() {
        for chunk in need_pass2.chunks(BATCH) {
            let b_act = chunk.len();
            let rhs_slices: Vec<&[f64]> = chunk.iter().map(|&i| pass1_res[i].as_slice()).collect();
            let q_f32 = solve_holp_batch_f32(l_g.as_ref(), &rhs_slices, n);

            let extra_cands = match (use_blocks, centroids_f32.as_deref()) {
                (Some(part), Some(cents)) => screen_batch_c2f(
                    &u_t_f32,
                    &u_sd,
                    cents,
                    part,
                    &q_f32,
                    n,
                    p,
                    b_act,
                    cfg.q_blocks_pass2,
                    cfg.per_block,
                ),
                _ => screen_batch_global(
                    &u_t_f32,
                    &u_sd,
                    &q_f32,
                    n,
                    p,
                    b_act,
                    cfg.global_top_k_pass2,
                ),
            };

            let batch_fits: Vec<LocalOmpFit> = (0..b_act)
                .into_par_iter()
                .map(|bi| {
                    let gi = chunk[bi];
                    let mut merged =
                        Vec::with_capacity(pass1_cands[gi].len() + extra_cands[bi].len());
                    merged.extend_from_slice(&pass1_cands[gi]);
                    merged.extend_from_slice(&extra_cands[bi]);
                    merged.sort_unstable();
                    merged.dedup();
                    local_ridge_omp_ebic(
                        &u_t_f64,
                        &y_t_f64[gi * n..(gi + 1) * n],
                        &merged,
                        n,
                        p,
                        cfg.ridge_lambda,
                        cfg.ebic_gamma_pass2,
                        cfg.max_k,
                        cfg.patience,
                    )
                })
                .collect();

            for (bi, fit) in batch_fits.into_iter().enumerate() {
                let gi = chunk[bi];
                if fit.mse + cfg.min_pass2_gain < pass1_mse[gi] {
                    all_coefs[gi] = fit.coefs;
                }
            }
        }
    }

    // Assemble CSR in original (u, y) units.
    let mut indptr = Vec::with_capacity(m + 1);
    indptr.push(0i64);
    let mut nnz = 0usize;
    for row in &all_coefs {
        nnz += row.len();
        indptr.push(nnz as i64);
    }
    let mut indices = Vec::with_capacity(nnz);
    let mut data = Vec::with_capacity(nnz);
    for (i, row) in all_coefs.into_iter().enumerate() {
        let ys = y_sd[i];
        for (col, val) in row {
            let us = u_sd[col as usize];
            indices.push(col as i32);
            data.push(if us > 0.0 { ys * val / us } else { 0.0 });
        }
    }

    Ok(HolpOmpResult {
        indptr,
        indices,
        data,
        pass2_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{cholesky_solve_lower_inplace, cholesky_solve_scratch};

    fn seeded_normal(seed: u64, len: usize) -> Vec<f64> {
        // Deterministic Box-Muller via splitmix64.
        let mut s = seed;
        let mut next_u01 = || -> f64 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = next_u01().max(1e-15);
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            out.push(r * th.cos());
            if out.len() < len {
                out.push(r * th.sin());
            }
        }
        out
    }

    /// Reference direct `p x p` ridge estimator `(U_std^T U_std + gamma I_p)^{-1} U_std^T y_std`.
    fn direct_ridge_p(u_t_f64: &[f64], y_std: &[f64], n: usize, p: usize, gamma: f64) -> Vec<f64> {
        let mut a = vec![0.0f64; p * p];
        let mut rhs = vec![0.0f64; p];
        for j in 0..p {
            let uj = &u_t_f64[j * n..(j + 1) * n];
            rhs[j] = dot_f64(uj, y_std);
            for i in j..p {
                let ui = &u_t_f64[i * n..(i + 1) * n];
                let mut val = dot_f64(ui, uj);
                if i == j {
                    val += gamma;
                }
                a[j * p + i] = val; // lower triangle, column-major
            }
        }
        let mut beta = vec![0.0f64; p];
        let mut mem = MemBuffer::new(cholesky_solve_scratch(p));
        let ok = cholesky_solve_lower_inplace(&mut a, &rhs, &mut beta, p, &mut mem);
        assert!(ok, "reference p x p ridge Cholesky failed");
        beta
    }

    #[test]
    fn ridge_holp_matches_direct_ridge_via_woodbury_for_p_gt_n_and_p_le_n() {
        // Wang & Leng (2016), Sec. 2.1 and Supplementary Materials Part A:
        // U^T (U U^T + gamma I_n)^{-1} y == (U^T U + gamma I_p)^{-1} U^T y
        // for all n, p, gamma > 0.
        for &(n, p, ridge_frac) in &[
            (20usize, 80usize, 0.10),
            (20usize, 80usize, 10.0 / 80.0),
            (40usize, 15usize, 0.10),
            (40usize, 15usize, 10.0 / 15.0),
            (25usize, 25usize, 0.20),
        ] {
            let u = seeded_normal(0xA11C_E000 ^ ((n as u64) << 16) ^ (p as u64), n * p);
            let y = seeded_normal(0xBEEF_0000 ^ ((n as u64) << 8), n);
            let (u_t_f64, _) = standardize_transposed(&u, n, p);
            let (y_t_f64, _) = standardize_transposed(&y, n, 1);

            let gamma = ridge_frac * (p as f64);
            let l_g = factor_holp_gram(&u_t_f64, n, p, ridge_frac).unwrap();
            let q_f32 = solve_holp_batch_f32(l_g.as_ref(), &[&y_t_f64[..n]], n);

            let beta_ref = direct_ridge_p(&u_t_f64, &y_t_f64, n, p, gamma);
            let max_ref = beta_ref.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

            for j in 0..p {
                let uj = &u_t_f64[j * n..(j + 1) * n];
                let holp_j: f64 = uj
                    .iter()
                    .zip(q_f32.iter())
                    .map(|(&a, &b)| (a as f32 as f64) * (b as f64))
                    .sum();
                let err = (holp_j - beta_ref[j]).abs();
                assert!(
                    err <= 1e-5 * (1.0 + max_ref),
                    "Woodbury mismatch at (n={n}, p={p}, ridge_frac={ridge_frac}, j={j}): \
                     holp={holp_j}, ref={}, err={err}",
                    beta_ref[j]
                );
            }
        }
    }

    #[test]
    fn solve_holp_batch_recentering_prevents_small_ridge_nullspace_drift() {
        let (n, p) = (30usize, 120usize);
        let u_base = seeded_normal(0x5A17, n * p);
        let y_base = seeded_normal(0x9999, n);
        // Large constant shifts amplify f64 centering roundoff unless Q is re-centered.
        let u_shift: Vec<f64> = u_base.iter().map(|&v| v + 1e4).collect();
        let y_shift: Vec<f64> = y_base.iter().map(|&v| v + 1e4).collect();

        let (u_t_base, _) = standardize_transposed(&u_base, n, p);
        let (y_t_base, _) = standardize_transposed(&y_base, n, 1);
        let (u_t_shift, _) = standardize_transposed(&u_shift, n, p);
        let (y_t_shift, _) = standardize_transposed(&y_shift, n, 1);

        let tiny_frac = 1e-11 / (p as f64);
        let l_g_base = factor_holp_gram(&u_t_base, n, p, tiny_frac).unwrap();
        let q_base = solve_holp_batch_f32(l_g_base.as_ref(), &[&y_t_base[..n]], n);

        let l_g_shift = factor_holp_gram(&u_t_shift, n, p, tiny_frac).unwrap();
        let q_shift = solve_holp_batch_f32(l_g_shift.as_ref(), &[&y_t_shift[..n]], n);

        let q_mean = q_shift.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
        let q_norm = q_shift.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        assert!(
            q_mean.abs() <= 1e-6 * q_norm,
            "q_shift retained centering-nullspace drift: mean={q_mean}, norm={q_norm}"
        );

        // Compute beta_holp = U_std^T q and check both shift invariance and
        // exact Moore-Penrose interpolation U_std beta_holp ≈ y_std as r -> 0^+.
        let mut beta_base = vec![0.0f64; p];
        let mut beta_shift = vec![0.0f64; p];
        for j in 0..p {
            let uj_b = &u_t_base[j * n..(j + 1) * n];
            let uj_s = &u_t_shift[j * n..(j + 1) * n];
            beta_base[j] = uj_b
                .iter()
                .zip(q_base.iter())
                .map(|(&a, &b)| (a as f32 as f64) * (b as f64))
                .sum();
            beta_shift[j] = uj_s
                .iter()
                .zip(q_shift.iter())
                .map(|(&a, &b)| (a as f32 as f64) * (b as f64))
                .sum();
        }
        let max_b = beta_base.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        for j in 0..p {
            let diff = (beta_shift[j] - beta_base[j]).abs();
            assert!(
                diff <= 1e-5 * (1.0 + max_b),
                "small-ridge shift mismatch at j={j}: shift={}, base={}, diff={diff}",
                beta_shift[j],
                beta_base[j]
            );
        }

        let mut res_sq = 0.0f64;
        let mut y_sq = 0.0f64;
        for s in 0..n {
            let mut pred = 0.0f64;
            for j in 0..p {
                pred += u_t_shift[j * n + s] * beta_shift[j];
            }
            let r = pred - y_t_shift[s];
            res_sq += r * r;
            y_sq += y_t_shift[s] * y_t_shift[s];
        }
        let rel_res = (res_sq / y_sq).sqrt();
        assert!(
            rel_res < 1e-5,
            "small-ridge HOLP failed to satisfy U beta ≈ y: rel_res={rel_res}"
        );
    }
}
