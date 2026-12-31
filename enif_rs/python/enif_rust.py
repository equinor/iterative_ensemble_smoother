"""Python interface to the pure-Rust ``enif_rs`` port of ``ies`` EnIF (``main``).

Provides high-level wrappers backed by the compiled ``enif_rs`` extension
matching the exact EnIF algorithm on ``equinor/iterative_ensemble_smoother``
(``main``):

1. Stage 1: $k$-hop neighbourhood graph expansion
   (``fit_precision_cholesky_approximate``).
2. Stage 2: Row-wise closed-form sparse reverse-Cholesky fitting with
   $\\lambda_k = 2 d_k$ (``ddof = 0``) and explicit $\\Lambda_x = C^\\top C$
   (``optimize_sparse_affine_kr_map``).
3. Stage 3: Exact ``f64`` LOO-stopped boosted sparse linear regression with
   cutoff $2 \\eta / \\sqrt{N}$ (``linear_boost_ic_regression``).
4. Stage 4: Accumulated multi-step Jacobi-preconditioned Conjugate Gradient
   (``SPDSolver(..., solver="cg")``) with a hoisted Jacobi diagonal.

Alongside the Rust wrappers, faithful Python reference implementations of
``iterative_ensemble_smoother`` (``main``) are provided for numerical parity
tests and scaling benchmarks.
"""

from __future__ import annotations

import logging
from typing import Any

import enif_rs as _enif_rs
import numpy as np
import numpy.typing as npt
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

enif_rs: Any = _enif_rs
log = logging.getLogger(__name__)
Array = npt.NDArray[np.float64]


def fit_cholesky_factor_grid_rs(
    samples: Array,
    nx: int,
    ny: int,
    nz: int = 1,
    *,
    hops: int = 2,
) -> sp.csr_array:
    """Estimate sparse lower-triangular $k$-hop Cartesian-grid factor $C$ in Rust.

    Matches `fit_precision_cholesky_approximate` without materialising
    $\\Lambda_x = C^\\top C$, avoiding precision fill-in when pairing with
    `RustEnIFSmoother(cholesky_factor=...)`.
    """
    u = np.ascontiguousarray(samples, dtype=np.float64)
    p = nx * ny * nz
    if u.shape[1] != p:
        raise ValueError(f"samples has {u.shape[1]} columns, expected nx*ny*nz={p}")
    c_ptr, c_idx = enif_rs.build_grid_lower_csr(nx, ny, nz, hops)
    c_dat = enif_rs.fit_cholesky_factor_csr(u, c_ptr, c_idx)
    return sp.csr_array((c_dat, c_idx, c_ptr), shape=(p, p))


def fit_cholesky_factor_graph_rs(
    samples: Array,
    adjacency: sp.sparray,
    *,
    hops: int = 2,
) -> sp.csr_array:
    """Estimate sparse lower-triangular $k$-hop graph factor $C$ in Rust.

    Matches ``fit_precision_cholesky_approximate`` with
    ``neighbourhood_expansion=hops`` without materialising
    $\\Lambda_x = C^\\top C$.
    """
    u = np.ascontiguousarray(samples, dtype=np.float64)
    adj_csr = adjacency.tocsr()
    adj_csr.sort_indices()
    p = adj_csr.shape[0]
    if u.shape[1] != p or adj_csr.shape != (p, p):
        raise ValueError(
            f"adjacency shape {adj_csr.shape} must match samples columns {u.shape[1]}"
        )
    c_ptr, c_idx = enif_rs.expand_graph_lower_csr(
        p,
        np.ascontiguousarray(adj_csr.indptr, dtype=np.int64),
        np.ascontiguousarray(adj_csr.indices, dtype=np.int32),
        hops=int(hops),
    )
    c_dat = enif_rs.fit_cholesky_factor_csr(u, c_ptr, c_idx)
    return sp.csr_array((c_dat, c_idx, c_ptr), shape=(p, p))


def fit_precision_grid_rs(
    samples: Array,
    nx: int,
    ny: int,
    nz: int = 1,
    *,
    hops: int = 2,
) -> tuple[sp.csr_array, sp.csr_array]:
    """Estimate sparse $k$-hop Cartesian-grid prior precision in Rust.

    Matches ``fit_precision_cholesky_approximate`` on a 2D/3D Cartesian grid
    (``neighbourhood_expansion = hops``, $\\lambda_k = 2 d_k$).

    Parameters
    ----------
    samples
        Prior parameter ensemble of shape ``(N, p)`` (rows are realisations).
    nx, ny, nz
        Cartesian grid dimensions satisfying ``nx * ny * nz == p``.
    hops
        Manhattan neighbourhood expansion radius (default ``2``).

    Returns
    -------
    prec_x, c_factor
        Sparse precision ``Lambda_x = C.T @ C`` and lower-triangular factor ``C``
        in CSR format.
    """
    c_factor = fit_cholesky_factor_grid_rs(samples, nx, ny, nz, hops=hops)
    p = nx * ny * nz
    p_ptr, p_idx, p_dat = enif_rs.sparse_ct_c_csr(
        p,
        np.ascontiguousarray(c_factor.indptr, dtype=np.int64),
        np.ascontiguousarray(c_factor.indices, dtype=np.int32),
        np.ascontiguousarray(c_factor.data, dtype=np.float64),
    )
    prec_x = sp.csr_array((p_dat, p_idx, p_ptr), shape=(p, p))
    return prec_x, c_factor


def fit_precision_graph_rs(
    samples: Array,
    adjacency: sp.sparray,
    *,
    hops: int = 2,
) -> tuple[sp.csr_array, sp.csr_array]:
    """Estimate sparse $k$-hop graph prior precision in Rust for an arbitrary graph.

    Matches ``fit_precision_cholesky_approximate`` with
    ``neighbourhood_expansion=hops``.
    """
    c_factor = fit_cholesky_factor_graph_rs(samples, adjacency, hops=hops)
    p = c_factor.shape[0]
    p_ptr, p_idx, p_dat = enif_rs.sparse_ct_c_csr(
        p,
        np.ascontiguousarray(c_factor.indptr, dtype=np.int64),
        np.ascontiguousarray(c_factor.indices, dtype=np.int32),
        np.ascontiguousarray(c_factor.data, dtype=np.float64),
    )
    prec_x = sp.csr_array((p_dat, p_idx, p_ptr), shape=(p, p))
    return prec_x, c_factor


def linear_boost_ic_regression_rs(
    samples_u: Array,
    samples_y: Array,
    *,
    learning_rate: float = 0.5,
    tol: float = 1e-6,
    max_iter: int = 10000,
) -> tuple[sp.csr_array, int]:
    """Fit sparse linear operator ``H`` (``m x p``) via exact Rust BLAS-3 boosting.

    Matches ``enif_linear_regression.linear_boost_ic_regression``.
    Returns ``(H_csr, total_iterations)``.
    """
    u = np.ascontiguousarray(samples_u, dtype=np.float64)
    y = np.ascontiguousarray(samples_y, dtype=np.float64)
    _, p = u.shape
    _, m = y.shape

    indptr, indices, data, total_iters = enif_rs.linear_boost_ic_regression_csr(
        u,
        y,
        learning_rate=float(learning_rate),
        tol=float(tol),
        max_iter=int(max_iter),
    )
    return sp.csr_array((data, indices, indptr), shape=(m, p)), int(total_iters)


def holp_omp_regression_grid_rs(
    samples_u: Array,
    samples_y: Array,
    nx: int,
    ny: int,
    nz: int = 1,
    *,
    bx: int = 4,
    by: int = 4,
    bz: int = 4,
    holp_ridge_frac: float = 0.10,
    q_blocks: int = 32,
    per_block: int = 2,
    max_passes: int = 2,
    q_blocks_pass2: int = 16,
    res_gate: float = 0.15,
    min_pass2_gain: float = 0.03,
    ridge_lambda: float = 3.0,
    ebic_gamma: float = 0.5,
    ebic_gamma_pass2: float = 0.65,
    max_k: int = 20,
    patience: int = 2,
) -> tuple[sp.csr_array, int]:
    """Fit sparse ``H`` via block-diverse coarse-to-fine Ridge-HOLP and local Ridge-OMP.

    Partitions the 2D/3D Cartesian parameter grid ``(nx, ny, nz)`` into
    contiguous ``(bx, by, bz)`` blocks, screens candidates in ``f32`` via
    trace-scaled Ridge-HOLP (Wang & Leng, 2016, *JRSS-B* 78(3), Sec. 2.1 Eq. (1)
    & Sec. 3.2 Thm. 3; corrigendum Wang, Leng & Boot, 2021, *JRSS-B*
    83(4):880--881) without observation coordinates, and solves local ``f64``
    Ridge-OMP with Extended BIC stopping (Chen & Chen, 2008, *Biometrika*
    95(3), Sec. 2) plus an optional gated second residual pass (Fan & Lv, 2008,
    Sec. 4.1.1).

    The ridge penalty ``gamma = holp_ridge_frac * tr(G_n) / n`` keeps screening
    invariant to spatial mesh refinement across both rough and smooth random
    fields.

    Returns ``(H_csr, pass2_rows)``.
    """
    u = np.ascontiguousarray(samples_u, dtype=np.float64)
    y = np.ascontiguousarray(samples_y, dtype=np.float64)
    _, p = u.shape
    _, m = y.shape
    indptr, indices, data, pass2_rows = enif_rs.holp_omp_regression_grid_csr(
        u,
        y,
        int(nx),
        int(ny),
        int(nz),
        bx=int(bx),
        by=int(by),
        bz=int(bz),
        holp_ridge_frac=float(holp_ridge_frac),
        q_blocks=int(q_blocks),
        per_block=int(per_block),
        max_passes=int(max_passes),
        q_blocks_pass2=int(q_blocks_pass2),
        res_gate=float(res_gate),
        min_pass2_gain=float(min_pass2_gain),
        ridge_lambda=float(ridge_lambda),
        ebic_gamma=float(ebic_gamma),
        ebic_gamma_pass2=float(ebic_gamma_pass2),
        max_k=int(max_k),
        patience=int(patience),
    )
    return sp.csr_array((data, indices, indptr), shape=(m, p)), int(pass2_rows)


def holp_omp_regression_graph_rs(
    samples_u: Array,
    samples_y: Array,
    adjacency: sp.sparray,
    *,
    max_block_size: int = 64,
    holp_ridge_frac: float = 0.10,
    q_blocks: int = 32,
    per_block: int = 2,
    max_passes: int = 2,
    q_blocks_pass2: int = 16,
    res_gate: float = 0.15,
    min_pass2_gain: float = 0.03,
    ridge_lambda: float = 3.0,
    ebic_gamma: float = 0.5,
    ebic_gamma_pass2: float = 0.65,
    max_k: int = 20,
    patience: int = 2,
) -> tuple[sp.csr_array, int]:
    """Fit sparse ``H`` via graph-coarsened Ridge-HOLP and local Ridge-OMP.

    See :func:`holp_omp_regression_grid_rs` for references and ``holp_ridge_frac``
    semantics.
    """
    u = np.ascontiguousarray(samples_u, dtype=np.float64)
    y = np.ascontiguousarray(samples_y, dtype=np.float64)
    adj_csr = adjacency.tocsr()
    adj_csr.sort_indices()
    _, p = u.shape
    _, m = y.shape
    indptr, indices, data, pass2_rows = enif_rs.holp_omp_regression_graph_csr(
        u,
        y,
        np.ascontiguousarray(adj_csr.indptr, dtype=np.int64),
        np.ascontiguousarray(adj_csr.indices, dtype=np.int32),
        max_block_size=int(max_block_size),
        holp_ridge_frac=float(holp_ridge_frac),
        q_blocks=int(q_blocks),
        per_block=int(per_block),
        max_passes=int(max_passes),
        q_blocks_pass2=int(q_blocks_pass2),
        res_gate=float(res_gate),
        min_pass2_gain=float(min_pass2_gain),
        ridge_lambda=float(ridge_lambda),
        ebic_gamma=float(ebic_gamma),
        ebic_gamma_pass2=float(ebic_gamma_pass2),
        max_k=int(max_k),
        patience=int(patience),
    )
    return sp.csr_array((data, indices, indptr), shape=(m, p)), int(pass2_rows)


def holp_omp_regression_global_rs(
    samples_u: Array,
    samples_y: Array,
    *,
    holp_ridge_frac: float = 0.10,
    global_top_k: int = 64,
    max_passes: int = 2,
    global_top_k_pass2: int = 32,
    res_gate: float = 0.15,
    min_pass2_gain: float = 0.03,
    ridge_lambda: float = 3.0,
    ebic_gamma: float = 0.5,
    ebic_gamma_pass2: float = 0.65,
    max_k: int = 20,
    patience: int = 2,
) -> tuple[sp.csr_array, int]:
    """Fit sparse ``H`` via global tiled ``f32`` Ridge-HOLP and local Ridge-OMP.

    See :func:`holp_omp_regression_grid_rs` for references and ``holp_ridge_frac``
    semantics.
    """
    u = np.ascontiguousarray(samples_u, dtype=np.float64)
    y = np.ascontiguousarray(samples_y, dtype=np.float64)
    _, p = u.shape
    _, m = y.shape
    indptr, indices, data, pass2_rows = enif_rs.holp_omp_regression_global_csr(
        u,
        y,
        holp_ridge_frac=float(holp_ridge_frac),
        global_top_k=int(global_top_k),
        max_passes=int(max_passes),
        global_top_k_pass2=int(global_top_k_pass2),
        res_gate=float(res_gate),
        min_pass2_gain=float(min_pass2_gain),
        ridge_lambda=float(ridge_lambda),
        ebic_gamma=float(ebic_gamma),
        ebic_gamma_pass2=float(ebic_gamma_pass2),
        max_k=int(max_k),
        patience=int(patience),
    )
    return sp.csr_array((data, indices, indptr), shape=(m, p)), int(pass2_rows)


class RustEnIFSmoother:
    """Multi-step EnIF-MDA smoother backed by ``enif_rs.RustEnIFSolver`` (Block-CG).

    Accepts either an explicit sparse prior precision ``parameter_precision``
    (Jacobi preconditioning, mirroring ``iterative_ensemble_smoother``) or its
    lower-triangular reverse-Cholesky factor ``cholesky_factor``
    ($\\Lambda_x = C^\\top C$, matrix-free $C^\\top(C v)$ with exact prior-Cholesky
    preconditioning $M^{-1} = C^{-1} C^{-\\top}$). Supports diagonal (1D) and
    dense (2D) observation-error covariance.
    """

    def __init__(
        self,
        *,
        parameter_precision: sp.sparray | None = None,
        cholesky_factor: sp.sparray | None = None,
        observations: Array,
        covariance: Array,
        alphas: Array | int = 4,
        seed: np.random.Generator | int | None = None,
        rtol: float = 1e-5,
        atol: float = 0.0,
        maxiter: int = 500,
    ) -> None:
        if (parameter_precision is None) == (cholesky_factor is None):
            raise ValueError(
                "provide exactly one of `parameter_precision` or `cholesky_factor`"
            )
        self.observations = np.asarray(observations, dtype=np.float64)
        self.covariance = np.asarray(covariance, dtype=np.float64)
        if self.covariance.ndim not in (1, 2):
            raise ValueError(
                "covariance must be a 1D variance vector or 2D covariance matrix"
            )
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.maxiter = int(maxiter)
        self.rng = None if seed is None else np.random.default_rng(seed)
        self._dense_chol = (
            la.cholesky(self.covariance, lower=True)
            if self.covariance.ndim == 2
            else None
        )

        if isinstance(alphas, (int, np.integer)):
            self.alphas = np.full(int(alphas), float(alphas), dtype=np.float64)
        else:
            raw = np.asarray(alphas, dtype=np.float64)
            self.alphas = raw * float(np.sum(1.0 / raw))

        if cholesky_factor is not None:
            c_csr = cholesky_factor.tocsr()
            c_csr.sort_indices()
            p = c_csr.shape[0]
            self._solver = enif_rs.RustEnIFSolver.from_cholesky_factor(
                p,
                np.ascontiguousarray(c_csr.indptr, dtype=np.int64),
                np.ascontiguousarray(c_csr.indices, dtype=np.int32),
                np.ascontiguousarray(c_csr.data, dtype=np.float64),
            )
        else:
            assert parameter_precision is not None
            px_csr = parameter_precision.tocsr()
            px_csr.sort_indices()
            p = px_csr.shape[0]
            self._solver = enif_rs.RustEnIFSolver.from_precision(
                p,
                np.ascontiguousarray(px_csr.indptr, dtype=np.int64),
                np.ascontiguousarray(px_csr.indices, dtype=np.int32),
                np.ascontiguousarray(px_csr.data, dtype=np.float64),
            )

        self._iteration = -1
        self.last_iterations: npt.NDArray[np.uintp] | None = None
        self.last_converged: npt.NDArray[np.bool_] | None = None

    def step(
        self,
        x_ensemble: Array,
        y_ensemble: Array,
        linearized_model: sp.sparray | Array,
        *,
        residual_variance: Array | None = None,
        perturbations: Array | None = None,
    ) -> Array:
        """Execute one EnIF-MDA assimilation step in Rust and return updated ``X``."""
        self._iteration += 1
        if self._iteration >= len(self.alphas):
            raise RuntimeError("No more assimilation steps remaining")
        alpha = float(self.alphas[self._iteration])
        n_obs, n_ens = y_ensemble.shape

        if perturbations is None:
            gen = self.rng if self.rng is not None else np.random.default_rng()
            if self.covariance.ndim == 1:
                pert = np.sqrt(alpha * self.covariance)[:, None] * gen.standard_normal(
                    (n_obs, n_ens)
                )
            else:
                assert self._dense_chol is not None
                pert = np.sqrt(alpha) * (
                    self._dense_chol @ gen.standard_normal((n_obs, n_ens))
                )
        else:
            pert = np.asarray(perturbations, dtype=np.float64)

        innovation = self.observations[:, None] + pert - y_ensemble
        h_csr = (
            linearized_model.tocsr()
            if isinstance(linearized_model, sp.sparray)
            else sp.csr_array(linearized_model)
        )
        h_csr.sort_indices()
        h_ptr = np.ascontiguousarray(h_csr.indptr, dtype=np.int64)
        h_idx = np.ascontiguousarray(h_csr.indices, dtype=np.int32)
        h_dat = np.ascontiguousarray(h_csr.data, dtype=np.float64)

        res_v = (
            np.zeros(n_obs, dtype=np.float64)
            if residual_variance is None
            else np.asarray(residual_variance, dtype=np.float64)
        )

        if self.covariance.ndim == 1:
            inv_diag = np.ascontiguousarray(
                1.0 / (alpha * self.covariance + res_v), dtype=np.float64
            )
            prec_innov = inv_diag[:, None] * innovation
            self._solver.add_diagonal_term(n_obs, h_ptr, h_idx, h_dat, inv_diag)
        else:
            total_cov = alpha * self.covariance + np.diag(res_v)
            fac = la.cho_factor(total_cov, lower=True)
            prec_innov = la.cho_solve(fac, innovation)
            inv_cov = la.cho_solve(fac, np.eye(n_obs, dtype=np.float64))
            inv_cov = np.ascontiguousarray(
                0.5 * (inv_cov + inv_cov.T), dtype=np.float64
            )
            self._solver.add_dense_term(n_obs, h_ptr, h_idx, h_dat, inv_cov)

        rhs = np.ascontiguousarray(h_csr.T @ prec_innov, dtype=np.float64)
        delta_x, iters, conv = self._solver.solve(
            rhs,
            rtol=self.rtol,
            atol=self.atol,
            maxiter=self.maxiter,
        )
        self.last_iterations = iters
        self.last_converged = conv
        if not np.all(conv):
            n_fail = int(np.sum(~conv))
            log.warning(
                "RustEnIFSmoother CG did not converge on %d/%d realisations "
                "(maxiter=%d)",
                n_fail,
                n_ens,
                self.maxiter,
            )
        return np.asarray(x_ensemble + delta_x, dtype=np.float64)


# ---------------------------------------------------------------------------
# Faithful Python Reference Baseline matching iterative_ensemble_smoother main
# ---------------------------------------------------------------------------


def build_grid_lower_neighbors_py(
    nx: int, ny: int, nz: int = 1, hops: int = 2
) -> list[list[int]]:
    """Build lower-triangular $k$-hop Manhattan predecessor lists in pure Python.

    Matches the sparsity pattern of ``nx.power(grid_graph, k=hops)`` restricted
    to ``j < k`` in ``fit_precision_cholesky_approximate`` without requiring
    ``networkx``.
    """
    p = nx * ny * nz
    offsets: list[tuple[int, int, int]] = []
    for dz in range(-hops, hops + 1):
        for dy in range(-hops, hops + 1):
            for dx in range(-hops, hops + 1):
                if abs(dx) + abs(dy) + abs(dz) > hops:
                    continue
                delta = dz * (nx * ny) + dy * nx + dx
                if delta < 0:
                    offsets.append((dx, dy, dz))
    offsets.sort(key=lambda t: t[2] * (nx * ny) + t[1] * nx + t[0])

    n_xy = nx * ny
    neighbors: list[list[int]] = []
    for k in range(p):
        iz = k // n_xy
        rem = k % n_xy
        iy = rem // nx
        ix = rem % nx
        row: list[int] = []
        for dx, dy, dz in offsets:
            x, y, z = ix + dx, iy + dy, iz + dz
            if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
                row.append(z * n_xy + y * nx + x)
        neighbors.append(row)
    return neighbors


def fit_precision_cholesky_ies_py(
    samples: Array,
    lower_neighbors: list[list[int]] | tuple[tuple[int, ...], ...],
) -> tuple[sp.csc_array, sp.csc_array]:
    """Faithful Python ``ies`` (``main``) Cholesky precision estimator.

    Matches ``optimize_sparse_affine_kr_map`` + ``C.T @ C`` (C-order ``U_std``,
    single-threaded loop, ``np.linalg.solve``, ``lil_array``, and explicit
    ``C.T @ C``).
    """
    u = np.asarray(samples, dtype=np.float64)
    n, p = u.shape
    mu = u.mean(axis=0, keepdims=True)
    sigma = u.std(axis=0)
    safe_sigma = np.where(sigma > 0.0, sigma, 1.0)
    u_std = (u - mu) / safe_sigma[None, :]

    c_lil = sp.lil_array((p, p), dtype=np.float64)
    for k in range(p):
        if sigma[k] <= 0.0:
            c_lil[k, k] = 1.0
            continue
        nbrs = [j for j in lower_neighbors[k] if sigma[j] > 0.0]
        cols = nbrs + [k]
        u_red = u_std[:, cols]
        z = u_red[:, -1]
        if len(cols) == 1:
            alpha = float(np.dot(z, z))
            c_lil[k, k] = float(np.sqrt(n / max(alpha, 1e-12)) / sigma[k])
            continue
        x_mat = u_red[:, :-1]
        gram = x_mat.T @ x_mat
        lam = 2.0 * len(cols)
        np.fill_diagonal(gram, np.diag(gram) + lam)
        rhs = x_mat.T @ z
        beta = np.linalg.solve(gram, rhs)
        alpha = float(np.dot(z, z) - np.dot(rhs, beta))
        diag_std = float(np.sqrt(n / max(alpha, 1e-12)))
        c_lil[k, nbrs] = (-diag_std * beta) / sigma[nbrs]
        c_lil[k, k] = diag_std / sigma[k]

    c_csc = c_lil.tocsc()
    prec = (c_csc.T @ c_csc).tocsc()
    return prec, c_csc


class PythonCGEnIFSmoother:
    """Faithful Python ``ies`` (``main``) EnIF-MDA Jacobi CG smoother.

    Hoists the Jacobi preconditioner diagonal out of the CG loop (fixing the
    per-matvec recomputation bug in ``SPDSolver._solve_cg`` so benchmarks
    compare against a fair Python CG baseline).
    """

    def __init__(
        self,
        *,
        parameter_precision: sp.sparray,
        observations: Array,
        covariance: Array,
        alphas: Array | int = 4,
        seed: np.random.Generator | int | None = None,
        rtol: float = 1e-5,
        maxiter: int = 500,
    ) -> None:
        self.parameter_precision = parameter_precision.tocsr()
        self.observations = np.asarray(observations, dtype=np.float64)
        self.covariance = np.asarray(covariance, dtype=np.float64)
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.rng = None if seed is None else np.random.default_rng(seed)
        self._dense_chol = (
            la.cholesky(self.covariance, lower=True)
            if self.covariance.ndim == 2
            else None
        )

        if isinstance(alphas, (int, np.integer)):
            self.alphas = np.full(int(alphas), float(alphas), dtype=np.float64)
        else:
            raw = np.asarray(alphas, dtype=np.float64)
            self.alphas = raw * float(np.sum(1.0 / raw))

        self._history_h: list[sp.csr_array] = []
        self._history_ht: list[sp.csr_array] = []
        self._history_ops: list[Array] = []
        self._iteration = -1
        self.last_iterations: list[int] = []

    def step(
        self,
        x_ensemble: Array,
        y_ensemble: Array,
        linearized_model: sp.sparray | Array,
        *,
        residual_variance: Array | None = None,
        perturbations: Array | None = None,
    ) -> Array:
        """Execute one EnIF-MDA assimilation step via sequential SciPy Jacobi CG."""
        self._iteration += 1
        if self._iteration >= len(self.alphas):
            raise RuntimeError("No more assimilation steps remaining")
        alpha = float(self.alphas[self._iteration])
        n_obs, n_ens = y_ensemble.shape

        if perturbations is None:
            gen = self.rng if self.rng is not None else np.random.default_rng()
            if self.covariance.ndim == 1:
                pert = np.sqrt(alpha * self.covariance)[:, None] * gen.standard_normal(
                    (n_obs, n_ens)
                )
            else:
                assert self._dense_chol is not None
                pert = np.sqrt(alpha) * (
                    self._dense_chol @ gen.standard_normal((n_obs, n_ens))
                )
        else:
            pert = np.asarray(perturbations, dtype=np.float64)

        innovation = self.observations[:, None] + pert - y_ensemble
        h_csr = (
            linearized_model.tocsr()
            if isinstance(linearized_model, sp.sparray)
            else sp.csr_array(linearized_model)
        )
        ht_csr = h_csr.T.tocsr()

        res_v = (
            np.zeros(n_obs, dtype=np.float64)
            if residual_variance is None
            else np.asarray(residual_variance, dtype=np.float64)
        )
        if self.covariance.ndim == 1:
            op = 1.0 / (alpha * self.covariance + res_v)
            prec_innov = op[:, None] * innovation
        else:
            total_cov = alpha * self.covariance + np.diag(res_v)
            fac = la.cho_factor(total_cov, lower=True)
            prec_innov = la.cho_solve(fac, innovation)
            inv_cov = la.cho_solve(fac, np.eye(n_obs, dtype=np.float64))
            op = 0.5 * (inv_cov + inv_cov.T)

        rhs = np.asarray(ht_csr @ prec_innov, dtype=np.float64)
        self._history_h.append(h_csr)
        self._history_ht.append(ht_csr)
        self._history_ops.append(op)

        p = self.parameter_precision.shape[0]
        first_csr = self.parameter_precision

        diag = first_csr.diagonal().copy()
        for h_k, op_k in zip(self._history_h, self._history_ops, strict=True):
            if op_k.ndim == 1:
                diag += np.asarray(
                    (sp.diags_array(op_k) @ h_k.power(2)).sum(axis=0)
                ).ravel()
            else:
                h_d = h_k.toarray()
                diag += np.sum(h_d * (op_k @ h_d), axis=0)
        inv_diag_m = 1.0 / np.asarray(np.maximum(diag, 1e-15), dtype=np.float64)

        def matvec_a(v: Array) -> Array:
            res = first_csr @ v
            for h_k, ht_k, op_k in zip(
                self._history_h, self._history_ht, self._history_ops, strict=True
            ):
                hv = h_k @ v
                if op_k.ndim == 1:
                    res = res + ht_k @ (op_k * hv)
                else:
                    res = res + ht_k @ (op_k @ hv)
            return np.asarray(res, dtype=np.float64)

        def matvec_m(v: Array) -> Array:
            return inv_diag_m * v

        a_op = spla.LinearOperator((p, p), matvec=matvec_a, dtype=np.float64)
        m_op = spla.LinearOperator((p, p), matvec=matvec_m, dtype=np.float64)

        delta_x = np.empty((p, n_ens), dtype=np.float64)
        iters_all: list[int] = []
        for j in range(n_ens):
            cnt = [0]

            def cb(_: Array, c: list[int] = cnt) -> None:
                c[0] += 1

            sol, _ = spla.cg(
                a_op,
                rhs[:, j],
                M=m_op,
                rtol=self.rtol,
                atol=0.0,
                maxiter=self.maxiter,
                callback=cb,
            )
            delta_x[:, j] = sol
            iters_all.append(cnt[0])
        self.last_iterations = iters_all
        return x_ensemble + delta_x
