"""Cross-language parity and PyO3 boundary tests for ``enif_rs``.

Core mathematical invariants of every Rust kernel ($k$-hop graph expansion,
Cholesky KKT stationarity, affine equivariance, boosting invariances, Jacobi and
Cholesky Block-CG convergence, and EnIF-MDA telescoping) are tested via
``proptest`` in ``enif_rs/tests/properties_*.rs``.

This Python suite verifies:
1. Exact numerical parity between ``enif_rs`` and
   ``iterative_ensemble_smoother`` across all four EnIF stages (grid/graph
   $k$-hop precision, exact ``f64`` boosting, and accumulated multi-step
   diagonal and dense EnIF assimilation).
2. Safe handling of non-C-contiguous (Fortran-ordered ``.T``) NumPy inputs and
   clean ``EnifError`` -> ``ValueError`` FFI translation.
3. Exact covariance accuracy of the scalable 2D/3D FFT circulant-embedding
   samplers in ``enif_rs/python/five_spot.py``.
"""

from __future__ import annotations

from typing import Any

import enif_rs as _enif_rs
import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
from enif_rust import (
    PythonCGEnIFSmoother,
    RustEnIFSmoother,
    build_grid_lower_neighbors_py,
    fit_cholesky_factor_grid_rs,
    fit_precision_cholesky_ies_py,
    fit_precision_graph_rs,
    fit_precision_grid_rs,
    holp_omp_regression_global_rs,
    holp_omp_regression_graph_rs,
    holp_omp_regression_grid_rs,
    linear_boost_ic_regression_rs,
)
from five_spot import (
    FiveSpotConfig,
    build_error_covariance,
    build_layout,
    sample_observation_noise,
    sample_prior_ensemble,
)
from scipy.spatial.distance import cdist

from iterative_ensemble_smoother.enif import EnIF
from iterative_ensemble_smoother.enif_linear_regression import (
    linear_boost_ic_regression,
)
from iterative_ensemble_smoother.enif_precision_estimation import (
    fit_precision_cholesky_approximate,
)

enif_rs: Any = _enif_rs


def test_precision_fitting_parity_with_python_ies_main() -> None:
    """Rust 2-hop grid and graph Cholesky precision match ``ies`` exactly."""
    rng = np.random.default_rng(123)
    side = 8
    p = side * side
    n_ens = 40

    coords = np.indices((side, side), dtype=np.float64).reshape(2, -1).T
    cov = np.exp(-cdist(coords, coords) / 2.5) + 1e-8 * np.eye(p)
    samples = (np.linalg.cholesky(cov) @ rng.standard_normal((p, n_ens))).T

    lower_nbrs_3d = build_grid_lower_neighbors_py(side, side, 1, hops=2)

    # Build 1-hop 2D adjacency graph with row-major node indices 0..p-1
    adj_rows, adj_cols = [], []
    graph_u: nx.Graph[int] = nx.Graph()
    graph_u.add_nodes_from(range(p))
    for iy in range(side):
        for ix in range(side):
            k = iy * side + ix
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx_i, ny_i = ix + dx, iy + dy
                if 0 <= nx_i < side and 0 <= ny_i < side:
                    nbr = ny_i * side + nx_i
                    adj_rows.append(k)
                    adj_cols.append(nbr)
                    graph_u.add_edge(k, nbr)

    prec_ies_ref = fit_precision_cholesky_approximate(
        U=samples, Graph_u=graph_u, neighbourhood_expansion=2
    )
    prec_ies, c_ies = fit_precision_cholesky_ies_py(samples, lower_nbrs_3d)
    prec_rs, c_rs = fit_precision_grid_rs(samples, side, side, 1, hops=2)

    np.testing.assert_allclose(c_rs.toarray(), c_ies.toarray(), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        prec_rs.toarray(), prec_ies_ref.toarray(), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        prec_rs.toarray(), prec_ies.toarray(), rtol=1e-10, atol=1e-10
    )

    # General 1-hop adjacency expanded by 2 hops matches direct grid builder
    adj = sp.csr_array((np.ones(len(adj_rows)), (adj_rows, adj_cols)), shape=(p, p))
    prec_g, c_g = fit_precision_graph_rs(samples, adj, hops=2)
    np.testing.assert_allclose(c_g.toarray(), c_rs.toarray(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        prec_g.toarray(), prec_rs.toarray(), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("learning_rate", [0.5, 0.2])  # type: ignore[untyped-decorator]
def test_boosted_regression_parity_with_python_ies_main(learning_rate: float) -> None:
    """Rust exact tiled ``f64`` boosting matches ``ies`` boosted regression."""
    rng = np.random.default_rng(77)
    n_ens, p, m = 50, 300, 25
    z = rng.standard_normal((n_ens, p + 6))
    u = np.lib.stride_tricks.sliding_window_view(z, 7, axis=1).mean(axis=2)
    h_true = sp.random_array((m, p), density=0.03, random_state=rng, format="csr")
    y = u @ h_true.T + 0.3 * rng.standard_normal((n_ens, m))

    h_py = linear_boost_ic_regression(u, y, learning_rate=learning_rate, n_jobs=1)
    h_rs, total_iters = linear_boost_ic_regression_rs(u, y, learning_rate=learning_rate)
    assert total_iters > 0
    np.testing.assert_allclose(h_rs.toarray(), h_py.toarray(), rtol=1e-9, atol=1e-10)


def test_holp_omp_regression_grid_graph_and_global_recovery() -> None:
    """Rust HOLP+Ridge-OMP recovers sparse operators in grid, graph, and global mode."""
    rng = np.random.default_rng(202604)
    nx_g, ny_g, nz_g = 9, 7, 3  # non-multiples of 4 to test boundary blocks
    p = nx_g * ny_g * nz_g
    n_ens, m = 90, 12
    u = rng.standard_normal((n_ens, p))
    rows, cols, vals = [], [], []
    true_supp: list[tuple[int, int]] = []
    for i in range(m):
        c0 = (i * 13) % p
        c1 = (i * 13 + 77) % p
        true_supp.append((c0, c1))
        rows.extend([i, i])
        cols.extend([c0, c1])
        vals.extend([1.8, -1.2])
    h_true = sp.csr_array((vals, (rows, cols)), shape=(m, p))
    y = u @ h_true.T + 0.1 * rng.standard_normal((n_ens, m))

    # Build 1-hop 3D adjacency CSR for graph mode
    n_xy = nx_g * ny_g
    ar, ac = [], []
    for k in range(p):
        iz, rem = divmod(k, n_xy)
        iy, ix = divmod(rem, nx_g)
        for dx, dy, dz in (
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ):
            x2, y2, z2 = ix + dx, iy + dy, iz + dz
            if 0 <= x2 < nx_g and 0 <= y2 < ny_g and 0 <= z2 < nz_g:
                ar.append(k)
                ac.append(z2 * n_xy + y2 * nx_g + x2)
    adj = sp.csr_array((np.ones(len(ar)), (ar, ac)), shape=(p, p))

    h_grid, p2_grid = holp_omp_regression_grid_rs(
        u, y, nx_g, ny_g, nz_g, ridge_lambda=0.5
    )
    h_graph, p2_graph = holp_omp_regression_graph_rs(u, y, adj, ridge_lambda=0.5)
    h_glob, p2_glob = holp_omp_regression_global_rs(u, y, ridge_lambda=0.5)

    for h_est, p2 in ((h_grid, p2_grid), (h_graph, p2_graph), (h_glob, p2_glob)):
        assert h_est.shape == (m, p)
        assert p2 >= 0
        for i, (c0, c1) in enumerate(true_supp):
            row_cols = set(
                h_est.indices[h_est.indptr[i] : h_est.indptr[i + 1]].tolist()
            )
            assert c0 in row_cols
            assert c1 in row_cols
        rel_err = np.linalg.norm(h_est.toarray() - h_true.toarray()) / np.linalg.norm(
            h_true.toarray()
        )
        assert rel_err < 0.08

    # Fortran-contiguous `.T` input matches C-contiguous input
    h_grid_f, _ = holp_omp_regression_grid_rs(
        u.copy(order="F"), y.copy(order="F"), nx_g, ny_g, nz_g, ridge_lambda=0.5
    )
    np.testing.assert_allclose(
        h_grid_f.toarray(), h_grid.toarray(), rtol=1e-12, atol=1e-12
    )
    with pytest.raises(ValueError, match="holp_ridge_frac"):
        holp_omp_regression_grid_rs(u, y, nx_g, ny_g, nz_g, holp_ridge_frac=-1.0)


@pytest.mark.parametrize("dense_cov", [False, True])  # type: ignore[untyped-decorator]
def test_multistep_enif_smoother_parity_with_dense_and_python_cg(
    dense_cov: bool,
) -> None:
    """Multi-step Rust Block-CG matches exact dense ``ies.EnIF`` and Python CG."""
    rng = np.random.default_rng(2026)
    side = 8
    p, m, n_ens = side * side, 36, 30
    alphas = np.array([6.0, 3.0, 2.0], dtype=np.float64)

    coords = np.indices((side, side), dtype=np.float64).reshape(2, -1).T
    cov_x = np.exp(-cdist(coords, coords) / 2.5) + 1e-8 * np.eye(p)
    x_prior = np.linalg.cholesky(cov_x) @ rng.standard_normal((p, n_ens))

    prec_x, c_factor = fit_precision_grid_rs(x_prior.T, side, side, 1, hops=2)
    c_only = fit_cholesky_factor_grid_rs(x_prior.T, side, side, 1, hops=2)
    np.testing.assert_allclose(
        c_only.toarray(), c_factor.toarray(), rtol=1e-14, atol=1e-14
    )

    obs_sig = np.full(m, 0.25)
    if dense_cov:
        lags = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
        cov_r = (0.25**2) * (0.2 * np.eye(m) + 0.8 * (0.7**lags))
    else:
        cov_r = obs_sig**2

    obs = rng.standard_normal(m)
    sm_dense = EnIF(
        parameter_precision=prec_x.tocsc(),
        observations=obs,
        covariance=cov_r,
        alpha=alphas,
        solver="dense",
    )
    sm_rust = RustEnIFSmoother(
        parameter_precision=prec_x,
        observations=obs,
        covariance=cov_r,
        alphas=alphas,
        rtol=1e-9,
    )
    sm_rust_chol = RustEnIFSmoother(
        cholesky_factor=c_only,
        observations=obs,
        covariance=cov_r,
        alphas=alphas,
        rtol=1e-9,
    )
    sm_py_cg = PythonCGEnIFSmoother(
        parameter_precision=prec_x,
        observations=obs,
        covariance=cov_r,
        alphas=alphas,
        rtol=1e-9,
    )

    x_d, x_r, x_rc, x_p = x_prior.copy(), x_prior.copy(), x_prior.copy(), x_prior.copy()
    for alpha_k in alphas:
        h_k = sp.random_array((m, p), density=0.08, random_state=rng, format="csr")
        y_k = h_k @ x_d + 0.05 * rng.standard_normal((m, n_ens))
        res_var = np.full(m, 0.02)
        base_pert = 0.2 * rng.standard_normal((m, n_ens))
        scaled_pert = np.sqrt(float(alpha_k)) * base_pert

        sm_dense.prepare_assimilation(Y=y_k, observation_perturbations=base_pert)
        x_d = sm_dense.assimilate(
            X=x_d, linearized_model=h_k.tocsc(), residual_covariance=res_var
        )
        x_r = sm_rust.step(
            x_r, y_k, h_k, residual_variance=res_var, perturbations=scaled_pert
        )
        x_rc = sm_rust_chol.step(
            x_rc, y_k, h_k, residual_variance=res_var, perturbations=scaled_pert
        )
        x_p = sm_py_cg.step(
            x_p, y_k, h_k, residual_variance=res_var, perturbations=scaled_pert
        )

        assert sm_rust.last_converged is not None
        assert np.all(sm_rust.last_converged)
        assert sm_rust_chol.last_converged is not None
        assert np.all(sm_rust_chol.last_converged)
        np.testing.assert_allclose(x_r, x_d, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x_rc, x_d, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x_rc, x_r, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x_p, x_d, rtol=1e-6, atol=1e-6)


def test_pyo3_boundary_handles_fortran_layout_and_invalid_inputs() -> None:
    """PyO3 accepts Fortran-ordered ``.T`` arrays and translates ``EnifError``."""
    rng = np.random.default_rng(7)
    u_f = rng.standard_normal((16, 25)).T  # (25, 16) Fortran-contiguous
    assert not u_f.flags["C_CONTIGUOUS"]
    ptr, idx = enif_rs.build_grid_lower_csr(4, 4, 1, hops=2)
    c_f = enif_rs.fit_cholesky_factor_csr(u_f, ptr, idx)
    c_c = enif_rs.fit_cholesky_factor_csr(np.ascontiguousarray(u_f), ptr, idx)
    np.testing.assert_allclose(c_f, c_c)

    bad_u = np.ascontiguousarray(u_f).copy()
    bad_u[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        enif_rs.fit_cholesky_factor_csr(bad_u, ptr, idx)

    with pytest.raises(ValueError, match="grid"):
        enif_rs.build_grid_lower_csr(0, 4, 1, hops=2)

    with pytest.raises(ValueError, match="upper-triangular"):
        enif_rs.RustEnIFSolver.from_cholesky_factor(
            2,
            np.array([0, 2, 3], dtype=np.int64),
            np.array([0, 1, 1], dtype=np.int32),
            np.array([1.0, 0.5, 2.0], dtype=np.float64),
        )

    with pytest.raises(ValueError, match="exactly one"):
        RustEnIFSmoother(
            observations=np.zeros(2),
            covariance=np.ones(2),
        )


def test_circulant_fft_prior_and_noise_samplers_reproduce_analytical_covariance() -> (
    None
):
    """2D/3D FFT circulant embedding reproduces exact five-spot covariances."""
    rng = np.random.default_rng(999)

    cfg2 = FiveSpotConfig(nx=12, nz=1, obs_grid_side=8)
    l2_dense = build_layout(cfg2, build_dense_operators=True)
    l2_fft = build_layout(cfg2, build_dense_operators=False)
    assert l2_dense.prior_chol is not None
    assert l2_fft.prior_chol is None
    cov2_true = l2_dense.prior_chol @ l2_dense.prior_chol.T
    cov2_emp = np.cov(sample_prior_ensemble(l2_fft, 10_000, rng))
    assert np.linalg.norm(cov2_emp - cov2_true) / np.linalg.norm(cov2_true) < 0.05

    cfg3 = FiveSpotConfig(nx=6, nz=4, thickness=12.0, aniso_vertical=4.0)
    l3_dense = build_layout(cfg3, build_dense_operators=True)
    l3_fft = build_layout(cfg3, build_dense_operators=False)
    assert l3_dense.prior_chol is not None
    cov3_true = l3_dense.prior_chol @ l3_dense.prior_chol.T
    cov3_emp = np.cov(sample_prior_ensemble(l3_fft, 20_000, rng))
    assert np.linalg.norm(cov3_emp - cov3_true) / np.linalg.norm(cov3_true) < 0.05

    r_true = build_error_covariance(l2_dense, "correlated")
    r_emp = np.cov(
        sample_observation_noise(l2_fft, "correlated", rng, n_samples=10_000)
    )
    assert np.linalg.norm(r_emp - r_true) / np.linalg.norm(r_true) < 0.05
