"""Isolated-subprocess 4-step EnIF-MDA runtime and peak-memory scaling benchmark.

Measures wall-clock runtime and isolated peak resident set size (RSS) for
four-iteration EnIF-MDA using faithful Python EnIF
(``equinor/iterative_ensemble_smoother`` ``main``) versus the pure-Rust
``enif_rs`` port on 3D anisotropic five-spot seismic assimilation problems
($N = 100$ realisations, geometric MDA weights
$\\alpha = [15, 7.5, 3.75, 1.875]$):

1. **Sweep P (increasing parameters p)**: ``p`` from ``1,024`` to ``524,288``
   at fixed ``m = 1,024`` seismic observations.
2. **Sweep M1 (increasing observations m, in-cache p = 16,384)**: ``m`` from
   ``256`` to ``16,384``.
3. **Sweep M2 (increasing observations m, out-of-cache p = 200,000)**: ``m``
   from ``256`` to ``4,096``.

Both Python and Rust execute the exact same ``iterative_ensemble_smoother``
``main`` four-step EnIF-MDA algorithm: Stages 1 and 2 run once on the prior
(2-hop Manhattan grid sparsity via ``fit_precision_cholesky_approximate``,
closed-form row-wise Cholesky fitting with ``lambda_k = 2 d_k``, ``ddof = 0``,
and explicit ``Lambda_x = C.T @ C``), followed by four closed-loop MDA steps
of Stage 3 (exact ``f64`` LOO-stopped boosted regression at ``learning_rate = 0.5``)
and Stage 4 (accumulated hoisted Jacobi-preconditioned CG at ``rtol = 1e-5``,
``maxiter = 500``).
"""

from __future__ import annotations

# ruff: noqa: T201
import argparse
import gc
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from iterative_ensemble_smoother.enif_linear_regression import (
    linear_boost_ic_regression,
)

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from enif_rust import (  # noqa: E402
    PythonCGEnIFSmoother,
    RustEnIFSmoother,
    build_grid_lower_neighbors_py,
    fit_precision_cholesky_ies_py,
    holp_omp_regression_grid_rs,
    linear_boost_ic_regression_rs,
)
from five_spot import sample_circulant_gaussian_3d  # noqa: E402
from scoring import fair_crps  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data"
ENSEMBLE_SIZE = 100
ALPHA_GEOM = np.array([15.0, 7.5, 3.75, 1.875], dtype=np.float64)


def _eval_forward(h_true: sp.csr_array, x_ens: np.ndarray) -> np.ndarray:
    """Evaluate deterministic nonlinear 3D seismic forward map ``g(X) -> (m, N)``."""
    lin = np.asarray(h_true @ x_ens, dtype=np.float64)
    return np.ascontiguousarray(
        np.tanh(0.6 * lin) + 0.15 * (lin * lin), dtype=np.float64
    )


def _score_ensemble_chunked(
    ensemble: np.ndarray,
    truth: np.ndarray,
    prior_std: np.ndarray,
    *,
    chunk: int = 8192,
) -> dict[str, float]:
    """Compute exact ``score_ensemble`` metrics in row chunks to bound memory."""
    d, _ = ensemble.shape
    sq_err_sum = 0.0
    crps_sum = 0.0
    cov90_sum = 0.0
    var_sum = 0.0
    valid_var_sum = 0.0
    valid_prior_var_sum = 0.0
    valid_count = 0

    for start in range(0, d, chunk):
        end = min(start + chunk, d)
        ec = ensemble[start:end]
        tc = truth[start:end]
        pc = prior_std[start:end]
        n_c = end - start

        mean_c = ec.mean(axis=1)
        std_c = ec.std(axis=1, ddof=1)
        lo_c, hi_c = np.quantile(ec, [0.05, 0.95], axis=1)

        sq_err_sum += float(np.sum((mean_c - tc) ** 2))
        crps_sum += fair_crps(ec, tc) * n_c
        cov90_sum += float(np.sum((tc >= lo_c) & (tc <= hi_c)))
        var_sum += float(np.sum(std_c**2))

        valid = pc > 1e-12
        if np.any(valid):
            valid_var_sum += float(np.sum(std_c[valid] ** 2))
            valid_prior_var_sum += float(np.sum(pc[valid] ** 2))
            valid_count += int(np.sum(valid))

    out = {
        "rmse": float(np.sqrt(sq_err_sum / d)),
        "crps": float(crps_sum / d),
        "coverage90": float(cov90_sum / d),
        "rms_std": float(np.sqrt(var_sum / d)),
    }
    if valid_count > 0 and valid_prior_var_sum > 0.0:
        out["spread_ratio"] = float(np.sqrt(valid_var_sum / valid_prior_var_sum))
    return out


def _self_max_rss_mb() -> float:
    """Return kernel-tracked maximum RSS of the current process in MB."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _current_process_tree_rss_mb(root_pid: int) -> float:
    """Sum current RSS (in MB) across ``root_pid`` and all descendant processes."""
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, kb = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rss_kb[pid] = kb
        children.setdefault(ppid, []).append(pid)

    if root_pid not in rss_kb:
        return 0.0
    total_kb = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, ()))
    return float(total_kb) / 1024.0


def _python_needs_subsampling(p: int, m: int) -> tuple[bool, bool]:
    """Return ``(sub_stage3, sub_stage4)`` subsampling flags for Python."""
    return (p * m > 100_000_000), (p > 55_000)


def _generate_problem_files(
    cache_dir: Path,
    nx: int,
    ny: int,
    nz: int,
    m_side: int,
    n_ens: int,
    seed: int = 777,
) -> dict[str, Any]:
    """Generate 3D FFT prior ensemble, truth, forward map, and 4-step perturbations."""
    rng = np.random.default_rng(seed)
    domain_l = 2000.0
    thickness = 60.0
    dx, dy, dz = domain_l / nx, domain_l / ny, thickness / nz
    major, minor, vert = 500.0, 200.0, 12.0
    angle = float(np.pi / 6.0)
    p = nx * ny * nz
    m = m_side * m_side
    n_steps = len(ALPHA_GEOM)

    x_all = sample_circulant_gaussian_3d(
        nx,
        ny,
        nz,
        dx,
        dy,
        dz,
        n_ens + 1,
        rng,
        std=1.0,
        major=major,
        minor=minor,
        vertical=vert,
        angle=angle,
    )
    x_true = np.ascontiguousarray(x_all[:, 0], dtype=np.float64)
    x_prior = np.ascontiguousarray(x_all[:, 1:], dtype=np.float64)
    u = np.ascontiguousarray(x_prior.T, dtype=np.float64)
    prior_std = np.ascontiguousarray(x_prior.std(axis=1, ddof=1), dtype=np.float64)
    prior_scores = _score_ensemble_chunked(x_prior, x_true, prior_std)
    del x_all

    margin = 0.04 * domain_l
    sx_1d = np.linspace(margin, domain_l - margin, m_side)
    ox, oy = np.meshgrid(sx_1d, sx_1d, indexing="xy")
    obs_xy = np.ascontiguousarray(
        np.column_stack([ox.ravel(), oy.ravel()]), dtype=np.float64
    )

    ix_c = np.clip(np.floor(obs_xy[:, 0] / dx).astype(np.int64), 1, nx - 2)
    iy_c = np.clip(np.floor(obs_xy[:, 1] / dy).astype(np.int64), 1, ny - 2)
    iz_sample = np.linspace(0, nz - 1, min(nz, 4)).round().astype(np.int64)
    n_xy = nx * ny
    offsets_2d = np.array(
        [-nx - 1, -nx, -nx + 1, -1, 0, 1, nx - 1, nx, nx + 1], dtype=np.int64
    )
    w_2d = np.array(
        [0.06, 0.12, 0.06, 0.12, 0.28, 0.12, 0.06, 0.12, 0.06], dtype=np.float64
    )
    base_2d = iy_c * nx + ix_c
    cols_2d = base_2d[:, None] + offsets_2d[None, :]
    all_cols = np.concatenate([cols_2d + iz * n_xy for iz in iz_sample], axis=1)
    all_vals = np.tile(w_2d / len(iz_sample), (m, len(iz_sample)))
    rows_arr = np.repeat(np.arange(m, dtype=np.int32), all_cols.shape[1])
    h_true = sp.csr_array(
        (all_vals.ravel(), (rows_arr, all_cols.ravel().astype(np.int32))),
        shape=(m, p),
        dtype=np.float64,
    )
    h_true.sort_indices()

    y_true = _eval_forward(h_true, x_true[:, None])[:, 0]
    y = np.ascontiguousarray(_eval_forward(h_true, x_prior).T, dtype=np.float64)
    obs_var = np.full(m, 0.10**2, dtype=np.float64)
    obs = y_true + np.sqrt(obs_var) * rng.standard_normal(m)
    pert = np.empty((n_steps, m, n_ens), dtype=np.float64)
    for k, alpha_k in enumerate(ALPHA_GEOM):
        pert[k] = np.sqrt(float(alpha_k) * obs_var)[:, None] * rng.standard_normal(
            (m, n_ens)
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "u.npy", u)
    np.save(cache_dir / "y.npy", y)
    np.save(cache_dir / "obs.npy", obs)
    np.save(cache_dir / "obs_var.npy", obs_var)
    np.save(cache_dir / "pert.npy", pert)
    np.save(cache_dir / "x_true.npy", x_true)
    np.save(cache_dir / "prior_std.npy", prior_std)
    np.save(cache_dir / "h_true_indptr.npy", np.asarray(h_true.indptr, dtype=np.int64))
    np.save(
        cache_dir / "h_true_indices.npy", np.asarray(h_true.indices, dtype=np.int32)
    )
    np.save(cache_dir / "h_true_data.npy", np.asarray(h_true.data, dtype=np.float64))
    (cache_dir / "meta.json").write_text(
        json.dumps({"nx": nx, "ny": ny, "nz": nz}), encoding="utf-8"
    )

    input_bytes = u.nbytes + y.nbytes + obs.nbytes + obs_var.nbytes + pert.nbytes
    del obs_xy, x_prior, u, y, obs, obs_var, pert, x_true, prior_std, h_true
    gc.collect()
    return {
        "grid": [nx, ny, nz],
        "p": p,
        "m": m,
        "n_ens": n_ens,
        "n_steps": n_steps,
        "alphas": ALPHA_GEOM.tolist(),
        "input_arrays_mb": float(input_bytes) / (1024.0 * 1024.0),
        "prior_scores": prior_scores,
    }


def _load_csr(cache_dir: Path, prefix: str, shape: tuple[int, int]) -> sp.csr_array:
    """Load a CSR sparse array saved as ``{prefix}_{indptr,indices,data}.npy``."""
    indptr = np.load(cache_dir / f"{prefix}_indptr.npy")
    indices = np.load(cache_dir / f"{prefix}_indices.npy")
    data = np.load(cache_dir / f"{prefix}_data.npy")
    return sp.csr_array((data, indices, indptr), shape=shape)


def _save_csr(cache_dir: Path, prefix: str, mat: sp.csr_array) -> None:
    """Save a CSR sparse array to ``{prefix}_{indptr,indices,data}.npy``."""
    np.save(cache_dir / f"{prefix}_indptr.npy", np.asarray(mat.indptr, dtype=np.int64))
    np.save(
        cache_dir / f"{prefix}_indices.npy", np.asarray(mat.indices, dtype=np.int32)
    )
    np.save(cache_dir / f"{prefix}_data.npy", np.asarray(mat.data, dtype=np.float64))


def _run_worker(
    cache_dir: Path,
    method: str,
    reg_jobs: int,
    out_file: Path,
    *,
    save_trajectory: bool = False,
) -> None:
    """Execute one isolated 4-step EnIF-MDA measurement inside a fresh child process."""
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    nx, ny, nz = int(meta["nx"]), int(meta["ny"]), int(meta["nz"])
    u = np.load(cache_dir / "u.npy")
    y = np.load(cache_dir / "y.npy")
    obs = np.load(cache_dir / "obs.npy")
    obs_var = np.load(cache_dir / "obs_var.npy")
    pert = np.load(cache_dir / "pert.npy")

    n_ens, p = u.shape
    m = y.shape[1]
    n_steps = len(ALPHA_GEOM)
    h_true = _load_csr(cache_dir, "h_true", (m, p))
    rss_after_load = _self_max_rss_mb()

    out: dict[str, Any] = {
        "method": method,
        "p": p,
        "m": m,
        "n_ens": n_ens,
        "n_steps": n_steps,
        "alphas": ALPHA_GEOM.tolist(),
        "rss_after_load_mb": rss_after_load,
        "stages": {},
        "subsampled": {},
    }

    if method == "python_main":
        sub_s3, sub_s4 = _python_needs_subsampling(p, m)

        # Stage 1 (once): 2-hop 3D grid sparsity pattern
        t0 = time.perf_counter()
        nbrs_py = build_grid_lower_neighbors_py(nx, ny, nz, hops=2)
        t1 = time.perf_counter() - t0
        out["stages"]["stage1_grid_s"] = t1
        out["subsampled"]["stage1"] = False
        out["stage1_rss_mb"] = _self_max_rss_mb()

        # Stage 2 (once): closed-form Cholesky + C.T @ C
        t0 = time.perf_counter()
        prec_x, c_py = fit_precision_cholesky_ies_py(u, nbrs_py)
        t2 = time.perf_counter() - t0
        out["c_nnz"] = int(c_py.nnz)
        out["prec_nnz"] = int(prec_x.nnz)
        del nbrs_py, c_py
        gc.collect()
        out["stages"]["stage2_cholesky_s"] = t2
        out["subsampled"]["stage2"] = False
        out["stage2_rss_mb"] = _self_max_rss_mb()

        x_ens = np.ascontiguousarray(u.T)
        y_ens = np.ascontiguousarray(y.T)
        del u, y
        gc.collect()

        t0 = time.perf_counter()
        sm_py = PythonCGEnIFSmoother(
            parameter_precision=prec_x,
            observations=obs,
            covariance=obs_var,
            alphas=ALPHA_GEOM,
            rtol=1e-5,
            maxiter=500,
        )
        t_cg_init = time.perf_counter() - t0

        s3_per_step: list[float] = []
        s4_per_step: list[float] = []
        h_nnz_per_step: list[int] = []
        cg_iters_per_step: list[float] = []
        cg_conv_per_step: list[bool] = []
        cg_unconv_per_step: list[int] = []
        forward_s = 0.0
        stage3_rss_mb = 0.0
        stage4_rss_mb = 0.0

        for step in range(n_steps):
            u_cur = np.ascontiguousarray(x_ens.T)
            y_cur_t = np.ascontiguousarray(y_ens.T)

            # Stage 3: boosted forward map H_k
            if not sub_s3:
                t0 = time.perf_counter()
                h_mat = linear_boost_ic_regression(
                    u_cur, y_cur_t, learning_rate=0.5, n_jobs=reg_jobs
                )
                s3_per_step.append(time.perf_counter() - t0)
            else:
                m_sub = 64
                t0 = time.perf_counter()
                _ = linear_boost_ic_regression(
                    u_cur, y_cur_t[:, :m_sub], learning_rate=0.5, n_jobs=reg_jobs
                )
                s3_per_step.append((time.perf_counter() - t0) * (m / m_sub))
                h_mat = _load_csr(cache_dir, f"traj_h_{step}", (m, p))
            del u_cur, y_cur_t
            h_nnz_per_step.append(int(h_mat.nnz))
            stage3_rss_mb = max(stage3_rss_mb, _self_max_rss_mb())

            res_var = np.var(y_ens - (h_mat @ x_ens), axis=1, ddof=1)

            # Stage 4: accumulated hoisted Jacobi CG
            n_rhs_py = 10 if sub_s4 else n_ens
            t0 = time.perf_counter()
            x_next_part = sm_py.step(
                x_ens[:, :n_rhs_py],
                y_ens[:, :n_rhs_py],
                h_mat,
                residual_variance=res_var,
                perturbations=pert[step, :, :n_rhs_py],
            )
            dt_cg = (time.perf_counter() - t0) * (n_ens / n_rhs_py)
            if step == 0:
                dt_cg += t_cg_init
            s4_per_step.append(dt_cg)
            cg_iters_per_step.append(float(np.mean(sm_py.last_iterations)))
            n_fail = int(sum(1 for it in sm_py.last_iterations if it >= 500))
            cg_unconv_per_step.append(n_fail)
            cg_conv_per_step.append(n_fail == 0)
            stage4_rss_mb = max(stage4_rss_mb, _self_max_rss_mb())

            if sub_s3 or sub_s4:
                x_ens = np.load(cache_dir / f"traj_x_{step}.npy")
            else:
                x_ens = x_next_part

            if step + 1 < n_steps:
                t0 = time.perf_counter()
                y_ens = _eval_forward(h_true, x_ens)
                forward_s += time.perf_counter() - t0

        out["stages"]["stage3_boost_s"] = float(sum(s3_per_step))
        out["stages"]["stage4_cg_s"] = float(sum(s4_per_step))
        out["stage3_per_step_s"] = s3_per_step
        out["stage4_per_step_s"] = s4_per_step
        out["forward_s"] = forward_s
        out["subsampled"]["stage3"] = sub_s3
        out["subsampled"]["stage4"] = sub_s4
        out["h_nnz_per_step"] = h_nnz_per_step
        out["h_nnz"] = int(sum(h_nnz_per_step))
        out["cg_iters_per_step"] = cg_iters_per_step
        out["cg_iters"] = float(np.mean(cg_iters_per_step))
        out["cg_conv_per_step"] = cg_conv_per_step
        out["cg_unconv_per_step"] = cg_unconv_per_step
        out["cg_all_conv"] = bool(all(cg_conv_per_step))
        out["stage3_rss_mb"] = stage3_rss_mb
        out["stage4_rss_mb"] = stage4_rss_mb
        out["peak_self_rss_mb"] = _self_max_rss_mb()

        del sm_py, prec_x, h_true, y_ens
        gc.collect()
        if not sub_s3 and not sub_s4:
            x_true = np.load(cache_dir / "x_true.npy")
            prior_std = np.load(cache_dir / "prior_std.npy")
            out["post_scores"] = _score_ensemble_chunked(x_ens, x_true, prior_std)

    elif method in ("rust_main", "rust_cholesky", "rust_cholesky_holp"):
        import enif_rs as _enif_rs  # noqa: PLC0415

        enif_rs: Any = _enif_rs

        use_cholesky_pc = method in ("rust_cholesky", "rust_cholesky_holp")
        use_holp_omp = method == "rust_cholesky_holp"

        # Stage 1 (once): parallel 2-hop 3D grid CSR
        t0 = time.perf_counter()
        c_ptr, c_idx = enif_rs.build_grid_lower_csr(nx, ny, nz, 2)
        t1 = time.perf_counter() - t0
        out["stages"]["stage1_grid_s"] = t1
        out["subsampled"]["stage1"] = False
        out["c_nnz"] = int(len(c_idx))
        out["stage1_rss_mb"] = _self_max_rss_mb()

        # Stage 2 (once): parallel closed-form Cholesky (lambda=2*d_k);
        # `rust_main` forms `C.T @ C`, while `rust_cholesky` keeps `C` directly.
        t0 = time.perf_counter()
        c_dat = enif_rs.fit_cholesky_factor_csr(u, c_ptr, c_idx)
        if use_cholesky_pc:
            prior_mat = sp.csr_array((c_dat, c_idx, c_ptr), shape=(p, p))
            t2 = time.perf_counter() - t0
        else:
            p_ptr, p_idx, p_dat = enif_rs.sparse_ct_c_csr(p, c_ptr, c_idx, c_dat)
            prior_mat = sp.csr_array((p_dat, p_idx, p_ptr), shape=(p, p))
            t2 = time.perf_counter() - t0
            del c_ptr, c_idx, c_dat
        out["stages"]["stage2_cholesky_s"] = t2
        out["subsampled"]["stage2"] = False
        out["prec_nnz"] = int(prior_mat.nnz)
        out["stage2_rss_mb"] = _self_max_rss_mb()

        x_ens = np.ascontiguousarray(u.T)
        y_ens = np.ascontiguousarray(y.T)
        del u, y
        gc.collect()

        t0 = time.perf_counter()
        if use_cholesky_pc:
            sm_rs = RustEnIFSmoother(
                cholesky_factor=prior_mat,
                observations=obs,
                covariance=obs_var,
                alphas=ALPHA_GEOM,
                rtol=1e-5,
                maxiter=500,
            )
        else:
            sm_rs = RustEnIFSmoother(
                parameter_precision=prior_mat,
                observations=obs,
                covariance=obs_var,
                alphas=ALPHA_GEOM,
                rtol=1e-5,
                maxiter=500,
            )
        t_cg_init = time.perf_counter() - t0

        s3_per_step = []
        s4_per_step = []
        h_nnz_per_step = []
        cg_iters_per_step = []
        cg_conv_per_step = []
        cg_unconv_per_step = []
        forward_s = 0.0
        stage3_rss_mb = 0.0
        stage4_rss_mb = 0.0

        for step in range(n_steps):
            u_cur = np.ascontiguousarray(x_ens.T)
            y_cur_t = np.ascontiguousarray(y_ens.T)

            # Stage 3: sparse forward map H_k (boosting or C2F Ridge-HOLP + Ridge-OMP)
            t0 = time.perf_counter()
            if use_holp_omp:
                h_mat, _ = holp_omp_regression_grid_rs(u_cur, y_cur_t, nx, ny, nz)
            else:
                h_mat, _ = linear_boost_ic_regression_rs(
                    u_cur, y_cur_t, learning_rate=0.5
                )
            s3_per_step.append(time.perf_counter() - t0)
            del u_cur, y_cur_t
            h_nnz_per_step.append(int(h_mat.nnz))
            stage3_rss_mb = max(stage3_rss_mb, _self_max_rss_mb())

            res_var = np.var(y_ens - (h_mat @ x_ens), axis=1, ddof=1)

            # Stage 4: blocked [f64; 4] parallel multi-RHS accumulated Jacobi CG
            t0 = time.perf_counter()
            x_ens = sm_rs.step(
                x_ens,
                y_ens,
                h_mat,
                residual_variance=res_var,
                perturbations=pert[step],
            )
            dt_cg = time.perf_counter() - t0
            if step == 0:
                dt_cg += t_cg_init
            s4_per_step.append(dt_cg)
            assert sm_rs.last_iterations is not None
            assert sm_rs.last_converged is not None
            cg_iters_per_step.append(float(np.mean(sm_rs.last_iterations)))
            n_fail = int(np.sum(~sm_rs.last_converged))
            cg_unconv_per_step.append(n_fail)
            cg_conv_per_step.append(n_fail == 0)
            stage4_rss_mb = max(stage4_rss_mb, _self_max_rss_mb())

            if save_trajectory:
                _save_csr(cache_dir, f"traj_h_{step}", h_mat)
                np.save(cache_dir / f"traj_x_{step}.npy", x_ens)

            if step + 1 < n_steps:
                t0 = time.perf_counter()
                y_ens = _eval_forward(h_true, x_ens)
                forward_s += time.perf_counter() - t0

        out["stages"]["stage3_boost_s"] = float(sum(s3_per_step))
        out["stages"]["stage4_cg_s"] = float(sum(s4_per_step))
        out["stage3_per_step_s"] = s3_per_step
        out["stage4_per_step_s"] = s4_per_step
        out["forward_s"] = forward_s
        out["subsampled"]["stage3"] = False
        out["subsampled"]["stage4"] = False
        out["h_nnz_per_step"] = h_nnz_per_step
        out["h_nnz"] = int(sum(h_nnz_per_step))
        out["cg_iters_per_step"] = cg_iters_per_step
        out["cg_iters"] = float(np.mean(cg_iters_per_step))
        out["cg_conv_per_step"] = cg_conv_per_step
        out["cg_unconv_per_step"] = cg_unconv_per_step
        out["cg_all_conv"] = bool(all(cg_conv_per_step))
        out["stage3_rss_mb"] = stage3_rss_mb
        out["stage4_rss_mb"] = stage4_rss_mb
        out["peak_self_rss_mb"] = _self_max_rss_mb()

        del sm_rs, prior_mat, h_true, y_ens
        gc.collect()
        x_true = np.load(cache_dir / "x_true.npy")
        prior_std = np.load(cache_dir / "prior_std.npy")
        out["post_scores"] = _score_ensemble_chunked(x_ens, x_true, prior_std)
    else:
        raise ValueError(f"Unknown method {method}")

    out["total_time_s"] = float(sum(out["stages"].values()))
    out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def _run_isolated_method(
    cache_dir: Path,
    method: str,
    reg_jobs: int,
    *,
    save_trajectory: bool = False,
) -> dict[str, Any]:
    """Spawn a clean subprocess for ``method`` and monitor process-tree peak RSS."""
    out_file = cache_dir / f"res_{method}.json"
    if out_file.exists():
        out_file.unlink()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--cache-dir",
        str(cache_dir),
        "--method",
        method,
        "--reg-jobs",
        str(reg_jobs),
        "--worker-out",
        str(out_file),
    ]
    if save_trajectory:
        cmd.append("--save-trajectory")
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    py_dir = str(PYTHON_DIR)
    existing_py_path = env.get("PYTHONPATH", "")
    parts = [p for p in existing_py_path.split(os.pathsep) if p]
    if py_dir not in parts:
        env["PYTHONPATH"] = os.pathsep.join([py_dir, *parts])
    proc = subprocess.Popen(cmd, env=env)
    peak_tree_mb = 0.0
    while proc.poll() is None:
        cur_mb = _current_process_tree_rss_mb(proc.pid)
        if cur_mb > peak_tree_mb:
            peak_tree_mb = cur_mb
        time.sleep(0.03)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed for method={method} (exit={proc.returncode})"
        )
    data: dict[str, Any] = json.loads(out_file.read_text(encoding="utf-8"))
    data["peak_tree_rss_mb"] = float(max(peak_tree_mb, data["peak_self_rss_mb"]))
    return data


def _run_point(
    sweep_name: str,
    nx: int,
    ny: int,
    nz: int,
    m_side: int,
    methods: list[str],
    *,
    reg_jobs: int,
    existing_point: dict[str, Any] | None = None,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all requested isolated methods on one ``(nx, ny, nz, m_side)`` point."""
    p = nx * ny * nz
    m = m_side * m_side
    point_rec: dict[str, Any] = (
        dict(existing_point)
        if existing_point is not None
        else {
            "sweep": sweep_name,
            "grid": [nx, ny, nz],
            "p": p,
            "m": m,
            "n_ens": ENSEMBLE_SIZE,
            "n_steps": len(ALPHA_GEOM),
            "alphas": ALPHA_GEOM.tolist(),
            "methods": {},
        }
    )
    missing = [meth for meth in methods if meth not in point_rec["methods"]]
    if not missing:
        print(f"  [cached] {sweep_name} p={p:,}, m={m:,}", flush=True)
        return point_rec

    sub_s3, sub_s4 = _python_needs_subsampling(p, m)
    py_needs_traj = "python_main" in missing and (sub_s3 or sub_s4)
    # Run rust_main first so subsampled Python steps reuse the exact trajectory
    if py_needs_traj and "rust_main" not in missing:
        missing = ["rust_main"] + missing
    ordered_missing = sorted(missing, key=lambda name: 0 if name == "rust_main" else 1)

    tmp_root = Path(tempfile.gettempdir()) if tmp_dir is None else tmp_dir
    tmp_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"enif_mda4_{p}_{m}_", dir=str(tmp_root)))
    try:
        print(
            f"\n[{sweep_name}] Generating {nx}x{ny}x{nz} (p={p:,}), "
            f"m={m:,} (4-step EnIF-MDA)...",
            flush=True,
        )
        meta = _generate_problem_files(cache_dir, nx, ny, nz, m_side, ENSEMBLE_SIZE)
        point_rec.update(meta)
        for meth in ordered_missing:
            save_traj = meth == "rust_main" and py_needs_traj
            res = _run_isolated_method(
                cache_dir, meth, reg_jobs, save_trajectory=save_traj
            )
            point_rec["methods"][meth] = res
            st = res["stages"]
            sub_flag = "*" if any(res.get("subsampled", {}).values()) else " "
            crps_str = (
                f" | CRPS={res['post_scores']['crps']:.4f}"
                if "post_scores" in res
                else ""
            )
            print(
                f"  {meth:12s}{sub_flag}| 4-step={res['total_time_s']:7.2f}s "
                f"(s1={st['stage1_grid_s']:.4f}, s2={st['stage2_cholesky_s']:.3f}, "
                f"s3={st['stage3_boost_s']:.2f}, s4={st['stage4_cg_s']:.3f} "
                f"[{res['cg_iters']:.1f} it]) | "
                f"peak_RSS={res['peak_tree_rss_mb']:6.0f} MB "
                f"(self={res['peak_self_rss_mb']:.0f}, "
                f"load={res['rss_after_load_mb']:.0f})"
                f"{crps_str}",
                flush=True,
            )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return point_rec


def main() -> None:
    """Run the isolated-subprocess 4-step EnIF-MDA runtime and memory scaling suite."""
    parser = argparse.ArgumentParser(
        description="Isolated 4-step EnIF-MDA scaling benchmark"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--method", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--save-trajectory", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--reg-jobs", type=int, default=8)
    parser.add_argument(
        "--output", type=Path, default=OUT_DIR / "isolated_scaling.json"
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=None,
        help="Directory for temporary problem arrays",
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Ignore existing JSON cache"
    )
    args = parser.parse_args()

    if args.worker:
        assert args.cache_dir is not None
        assert args.method is not None
        assert args.worker_out is not None
        _run_worker(
            args.cache_dir,
            args.method,
            args.reg_jobs,
            args.worker_out,
            save_trajectory=args.save_trajectory,
        )
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    if args.output.exists() and not args.fresh:
        results = json.loads(args.output.read_text(encoding="utf-8"))

    def save() -> None:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # 1. Sweep P: increasing p from 1,024 to 524,288 at fixed m = 1,024
    sweep_p_specs: list[tuple[int, int, int, int, list[str]]] = [
        (
            16,
            16,
            4,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            32,
            32,
            4,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            32,
            32,
            16,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            64,
            64,
            12,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            100,
            100,
            10,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            100,
            100,
            20,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (128, 128, 32, 32, ["rust_main", "rust_cholesky", "rust_cholesky_holp"]),
    ]
    existing_p = {r["p"]: r for r in results.get("sweep_p", [])}
    out_p: list[dict[str, Any]] = []
    for nx, ny, nz, ms, meths in sweep_p_specs:
        p = nx * ny * nz
        rec = _run_point(
            "sweep_p",
            nx,
            ny,
            nz,
            ms,
            meths,
            reg_jobs=args.reg_jobs,
            existing_point=existing_p.get(p),
            tmp_dir=args.tmp_dir,
        )
        out_p.append(rec)
        results["sweep_p"] = out_p
        save()

    # 2. Sweep M1: increasing m from 256 to 16,384 at in-cache p = 16,384
    p16k_m1k = next((r for r in out_p if r["p"] == 16_384 and r["m"] == 1_024), None)
    sweep_m1_specs: list[tuple[int, int, int, int, list[str]]] = [
        (
            32,
            32,
            16,
            16,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            32,
            32,
            16,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            32,
            32,
            16,
            64,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            32,
            32,
            16,
            128,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
    ]
    existing_m1 = {r["m"]: r for r in results.get("sweep_m_16k", [])}
    if p16k_m1k is not None:
        if 1_024 not in existing_m1:
            existing_m1[1_024] = {**p16k_m1k, "sweep": "sweep_m_16k"}
        elif (
            "rust_cholesky_holp" in p16k_m1k["methods"]
            and "rust_cholesky_holp" not in existing_m1[1_024]["methods"]
        ):
            existing_m1[1_024]["methods"]["rust_cholesky_holp"] = p16k_m1k["methods"][
                "rust_cholesky_holp"
            ]
    out_m1: list[dict[str, Any]] = []
    for nx, ny, nz, ms, meths in sweep_m1_specs:
        m = ms * ms
        rec = _run_point(
            "sweep_m_16k",
            nx,
            ny,
            nz,
            ms,
            meths,
            reg_jobs=args.reg_jobs,
            existing_point=existing_m1.get(m),
            tmp_dir=args.tmp_dir,
        )
        out_m1.append(rec)
        results["sweep_m_16k"] = out_m1
        save()

    # 3. Sweep M2: increasing m from 256 to 4,096 at out-of-cache p = 200,000
    p200k_m1k = next((r for r in out_p if r["p"] == 200_000 and r["m"] == 1_024), None)
    sweep_m2_specs: list[tuple[int, int, int, int, list[str]]] = [
        (
            100,
            100,
            20,
            16,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            100,
            100,
            20,
            32,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
        (
            100,
            100,
            20,
            64,
            ["rust_main", "rust_cholesky", "rust_cholesky_holp", "python_main"],
        ),
    ]
    existing_m2 = {r["m"]: r for r in results.get("sweep_m_200k", [])}
    if p200k_m1k is not None:
        if 1_024 not in existing_m2:
            existing_m2[1_024] = {**p200k_m1k, "sweep": "sweep_m_200k"}
        elif (
            "rust_cholesky_holp" in p200k_m1k["methods"]
            and "rust_cholesky_holp" not in existing_m2[1_024]["methods"]
        ):
            existing_m2[1_024]["methods"]["rust_cholesky_holp"] = p200k_m1k["methods"][
                "rust_cholesky_holp"
            ]
    out_m2: list[dict[str, Any]] = []
    for nx, ny, nz, ms, meths in sweep_m2_specs:
        m = ms * ms
        rec = _run_point(
            "sweep_m_200k",
            nx,
            ny,
            nz,
            ms,
            meths,
            reg_jobs=args.reg_jobs,
            existing_point=existing_m2.get(m),
            tmp_dir=args.tmp_dir,
        )
        out_m2.append(rec)
        results["sweep_m_200k"] = out_m2
        save()

    print(
        f"\nSaved isolated 4-step EnIF-MDA scaling benchmark to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
