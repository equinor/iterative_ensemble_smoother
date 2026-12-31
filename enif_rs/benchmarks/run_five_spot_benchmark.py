"""Closed-loop 3D JutulDarcy five-spot validation for the pure-Rust EnIF port.

Compares faithful Python EnIF (`equinor/iterative_ensemble_smoother` ``main``:
2-hop 3D grid graph + ``lambda_k = 2 d_k`` closed-form Cholesky + ``C.T @ C`` +
``joblib`` exact ``f64`` boosted ``H`` at learning rate ``0.5`` + hoisted SciPy
Jacobi CG) against the pure-Rust ``enif_rs`` port across three 3D closed-loop
four-step waterflood assimilation cases, recording per-stage wall times,
reservoir simulator time, CG iteration counts, and posterior field/forecast
accuracy parity.
"""

from __future__ import annotations

# ruff: noqa: T201
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import enif_rs as _enif_rs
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
from five_spot import (  # noqa: E402
    Array,
    FiveSpotConfig,
    FiveSpotPool,
    build_layout,
    sample_observation_noise,
    sample_prior_ensemble,
)
from scoring import score_ensemble  # noqa: E402

enif_rs: Any = _enif_rs

OUT_DIR = Path(__file__).resolve().parent / "data"
ALPHA_GEOM = np.array([15.0, 7.5, 3.75, 1.875], dtype=np.float64)
ENSEMBLE_SIZE = 100


def _forecast_slices(
    sim_out: dict[str, Array], cfg: FiveSpotConfig
) -> dict[str, Array]:
    """Extract flattened withheld forecast production arrays."""
    nh = cfg.n_history_steps
    wcut = np.asarray(sim_out["water_cut"], dtype=np.float64)
    orat = np.asarray(sim_out["oil_rate"], dtype=np.float64)
    bhp = np.asarray(sim_out["inj_bhp_bar"], dtype=np.float64)
    if wcut.ndim == 2:
        return {
            "wcut_fcst": wcut[nh:, :].ravel(),
            "orat_fcst": orat[nh:, :].ravel(),
            "bhp_fcst": bhp[nh:].ravel(),
        }
    n_ens = wcut.shape[2]
    return {
        "wcut_fcst": wcut[nh:, :, :].reshape(-1, n_ens),
        "orat_fcst": orat[nh:, :, :].reshape(-1, n_ens),
        "bhp_fcst": bhp[nh:, :].reshape(-1, n_ens),
    }


def _evaluate_posterior(
    x_post: Array,
    sim_post: dict[str, Array],
    x_true: Array,
    truth_fcst: dict[str, Array],
    prior_field_std: Array,
    prior_fcst_std: dict[str, Array],
    cfg: FiveSpotConfig,
) -> dict[str, dict[str, float]]:
    """Evaluate posterior field and withheld forecast scores."""
    fcst = _forecast_slices(sim_post, cfg)
    return {
        "field": score_ensemble(x_post, x_true, prior_field_std),
        "wcut_fcst": score_ensemble(
            fcst["wcut_fcst"], truth_fcst["wcut_fcst"], prior_fcst_std["wcut_fcst"]
        ),
        "orat_fcst": score_ensemble(
            fcst["orat_fcst"], truth_fcst["orat_fcst"], prior_fcst_std["orat_fcst"]
        ),
        "bhp_fcst": score_ensemble(
            fcst["bhp_fcst"], truth_fcst["bhp_fcst"], prior_fcst_std["bhp_fcst"]
        ),
    }


def _run_tier1_case(
    name: str,
    cfg: FiveSpotConfig,
    *,
    workers: int,
    reg_jobs: int,
    run_full_python: bool,
    preconditioner: str = "cholesky",
    seed: int = 51_000_000,
) -> dict[str, Any]:
    """Run one closed-loop four-step five-spot case comparing Python and Rust EnIF."""
    layout = build_layout(cfg, build_dense_operators=False)
    p = cfg.num_cells
    m = layout.num_observations
    print(
        f"\n=== Tier 1 case '{name}': {cfg.nx}x{cfg.nx}x{cfg.nz} "
        f"(p={p:,}), m={m:,}, N={ENSEMBLE_SIZE} ===",
        flush=True,
    )

    x_true = sample_prior_ensemble(layout, 1, np.random.default_rng([seed, 0]))[:, 0]
    x_prior = sample_prior_ensemble(
        layout, ENSEMBLE_SIZE, np.random.default_rng([seed, 1])
    )
    err = sample_observation_noise(
        layout, "independent", np.random.default_rng([seed, 2])
    )

    with FiveSpotPool(cfg, workers=workers) as pool:
        t0 = time.perf_counter()
        sim_true = pool.simulate(x_true[:, None], history_only=False)
        sim_true_1 = {
            k: (v[..., 0] if v.ndim > 1 and k != "times_days" else v)
            for k, v in sim_true.items()
        }
        y_true = layout.extract_responses(sim_true_1)
        truth_fcst = _forecast_slices(sim_true_1, cfg)

        sim_prior = pool.simulate(x_prior, history_only=False)
        t_sim_prior = time.perf_counter() - t0
        y_prior = layout.extract_responses(sim_prior)
        obs = y_true + err

        prior_field_std = x_prior.std(axis=1, ddof=1)
        prior_fcst = _forecast_slices(sim_prior, cfg)
        prior_fcst_std = {k: v.std(axis=1, ddof=1) for k, v in prior_fcst.items()}
        prior_scores = _evaluate_posterior(
            x_prior, sim_prior, x_true, truth_fcst, prior_field_std, prior_fcst_std, cfg
        )
        print(
            f"  Prior sim ({ENSEMBLE_SIZE} realisations): {t_sim_prior:.2f}s | "
            f"Prior field CRPS={prior_scores['field']['crps']:.4f}",
            flush=True,
        )

        pert_seed = int(np.random.default_rng([seed, 99]).integers(0, 2**31 - 1))
        sig_var = layout.sigmas**2
        pert_rng = np.random.default_rng(pert_seed)
        pert_all = np.empty((len(ALPHA_GEOM), m, ENSEMBLE_SIZE), dtype=np.float64)
        for k, alpha_k in enumerate(ALPHA_GEOM):
            pert_all[k] = np.sqrt(float(alpha_k) * sig_var)[
                :, None
            ] * pert_rng.standard_normal((m, ENSEMBLE_SIZE))
        methods_out: dict[str, Any] = {"prior": {"scores": prior_scores}}

        # --- 1. Rust pure port of `iterative_ensemble_smoother` main ---
        timings_rs: dict[str, float] = {
            "grid_s": 0.0,
            "precision_fit_s": 0.0,
            "h_boost_s": 0.0,
            "cg_solve_s": 0.0,
            "simulator_s": 0.0,
        }
        t0 = time.perf_counter()
        c_ptr, c_idx = enif_rs.build_grid_lower_csr(cfg.nx, cfg.nx, cfg.nz, 2)
        timings_rs["grid_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        c_dat = enif_rs.fit_cholesky_factor_csr(
            np.ascontiguousarray(x_prior.T), c_ptr, c_idx
        )
        c_rs = sp.csr_array((c_dat, c_idx, c_ptr), shape=(p, p))
        if preconditioner == "cholesky":
            timings_rs["precision_fit_s"] = time.perf_counter() - t0
            prec_nnz_rs = int(c_rs.nnz)
            sm_rs = RustEnIFSmoother(
                cholesky_factor=c_rs,
                observations=obs,
                covariance=sig_var,
                alphas=ALPHA_GEOM,
                rtol=1e-5,
                maxiter=500,
            )
        elif preconditioner == "jacobi":
            p_ptr, p_idx, p_dat = enif_rs.sparse_ct_c_csr(p, c_ptr, c_idx, c_dat)
            prec_rs = sp.csr_array((p_dat, p_idx, p_ptr), shape=(p, p))
            timings_rs["precision_fit_s"] = time.perf_counter() - t0
            prec_nnz_rs = int(prec_rs.nnz)
            sm_rs = RustEnIFSmoother(
                parameter_precision=prec_rs,
                observations=obs,
                covariance=sig_var,
                alphas=ALPHA_GEOM,
                rtol=1e-5,
                maxiter=500,
            )
        else:
            raise ValueError(f"Unknown preconditioner {preconditioner!r}")
        x_cur = x_prior.copy()
        y_cur = y_prior
        cg_iters_rs: list[float] = []
        cg_conv_rs = True
        traj_steps: list[tuple[Array, Array, sp.csr_array, Array]] = []
        for step in range(len(ALPHA_GEOM)):
            t0 = time.perf_counter()
            h_step, _ = linear_boost_ic_regression_rs(
                x_cur.T, y_cur.T, learning_rate=0.5
            )
            res_var = np.var(y_cur - (h_step @ x_cur), axis=1, ddof=1)
            timings_rs["h_boost_s"] += time.perf_counter() - t0

            if not run_full_python:
                traj_steps.append((x_cur.copy(), y_cur.copy(), h_step, res_var))

            t0 = time.perf_counter()
            x_cur = sm_rs.step(
                x_cur,
                y_cur,
                h_step,
                residual_variance=res_var,
                perturbations=pert_all[step],
            )
            timings_rs["cg_solve_s"] += time.perf_counter() - t0
            assert sm_rs.last_iterations is not None
            assert sm_rs.last_converged is not None
            cg_iters_rs.append(float(np.mean(sm_rs.last_iterations)))
            cg_conv_rs = cg_conv_rs and bool(np.all(sm_rs.last_converged))

            if step + 1 < len(ALPHA_GEOM):
                t0 = time.perf_counter()
                sim_s = pool.simulate(x_cur, history_only=True)
                y_cur = layout.extract_responses(sim_s)
                timings_rs["simulator_s"] += time.perf_counter() - t0

        x_post_rs = x_cur.copy()
        sim_post_rs = pool.simulate(x_post_rs, history_only=False)
        scores_rs = _evaluate_posterior(
            x_post_rs,
            sim_post_rs,
            x_true,
            truth_fcst,
            prior_field_std,
            prior_fcst_std,
            cfg,
        )
        assim_rs = (
            timings_rs["grid_s"]
            + timings_rs["precision_fit_s"]
            + timings_rs["h_boost_s"]
            + timings_rs["cg_solve_s"]
        )
        timings_rs["total_assim_s"] = assim_rs

        # --- 2. Python `iterative_ensemble_smoother` main baseline ---
        x_post_py: Array | None = None
        if run_full_python:
            timings_py: dict[str, float] = {
                "grid_s": 0.0,
                "precision_fit_s": 0.0,
                "h_boost_s": 0.0,
                "cg_solve_s": 0.0,
                "simulator_s": 0.0,
            }
            t0 = time.perf_counter()
            nbrs_py = build_grid_lower_neighbors_py(cfg.nx, cfg.nx, cfg.nz, hops=2)
            timings_py["grid_s"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            prec_py, _ = fit_precision_cholesky_ies_py(x_prior.T, nbrs_py)
            timings_py["precision_fit_s"] = time.perf_counter() - t0

            sm_py = PythonCGEnIFSmoother(
                parameter_precision=prec_py,
                observations=obs,
                covariance=sig_var,
                alphas=ALPHA_GEOM,
                rtol=1e-5,
                maxiter=500,
            )
            x_cur = x_prior.copy()
            y_cur = y_prior
            cg_iters_py: list[float] = []
            for step in range(len(ALPHA_GEOM)):
                t0 = time.perf_counter()
                h_step = linear_boost_ic_regression(
                    x_cur.T, y_cur.T, learning_rate=0.5, n_jobs=reg_jobs
                )
                res_var = np.var(y_cur - (h_step @ x_cur), axis=1, ddof=1)
                timings_py["h_boost_s"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                x_cur = sm_py.step(
                    x_cur,
                    y_cur,
                    h_step,
                    residual_variance=res_var,
                    perturbations=pert_all[step],
                )
                timings_py["cg_solve_s"] += time.perf_counter() - t0
                cg_iters_py.append(float(np.mean(sm_py.last_iterations)))

                if step + 1 < len(ALPHA_GEOM):
                    t0 = time.perf_counter()
                    sim_s = pool.simulate(x_cur, history_only=True)
                    y_cur = layout.extract_responses(sim_s)
                    timings_py["simulator_s"] += time.perf_counter() - t0

            x_post_py = x_cur.copy()
            sim_post_py = pool.simulate(x_post_py, history_only=False)
            scores_py = _evaluate_posterior(
                x_post_py,
                sim_post_py,
                x_true,
                truth_fcst,
                prior_field_std,
                prior_fcst_std,
                cfg,
            )
            assim_py = (
                timings_py["grid_s"]
                + timings_py["precision_fit_s"]
                + timings_py["h_boost_s"]
                + timings_py["cg_solve_s"]
            )
            timings_py["total_assim_s"] = assim_py
            methods_out["py_enif_main"] = {
                "subsampled": False,
                "timings": timings_py,
                "mean_cg_iters": float(np.mean(cg_iters_py)),
                "prec_nnz": int(prec_py.nnz),
                "scores": scores_py,
            }
            print(
                f"  py_enif_main   | assim={assim_py:6.2f}s "
                f"(grid={timings_py['grid_s']:.3f}, "
                f"C={timings_py['precision_fit_s']:.2f}, "
                f"H={timings_py['h_boost_s']:.2f}, "
                f"CG={timings_py['cg_solve_s']:.2f} [{np.mean(cg_iters_py):.1f} it]) | "
                f"sim={timings_py['simulator_s']:.2f}s | "
                f"fld CRPS={scores_py['field']['crps']:.4f} "
                f"WCT={scores_py['wcut_fcst']['crps']:.4f}",
                flush=True,
            )
        else:
            t0 = time.perf_counter()
            nbrs_py = build_grid_lower_neighbors_py(cfg.nx, cfg.nx, cfg.nz, hops=2)
            t_grid_py = time.perf_counter() - t0
            t0 = time.perf_counter()
            prec_py, _ = fit_precision_cholesky_ies_py(x_prior.T, nbrs_py)
            t_fit_py = time.perf_counter() - t0

            sm_py_sub = PythonCGEnIFSmoother(
                parameter_precision=prec_py,
                observations=obs,
                covariance=sig_var,
                alphas=ALPHA_GEOM,
                rtol=1e-5,
                maxiter=500,
            )
            m_sub = min(m, 200)
            obs_sub_idx = np.linspace(0, m - 1, m_sub, dtype=np.int64)
            n_rhs_sub = 10
            t_h_est_4steps = 0.0
            t_cg_est_4steps = 0.0
            cg_iters_sub: list[float] = []
            for step, (x_st, y_st, h_st, rv_st) in enumerate(traj_steps):
                t0 = time.perf_counter()
                _ = linear_boost_ic_regression(
                    x_st.T, y_st[obs_sub_idx].T, learning_rate=0.5, n_jobs=reg_jobs
                )
                t_h_est_4steps += (time.perf_counter() - t0) * (m / m_sub)

                t0 = time.perf_counter()
                _ = sm_py_sub.step(
                    x_st[:, :n_rhs_sub],
                    y_st[:, :n_rhs_sub],
                    h_st,
                    residual_variance=rv_st,
                    perturbations=pert_all[step, :, :n_rhs_sub],
                )
                t_cg_est_4steps += (time.perf_counter() - t0) * (
                    ENSEMBLE_SIZE / n_rhs_sub
                )
                cg_iters_sub.append(float(np.mean(sm_py_sub.last_iterations)))

            assim_est = t_grid_py + t_fit_py + t_h_est_4steps + t_cg_est_4steps
            methods_out["py_enif_main"] = {
                "subsampled": True,
                "timings": {
                    "grid_s": t_grid_py,
                    "precision_fit_s": t_fit_py,
                    "h_boost_s": t_h_est_4steps,
                    "cg_solve_s": t_cg_est_4steps,
                    "total_assim_s": assim_est,
                },
                "mean_cg_iters": float(np.mean(cg_iters_sub)),
                "prec_nnz": int(prec_py.nnz),
            }
            print(
                f"  py_enif_main*  | assim~{assim_est:6.1f}s "
                f"(grid={t_grid_py:.3f}, C={t_fit_py:.2f}, "
                f"H~{t_h_est_4steps:.1f}, CG~{t_cg_est_4steps:.1f} "
                f"[{np.mean(cg_iters_sub):.1f} it])",
                flush=True,
            )

        parity_max_abs = (
            float(np.max(np.abs(x_post_rs - x_post_py)))
            if x_post_py is not None
            else None
        )
        parity_rel_fro = (
            float(
                np.linalg.norm(x_post_rs - x_post_py)
                / max(np.linalg.norm(x_post_py), 1e-12)
            )
            if x_post_py is not None
            else None
        )

        methods_out["rs_enif_main"] = {
            "preconditioner": preconditioner,
            "timings": timings_rs,
            "mean_cg_iters": float(np.mean(cg_iters_rs)),
            "cg_all_conv": cg_conv_rs,
            "c_nnz": int(c_rs.nnz),
            "prec_nnz": prec_nnz_rs,
            "scores": scores_rs,
            "parity_max_abs_x": parity_max_abs,
            "parity_rel_fro_x": parity_rel_fro,
        }
        print(
            f"  rs_enif_main   | assim={assim_rs:6.2f}s "
            f"(grid={timings_rs['grid_s']:.4f}, "
            f"C={timings_rs['precision_fit_s']:.3f}, H={timings_rs['h_boost_s']:.2f}, "
            f"CG={timings_rs['cg_solve_s']:.3f} [{np.mean(cg_iters_rs):.1f} it]) | "
            f"sim={timings_rs['simulator_s']:.2f}s | "
            f"fld CRPS={scores_rs['field']['crps']:.4f} "
            f"WCT={scores_rs['wcut_fcst']['crps']:.4f}",
            flush=True,
        )
        if parity_rel_fro is not None:
            print(
                f"  --> Exact parity ||X_rs - X_py||_F / ||X_py||_F = "
                f"{parity_rel_fro:.3e} (max abs = {parity_max_abs:.3e})",
                flush=True,
            )

    py_tot = methods_out["py_enif_main"]["timings"]["total_assim_s"]
    sp_main = py_tot / methods_out["rs_enif_main"]["timings"]["total_assim_s"]
    print(f"  --> Speedup vs Python main EnIF: {sp_main:.1f}x", flush=True)

    return {
        "name": name,
        "nx": cfg.nx,
        "nz": cfg.nz,
        "p": p,
        "m": m,
        "n_ens": ENSEMBLE_SIZE,
        "prior_sim_s": t_sim_prior,
        "speedup": sp_main,
        "methods": methods_out,
    }


def _run_tier1_holp_omp_only(
    name: str,
    cfg: FiveSpotConfig,
    *,
    workers: int,
    seed: int = 51_000_000,
) -> dict[str, Any]:
    """Run only ``rs_enif_holp_omp`` on a cached Tier 1 case with identical seeds."""
    layout = build_layout(cfg, build_dense_operators=False)
    p = cfg.num_cells
    m = layout.num_observations
    print(
        f"\n=== Tier 1 HOLP+OMP '{name}': {cfg.nx}x{cfg.nx}x{cfg.nz} "
        f"(p={p:,}), m={m:,}, N={ENSEMBLE_SIZE} ===",
        flush=True,
    )

    x_true = sample_prior_ensemble(layout, 1, np.random.default_rng([seed, 0]))[:, 0]
    x_prior = sample_prior_ensemble(
        layout, ENSEMBLE_SIZE, np.random.default_rng([seed, 1])
    )
    err = sample_observation_noise(
        layout, "independent", np.random.default_rng([seed, 2])
    )

    with FiveSpotPool(cfg, workers=workers) as pool:
        sim_true = pool.simulate(x_true[:, None], history_only=False)
        sim_true_1 = {
            k: (v[..., 0] if v.ndim > 1 and k != "times_days" else v)
            for k, v in sim_true.items()
        }
        y_true = layout.extract_responses(sim_true_1)
        truth_fcst = _forecast_slices(sim_true_1, cfg)

        sim_prior = pool.simulate(x_prior, history_only=False)
        y_prior = layout.extract_responses(sim_prior)
        obs = y_true + err

        prior_field_std = x_prior.std(axis=1, ddof=1)
        prior_fcst = _forecast_slices(sim_prior, cfg)
        prior_fcst_std = {k: v.std(axis=1, ddof=1) for k, v in prior_fcst.items()}

        pert_seed = int(np.random.default_rng([seed, 99]).integers(0, 2**31 - 1))
        sig_var = layout.sigmas**2
        pert_rng = np.random.default_rng(pert_seed)
        pert_all = np.empty((len(ALPHA_GEOM), m, ENSEMBLE_SIZE), dtype=np.float64)
        for k, alpha_k in enumerate(ALPHA_GEOM):
            pert_all[k] = np.sqrt(float(alpha_k) * sig_var)[
                :, None
            ] * pert_rng.standard_normal((m, ENSEMBLE_SIZE))

        timings: dict[str, float] = {
            "grid_s": 0.0,
            "precision_fit_s": 0.0,
            "h_boost_s": 0.0,
            "cg_solve_s": 0.0,
            "simulator_s": 0.0,
        }
        t0 = time.perf_counter()
        c_ptr, c_idx = enif_rs.build_grid_lower_csr(cfg.nx, cfg.nx, cfg.nz, 2)
        timings["grid_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        c_dat = enif_rs.fit_cholesky_factor_csr(
            np.ascontiguousarray(x_prior.T), c_ptr, c_idx
        )
        c_rs = sp.csr_array((c_dat, c_idx, c_ptr), shape=(p, p))
        timings["precision_fit_s"] = time.perf_counter() - t0

        sm = RustEnIFSmoother(
            cholesky_factor=c_rs,
            observations=obs,
            covariance=sig_var,
            alphas=ALPHA_GEOM,
            rtol=1e-5,
            maxiter=500,
        )
        x_cur = x_prior.copy()
        y_cur = y_prior
        cg_iters: list[float] = []
        h_nnz_steps: list[int] = []
        pass2_steps: list[int] = []
        cg_conv = True

        for step in range(len(ALPHA_GEOM)):
            t0 = time.perf_counter()
            h_step, p2 = holp_omp_regression_grid_rs(
                x_cur.T, y_cur.T, cfg.nx, cfg.nx, cfg.nz
            )
            res_var = np.var(y_cur - (h_step @ x_cur), axis=1, ddof=1)
            timings["h_boost_s"] += time.perf_counter() - t0
            h_nnz_steps.append(int(h_step.nnz))
            pass2_steps.append(int(p2))

            t0 = time.perf_counter()
            x_cur = sm.step(
                x_cur,
                y_cur,
                h_step,
                residual_variance=res_var,
                perturbations=pert_all[step],
            )
            timings["cg_solve_s"] += time.perf_counter() - t0
            assert sm.last_iterations is not None
            assert sm.last_converged is not None
            cg_iters.append(float(np.mean(sm.last_iterations)))
            cg_conv = cg_conv and bool(np.all(sm.last_converged))

            if step + 1 < len(ALPHA_GEOM):
                t0 = time.perf_counter()
                sim_s = pool.simulate(x_cur, history_only=True)
                y_cur = layout.extract_responses(sim_s)
                timings["simulator_s"] += time.perf_counter() - t0

        sim_post = pool.simulate(x_cur, history_only=False)
        scores = _evaluate_posterior(
            x_cur, sim_post, x_true, truth_fcst, prior_field_std, prior_fcst_std, cfg
        )
        timings["total_assim_s"] = (
            timings["grid_s"]
            + timings["precision_fit_s"]
            + timings["h_boost_s"]
            + timings["cg_solve_s"]
        )
        print(
            f"  rs_enif_holp_omp| assim={timings['total_assim_s']:6.3f}s "
            f"(grid={timings['grid_s']:.4f}, "
            f"C={timings['precision_fit_s']:.4f}, H={timings['h_boost_s']:.3f}, "
            f"CG={timings['cg_solve_s']:.3f} [{np.mean(cg_iters):.1f} it]) | "
            f"nnz/m={np.mean(h_nnz_steps) / m:.2f} | "
            f"fld CRPS={scores['field']['crps']:.4f} "
            f"WCT={scores['wcut_fcst']['crps']:.4f} "
            f"ORAT={scores['orat_fcst']['crps']:.4f} "
            f"BHP={scores['bhp_fcst']['crps']:.4f}",
            flush=True,
        )
        return {
            "preconditioner": "cholesky",
            "stage3_method": "c2f_holp_ridge_omp",
            "timings": timings,
            "mean_cg_iters": float(np.mean(cg_iters)),
            "cg_all_conv": cg_conv,
            "c_nnz": int(c_rs.nnz),
            "prec_nnz": int(c_rs.nnz),
            "h_nnz_per_step": h_nnz_steps,
            "h_nnz": int(sum(h_nnz_steps)),
            "pass2_per_step": pass2_steps,
            "scores": scores,
        }


def run_tier1(
    *,
    workers: int,
    reg_jobs: int,
    preconditioner: str = "cholesky",
    checkpoint_path: Path | None = None,
    results_container: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run all Tier 1 closed-loop 3D JutulDarcy five-spot validation cases."""
    cases: list[tuple[str, FiveSpotConfig, bool]] = [
        (
            "3d_17x4",
            FiveSpotConfig(
                nx=17,
                nz=4,
                thickness=24.0,
                aniso_vertical=6.0,
                direct_cellwise_seismic=True,
                seismic_3d=True,
                sigma_seismic=0.10,
            ),
            True,
        ),
        (
            "3d_25x8",
            FiveSpotConfig(
                nx=25,
                nz=8,
                thickness=24.0,
                aniso_vertical=6.0,
                direct_cellwise_seismic=True,
                seismic_3d=True,
                sigma_seismic=0.10,
            ),
            True,
        ),
        (
            "3d_33x16",
            FiveSpotConfig(
                nx=33,
                nz=16,
                thickness=24.0,
                aniso_vertical=6.0,
                direct_cellwise_seismic=True,
                seismic_3d=True,
                sigma_seismic=0.10,
            ),
            False,
        ),
    ]
    existing_by_name: dict[str, dict[str, Any]] = {}
    if results_container is not None and isinstance(
        results_container.get("tier1"), list
    ):
        for item in results_container["tier1"]:
            existing_by_name[item["name"]] = item

    out: list[dict[str, Any]] = []
    for name, cfg, run_py in cases:
        if name in existing_by_name:
            res = dict(existing_by_name[name])
            if "rs_enif_holp_omp" not in res["methods"]:
                res["methods"] = dict(res["methods"])
                res["methods"]["rs_enif_holp_omp"] = _run_tier1_holp_omp_only(
                    name, cfg, workers=workers
                )
            else:
                print(f"  [cached] Tier 1 case '{name}'", flush=True)
            out.append(res)
            if checkpoint_path is not None and results_container is not None:
                results_container["tier1"] = out
                checkpoint_path.write_text(
                    json.dumps(results_container, indent=2) + "\n", encoding="utf-8"
                )
            continue
        res = _run_tier1_case(
            name,
            cfg,
            workers=workers,
            reg_jobs=reg_jobs,
            run_full_python=run_py,
            preconditioner=preconditioner,
        )
        res["methods"]["rs_enif_holp_omp"] = _run_tier1_holp_omp_only(
            name, cfg, workers=workers
        )
        out.append(res)
        if checkpoint_path is not None and results_container is not None:
            results_container["tier1"] = out
            checkpoint_path.write_text(
                json.dumps(results_container, indent=2) + "\n", encoding="utf-8"
            )
    return out


def main() -> None:
    """Run the Tier 1 closed-loop Python versus Rust EnIF-MDA validation suite."""
    parser = argparse.ArgumentParser(
        description="Closed-loop Python vs Rust EnIF benchmark"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reg-jobs", type=int, default=8)
    parser.add_argument(
        "--preconditioner",
        choices=("cholesky", "jacobi"),
        default="cholesky",
        help="Rust CG preconditioner: prior-Cholesky (default) or explicit Jacobi",
    )
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--fresh", action="store_true", help="Ignore existing checkpoint JSON"
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "enif_rust_benchmark.json"
    results: dict[str, Any] = {}
    if out_json.exists() and not args.fresh:
        results = json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    results["tier1"] = run_tier1(
        workers=args.workers,
        reg_jobs=args.reg_jobs,
        preconditioner=args.preconditioner,
        checkpoint_path=out_json,
        results_container=results,
    )
    results["total_wall_s"] = time.perf_counter() - t0
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved Tier 1 benchmark results to {out_json} "
        f"in {results['total_wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
