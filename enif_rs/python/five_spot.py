"""Nonlinear 2D and 3D five-spot waterflood benchmark with production and 4D seismic.

Wraps a JutulDarcy two-phase weakly compressible oil-water model on a Cartesian
grid with one central water injector and four inset corner producers, coupled
with 4D seismic saturation/pressure proxy observations. Supports both exact
dense operators (for small grids and localized ES-MDA) and scalable O(p log p)
FFT circulant-embedding samplers and sparse observation operators for large
2D and 3D EnIF benchmarks.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import scipy.fft as sp_fft
import scipy.sparse as sp

Array = npt.NDArray[np.float64]

JULIA_PROJECT = Path(__file__).resolve().parents[1] / "benchmarks" / "julia_env"
BACKEND_PATH = Path(__file__).with_name("five_spot_backend.jl")

THREAD_LIMITS = {
    "PYTHON_JULIACALL_THREADS": "1",
    "JULIA_NUM_THREADS": "1",
    "PYTHON_JULIACALL_HANDLE_SIGNALS": "yes",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

_WORKER_SIM: Any = None


@dataclass(frozen=True)
class FiveSpotConfig:
    """Physical and observational configuration for the 2D/3D five-spot benchmark.

    Attributes
    ----------
    nx
        Number of grid cells along each horizontal axis.
    nz
        Number of vertical grid layers (default ``1`` for 2D).
    domain_length
        Horizontal domain side length in meters.
    thickness
        Total reservoir thickness in meters.
    porosity
        Uniform porosity fraction.
    n_history_steps
        Number of assimilated reporting steps.
    n_forecast_steps
        Number of withheld forecast reporting steps.
    step_days
        Reporting interval in days.
    total_pvi
        Total pore volumes injected over the full simulation.
    perm_ref_md
        Reference median permeability in millidarcies.
    aniso_angle
        Horizontal prior correlation rotation angle in radians.
    aniso_major
        Prior major horizontal correlation length in meters.
    aniso_minor
        Prior minor horizontal correlation length in meters.
    aniso_vertical
        Prior vertical correlation length in meters (used when ``nz > 1``).
    prior_std
        Marginal prior standard deviation of log permeability.
    obs_grid_side
        Number of 2D seismic pixels along each horizontal axis when
        ``direct_cellwise_seismic`` is False.
    seismic_psf_width
        Gaussian seismic horizontal point-spread width in meters.
    seismic_pressure_weight
        Weight on pressure change per 100 bar in the 4D impedance proxy.
    direct_cellwise_seismic
        If True, observe direct cellwise (or vertically averaged for 2D maps)
        4D water-saturation change at every horizontal grid column.
    seismic_3d
        If True and ``nz > 1``, observe 3D cellwise seismic voxels rather than
        2D vertically averaged seismic maps.
    monitor_steps
        Optional tuple of one-based history reporting steps at which 4D seismic
        surveys are acquired. Defaults to ``(n_history_steps,)``.
    include_pressure_seismic
        If True, also assimilate 4D pressure-change maps as separate blocks.
    wcut_start_step
        One-based history step where water-cut assimilation begins.
    sigma_wcut
        Prescribed water-cut observation-error standard deviation.
    sigma_orat
        Prescribed producer oil-rate error standard deviation in m3 per day.
    sigma_bhp
        Prescribed injector bottom-hole pressure error standard deviation in bar.
    sigma_seismic
        Prescribed 4D seismic attribute error standard deviation.
    sigma_seismic_pressure
        Prescribed 4D pressure-change seismic standard deviation in bar.
    """

    nx: int = 33
    nz: int = 1
    domain_length: float = 1000.0
    thickness: float = 10.0
    porosity: float = 0.20
    n_history_steps: int = 10
    n_forecast_steps: int = 14
    step_days: float = 60.0
    total_pvi: float = 0.80
    perm_ref_md: float = 200.0
    aniso_angle: float = float(np.pi / 6.0)
    aniso_major: float = 450.0
    aniso_minor: float = 150.0
    aniso_vertical: float = 4.0
    prior_std: float = 1.0
    obs_grid_side: int = 20
    seismic_psf_width: float = 55.0
    seismic_pressure_weight: float = 0.05
    direct_cellwise_seismic: bool = False
    seismic_3d: bool = False
    monitor_steps: tuple[int, ...] | None = None
    include_pressure_seismic: bool = False
    wcut_start_step: int = 5
    sigma_wcut: float = 0.05
    sigma_orat: float = 25.0
    sigma_bhp: float = 10.0
    sigma_seismic: float = 0.035
    sigma_seismic_pressure: float = 3.0

    @property
    def well_inset(self) -> int:
        """One-based inset index matching ``five_spot_backend.jl`` (5 at ``nx=33``)."""
        return max(2, min(max(2, self.nx // 3), int(round(0.15 * self.nx))))

    @property
    def active_monitor_steps(self) -> tuple[int, ...]:
        """Tuple of one-based monitor survey reporting steps."""
        if self.monitor_steps is None:
            return (self.n_history_steps,)
        return tuple(int(s) for s in self.monitor_steps)

    @property
    def num_cells(self) -> int:
        """Total number of reservoir grid cells."""
        return self.nx * self.nx * self.nz

    @property
    def seismic_map_side(self) -> int:
        """Horizontal side length of each 4D seismic map."""
        return self.nx if self.direct_cellwise_seismic else self.obs_grid_side


@dataclass(frozen=True)
class FiveSpotLayout:
    """Geometry, prior operators, and observation metadata for one benchmark.

    Attributes
    ----------
    config
        Benchmark configuration.
    psf_matrix
        Dense ndarray or sparse CSR operator mapping reservoir cells to one
        seismic survey of shape ``(m_per_survey, p)``, or None for identity
        cellwise seismic.
    prior_chol
        Lower Cholesky factor of the prior log-permeability covariance when
        dense operators are built, otherwise None (use ``sample_prior_ensemble``).
    block_ids
        Independent observation-error block identifiers of shape ``(m,)``.
    coordinates
        Mixed 1D/2D coordinate matrix of shape ``(m, 2)`` for error covariance
        construction, using ``nan`` in column 1 for 1D production time-series
        blocks.
    sigmas
        Prescribed marginal observation-error standard deviations of shape ``(m,)``.
    """

    config: FiveSpotConfig
    psf_matrix: Array | sp.csr_array | None
    prior_chol: Array | None
    block_ids: npt.NDArray[np.str_]
    coordinates: Array
    sigmas: Array

    @property
    def num_observations(self) -> int:
        """Total number of assimilated observations."""
        return len(self.sigmas)

    def extract_responses(self, sim_output: dict[str, Any]) -> Array:
        """Extract the assimilated observation matrix of shape ``(m, N)``.

        Parameters
        ----------
        sim_output
            Dictionary returned by ``FiveSpotPool.simulate`` or
            ``JutulFiveSpotModel.simulate_ensemble`` containing ``oil_rate``,
            ``water_cut``, ``inj_bhp_bar``, ``delta_sw``, and ``delta_p_bar``.

        Returns
        -------
        ndarray
            Simulated response array of shape ``(m, N)`` for an ensemble or
            ``(m,)`` for a single realisation.
        """
        cfg = self.config
        orat = np.asarray(sim_output["oil_rate"], dtype=np.float64)
        wcut = np.asarray(sim_output["water_cut"], dtype=np.float64)
        bhp = np.asarray(sim_output["inj_bhp_bar"], dtype=np.float64)
        dsw = np.asarray(sim_output["delta_sw"], dtype=np.float64)
        dp = np.asarray(sim_output["delta_p_bar"], dtype=np.float64)

        single = orat.ndim == 2
        if single:
            orat = orat[:, :, None]
            wcut = wcut[:, :, None]
            bhp = bhp[:, None]
            dsw = dsw[:, :, None]
            dp = dp[:, :, None]

        nh = cfg.n_history_steps
        w_start = cfg.wcut_start_step - 1
        blocks: list[Array] = [orat[:nh, w_idx, :] for w_idx in range(4)]
        blocks.extend(wcut[w_start:nh, w_idx, :] for w_idx in range(4))
        blocks.append(bhp[:nh, :])

        n_mon = len(cfg.active_monitor_steps)
        for m_idx in range(n_mon):
            if cfg.direct_cellwise_seismic:
                raw_sw = dsw[:, m_idx, :]
                if cfg.nz > 1 and not cfg.seismic_3d:
                    # Vertically average saturation change across layers onto 2D map.
                    n_ens = raw_sw.shape[1]
                    seis = raw_sw.reshape(cfg.nz, cfg.nx * cfg.nx, n_ens).mean(axis=0)
                else:
                    seis = raw_sw
                blocks.append(seis)
            else:
                imp_proxy = dsw[:, m_idx, :] - cfg.seismic_pressure_weight * (
                    dp[:, m_idx, :] / 100.0
                )
                assert self.psf_matrix is not None
                blocks.append(np.asarray(self.psf_matrix @ imp_proxy, dtype=np.float64))

            if cfg.include_pressure_seismic:
                raw_p = dp[:, m_idx, :]
                if cfg.direct_cellwise_seismic:
                    if cfg.nz > 1 and not cfg.seismic_3d:
                        n_ens = raw_p.shape[1]
                        p_map = raw_p.reshape(cfg.nz, cfg.nx * cfg.nx, n_ens).mean(
                            axis=0
                        )
                    else:
                        p_map = raw_p
                else:
                    assert self.psf_matrix is not None
                    p_map = np.asarray(self.psf_matrix @ raw_p, dtype=np.float64)
                blocks.append(p_map)

        stacked = np.vstack(blocks)
        return stacked[:, 0] if single else stacked


def _circulant_lags(n_pad: int, spacing: float) -> Array:
    """Return signed circular coordinate lags of length ``n_pad``."""
    idx = np.arange(n_pad, dtype=np.float64)
    return np.where(idx <= n_pad // 2, idx, idx - n_pad) * spacing


def sample_circulant_gaussian_2d(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    n_samples: int,
    rng: np.random.Generator,
    *,
    std: float = 1.0,
    major: float = 450.0,
    minor: float = 150.0,
    angle: float = 0.0,
    power: float = 1.0,
    scale_factor: float = 1.0,
    batch_size: int = 16,
) -> Array:
    """Sample stationary 2D Gaussian fields via exact FFT circulant embedding.

    Generates realisations with covariance
    ``std^2 * exp(-scale_factor * r^power)``, where ``r`` is the rotated
    anisotropic distance. Output is flattened in x-fastest order with shape
    ``(ny * nx, n_samples)``.

    Parameters
    ----------
    nx, ny
        Number of grid cells along x and y.
    dx, dy
        Grid spacings in meters.
    n_samples
        Number of independent realisations to generate.
    rng
        NumPy random generator.
    std
        Marginal standard deviation.
    major, minor
        Anisotropic correlation scales in meters.
    angle
        Rotation angle in radians.
    power
        Exponent on the distance (``1.0`` for exponential, ``1.9`` for Oliver seismic).
    scale_factor
        Multiplier inside the exponential (``1.0`` for exponential, ``3.0`` for
        practical-range powered exponential).
    batch_size
        Number of realisations transformed per FFT batch to bound peak memory.

    Returns
    -------
    ndarray
        Realisations of shape ``(ny * nx, n_samples)``.
    """
    max_len = max(major, minor)
    pad_x = int(
        sp_fft.next_fast_len(
            min(4 * nx, max(2 * nx, int(np.ceil(nx + 2.0 * max_len / dx))))
        )
    )
    pad_y = int(
        sp_fft.next_fast_len(
            min(4 * ny, max(2 * ny, int(np.ceil(ny + 2.0 * max_len / dy))))
        )
    )

    lx = _circulant_lags(pad_x, dx)
    ly = _circulant_lags(pad_y, dy)
    gx, gy = np.meshgrid(lx, ly, indexing="xy")  # shape (pad_y, pad_x)
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    u = ca * gx + sa * gy
    v = -sa * gx + ca * gy
    r = np.sqrt((u / major) ** 2 + (v / minor) ** 2)
    c0 = (std**2) * np.exp(-scale_factor * (r**power))

    eig = sp_fft.rfftn(c0, workers=-1).real
    sqrt_eig = np.sqrt(np.maximum(eig, 0.0))

    p = ny * nx
    out = np.empty((p, n_samples), dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        bs = end - start
        w = rng.standard_normal((bs, pad_y, pad_x))
        field = sp_fft.irfftn(
            sp_fft.rfftn(w, axes=(1, 2), workers=-1) * sqrt_eig[None, :, :],
            s=(pad_y, pad_x),
            axes=(1, 2),
            workers=-1,
        )
        # Reshape (bs, ny, nx) -> (ny*nx, bs) with x varying fastest
        out[:, start:end] = field[:, :ny, :nx].reshape(bs, p).T
    return out


def sample_circulant_gaussian_3d(
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    n_samples: int,
    rng: np.random.Generator,
    *,
    std: float = 1.0,
    major: float = 450.0,
    minor: float = 150.0,
    vertical: float = 4.0,
    angle: float = 0.0,
    batch_size: int = 4,
) -> Array:
    """Sample stationary 3D anisotropic exponential Gaussian fields via FFT embedding.

    Output is flattened in x-fastest, y-second, z-slowest order (matching
    JutulDarcy ``CartesianMesh((nx, ny, nz), ...)``) with shape
    ``(nx*ny*nz, n_samples)``.
    """
    if nz == 1:
        return sample_circulant_gaussian_2d(
            nx,
            ny,
            dx,
            dy,
            n_samples,
            rng,
            std=std,
            major=major,
            minor=minor,
            angle=angle,
            batch_size=max(batch_size, 8),
        )

    max_h = max(major, minor)
    pad_x = int(
        sp_fft.next_fast_len(
            min(3 * nx, max(2 * nx, int(np.ceil(nx + 1.5 * max_h / dx))))
        )
    )
    pad_y = int(
        sp_fft.next_fast_len(
            min(3 * ny, max(2 * ny, int(np.ceil(ny + 1.5 * max_h / dy))))
        )
    )
    pad_z = int(
        sp_fft.next_fast_len(
            min(3 * nz, max(2 * nz, int(np.ceil(nz + 1.5 * vertical / dz))))
        )
    )

    lx = _circulant_lags(pad_x, dx)
    ly = _circulant_lags(pad_y, dy)
    lz = _circulant_lags(pad_z, dz)
    ca, sa = float(np.cos(angle)), float(np.sin(angle))

    # Build c0 slice-by-slice along z to limit peak memory on million-cell 3D grids.
    gx, gy = np.meshgrid(lx, ly, indexing="xy")  # (pad_y, pad_x)
    u = ca * gx + sa * gy
    v = -sa * gx + ca * gy
    r_h_sq = (u / major) ** 2 + (v / minor) ** 2

    c0 = np.empty((pad_z, pad_y, pad_x), dtype=np.float64)
    inv_v2 = 1.0 / (vertical**2)
    for kz in range(pad_z):
        rz2 = (lz[kz] ** 2) * inv_v2
        c0[kz] = (std**2) * np.exp(-np.sqrt(r_h_sq + rz2))

    eig = sp_fft.rfftn(c0, workers=-1).real
    del c0
    sqrt_eig = np.sqrt(np.maximum(eig, 0.0))
    del eig

    p = nx * ny * nz
    out = np.empty((p, n_samples), dtype=np.float64)
    # Use small batches so 3D FFT workspace stays well below ~1 GB even at p = 2e6.
    eff_batch = max(
        1, min(batch_size, int(max(1, 2_000_000 // (pad_x * pad_y * pad_z))))
    )
    for start in range(0, n_samples, eff_batch):
        end = min(start + eff_batch, n_samples)
        bs = end - start
        w = rng.standard_normal((bs, pad_z, pad_y, pad_x))
        field = sp_fft.irfftn(
            sp_fft.rfftn(w, axes=(1, 2, 3), workers=-1) * sqrt_eig[None, :, :, :],
            s=(pad_z, pad_y, pad_x),
            axes=(1, 2, 3),
            workers=-1,
        )
        out[:, start:end] = field[:, :nz, :ny, :nx].reshape(bs, p).T
    return out


def _build_sparse_gaussian_psf(
    seismic_xy: Array,
    cfg: FiveSpotConfig,
    cutoff_sigmas: float = 3.5,
) -> sp.csr_array:
    """Build a compact sparse CSR Gaussian PSF mapping 2D/3D cells to 2D pixels."""
    dx = cfg.domain_length / cfg.nx
    rad = cutoff_sigmas * cfg.seismic_psf_width
    half_cells = max(1, int(np.ceil(rad / dx)))
    axis_1d = (np.arange(cfg.nx, dtype=np.float64) + 0.5) * dx
    inv_2s2 = 0.5 / (cfg.seismic_psf_width**2)
    n_xy = cfg.nx * cfg.nx

    rows: list[npt.NDArray[np.int32]] = []
    cols: list[npt.NDArray[np.int32]] = []
    vals: list[npt.NDArray[np.float64]] = []

    for s_idx, (sx, sy) in enumerate(seismic_xy):
        cx = int(np.clip(np.floor(sx / dx), 0, cfg.nx - 1))
        cy = int(np.clip(np.floor(sy / dx), 0, cfg.nx - 1))
        ix0, ix1 = max(0, cx - half_cells), min(cfg.nx, cx + half_cells + 1)
        iy0, iy1 = max(0, cy - half_cells), min(cfg.nx, cy + half_cells + 1)
        xs = axis_1d[ix0:ix1]
        ys = axis_1d[iy0:iy1]
        d2 = (xs[None, :] - sx) ** 2 + (ys[:, None] - sy) ** 2
        w2d = np.exp(-inv_2s2 * d2)
        mask = d2 <= rad * rad
        if not np.any(mask):
            mask[cy - iy0, cx - ix0] = True
        iy_loc, ix_loc = np.nonzero(mask)
        w_loc = w2d[iy_loc, ix_loc]
        w_loc = w_loc / (np.sum(w_loc) * cfg.nz)
        col_2d = (iy0 + iy_loc) * cfg.nx + (ix0 + ix_loc)
        if cfg.nz == 1:
            rows.append(np.full(len(col_2d), s_idx, dtype=np.int32))
            cols.append(col_2d.astype(np.int32))
            vals.append(w_loc)
        else:
            all_cols = np.concatenate([col_2d + iz * n_xy for iz in range(cfg.nz)])
            all_vals = np.tile(w_loc, cfg.nz)
            rows.append(np.full(len(all_cols), s_idx, dtype=np.int32))
            cols.append(all_cols.astype(np.int32))
            vals.append(all_vals)

    return sp.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(seismic_xy), cfg.num_cells),
        dtype=np.float64,
    )


def build_layout(
    config: FiveSpotConfig | None = None,
    *,
    build_dense_operators: bool | None = None,
) -> FiveSpotLayout:
    """Construct coordinates, prior operators, seismic PSF, and metadata.

    Parameters
    ----------
    config
        Benchmark configuration. Uses defaults when omitted.
    build_dense_operators
        Whether to build dense ``prior_chol`` and dense ``psf_matrix``.
        Defaults to True when ``num_cells <= 4096`` and ``nz == 1`` and False
        for larger 2D/3D grids where dense ``O(p^2)`` operators are infeasible.

    Returns
    -------
    FiveSpotLayout
        Complete static layout for simulation and assimilation.
    """
    cfg = FiveSpotConfig() if config is None else config
    if build_dense_operators is None:
        build_dense_operators = cfg.num_cells <= 4096 and cfg.nz == 1

    dx = cfg.domain_length / cfg.nx
    dz = cfg.thickness / cfg.nz
    axis_1d = (np.arange(cfg.nx, dtype=np.float64) + 0.5) * dx
    z_1d = (np.arange(cfg.nz, dtype=np.float64) + 0.5) * dz

    gx, gy = np.meshgrid(axis_1d, axis_1d, indexing="xy")
    xy_2d = np.column_stack([gx.ravel(), gy.ravel()])
    if cfg.nz == 1:
        cell_xy = xy_2d
        cell_xyz = np.column_stack(
            [xy_2d, np.full(len(xy_2d), z_1d[0], dtype=np.float64)]
        )
    else:
        cell_xy = np.tile(xy_2d, (cfg.nz, 1))
        cell_z = np.repeat(z_1d, cfg.nx * cfg.nx)
        cell_xyz = np.column_stack([cell_xy, cell_z])

    prior_chol: Array | None = None
    if build_dense_operators:
        ddx = cell_xy[:, 0:1] - cell_xy[None, :, 0]
        ddy = cell_xy[:, 1:2] - cell_xy[None, :, 1]
        ca, sa = float(np.cos(cfg.aniso_angle)), float(np.sin(cfg.aniso_angle))
        u_rot = ca * ddx + sa * ddy
        v_rot = -sa * ddx + ca * ddy
        aniso_d_sq = (u_rot / cfg.aniso_major) ** 2 + (v_rot / cfg.aniso_minor) ** 2
        if cfg.nz > 1:
            ddz = cell_xyz[:, 2:3] - cell_xyz[None, :, 2]
            aniso_d_sq = aniso_d_sq + (ddz / cfg.aniso_vertical) ** 2
        prior_cov = (cfg.prior_std**2) * np.exp(-np.sqrt(aniso_d_sq))
        prior_cov = 0.5 * (prior_cov + prior_cov.T) + 1e-10 * np.eye(cfg.num_cells)
        prior_chol = np.linalg.cholesky(prior_cov)

    # Seismic observation geometry and operator
    psf_matrix: Array | sp.csr_array | None
    if cfg.direct_cellwise_seismic:
        seismic_xy = cell_xy.copy() if (cfg.seismic_3d and cfg.nz > 1) else xy_2d.copy()
        psf_matrix = None
    else:
        margin = 0.05 * cfg.domain_length
        s_1d = np.linspace(margin, cfg.domain_length - margin, cfg.obs_grid_side)
        ox, oy = np.meshgrid(s_1d, s_1d, indexing="xy")
        seismic_xy = np.column_stack([ox.ravel(), oy.ravel()])
        if build_dense_operators and cfg.nz == 1:
            dist_sc = np.sqrt(
                (seismic_xy[:, 0:1] - cell_xy[None, :, 0]) ** 2
                + (seismic_xy[:, 1:2] - cell_xy[None, :, 1]) ** 2
            )
            raw_psf = np.exp(-0.5 * (dist_sc / cfg.seismic_psf_width) ** 2)
            psf_matrix = raw_psf / np.sum(raw_psf, axis=1, keepdims=True)
        else:
            psf_matrix = _build_sparse_gaussian_psf(seismic_xy, cfg)

    # Assemble observation metadata in extract_responses order
    nh = cfg.n_history_steps
    times_hist = (np.arange(1, nh + 1, dtype=np.float64)) * cfg.step_days
    w_start = cfg.wcut_start_step - 1

    block_ids: list[str] = []
    coords_rows: list[tuple[float, float]] = []
    sigmas: list[float] = []

    producers = ("PROD1", "PROD2", "PROD3", "PROD4")
    for wname in producers:
        for t_day in times_hist:
            block_ids.append(f"ORAT:{wname}")
            coords_rows.append((float(t_day), float("nan")))
            sigmas.append(cfg.sigma_orat)

    for wname in producers:
        for t_day in times_hist[w_start:]:
            block_ids.append(f"WWCT:{wname}")
            coords_rows.append((float(t_day), float("nan")))
            sigmas.append(cfg.sigma_wcut)

    for t_day in times_hist:
        block_ids.append("WBHP:INJ")
        coords_rows.append((float(t_day), float("nan")))
        sigmas.append(cfg.sigma_bhp)

    for step_idx in cfg.active_monitor_steps:
        day_label = int(round(step_idx * cfg.step_days))
        sw_blk = f"SEISMIC_{day_label}D"
        for sx, sy in seismic_xy:
            block_ids.append(sw_blk)
            coords_rows.append((float(sx), float(sy)))
            sigmas.append(cfg.sigma_seismic)
        if cfg.include_pressure_seismic:
            p_blk = f"SEISMIC_P_{day_label}D"
            for sx, sy in seismic_xy:
                block_ids.append(p_blk)
                coords_rows.append((float(sx), float(sy)))
                sigmas.append(cfg.sigma_seismic_pressure)

    return FiveSpotLayout(
        config=cfg,
        psf_matrix=psf_matrix,
        prior_chol=prior_chol,
        block_ids=np.asarray(block_ids, dtype=str),
        coordinates=np.asarray(coords_rows, dtype=np.float64),
        sigmas=np.asarray(sigmas, dtype=np.float64),
    )


def sample_prior_ensemble(
    layout: FiveSpotLayout,
    n_ens: int,
    rng: np.random.Generator,
) -> Array:
    """Draw ``n_ens`` prior log-permeability realisations of shape ``(p, n_ens)``.

    Uses exact dense Cholesky when ``layout.prior_chol`` is available and
    exact O(p log p) 2D/3D FFT circulant embedding otherwise.
    """
    if layout.prior_chol is not None:
        return layout.prior_chol @ rng.standard_normal((layout.config.num_cells, n_ens))
    cfg = layout.config
    dx = cfg.domain_length / cfg.nx
    dz = cfg.thickness / cfg.nz
    return sample_circulant_gaussian_3d(
        cfg.nx,
        cfg.nx,
        cfg.nz,
        dx,
        dx,
        dz,
        n_ens,
        rng,
        std=cfg.prior_std,
        major=cfg.aniso_major,
        minor=cfg.aniso_minor,
        vertical=cfg.aniso_vertical,
        angle=cfg.aniso_angle,
    )


def sample_observation_noise(
    layout: FiveSpotLayout,
    regime: str,
    rng: np.random.Generator,
    *,
    n_samples: int = 1,
    seismic_eta: float = 0.80,
    seismic_ell_m: float = 150.0,
    seismic_power: float = 1.0,
    seismic_scale: float = 1.0,
    prod_eta: float = 0.80,
    prod_ell_days: float = 150.0,
) -> Array:
    """Sample observation-error realisations in O(m log m) memory and time.

    Parameters
    ----------
    layout
        Benchmark layout.
    regime
        One of ``"independent"`` or ``"correlated"``.
    rng
        NumPy random generator.
    n_samples
        Number of error draws. Returns shape ``(m,)`` when ``n_samples == 1``
        or ``(m, n_samples)`` otherwise.

    Returns
    -------
    ndarray
        Observation-error draws matching the prescribed marginal variances.
    """
    if regime not in ("independent", "correlated"):
        raise ValueError(f"Unknown regime {regime}")
    m = layout.num_observations
    sig = layout.sigmas
    if regime == "independent":
        draws = sig[:, None] * rng.standard_normal((m, n_samples))
        return draws[:, 0] if n_samples == 1 else draws

    cfg = layout.config
    draws = np.zeros((m, n_samples), dtype=np.float64)
    side = cfg.seismic_map_side
    dx_s = (
        cfg.domain_length / cfg.nx
        if cfg.direct_cellwise_seismic
        else (0.90 * cfg.domain_length) / max(side - 1, 1)
    )

    for blk in np.unique(layout.block_ids):
        idx = np.flatnonzero(layout.block_ids == blk)
        s_blk = sig[idx]
        if str(blk).startswith("SEISMIC"):
            nug = np.sqrt(1.0 - seismic_eta) * rng.standard_normal(
                (len(idx), n_samples)
            )
            if cfg.seismic_3d and cfg.nz > 1:
                corr = sample_circulant_gaussian_3d(
                    side,
                    side,
                    cfg.nz,
                    dx_s,
                    dx_s,
                    cfg.thickness / cfg.nz,
                    n_samples,
                    rng,
                    std=np.sqrt(seismic_eta),
                    major=seismic_ell_m,
                    minor=seismic_ell_m,
                    vertical=cfg.aniso_vertical,
                )
            else:
                corr = sample_circulant_gaussian_2d(
                    side,
                    side,
                    dx_s,
                    dx_s,
                    n_samples,
                    rng,
                    std=np.sqrt(seismic_eta),
                    major=seismic_ell_m,
                    minor=seismic_ell_m,
                    power=seismic_power,
                    scale_factor=seismic_scale,
                )
            draws[idx] = s_blk[:, None] * (nug + corr)
        else:
            t_vals = layout.coordinates[idx, 0]
            dt = np.abs(t_vals[:, None] - t_vals[None, :])
            corr_mat = (1.0 - prod_eta) * np.eye(len(idx)) + prod_eta * np.exp(
                -dt / prod_ell_days
            )
            np.fill_diagonal(corr_mat, 1.0)
            chol = np.linalg.cholesky(corr_mat)
            draws[idx] = s_blk[:, None] * (
                chol @ rng.standard_normal((len(idx), n_samples))
            )

    return draws[:, 0] if n_samples == 1 else draws


def build_error_covariance(
    layout: FiveSpotLayout,
    regime: str,
    *,
    seismic_eta: float = 0.80,
    seismic_ell_m: float = 150.0,
    prod_eta: float = 0.80,
    prod_ell_days: float = 150.0,
) -> Array:
    """Build the dense true observation-error covariance for a benchmark regime.

    Parameters
    ----------
    layout
        Benchmark observation layout.
    regime
        One of ``independent`` or ``correlated``.
    seismic_eta
        Correlated variance fraction for 4D seismic errors.
    seismic_ell_m
        Exponential correlation length in meters for 2D seismic errors.
    prod_eta
        Correlated variance fraction for 1D production time-series errors.
    prod_ell_days
        Exponential temporal correlation length in days for production errors.

    Returns
    -------
    ndarray
        Symmetric positive-definite covariance matrix of shape ``(m, m)``.
    """
    m = layout.num_observations
    sig = layout.sigmas
    if regime not in ("independent", "correlated"):
        raise ValueError(f"Unknown regime {regime}")
    if regime == "independent":
        return np.diag(sig**2)

    cov = np.zeros((m, m), dtype=np.float64)
    for blk in np.unique(layout.block_ids):
        idx = np.flatnonzero(layout.block_ids == blk)
        if str(blk).startswith("SEISMIC"):
            xy = layout.coordinates[idx]
            dist = np.sqrt(
                (xy[:, 0:1] - xy[None, :, 0]) ** 2 + (xy[:, 1:2] - xy[None, :, 1]) ** 2
            )
            corr = (1.0 - seismic_eta) * np.eye(len(idx)) + seismic_eta * np.exp(
                -dist / seismic_ell_m
            )
            np.fill_diagonal(corr, 1.0)
        else:
            t_vals = layout.coordinates[idx, 0]
            dt = np.abs(t_vals[:, None] - t_vals[None, :])
            corr = (1.0 - prod_eta) * np.eye(len(idx)) + prod_eta * np.exp(
                -dt / prod_ell_days
            )
            np.fill_diagonal(corr, 1.0)
        cov_b = np.outer(sig[idx], sig[idx]) * corr
        cov[np.ix_(idx, idx)] = 0.5 * (cov_b + cov_b.T)
    return 0.5 * (cov + cov.T)


def julia_runtime() -> Any:
    """Load the optional JutulDarcy runtime under the pinned Julia environment.

    Returns
    -------
    module
        Python wrapper bound to the project-local Julia environment.
    """
    project = JULIA_PROJECT.resolve()
    configured = os.environ.get("PYTHON_JULIAPKG_PROJECT")
    if configured and Path(configured).resolve() != project:
        raise RuntimeError(
            f"Use the isolated {JULIA_PROJECT} environment for JutulDarcy"
        )
    if "juliacall" in sys.modules and not configured:
        raise RuntimeError(
            "Restart Python before initializing the isolated Julia environment"
        )
    os.environ.setdefault("PYTHON_JULIAPKG_PROJECT", str(project))
    os.environ.setdefault("PYTHON_JULIACALL_THREADS", "1")
    os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
    os.environ.setdefault("PYTHON_JULIACALL_STARTUP_FILE", "no")
    try:
        import juliapkg  # noqa: PLC0415
        from filelock import FileLock  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(
            "Install optional simulator dependencies (e.g. "
            "uv run --with jutuldarcy==1.3.0 --with filelock ...)"
        ) from error
    runtime_directory = project / "pyjuliapkg"
    runtime_directory.mkdir(exist_ok=True)
    with FileLock(runtime_directory / "runtime.lock"):
        if "juliacall" not in sys.modules:
            configuration = tomllib.loads((project / "Project.toml").read_text())
            juliapkg.require_julia(configuration["compat"]["julia"])
        import jutuldarcy as jd  # noqa: PLC0415
    jd.jl.seval("import LinearAlgebra")
    jd.jl.LinearAlgebra.BLAS.set_num_threads(1)
    if int(jd.jl.seval("Threads.nthreads()")) != 1:
        raise RuntimeError("Simulator worker processes require one Julia thread")
    return jd


class JutulFiveSpotModel:
    """Single-process JutulDarcy wrapper for the 2D/3D five-spot waterflood."""

    def __init__(self, config: FiveSpotConfig | None = None) -> None:
        self.config = FiveSpotConfig() if config is None else config
        self.jd = julia_runtime()
        if not bool(self.jd.jl.seval("isdefined(@__MODULE__, :FiveSpotBackend)")):
            self.jd.jl.include(str(BACKEND_PATH.resolve()))
        self.backend = self.jd.jl.FiveSpotBackend
        self.jl_cfg = self.backend.build_config(
            nx=self.config.nx,
            nz=self.config.nz,
            domain_length=self.config.domain_length,
            thickness=self.config.thickness,
            porosity=self.config.porosity,
            n_history_steps=self.config.n_history_steps,
            n_forecast_steps=self.config.n_forecast_steps,
            step_days=self.config.step_days,
            total_pvi=self.config.total_pvi,
            perm_ref_md=self.config.perm_ref_md,
            well_inset=self.config.well_inset,
        )

    def simulate_ensemble(
        self, log_k_ensemble: Array, *, history_only: bool = False
    ) -> dict[str, Array]:
        """Run a batch of realisations inside one Julia process."""
        raw = self.jd.to_python(
            self.backend.simulate_ensemble(
                self.jl_cfg,
                np.asfortranarray(log_k_ensemble, dtype=np.float64),
                history_only=history_only,
                monitor_steps=list(self.config.active_monitor_steps),
            )
        )
        return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


def _init_worker(config_dict: dict[str, Any]) -> None:
    """Initialize one single-threaded Julia worker process."""
    global _WORKER_SIM  # noqa: PLW0603
    os.environ.update(THREAD_LIMITS)
    _WORKER_SIM = JutulFiveSpotModel(FiveSpotConfig(**config_dict))


def _worker_simulate_chunk(
    args: tuple[Array, bool],
) -> dict[str, Array]:
    """Run one chunk of ensemble realisations inside a worker process."""
    chunk, history_only = args
    assert isinstance(_WORKER_SIM, JutulFiveSpotModel)
    return _WORKER_SIM.simulate_ensemble(chunk, history_only=history_only)


class FiveSpotPool:
    """Persistent pool of single-threaded Julia workers for ensemble runs."""

    def __init__(
        self, config: FiveSpotConfig | None = None, *, workers: int = 4
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.config = FiveSpotConfig() if config is None else config
        self.workers = workers
        self._executor: ProcessPoolExecutor | None = None
        self._local: JutulFiveSpotModel | None = None

    def __enter__(self) -> Self:
        os.environ.update(THREAD_LIMITS)
        py_dir = str(Path(__file__).resolve().parent)
        existing_py_path = os.environ.get("PYTHONPATH", "")
        parts = [p for p in existing_py_path.split(os.pathsep) if p]
        if py_dir not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([py_dir, *parts])
        if self.workers == 1:
            self._local = JutulFiveSpotModel(self.config)
        else:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(asdict(self.config),),
            )
        return self

    def __exit__(self, *_: object) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def simulate(
        self, log_k_ensemble: Array, *, history_only: bool = False
    ) -> dict[str, Array]:
        """Simulate an ensemble of shape ``(p, N)`` in parallel across workers."""
        ens = np.asarray(log_k_ensemble, dtype=np.float64)
        if ens.ndim == 1:
            ens = ens[:, None]
        if self.workers == 1:
            assert self._local is not None
            return self._local.simulate_ensemble(ens, history_only=history_only)
        assert self._executor is not None
        n_ens = ens.shape[1]
        n_chunks = min(self.workers, n_ens)
        splits = np.array_split(np.arange(n_ens), n_chunks)
        tasks = [(ens[:, idx], history_only) for idx in splits if idx.size > 0]
        parts = list(self._executor.map(_worker_simulate_chunk, tasks))
        return {
            "times_days": parts[0]["times_days"],
            "water_cut": np.concatenate([p["water_cut"] for p in parts], axis=2),
            "oil_rate": np.concatenate([p["oil_rate"] for p in parts], axis=2),
            "inj_bhp_bar": np.concatenate([p["inj_bhp_bar"] for p in parts], axis=1),
            "delta_sw": np.concatenate([p["delta_sw"] for p in parts], axis=2),
            "delta_p_bar": np.concatenate([p["delta_p_bar"] for p in parts], axis=2),
        }
