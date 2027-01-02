"""Proper empirical ensemble scoring helpers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def fair_crps(ensemble: Array, truth: Array) -> float:
    """Compute mean fair empirical CRPS across coordinates in O(d N log N) time.

    Parameters
    ----------
    ensemble : ndarray of shape (d, N)
        Ensemble draws with realisations along columns and ``N >= 2``.
    truth : ndarray of shape (d,)
        Held-out reference vector.

    Returns
    -------
    float
        Mean fair continuous ranked probability score across all ``d`` entries.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    ref = np.asarray(truth, dtype=np.float64)
    n = ens.shape[1]
    if n < 2:
        raise ValueError("fair_crps requires at least two realisations")
    term1 = np.mean(np.abs(ens - ref[:, None]), axis=1)
    sorted_ens = np.sort(ens, axis=1)
    weights = 2.0 * np.arange(n, dtype=np.float64) - (n - 1)
    gini_sum = np.sum(sorted_ens * weights[None, :], axis=1)
    term2 = gini_sum / float(n * (n - 1))
    return float(np.mean(term1 - term2))


def score_ensemble(
    ensemble: Array, truth: Array, prior_std: Array | None = None
) -> dict[str, float]:
    """Summarize ensemble mean RMSE, fair CRPS, 90 percent coverage, and spread.

    Parameters
    ----------
    ensemble : ndarray of shape (d, N)
        Ensemble draws with realisations along columns.
    truth : ndarray of shape (d,)
        Held-out reference vector.
    prior_std : ndarray of shape (d,), optional
        Prior standard deviations used to report a posterior-to-prior spread ratio.

    Returns
    -------
    dict of str to float
        Summary metrics containing ``rmse``, ``crps``, ``coverage90``, ``rms_std``,
        and optionally ``spread_ratio``.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    ref = np.asarray(truth, dtype=np.float64)
    mean = ens.mean(axis=1)
    std = ens.std(axis=1, ddof=1)
    lo, hi = np.quantile(ens, [0.05, 0.95], axis=1)
    out = {
        "rmse": float(np.sqrt(np.mean((mean - ref) ** 2))),
        "crps": fair_crps(ens, ref),
        "coverage90": float(np.mean((ref >= lo) & (ref <= hi))),
        "rms_std": float(np.sqrt(np.mean(std**2))),
    }
    if prior_std is not None:
        valid = prior_std > 1e-12
        out["spread_ratio"] = float(
            np.sqrt(np.mean(std[valid] ** 2)) / np.sqrt(np.mean(prior_std[valid] ** 2))
        )
    return out
