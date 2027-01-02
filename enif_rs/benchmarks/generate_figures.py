"""Generate publication-quality figures and Markdown tables for the EnIF Rust report.

Reads:
- ``benchmarks/data/isolated_scaling.json`` (isolated subprocess
  runtime and peak process-tree RSS across increasing ``p`` and ``m`` for
  ``python_main``, ``rust_main``, ``rust_cholesky``, and ``rust_cholesky_holp``)
- ``benchmarks/data/enif_rust_benchmark.json`` (closed-loop 3D
  JutulDarcy five-spot Tier 1 accuracy and runtime)

Main-text figures and tables compare the fastest full-pipeline Rust
configuration (``enif_rs``: factorised ``C``, coarse-to-fine Ridge-HOLP +
local Ridge-OMP in Stage 3, and prior-Cholesky Block-CG in Stage 4) directly
against ``iterative_ensemble_smoother`` (Python). Appendix B figures and tables
present the controlled stage-by-stage ablation across all intermediate variants.
"""

from __future__ import annotations

# ruff: noqa: E501, T201
import json
import re
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import operator

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT_DIR / "benchmarks" / "data"
DOCS_DIR = ROOT_DIR / "docs"
FIG_DIR = DOCS_DIR / "figures"
DOCS_README = DOCS_DIR / "README.md"

# Okabe-Ito colorblind-safe palette
C_PY = "#D55E00"  # vermilion: Python (iterative_ensemble_smoother)
C_FAST = "#0072B2"  # strong blue: Fastest Rust (enif_rs: Cholesky + HOLP-OMP)
C_RC = "#009E73"  # bluish green: Rust Cholesky + boosting (ablation)
C_RJ = "#56B4E9"  # sky blue: Rust Jacobi + boosting (ablation)
C_S1 = "#E69F00"  # amber: Stage 1
C_S2 = "#56B4E9"  # sky blue: Stage 2
C_S3 = "#CC79A7"  # purple: Stage 3
C_S4 = "#009E73"  # bluish green: Stage 4
C_GREY = "#666666"


def _setup_style() -> None:
    """Apply clean publication matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _fmt_int_tex(val: int) -> str:
    return f"{int(val):,}".replace(",", "{,}")


def _fmt_md_int(val: int) -> str:
    return f"{int(val):,}"


def _fmt_md_time(sec: float | None, *, subsampled: bool = False) -> str:
    if sec is None:
        return "—"
    star = "<sup>&#42;</sup>" if subsampled else ""
    if sec < 0.01:
        return f"{sec:.4f}{star}"
    if sec < 0.1:
        return f"{sec:.3f}{star}"
    if sec < 10.0:
        return f"{sec:.2f}{star}"
    if sec < 1000.0:
        return f"{sec:.1f}{star}"
    return f"{_fmt_md_int(int(round(sec)))}{star}"


def _fmt_md_speedup(ratio: float, *, subsampled: bool = False) -> str:
    star = "<sup>&#42;</sup>" if subsampled else ""
    if ratio >= 1000.0:
        return f"{_fmt_md_int(int(round(ratio)))}×{star}"
    if ratio >= 100.0:
        return f"{ratio:.0f}×{star}"
    return f"{ratio:.1f}×{star}"


def _fmt_speedup_plain(ratio: float, *, subsampled: bool = False) -> str:
    star = "*" if subsampled else ""
    if ratio >= 1000.0:
        return f"{int(round(ratio)):,}×{star}"
    if ratio >= 100.0:
        return f"{ratio:.0f}×{star}"
    return f"{ratio:.0f}×{star}" if ratio >= 10.0 else f"{ratio:.1f}×{star}"


def _extract_series(
    rows: list[dict[str, Any]],
    x_key: str,
    method: str,
    y_fn: Any,
) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for r in rows:
        md = r.get("methods", {}).get(method)
        if md is None:
            continue
        val = y_fn(md)
        if val is not None and np.isfinite(val):
            xs.append(float(r[x_key]))
            ys.append(float(val))
    return xs, ys


def plot_fig1_scaling_p(iso: dict[str, Any]) -> None:
    """Figure 1: Runtime and isolated peak RSS versus parameter count p (Python vs Rust)."""
    rows = iso["sweep_p"]
    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # Panel (a): 4-iteration runtime
    xp, yp = _extract_series(
        rows, "p", "python_main", operator.itemgetter("total_time_s")
    )
    xr, yr = _extract_series(
        rows, "p", "rust_cholesky_holp", operator.itemgetter("total_time_s")
    )

    ax_t.loglog(xp, yp, "^-", color=C_PY, lw=2.2, ms=6.2, label="Python (ies)")
    ax_t.loglog(xr, yr, "s-", color=C_FAST, lw=2.4, ms=5.8, label="Rust (enif_rs)")

    # Shaded speedup band on shared p range
    yr_shared = [yr[i] for i in range(len(xp))]
    ax_t.fill_between(xp, yr_shared, yp, color=C_FAST, alpha=0.08)

    # Mark subsampled Python points with hollow triangles and explicit legend entry
    sub_xs, sub_ys = [], []
    for r in rows:
        md = r["methods"].get("python_main")
        if md and any(md.get("subsampled", {}).values()):
            sub_xs.append(r["p"])
            sub_ys.append(md["total_time_s"])
    if sub_xs:
        ax_t.loglog(
            sub_xs,
            sub_ys,
            "^",
            color=C_PY,
            mfc="white",
            mew=1.7,
            ms=7.2,
            zorder=5,
            label="Python (estimated from sample)",
        )

    # Direct speedup badges at key parameter counts
    annotate_p = {1_024, 16_384, 200_000}
    for r in rows:
        p_val = r["p"]
        py = r["methods"].get("python_main")
        rh = r["methods"]["rust_cholesky_holp"]
        if p_val in annotate_p and py:
            sp = py["total_time_s"] / rh["total_time_s"]
            sub = any(py.get("subsampled", {}).values())
            y_mid = np.sqrt(py["total_time_s"] * rh["total_time_s"])
            ax_t.annotate(
                _fmt_speedup_plain(sp, subsampled=sub),
                xy=(p_val, y_mid),
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=C_FAST,
                bbox=dict(
                    boxstyle="round,pad=0.22", fc="white", ec=C_FAST, lw=0.8, alpha=0.92
                ),
            )
    # Annotate 524k Rust runtime
    r_last = rows[-1]
    t_last = r_last["methods"]["rust_cholesky_holp"]["total_time_s"]
    ax_t.annotate(
        f"{t_last:.1f} s",
        xy=(r_last["p"], t_last),
        xytext=(-8, 12),
        textcoords="offset points",
        ha="right",
        fontsize=8.0,
        fontweight="bold",
        color=C_FAST,
    )

    ax_t.set_title("(a) Four-iteration runtime vs. parameter count $p$ ($m = 1{,}024$)")
    ax_t.set_xlabel("Number of parameters $p$")
    ax_t.set_ylabel("4-iteration assimilation time (s)")
    ax_t.set_ylim(0.03, 1.5e4)
    ax_t.grid(True, which="both", alpha=0.22)
    ax_t.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel (b): Peak memory RSS
    xmp, ymp = _extract_series(
        rows, "p", "python_main", operator.itemgetter("peak_tree_rss_mb")
    )
    xmr, ymr = _extract_series(
        rows, "p", "rust_cholesky_holp", operator.itemgetter("peak_tree_rss_mb")
    )
    xs_self, ys_self = _extract_series(
        rows, "p", "python_main", operator.itemgetter("peak_self_rss_mb")
    )

    ax_m.loglog(
        xmp,
        ymp,
        "^-",
        color=C_PY,
        lw=2.2,
        ms=6.2,
        label="Python total RSS (with workers)",
    )
    ax_m.loglog(
        xs_self,
        ys_self,
        "^:",
        color=C_PY,
        alpha=0.55,
        lw=1.3,
        ms=4.2,
        label="Python main process only",
    )
    ax_m.loglog(xmr, ymr, "s-", color=C_FAST, lw=2.4, ms=5.8, label="Rust (enif_rs)")
    ax_m.fill_between(xmp, ymr[: len(xmp)], ymp, color=C_FAST, alpha=0.08)

    xs_in = [r["p"] for r in rows]
    ys_in = [r["input_arrays_mb"] for r in rows]
    ax_m.loglog(
        xs_in,
        ys_in,
        "k--",
        lw=1.1,
        alpha=0.50,
        label=r"Input arrays $(\mathbf{U}, \mathbf{Y}, \mathbf{d})$",
    )

    for r in rows:
        p_val = r["p"]
        py = r["methods"].get("python_main")
        rh = r["methods"]["rust_cholesky_holp"]
        if p_val in {1_024, 16_384, 200_000} and py:
            mr = py["peak_tree_rss_mb"] / rh["peak_tree_rss_mb"]
            y_mid = np.sqrt(py["peak_tree_rss_mb"] * rh["peak_tree_rss_mb"])
            x_off = -10 if p_val == 200_000 else 0
            y_off = 3 if p_val == 200_000 else 0
            ax_m.annotate(
                f"{mr:.1f}× less",
                xy=(p_val, y_mid),
                xytext=(x_off, y_off),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=C_FAST,
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    fc="white",
                    ec=C_FAST,
                    lw=0.75,
                    alpha=0.92,
                ),
            )

    ax_m.set_title("(b) Peak memory vs. parameter count $p$")
    ax_m.set_xlabel("Number of parameters $p$")
    ax_m.set_ylabel("Peak memory (MB)")
    ax_m.grid(True, which="both", alpha=0.22)
    ax_m.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.savefig(FIG_DIR / "fig1_scaling_p.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_scaling_m(iso: dict[str, Any]) -> None:
    """Figure 2: Runtime and peak RSS versus observation count m (Python vs Rust)."""
    rows_16k = iso["sweep_m_16k"]
    rows_200k = iso["sweep_m_200k"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), constrained_layout=True)

    for row_idx, (rows, p_label) in enumerate(
        [
            (rows_16k, r"$p = 16{,}384$"),
            (rows_200k, r"$p = 200{,}000$"),
        ]
    ):
        ax_t = axes[row_idx, 0]
        ax_m = axes[row_idx, 1]

        xp, yp = _extract_series(
            rows, "m", "python_main", operator.itemgetter("total_time_s")
        )
        xr, yr = _extract_series(
            rows, "m", "rust_cholesky_holp", operator.itemgetter("total_time_s")
        )
        ax_t.loglog(xp, yp, "^-", color=C_PY, lw=2.2, ms=6.2, label="Python (ies)")
        ax_t.loglog(xr, yr, "s-", color=C_FAST, lw=2.4, ms=5.8, label="Rust (enif_rs)")
        ax_t.fill_between(xp, yr, yp, color=C_FAST, alpha=0.08)

        sub_xs, sub_ys = [], []
        for r in rows:
            py = r["methods"]["python_main"]
            rh = r["methods"]["rust_cholesky_holp"]
            sub = any(py.get("subsampled", {}).values())
            if sub:
                sub_xs.append(r["m"])
                sub_ys.append(py["total_time_s"])
            if r["m"] in (rows[0]["m"], rows[-1]["m"]):
                sp = py["total_time_s"] / rh["total_time_s"]
                y_mid = np.sqrt(py["total_time_s"] * rh["total_time_s"])
                ax_t.annotate(
                    _fmt_speedup_plain(sp, subsampled=sub),
                    xy=(r["m"], y_mid),
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=C_FAST,
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        fc="white",
                        ec=C_FAST,
                        lw=0.8,
                        alpha=0.92,
                    ),
                )
        if sub_xs:
            ax_t.loglog(
                sub_xs,
                sub_ys,
                "^",
                color=C_PY,
                mfc="white",
                mew=1.7,
                ms=7.2,
                zorder=5,
                label="Python (estimated from sample)",
            )

        xmp, ymp = _extract_series(
            rows, "m", "python_main", operator.itemgetter("peak_tree_rss_mb")
        )
        xmr, ymr = _extract_series(
            rows, "m", "rust_cholesky_holp", operator.itemgetter("peak_tree_rss_mb")
        )
        xs_self, ys_self = _extract_series(
            rows, "m", "python_main", operator.itemgetter("peak_self_rss_mb")
        )
        ax_m.loglog(
            xmp, ymp, "^-", color=C_PY, lw=2.2, ms=6.2, label="Python total RSS"
        )
        ax_m.loglog(
            xs_self,
            ys_self,
            "^:",
            color=C_PY,
            alpha=0.55,
            lw=1.3,
            ms=4.2,
            label="Python main process only",
        )
        ax_m.loglog(
            xmr, ymr, "s-", color=C_FAST, lw=2.4, ms=5.8, label="Rust (enif_rs)"
        )
        ax_m.fill_between(xmp, ymr, ymp, color=C_FAST, alpha=0.08)

        # Annotate memory savings at highest m
        r_hi = rows[-1]
        mr_hi = (
            r_hi["methods"]["python_main"]["peak_tree_rss_mb"]
            / r_hi["methods"]["rust_cholesky_holp"]["peak_tree_rss_mb"]
        )
        ym_mid = np.sqrt(
            r_hi["methods"]["python_main"]["peak_tree_rss_mb"]
            * r_hi["methods"]["rust_cholesky_holp"]["peak_tree_rss_mb"]
        )
        ax_m.annotate(
            f"{mr_hi:.2f}× less",
            xy=(r_hi["m"], ym_mid),
            ha="right",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color=C_FAST,
            bbox=dict(
                boxstyle="round,pad=0.20", fc="white", ec=C_FAST, lw=0.75, alpha=0.92
            ),
        )

        panel_a = "(a)" if row_idx == 0 else "(c)"
        panel_b = "(b)" if row_idx == 0 else "(d)"
        ax_t.set_title(
            f"{panel_a} Four-iteration runtime vs. observations $m$ ({p_label})"
        )
        ax_m.set_title(f"{panel_b} Peak memory vs. $m$ ({p_label})")
        ax_t.set_ylabel("4-iteration assimilation time (s)")
        ax_m.set_ylabel("Peak memory (MB)")
        ax_t.set_ylim(min(yr) * 0.45, max(yp) * 3.0)
        if row_idx == 0:
            ax_m.set_ylim(120, 2200)
        else:
            ax_m.set_ylim(900, 5500)
        if row_idx == 1:
            ax_t.set_xlabel("Number of observations $m$")
            ax_m.set_xlabel("Number of observations $m$")
        ax_t.grid(True, which="both", alpha=0.22)
        ax_m.grid(True, which="both", alpha=0.22)
        if row_idx == 0:
            ax_t.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)
            ax_m.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.savefig(FIG_DIR / "fig2_scaling_m.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_mechanisms(iso: dict[str, Any]) -> None:
    """Figure 3: Per-stage speedup (Python / fastest Rust) and fastest Rust stage breakdown."""
    rows = iso["sweep_p"]
    fig, (ax_sp, ax_st) = plt.subplots(
        1, 2, figsize=(10.8, 4.1), constrained_layout=True
    )

    stage_specs = [
        ("stage1_grid_s", "Stage 1: 2-hop grid sparsity", C_S1, "o-", 1.9),
        ("stage2_cholesky_s", r"Stage 2: Factorised $\mathbf{C}$ fit", C_S2, "s-", 2.0),
        (
            "stage3_boost_s",
            r"Stage 3: HOLP-OMP $\mathbf{H}$ (4 iter.)",
            C_S3,
            "D-",
            2.2,
        ),
        ("stage4_cg_s", "Stage 4: Cholesky Block-CG (4 iter.)", C_S4, "^-", 2.2),
    ]

    for skey, label, col, sty, lw in stage_specs:
        xs, ys = [], []
        for r in rows:
            py = r["methods"].get("python_main")
            rh = r["methods"].get("rust_cholesky_holp")
            if py and rh and py["stages"].get(skey) and rh["stages"].get(skey):
                xs.append(float(r["p"]))
                ys.append(float(py["stages"][skey]) / float(rh["stages"][skey]))
        if xs:
            ax_sp.loglog(xs, ys, sty, color=col, lw=lw, ms=5.2, label=label)

    ax_sp.axhline(1.0, color=C_GREY, ls="--", lw=1.0)
    ax_sp.set_ylim(0.7, 3.5e4)
    ax_sp.set_title(r"(a) Per-stage Python-to-Rust speedup ($m = 1{,}024$)")
    ax_sp.set_xlabel("Number of parameters $p$")
    ax_sp.set_ylabel(r"Speedup ($\times$)")
    ax_sp.grid(True, which="both", alpha=0.22)
    ax_sp.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    for skey, label, col, sty, lw in stage_specs:
        xs, ys = _extract_series(
            rows, "p", "rust_cholesky_holp", lambda d, k=skey: d["stages"][k]
        )
        if xs:
            ax_st.loglog(xs, ys, sty, color=col, lw=lw, ms=5.2, label=label)

    ax_st.axhline(1.0, color=C_GREY, ls=":", lw=1.0, alpha=0.8)
    ax_st.text(1_200, 1.18, "1 s", fontsize=7.8, color=C_GREY)
    ax_st.set_title(
        "(b) Rust (enif_rs) four-iteration per-stage runtime ($m = 1{,}024$)"
    )
    ax_st.set_xlabel("Number of parameters $p$")
    ax_st.set_ylabel("Stage wall time (s)")
    ax_st.set_ylim(2e-4, 45.0)
    ax_st.grid(True, which="both", alpha=0.22)
    ax_st.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.savefig(FIG_DIR / "fig3_mechanisms.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_tier1(bench: dict[str, Any]) -> None:
    """Figure 4: Closed-loop 3D JutulDarcy runtime, field CRPS, and withheld water-cut CRPS."""
    tier1 = bench["tier1"]
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.4, 3.85), constrained_layout=True
    )

    names = [
        f"${r['nx']}\\times{r['nx']}\\times{r['nz']}$\n$p={_fmt_int_tex(r['p'])}$"
        for r in tier1
    ]
    x = np.arange(len(names))
    w = 0.34

    py_t = [r["methods"]["py_enif_main"]["timings"]["total_assim_s"] for r in tier1]
    rs_t = [r["methods"]["rs_enif_holp_omp"]["timings"]["total_assim_s"] for r in tier1]

    py_full_x, py_full_t, py_sub_x, py_sub_t = [], [], [], []
    for i, r in enumerate(tier1):
        if r["methods"]["py_enif_main"].get("subsampled"):
            py_sub_x.append(x[i] - 0.5 * w)
            py_sub_t.append(py_t[i])
        else:
            py_full_x.append(x[i] - 0.5 * w)
            py_full_t.append(py_t[i])

    ax1.bar(py_full_x, py_full_t, width=w, color=C_PY, label="Python (ies)")
    if py_sub_x:
        ax1.bar(
            py_sub_x,
            py_sub_t,
            width=w,
            color="white",
            edgecolor=C_PY,
            hatch="///",
            lw=1.5,
            label="Python (estimated from sample)",
        )
    ax1.bar(x + 0.5 * w, rs_t, width=w, color=C_FAST, label="Rust (enif_rs)")
    for i, r in enumerate(tier1):
        sub = bool(r["methods"]["py_enif_main"].get("subsampled"))
        sp = py_t[i] / rs_t[i]
        if sub:
            ax1.text(
                x[i] - 0.5 * w,
                py_t[i] * 1.10,
                "*",
                ha="center",
                va="bottom",
                fontsize=11,
                color=C_PY,
                fontweight="bold",
            )
        ax1.text(
            x[i] + 0.5 * w,
            rs_t[i] * 1.18,
            _fmt_speedup_plain(sp, subsampled=sub),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=C_FAST,
            fontweight="bold",
        )
    ax1.set_yscale("log")
    ax1.set_ylim(0.05, max(py_t) * 4.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("4-iteration assimilation time (s)")
    ax1.set_title("(a) Assimilation runtime")
    ax1.grid(True, axis="y", which="both", alpha=0.22)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Posterior log-permeability CRPS
    pr_f = [r["methods"]["prior"]["scores"]["field"]["crps"] for r in tier1]
    rs_f = [r["methods"]["rs_enif_holp_omp"]["scores"]["field"]["crps"] for r in tier1]
    py_f = [
        r["methods"]["py_enif_main"]["scores"]["field"]["crps"]
        if "scores" in r["methods"]["py_enif_main"]
        else np.nan
        for r in tier1
    ]
    bw = 0.25
    ax2.bar(x - bw, pr_f, width=bw, color="0.75", label="Prior")
    ax2.bar(x, py_f, width=bw, color=C_PY, label="Python (ies)")
    ax2.bar(x + bw, rs_f, width=bw, color=C_FAST, label="Rust (enif_rs)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0.0, 0.72)
    ax2.set_ylabel("Log-permeability CRPS")
    ax2.set_title("(b) Posterior field CRPS")
    ax2.grid(True, axis="y", alpha=0.22)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    # Panel (c): Withheld water-cut forecast CRPS
    pr_w = [r["methods"]["prior"]["scores"]["wcut_fcst"]["crps"] for r in tier1]
    rs_w = [
        r["methods"]["rs_enif_holp_omp"]["scores"]["wcut_fcst"]["crps"] for r in tier1
    ]
    py_w = [
        r["methods"]["py_enif_main"]["scores"]["wcut_fcst"]["crps"]
        if "scores" in r["methods"]["py_enif_main"]
        else np.nan
        for r in tier1
    ]
    ax3.bar(x - bw, pr_w, width=bw, color="0.75", label="Prior")
    ax3.bar(x, py_w, width=bw, color=C_PY, label="Python (ies)")
    ax3.bar(x + bw, rs_w, width=bw, color=C_FAST, label="Rust (enif_rs)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(names)
    ax3.set_ylim(0.0, 0.125)
    ax3.set_ylabel("Withheld water-cut CRPS")
    ax3.set_title("(c) Withheld forecast CRPS")
    ax3.grid(True, axis="y", alpha=0.22)

    fig.savefig(
        FIG_DIR / "fig4_five_spot_closed_loop.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)


def plot_fig5_ablation(iso: dict[str, Any]) -> None:
    """Figure 5 (Appendix B): Four-variant stage-by-stage ablation across p."""
    rows = iso["sweep_p"]
    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(10.8, 4.1), constrained_layout=True)

    specs = [
        ("python_main", "Python (ies, Jacobi + boosting)", C_PY, "^-", 2.0),
        ("rust_main", "Rust Jacobi + boosting", C_RJ, "o--", 1.9),
        ("rust_cholesky", "Rust Cholesky + boosting", C_RC, "D-.", 2.0),
        ("rust_cholesky_holp", "Rust Cholesky + HOLP-OMP (fastest)", C_FAST, "s-", 2.4),
    ]

    for key, label, col, sty, lw in specs:
        xs, ys = _extract_series(rows, "p", key, operator.itemgetter("total_time_s"))
        if xs:
            ax_t.loglog(xs, ys, sty, color=col, lw=lw, ms=5.2, label=label)
        xm, ym = _extract_series(
            rows, "p", key, operator.itemgetter("peak_tree_rss_mb")
        )
        if xm:
            ax_m.loglog(xm, ym, sty, color=col, lw=lw, ms=5.2, label=label)

    sub_xs, sub_ys = [], []
    for r in rows:
        md = r["methods"].get("python_main")
        if md and any(md.get("subsampled", {}).values()):
            sub_xs.append(r["p"])
            sub_ys.append(md["total_time_s"])
    if sub_xs:
        ax_t.loglog(
            sub_xs,
            sub_ys,
            "^",
            color=C_PY,
            mfc="white",
            mew=1.7,
            ms=7.0,
            zorder=5,
            label="Python (estimated from sample)",
        )

    ax_t.set_title(
        r"(a) Four-iteration runtime across progressive variants ($m = 1{,}024$)"
    )
    ax_t.set_xlabel("Number of parameters $p$")
    ax_t.set_ylabel("4-iteration assimilation time (s)")
    ax_t.grid(True, which="both", alpha=0.22)
    ax_t.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    ax_m.set_title(r"(b) Peak memory across progressive variants ($m = 1{,}024$)")
    ax_m.set_xlabel("Number of parameters $p$")
    ax_m.set_ylabel("Peak memory (MB)")
    ax_m.grid(True, which="both", alpha=0.22)
    ax_m.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.savefig(FIG_DIR / "fig5_ablation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _replace_generated_tables(readme_path: Path, tables: dict[str, str]) -> None:
    """Replace marker-delimited generated tables inside docs/README.md."""
    content = readme_path.read_text(encoding="utf-8")
    for name, table_md in tables.items():
        begin = f"<!-- BEGIN GENERATED TABLE: {name} -->"
        end = f"<!-- END GENERATED TABLE: {name} -->"
        pattern = re.compile(
            rf"{re.escape(begin)}.*?{re.escape(end)}",
            flags=re.DOTALL,
        )
        matches = list(pattern.finditer(content))
        if len(matches) != 1:
            msg = (
                f"Expected exactly 1 marker block for '{name}' in {readme_path}, "
                f"found {len(matches)}"
            )
            raise ValueError(msg)
        replacement = f"{begin}\n{table_md}\n{end}"
        match = matches[0]
        content = f"{content[: match.start()]}{replacement}{content[match.end() :]}"
    readme_path.write_text(content, encoding="utf-8")


def write_tables(iso: dict[str, Any], bench: dict[str, Any]) -> None:
    """Update data-driven main-text and Appendix B Markdown tables in docs/README.md."""
    tables: dict[str, str] = {}

    # Main Table 1: Sweep P (Python vs Fastest Rust)
    lines = [
        "| *p* | Py Time (s) | Py Mem. (MB) | Rust Total (s) | Rust S3 (s) | Rust CG (s / it.) | Rust Mem. (MB) | Speedup | Mem. ratio | Field CRPS (Py / Rust) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in iso["sweep_p"]:
        md = r["methods"]
        py = md.get("python_main")
        rh = md["rust_cholesky_holp"]
        py_sub = bool(py and any(py.get("subsampled", {}).values()))
        py_t = _fmt_md_time(py["total_time_s"], subsampled=py_sub) if py else "—"
        py_r = (
            f"{_fmt_md_int(int(round(py['peak_tree_rss_mb'])))} "
            f"({_fmt_md_int(int(round(py['peak_self_rss_mb'])))})"
            if py
            else "—"
        )
        rh_t = _fmt_md_time(rh["total_time_s"])
        rh_s3 = _fmt_md_time(rh["stages"]["stage3_boost_s"])
        rh_cg = f"{_fmt_md_time(rh['stages']['stage4_cg_s'])} / {rh['cg_iters']:.1f}"
        rh_r = _fmt_md_int(int(round(rh["peak_tree_rss_mb"])))
        if py:
            spd = _fmt_md_speedup(
                py["total_time_s"] / rh["total_time_s"], subsampled=py_sub
            )
            mem = f"{py['peak_tree_rss_mb'] / rh['peak_tree_rss_mb']:.2f}×"
        else:
            spd, mem = "—", "—"
        rh_c = f"{rh['post_scores']['crps']:.4f}"
        if py and "post_scores" in py:
            crps_s = f"{py['post_scores']['crps']:.4f} / {rh_c}"
        else:
            crps_s = f"— / {rh_c}"
        lines.append(
            f"| {_fmt_md_int(r['p'])} | {py_t} | {py_r} | {rh_t} | {rh_s3} | {rh_cg} | "
            f"{rh_r} | {spd} | {mem} | {crps_s} |"
        )
    tables["tab_scaling_p"] = "\n".join(lines)

    # Main Table 2: Sweep M (Python vs Fastest Rust)
    lines = [
        "| *p* | *m* | Py Time (s) | Py Mem. (MB) | Rust Total (s) | Rust S3 (s) | Rust CG (s) | Rust Mem. (MB) | Speedup | Mem. ratio |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rows in [iso["sweep_m_16k"], iso["sweep_m_200k"]]:
        for r in rows:
            md = r["methods"]
            py = md["python_main"]
            rh = md["rust_cholesky_holp"]
            py_sub = bool(any(py.get("subsampled", {}).values()))
            py_t = _fmt_md_time(py["total_time_s"], subsampled=py_sub)
            py_r = _fmt_md_int(int(round(py["peak_tree_rss_mb"])))
            rh_t = _fmt_md_time(rh["total_time_s"])
            rh_s3 = _fmt_md_time(rh["stages"]["stage3_boost_s"])
            rh_s4 = _fmt_md_time(rh["stages"]["stage4_cg_s"])
            rh_r = _fmt_md_int(int(round(rh["peak_tree_rss_mb"])))
            spd = _fmt_md_speedup(
                py["total_time_s"] / rh["total_time_s"], subsampled=py_sub
            )
            mem = f"{py['peak_tree_rss_mb'] / rh['peak_tree_rss_mb']:.2f}×"
            lines.append(
                f"| {_fmt_md_int(r['p'])} | {_fmt_md_int(r['m'])} | {py_t} | {py_r} | "
                f"{rh_t} | {rh_s3} | {rh_s4} | {rh_r} | {spd} | {mem} |"
            )
    tables["tab_scaling_m"] = "\n".join(lines)

    # Main Table 3: Tier 1 Closed-loop 3D JutulDarcy (Python vs Fastest Rust)
    lines = [
        "| Grid | *p* | Py (s) | Rust (s) | Speedup | CG it. (Py / Rust) | Field CRPS | WCT CRPS | ORAT CRPS | BHP CRPS |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in bench["tier1"]:
        md = r["methods"]
        py = md["py_enif_main"]
        rh = md["rs_enif_holp_omp"]
        pr = md["prior"]["scores"]
        py_sub = bool(py.get("subsampled"))
        py_t = _fmt_md_time(py["timings"]["total_assim_s"], subsampled=py_sub)
        rh_t = _fmt_md_time(rh["timings"]["total_assim_s"])
        spd = _fmt_md_speedup(
            py["timings"]["total_assim_s"] / rh["timings"]["total_assim_s"],
            subsampled=py_sub,
        )
        cg_it = f"{py['mean_cg_iters']:.1f} / {rh['mean_cg_iters']:.1f}"
        s_rh = rh["scores"]

        def _crps_col(key: str, fmt: str) -> str:
            p0 = format(pr[key]["crps"], fmt)
            r1 = format(s_rh[key]["crps"], fmt)
            if "scores" in py:
                p1 = format(py["scores"][key]["crps"], fmt)
                return f"{p0} → {p1} / {r1}"
            return f"{p0} → — / {r1}"

        grid_s = f"{r['nx']}×{r['nx']}×{r['nz']}"
        lines.append(
            f"| {grid_s} | {_fmt_md_int(r['p'])} | {py_t} | {rh_t} | {spd} | {cg_it} | "
            f"{_crps_col('field', '.4f')} | {_crps_col('wcut_fcst', '.4f')} | "
            f"{_crps_col('orat_fcst', '.2f')} | {_crps_col('bhp_fcst', '.2f')} |"
        )
    tables["tab_tier1"] = "\n".join(lines)

    # Appendix B Table 1: Controlled 4-variant ablation across p
    lines = [
        "| *p* | Fill (Λ<sub><i>x</i></sub> / **C**) | Py Total (s) | Jacobi+boosting Total (s) | Jacobi+boosting CG / MB | Chol.+boosting Total (s) | Chol.+boosting S3 (s) | Chol.+boosting CG / MB | HOLP-OMP Total (s) | HOLP-OMP S3 (s) | HOLP-OMP CG / MB |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in iso["sweep_p"]:
        md = r["methods"]
        py = md.get("python_main")
        rj = md["rust_main"]
        rc = md["rust_cholesky"]
        rh = md["rust_cholesky_holp"]
        fill = f"{rj['prec_nnz'] / rj['c_nnz']:.1f}×"
        py_sub = bool(py and any(py.get("subsampled", {}).values()))
        py_t = _fmt_md_time(py["total_time_s"], subsampled=py_sub) if py else "—"
        caps = sum(rj["cg_unconv_per_step"])
        cap_s = f" ({caps})" if caps > 0 else ""
        rj_cgm = (
            f"{rj['cg_iters']:.0f}{cap_s} / "
            f"{_fmt_md_int(int(round(rj['peak_tree_rss_mb'])))}"
        )
        rc_cgm = (
            f"{rc['cg_iters']:.1f} / {_fmt_md_int(int(round(rc['peak_tree_rss_mb'])))}"
        )
        rh_cgm = (
            f"{rh['cg_iters']:.1f} / {_fmt_md_int(int(round(rh['peak_tree_rss_mb'])))}"
        )
        lines.append(
            f"| {_fmt_md_int(r['p'])} | {fill} | {py_t} | "
            f"{_fmt_md_time(rj['total_time_s'])} | {rj_cgm} | "
            f"{_fmt_md_time(rc['total_time_s'])} | {_fmt_md_time(rc['stages']['stage3_boost_s'])} | {rc_cgm} | "
            f"{_fmt_md_time(rh['total_time_s'])} | {_fmt_md_time(rh['stages']['stage3_boost_s'])} | {rh_cgm} |"
        )
    tables["tab_app_ablation_p"] = "\n".join(lines)

    # Appendix B Table 2: Controlled 4-variant ablation across observation count m
    lines = [
        "| *p* | *m* | Py Total (s) | Jacobi+boosting Total (s) | Chol.+boosting S3 (s) | Chol.+boosting Total (s) | HOLP-OMP S3 (s) | HOLP-OMP Total (s) | S3 Speedup (B / H) | Field CRPS (boosting / HOLP) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rows in [iso["sweep_m_16k"], iso["sweep_m_200k"]]:
        for r in rows:
            md = r["methods"]
            py = md["python_main"]
            rj = md["rust_main"]
            rc = md["rust_cholesky"]
            rh = md["rust_cholesky_holp"]
            py_sub = bool(any(py.get("subsampled", {}).values()))
            s3_sp = _fmt_md_speedup(
                rc["stages"]["stage3_boost_s"] / rh["stages"]["stage3_boost_s"]
            )
            lines.append(
                f"| {_fmt_md_int(r['p'])} | {_fmt_md_int(r['m'])} | "
                f"{_fmt_md_time(py['total_time_s'], subsampled=py_sub)} | "
                f"{_fmt_md_time(rj['total_time_s'])} | "
                f"{_fmt_md_time(rc['stages']['stage3_boost_s'])} | {_fmt_md_time(rc['total_time_s'])} | "
                f"{_fmt_md_time(rh['stages']['stage3_boost_s'])} | {_fmt_md_time(rh['total_time_s'])} | "
                f"{s3_sp} | {rc['post_scores']['crps']:.4f} / {rh['post_scores']['crps']:.4f} |"
            )
    tables["tab_app_ablation_m"] = "\n".join(lines)

    # Appendix B Table 3: Closed-loop 3D JutulDarcy Stage 3 ablation (boosting vs HOLP-OMP)
    holp_tier1 = [r for r in bench["tier1"] if "rs_enif_holp_omp" in r["methods"]]
    lines = [
        "| Grid | boosting S3 / Total (s) | HOLP-OMP S3 / Total (s) | Speedup S3 / Total | CG it. (B / H) | Field CRPS | WCT CRPS | ORAT CRPS | BHP CRPS |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in holp_tier1:
        md = r["methods"]
        rs = md["rs_enif_main"]
        rh = md["rs_enif_holp_omp"]
        rs_t = rs["timings"]
        rh_t = rh["timings"]
        s3_sp = rs_t["h_boost_s"] / rh_t["h_boost_s"]
        tot_sp = rs_t["total_assim_s"] / rh_t["total_assim_s"]
        grid_s = f"{r['nx']}×{r['nx']}×{r['nz']}"
        cg_s = f"{rs['mean_cg_iters']:.1f} / {rh['mean_cg_iters']:.1f}"
        s_rs = rs["scores"]
        s_rh = rh["scores"]
        lines.append(
            f"| {grid_s} | {_fmt_md_time(rs_t['h_boost_s'])} / {_fmt_md_time(rs_t['total_assim_s'])} | "
            f"{_fmt_md_time(rh_t['h_boost_s'])} / {_fmt_md_time(rh_t['total_assim_s'])} | "
            f"{s3_sp:.1f}× / {tot_sp:.1f}× | {cg_s} | "
            f"{s_rs['field']['crps']:.4f} / {s_rh['field']['crps']:.4f} | "
            f"{s_rs['wcut_fcst']['crps']:.4f} / {s_rh['wcut_fcst']['crps']:.4f} | "
            f"{s_rs['orat_fcst']['crps']:.2f} / {s_rh['orat_fcst']['crps']:.2f} | "
            f"{s_rs['bhp_fcst']['crps']:.2f} / {s_rh['bhp_fcst']['crps']:.2f} |"
        )
    tables["tab_app_ablation_tier1"] = "\n".join(lines)

    _replace_generated_tables(DOCS_README, tables)


def main() -> None:
    """Generate all PNG figures and update Markdown tables in docs/README.md."""
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    iso = json.loads((BENCH_DIR / "isolated_scaling.json").read_text(encoding="utf-8"))
    bench = json.loads(
        (BENCH_DIR / "enif_rust_benchmark.json").read_text(encoding="utf-8")
    )

    plot_fig1_scaling_p(iso)
    plot_fig2_scaling_m(iso)
    plot_fig3_mechanisms(iso)
    plot_fig4_tier1(bench)
    plot_fig5_ablation(iso)
    write_tables(iso, bench)
    print(f"Wrote PNG figures to {FIG_DIR} and updated tables in {DOCS_README}")


if __name__ == "__main__":
    main()
