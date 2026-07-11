"""
Plotting utilities for ice-jam scenario results.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from src.integration.stochastic_model import ScenarioResults

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)

_ICE_PARAMS = ["PS", "ST", "PC", "FT", "h", "Vd", "Ve", "n8", "K1", "K2"]


def plot_parameter_distributions(
    results: ScenarioResults,
    out_path: Path,
) -> None:
    """
    Histogram panel for the 10 sampled ice-jam parameters.
    """
    fig, axes = plt.subplots(4, 3, figsize=(11, 9))
    fig.suptitle(f"Parameter distributions — {results.inputs.date}", fontsize=13)

    for i, par in enumerate(_ICE_PARAMS):
        ax = axes.flat[i]
        ax.hist(results.riparvar[par], bins=20, color="steelblue", alpha=0.85)
        mean_val = results.riparvar[par].mean()
        std_val = results.riparvar[par].std(ddof=1)
        ax.set_title(f"{par}  (μ={mean_val:.3f}, σ={std_val:.3f})", fontsize=10)
        ax.set_xlabel(par)
        ax.set_ylabel("Count")

    for j in range(len(_ICE_PARAMS), 12):
        axes.flat[j].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved parameter plot -> {out_path}")


def plot_scenario_results(
    results: ScenarioResults,
    observed_peaks: np.ndarray,
    observed_plotting_pos: np.ndarray,
    gev_curve: tuple[np.ndarray, np.ndarray] | None,
    out_path: Path,
) -> None:
    """
    Parameters
    """
    pred = results.predictions["Prediction"].values
    sc = results.inputs

    fig = plt.figure(figsize=(14, 8), layout="constrained")

    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.1])

    # --- Top row 

    ax1 = fig.add_subplot(gs[0, 0])
    if gev_curve is not None:
        ep_curve, q_curve = gev_curve
        ax1.plot(ep_curve, q_curve, "k-", label="GEV Fit")
    ax1.scatter(
        observed_plotting_pos, observed_peaks, s=20, label="Observed", zorder=3,
    )
    ax1.scatter(
        results.exceedance_random, results.q_samples, s=8, alpha=0.5,
        label="Random (sampled)", zorder=2,
    )
    ax1.set_xscale("log")
    ax1.invert_xaxis()
    ax1.set_xlabel("Exceedance probability")
    ax1.set_ylabel("Discharge [m³/s]")
    ax1.set_title("Observed and Random Q distribution")
    ax1.legend(fontsize=8)

    # Vice = f(Q)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(
        results.q_samples, results.vice_samples,
        s=10, alpha=0.5, color="steelblue",
    )
    ax2.set_xlabel("Discharge [m³/s]")
    ax2.set_ylabel(r"Ice Volume [m³/$\Delta T$]")
    ax2.set_title("Vice = f(Q)")

    # Ice-jam toe
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(results.riparvar["x"], bins=20, color="steelblue", alpha=0.85)
    ax3.set_xlabel("Chainage [m]")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Ice-jam toe location")

    # --- Bottom row: histogram spans the full width

    ax4 = fig.add_subplot(gs[1, :])
    ax4.hist(pred, bins=15, color="steelblue", alpha=0.85,
             edgecolor="white", linewidth=0.5, label="Predicted")
    ax4.axvspan(
        sc.obs_min, sc.obs_max, color="red", alpha=0.35,
        label=f"Current ({sc.obs_min:.2f}–{sc.obs_max:.2f} m)",
    )
    ax4.axvline(
        sc.actual_value, color="blue", linestyle="--", linewidth=2.0,
        label=f"Actual ({sc.actual_value:.3f} m)",
    )
    txt = (
        f"Mean:    {results.summary['mean']:.3f} m\n"
        f"Median:  {results.summary['median']:.3f} m\n"
        f"Std:     {results.summary['std']:.3f} m\n"
        f"P10–P90: [{results.summary['q10']:.3f}, "
        f"{results.summary['q90']:.3f}] m\n"
        f"P(WL > obs_max) = {results.summary['p_exceed_obs_max']:.2%}\n"
        f"P(WL > actual) = {results.summary['p_exceed_actual']:.2%}"
    )
    ax4.text(
        0.01, 0.98, txt, transform=ax4.transAxes,
        fontsize=9, verticalalignment="top", family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor="gray", alpha=0.9),
    )
    ax4.set_xlabel("Water Level Elevation [m]")
    ax4.set_ylabel("Frequency")
    ax4.set_title("Predicted Water Level Elevation Distribution")
    ax4.legend(loc="center left", fontsize=10, framealpha=0.9)

    fig.suptitle(
        f"Forecast Results — {sc.date}", fontsize=14, fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved scenario result plot -> {out_path}")


def plot_summary_across_dates(
    summary_df,
    out_path: Path,
) -> None:
    """
    A compact multi-day summary
    """
    df = summary_df.copy()
    df["date"] = df["date"].astype(str)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    ax.fill_between(
        x, df["wl_q10"], df["wl_q90"],
        color="steelblue", alpha=0.3, label="P10–P90",
    )
    ax.plot(x, df["wl_median"], "o-", color="steelblue", label="Median")
    ax.fill_between(
        x, df["obs_min"], df["obs_max"],
        color="red", alpha=0.25, label="Observed range",
    )
    ax.plot(x, df["actual_value"], "k--", label="Actual / critical")
    ax.set_xticks(x)
    ax.set_xticklabels(df["date"], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Water Level Elevation [m]")
    ax.set_title("Forecast summary across dates")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved cross-date summary -> {out_path}")
