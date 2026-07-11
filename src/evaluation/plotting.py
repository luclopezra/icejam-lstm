"""
Evaluation and plotting utilities.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def plot_hydrograph(
    time: np.ndarray,
    obs: np.ndarray,
    sim_ensemble: np.ndarray,
    title: str,
    out_path: Path,
    date_fmt: str = "%Y",
) -> None:
    """
    Plot observed vs ensemble-simulated streamflow with uncertainty envelope.

    """
    sim_mean = np.mean(sim_ensemble, axis=0)
    sim_lo = np.quantile(sim_ensemble, 0.05, axis=0)
    sim_hi = np.quantile(sim_ensemble, 0.95, axis=0)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time, obs, color="C0", lw=1.2, label="Q observed")
    ax.plot(time, sim_mean, color="C3", lw=1.2, label="Q simulated (ensemble mean)")
    ax.fill_between(
        time,
        sim_lo,
        sim_hi,
        color="C3",
        alpha=0.2,
        label="Ensemble 5-95% envelope",
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Streamflow [m$^3$ s$^{-1}$]")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved hydrograph -> {out_path}")


def plot_breakup_zoom(
    time: np.ndarray,
    obs: np.ndarray,
    sim_ensemble: np.ndarray,
    years: Iterable[int],
    out_path: Path,
    months: tuple = (3, 4, 5),
) -> None:
    """
    Zoomed-in hydrograph during the breakup window 
    """
    years = list(years)
    n = len(years)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.2 * n), sharex=False)
    if n == 1:
        axes = [axes]

    sim_mean = np.mean(sim_ensemble, axis=0)
    sim_lo = np.quantile(sim_ensemble, 0.05, axis=0)
    sim_hi = np.quantile(sim_ensemble, 0.95, axis=0)

    time_pd = np.asarray(time, dtype="datetime64[D]")
    for ax, year in zip(axes, years):
        # Build mask: dates within this year and within target months
        years_arr = time_pd.astype("datetime64[Y]").astype(int) + 1970
        months_arr = (
            (time_pd.astype("datetime64[M]").astype(int) % 12) + 1
        )
        mask = (years_arr == year) & np.isin(months_arr, list(months))
        if mask.sum() == 0:
            ax.set_visible(False)
            continue
        ax.plot(time_pd[mask], obs[mask], color="C0", lw=1.5, label="Observed")
        ax.plot(
            time_pd[mask],
            sim_mean[mask],
            color="C3",
            lw=1.5,
            label="Simulated (mean)",
        )
        ax.fill_between(
            time_pd[mask],
            sim_lo[mask],
            sim_hi[mask],
            color="C3",
            alpha=0.2,
            label="5-95% envelope",
        )
        ax.set_title(f"Breakup window {year}")
        ax.set_ylabel(r"Q [m$^3$ s$^{-1}$]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%d"))
        ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved breakup-zoom plot -> {out_path}")


def plot_scatter_one_to_one(
    obs: np.ndarray,
    sim: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Scatter Q_obs vs Q_sim with 1:1 line; reveals systematic bias."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(obs, sim, s=8, alpha=0.4, color="C0", edgecolor="none")
    lim = float(np.nanmax(np.concatenate([obs, sim])))
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
    ax.set_xlabel(r"Q observed [m$^3$ s$^{-1}$]")
    ax.set_ylabel(r"Q simulated [m$^3$ s$^{-1}$]")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved scatter plot -> {out_path}")


def plot_residuals(
    time: np.ndarray,
    obs: np.ndarray,
    sim: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """
    Residual diagnostics: residuals vs time, and residuals vs observed flow.
    """
    residuals = sim - obs

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(time, residuals, color="C2", lw=0.7)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Residual (Q_sim - Q_obs)")
    axes[0].set_title("Residuals over time")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes[1].scatter(obs, residuals, s=6, alpha=0.4, color="C2", edgecolor="none")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel(r"Q observed [m$^3$ s$^{-1}$]")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals vs observed flow")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved residual plot -> {out_path}")


def plot_training_history(
    history: dict,
    title: str,
    out_path: Path,
) -> None:
    """Loss curves for training and validation."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["loss"], "o-", label="Training MSE")
    if "val_loss" in history:
        ax.plot(history["val_loss"], "o-", label="Validation MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (scaled)")
    ax.legend(loc="best")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved history plot -> {out_path}")
