"""
Evaluation figures of the LSTM ensemble 

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from src.utils import figstyle as fs

logger = logging.getLogger(__name__)
fs.apply()

Q_UNIT = r"Discharge (m$^3$ s$^{-1}$)"


def _ens_stats(sim_ensemble: np.ndarray):
    return (np.mean(sim_ensemble, axis=0),
            np.quantile(sim_ensemble, 0.05, axis=0),
            np.quantile(sim_ensemble, 0.95, axis=0))


def plot_hydrograph(time, obs, sim_ensemble, title, out_base,
                    date_fmt="%Y", locator_years: int | None = None,
                    coverage: float | None = None):
    """Observed vs ensemble mean with the members' 5-95 % envelope."""
    t = np.asarray(time, dtype="datetime64[D]")
    mean, lo, hi = _ens_stats(sim_ensemble)
    n = sim_ensemble.shape[0]
    band = f"Ensemble 5–95 % band (n = {n} member{'s' if n != 1 else ''})"
    if coverage is not None:
        band += f"; contains {100 * coverage:.0f} % of observed days"
    fig, ax = plt.subplots(figsize=(fs.WIDTH_DOUBLE, 0.45 * fs.WIDTH_DOUBLE))
    ax.fill_between(t, lo, hi, color=fs.C_SIM, alpha=0.25, lw=0, label=band)
    ax.plot(t, obs, color=fs.C_OBS, lw=0.9, label="Observed")
    ax.plot(t, mean, color=fs.C_SIM, lw=0.9, label="Ensemble mean")
    if locator_years:
        ax.xaxis.set_major_locator(mdates.YearLocator(locator_years))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Date")
    ax.set_ylabel(Q_UNIT)
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
               frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fs.save(fig, out_base)


def plot_breakup_zoom(time, obs, sim_ensemble, years: Iterable[int], out_base,
                      months=(3, 4, 5)):
    """March-May hydrographs for the selected test years (Fig. S9)."""
    years = list(years)
    t = np.asarray(time, dtype="datetime64[D]")
    mean, lo, hi = _ens_stats(sim_ensemble)
    yr = t.astype("datetime64[Y]").astype(int) + 1970
    mo = t.astype("datetime64[M]").astype(int) % 12 + 1
    n = len(years)
    fig, axes = plt.subplots(n, 1, figsize=(fs.WIDTH_DOUBLE, 1.9 * n + 0.4),
                             squeeze=False)
    for ax, y in zip(axes[:, 0], years):
        m = (yr == y) & np.isin(mo, list(months))
        if not m.any():
            ax.set_visible(False)
            continue
        ax.fill_between(t[m], lo[m], hi[m], color=fs.C_SIM, alpha=0.25, lw=0,
                        label="5–95 % band")
        ax.plot(t[m], obs[m], color=fs.C_OBS, lw=1.1, label="Observed")
        ax.plot(t[m], mean[m], color=fs.C_SIM, lw=1.1, label="Ensemble mean")
        ax.set_title(f"Breakup window {y} (March–May)")
        ax.set_ylabel(Q_UNIT)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_ylim(bottom=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[1], h[2], h[0]], [l[1], l[2], l[0]], loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return fs.save(fig, out_base)


def plot_scatter_one_to_one(obs, sim, title, out_base):
    """Q_obs vs Q_sim (ensemble mean) with the 1:1 line (Fig. S3)."""
    fig, ax = plt.subplots(figsize=(fs.WIDTH_SINGLE * 1.15, fs.WIDTH_SINGLE * 1.15))
    ax.scatter(obs, sim, s=5, alpha=0.35, color=fs.C_OBS, edgecolor="none")
    lim = float(np.nanmax(np.concatenate([obs, sim]))) * 1.03
    ax.plot([0, lim], [0, lim], "k--", lw=0.9, label="1:1")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Observed Q (m$^3$ s$^{-1}$)")
    ax.set_ylabel(r"Simulated Q, ensemble mean (m$^3$ s$^{-1}$)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fs.save(fig, out_base)


def plot_residuals(time, obs, sim, title, out_base):
    """Residuals vs time and vs observed discharge (Fig. S4)."""
    t = np.asarray(time, dtype="datetime64[D]")
    r = sim - obs
    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_DOUBLE, 0.4 * fs.WIDTH_DOUBLE))
    axes[0].plot(t, r, color=fs.C_ALT, lw=0.6)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel(r"Residual Q$_{sim}$ − Q$_{obs}$ (m$^3$ s$^{-1}$)")
    axes[0].set_title("(a) Residuals over time")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].scatter(obs, r, s=5, alpha=0.35, color=fs.C_ALT, edgecolor="none")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel(r"Observed Q (m$^3$ s$^{-1}$)")
    axes[1].set_ylabel(r"Residual (m$^3$ s$^{-1}$)")
    axes[1].set_title("(b) Residuals vs observed discharge")
    fig.suptitle(title, fontsize=9.5)
    fig.tight_layout()
    return fs.save(fig, out_base)


def plot_training_history(history: dict, title: str, out_base):
    """Training and validation loss per epoch (Fig. S1)."""
    fig, ax = plt.subplots(figsize=(fs.WIDTH_ONEHALF, 0.55 * fs.WIDTH_ONEHALF))
    ep = np.arange(1, len(history["loss"]) + 1)
    ax.plot(ep, history["loss"], "o-", ms=2.5, color=fs.C_OBS,
            label="Training loss (MSE, scaled)")
    if "val_loss" in history:
        ax.plot(ep, history["val_loss"], "o-", ms=2.5, color=fs.C_SIM,
                label="Validation loss (MSE, scaled)")
        best = int(np.nanargmin(history["val_loss"])) + 1
        ax.axvline(best, color="k", ls=":", lw=0.9,
                   label=f"Best epoch (restored) = {best}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE, mean over lead times (scaled units)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fs.save(fig, out_base)
