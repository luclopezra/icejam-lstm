"""
Figures of the ice-jam scenarios.

"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.integration.gev import GEVParams, gringorten
from src.integration.stochastic_model import ICE_PARAMS, ScenarioResults
from src.utils import figstyle as fs

logger = logging.getLogger(__name__)
fs.apply()

PAR_LABEL = {"PS": "PS (–)", "ST": "ST (m)", "PC": "PC (–)", "FT": "FT (m)",
             "h": "h (m)", "Vd": r"V$_d$ (m s$^{-1}$)", "Ve": r"V$_e$ (m s$^{-1}$)",
             "n8": r"n$_8$ (s m$^{-1/3}$)", "K1": r"K$_1$ (–)", "K2": r"K$_2$ (–)"}


def _param_block(fig, gs_rows, res: ScenarioResults, title: str):
    axes = []
    for i, p in enumerate(ICE_PARAMS):
        ax = fig.add_subplot(gs_rows[i // 5, i % 5])
        v = res.riparvar[p]
        ax.hist(v, bins=20, color=fs.C_OBS, alpha=0.85, edgecolor="white", lw=0.3)
        ax.set_title(f"μ = {v.mean():.3f}, σ = {v.std(ddof=1):.3f}", fontsize=7.5)
        ax.set_xlabel(PAR_LABEL[p], fontsize=8)
        ax.tick_params(labelsize=7)
        if i % 5 == 0:
            ax.set_ylabel("Count", fontsize=8)
        axes.append(ax)
    axes[0].annotate(title, xy=(0, 1.32), xycoords="axes fraction",
                     fontsize=9, fontweight="bold", ha="left")
    return axes


def plot_parameter_distributions(res: ScenarioResults, out_base) -> None:
    fig = plt.figure(figsize=(fs.WIDTH_DOUBLE, 0.5 * fs.WIDTH_DOUBLE))
    gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.75, wspace=0.35)
    _param_block(fig, gs, res, f"{res.inputs.date} (n = {len(res.riparvar)} realisations)")
    fs.save(fig, out_base)


def plot_parameter_distributions_two_days(res_a: ScenarioResults,
                                          res_b: ScenarioResults, out_base,
                                          title_a: str, title_b: str) -> None:
    fig = plt.figure(figsize=(fs.WIDTH_DOUBLE, 0.95 * fs.WIDTH_DOUBLE))
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45)
    g1 = gridspec.GridSpecFromSubplotSpec(2, 5, outer[0], hspace=0.75, wspace=0.35)
    g2 = gridspec.GridSpecFromSubplotSpec(2, 5, outer[1], hspace=0.75, wspace=0.35)
    _param_block(fig, g1, res_a, title_a)
    _param_block(fig, g2, res_b, title_b)
    fs.save(fig, out_base)


def plot_scenario_results(res: ScenarioResults, event_flows: np.ndarray,
                          gev: GEVParams, pred_location: str, out_base,
                          title: str) -> None:
    pred = res.predictions["Prediction"].to_numpy()
    s, inp = res.summary, res.inputs
    fig = plt.figure(figsize=(fs.WIDTH_DOUBLE, 0.72 * fs.WIDTH_DOUBLE))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.15], top=0.87,
                           hspace=0.5, wspace=0.42)

    ax1 = fig.add_subplot(gs[0, 0])
    ep = np.logspace(-2.3, np.log10(0.995), 300)
    ax1.plot(ep, gev.quantile_from_exceedance(ep), "k-", lw=1.0,
             label="GEV fit")
    fl = np.sort(np.asarray(event_flows, float))[::-1]
    ax1.scatter(gringorten(len(fl)), fl, s=10, color=fs.C_OBS, zorder=2,
                label="Event flows")
    ax1.scatter(res.exceedance_random, res.q_samples, s=5, alpha=0.5,
                color=fs.C_SIM, zorder=3, label="Sampled Q")
    ax1.set_xscale("log")
    ax1.invert_xaxis()
    ax1.set_xlabel("Exceedance probability")
    ax1.set_ylabel(r"Discharge (m$^3$ s$^{-1}$)")
    ax1.set_title("(a) Discharge sampling")
    ax1.legend(loc="upper left", fontsize=7, markerscale=1.5, handlelength=1.2)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(res.q_samples, res.vice_samples, s=4, alpha=0.4, color=fs.C_OBS)
    ax2.set_xlabel(r"Discharge Q (m$^3$ s$^{-1}$)")
    ax2.set_ylabel(r"V$_{ice}$ (m$^3$ $\Delta t^{-1}$)")   # m3/Dt, Dt = 30 s (Lindenschmidt, 2023)
    ax2.set_title(r"(b) V$_{ice}$ = f(Q)")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(res.riparvar["x"], bins=20, color=fs.C_OBS, alpha=0.85,
             edgecolor="white", lw=0.3)
    ax3.set_xlabel("Toe x (RIVICE\ncross-section, 50 m apart)")
    ax3.set_ylabel("Count")
    ax3.set_title("(c) Ice-jam toe location")

    ax4 = fig.add_subplot(gs[1, :])
    counts, _, _ = ax4.hist(pred, bins=25, color=fs.C_OBS, alpha=0.8, edgecolor="white",
                            lw=0.3, label="Predicted peak level at the "
                            + pred_location.replace("Athabasca-Clearwater", "Athabasca–Clearwater"))
    lines = [f"Mean:     {s['mean']:.2f} m", f"Median:   {s['median']:.2f} m",
             f"SD:       {s['std']:.2f} m",
             f"P10–P90:  [{s['q10']:.2f}, {s['q90']:.2f}] m"]
    if inp.obs is not None and not np.isfinite(inp.obs.daily_max):
        lines += [f"No observation at {inp.obs.location}"]
    elif inp.obs is not None:
        o = inp.obs
        lb = " (lower bound)" if o.mode == "lower_bound" else ""
        ytop = 1.05 * counts.max()
        only_mean = o.daily_min == o.daily_max == o.daily_mean
        if only_mean:
            ax4.vlines(o.daily_mean, 0, ytop, color="red", ls="--", lw=1.4,
                       label=f"Observed daily mean at {o.location} ({o.daily_mean:.2f} m"
                             f"{'; lower bound' if lb else ''})")
        else:
            ax4.fill_betweenx([0, ytop], o.daily_min, o.daily_max, color="red", alpha=0.25,
                              lw=0, label=f"Observed daily range at {o.location}{lb}")
            ax4.vlines(o.daily_max, 0, ytop, color="red", ls="--", lw=1.4,
                       label=f"Observed daily maximum at {o.location} ({o.daily_max:.2f} m)")
        if o.mode == "direct":
            lines += [f"PIT(daily max):  {s['PIT_daily_max']:.2f}",
                      f"CRPS(daily max): {s['CRPS_daily_max_m']:.2f} m"]
        else:
            lines += [f"P(WL ≥ obs. {'mean' if only_mean else 'max'}): "
                      f"{s['P_pred_ge_obs_max']:.2f}"]
    ax4.text(0.01, 0.97, "\n".join(lines), transform=ax4.transAxes, va="top",
             ha="left", family="monospace", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6", alpha=0.95))
    datum = inp.obs.datum if inp.obs is not None else "emulator datum"
    ax4.set_xlabel(f"Water-level elevation (m, {datum})")
    ax4.set_ylabel("Count")
    ax4.set_title(f"(d) Predicted water-level distribution (n = {len(pred)})")
    ax4.legend(loc="upper right", fontsize=7.5)
    n_text = max(len(lines), 1.4 * (3 if inp.obs is not None else 1))
    frac = 0.08 + 0.065 * n_text
    ax4.set_ylim(0, counts.max() / (1.0 - frac))
    fig.suptitle(title, fontsize=9.5, fontweight="bold")
    fs.save(fig, out_base)


def plot_summary_across_dates(summary: pd.DataFrame, out_base, title: str,
                              datum: str) -> None:
    df = summary.reset_index(drop=True)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(fs.WIDTH_ONEHALF, 0.62 * fs.WIDTH_ONEHALF))
    ax.vlines(x, df["wl_q10"], df["wl_q90"], color=fs.C_OBS, lw=6, alpha=0.35,
              label="Predicted P10–P90")
    ax.plot(x, df["wl_median"], "o", color=fs.C_OBS, ms=5, label="Predicted median")
    if "obs_daily_max" in df and df["obs_daily_max"].notna().any():
        lb = " (lower bound)" if (df.get("obs_mode") == "lower_bound").any() else ""
        mean_only = ((df["obs_daily_min"] == df["obs_daily_max"])
                     & (df["obs_daily_mean"] == df["obs_daily_max"])).to_numpy()
        has_range = (df["obs_daily_max"].notna().to_numpy()) & ~mean_only
        if has_range.any():
            ax.vlines(x[has_range] + 0.18, df["obs_daily_min"][has_range],
                      df["obs_daily_max"][has_range], color="red", lw=3, alpha=0.5,
                      label=f"Observed daily range{lb}")
            ax.plot(x[has_range] + 0.18, df["obs_daily_max"][has_range], "_", color="red",
                    ms=12, mew=2, label="Observed daily maximum")
        if mean_only.any():
            ax.plot(x[mean_only] + 0.18, df["obs_daily_mean"][mean_only], "D", mfc="none",
                    mec="red", ms=5, mew=1.4,
                    label=f"Observed daily mean, only value available{lb}")
    ax.set_xticks(x)
    lead = (pd.to_datetime(df["date"]) - pd.to_datetime(df["issue_date"])).dt.days
    if lead.nunique() == 1:
        ax.set_xticklabels([f"{pd.Timestamp(d):%d %b}\n{pd.Timestamp(d):%Y}" for d in df["date"]],
                           fontsize=7.5)
        ax.set_xlabel(f"Day of water level (forecast issued {int(lead.iloc[0])} days before)")
    else:
        ax.set_xticklabels([f"{pd.Timestamp(d):%d %b %Y}\n(issued {pd.Timestamp(i):%d %b})"
                            for d, i in zip(df["date"], df["issue_date"])], fontsize=7)
        ax.set_xlabel("Day of water level (forecast issue date)")
    ax.set_ylabel(f"Elevation (m)\n{datum}")
    ax.set_xlim(-0.6, len(df) - 0.4)
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
              fontsize=7.5, frameon=False)
    fig.tight_layout()
    fs.save(fig, out_base)
