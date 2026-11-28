"""
Figure 5 - permutation feature importance.

Usage
-----
    python -m scripts.plot_feature_importance \
        --csv outputs/<run>/metrics/feature_importance.csv [--h 1]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.utils import figstyle as fs

logger = logging.getLogger("plot_feature_importance")
fs.apply()

DISPLAY_NAMES = {
    "Qobs_athabasca": "Q Athabasca (07BE001)",
    "Qobs_clearwater": "Q Clearwater (07CD001)",
    "t2m": "Air temperature (t2m)",
    "d2m": "Dewpoint (d2m)",
    "tsn": "Snow-layer temp. (tsn)",
    "sd": "Snow depth (sd)",
    "sp": "Surface pressure (sp)",
    "u10": "Zonal wind (u10)",
    "v10": "Meridional wind (v10)",
}
METEO = ["t2m", "d2m", "tsn", "sd", "sp", "u10", "v10"]
DARK, LIGHT = "#1f4e79", "#b3b3b3"


def plot_two_panel(agg: pd.DataFrame, out_base, h: int = 1,
                   n_members: int | None = None) -> None:
    df = agg.copy().sort_values("mean_delta_mse", ascending=False)
    df["display"] = df["feature"].map(DISPLAY_NAMES).fillna(df["feature"])
    lo = (df["mean_delta_mse"] - df["min_member"]).clip(lower=0)
    hi = (df["max_member"] - df["mean_delta_mse"]).clip(lower=0)
    colors = np.where(df["all_members_positive"], DARK, LIGHT)
    nm = n_members if n_members is not None else int(df["n_members"].max())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(fs.WIDTH_DOUBLE, 0.5 * fs.WIDTH_DOUBLE),
        gridspec_kw={"width_ratios": [1.0, 1.0]})
    y = np.arange(len(df))
    pos = df["mean_delta_mse"] > 0
    floor = max(df.loc[pos, "mean_delta_mse"].min() / 10, 1e-7) if pos.any() else 1e-7
    vals = df["mean_delta_mse"].where(pos, np.nan)
    lo_log = np.minimum(lo, vals - floor)            # keep whisker above the axis floor
    ax1.barh(y, vals, xerr=[lo_log.fillna(0), hi.where(pos, 0)], color=colors,
             edgecolor="black", lw=0.4, error_kw=dict(ecolor="black", lw=0.8, capsize=2.5))
    neg = ~pos
    handles_extra = []
    if neg.any():
        hm, = ax1.plot(np.full(neg.sum(), floor * 1.5), y[neg.to_numpy()], "o",
                       mfc="white", mec="black", ms=4, label="Mean ΔMSE ≤ 0 (value in panel b)")
        handles_extra.append(hm)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["display"])
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(left=floor)
    ax1.set_xlabel(r"$\Delta$MSE (scaled units, log scale)")
    ax1.set_title("(a) All predictors")
    ax1.grid(axis="x", which="both", alpha=0.25, ls="--")

    dm = df[df.feature.isin(METEO)].sort_values("mean_delta_mse", ascending=False)
    y2 = np.arange(len(dm))
    lo2 = (dm["mean_delta_mse"] - dm["min_member"]).clip(lower=0) * 1e4
    hi2 = (dm["max_member"] - dm["mean_delta_mse"]).clip(lower=0) * 1e4
    ax2.barh(y2, dm["mean_delta_mse"] * 1e4, xerr=[lo2, hi2],
             color=np.where(dm["all_members_positive"], DARK, LIGHT),
             edgecolor="black", lw=0.4, error_kw=dict(ecolor="black", lw=0.8, capsize=2.5))
    ax2.set_yticks(y2)
    ax2.set_yticklabels(dm["display"])
    ax2.invert_yaxis()
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel(r"$\Delta$MSE ($\times 10^{-4}$, linear scale)")
    ax2.set_title("(b) Meteorological predictors")
    ax2.grid(axis="x", alpha=0.25, ls="--")

    fig.legend(handles=[
        Patch(facecolor=DARK, edgecolor="black", label="ΔMSE > 0 for every member"),
        Patch(facecolor=LIGHT, edgecolor="black", label="ΔMSE ≤ 0 for at least one member")]
        + handles_extra,
        loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f"Permutation feature importance, test period, lead time {h} d\n"
                 f"mean over {nm} ensemble member{'s' if nm != 1 else ''} "
                 f"(whiskers: min–max across members)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fs.save(fig, out_base)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--h", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    agg = pd.read_csv(a.csv)
    out = Path(a.out) if a.out else Path(a.csv).parent.parent / "figures" / "fig05_feature_importance"
    plot_two_panel(agg[agg.h == a.h], out, h=a.h)


if __name__ == "__main__":
    main()
