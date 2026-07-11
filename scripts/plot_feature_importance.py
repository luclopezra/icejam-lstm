"""
scripts/plot_feature_importance.py

Usage
-----
    python -m scripts.plot_feature_importance \\
        --csv outputs/run_YYYYMMDD_HHMMSS/feature_importance.csv \\
        [--out outputs/run_YYYYMMDD_HHMMSS/figures/feature_importance.png]

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger("plot_feature_importance")


# Display names for the predictor variables 
DISPLAY_NAMES = {
    "Qobs_athabasca":  "Q  Athabasca (07BE001)",
    "Qobs_clearwater": "Q  Clearwater (07DC001)",
    "Qobs_fortmcmurray": "Q  Fort McMurray",
    "t2m":             "T₂ₘ (air temperature)",
    "d2m":             "T_d  (dewpoint)",
    "tsn":             "T_snow (snow temperature)",
    "sd":              "SD  (snow depth)",
    "sp":              "P_s (surface pressure)",
    "u10":             "u₁₀ (zonal wind)",
    "v10":             "v₁₀ (meridional wind)",
    "cddm":            "CDDM (cum. melt deg.-days)",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot LSTM permutation feature importance."
    )
    p.add_argument("--csv", type=str, required=True,
                   help="Path to feature_importance.csv")
    p.add_argument("--out", type=str, default=None,
                   help="Output PNG path. Default: <csv-dir>/feature_importance.png")
    p.add_argument("--dpi", type=int, default=200,
                   help="Output resolution (default 200 dpi)")
    return p.parse_args()


def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    """Load CSV, add display names and significance flag, sort by mean ΔMSE."""
    df = pd.read_csv(csv_path)
    required = {"feature", "mean_delta_mse", "std_delta_mse"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df["display"] = df["feature"].map(DISPLAY_NAMES).fillna(df["feature"])

    df["significant"] = df["mean_delta_mse"].abs() > df["std_delta_mse"]
    df["positive_significant"] = (
        df["mean_delta_mse"] > df["std_delta_mse"]
    )

    df = df.sort_values("mean_delta_mse", ascending=False).reset_index(drop=True)
    return df


def plot_two_panel(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    """
    Build a two-panel figure:
        Left  — all features, log-x axis
        Right — meteorology only (zoom), linear-x axis
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 6), width_ratios=[1.0, 1.1], layout="constrained"
    )


    df_full = df.copy()
   
    df_full["plot_value"] = df_full["mean_delta_mse"].clip(lower=1e-7)
    colors = np.where(
        df_full["positive_significant"], "#1f4e79", "#a6a6a6"
    )
    y_pos = np.arange(len(df_full))
    ax1.barh(
        y_pos,
        df_full["plot_value"],
        xerr=df_full["std_delta_mse"],
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        error_kw=dict(ecolor="black", lw=1.0, capsize=3, alpha=0.7),
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_full["display"], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlabel(r"$\Delta$MSE (log scale)", fontsize=11)
    ax1.set_title("(a) All predictors", fontsize=11, fontweight="bold")
    ax1.axvline(0, color="black", linewidth=0.8, alpha=0.4)
    ax1.grid(axis="x", which="both", alpha=0.25, linestyle="--")
    ax1.set_axisbelow(True)

    meteo_keys = ["t2m", "d2m", "tsn", "sd", "sp", "u10", "v10", "cddm"]
    df_meteo = df[df["feature"].isin(meteo_keys)].copy()
    df_meteo = df_meteo.sort_values("mean_delta_mse", ascending=False).reset_index(drop=True)

    scale = 1e4
    df_meteo["value_scaled"] = df_meteo["mean_delta_mse"] * scale
    df_meteo["err_scaled"]   = df_meteo["std_delta_mse"] * scale

    colors_meteo = np.where(
        df_meteo["positive_significant"], "#1f4e79", "#a6a6a6"
    )
    y_pos = np.arange(len(df_meteo))
    ax2.barh(
        y_pos,
        df_meteo["value_scaled"],
        xerr=df_meteo["err_scaled"],
        color=colors_meteo,
        edgecolor="black",
        linewidth=0.5,
        error_kw=dict(ecolor="black", lw=1.0, capsize=3, alpha=0.7),
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(df_meteo["display"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"$\Delta$MSE  ($\times 10^{-4}$, linear scale)", fontsize=11)
    ax2.set_title("(b) Meteorological predictors — zoomed", fontsize=11, fontweight="bold")
    ax2.axvline(0, color="black", linewidth=0.8, alpha=0.4)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.set_axisbelow(True)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1f4e79", edgecolor="black",
              label=r"Statistically significant ($|\mu| > 1 \sigma$)"),
        Patch(facecolor="#a6a6a6", edgecolor="black",
              label="Not distinguishable from zero"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=2, fontsize=10,
        bbox_to_anchor=(0.5, -0.04), frameon=False,
    )

    fig.suptitle(
        "Permutation feature importance — test split (mean ± 1 std over 10 repeats)",
        fontsize=12.5, fontweight="bold",
    )

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved feature-importance figure -> {out_path}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    args = parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    out_path = Path(args.out) if args.out else csv_path.parent / "feature_importance.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(csv_path)
    logger.info(f"Loaded {len(df)} features from {csv_path}")
    logger.info(
        f"Significant features (positive, > 1σ): "
        f"{df[df.positive_significant]['feature'].tolist()}"
    )

    plot_two_panel(df, out_path, dpi=args.dpi)
    logger.info(f"DONE — output at: {out_path}")


if __name__ == "__main__":
    main()
