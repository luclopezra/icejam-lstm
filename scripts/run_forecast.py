"""
Forecasting script: produces ensemble streamflow forecasts from trained models.

These forecasts are the input to the downstream stochastic + Decision Tree
+ AdaBoost model of Kowshal et al. (2025). 

Usage
-----
    python -m scripts.run_forecast --run-dir outputs/run_20260601_120000 \
        --start-date 2025-04-10 --end-date 2025-04-24

Author: Luis Camilo López Rativa
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from src.utils.config import load_config
from src.utils.data_processing import (
    build_datasets,
    inverse_transform_target,
    load_raw_dataframe,
)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate ensemble forecasts from trained LSTM models."
    )
    p.add_argument("--run-dir", type=str, required=True, help="Training run dir.")
    p.add_argument(
        "--start-date",
        type=str,
        required=True,
        help="Forecast start date (YYYY-MM-DD).",
    )
    p.add_argument(
        "--end-date",
        type=str,
        required=True,
        help="Forecast end date (YYYY-MM-DD), inclusive.",
    )
    p.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Path to output CSV (default: <run-dir>/forecasts.csv).",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_dir = Path(args.run_dir)

    cfg_path = run_dir / "config_used.json"
    if not cfg_path.exists():
        cfg_path = Path("config/config.yaml")
        cfg = load_config(cfg_path)
    else:
        with open(cfg_path, "r") as f:
            cfg = json.load(f)

    df = load_raw_dataframe(cfg["paths"]["input_csv"])
    splits = build_datasets(
        df=df,
        target_col=cfg["data"]["target_col"],
        feature_cols=cfg["data"]["feature_cols"],
        train_end=cfg["data"]["train_end"],
        valid_end=cfg["data"]["valid_end"],
        window_size=cfg["model"]["window_size"],
        forecast_horizon=cfg["data"]["forecast_horizon"],
    )
   
    time_test = pd.to_datetime(splits.time_test)
    start = pd.Timestamp(args.start_date)
    end = pd.Timestamp(args.end_date)
    mask = np.asarray((time_test >= start) & (time_test <= end))
    if mask.sum() == 0:
        raise RuntimeError(
            f"No samples in test set between {args.start_date} and {args.end_date}. "
            "Check your data range and config splits."
        )
    X_window = splits.X_test[mask]
    time_window = np.asarray(time_test[mask])
    model_paths = sorted((run_dir / "models").glob("model_seed_*.keras"))
    if not model_paths:
        raise FileNotFoundError(
            f"No saved models found in {run_dir / 'models'}."
        )

    min_test_nse = 0.0 
    metrics_csv = run_dir / "metrics" / "metrics_per_seed.csv"
    excluded_seeds: set[str] = set()
    if metrics_csv.exists():
        mdf = pd.read_csv(metrics_csv)
        test_metrics = mdf[mdf["split"] == "test"]
        bad = test_metrics[test_metrics["NSE"] < min_test_nse]
        excluded_seeds = {str(int(s)) for s in bad["seed"].tolist()}
        if excluded_seeds:
            logging.warning(
                f"Excluding {len(excluded_seeds)} ensemble member(s) with "
                f"NSE_test < {min_test_nse}: seeds = {sorted(excluded_seeds)}. "
                f"These models likely converged to a degenerate solution."
            )

    kept_paths = [
        mp for mp in model_paths
        if mp.stem.replace("model_seed_", "") not in excluded_seeds
    ]
    if not kept_paths:
        raise RuntimeError(
            "All ensemble members were excluded by the quality filter. "
            "Re-train with different seeds or lower `min_test_nse`."
        )

    logging.info(
        f"Using {len(kept_paths)} of {len(model_paths)} ensemble members "
        f"(after quality filter)."
    )
    preds = []
    for mp in kept_paths:
        model = load_model(mp)
        ys = model.predict(X_window, verbose=0)
        y_orig = inverse_transform_target(ys, splits.scaler_target)
        preds.append(y_orig)
    preds = np.stack(preds, axis=0)  # (n_members, n_dates)

    out_df = pd.DataFrame({"Date": time_window})
    for i, mp in enumerate(kept_paths):
        seed = mp.stem.replace("model_seed_", "")
        out_df[f"Q_pred_seed_{seed}"] = preds[i]
    out_df["Q_pred_mean"] = np.mean(preds, axis=0)
    out_df["Q_pred_median"] = np.median(preds, axis=0)
    out_df["Q_pred_std"] = np.std(preds, axis=0, ddof=1)
    out_df["Q_pred_q05"] = np.quantile(preds, 0.05, axis=0)
    out_df["Q_pred_q95"] = np.quantile(preds, 0.95, axis=0)
    out_df["Q_pred_min"] = np.min(preds, axis=0)
    out_df["Q_pred_max"] = np.max(preds, axis=0)

    out_path = Path(args.output_csv) if args.output_csv else (run_dir / "forecasts.csv")
    out_df.to_csv(out_path, index=False)
    logging.info(f"Saved forecasts to {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
