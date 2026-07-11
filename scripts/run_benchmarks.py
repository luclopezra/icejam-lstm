"""
scripts/run_benchmarks.py

Train and evaluate baseline forecasting models for comparison with the
LSTM ensemble. 

Usage
-----
    python -m scripts.run_benchmarks --config config/config.yaml \\
        [--output-dir outputs/benchmarks_<timestamp>]

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.utils.config import load_config
from src.utils.data_processing import load_raw_dataframe
from src.utils.metrics import compute_all_metrics
from src.utils.reproducibility import set_global_seed

logger = logging.getLogger("benchmarks")


@dataclass
class TabularSplits:
    """Container for tabular (2-D) train/valid/test arrays."""
    X_train: np.ndarray
    y_train: np.ndarray
    time_train: pd.DatetimeIndex
    X_valid: np.ndarray
    y_valid: np.ndarray
    time_valid: pd.DatetimeIndex
    X_test: np.ndarray
    y_test: np.ndarray
    time_test: pd.DatetimeIndex
    feature_names: list
    target_idx_in_features: int


def build_tabular_splits(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    train_end: str,
    valid_end: str,
    forecast_horizon: int = 1,
) -> TabularSplits:
    """
    Build tabular (2-D) splits matching the LSTM's temporal partition.
    """
    cols = feature_cols + [target_col]
    if target_col in feature_cols:
        cols = list(feature_cols)  
        target_idx = feature_cols.index(target_col)
    else:
        target_idx = len(cols) - 1

    df = df[cols].sort_index().copy()

    # Build X and shifted y
    X_all = df[cols].values.astype(float)
    y_target = df[target_col].values.astype(float)

    # y[i] is the target at time t_i + h days
    y_shifted = np.full_like(y_target, np.nan)
    if forecast_horizon > 0:
        y_shifted[:-forecast_horizon] = y_target[forecast_horizon:]
    else:
        y_shifted = y_target.copy()

    times = df.index

    # Drop NaNs 
    valid = ~np.isnan(y_shifted) & ~np.any(np.isnan(X_all), axis=1)
    X_all = X_all[valid]
    y_shifted = y_shifted[valid]
    times = times[valid]

    # Temporal splits 
    train_end_dt = pd.Timestamp(train_end)
    valid_end_dt = pd.Timestamp(valid_end)

    target_times = times + pd.Timedelta(days=forecast_horizon)

    mask_train = target_times <= train_end_dt
    mask_valid = (target_times > train_end_dt) & (target_times <= valid_end_dt)
    mask_test = target_times > valid_end_dt

    splits = TabularSplits(
        X_train=X_all[mask_train],
        y_train=y_shifted[mask_train],
        time_train=target_times[mask_train],
        X_valid=X_all[mask_valid],
        y_valid=y_shifted[mask_valid],
        time_valid=target_times[mask_valid],
        X_test=X_all[mask_test],
        y_test=y_shifted[mask_test],
        time_test=target_times[mask_test],
        feature_names=cols,
        target_idx_in_features=target_idx,
    )
    logger.info(
        f"Tabular splits — train: {splits.X_train.shape}, "
        f"valid: {splits.X_valid.shape}, test: {splits.X_test.shape}"
    )
    logger.info(f"Feature columns: {cols}")
    logger.info(f"Target column index in features: {target_idx} ({target_col})")
    return splits


# --------------------------------------------------------------------------
# Baseline models
# --------------------------------------------------------------------------

def predict_persistence(splits: TabularSplits) -> Dict[str, np.ndarray]:
    """
    Persistence baseline: Q_FM(t+h) = Q_FM(t).
    """
    idx = splits.target_idx_in_features
    return {
        "train": splits.X_train[:, idx],
        "valid": splits.X_valid[:, idx],
        "test":  splits.X_test[:, idx],
    }


def fit_predict_mlr(splits: TabularSplits) -> tuple[Dict[str, np.ndarray], LinearRegression]:
    """Multiple Linear Regression on all predictors."""
    model = LinearRegression()
    model.fit(splits.X_train, splits.y_train)
    preds = {
        "train": model.predict(splits.X_train),
        "valid": model.predict(splits.X_valid),
        "test":  model.predict(splits.X_test),
    }
    return preds, model


def fit_predict_random_forest(
    splits: TabularSplits,
    n_estimators: int = 200,
    max_depth: int | None = 20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[Dict[str, np.ndarray], RandomForestRegressor]:
    """Random Forest on all predictors."""
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(splits.X_train, splits.y_train)
    preds = {
        "train": model.predict(splits.X_train),
        "valid": model.predict(splits.X_valid),
        "test":  model.predict(splits.X_test),
    }
    return preds, model


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(),
        ],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train and evaluate baseline models (Table 4)."
    )
    p.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to the same YAML config used for LSTM training.",
    )
    p.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory. Default: outputs/benchmarks_<timestamp>.",
    )
    p.add_argument(
        "--rf-trees", type=int, default=200,
        help="Number of trees in the Random Forest (default 200).",
    )
    p.add_argument(
        "--rf-max-depth", type=int, default=20,
        help="Max depth of RF trees (default 20).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out = Path(args.output_dir or
               f"outputs/benchmarks_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)

    setup_logging(out / "benchmarks.log")
    logger.info(f"Output directory: {out}")

    set_global_seed(cfg.get("ensemble", {}).get("base_seed", 42))

    # 1. Load data and build tabular splits matching the LSTM partition
    df = load_raw_dataframe(cfg["paths"]["input_csv"])
    splits = build_tabular_splits(
        df=df,
        target_col=cfg["data"]["target_col"],
        feature_cols=cfg["data"]["feature_cols"],
        train_end=cfg["data"]["train_end"],
        valid_end=cfg["data"]["valid_end"],
        forecast_horizon=cfg["data"]["forecast_horizon"],
    )

    # 2. Fit / evaluate each baseline
    all_preds: Dict[str, Dict[str, np.ndarray]] = {}
    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    logger.info("=" * 70)
    logger.info("Fitting Persistence baseline...")
    p_preds = predict_persistence(splits)
    all_preds["Persistence"] = p_preds
    results["Persistence"] = {
        sp: compute_all_metrics(getattr(splits, f"y_{sp}"), p_preds[sp])
        for sp in ("train", "valid", "test")
    }

    logger.info("=" * 70)
    logger.info("Fitting Multiple Linear Regression...")
    mlr_preds, mlr_model = fit_predict_mlr(splits)
    all_preds["MLR"] = mlr_preds
    results["MLR"] = {
        sp: compute_all_metrics(getattr(splits, f"y_{sp}"), mlr_preds[sp])
        for sp in ("train", "valid", "test")
    }

    logger.info("=" * 70)
    logger.info(
        f"Fitting Random Forest (n_estimators={args.rf_trees}, "
        f"max_depth={args.rf_max_depth})..."
    )
    rf_preds, rf_model = fit_predict_random_forest(
        splits,
        n_estimators=args.rf_trees,
        max_depth=args.rf_max_depth,
        random_state=cfg.get("ensemble", {}).get("base_seed", 42),
    )
    all_preds["RandomForest"] = rf_preds
    results["RandomForest"] = {
        sp: compute_all_metrics(getattr(splits, f"y_{sp}"), rf_preds[sp])
        for sp in ("train", "valid", "test")
    }

    # 3. Save JSON
    with open(out / "benchmark_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    logger.info(f"Saved benchmark_metrics.json")

    # 4. Save summary CSV (one row per model x split)
    rows = []
    for model_name, by_split in results.items():
        for split, m in by_split.items():
            rows.append({"model": model_name, "split": split, **m})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "benchmark_summary.csv", index=False)
    logger.info(f"Saved benchmark_summary.csv")

    # 5. Test split only
    test_rows = summary[summary["split"] == "test"].copy()
    table4 = test_rows[
        ["model", "NSE", "KGE", "RMSE_m3s", "PBIAS_pct", "NSE_high_flow_q95"]
    ].copy()
    table4.columns = ["Model", "NSE", "KGE", "RMSE [m³/s]",
                      "PBIAS [%]", "NSE_q95"]
    for c in table4.columns[1:]:
        table4[c] = table4[c].astype(float).round(3)
    table4.to_csv(out / "benchmark_table4.csv", index=False)
    logger.info(f"Saved benchmark_table4.csv")
    logger.info("\n" + table4.to_string(index=False))

    # 6. Save predictions for plotting and later comparison
    for model_name, by_split in all_preds.items():
        for split, p in by_split.items():
            time_col = getattr(splits, f"time_{split}")
            y_obs = getattr(splits, f"y_{split}")
            pred_df = pd.DataFrame({
                "Date": time_col,
                "Q_obs": y_obs,
                "Q_sim": p,
                "residual": p - y_obs,
            })
            fn = out / "predictions" / f"{model_name}_{split}.csv"
            pred_df.to_csv(fn, index=False)
    logger.info("Saved per-model per-split predictions in predictions/")

    # 7. Brief textual summary printed to console
    logger.info("=" * 70)
    logger.info("BENCHMARK SUMMARY (test split)")
    logger.info("=" * 70)
    for model_name in ["Persistence", "MLR", "RandomForest"]:
        m = results[model_name]["test"]
        logger.info(
            f"  {model_name:14s}  "
            f"NSE = {m['NSE']:6.3f}   "
            f"KGE = {m['KGE']:6.3f}   "
            f"RMSE = {m['RMSE_m3s']:7.1f} m³/s   "
            f"PBIAS = {m['PBIAS_pct']:6.1f}%"
        )
    logger.info(f"\nAll outputs written to: {out}")


if __name__ == "__main__":
    main()
