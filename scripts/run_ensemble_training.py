"""
Main training script for the ensemble LSTM streamflow forecasting model.

Usage
-----
From the project root:

    python -m scripts.run_ensemble_training --config config/config.yaml

All outputs are written under ``outputs/<run_name>/``.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Project imports
from src.utils.config import load_config
from src.utils.data_processing import build_datasets, load_raw_dataframe
from src.utils.reproducibility import get_seed_list
from src.training.ensemble import (
    TrainingConfig,
    save_ensemble_results,
    train_ensemble,
)
from src.evaluation.plotting import (
    plot_breakup_zoom,
    plot_hydrograph,
    plot_residuals,
    plot_scatter_one_to_one,
    plot_training_history,
)
from src.evaluation.feature_importance import permutation_importance


def setup_logging(log_path: Path) -> None:
    """Configure logging to both file and console."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(),
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ensemble LSTM for ice-jam streamflow forecasting."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run identifier; defaults to timestamp.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = Path(cfg["paths"]["output_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    (output_dir / "metrics").mkdir(exist_ok=True)

    setup_logging(output_dir / "run.log")
    logger = logging.getLogger("main")
    logger.info(f"Run name: {run_name}")
    logger.info(f"Output directory: {output_dir}")

    with open(output_dir / "config_used.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    # ---- Data ----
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

    # ---- Training config ----
    train_cfg = TrainingConfig(
        window_size=cfg["model"]["window_size"],
        lstm_units=tuple(cfg["model"]["lstm_units"]),
        dropout_rates=tuple(cfg["model"]["dropout_rates"]),
        dense_units=tuple(cfg["model"].get("dense_units", [])),
        learning_rate=cfg["model"]["learning_rate"],
        epochs=cfg["training"]["epochs"],
        batch_size=cfg["training"]["batch_size"],
        patience_early_stop=cfg["training"]["patience_early_stop"],
        patience_lr=cfg["training"]["patience_lr"],
        lr_factor=cfg["training"]["lr_factor"],
        output_activation=cfg["model"].get("output_activation", "relu"),
        loss=cfg["model"].get("loss", "mse"),
    )

    # ---- Seeds ----
    seeds = get_seed_list(
        n_seeds=cfg["ensemble"]["n_members"],
        base_seed=cfg["ensemble"]["base_seed"],
    )
    logger.info(f"Ensemble seeds: {seeds}")

    # ---- Train ----
    members, predictions = train_ensemble(
        splits=splits,
        cfg=train_cfg,
        seeds=seeds,
        output_dir=output_dir / "models",
    )

    # ---- Save metrics ----
    save_ensemble_results(members, output_dir / "metrics")

    # ---- Plots ----
    # Convert scaled observations back to original units (once)
    from src.utils.data_processing import inverse_transform_target

    y_train_obs = inverse_transform_target(splits.y_train, splits.scaler_target)
    y_valid_obs = inverse_transform_target(splits.y_valid, splits.scaler_target)
    y_test_obs = inverse_transform_target(splits.y_test, splits.scaler_target)

    # Hydrographs (full split) with ensemble envelope
    plot_hydrograph(
        time=splits.time_train,
        obs=y_train_obs,
        sim_ensemble=predictions["y_pred_train"],
        title=f"Training period hydrograph (n={len(seeds)} ensemble)",
        out_path=output_dir / "figures" / "hydrograph_train.png",
    )
    plot_hydrograph(
        time=splits.time_valid,
        obs=y_valid_obs,
        sim_ensemble=predictions["y_pred_valid"],
        title=f"Validation period hydrograph (n={len(seeds)} ensemble)",
        out_path=output_dir / "figures" / "hydrograph_valid.png",
        date_fmt="%Y",
    )
    plot_hydrograph(
        time=splits.time_test,
        obs=y_test_obs,
        sim_ensemble=predictions["y_pred_test"],
        title=f"Testing period hydrograph (n={len(seeds)} ensemble)",
        out_path=output_dir / "figures" / "hydrograph_test.png",
        date_fmt="%Y-%m",
    )

    # Scatter 1:1 (ensemble mean)
    mean_test = np.mean(predictions["y_pred_test"], axis=0)
    plot_scatter_one_to_one(
        obs=y_test_obs,
        sim=mean_test,
        title="Test period: Q_obs vs Q_sim (ensemble mean)",
        out_path=output_dir / "figures" / "scatter_test.png",
    )

    # Residuals
    plot_residuals(
        time=splits.time_test,
        obs=y_test_obs,
        sim=mean_test,
        title="Test period residuals",
        out_path=output_dir / "figures" / "residuals_test.png",
    )

    # Breakup-window zoom for years of interest (configurable)
    breakup_years = cfg.get("evaluation", {}).get(
        "breakup_zoom_years", [2020, 2023, 2024, 2025]
    )
    test_years = pd.to_datetime(splits.time_test).year.unique().tolist()
    breakup_years = [y for y in breakup_years if y in test_years]
    if breakup_years:
        plot_breakup_zoom(
            time=splits.time_test,
            obs=y_test_obs,
            sim_ensemble=predictions["y_pred_test"],
            years=breakup_years,
            out_path=output_dir / "figures" / "hydrograph_breakup_zoom.png",
        )

    # Training history 
    plot_training_history(
        history=members[0].history,
        title=f"Training history (seed={members[0].seed})",
        out_path=output_dir / "figures" / "training_history.png",
    )

    # Feature importance 
    if cfg.get("evaluation", {}).get("run_feature_importance", True):
        from tensorflow.keras.models import load_model

        first_member_path = members[0].weights_path
        model = load_model(first_member_path)
        fi_df = permutation_importance(
            model=model,
            X=splits.X_test,
            y=splits.y_test,
            feature_names=splits.feature_names,
            n_repeats=cfg.get("evaluation", {}).get("fi_repeats", 10),
            seed=cfg["ensemble"]["base_seed"],
        )
        fi_df.to_csv(output_dir / "metrics" / "feature_importance.csv", index=False)
        logger.info(f"Feature importance saved:\n{fi_df.to_string(index=False)}")

    logger.info("Done. All outputs under: %s", output_dir)


if __name__ == "__main__":
    main()
