"""
Ensemble training and evaluation.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.models.lstm_model import build_lstm_model, get_callbacks
from src.utils.data_processing import DataSplits, inverse_transform_target
from src.utils.metrics import (
    aggregate_ensemble_metrics,
    compute_all_metrics,
)
from src.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """All training hyperparameters in one structure (config-driven)."""

    window_size: int = 365
    lstm_units: tuple = (20, 20)
    dropout_rates: tuple = (0.1, 0.0)
    dense_units: tuple = ()
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 512
    patience_early_stop: int = 20
    patience_lr: int = 4
    lr_factor: float = 0.7
    output_activation: str = "relu"
    loss: str = "mse"


@dataclass
class EnsembleMember:
    """Output of a single ensemble member."""

    seed: int
    train_metrics: Dict[str, float]
    valid_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    history: Dict[str, list]
    weights_path: str


def _predict_inverse(model, X, scaler_target) -> np.ndarray:
    """Run model and convert back to original units."""
    y_scaled = model.predict(X, verbose=0)
    return inverse_transform_target(y_scaled, scaler_target)


def train_single_member(
    splits: DataSplits,
    cfg: TrainingConfig,
    seed: int,
    output_dir: Path,
) -> tuple[EnsembleMember, np.ndarray, np.ndarray, np.ndarray]:
    """
    Train one LSTM with a specific seed and return its metrics + predictions
    (in original units) for train, validation and test sets.
    """
    set_global_seed(seed)

    n_features = splits.X_train.shape[2]
    model = build_lstm_model(
        window_size=cfg.window_size,
        n_features=n_features,
        lstm_units=cfg.lstm_units,
        dropout_rates=cfg.dropout_rates,
        dense_units=cfg.dense_units,
        learning_rate=cfg.learning_rate,
        output_activation=cfg.output_activation,
        loss=cfg.loss,
    )

    weights_path = output_dir / f"model_seed_{seed}.keras"
    callbacks = get_callbacks(
        patience_early_stop=cfg.patience_early_stop,
        patience_lr=cfg.patience_lr,
        lr_factor=cfg.lr_factor,
        checkpoint_path=str(weights_path),
    )

    logger.info(f"[seed={seed}] Starting training...")
    history = model.fit(
        splits.X_train,
        splits.y_train,
        validation_data=(splits.X_valid, splits.y_valid),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    # Predictions and inverse-scale
    y_pred_train = _predict_inverse(model, splits.X_train, splits.scaler_target)
    y_pred_valid = _predict_inverse(model, splits.X_valid, splits.scaler_target)
    y_pred_test = _predict_inverse(model, splits.X_test, splits.scaler_target)

    y_train_orig = inverse_transform_target(splits.y_train, splits.scaler_target)
    y_valid_orig = inverse_transform_target(splits.y_valid, splits.scaler_target)
    y_test_orig = inverse_transform_target(splits.y_test, splits.scaler_target)

    train_metrics = compute_all_metrics(y_train_orig, y_pred_train)
    valid_metrics = compute_all_metrics(y_valid_orig, y_pred_valid)
    test_metrics = compute_all_metrics(y_test_orig, y_pred_test)

    logger.info(
        f"[seed={seed}] Train NSE={train_metrics['NSE']:.3f}, "
        f"Valid NSE={valid_metrics['NSE']:.3f}, "
        f"Test NSE={test_metrics['NSE']:.3f}"
    )

    member = EnsembleMember(
        seed=seed,
        train_metrics=train_metrics,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        history={k: [float(v) for v in vv] for k, vv in history.history.items()},
        weights_path=str(weights_path),
    )
    return member, y_pred_train, y_pred_valid, y_pred_test


def train_ensemble(
    splits: DataSplits,
    cfg: TrainingConfig,
    seeds: List[int],
    output_dir: Path,
) -> tuple[List[EnsembleMember], Dict[str, np.ndarray]]:
    """
    Train N LSTMs with N different seeds and aggregate their predictions.

    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    members: List[EnsembleMember] = []
    preds_train, preds_valid, preds_test = [], [], []

    for i, seed in enumerate(seeds):
        logger.info(f"=== Ensemble member {i+1}/{len(seeds)} (seed={seed}) ===")
        member, p_tr, p_va, p_te = train_single_member(
            splits, cfg, seed, output_dir
        )
        members.append(member)
        preds_train.append(p_tr)
        preds_valid.append(p_va)
        preds_test.append(p_te)

    predictions = {
        "y_pred_train": np.stack(preds_train, axis=0),
        "y_pred_valid": np.stack(preds_valid, axis=0),
        "y_pred_test": np.stack(preds_test, axis=0),
    }
    return members, predictions


def save_ensemble_results(
    members: List[EnsembleMember],
    output_dir: Path,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Persist ensemble metrics to disk in both raw (per-seed) and aggregated
    (mean ± std) forms. Returns the aggregated summary.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for m in members:
        for split, mtr in [
            ("train", m.train_metrics),
            ("valid", m.valid_metrics),
            ("test", m.test_metrics),
        ]:
            row = {"seed": m.seed, "split": split, **mtr}
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "metrics_per_seed.csv", index=False)
    logger.info(f"Saved per-seed metrics to {output_dir/'metrics_per_seed.csv'}")

    aggregated = {
        "train": aggregate_ensemble_metrics([m.train_metrics for m in members]),
        "valid": aggregate_ensemble_metrics([m.valid_metrics for m in members]),
        "test": aggregate_ensemble_metrics([m.test_metrics for m in members]),
    }
    with open(output_dir / "metrics_aggregated.json", "w") as f:
        json.dump(aggregated, f, indent=2)
    logger.info(
        f"Saved aggregated metrics to {output_dir/'metrics_aggregated.json'}"
    )

    # Print summary table to log
    summary_rows = []
    for split, agg in aggregated.items():
        for metric, stats in agg.items():
            summary_rows.append(
                {
                    "split": split,
                    "metric": metric,
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "min": stats["min"],
                    "max": stats["max"],
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    logger.info("\n" + summary_df.to_string(index=False))

    return aggregated
