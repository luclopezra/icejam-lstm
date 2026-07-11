"""
Data loading and preprocessing utilities.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


@dataclass
class DataSplits:
    """
    Container for processed train/val/test arrays and associated time stamps.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    time_train: np.ndarray

    X_valid: np.ndarray
    y_valid: np.ndarray
    time_valid: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray
    time_test: np.ndarray

    feature_names: list[str]
    target_name: str
    scaler_target: MinMaxScaler
    scaler_features: MinMaxScaler


def load_raw_dataframe(input_csv: Path | str) -> pd.DataFrame:
    """
    Load the raw CSV produced from HYDAT + ERA5 sources.

    The CSV must contain the columns ``Year``, ``Month``, ``Day``, the
    target streamflow column, plus all predictor columns.
    """
    df = pd.read_csv(input_csv)
    required = {"Year", "Month", "Day"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Input CSV must contain columns {required}; got {set(df.columns)}"
        )

    df.index = pd.to_datetime(df[["Year", "Month", "Day"]])
    df = df.drop(columns=["Year", "Month", "Day"])
    logger.info(
        f"Loaded data from {input_csv}: "
        f"{df.shape[0]} rows, {df.shape[1]} columns, "
        f"range {df.index.min().date()} -> {df.index.max().date()}"
    )
    return df


def _extract_windows_vectorized(
    array: np.ndarray, sub_window_size: int
) -> np.ndarray:
    """
    Build sliding-window views of a 2-D array.
    """
    max_time = array.shape[0]
    if max_time <= sub_window_size:
        raise ValueError(
            f"Time series length ({max_time}) must exceed window size "
            f"({sub_window_size})."
        )
    sub_windows = (
        np.expand_dims(np.arange(sub_window_size), 0)
        + np.expand_dims(np.arange(max_time - sub_window_size), 0).T
    )
    return array[sub_windows]


def build_datasets(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    train_end: str,
    valid_end: str,
    window_size: int = 365,
    forecast_horizon: int = 1,
) -> DataSplits:
    """
    Build (X, y) tensors for train, validation and test splits.

    """

    cols = [target_col] + feature_cols
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from dataframe: {missing}")
    df = df[cols].copy()

    time = df.index.values

    # Split indices
    idx_train = int(np.where(time == np.datetime64(train_end))[0][0])
    idx_valid = int(np.where(time == np.datetime64(valid_end))[0][0])
    logger.info(
        f"Split indices: train_end_idx={idx_train} ({train_end}), "
        f"valid_end_idx={idx_valid} ({valid_end})"
    )

    # Scale using training-period statistics only (to avoid leakage)
    arr = df.values.astype(float)

    scaler_target = MinMaxScaler()
    scaler_target.fit(arr[:idx_train, 0].reshape(-1, 1))
    arr[:, 0] = np.squeeze(scaler_target.transform(arr[:, 0].reshape(-1, 1)))

    scaler_features = MinMaxScaler()
    scaler_features.fit(arr[:idx_train, 1:])
    arr[:, 1:] = scaler_features.transform(arr[:, 1:])

    # Build windows over the full series, then slice splits.

    windows = _extract_windows_vectorized(arr, sub_window_size=window_size)
    
    n_windows = windows.shape[0]
    valid_target_idx = window_size - 1 + forecast_horizon

    last_valid = n_windows - forecast_horizon
    windows = windows[:last_valid]
    targets = arr[valid_target_idx : valid_target_idx + windows.shape[0], 0]
    time_aligned = time[valid_target_idx : valid_target_idx + windows.shape[0]]
    
    X = np.delete(windows, 0, axis=2)
    y = targets

    nan_y = np.isnan(y)
    nan_X = np.any(np.any(np.isnan(X), axis=2), axis=1)
    keep = ~(nan_y | nan_X)
    X, y, time_aligned = X[keep], y[keep], time_aligned[keep]

    train_end_dt = np.datetime64(train_end)
    valid_end_dt = np.datetime64(valid_end)

    train_mask = time_aligned <= train_end_dt
    valid_mask = (time_aligned > train_end_dt) & (time_aligned <= valid_end_dt)
    test_mask = time_aligned > valid_end_dt

    splits = DataSplits(
        X_train=X[train_mask],
        y_train=y[train_mask],
        time_train=time_aligned[train_mask],
        X_valid=X[valid_mask],
        y_valid=y[valid_mask],
        time_valid=time_aligned[valid_mask],
        X_test=X[test_mask],
        y_test=y[test_mask],
        time_test=time_aligned[test_mask],
        feature_names=feature_cols,
        target_name=target_col,
        scaler_target=scaler_target,
        scaler_features=scaler_features,
    )

    logger.info(
        f"Dataset shapes -> train: {splits.X_train.shape}, "
        f"valid: {splits.X_valid.shape}, test: {splits.X_test.shape}"
    )
    logger.info(
        f"Forecast horizon: {forecast_horizon} day(s); "
        f"window size: {window_size} days."
    )
    return splits


def inverse_transform_target(
    y_scaled: np.ndarray, scaler_target: MinMaxScaler
) -> np.ndarray:
    """Convert scaled predictions back to original discharge units."""
    return np.squeeze(scaler_target.inverse_transform(y_scaled.reshape(-1, 1)))
