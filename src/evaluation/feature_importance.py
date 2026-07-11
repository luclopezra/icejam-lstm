"""
Permutation-based feature importance with statistical robustness.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

logger = logging.getLogger(__name__)


def permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """
     Parameters

    """
    rng = np.random.default_rng(seed)
    baseline_pred = model.predict(X, verbose=0)
    baseline = mean_squared_error(y, baseline_pred)

    n_features = X.shape[2]
    if len(feature_names) != n_features:
        raise ValueError(
            f"Length of feature_names ({len(feature_names)}) "
            f"does not match X.shape[2] ({n_features})"
        )

    rows = []
    for f_idx, fname in enumerate(feature_names):
        deltas = np.zeros(n_repeats)
        for r in range(n_repeats):
            X_perm = X.copy()
            
            shuffled = X_perm[:, :, f_idx].copy().ravel()
            rng.shuffle(shuffled)
            X_perm[:, :, f_idx] = shuffled.reshape(X_perm.shape[:2])
            mse_p = mean_squared_error(y, model.predict(X_perm, verbose=0))
            deltas[r] = mse_p - baseline

        rows.append(
            {
                "feature": fname,
                "mean_delta_mse": float(np.mean(deltas)),
                "std_delta_mse": float(np.std(deltas, ddof=1)) if n_repeats > 1 else 0.0,
                "min_delta_mse": float(np.min(deltas)),
                "max_delta_mse": float(np.max(deltas)),
                "baseline_mse": float(baseline),
                "n_repeats": n_repeats,
            }
        )
        logger.info(
            f"Feature {fname}: Delta MSE = "
            f"{rows[-1]['mean_delta_mse']:.5f} +/- "
            f"{rows[-1]['std_delta_mse']:.5f}"
        )

    df = pd.DataFrame(rows).sort_values("mean_delta_mse", ascending=False)
    return df.reset_index(drop=True)
