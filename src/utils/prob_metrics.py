"""
Verification of a predictive distribution against one observation.

References
----------
Gneiting, T., Balabdaoui, F., Raftery, A.E. (2007). Probabilistic forecasts,
    calibration and sharpness. JRSS-B 69(2), 243-268.
    doi:10.1111/j.1467-9868.2007.00587.x
Gneiting, T., Raftery, A.E. (2007). Strictly proper scoring rules,
    prediction, and estimation. JASA 102(477), 359-378.
    doi:10.1198/016214506000001437
Hersbach, H. (2000). Decomposition of the continuous ranked probability
    score for ensemble prediction systems. Weather and Forecasting 15(5),
    559-570. doi:10.1175/1520-0434(2000)015<0559:DOTCRP>2.0.CO;2
"""
from __future__ import annotations

import numpy as np


def pit(sample: np.ndarray, y: float) -> float:
    """Empirical PIT value P(X <= y) (mid-rank for ties)."""
    x = np.asarray(sample, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0 or not np.isfinite(y):
        return float("nan")
    return float((np.sum(x < y) + 0.5 * np.sum(x == y)) / x.size)


def crps_sample(sample: np.ndarray, y: float) -> float:
    """Sample CRPS = E|X-y| - 0.5 E|X-X'| using the sorted-sample identity."""
    x = np.sort(np.asarray(sample, dtype=float))
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0 or not np.isfinite(y):
        return float("nan")
    term1 = np.mean(np.abs(x - y))
    # E|X-X'| = 2/n^2 * sum_i (2i - n - 1) x_(i), i = 1..n
    i = np.arange(1, n + 1)
    term2 = 2.0 * np.sum((2 * i - n - 1) * x) / (n * n)
    return float(term1 - 0.5 * term2)


def prob_exceed(sample: np.ndarray, y: float) -> float:
    """P(X >= y) from the sample."""
    x = np.asarray(sample, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0 or not np.isfinite(y):
        return float("nan")
    return float(np.mean(x >= y))
