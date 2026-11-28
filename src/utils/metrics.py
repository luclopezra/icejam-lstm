"""
Hydrological performance metrics.

This module implements a comprehensive set of metrics to evaluate streamflow
predictions. 

References
----------
Nash, J.E., Sutcliffe, J.V. (1970). River flow forecasting through
    conceptual models part I - A discussion of principles. Journal of
    Hydrology 10(3), 282-290. doi:10.1016/0022-1694(70)90255-6
Gupta, H.V., Kling, H., Yilmaz, K.K., Martinez, G.F. (2009).
    Decomposition of the mean squared error and NSE performance criteria.
    Journal of Hydrology 377(1-2), 80-91. doi:10.1016/j.jhydrol.2009.08.003
Kling, H., Fuchs, M., Paulin, M. (2012). Runoff conditions in the upper
    Danube basin under an ensemble of climate change scenarios. Journal of
    Hydrology 424-425, 264-277. doi:10.1016/j.jhydrol.2012.01.011
Moriasi, D.N. et al. (2007). Model evaluation guidelines for systematic
    quantification of accuracy in watershed simulations. Transactions of the
    ASABE 50(3), 885-900. doi:10.13031/2013.23153

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _drop_nans(obs: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    mask = ~(np.isnan(obs) | np.isnan(sim))
    return obs[mask], sim[mask]


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Modified Kling-Gupta Efficiency KGE' (Kling et al., 2012; Gupta et al.,
    2009): KGE' = 1 - sqrt((r-1)^2 + (beta-1)^2 + (gamma-1)^2), with r the
    Pearson correlation, beta = mean(sim)/mean(obs) and
    gamma = CV(sim)/CV(obs). Perfect score: 1.0.
    """
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0:
        return np.nan

    r = np.corrcoef(sim, obs)[0, 1]
    beta = np.mean(sim) / np.mean(obs)
    gamma = (np.std(sim) / np.mean(sim)) / (np.std(obs) / np.mean(obs))

    return 1.0 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Nash-Sutcliffe Efficiency. Perfect score: 1.0. Negative values mean the
    mean of observations is a better predictor than the model.
    """
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0:
        return np.nan
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom == 0:
        return np.nan
    return 1.0 - np.sum((obs - sim) ** 2) / denom


def rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Root Mean Squared Error in original discharge units (m^3/s)."""
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0:
        return np.nan
    return float(np.sqrt(np.mean((obs - sim) ** 2)))


def mae(obs: np.ndarray, sim: np.ndarray) -> float:
    """Mean Absolute Error in original discharge units (m^3/s)."""
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0:
        return np.nan
    return float(np.mean(np.abs(obs - sim)))


def pbias(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Percent bias PBIAS = 100 * sum(obs - sim) / sum(obs) (Moriasi et al.,
    2007). Positive values indicate underestimation, negative values
    overestimation. Optimal: 0 %.
    """
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0 or np.sum(obs) == 0:
        return np.nan
    return float(100.0 * np.sum(obs - sim) / np.sum(obs))


def peak_flow_error(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Relative error of the maximum of the evaluated period (%):
    100 * (max(sim) - max(obs)) / max(obs). 
    """
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0 or np.max(obs) == 0:
        return np.nan
    return float(100.0 * (np.max(sim) - np.max(obs)) / np.max(obs))


def high_flow_nse(
    obs: np.ndarray, sim: np.ndarray, quantile: float = 0.95,
    threshold: float | None = None,
) -> float:
    """
    NSE restricted to days with obs >= threshold. 
    """
    obs, sim = _drop_nans(obs, sim)
    if len(obs) == 0:
        return np.nan
    if threshold is None:
        threshold = np.quantile(obs, quantile)
    mask = obs >= threshold
    if mask.sum() < 2:
        return np.nan
    return nse(obs[mask], sim[mask])


def compute_all_metrics(obs: np.ndarray, sim: np.ndarray,
                        q95_threshold: float | None = None) -> Dict[str, float]:
    """
    Compute all metrics in one call. ``q95_threshold``: fixed high-flow
    threshold for NSE_q95. 
    """
    return {
        "NSE": nse(obs, sim),
        "KGE_prime": kge(obs, sim),
        "RMSE_m3s": rmse(obs, sim),
        "MAE_m3s": mae(obs, sim),
        "PBIAS_pct": pbias(obs, sim),
        "Peak_Flow_Error_pct": peak_flow_error(obs, sim),
        "NSE_high_flow_q95": high_flow_nse(obs, sim, quantile=0.95,
                                           threshold=q95_threshold),
    }


def aggregate_ensemble_metrics(
    metrics_list: list[Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """
    Aggregate metrics across an ensemble of model runs.

    For each metric, returns mean, standard deviation, min, max. This is the
    reporting standard used here because single-seed results of neural
    networks can differ substantially (Reimers and Gurevych, 2017;
    Bouthillier et al., 2021); Kratzert et al. (2019) average n = 8 seeds.

    Parameters
    ----------
    metrics_list : list of dict
        Each element is the metrics dict for one ensemble member.

    Returns
    -------
    dict
        Nested dict: {metric_name: {"mean": ..., "std": ..., "min": ..., "max": ...}}
    """
    if not metrics_list:
        return {}

    keys = metrics_list[0].keys()
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        values = np.array(
            [m[k] for m in metrics_list if not np.isnan(m[k])], dtype=float
        )
        if len(values) == 0:
            out[k] = {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan}
        else:
            out[k] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
    return out
