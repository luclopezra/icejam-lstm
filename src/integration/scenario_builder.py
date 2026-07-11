"""
Build per-day ice-jam scenarios from LSTM ensemble forecasts.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.integration.stochastic_model import ScenarioInputs

logger = logging.getLogger(__name__)


def _identify_member_columns(df: pd.DataFrame) -> List[str]:
    """Return the column names corresponding to individual ensemble members."""
    return [c for c in df.columns if c.startswith("Q_pred_seed_")]


def build_scenarios_from_forecasts(
    forecasts_csv: str | Path,
    boundary_conditions: List[Dict[str, Any]],
    window_size: int = 4,
    use_full_ensemble: bool = True,
) -> List[ScenarioInputs]:
    """
    Build a list of ScenarioInputs from the LSTM ensemble forecast CSV.
    """
    df = pd.read_csv(forecasts_csv, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    member_cols = _identify_member_columns(df)
    if not member_cols:
        
        if "Q_pred_mean" not in df.columns:
            raise ValueError(
                "Forecast CSV must contain either ensemble member columns "
                "(Q_pred_seed_*) or a Q_pred_mean column."
            )
        member_cols = ["Q_pred_mean"]
        use_full_ensemble = False
    logger.info(
        f"Forecast CSV has {len(df)} dates and "
        f"{len(member_cols)} ensemble member(s)."
    )

    scenarios: List[ScenarioInputs] = []
    half = window_size // 2

    for bc in boundary_conditions:
        date = pd.Timestamp(bc["date"])
        idx_arr = df.index[df["Date"] == date].tolist()
        if not idx_arr:
            raise KeyError(
                f"Date {bc['date']} not found in {forecasts_csv}. "
                f"Available range: {df['Date'].min().date()} -> {df['Date'].max().date()}"
            )
        i0 = idx_arr[0]
        lo = max(0, i0 - half)
        hi = min(len(df), i0 + (window_size - half))
        window = df.iloc[lo:hi]

        if use_full_ensemble:
            vals = window[member_cols].values.flatten()
        else:
            vals = window["Q_pred_mean"].values.flatten()
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            raise RuntimeError(
                f"No valid forecast values inside window centred on {bc['date']}"
            )
        min_flow = float(np.min(vals))
        max_flow = float(np.max(vals))
        if min_flow == max_flow:
            spread = max(1.0, 0.01 * abs(min_flow))
            min_flow -= spread
            max_flow += spread

        scenarios.append(
            ScenarioInputs(
                date=str(bc["date"]),
                min_flow=min_flow,
                max_flow=max_flow,
                toe_lower=float(bc["toe_lower"]),
                toe_upper=float(bc["toe_upper"]),
                obs_min=float(bc["obs_min"]),
                obs_max=float(bc["obs_max"]),
                actual_value=float(bc["actual_value"]),
            )
        )
        logger.info(
            f"Scenario {bc['date']}: window [{lo}:{hi}] "
            f"-> Q range [{min_flow:.1f}, {max_flow:.1f}] m3/s "
            f"({len(vals)} pooled values)."
        )

    return scenarios
