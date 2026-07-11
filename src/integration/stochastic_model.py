"""
Stochastic + Machine Learning ice-jam water level prediction.

Author: Luis Camilo López-Rativa  (refactor of A. Kowshal's prototype)
"""

from __future__ import annotations

import logging
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

EXPECTED_FEATURE_ORDER: List[str] = [
    "PS", "ST", "Vice", "x", "PC", "FT", "h", "Vd", "Ve", "n8",
    "K1", "K2", "Q", "W",
]


@dataclass
class ScenarioInputs:
    """All inputs needed to run a single daily ice-jam scenario."""

    date: str                  # YYYY-MM-DD label
    min_flow: float            # Lower bound for sampled discharge [m3/s]
    max_flow: float            # Upper bound for sampled discharge [m3/s]
    toe_lower: float           # Lower bound for ice-jam toe chainage [m]
    toe_upper: float           # Upper bound for ice-jam toe chainage [m]
    obs_min: float             # Observed minimum water level [m]
    obs_max: float             # Observed maximum water level [m]
    actual_value: float        # Reference / critical water level [m]


@dataclass
class ScenarioResults:
    """Output of one scenario run."""

    inputs: ScenarioInputs
    predictions: pd.DataFrame  # Water level predictions + sampled inputs
    riparvar: pd.DataFrame     # Sampled parameters fed to the ML model
    q_samples: np.ndarray
    vice_samples: np.ndarray
    w_samples: np.ndarray
    exceedance_random: np.ndarray
    summary: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_pickle_model(path: str | Path) -> Any:
    """
    Load the trained sklearn regressor from a pickle file.

    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            model = pickle.load(f)
    logger.info(f"Loaded pickled model from {path}: {type(model).__name__}")
    return model


def _sample_q_within_range(
    min_flow: float,
    max_flow: float,
    n_samples: int,
    gev_shape: float,
    gev_loc: float,
    gev_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Draw ``n_samples`` values from the GEV distribution and accept only those
    that fall inside ``[min_flow, max_flow]``. 
    """
    if min_flow >= max_flow:
        raise ValueError(
            f"min_flow ({min_flow}) must be < max_flow ({max_flow})"
        )

    accepted: List[float] = []
    max_iter = 200  
    iteration = 0
    while len(accepted) < n_samples and iteration < max_iter:
        
        batch = stats.genextreme.rvs(
            c=-gev_shape,
            loc=gev_loc,
            scale=gev_scale,
            size=n_samples,
            random_state=rng,
        )
        valid = batch[(batch >= min_flow) & (batch <= max_flow)]
        accepted.extend(valid.tolist())
        iteration += 1
    if len(accepted) < n_samples:
        raise RuntimeError(
            f"Could not obtain {n_samples} GEV samples inside "
            f"[{min_flow}, {max_flow}] after {max_iter} iterations. "
            "Consider widening the bounds or checking the GEV parameters."
        )
    return np.asarray(accepted[:n_samples])


def _sample_vice_from_q(
    q: np.ndarray,
    coef: Dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample ice-volume Vice as a function of Q, bracketed by upper/lower
    empirical envelopes (Kowshal et al., 2025).

    """
    upper = np.exp(coef["upper_slope"] * q) * coef["upper_intercept"]
    lower = np.exp(coef["lower_slope"] * q) * coef["lower_intercept"]
    factor = 10 ** coef["resolution_exp"]
    low_int = (lower * factor).astype(int)
    high_int = (upper * factor).astype(int)
    rand_int = rng.integers(low=low_int, high=high_int + 1)
    return rand_int / factor


def _compute_w_from_q(q: np.ndarray, coef: Dict[str, float]) -> np.ndarray:
    """
    Stage-discharge relation W = a*Q^2 + b*Q + c.
    """
    return (
        coef["w_a"] * q * q
        + coef["w_b"] * q
        + coef["w_c"]
    )


def _sample_ice_parameters(
    ice_ranges: Dict[str, Dict[str, float]],
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Sample ice-jam structural parameters from their uniform ranges."""
    out = {}
    for name, bounds in ice_ranges.items():
        out[name] = rng.uniform(bounds["min"], bounds["max"], size=n_samples)
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_scenario(
    inputs: ScenarioInputs,
    model: Any,
    config: Dict[str, Any],
    seed: int = 42,
    n_samples: int = 1000,
) -> ScenarioResults:
    """
    Run one Monte-Carlo ice-jam scenario for a given forecast day.
    """
    rng = np.random.default_rng(seed)

    # 1. Discharge samples
    q = _sample_q_within_range(
        inputs.min_flow,
        inputs.max_flow,
        n_samples=n_samples,
        gev_shape=config["gev"]["shape"],
        gev_loc=config["gev"]["loc"],
        gev_scale=config["gev"]["scale"],
        rng=rng,
    )

    # 2. Ice volume Vice = f(Q)
    vice = _sample_vice_from_q(q, config["vice"], rng=rng)

    # 3. Stage W = f(Q) (deterministic curve)
    w = _compute_w_from_q(q, config["stage_discharge"])

    # 4. Ice structural parameters
    ice_params = _sample_ice_parameters(
        config["ice_param_ranges"], n_samples=n_samples, rng=rng
    )

    # 5. Ice-jam toe location
    x = rng.uniform(inputs.toe_lower, inputs.toe_upper, size=n_samples)

    # 6. Assemble riPARVAR with the EXACT column order the model expects.
    riparvar = pd.DataFrame(
        {
            "PS": ice_params["PS"],
            "ST": ice_params["ST"],
            "Vice": vice,
            "x": x,
            "PC": ice_params["PC"],
            "FT": ice_params["FT"],
            "h": ice_params["h"],
            "Vd": ice_params["Vd"],
            "Ve": ice_params["Ve"],
            "n8": ice_params["n8"],
            "K1": ice_params["K1"],
            "K2": ice_params["K2"],
            "Q": q,
            "W": w,
        }
    )
    # Ensure column order matches the model's training feature order
    if list(riparvar.columns) != EXPECTED_FEATURE_ORDER:
        raise RuntimeError(
            "Internal column order does not match EXPECTED_FEATURE_ORDER."
        )

    # 7. Predict water level elevation.
    y_pred = model.predict(riparvar)
    predictions = pd.DataFrame({"Prediction": y_pred})
    predictions["simulation_number"] = np.arange(1, n_samples + 1)
    predictions = pd.concat([predictions, riparvar], axis=1)

    # 8. Exceedance probability for plotting
    f = 1 + (
        config["gev"]["shape"] * (q - config["gev"]["loc"]) / config["gev"]["scale"]
    )
    exceedance_random = 1 - np.exp(-np.power(f, -1 / config["gev"]["shape"]))

    # 9. Summary statistics for the predicted water level distribution
    pred_arr = predictions["Prediction"].values
    summary = {
        "mean": float(np.mean(pred_arr)),
        "median": float(np.median(pred_arr)),
        "std": float(np.std(pred_arr, ddof=1)),
        "q05": float(np.quantile(pred_arr, 0.05)),
        "q10": float(np.quantile(pred_arr, 0.10)),
        "q90": float(np.quantile(pred_arr, 0.90)),
        "q95": float(np.quantile(pred_arr, 0.95)),
        "min": float(np.min(pred_arr)),
        "max": float(np.max(pred_arr)),
        # Probability of exceeding the observed maximum:
        "p_exceed_obs_max": float(np.mean(pred_arr > inputs.obs_max)),
        "p_exceed_actual": float(np.mean(pred_arr > inputs.actual_value)),
    }

    return ScenarioResults(
        inputs=inputs,
        predictions=predictions,
        riparvar=riparvar,
        q_samples=q,
        vice_samples=vice,
        w_samples=w,
        exceedance_random=exceedance_random,
        summary=summary,
    )


def run_scenarios(
    scenarios: List[ScenarioInputs],
    model: Any,
    config: Dict[str, Any],
    base_seed: int = 42,
    n_samples: int = 1000,
) -> List[ScenarioResults]:
    """
    Run a list of scenarios sequentially.
    """
    rng = np.random.default_rng(base_seed)
    seeds = rng.integers(low=0, high=2**31 - 1, size=len(scenarios)).tolist()

    results = []
    for sc, sd in zip(scenarios, seeds):
        logger.info(
            f"Running scenario {sc.date}: "
            f"Q range [{sc.min_flow:.1f}, {sc.max_flow:.1f}] m3/s, "
            f"toe [{sc.toe_lower}, {sc.toe_upper}] m"
        )
        results.append(
            run_scenario(sc, model=model, config=config, seed=int(sd),
                         n_samples=n_samples)
        )
    return results


def summary_dataframe(results: List[ScenarioResults]) -> pd.DataFrame:
    """Build a summary table across all scenarios."""
    rows = []
    for r in results:
        row = {
            "date": r.inputs.date,
            "min_flow_in": r.inputs.min_flow,
            "max_flow_in": r.inputs.max_flow,
            "toe_lower": r.inputs.toe_lower,
            "toe_upper": r.inputs.toe_upper,
            "obs_min": r.inputs.obs_min,
            "obs_max": r.inputs.obs_max,
            "actual_value": r.inputs.actual_value,
            **{f"wl_{k}": v for k, v in r.summary.items()},
        }
        rows.append(row)
    return pd.DataFrame(rows)
