"""
Stochastic + machine-learning ice-jam water level.

Monte-Carlo sampling of the inputs of the emulator of Kowshal et al. (2025).

What the emulator predicts
--------------------------
The emulator was trained on RIVICE ice-jam scenarios. Every Monte-Carlo
realisation imposes a jam with its toe at section x, so the output is the
water-level distribution CONDITIONAL ON A JAM FORMING. 

References
----------
Kowshal, A., Das, A., Lindenschmidt, K.-E. (2025). Ice-jam flood
    predictions using an interpretable machine learning approach.
    Environmental Modelling & Software 192, 106534.
    doi:10.1016/j.envsoft.2025.106534
Lindenschmidt, K.-E. (2023). Extension and refinement of a stochastic
    modelling approach to assess ice-jam flood hazard. Hydrology Research
    54(2), 149-164. doi:10.2166/nh.2023.042
Hastie, T., Tibshirani, R., Friedman, J. (2009). The Elements of
    Statistical Learning, 2nd ed. Springer.
Saltelli, A. et al. (2008). Global Sensitivity Analysis: The Primer. Wiley.
    doi:10.1002/9780470725184
"""
from __future__ import annotations

import logging
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.integration.gev import GEVParams
from src.utils.prob_metrics import crps_sample, pit, prob_exceed

logger = logging.getLogger(__name__)

EXPECTED_FEATURE_ORDER: List[str] = [
    "PS", "ST", "Vice", "x", "PC", "FT", "h", "Vd", "Ve", "n8",
    "K1", "K2", "Q", "W",
]
ICE_PARAMS = ["PS", "ST", "PC", "FT", "h", "Vd", "Ve", "n8", "K1", "K2"]


@dataclass
class Observation:
    """Observed water level for one day at one location (CGVD2013, m)."""
    daily_max: float
    daily_mean: float
    daily_min: float
    location: str
    location_x: float
    datum: str
    source: str
    mode: str = "direct"        # 'direct' or 'lower_bound'


@dataclass
class ScenarioInputs:
    case: str                  # e.g. 'event_2026'
    label: str                 # e.g. 'base', 'toe 550-634', 'observed Q'
    date: str                  # day of the water level (YYYY-MM-DD)
    issue_date: str            # forecast issue date
    min_flow: float
    max_flow: float
    toe_lower: float
    toe_upper: float
    q_mode: str = "gev_truncated"   # 'gev_truncated' | 'uniform' | 'fixed'
    fixed_q: Optional[float] = None
    n_pooled: int = 0
    window_targets: str = ""
    obs: Optional[Observation] = None


@dataclass
class ScenarioResults:
    inputs: ScenarioInputs
    predictions: pd.DataFrame
    riparvar: pd.DataFrame
    q_samples: np.ndarray
    vice_samples: np.ndarray
    w_samples: np.ndarray
    exceedance_random: np.ndarray
    summary: Dict[str, float] = field(default_factory=dict)
    sensitivity: Dict[str, float] = field(default_factory=dict)


def load_pickle_model(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            model = pickle.load(f)
    names = list(getattr(model, "feature_names_in_", []))
    if names and names != EXPECTED_FEATURE_ORDER:
        raise RuntimeError(f"Emulator feature order {names} != expected.")
    logger.info(f"Loaded emulator {type(model).__name__} from {path}")
    return model


def _sample_q(inp: ScenarioInputs, gev: GEVParams, domain: tuple, n: int,
              rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    lo_d, hi_d = domain
    info = {"q_interval_lo": inp.min_flow, "q_interval_hi": inp.max_flow,
            "domain_lo": lo_d, "domain_hi": hi_d}
    if inp.q_mode == "fixed":
        q = np.full(n, float(inp.fixed_q))
        info["q_outside_domain"] = float(not (lo_d <= inp.fixed_q <= hi_d))
        return q, info
    lo, hi = max(inp.min_flow, lo_d), min(inp.max_flow, hi_d)
    width = inp.max_flow - inp.min_flow
    info["share_interval_outside_domain"] = float(
        1 - max(0.0, hi - lo) / width) if width > 0 else 0.0
    if hi <= lo:
        raise ValueError(f"{inp.date}: forecast interval [{inp.min_flow:.1f}, "
                         f"{inp.max_flow:.1f}] lies outside the emulator domain "
                         f"[{lo_d:.1f}, {hi_d:.1f}]")
    info["q_lo_used"], info["q_hi_used"] = lo, hi
    if inp.q_mode == "uniform":
        return rng.uniform(lo, hi, size=n), info
    acc: List[float] = []
    for _ in range(400):
        b = gev.rvs(n, rng)
        acc.extend(b[(b >= lo) & (b <= hi)].tolist())
        if len(acc) >= n:
            break
    if len(acc) < n:
        raise RuntimeError(f"{inp.date}: GEV rejection sampling failed in "
                           f"[{lo:.1f}, {hi:.1f}]")
    return np.asarray(acc[:n]), info


def _vice_envelope(q, coef):
    """Lower and upper Vice envelopes as functions of Q (Lindenschmidt, 2023)."""
    upper = np.exp(coef["upper_slope"] * q) * coef["upper_intercept"]
    lower = np.exp(coef["lower_slope"] * q) * coef["lower_intercept"]
    return lower, upper


def _sample_vice(q, coef, rng):
    """Vice ~ U(lower(Q), upper(Q)), exponential envelopes (Lindenschmidt, 2023)."""
    lower, upper = _vice_envelope(q, coef)
    f = 10 ** coef["resolution_exp"]
    return rng.integers(low=(lower * f).astype(int),
                        high=(upper * f).astype(int) + 1) / f


def _w_from_q(q, c):
    """Downstream boundary water level W = f(Q) (Lindenschmidt, 2023)."""
    return c["w_a"] * q * q + c["w_b"] * q + c["w_c"]


def first_order_shares(X: pd.DataFrame, y: np.ndarray, n_bins: int = 20) -> Dict[str, float]:

    y = np.asarray(y, float)
    n = len(y)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out = {}
    for c in X.columns:
        x = X[c].to_numpy()
        if np.ptp(x) == 0 or ss_tot == 0:
            out[c] = 0.0
            continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        k = len(np.unique(b))
        means = pd.Series(y).groupby(b).transform("mean").to_numpy()
        ss_within = float(np.sum((y - means) ** 2))
        out[c] = float(1.0 - (ss_within / (n - k)) / (ss_tot / (n - 1)))
    return out


def run_scenario(inp: ScenarioInputs, model: Any, cfg: Dict[str, Any],
                 gev: GEVParams, domain: Dict[str, tuple], seed: int,
                 n_samples: int = 1000) -> ScenarioResults:
    rng = np.random.default_rng(seed)
    q, qinfo = _sample_q(inp, gev, domain["Q"], n_samples, rng)
    vice = _sample_vice(q, cfg["vice"], rng)
    w = _w_from_q(q, cfg["stage_discharge"])
    pars = {p: rng.uniform(cfg["ice_param_ranges"][p]["min"],
                           cfg["ice_param_ranges"][p]["max"], size=n_samples)
            for p in ICE_PARAMS}
    x = rng.uniform(inp.toe_lower, inp.toe_upper, size=n_samples)
    rip = pd.DataFrame({"PS": pars["PS"], "ST": pars["ST"], "Vice": vice, "x": x,
                        "PC": pars["PC"], "FT": pars["FT"], "h": pars["h"],
                        "Vd": pars["Vd"], "Ve": pars["Ve"], "n8": pars["n8"],
                        "K1": pars["K1"], "K2": pars["K2"], "Q": q, "W": w})
    assert list(rip.columns) == EXPECTED_FEATURE_ORDER
    y = model.predict(rip)
    pred = pd.concat([pd.DataFrame({"Prediction": y,
                                    "simulation_number": np.arange(1, n_samples + 1)}),
                      rip], axis=1)

    s = {"mean": float(np.mean(y)), "median": float(np.median(y)),
         "std": float(np.std(y, ddof=1)), "q05": float(np.quantile(y, 0.05)),
         "q10": float(np.quantile(y, 0.10)), "q90": float(np.quantile(y, 0.90)),
         "q95": float(np.quantile(y, 0.95)), "min": float(np.min(y)),
         "max": float(np.max(y)),
         "share_vice_below_domain": float(np.mean(vice < domain["Vice"][0])),
         "share_x_outside_domain": float(np.mean((x < domain["x"][0]) | (x > domain["x"][1]))),
         **qinfo}
    o = inp.obs
    if o is not None:
        s.update({"obs_location": o.location, "obs_x": o.location_x,
                  "obs_mode": o.mode, "obs_daily_max": o.daily_max,
                  "obs_daily_mean": o.daily_mean, "obs_daily_min": o.daily_min,
                  "obs_datum": o.datum})
        if o.mode == "direct":
            s.update({"PIT_daily_max": pit(y, o.daily_max),
                      "PIT_daily_mean": pit(y, o.daily_mean),
                      "CRPS_daily_max_m": crps_sample(y, o.daily_max),
                      "CRPS_daily_mean_m": crps_sample(y, o.daily_mean),
                      "median_minus_obs_max_m": float(np.median(y) - o.daily_max)})
        else:
            s.update({"P_pred_ge_obs_max": prob_exceed(y, o.daily_max),
                      "P_pred_ge_obs_mean": prob_exceed(y, o.daily_mean)})
    # Independent inputs only: W = f(Q) is dropped and Vice is replaced by its
    # relative position in the envelope [lower(Q), upper(Q)], which is
    # independent of Q by construction. The share of Q therefore includes its
    # effect through W and through the envelope.
    lo_v, up_v = _vice_envelope(q, cfg["vice"])
    span = np.where(up_v > lo_v, up_v - lo_v, np.nan)
    sens_inputs = rip.drop(columns=["W", "Vice"]).assign(
        Vice_position=np.clip((vice - lo_v) / span, 0, 1))
    if inp.q_mode == "fixed":
        sens_inputs = sens_inputs.drop(columns=["Q"])
    sens = first_order_shares(sens_inputs, y)
    sens["sum_first_order"] = float(sum(sens.values()))
    return ScenarioResults(inputs=inp, predictions=pred, riparvar=rip,
                           q_samples=q, vice_samples=vice, w_samples=w,
                           exceedance_random=gev.exceedance(q), summary=s,
                           sensitivity=sens)


def run_scenarios(scenarios: List[ScenarioInputs], model, cfg, gev, domain,
                  base_seed: int = 42, n_samples: int = 1000) -> List[ScenarioResults]:
    """Seeds derived from ``base_seed`` in list order (bit-exact reruns)."""
    seeds = np.random.default_rng(base_seed).integers(0, 2**31 - 1, size=len(scenarios))
    out, skipped = [], []
    for sc, sd in zip(scenarios, seeds):
        logger.info(f"[{sc.case} | {sc.label}] {sc.date} (issue {sc.issue_date}): "
                    f"Q [{sc.min_flow:.1f}, {sc.max_flow:.1f}], x [{sc.toe_lower:g}, "
                    f"{sc.toe_upper:g}], q_mode={sc.q_mode}")
        try:
            out.append(run_scenario(sc, model, cfg, gev, domain, int(sd), n_samples))
        except ValueError as e:   # interval entirely outside the emulator domain
            logger.warning(f"Not evaluated: {e}")
            skipped.append({"case": sc.case, "label": sc.label, "date": sc.date,
                            "issue_date": sc.issue_date, "min_flow": sc.min_flow,
                            "max_flow": sc.max_flow, "reason": str(e)})
    run_scenarios.skipped = skipped
    return out


def summary_dataframe(results: List[ScenarioResults]) -> pd.DataFrame:
    rows = []
    for r in results:
        i = r.inputs
        rows.append({"case": i.case, "label": i.label, "date": i.date,
                     "issue_date": i.issue_date,
                     "lead_days": (pd.Timestamp(i.date) - pd.Timestamp(i.issue_date)).days,
                     "q_mode": i.q_mode, "n_pooled": i.n_pooled,
                     "window_targets": i.window_targets,
                     "toe_lower": i.toe_lower, "toe_upper": i.toe_upper,
                     **{f"wl_{k}" if k in ("mean", "median", "std", "q05", "q10",
                                            "q90", "q95", "min", "max") else k: v
                        for k, v in r.summary.items()},
                     **{f"S_{k}": v for k, v in r.sensitivity.items()}})
    return pd.DataFrame(rows)
