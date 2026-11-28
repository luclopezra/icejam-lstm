"""
Build ice-jam scenarios from the multi-horizon LSTM forecasts.

--------------------------------------------------------------------
The emulator predicts at the Athabasca-Clearwater confluence (section 530).
An observation at the same section is compared directly (PIT, CRPS). An
observation downstream of it (07DA001, section 635) is a lower bound of the
confluence level, because the toe of every sampled jam lies downstream of
the confluence (x >= 550) and the water surface of a jam falls in the
downstream direction (Beltaos, 2008; Golder Associates, 2022, Sect. 1.1 and
3.2); only P(WL >= observed) is then reported.

References
----------
Beltaos, S. (2008). Progress in the study and management of river ice jams.
    Cold Regions Science and Technology 51(1), 2-19.
    doi:10.1016/j.coldregions.2007.09.001
Golder Associates Ltd. (2022). Fort McMurray River Hazard Study: Ice Jam
    Modelling and Flood Hazard Identification Report. Report 1662603_R0006,
    Rev 0 (draft), prepared for Alberta Environment and Parks.
Pianosi, F. et al. (2016). Sensitivity analysis of environmental models: A
    systematic review with practical workflow. Environmental Modelling &
    Software 79, 214-232. doi:10.1016/j.envsoft.2016.02.008
"""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.run_io import RunData
from src.integration.stochastic_model import Observation, ScenarioInputs

logger = logging.getLogger(__name__)


def forecast_interval(run: RunData, issue_date: str, day: str,
                      offsets: Sequence[int]) -> tuple[float, float, int, str]:
    """[Q_min, Q_max] over retained members for one issue date and day."""
    t = np.datetime64(issue_date, "D")
    i = np.where(run.issue == t)[0]
    if len(i) == 0:
        raise KeyError(f"Issue date {issue_date} not in the run "
                       f"({run.issue.min()} -> {run.issue.max()})")
    i = int(i[0])
    d = np.datetime64(day, "D")
    H = int(run.horizons.max())
    leads = [int((d + np.timedelta64(o, "D") - t).astype(int)) for o in offsets]
    leads = [h for h in leads if 1 <= h <= H]
    if not leads:
        raise ValueError(f"No valid lead time for day {day} from issue {issue_date}")
    vals = run.preds[run.retained_idx][:, i, [h - 1 for h in leads]].ravel()
    vals = vals[np.isfinite(vals)]
    targets = ",".join(str(t + np.timedelta64(h, "D")) for h in leads)
    return float(vals.min()), float(vals.max()), int(vals.size), \
        f"leads {leads[0]}-{leads[-1]} d ({targets})"


def build_scenario(run: RunData, case: str, label: str, day: str,
                   issue_date: str, toe: Sequence[float], offsets: Sequence[int],
                   q_mode: str = "gev_truncated", fixed_q: Optional[float] = None,
                   obs: Optional[Observation] = None) -> ScenarioInputs:
    if q_mode == "fixed":
        lo = hi = float(fixed_q)
        n, targets = 0, "observed discharge"
    else:
        lo, hi, n, targets = forecast_interval(run, issue_date, day, offsets)
    return ScenarioInputs(case=case, label=label, date=str(day),
                          issue_date=str(issue_date), min_flow=lo, max_flow=hi,
                          toe_lower=float(toe[0]), toe_upper=float(toe[1]),
                          q_mode=q_mode, fixed_q=fixed_q, n_pooled=n,
                          window_targets=targets, obs=obs)


def observation_for(day: str, levels: Optional[pd.DataFrame], obs_cfg: dict,
                    emulator_x: float) -> Optional[Observation]:
    if levels is None:
        return None
    d = pd.Timestamp(day)
    if d not in levels.index:
        logger.warning(f"No observed level for {day}")
        return None
    r = levels.loc[d]
    mx = r.get("max_CGVD2013", np.nan)
    mn = r.get("min_CGVD2013", np.nan)
    me = r.get("mean_CGVD2013", np.nan)
    x_obs = float(obs_cfg["location_x"])
    mode = "direct" if x_obs == emulator_x else (
        "lower_bound" if x_obs > emulator_x else "upper_bound")
    return Observation(daily_max=float(mx) if pd.notna(mx) else float(me),
                       daily_mean=float(me), daily_min=float(mn) if pd.notna(mn) else float(me),
                       location=obs_cfg["name"], location_x=x_obs,
                       datum=obs_cfg["datum"], source=str(r.get("source", "")),
                       mode=mode)
