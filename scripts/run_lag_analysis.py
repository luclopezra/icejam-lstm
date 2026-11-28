"""
Travel time of the breakup between Athabasca and Fort McMurray.

    python -m scripts.run_lag_analysis --sources config/data_sources.yaml \
        [--output-dir outputs/lag_analysis]

References
----------
de Rham, L. et al. (2020). Earth Syst. Sci. Data 12, 1835-1860.
    doi:10.5194/essd-12-1835-2020
Nafziger, J., Kovachis, N., Emmer, S. (2021). A tale of two basins: the 2020
    river ice breakup in northern Alberta, part I: the Athabasca River. CGU
    HS CRIPE 21st Workshop on the Hydraulics of Ice Covered Rivers,
    Saskatoon.
Robichaud, C. (2003). Hydrometeorological factors influencing breakup ice
    jam occurrence at Fort McMurray, Alberta. MSc thesis, University of
    Alberta.
Beltaos, S. (2008). Progress in the study and management of river ice jams.
    Cold Reg. Sci. Technol. 51, 2-19. doi:10.1016/j.coldregions.2007.09.001
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import wsc

log = logging.getLogger("lag")

DOCUMENTED = [
    {"year": 2020, "lag_days": 3.25, "basis": "ice-run front Athabasca 22 Apr 23:00 MST -> "
     "Hwy 63 bridge 26 Apr ~05:00", "source": "Nafziger et al. (2021)"},
    {"year": 1977, "lag_days": 1.8, "basis": "breakup Athabasca ~noon 12 Apr -> "
     "Fort McMurray morning 14 Apr", "source": "Robichaud (2003)"},
]


def last_spring_b(series: pd.DataFrame, year: int) -> pd.Timestamp | None:
    s = series[(series["date"] >= f"{year}-03-01") & (series["date"] <= f"{year}-06-30")]
    b = s[s["symbol"] == "B"]
    return b["date"].max() if len(b) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="config/data_sources.yaml")
    ap.add_argument("--output-dir", default="outputs/lag_analysis")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    cfg = yaml.safe_load(open(a.sources))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = cfg["hydat"]["sqlite"]
    up = wsc.hydat_daily(db, "07BE001", "flow")
    dn = wsc.hydat_daily(db, "07DA001", "flow")
    years = sorted(set(up.date.dt.year) & set(dn.date.dt.year))
    rows = []
    for y in years:
        bu, bd = last_spring_b(up, y), last_spring_b(dn, y)
        if bu is not None and bd is not None:
            rows.append({"year": y, "last_B_07BE001": bu.date(), "last_B_07DA001": bd.date(),
                         "lag_days": (bd - bu).days})
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_lag_lastB.csv", index=False)
    pd.DataFrame(DOCUMENTED).to_csv(out / "table_lag_documented.csv", index=False)
    lag = t["lag_days"].to_numpy(float) if len(t) else np.array([])
    summ = {"n_years": int(len(lag)),
            "median": float(np.median(lag)) if len(lag) else None,
            "p25": float(np.percentile(lag, 25)) if len(lag) else None,
            "p75": float(np.percentile(lag, 75)) if len(lag) else None,
            "min": float(lag.min()) if len(lag) else None,
            "max": float(lag.max()) if len(lag) else None,
            "n_negative_lags": int((lag < 0).sum()),
            "hydat_version": wsc.hydat_version(db)}
    json.dump(summ, open(out / "lag_summary.json", "w"), indent=2, default=str)
    log.info(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
