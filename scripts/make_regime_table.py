"""
Hydro-meteorological regime of the breakup season.

    python -m scripts.make_regime_table --input data/processed/DATA26_v3.csv

Reference
---------
WMO (2017). WMO Guidelines on the Calculation of Climate Normals, WMO-No. 1203.
    World Meteorological Organization, Geneva.
Funk, C., Peterson, P., Harrison, L., et al. (2026). The Climate Hazards Center
    Infrared Precipitation with Stations, Version 3. Scientific Data 13, 718.
    https://doi.org/10.1038/s41597-026-07096-4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = [11, 12, 1, 2, 3, 4, 5]
VARS = {"Qobs_fortmcmurray": "mean", "Qobs_athabasca": "mean",
        "Qobs_clearwater": "mean", "t2m": "mean", "sd": "mean", "tp": "sum",
        "P_chirps_mm": "sum", "P_warm_mm": "sum"}
MIN_LEVEL_DAYS = 20
LEVEL_REF = (2012, 2025)
SUMS = [v for v, how in VARS.items() if how == "sum"]


def add_precip(df: pd.DataFrame, path: str | None) -> pd.DataFrame:
    """Join the daily CHIRPS box mean (column P_chirps_mm) on the date index."""
    if not path or not Path(path).exists():
        print(f"No precipitation file ({path}); Table S1 without precipitation")
        return df
    p = pd.read_csv(path, parse_dates=["date"]).set_index("date")["P_chirps_mm"]
    df = df.join(p, how="left")
    if "t2m" in df.columns:
        # precipitation on days with a mean air temperature above 0 C
        df["P_warm_mm"] = df["P_chirps_mm"].where(df["t2m"] > 0, 0.0).where(df["P_chirps_mm"].notna())
    return df


def level_months(path: str | None) -> pd.DataFrame | None:

    if not path or not Path(path).exists():
        print(f"No level file ({path}); Table S1 without water level")
        return None
    lv = pd.read_csv(path, parse_dates=["date"]).set_index("date")["mean_CGVD2013"].dropna()
    lv = lv[lv.index.month.isin(MONTHS)]
    g = lv.groupby([winter_year(lv.index), lv.index.month])
    out = pd.DataFrame({"mean": g.mean(), "range": g.max() - g.min(), "n": g.count()})
    out.index.names = ["winter", "month"]
    out.loc[out.n < MIN_LEVEL_DAYS, ["mean", "range"]] = np.nan
    return out


def winter_year(idx):

    return np.where(idx.month >= 11, idx.year + 1, idx.year)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/DATA26_v3.csv")
    ap.add_argument("--out", default="outputs/regime/tableS1_regime.csv")
    ap.add_argument("--precip-csv", default="data/processed/chirps_v3_box_daily.csv")
    ap.add_argument("--levels-csv", default="data/processed/levels_07DA001_daily.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    df.index = pd.to_datetime(df[["Year", "Month", "Day"]])
    df = add_precip(df, a.precip_csv)
    df = df[df.index.month.isin(MONTHS)]
    vars_ = {k: v for k, v in VARS.items() if k in df.columns}
    keys = [winter_year(df.index), df.index.month]
    m = df[list(vars_)].groupby(keys).agg(vars_)
    # a monthly total needs every day of the month (a sum of a partial month
    # would be biased low); means are kept as before
    n_days = df.index.to_series().groupby(keys).count()
    for v in [s for s in SUMS if s in vars_]:
        complete = df[v].groupby(keys).count() == n_days
        full_month = n_days == [pd.Period(f"{y if mo < 11 else y - 1}-{mo}").days_in_month
                                for y, mo in n_days.index]
        m.loc[~(complete & full_month).to_numpy(), v] = np.nan
    m.index.names = ["winter", "month"]
    m["clearwater_share"] = m["Qobs_clearwater"] / m["Qobs_fortmcmurray"]
    normal = m.loc[1991:2020].groupby("month").mean()
    lvm = level_months(a.levels_csv)
    rows = []
    for mo in MONTHS:
        r = {"month": mo}
        if lvm is not None:
            ref = lvm.loc[LEVEL_REF[0]:LEVEL_REF[1]].xs(mo, level="month")
            tag = f"ref_{LEVEL_REF[0]}_{LEVEL_REF[1]}"
            r[f"WL_mean_{tag}"] = ref["mean"].mean()
            r[f"WL_range_{tag}"] = ref["range"].mean()
            r[f"WL_nyears_{tag}"] = int(ref["mean"].notna().sum())
            for w in (2025, 2026):
                if (w, mo) in lvm.index:
                    r[f"WL_mean_{w - 1}_{w}"] = lvm.loc[(w, mo), "mean"]
                    r[f"WL_range_{w - 1}_{w}"] = lvm.loc[(w, mo), "range"]
                    r[f"WL_ndays_{w - 1}_{w}"] = int(lvm.loc[(w, mo), "n"])
        for v in list(vars_) + ["clearwater_share"]:
            r[f"{v}_normal_1991_2020"] = normal.loc[mo, v]
            for w in (2025, 2026):
                if (w, mo) in m.index:
                    # days with data: a partial month (e.g. May 2026, data end
                    # on 5 May) must be flagged in the table
                    r[f"n_days_{w - 1}_{w}"] = int(n_days.loc[(w, mo)])
                    r[f"{v}_{w - 1}_{w}"] = m.loc[(w, mo), v]
                    r[f"{v}_{w - 1}_{w}_anomaly"] = m.loc[(w, mo), v] - normal.loc[mo, v]
        rows.append(r)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(f"Wrote {out}")
    # R4-20: daily conditions 15 March - 5 April 2024 (rising limb question)
    full = pd.read_csv(a.input)
    full.index = pd.to_datetime(full[["Year", "Month", "Day"]])
    full = add_precip(full, a.precip_csv)
    if Path(a.levels_csv).exists():
        lvd = pd.read_csv(a.levels_csv, parse_dates=["date"]).set_index("date")["mean_CGVD2013"]
        full = full.join(lvd.rename("WL_07DA001_CGVD2013"), how="left")
    cols = [c for c in ["Qobs_fortmcmurray", "Qobs_athabasca", "Qobs_clearwater",
                        "t2m", "tp", "P_chirps_mm", "sd", "WL_07DA001_CGVD2013"] if c in full.columns]
    full.loc["2024-03-15":"2024-04-05", cols].to_csv(
        out.with_name("tableS1b_2024_03_15_to_04_05.csv"), float_format="%.6g")


if __name__ == "__main__":
    main()
