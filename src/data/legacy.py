"""
Reference
---------
Wallace, J.M., Hobbs, P.V. (2006). Atmospheric Science: An Introductory
    Survey, 2nd ed. Academic Press. (Ch. 3, moisture variables.)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MET_VARS = ["u10", "v10", "d2m", "t2m", "sp", "sd", "tsn"]


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out[["Year", "Month", "Day"]])
    return out


def dewpoint_violations(df: pd.DataFrame, tol: float = 0.5,
                        min_run: int = 30) -> tuple[pd.DataFrame, dict]:
    """Days with d2m > t2m + tol, by calendar year, and the first date
    from which t2m >= d2m holds for ``min_run`` consecutive days."""
    d = _dated(df) if "Year" in df.columns else df
    bad = d["d2m"] > d["t2m"] + tol
    by_year = pd.DataFrame({"n_days": bad.groupby(d.index.year).size(),
                            "n_d2m_above_t2m": bad.groupby(d.index.year).sum()})
    by_year["share_pct"] = 100 * by_year["n_d2m_above_t2m"] / by_year["n_days"]
    by_year.index.name = "year"
    ok = (~bad).astype(int).rolling(min_run).sum()
    runs = ok[ok == min_run]
    first_ok = (runs.index[0] - pd.Timedelta(days=min_run - 1)) if len(runs) else None
    summary = {"tolerance_degC": tol, "n_days": int(len(d)),
               "n_days_d2m_above_t2m": int(bad.sum()),
               "share_pct": float(100 * bad.mean()),
               "first_day_of_first_consistent_run": None if first_ok is None
               else str(first_ok.date()),
               "min_run_days": min_run}
    if first_ok is not None:
        before = bad.loc[:first_ok - pd.Timedelta(days=1)]
        after = bad.loc[first_ok:]
        summary.update({"share_pct_before": float(100 * before.mean()),
                        "share_pct_from": float(100 * after.mean())})
    return by_year, summary


def monthly_anomaly_z(df: pd.DataFrame, ref=("1991", "2020"),
                      cols=MET_VARS) -> pd.DataFrame:
    """Monthly means as z-scores against the same calendar month in ``ref``."""
    d = _dated(df) if "Year" in df.columns else df
    cols = [c for c in cols if c in d.columns]
    m = d[cols].resample("MS").mean()
    r = m.loc[ref[0]:ref[1]]
    g = r.groupby(r.index.month)
    mu = g.mean().reindex(m.index.month).to_numpy()
    sd = g.std().reindex(m.index.month).to_numpy()
    z = pd.DataFrame((m.to_numpy() - mu) / sd, index=m.index, columns=cols)
    z.index.name = "month"
    return z


def make_interim(legacy_csv: str | Path, out_csv: str | Path,
                 end_date: str = "2025-12-31") -> dict:
    df = pd.read_csv(legacy_csv)
    d = pd.to_datetime(df[["Year", "Month", "Day"]])
    keep = d <= pd.Timestamp(end_date)
    out = df.loc[keep].drop(columns=[c for c in ["cddm"] if c in df.columns])
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    sha_in = hashlib.sha256(Path(legacy_csv).read_bytes()).hexdigest()
    sha_out = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    manifest = {
        "purpose": "INTERIM VERIFICATION ONLY - not for the manuscript",
        "source": str(legacy_csv), "source_sha256": sha_in,
        "rows_kept": int(keep.sum()), "first_date": str(d[keep].min().date()),
        "last_date": str(d[keep].max().date()), "columns": list(out.columns),
        "dropped_columns": ["cddm"], "output_sha256": sha_out,
    }
    with open(out_csv.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
