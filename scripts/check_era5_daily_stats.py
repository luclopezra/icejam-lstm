from __future__ import annotations

import argparse
import glob
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.era5 import (STATE_VARS, _names, _open, daily_from_files, select_box,
                           to_model_units)


def _daily_stat_nc(path) -> dict[str, pd.Series]:
    out = {}
    with _open(path) as raw:
        ds = raw.load()
        tname, lat, lon = _names(ds)
        sel = select_box(ds)
        for v in STATE_VARS:
            if v in sel:
                s = sel[v].mean(dim=[lat, lon]).to_series()
                s.index = pd.to_datetime(s.index).normalize()
                out[v] = s
    return out


def read_daily_stats(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match {pattern}")
    parts: dict[str, list[pd.Series]] = {}
    for f in files:
        p = Path(f)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z, tempfile.TemporaryDirectory() as tmp:
                for m in z.namelist():
                    if not m.lower().endswith(".nc"):
                        continue
                    target = Path(tmp) / Path(m).name
                    with z.open(m) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    for v, s in _daily_stat_nc(target).items():
                        parts.setdefault(v, []).append(s)
        elif p.suffix.lower() == ".nc":
            for v, s in _daily_stat_nc(p).items():
                parts.setdefault(v, []).append(s)
    df = pd.DataFrame({v: pd.concat(s).sort_index() for v, s in parts.items()})
    df = df[~df.index.duplicated(keep="last")]
    return to_model_units(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5", default="data/external/era5/ERA5_Canada_[0-9][0-9][0-9][0-9].zip")
    ap.add_argument("--daily-stats", required=True)
    ap.add_argument("--utc-offset-hours", type=float, default=-6)
    ap.add_argument("--out", default="outputs/era5_check/era5_vs_daily_stats.csv")
    a = ap.parse_args()
    ref = read_daily_stats(a.daily_stats)
    new, info = daily_from_files(a.era5, utc_offset_hours=a.utc_offset_hours)
    rows = []
    for v in STATE_VARS:
        if v not in ref:
            continue
        j = pd.concat([new[v], ref[v]], axis=1, keys=["computed", "cds"]).dropna()
        d = j["computed"] - j["cds"]
        rows.append({"variable": v, "n_days": len(j),
                     "first_day": str(j.index.min().date()), "last_day": str(j.index.max().date()),
                     "max_abs_diff": float(np.abs(d).max()), "mean_abs_diff": float(np.abs(d).mean()),
                     "utc_offset_hours": a.utc_offset_hours})
    res = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
