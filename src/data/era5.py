"""
ERA5 single-level reanalysis.

References
----------
Hersbach, H. et al. (2020). The ERA5 global reanalysis. QJRMS 146,
    1999-2049. doi:10.1002/qj.3803
Hersbach, H. et al. (2023). ERA5 hourly data on single levels from 1940 to
    present. Copernicus C3S Climate Data Store. doi:10.24381/cds.adbb2d47
"""
from __future__ import annotations

import glob
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

BOX = {"north": 56.75, "south": 54 + 40 / 60, "west": -(113 + 17 / 60),
       "east": -(111 + 9 / 60)}
STATE_VARS = ["t2m", "d2m", "tsn", "sd", "sp", "u10", "v10"]
KELVIN = ["t2m", "d2m", "tsn"]
UTC_OFFSET_HOURS = -6          
FINAL_EXPVER = "0001"


def _open(path):
    import xarray as xr
    for engine in ("netcdf4", "h5netcdf", "scipy"):
        try:
            return xr.open_dataset(path, engine=engine)
        except Exception:
            continue
    raise IOError(f"Cannot open {path} with netcdf4/h5netcdf/scipy engines.")


def _names(ds):
    tname = "valid_time" if "valid_time" in ds.coords else "time"
    lat = "latitude" if "latitude" in ds.coords else "lat"
    lon = "longitude" if "longitude" in ds.coords else "lon"
    return tname, lat, lon


def select_box(ds):
    """Grid points of ``ds`` inside BOX (longitudes mapped to -180..180)."""
    _, lat, lon = _names(ds)
    lo = ds[lon]
    if float(lo.max()) > 180:  # 0..360 grid
        ds = ds.assign_coords({lon: (((lo + 180) % 360) - 180)})
    la, lo = ds[lat].values, ds[lon].values
    ilat = np.where((la >= BOX["south"]) & (la <= BOX["north"]))[0]
    ilon = np.where((lo >= BOX["west"]) & (lo <= BOX["east"]))[0]
    return ds.isel({lat: ilat, lon: ilon})


def to_model_units(df: pd.DataFrame) -> pd.DataFrame:
    """K -> deg C for t2m, d2m, tsn; snow depth m w.e. -> mm w.e."""
    df = df.copy()
    for v in KELVIN:
        if v in df:
            df[v] = df[v] - 273.15
    if "sd" in df:
        df["sd"] = df["sd"] * 1000.0
    return df


def _box_mean_nc(path, label: str) -> tuple[pd.DataFrame, pd.Series | None]:
    with _open(path) as raw:
        ds = raw.load()
        tname, lat, lon = _names(ds)
        expver = None
        if "expver" in ds.variables and ds["expver"].dims == (tname,):
            expver = pd.Series(np.asarray(ds["expver"].values).astype(str),
                               index=pd.to_datetime(ds[tname].values))
        sel = select_box(ds)
        if "expver" in sel.dims:   # ERA5 / ERA5T mix in older CDS files
            sel = sel.max("expver")
        cols = {v: sel[v].mean(dim=[lat, lon]).to_series() for v in STATE_VARS if v in sel}
        n_pts = int(sel[lat].size * sel[lon].size)
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index)
    df.index.name = "time_utc"
    log.info(f"{label}: {len(df)} time steps, {n_pts} grid points, vars {list(cols)}")
    return df, expver


def _box_mean_file(path: str) -> tuple[pd.DataFrame, pd.Series | None]:
    """One NetCDF file, or the instant-variable NetCDF member(s) of a ZIP."""
    p = Path(path)
    if p.suffix.lower() != ".zip":
        return _box_mean_nc(p, p.name)
    with zipfile.ZipFile(p) as z:
        members = [m for m in z.namelist() if m.lower().endswith(".nc")]
        instant = [m for m in members if "instant" in Path(m).name]
        members = instant or [m for m in members if "accum" not in Path(m).name]
        if not members:
            raise ValueError(f"{p.name}: no NetCDF member with instantaneous variables")
        frames, evs = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for m in members:
                target = Path(tmp) / Path(m).name   # flat name: no path from the archive
                with z.open(m) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                df, ev = _box_mean_nc(target, f"{p.name}:{m}")
                frames.append(df)
                if ev is not None:
                    evs.append(ev)
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]
    ev = pd.concat(evs) if evs else None
    if ev is not None:
        ev = ev[~ev.index.duplicated(keep="last")]
    return df, ev


def daily_from_files(pattern: str, utc_offset_hours: float = UTC_OFFSET_HOURS
                     ) -> tuple[pd.DataFrame, dict]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No ERA5 files match {pattern}")
    parts, evs = [], []
    for f in files:
        df, ev = _box_mean_file(f)
        parts.append(df)
        if ev is not None:
            evs.append(ev)
    sub = pd.concat(parts).sort_index()
    sub = sub[~sub.index.duplicated(keep="last")]

    step = pd.Series(sub.index).diff().dropna()
    step_h = float(step.mode().iloc[0] / pd.Timedelta(hours=1))
    if step_h <= 0 or (24 / step_h) != int(24 / step_h):
        raise ValueError(f"ERA5 time step of {step_h} h does not divide 24 h")
    per_day = int(24 / step_h)
    irregular = step[step != step.mode().iloc[0]]
    if len(irregular):
        log.warning(f"ERA5: {len(irregular)} irregular time steps (gaps), "
                    f"first after {sub.index[irregular.index[0] - 1]}")

    local_day = (sub.index + pd.Timedelta(hours=utc_offset_hours)).normalize()
    g = sub.groupby(local_day)
    daily = pd.DataFrame(index=pd.date_range(local_day.min(), local_day.max(), freq="D"))
    daily = daily.join(g.mean())
    n = g.size().reindex(daily.index, fill_value=0)
    bad = n < per_day
    daily.loc[bad, [v for v in STATE_VARS if v in daily]] = np.nan  # incomplete days are not used
    daily = to_model_units(daily)

    era5t_days = []
    if evs:
        ev = pd.concat(evs)
        ev = ev[~ev.index.duplicated(keep="last")].sort_index()
        prelim = ev[ev != FINAL_EXPVER]
        era5t_days = sorted({str(d.date()) for d in
                             (prelim.index + pd.Timedelta(hours=utc_offset_hours)).normalize()})
    complete = daily.index[~bad]
    info = {"files": files, "n_files": len(files),
            "time_step_hours": step_h, "values_per_day": per_day,
            "utc_offset_hours": utc_offset_hours,
            "day_definition": (f"mean of the {per_day} values of the local day UTC"
                               f"{'-' if utc_offset_hours < 0 else '+'}"
                               f"{abs(utc_offset_hours):02g}:00"),
            "first_time_utc": str(sub.index.min()), "last_time_utc": str(sub.index.max()),
            "first_complete_day": str(complete.min().date()) if len(complete) else None,
            "last_complete_day": str(complete.max().date()) if len(complete) else None,
            "incomplete_days": [str(d.date()) for d in daily.index[bad]],
            "days_with_ERA5T_values": era5t_days}
    return daily, info


def compare_with_legacy(new: pd.DataFrame, legacy: pd.DataFrame,
                        end: str = "2025-12-31") -> pd.DataFrame:
    rows = []
    for v in STATE_VARS:
        if v not in new or v not in legacy:
            continue
        a = new[v].loc[:end]
        b = legacy[v].loc[:end]
        j = pd.concat([a, b], axis=1, keys=["new", "legacy"]).dropna()
        best = max(((lag, j["new"].shift(lag).corr(j["legacy"])) for lag in (-1, 0, 1)),
                   key=lambda t: t[1])
        rows.append({"variable": v, "n_days": len(j),
                     "corr_lag0": float(j["new"].corr(j["legacy"])),
                     "mean_diff_new_minus_legacy": float((j["new"] - j["legacy"]).mean()),
                     "max_abs_diff": float((j["new"] - j["legacy"]).abs().max()),
                     "best_lag_days": int(best[0]), "corr_best_lag": float(best[1])})
    return pd.DataFrame(rows)
