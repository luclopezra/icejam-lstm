"""
Two official sources are supported:

1. HYDAT - the National Water Data Archive, distributed by ECCC as a SQLite
   file (``Hydat.sqlite3``). 
2. Water Office real-time data (wateroffice.ec.gc.ca, "Real-Time Data" for
   a station, CSV download). 

Reference
---------
de Rham, L., Dibike, Y., Beltaos, S., Peters, D., Bonsal, B., Prowse, T.
    (2020). A Canadian river ice database from the National Hydrometric
    Program archives. Earth System Science Data 12, 1835-1860.
    doi:10.5194/essd-12-1835-2020
"""
from __future__ import annotations

import io
import logging
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

LOCAL_STANDARD_OFFSET = "-07:00"


# --------------------------------------------------------------------------
# HYDAT (SQLite)
# --------------------------------------------------------------------------
def hydat_version(db: str | Path) -> dict:
    with sqlite3.connect(str(db)) as con:
        try:
            v = pd.read_sql("SELECT * FROM VERSION", con)
            return {k: str(v.iloc[0][k]) for k in v.columns}
        except Exception as e:  # pragma: no cover
            return {"error": str(e)}


def _wide_to_long(df: pd.DataFrame, value_prefix: str, symbol_prefix: str,
                  station: str) -> pd.DataFrame:
    rows = []
    vcols = sorted([c for c in df.columns if re.fullmatch(value_prefix + r"\d+", c)],
                   key=lambda c: int(re.findall(r"\d+", c)[0]))
    for _, r in df.iterrows():
        y, m = int(r["YEAR"]), int(r["MONTH"])
        ndays = pd.Period(f"{y}-{m:02d}").days_in_month
        for c in vcols:
            d = int(re.findall(r"\d+", c)[0])
            if d > ndays:
                continue
            sym = r.get(f"{symbol_prefix}{d}")
            rows.append((pd.Timestamp(y, m, d), r[c],
                         None if pd.isna(sym) else str(sym)))
    out = pd.DataFrame(rows, columns=["date", "value", "symbol"])
    out["station"] = station
    return out.sort_values("date").reset_index(drop=True)


def hydat_daily(db: str | Path, station: str, kind: str = "flow") -> pd.DataFrame:
    """Daily approved values of one station: columns date, value, symbol."""
    table, vp, sp = {"flow": ("DLY_FLOWS", "FLOW", "FLOW_SYMBOL"),
                     "level": ("DLY_LEVELS", "LEVEL", "LEVEL_SYMBOL")}[kind]
    with sqlite3.connect(str(db)) as con:
        df = pd.read_sql(f"SELECT * FROM {table} WHERE STATION_NUMBER = ?",
                         con, params=(station,))
    if df.empty:
        raise ValueError(f"No {kind} data for {station} in {db}")
    return _wide_to_long(df, vp, sp, station)


def hydat_annual_peaks(db: str | Path, station: str) -> pd.DataFrame:
    """Annual instantaneous extremes (DATA_TYPE Q or H; PEAK_CODE H or L)."""
    with sqlite3.connect(str(db)) as con:
        try:
            return pd.read_sql("SELECT * FROM ANNUAL_INSTANT_PEAKS WHERE "
                               "STATION_NUMBER = ?", con, params=(station,))
        except Exception as e:  # pragma: no cover
            log.warning(f"HYDAT annual peaks not readable: {e}")
            return pd.DataFrame()


def hydat_datum_conversions(db: str | Path, station: str) -> pd.DataFrame:
    """Datum conversions stored in HYDAT for a station (if any)."""
    with sqlite3.connect(str(db)) as con:
        try:
            q = ("SELECT c.*, f.DATUM_EN AS DATUM_FROM, t.DATUM_EN AS DATUM_TO "
                 "FROM STN_DATUM_CONVERSION c "
                 "LEFT JOIN DATUM_LIST f ON c.DATUM_ID_FROM = f.DATUM_ID "
                 "LEFT JOIN DATUM_LIST t ON c.DATUM_ID_TO = t.DATUM_ID "
                 "WHERE c.STATION_NUMBER = ?")
            return pd.read_sql(q, con, params=(station,))
        except Exception as e:  # pragma: no cover
            log.warning(f"HYDAT datum table not readable: {e}")
            return pd.DataFrame()


# --------------------------------------------------------------------------
# Water Office real-time CSV (unit values)
# --------------------------------------------------------------------------
_PARAM_CODES = {"level": {"46"}, "flow": {"47"}}
_NAME_PATTERNS = {"level": r"water\s*level|niveau", "flow": r"discharge|d[ée]bit"}


def read_realtime_csv(path: str | Path, kind: str) -> pd.DataFrame:
    """
    Unit values from a Water Office real-time CSV download.
    Returns columns: time_utc (tz-aware UTC), value, approval (if present).
    """
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines()
    hdr = next((i for i, l in enumerate(lines)
                if re.search(r"(^|,)\s*\"?date", l, re.I)), None)
    if hdr is None:
        raise ValueError(f"{path}: no header row with a 'Date' column found. "
                         "Provide the normalised format (DATA_SOURCES.md).")
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    dcol = next(c for c in df.columns if re.search(r"date", c, re.I))
    pcol = next((c for c in df.columns if re.search(r"^param", c, re.I)), None)
    if pcol is not None:
        vcol = next(c for c in df.columns if re.search(r"^value", c, re.I))
        codes = df[pcol].str.strip()
        sel = codes.isin(_PARAM_CODES[kind]) | codes.str.contains(
            _NAME_PATTERNS[kind], case=False, regex=True, na=False)
        df = df[sel]
    else:
        vcol = next((c for c in df.columns
                     if re.search(_NAME_PATTERNS[kind], c, re.I)), None)
        if vcol is None:
            vcol = next((c for c in df.columns if c.lower() in ("value", "valeur")), None)
        if vcol is None:
            raise ValueError(f"{path}: cannot identify the {kind} value column "
                             f"among {list(df.columns)}")
    acol = next((c for c in df.columns if re.search(r"approv", c, re.I)), None)
    raw = df[dcol].str.strip()
    has_offset = raw.str.contains(r"(?:[+-]\d\d:?\d\d|Z)$", regex=True, na=False)
    if has_offset.all():
        t = pd.to_datetime(raw, utc=True, errors="coerce")
    else:
        log.warning(f"{path}: timestamps without UTC offset; assumed local "
                    f"standard time (UTC{LOCAL_STANDARD_OFFSET}).")
        t = pd.to_datetime(raw, errors="coerce").dt.tz_localize("Etc/GMT+7")
    out = pd.DataFrame({"time_utc": t.dt.tz_convert("UTC"),
                        "value": pd.to_numeric(df[vcol], errors="coerce")})
    if acol:
        out["approval"] = df[acol].values
    out = out.dropna(subset=["time_utc", "value"]).sort_values("time_utc")
    log.info(f"{path}: {len(out)} {kind} unit values "
             f"{out.time_utc.min()} -> {out.time_utc.max()}")
    return out.reset_index(drop=True)


def read_normalised_csv(path: str | Path) -> pd.DataFrame:
    """Fallback: CSV with columns datetime (ISO 8601 with offset), value[, flag]."""
    df = pd.read_csv(path)
    t = pd.to_datetime(df["datetime"], utc=True)
    out = pd.DataFrame({"time_utc": t, "value": pd.to_numeric(df["value"])})
    if "flag" in df.columns:
        out["approval"] = df["flag"].astype(str)
    return out.dropna().sort_values("time_utc").reset_index(drop=True)


def daily_from_unit_values(uv: pd.DataFrame) -> pd.DataFrame:
    """Daily min/mean/max on the local-standard-time day (UTC-7)."""
    t_local = uv["time_utc"].dt.tz_convert("Etc/GMT+7")   # = UTC-7, no DST
    g = uv.groupby(t_local.dt.date)["value"]
    out = pd.DataFrame({"n_values": g.size(), "min": g.min(), "mean": g.mean(),
                        "max": g.max()})
    out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    if "approval" in uv.columns:
        out["approval"] = uv.groupby(t_local.dt.date)["approval"].agg(
            lambda s: ";".join(sorted(set(map(str, s))))).values
    return out


# --------------------------------------------------------------------------
# Water Office historical daily CSV ("Historical Data" > Daily > CSV)
# --------------------------------------------------------------------------
def read_historical_daily_csv(path: str | Path, kind: str = "flow") -> pd.DataFrame:
    """
    Approved daily values downloaded from the Water Office "Historical Data"
    page (rows ``ID,PARAM,Date,Value,SYM``; PARAM 1 = discharge,
    2 = water level). Returns columns date, value, symbol.
    """
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    hdr = next((i for i, l in enumerate(lines)
                if re.search(r"param", l, re.I) and re.search(r"date", l, re.I)), None)
    if hdr is None:
        raise ValueError(f"{path}: header 'ID,PARAM,Date,Value,SYM' not found.")
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    code = {"flow": "1", "level": "2"}[kind]
    df = df[df["PARAM"].str.strip() == code]
    out = pd.DataFrame({
        "date": pd.to_datetime(df["DATE"].str.strip(), format="mixed"),
        "value": pd.to_numeric(df["VALUE"], errors="coerce"),
        "symbol": df["SYM"].str.strip().replace("", None) if "SYM" in df else None})
    return out.dropna(subset=["value"]).sort_values("date").reset_index(drop=True)


def read_realtime_many(pattern: str | Path, kind: str) -> pd.DataFrame:
    """Read one or several real-time CSV files (glob pattern); drop duplicates."""
    import glob as _glob
    files = sorted(_glob.glob(str(pattern)))
    if not files:
        raise FileNotFoundError(f"No real-time file matches {pattern}")
    uv = pd.concat([read_realtime_csv(f, kind) for f in files], ignore_index=True)
    uv = uv.drop_duplicates(subset=["time_utc"], keep="last").sort_values("time_utc")
    return uv.reset_index(drop=True)


# --------------------------------------------------------------------------
# Daily mean values in the layout of the Water Office real-time daily CSV
# --------------------------------------------------------------------------
_DAILY_PARAM_CODES = {"level": {"3"}, "flow": {"6"}}
_UNIT_PATTERNS = {"level": r"\(m\)", "flow": r"m³/s|m3/s"}


def read_daily_mean_csv(path: str | Path, kind: str = "flow") -> pd.DataFrame:
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    hdr = next((i for i, l in enumerate(lines)
                if re.match(r'\s*"?date', l, re.I) and re.search(r"valu", l, re.I)), None)
    if hdr is None:
        raise ValueError(f"{path}: no header row with 'Date' and 'Value' columns found.")
    sep = ";" if lines[hdr].count(";") > lines[hdr].count(",") else ","
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=sep, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    dcol = next(c for c in df.columns if re.search(r"date", c, re.I))
    vcol = next(c for c in df.columns if re.search(r"^valu", c, re.I))
    if not re.search(_UNIT_PATTERNS[kind], vcol):
        raise ValueError(f"{path}: value column {vcol!r} is not in the units of {kind}.")
    pcol = next((c for c in df.columns if re.search(r"^param", c, re.I)), None)
    if pcol is not None:
        df = df[df[pcol].str.strip().isin(_DAILY_PARAM_CODES[kind])]
    df = df[df[dcol].notna() & (df[dcol].str.strip() != "")]
    raw = df[vcol].fillna("").str.strip()
    value = pd.to_numeric(raw, errors="coerce")
    bad = value.isna() & (raw != "")
    if bad.any():
        raise ValueError(f"{path}: values that are not numbers: {raw[bad].tolist()[:5]}")
    out = pd.DataFrame({"date": pd.to_datetime(df[dcol].str.strip(), format="ISO8601").dt.normalize(),
                        "value": value})
    out = out.dropna().sort_values("date").reset_index(drop=True)
    if out["date"].duplicated().any():
        raise ValueError(f"{path}: repeated dates "
                         f"{out.loc[out['date'].duplicated(), 'date'].dt.date.tolist()[:5]}")
    log.info(f"{path}: {len(out)} daily {kind} values "
             f"{out['date'].min().date()} -> {out['date'].max().date()}")
    return out
