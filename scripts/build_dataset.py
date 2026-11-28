"""
Build data/processed/DATA26_v3.csv from the official sources.

    python -m scripts.build_dataset --sources config/data_sources.yaml

Inputs (downloaded manually; see DATA_SOURCES.md):
    HYDAT SQLite                  approved daily discharge, levels, symbols
    Water Office real-time CSV    provisional unit values after the last
                                  approved day (2025-2026)
    Supplementary daily CSV       daily means from another provider, used
                                  only on the configured days without Water
                                  Office discharge.
    ERA5 (CDS)                    single levels over the R0 box, 6-hourly,
                                  one ZIP per year; daily mean on the local
                                  day (src/data/era5.py)

Outputs:
    data/processed/DATA26_v3.csv               model table (Year, Month, Day,
        Qobs_*, t2m, d2m, tsn, sd, sp, u10, v10, flags)
    data/processed/DATA26_v3.manifest.json     SHA-256 of all inputs, HYDAT
        version, last approved day per station, ERA5 coverage
    data/processed/DATA26_v3_qc.csv            QC flags (report only; no value
        is modified)
    data/processed/DATA26_v3_vs_legacy.csv     agreement with legacy DATA26
    data/processed/levels_07DA001_daily.csv    daily min/mean/max water level,
        assumed datum and CGVD2013 (+235.776 m, WSC)
    data/processed/flow_07DA001_daily_stats.csv daily min/mean/max discharge
        from unit values (for the observed-discharge diagnostic)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import wsc
from src.data.era5 import STATE_VARS, compare_with_legacy, daily_from_files

log = logging.getLogger("build_dataset")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def apply_supplementary_daily(s: pd.DataFrame, stn: str, entries, manifest) -> pd.DataFrame:
    for e in entries or []:
        if e["station"] != stn:
            continue
        if not Path(e["file"]).exists():
            log.warning(f"{stn}: supplementary file {e['file']} not found; not used")
            continue
        a, b = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        in_period = (s.index >= a) & (s.index <= b)
        approved = s.loc[in_period, "status"].str.startswith("approved")
        if approved.any():
            raise ValueError(f"{stn}: supplementary period {a.date()}..{b.date()} contains "
                             f"{int(approved.sum())} approved days, which are never replaced")
        sup = wsc.read_daily_mean_csv(e["file"], "flow").set_index("date")["value"]
        days = pd.date_range(a, b, freq="D")
        use = sup.reindex(days).dropna()
        missing = days.difference(use.index)
        if len(missing):
            log.warning(f"{stn}: the supplementary file lacks {len(missing)} days of "
                        f"{a.date()}..{b.date()}, first {missing[:5].date.tolist()}")
        rep = in_period & s.index.isin(use.index)
        replaced = s.loc[rep]
        outside = sup[(sup.index < a) | (sup.index > b)]
        cmp = pd.DataFrame({"supplementary": outside,
                            "official": s["value"].reindex(outside.index)}).dropna()
        cmp["diff"] = cmp["supplementary"] - cmp["official"]
        big = cmp[cmp["diff"].abs() > 0.01 * cmp["official"].abs()]
        if len(big):
            log.warning(f"{stn}: the supplementary file differs by more than 1 % from the "
                        f"official daily values on {len(big)} days outside {a.date()}..{b.date()} "
                        f"(not used there): " + ", ".join(
                            f"{d.date()} {r['supplementary']:g} vs {r['official']:.4g}"
                            for d, r in big.iterrows()))
        s = pd.concat([s[~rep], pd.DataFrame({"value": use, "symbol": None,
                                              "status": e["status"]})]).sort_index()
        manifest["inputs"][e["file"]] = sha(e["file"])
        manifest.setdefault("supplementary_daily", []).append({
            "station": stn, "file": e["file"], "status": e["status"],
            "period": [str(a.date()), str(b.date())], "n_days_used": int(len(use)),
            "days_of_period_missing_in_file": [str(d.date()) for d in missing],
            "official_values_replaced": [
                {"date": str(d.date()), "value": float(r["value"]), "status": r["status"]}
                for d, r in replaced.iterrows()],
            "comparison_outside_period": [
                {"date": str(d.date()), "supplementary": float(r["supplementary"]),
                 "official": float(r["official"]), "diff": float(r["diff"])}
                for d, r in cmp.iterrows()]})
        log.info(f"{stn}: {len(use)} daily values from {e['file']} on {a.date()}..{b.date()} "
                 f"({len(replaced)} official values replaced)")
    return s


def discharge_series(cfg, col, stn, start, end, manifest):
    hy = wsc.hydat_daily(cfg["hydat"]["sqlite"], stn, "flow")
    hy = hy.dropna(subset=["value"]).set_index("date")
    last_approved = hy.index.max()
    s = pd.DataFrame({"value": hy["value"], "symbol": hy["symbol"],
                      "status": "approved (HYDAT)"})
    hist_path = cfg.get("historical_daily", {}).get(stn)
    if hist_path and Path(hist_path).exists():
        hd = wsc.read_historical_daily_csv(hist_path, "flow").set_index("date")
        hd = hd[hd.index > last_approved]
        if len(hd):
            s = pd.concat([s, pd.DataFrame({"value": hd["value"], "symbol": hd["symbol"],
                                            "status": "approved (Water Office historical)"})])
            last_approved = hd.index.max()
        manifest["inputs"][hist_path] = sha(hist_path)
    rt_path = cfg["realtime"]["discharge"].get(stn)
    if rt_path and glob.glob(rt_path):
        uv = wsc.read_realtime_many(rt_path, "flow")
        d = wsc.daily_from_unit_values(uv)
        d = d[d.index > last_approved]
        rt = pd.DataFrame({"value": d["mean"], "symbol": None,
                           "status": "provisional (real-time daily mean of unit values)"})
        s = pd.concat([s, rt])
        for f in glob.glob(rt_path):
            manifest["inputs"][f] = sha(f)
    else:
        log.warning(f"{stn}: no real-time file; table ends {last_approved.date()}")
    entries = cfg.get("supplementary_daily") or []
    s = apply_supplementary_daily(s, stn, entries, manifest)
    s = s.loc[start:end]
    gaps = pd.date_range(start, min(pd.Timestamp(end), s.index.max()), freq="D").difference(s.index)
    if len(gaps):
        log.warning(f"{stn}: {len(gaps)} missing days, first {gaps[:5].date.tolist()}")
    manifest["stations"][stn] = {
        "n_missing_days": int(len(gaps)),
        "column": col, "last_approved_day": str(last_approved.date()),
        "first_day": str(s.index.min().date()), "last_day": str(s.index.max().date()),
        "n_B_days": int((s["symbol"] == "B").sum()),
        "n_provisional_days": int(s["status"].str.startswith("provisional").sum()),
        "n_supplementary_days": int(s["status"].isin(
            [e["status"] for e in entries if e["station"] == stn]).sum())}
    return s


def qc_report(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    if {"t2m", "d2m"} <= set(df.columns):
        for d in df.index[df["d2m"] > df["t2m"] + 0.5]:
            rows.append({"date": d.date(), "variable": "d2m-t2m",
                         "value": df.at[d, "d2m"] - df.at[d, "t2m"],
                         "check": "dew point above air temperature (> 0.5 degC)"})
    ref = df.loc[:"2018-12-31"]
    for c in cols:
        lo, hi = ref[c].min(), ref[c].max()
        bad = df.index[(df[c] < lo) | (df[c] > hi)]
        for d in bad:
            rows.append({"date": d.date(), "variable": c, "value": df.at[d, c],
                         "check": f"outside 1958-2018 range [{lo:.3g}, {hi:.3g}]"})
    if "sp" in df:
        med = df["sp"].rolling(31, center=True, min_periods=10).median()
        mad = (df["sp"] - med).abs().rolling(31, center=True, min_periods=10).median()
        z = (df["sp"] - med) / (1.4826 * mad)
        for d in df.index[z.abs() > 8]:
            rows.append({"date": d.date(), "variable": "sp", "value": df.at[d, "sp"],
                         "check": f"robust z = {z[d]:.1f} vs 31-day median"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="config/data_sources.yaml")
    ap.add_argument("--out", default="data/processed/DATA26_v3.csv")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    cfg = yaml.safe_load(open(a.sources))
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"inputs": {}, "stations": {}, "period": cfg["period"]}

    db = cfg["hydat"]["sqlite"]
    manifest["inputs"][db] = sha(db)
    manifest["hydat_version"] = wsc.hydat_version(db)

    # ---- Discharge -----------------------------------------------------
    table = pd.DataFrame(index=pd.date_range(start, end, freq="D"))
    for col, stn in cfg["stations"].items():
        s = discharge_series(cfg, col, stn, start, end, manifest)
        table[col] = s["value"]
        table[f"{col}_symbol"] = s["symbol"]
        table[f"{col}_status"] = s["status"]

    # ---- ERA5 ----------------------------------------------------------
    era, info = daily_from_files(cfg["era5"]["files"],
                                 utc_offset_hours=cfg["era5"].get("utc_offset_hours", -6))
    for f in info["files"]:
        manifest["inputs"][f] = sha(f)
    manifest["era5"] = {k: v for k, v in info.items() if k != "files"}
    era5t = [d for d in info["days_with_ERA5T_values"] if start <= d <= end]
    if era5t:
        log.warning(f"ERA5: {len(era5t)} days of the period contain preliminary ERA5T "
                    f"values (expver != 0001), first {era5t[0]}")
    for v in STATE_VARS:
        if v in era:
            table[v] = era[v].reindex(table.index)

    missing = table[list(cfg["stations"]) + STATE_VARS].isna().sum()
    manifest["missing_values"] = {k: int(v) for k, v in missing.items()}
    if missing.any():
        log.warning(f"Missing values (rows will be skipped by the model): "
                    f"{missing[missing > 0].to_dict()}")

    t = table.copy()
    t.insert(0, "Day", t.index.day)
    t.insert(0, "Month", t.index.month)
    t.insert(0, "Year", t.index.year)
    t.to_csv(out, index=False, float_format="%.6g")
    manifest["output"] = {str(out): sha(out)}

    qc = qc_report(table, list(cfg["stations"]) + STATE_VARS)
    qc.to_csv(out.with_name(out.stem + "_qc.csv"), index=False)
    leg = pd.read_csv(cfg["legacy_table"])
    leg.index = pd.to_datetime(leg[["Year", "Month", "Day"]])
    comp = compare_with_legacy(table, leg)
    for col in cfg["stations"]:
        j = pd.concat([table[col], leg[col]], axis=1, keys=["new", "legacy"]).dropna()
        for per, sub in (("<=2025", j.loc[:"2025-12-31"]), ("2026", j.loc["2026":])):
            if len(sub):
                comp = pd.concat([comp, pd.DataFrame([{
                    "variable": f"{col} {per}", "n_days": len(sub),
                    "corr_lag0": sub["new"].corr(sub["legacy"]),
                    "mean_diff_new_minus_legacy": (sub["new"] - sub["legacy"]).mean(),
                    "max_abs_diff": (sub["new"] - sub["legacy"]).abs().max()}])])
    comp.to_csv(out.with_name(out.stem + "_vs_legacy.csv"), index=False)
    log.info("\n" + comp.to_string(index=False))

    # ---- 07DA001 water level and discharge statistics -----------------
    dat = cfg["datum_07DA001"]
    lvl_rows = []
    try:
        hl = wsc.hydat_daily(db, "07DA001", "level").set_index("date")
        lvl = pd.DataFrame({"mean_assumed": hl["value"], "symbol": hl["symbol"],
                            "source": "HYDAT daily mean"})
        lvl_rows.append(lvl)
    except ValueError as e:
        log.warning(str(e))

    hp = cfg.get("historical_daily", {}).get("07DA001")
    if hp and Path(hp).exists():
        try:
            hd = wsc.read_historical_daily_csv(hp, "level").set_index("date")
            last = max((r.index.max() for r in lvl_rows), default=pd.Timestamp("1900-01-01"))
            hd = hd[hd.index > last]
            if len(hd):
                lvl_rows.append(pd.DataFrame({"mean_assumed": hd["value"], "symbol": hd["symbol"],
                                              "source": "Water Office historical daily mean"}))
        except (ValueError, KeyError) as e:
            log.warning(f"{hp}: no water-level rows ({e})")
    lp = cfg["realtime"]["level"].get("07DA001")
    if lp and glob.glob(lp):
        d = wsc.daily_from_unit_values(wsc.read_realtime_many(lp, "level"))
        lvl_rows.append(pd.DataFrame({
            "n_values": d["n_values"], "min_assumed": d["min"],
            "mean_assumed": d["mean"], "max_assumed": d["max"],
            "approval": d.get("approval"), "source": "Water Office unit values"}))
        for f in glob.glob(lp):
            manifest["inputs"][f] = sha(f)
    if lvl_rows:
        L = pd.concat(lvl_rows)
        L = L[~L.index.duplicated(keep="last")].sort_index()
        for c in ("min", "mean", "max"):
            if f"{c}_assumed" in L:
                L[f"{c}_CGVD2013"] = L[f"{c}_assumed"] + dat["add_m"]
        L.attrs = {}
        L.to_csv(out.parent / "levels_07DA001_daily.csv", index_label="date")
        peaks = wsc.hydat_annual_peaks(db, "07DA001")
        peaks.to_csv(out.parent / "annual_peaks_07DA001_hydat.csv", index=False)
        conv = wsc.hydat_datum_conversions(db, "07DA001")
        conv.to_csv(out.parent / "datum_conversions_07DA001_hydat.csv", index=False)
        manifest["datum_07DA001"] = dat
    fp = cfg["realtime"]["discharge"].get("07DA001")
    if fp and glob.glob(fp):
        d = wsc.daily_from_unit_values(wsc.read_realtime_many(fp, "flow"))
        d.to_csv(out.parent / "flow_07DA001_daily_stats.csv", index_label="date")

    with open(out.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    log.info(f"Wrote {out} and manifest.")


if __name__ == "__main__":
    main()
