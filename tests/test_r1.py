"""
    python -m pytest -q tests
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _synthetic_table(n_days=3 * 365 + 60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n_days, freq="D")
    q = 200 + 100 * np.sin(np.arange(n_days) / 58.0) + rng.normal(0, 5, n_days)
    return pd.DataFrame({"Qobs_fortmcmurray": q, "Qobs_athabasca": q * 0.6,
                         "Qobs_clearwater": q * 0.2, "t2m": rng.normal(0, 1, n_days)},
                        index=idx)


def test_purged_splits_and_window_count():
    from src.utils.data_processing import build_datasets
    df = _synthetic_table()
    L, H = 60, 5
    s = build_datasets(df, "Qobs_fortmcmurray", ["Qobs_athabasca", "Qobs_clearwater", "t2m"],
                       train_end="2001-06-30", valid_end="2002-03-31",
                       test_end="2003-02-28", window_size=L, n_horizons=H)
    assert s.X_all.shape[0] == len(df) - L + 1          # R0 had one window less
    assert s.issue_train.max() + np.timedelta64(H, "D") <= np.datetime64("2001-06-30")
    assert (s.issue_valid + np.timedelta64(1, "D")).min() > np.datetime64("2001-06-30")
    assert (s.issue_valid + np.timedelta64(H, "D")).max() <= np.datetime64("2002-03-31")
    td = s.target_dates()[s.split_mask("test")]
    assert td.min() > np.datetime64("2002-03-31") and td.max() <= np.datetime64("2003-02-28")
    q = df["Qobs_fortmcmurray"].loc[:"2001-06-30"]       # scaler includes train_end
    assert np.isclose(s.scaler_target.data_max_[0], q.max())


def test_crps_and_pit():
    from src.utils.prob_metrics import crps_sample, pit
    x = np.random.default_rng(1).normal(0, 1, 100000)
    assert abs(crps_sample(x, 0.0) - (2 / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))) < 0.005
    assert abs(pit(x, 0.0) - 0.5) < 0.01


def test_gev_lmoments_recovers_parameters():
    from scipy import stats
    from src.integration.gev import fit_gev_lmoments
    x = stats.genextreme.rvs(c=-0.2, loc=500, scale=250, size=200000,
                             random_state=np.random.default_rng(2))
    p = fit_gev_lmoments(x)
    assert abs(p.xi - 0.2) < 0.02 and abs(p.loc - 500) < 5 and abs(p.scale - 250) < 5


def test_realtime_and_historical_readers(tmp_path):
    from src.data.wsc import (daily_from_unit_values, read_historical_daily_csv,
                              read_realtime_csv)
    rt = tmp_path / "rt.csv"
    rt.write_text("ID,Date,Parameter/Paramètre,Value/Valeur,Approval/Approbation\n"
                  "07DA001,2026-04-27T00:00:00-07:00,46,3.0,Provisional\n"
                  "07DA001,2026-04-27T12:00:00-07:00,46,7.0,Provisional\n"
                  "07DA001,2026-04-27T12:00:00-07:00,47,900,Provisional\n",
                  encoding="utf-8")
    d = daily_from_unit_values(read_realtime_csv(rt, "level"))
    assert d.loc["2026-04-27", "max"] == 7.0 and d.loc["2026-04-27", "n_values"] == 2
    hd = tmp_path / "hd.csv"
    hd.write_text(" Discharge / Débit (cms; m³/s)\nID,PARAM,Date,Value,SYM\n"
                  "07DA001,1,2025/04/12,299,B\n07DA001,2,2025/04/12,2.4,\n",
                  encoding="utf-8")
    h = read_historical_daily_csv(hd, "flow")
    assert len(h) == 1 and h.value.iloc[0] == 299 and h.symbol.iloc[0] == "B"


def test_supplementary_daily_values(tmp_path):
    from scripts.build_dataset import apply_supplementary_daily
    from src.data.wsc import read_daily_mean_csv
    # layout of the supplementary file (semicolons, no Parameter column)
    f = tmp_path / "sup.csv"
    f.write_text("Real-time data - subject to revision;\n;\n"
                 '"6,""Discharge (daily mean values)"",m³/s";\n;\n'
                 "Date (MST);Value (m³/s)\n2026-03-09;76.6\n2026-03-10;80\n"
                 "2026-03-11;101\n2026-03-12;101.5\n2026-03-13;100\n", encoding="utf-8")
    d = read_daily_mean_csv(f, "flow")
    assert len(d) == 5 and d.value.iloc[3] == 101.5
    with pytest.raises(ValueError):
        read_daily_mean_csv(f, "level")                  # m³/s is not a water level
    # Water Office daily-mean layout (commas, Parameter column)
    q = tmp_path / "qrd.csv"
    q.write_text("Date (MST),Parameter ,Value (m³/s)\n2026-05-02 00:00:00,6,884\n"
                 "2026-05-03 00:00:00,3,2.6\n", encoding="utf-8")
    assert read_daily_mean_csv(q, "flow").value.tolist() == [884.0]
    bad = tmp_path / "bad.csv"
    bad.write_text("Date (MST);Value (m³/s)\n2026-03-09;76,6\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_daily_mean_csv(bad, "flow")                 # decimal comma: refused
    s = pd.DataFrame({"value": [70.0, 76.6, 76.1, 75.7], "symbol": None,
                      "status": ["approved (HYDAT)"] + ["provisional (rt)"] * 3},
                     index=pd.date_range("2026-03-08", periods=4, freq="D"))
    e = {"station": "07BE001", "file": str(f), "start": "2026-03-11", "end": "2026-03-13",
         "status": "provisional (supplementary)"}
    man = {"inputs": {}}
    out = apply_supplementary_daily(s, "07BE001", [e], man)
    assert out.loc["2026-03-11", "value"] == 101 and out.loc["2026-03-13", "value"] == 100
    assert out.loc["2026-03-12", "status"] == "provisional (supplementary)"
    assert out.loc["2026-03-10", "value"] == 76.1        # outside the period: official kept
    assert apply_supplementary_daily(s, "07CD001", [e], {"inputs": {}}).equals(s)
    rec = man["supplementary_daily"][0]
    assert rec["n_days_used"] == 3 and rec["official_values_replaced"][0]["value"] == 75.7
    assert [r["date"] for r in rec["comparison_outside_period"]] == ["2026-03-09", "2026-03-10"]
    with pytest.raises(ValueError):                      # approved days are never replaced
        apply_supplementary_daily(s, "07BE001", [dict(e, start="2026-03-08")], {"inputs": {}})


def test_hydat_reader(tmp_path):
    from src.data.wsc import hydat_daily
    db = tmp_path / "h.sqlite3"
    cols = ["STATION_NUMBER", "YEAR", "MONTH"] + \
        [f"FLOW{i}" for i in range(1, 32)] + [f"FLOW_SYMBOL{i}" for i in range(1, 32)]
    row = ["07DA001", 2020, 2] + [float(i) for i in range(1, 32)] + ["B"] * 31
    with sqlite3.connect(db) as con:
        pd.DataFrame([row], columns=cols).to_sql("DLY_FLOWS", con, index=False)
    d = hydat_daily(db, "07DA001", "flow")
    assert len(d) == 29 and d.value.iloc[-1] == 29.0 and (d.symbol == "B").all()


def test_era5_daily(tmp_path):
    import zipfile
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from src.data.era5 import daily_from_files
    t = pd.date_range("2020-01-01 00:00", "2020-01-04 18:00", freq="6h")
    lat, lon = [56.0, 55.75, 50.0], [-112.0, -111.75]       # 50 N lies outside the box
    shape = (len(t), 3, 2)
    k = np.arange(len(t), dtype=float)[:, None, None] * np.ones(shape)
    ds = xr.Dataset({v: (("valid_time", "latitude", "longitude"), 273.15 + k)
                     for v in ["t2m", "d2m", "tsn"]},
                    coords={"valid_time": t, "latitude": lat, "longitude": lon})
    ds["t2m"][:, 2, :] = 999.0                                 # must not enter the box mean
    ds["sd"] = (("valid_time", "latitude", "longitude"), np.full(shape, 0.05))
    for v in ["sp", "u10", "v10"]:
        ds[v] = (("valid_time", "latitude", "longitude"), np.ones(shape))
    ev = np.array(["0001"] * (len(t) - 2) + ["0005"] * 2, dtype=object)
    ds = ds.assign_coords(expver=("valid_time", ev))
    acc = xr.Dataset({"tp": (("valid_time", "latitude", "longitude"), np.full(shape, 0.001))},
                     coords={"valid_time": t, "latitude": lat, "longitude": lon})
    ds.to_netcdf(tmp_path / "data_stream-oper_stepType-instant.nc")
    acc.to_netcdf(tmp_path / "data_stream-oper_stepType-accum.nc")
    (tmp_path / "era5").mkdir()
    with zipfile.ZipFile(tmp_path / "era5" / "ERA5_Canada_2020.zip", "w") as z:
        for m in ("instant", "accum"):
            z.write(tmp_path / f"data_stream-oper_stepType-{m}.nc",
                    f"data_stream-oper_stepType-{m}.nc")
    d, info = daily_from_files(str(tmp_path / "era5" / "ERA5_Canada_*.zip"), utc_offset_hours=-6)
    assert info["values_per_day"] == 4 and info["utc_offset_hours"] == -6
    # day 2020-01-02 (local) = steps 2020-01-02 06/12/18 UTC + 2020-01-03 00 UTC = k 5, 6, 7, 8
    assert np.isclose(d.loc["2020-01-02", "t2m"], 6.5)
    assert np.isclose(d.loc["2020-01-01", "t2m"], 2.5)        # k 1, 2, 3, 4
    assert np.isclose(d.loc["2020-01-02", "sd"], 50.0)
    assert np.isnan(d.loc["2019-12-31", "t2m"])                # only 00 UTC of 01-01
    assert np.isnan(d.loc["2020-01-04", "t2m"])                # 00 UTC of 01-05 missing
    assert "tp" not in d.columns
    assert info["days_with_ERA5T_values"] == ["2020-01-04"]
    # UTC day would give 1.5 for 2020-01-01 (k 0..3): the offset matters
    d0, _ = daily_from_files(str(tmp_path / "era5" / "ERA5_Canada_*.zip"), utc_offset_hours=0)
    assert np.isclose(d0.loc["2020-01-01", "t2m"], 1.5)


def test_emulator_domain_and_scenario():
    import yaml
    from src.integration.emulator_info import describe, feature_domain
    from src.integration.gev import fit_gev_lmoments
    from src.integration.stochastic_model import (ScenarioInputs, load_pickle_model,
                                                  run_scenario)
    pkl = ROOT / "data/raw/trained_model.pkl"
    if not pkl.exists():
        pytest.skip("trained_model.pkl not present")
    m = load_pickle_model(pkl)
    dom = feature_domain(m)
    d = {r.feature: (r.threshold_min, r.threshold_max) for r in dom.itertuples()}
    assert 250 < d["Q"][0] < 251
    info = describe(m, pkl)
    assert info["max_depth"] == 10 and info["training_samples_per_tree"] == 5250
    cfg = yaml.safe_load(open(ROOT / "config/icejam_config.yaml"))
    gev = fit_gev_lmoments(cfg["event_flows"])
    inp = ScenarioInputs("t", "base", "2025-04-13", "2025-04-11", 100.0, 700.0, 550, 800)
    r = run_scenario(inp, m, cfg, gev, d, seed=1, n_samples=500)
    assert r.q_samples.min() >= d["Q"][0] and r.q_samples.max() <= 700.0
    assert 0 < r.summary["share_interval_outside_domain"] < 1


def test_build_dataset_end_to_end(tmp_path, monkeypatch):
    """Runs scripts/build_dataset.py on synthetic fixtures (format test)."""
    xr = pytest.importorskip("xarray")
    import json
    import subprocess
    import yaml
    # HYDAT fixture: Jan-Feb 2020 for three stations, daily levels for 07DA001
    db = tmp_path / "Hydat.sqlite3"
    fcols = ["STATION_NUMBER", "YEAR", "MONTH"] + [f"FLOW{i}" for i in range(1, 32)] + \
        [f"FLOW_SYMBOL{i}" for i in range(1, 32)]
    lcols = ["STATION_NUMBER", "YEAR", "MONTH"] + [f"LEVEL{i}" for i in range(1, 32)] + \
        [f"LEVEL_SYMBOL{i}" for i in range(1, 32)]
    rows = [[st, 2020, m] + [100.0 + i for i in range(31)] + ["B"] * 31
            for st in ("07DA001", "07BE001", "07CD001") for m in (1, 2)]
    with sqlite3.connect(db) as con:
        pd.DataFrame(rows, columns=fcols).to_sql("DLY_FLOWS", con, index=False)
        pd.DataFrame([["07DA001", 2020, m] + [2.0] * 31 + [None] * 31 for m in (1, 2)],
                     columns=lcols).to_sql("DLY_LEVELS", con, index=False)
        pd.DataFrame([{"Version": "test", "Date": "2026-01-01"}]).to_sql("VERSION", con, index=False)
    # hourly fixture up to 2020-03-01 05 UTC: closes the local day 2020-02-29 (UTC-06:00)
    t = pd.date_range("2020-01-01 00:00", "2020-03-01 05:00", freq="h")
    ds = xr.Dataset({v: (("valid_time", "latitude", "longitude"),
                         np.full((len(t), 1, 1), 1.0)) for v in
                     ["t2m", "d2m", "tsn", "sd", "sp", "u10", "v10", "tp"]},
                    coords={"valid_time": t, "latitude": [56.0], "longitude": [-112.0]})
    (tmp_path / "era5").mkdir()
    ds.to_netcdf(tmp_path / "era5" / "era5_box_2020.nc")
    legacy = pd.DataFrame({"Year": [2020], "Month": [1], "Day": [1],
                           "Qobs_fortmcmurray": [100.0], "Qobs_athabasca": [100.0],
                           "Qobs_clearwater": [100.0], "t2m": [0.0], "d2m": [0.0],
                           "tsn": [0.0], "sd": [0.0], "sp": [1.0], "u10": [1.0], "v10": [1.0]})
    legacy.to_csv(tmp_path / "legacy.csv", index=False)
    cfg = yaml.safe_load(open(ROOT / "config/data_sources.yaml"))
    cfg["period"] = {"start": "2020-01-01", "end": "2020-02-29"}
    cfg["hydat"]["sqlite"] = str(db)
    cfg["era5"]["files"] = str(tmp_path / "era5" / "era5_box_*.nc")
    cfg["legacy_table"] = str(tmp_path / "legacy.csv")
    # Water Office historical daily CSV with discharge (PARAM 1) and water
    # level (PARAM 2) after the end of the HYDAT fixture
    hist = tmp_path / "07DA001_daily.csv"
    hist.write_text(" ID,PARAM,Date,Value,SYM\n"
                    "07DA001,1,2020/03/01,150,\n07DA001,2,2020/03/01,3.0,\n"
                    "07DA001,1,2020/03/02,151,\n07DA001,2,2020/03/02,3.1,\n")
    cfg["historical_daily"] = {"07DA001": str(hist)}
    cfg["realtime"] = {"discharge": {}, "level": {}}
    cfg["supplementary_daily"] = []
    yaml.safe_dump(cfg, open(tmp_path / "src.yaml", "w"))
    out = tmp_path / "DATA26_v3.csv"
    r = subprocess.run([sys.executable, "-m", "scripts.build_dataset", "--sources",
                        str(tmp_path / "src.yaml"), "--out", str(out)], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    d = pd.read_csv(out)
    assert len(d) == 60 and d["Qobs_fortmcmurray"].iloc[0] == 100.0
    assert "tp" not in d.columns and d["t2m"].notna().all()
    man = json.load(open(out.with_suffix(".manifest.json")))
    assert man["stations"]["07DA001"]["n_B_days"] == 60
    lv = pd.read_csv(tmp_path / "levels_07DA001_daily.csv")
    assert np.isclose(lv["mean_CGVD2013"].iloc[0], 2.0 + 235.776)
    lv = lv.set_index("date")
    assert np.isclose(lv.loc["2020-03-02", "mean_CGVD2013"], 3.1 + 235.776)
    assert lv.loc["2020-03-01", "source"] == "Water Office historical daily mean"


def test_dewpoint_check_finds_changepoint():
    from src.data.legacy import dewpoint_violations
    idx = pd.date_range("2020-01-01", "2020-06-30", freq="D")
    t2m = np.full(len(idx), -5.0)
    d2m = np.full(len(idx), -10.0)
    d2m[: 60] = 0.0          # impossible days: dew point above air temperature
    df = pd.DataFrame({"Year": idx.year, "Month": idx.month, "Day": idx.day,
                       "t2m": t2m, "d2m": d2m})
    by_year, s = dewpoint_violations(df)
    assert s["n_days_d2m_above_t2m"] == 60
    assert s["first_day_of_first_consistent_run"] == "2020-03-01"
    assert s["share_pct_from"] == 0.0


def test_member_filter_all_horizons():
    from src.training.ensemble import select_members
    rows = []
    for seed, bad_h in ((1, None), (2, 4), (3, None)):
        for h in range(1, 16):
            rows.append({"seed": seed, "split": "valid", "h": h,
                         "NSE": -0.9 if h == bad_h else 0.8})
    per = pd.DataFrame(rows)
    assert select_members(per, 0.0, 1) == [1, 2, 3]       # h = 1 misses it
    assert select_members(per, 0.0, "all") == [1, 3]     # dead output at h = 4


def test_first_order_shares_additive_model():
    from src.integration.stochastic_model import first_order_shares
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"x1": rng.uniform(size=n), "x2": rng.uniform(size=n),
                      "x3": rng.uniform(size=n)})
    s = first_order_shares(X, (2 * X.x1 + X.x2).to_numpy())
    assert abs(s["x1"] - 0.8) < 0.03 and abs(s["x2"] - 0.2) < 0.03
    assert abs(s["x3"]) < 0.01          # no effect -> ~0 after bias adjustment


@pytest.mark.parametrize("strategy", ["direct", "mimo"])
def test_training_strategies_shapes(tmp_path, strategy):
    from src.utils.data_processing import build_datasets
    from src.training.ensemble import TrainingConfig, train_ensemble, weights_file
    df = _synthetic_table()
    H = 3
    s = build_datasets(df, "Qobs_fortmcmurray", ["Qobs_athabasca", "Qobs_clearwater", "t2m"],
                       train_end="2001-06-30", valid_end="2002-03-31",
                       test_end="2003-02-28", window_size=30, n_horizons=H)
    cfg = TrainingConfig(window_size=30, lstm_units=(2,), dropout_rates=(0.0,),
                         epochs=1, batch_size=256, n_outputs=H, strategy=strategy)
    members, preds = train_ensemble(s, cfg, [1, 2], tmp_path)
    assert preds.shape == (2, s.X_all.shape[0], H)
    if strategy == "direct":
        assert all(weights_file(tmp_path, 1, h).exists() for h in range(1, H + 1))
    else:
        assert weights_file(tmp_path, 1).exists()


def test_direct_only_h_then_assemble(tmp_path):
    from src.utils.data_processing import build_datasets
    from src.training.ensemble import TrainingConfig, train_ensemble
    df = _synthetic_table()
    s = build_datasets(df, "Qobs_fortmcmurray", ["Qobs_athabasca", "Qobs_clearwater", "t2m"],
                       train_end="2001-06-30", valid_end="2002-03-31",
                       test_end="2003-02-28", window_size=30, n_horizons=2)
    cfg = TrainingConfig(window_size=30, lstm_units=(2,), dropout_rates=(0.0,),
                         epochs=1, batch_size=256, n_outputs=2, strategy="direct")
    assert train_ensemble(s, cfg, [1], tmp_path, only_h=[2]) == (None, None)
    first = np.load(tmp_path / "preds_seed_1_h2.npy")
    _, preds = train_ensemble(s, cfg, [1], tmp_path)          # trains h=1, reloads h=2
    assert preds.shape == (1, s.X_all.shape[0], 2)
    assert np.array_equal(preds[0, :, 1], first[:, 0])


def test_direct_pipeline_scripts_end_to_end(tmp_path):
    """train (direct) -> make_lstm_outputs -> run_feature_importance on a tiny
    synthetic table; checks the direct-strategy code paths of the scripts."""
    import json
    import subprocess
    import yaml
    df = _synthetic_table(n_days=4 * 365)
    df.insert(0, "Day", df.index.day)
    df.insert(0, "Month", df.index.month)
    df.insert(0, "Year", df.index.year)
    csv = tmp_path / "tiny.csv"
    df.to_csv(csv, index=False)
    cfg = yaml.safe_load(open(ROOT / "config/config.yaml"))
    cfg["paths"] = {"input_csv": str(csv), "output_dir": str(tmp_path / "out")}
    cfg["data"].update({"feature_cols": ["Qobs_athabasca", "Qobs_clearwater", "t2m"],
                        "train_end": "2001-06-30", "valid_end": "2002-06-30",
                        "test_end": "2003-12-31", "n_horizons": 2})
    cfg["model"].update({"window_size": 30, "lstm_units": [2], "dropout_rates": [0.0],
                         "strategy": "direct"})
    cfg["training"].update({"epochs": 1, "batch_size": 256})
    cfg["ensemble"].update({"n_members": 2, "min_valid_nse": -1e9})
    cfg["evaluation"].update({"report_horizons": [1, 2], "fi_repeats": 1,
                              "fi_horizons": [1, 2], "breakup_zoom_years": [2003]})
    yaml.safe_dump(cfg, open(tmp_path / "cfg.yaml", "w"))
    run = tmp_path / "out" / "tiny"
    for cmd in (["scripts.run_ensemble_training", "--config", str(tmp_path / "cfg.yaml"),
                 "--run-name", "tiny"],
                ["scripts.make_lstm_outputs", "--run-dir", str(run)],
                ["scripts.run_feature_importance", "--run-dir", str(run)]):
        r = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True,
                           text=True)
        assert r.returncode == 0, (cmd[0], r.stderr[-3000:])
    assert json.load(open(run / "models" / "strategy.json"))["strategy"] == "direct"
    fi = pd.read_csv(run / "metrics" / "feature_importance.csv")
    assert set(fi.h) == {1, 2} and fi.n_members.max() == 2
    assert (run / "figures" / "fig04_hydrograph_test.pdf").exists()


def test_rivice_sections_table(tmp_path):
    import openpyxl
    from src.integration.sections import distance_km, named_sections, read_sections
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["distance (m)", "Cross section number", "Location Name"])
    for k in range(0, 700):
        ws.append([50 * k, k, {0: "Cascade Rapids", 530: "Confluence", 635: "Gauge"}.get(k)])
    wb.save(tmp_path / "toe.xlsx")
    sec = read_sections(tmp_path / "toe.xlsx")
    ns = named_sections(sec)
    assert ns["Confluence"] == (530, 26500.0) and ns["Gauge"] == (635, 31750.0)
    assert distance_km(sec, 635) - distance_km(sec, 530) == 5.25


def test_regime_table_precipitation(tmp_path, monkeypatch):
    """CHANGELOG row 39: monthly precipitation totals only for complete months,
    normals over winters 1991-2020, day counts that flag partial months."""
    from scripts import make_regime_table as mrt
    idx = pd.date_range("1990-11-01", "2026-05-05", freq="D")
    tab = pd.DataFrame({"Year": idx.year, "Month": idx.month, "Day": idx.day,
                        "Qobs_fortmcmurray": 300.0, "Qobs_athabasca": 200.0,
                        "Qobs_clearwater": 100.0, "t2m": -5.0, "sd": 20.0})
    tab.to_csv(tmp_path / "table.csv", index=False)
    p = pd.DataFrame({"date": idx, "P_chirps_mm": 1.0})
    p = p[p.date != "2025-01-15"]                   # one missing day
    p.to_csv(tmp_path / "p.csv", index=False)
    out = tmp_path / "regime" / "tableS1_regime.csv"
    lv_idx = pd.date_range("2012-01-01", "2026-05-05", freq="D")
    lv = pd.DataFrame({"date": lv_idx, "mean_CGVD2013": 240.0})
    lv = lv[~((lv.date >= "2025-04-01") & (lv.date <= "2025-04-15"))]   # April 2025: 15 days
    lv.to_csv(tmp_path / "lv.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--input", str(tmp_path / "table.csv"),
                                      "--out", str(out), "--precip-csv", str(tmp_path / "p.csv"),
                                      "--levels-csv", str(tmp_path / "lv.csv")])
    mrt.main()
    r = pd.read_csv(out).set_index("month")
    assert r.loc[1, "P_chirps_mm_normal_1991_2020"] == pytest.approx(31.0)
    assert r.loc[2, "P_chirps_mm_normal_1991_2020"] == pytest.approx((22 * 28 + 8 * 29) / 30, abs=0.01)  # 8 leap Februaries; CSV has 4 significant digits
    assert np.isnan(r.loc[1, "P_chirps_mm_2024_2025"])      # incomplete month
    assert np.isnan(r.loc[5, "P_chirps_mm_2025_2026"])      # data end on 5 May
    assert r.loc[5, "n_days_2025_2026"] == 5 and r.loc[4, "n_days_2025_2026"] == 30
    assert r.loc[1, "Qobs_clearwater_2025_2026"] == pytest.approx(100.0)
    assert r.loc[1, "P_warm_mm_normal_1991_2020"] == 0           # t2m = -5 C every day
    assert r.loc[1, "WL_mean_ref_2012_2025"] == pytest.approx(240.0)
    assert np.isnan(r.loc[4, "WL_mean_2024_2025"]) and r.loc[4, "WL_ndays_2024_2025"] == 15
    assert r.loc[4, "WL_nyears_ref_2012_2025"] == 13              # 2012-2025 without 2025
    daily = pd.read_csv(out.with_name("tableS1b_2024_03_15_to_04_05.csv"))
    assert "P_chirps_mm" in daily.columns and "WL_07DA001_CGVD2013" in daily.columns
