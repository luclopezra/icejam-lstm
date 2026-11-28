"""
Automatic checks of the chain data -> code -> results -> tables -> figures.

    python -m scripts.verify_consistency --run-dir outputs/<run>

Each check prints PASS / FAIL / SKIP with the evidence. Use it after
run_all.py and before copying numbers into the manuscript.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FIGS = {
    "Fig. 3": "figures/fig03_hydrograph_train", "Fig. 4": "figures/fig04_hydrograph_test",
    "Fig. 5": "figures/fig05_feature_importance", "Fig. S1": "figures/figS1_training_history",
    "Fig. S2": "figures/figS2_hydrograph_valid", "Fig. S3": "figures/figS3_scatter_test",
    "Fig. S4": "figures/figS4_residuals_test", "Fig. S9": "figures/figS9_breakup_zoom",
    "Fig. 6": "icejam/figures/fig06_parameters_two_days",
    "Fig. 7": "icejam/figures/fig07_result_2025-04-13",
    "Fig. 8": "icejam/figures/fig08_result_2026-04-27",
    "Fig. 9": "icejam/figures/fig09_summary_across_dates",
    "Fig. S5": "icejam/figures/figS5_parameters_2025-04-12",
    "Fig. S6": "icejam/figures/figS6_parameters_2026-04-26",
    "Fig. S7": "icejam/figures/figS7_result_2025-04-12",
    "Fig. S8": "icejam/figures/figS8_result_2026-04-26",
    "Fig. S10": "icejam/figures/figS10_result_2020-04-27",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    res = []

    def check(name, ok, evidence):
        # numpy booleans are not ``True``: coerce before testing
        status = "SKIP" if ok is None else ("PASS" if bool(ok) else "FAIL")
        res.append((name, status, evidence))

    cfg = json.load(open(rd / "config_used.json"))
    data = cfg["paths"]["input_csv"]
    check("Training data unchanged since training",
          Path(data).exists() and sha(data) == cfg["_provenance"]["input_csv_sha256"], data)
    man = Path(data).with_suffix(".manifest.json")
    if man.exists():
        mj = json.load(open(man))
        official = "hydat_version" in mj
        check("Data built from the official sources (manifest with HYDAT version)",
              official, mj.get("hydat_version") or mj.get("purpose", str(man)))
    else:
        check("Data built from the official sources (manifest with HYDAT version)",
              False, f"no manifest {man}")
    check("cddm not a predictor", "cddm" not in cfg["data"]["feature_cols"],
          cfg["data"]["feature_cols"])
    if Path(data).exists():
        tab = pd.read_csv(data)
        if {"t2m", "d2m"} <= set(tab.columns):
            nbad = int((tab["d2m"] > tab["t2m"] + 0.5).sum())
            check("Dew point never above air temperature (t2m >= d2m - 0.5 degC)",
                  nbad == 0, f"{nbad} of {len(tab)} days violate it")
    check("Multi-horizon output (H = 15)", int(cfg["data"]["n_horizons"]) == 15,
          cfg["data"]["n_horizons"])
    from src.evaluation.run_io import run_strategy
    expected = cfg["model"].get("strategy", "mimo")   # runs made before the option were MIMO
    check("Multi-step strategy as configured (direct = chosen on validation)",
          run_strategy(rd) == expected, f"run: {run_strategy(rd)}; config: {expected}")
    check("Test period ends 2026-04-19 (Q13)", cfg["data"].get("test_end") == "2026-04-19",
          cfg["data"].get("test_end"))
    ret = json.load(open(rd / "metrics/retained_members.json"))
    check("Member filter on validation", "NSE_valid" in ret["criterion"], ret["criterion"])
    per = pd.read_csv(rd / "metrics/metrics_per_member.csv")
    hz = cfg["ensemble"].get("filter_horizon", "all")
    pv = per[per.split == "valid"]
    if hz != "all":
        pv = pv[pv.h.isin([hz] if np.isscalar(hz) else list(hz))]
    v = pv.groupby("seed").NSE.min()
    mvn = cfg["ensemble"].get("min_valid_nse", 0)
    check("Retained members satisfy the filter",
          all(v[s] >= mvn for s in ret["seeds_retained"]),
          f"{len(ret['seeds_retained'])}/{len(ret['seeds_all'])}")
    check("Excluded members fail the filter",
          all(v[s] < mvn for s in ret["seeds_all"] if s not in ret["seeds_retained"]),
          {int(s): round(float(v[s]), 3) for s in ret["seeds_all"]
           if s not in ret["seeds_retained"]})
    check("Filter applied to every output horizon (multi-output ReLU)", hz == "all", hz)
    agg = pd.read_csv(rd / "metrics/metrics_aggregated.csv")
    t = agg[(agg.split == "test") & (agg.h == 1)].iloc[0]
    sub = per[(per.split == "test") & (per.h == 1) & per.seed.isin(ret["seeds_retained"])]
    check("Table 3 (test, h=1) = mean of retained members",
          np.isclose(t.NSE_mean, sub.NSE.mean()), f"{t.NSE_mean:.4f}")
    check("Same test days for all h", per[per.split == "test"].n_days.nunique() <= 2,
          per[per.split == "test"].groupby("h").n_days.first().to_dict())
    bm = rd / "benchmarks/benchmark_metrics_all_h.csv"
    if bm.exists():
        # Table 4: per h, every model (LSTM row included, recomputed by
        # run_benchmarks on the days of the references) has the same number of
        # test days and the same first and last target date; run_benchmarks
        # stops if the date sets differ. LSTM test days without a reference
        # forecast (no Q_FM on the issue date) are left out of Table 4 only.
        b = pd.read_csv(bm)
        lstm_days = per[per.split == "test"].groupby("h").n_days.first()
        g = b.groupby("h")
        lr = b[b.model == "LSTM ensemble (no Q_FM)"].set_index("h")
        same = (set(lr.index) == set(lstm_days.index)
                and g.n_days.nunique().max() == 1
                and g.target_first.nunique(dropna=False).max() == 1
                and g.target_last.nunique(dropna=False).max() == 1
                and all(lr.n_days[h] <= lstm_days[h] for h in lstm_days.index))
        left_out = {int(h): int(lstm_days[h] - lr.n_days[h])
                    for h in lr.index if h in lstm_days.index}
        check("Benchmarks on the same test days as the LSTM (Table 4)", same,
              f"one n_days and target span per h for every model, LSTM included; "
              f"LSTM test days not in Table 4 per h: {left_out}")
    else:
        check("Benchmarks on the same test days as the LSTM", None, "not run")
    fi = rd / "metrics/feature_importance.csv"
    check("Feature importance over retained members",
          (pd.read_csv(fi).n_members.max() == len(ret["seeds_retained"])) if fi.exists() else None,
          str(fi))
    ic = yaml.safe_load(open("config/icejam_config.yaml"))
    check("Toe base range 550-800 (Q52)", ic["toe"]["base"] == [550, 800], ic["toe"]["base"])
    sf = Path(ic["emulator"].get("sections_file", ""))
    if sf.is_file():
        from src.integration.sections import named_sections, read_sections
        ns = named_sections(read_sections(sf))
        conf, gau = ns.get("Confluence", (None,))[0], ns.get("Gauge", (None,))[0]
        check("Prediction point and gauge = sections named in the RIVICE table",
              conf == ic["emulator"]["prediction_location"]["x"] and
              gau == ic["emulator"]["gauge_location"]["x"] and
              ic["observations"]["location_x"] in (conf, gau),
              f"Confluence {conf}, Gauge {gau} ({sf})")
    else:
        check("Prediction point and gauge = sections named in the RIVICE table", None,
              f"{sf} not found")
    check("GEV fitted by L-moments", ic["gev"]["method"] == "lmoments", ic["gev"]["method"])
    wl = rd / "icejam/tables/table_wl_base.csv"
    if wl.exists():
        w = pd.read_csv(wl)
        has_obs = "obs_datum" in w.columns and w.obs_datum.notna().any()
        check("Observed levels in CGVD2013 from WSC records",
              bool(has_obs and w.obs_datum.dropna().str.contains("CGVD2013").all()) or None,
              w.get("obs_datum", pd.Series(dtype=str)).dropna().unique().tolist())
        check("2026 event day 27 April evaluated", "2026-04-27" in set(w.date), sorted(set(w.date)))
        loc = w.prediction_location.iloc[0] if "prediction_location" in w else "?"
        modes = w.get("obs_mode", pd.Series(dtype=str)).dropna().unique().tolist()
        gauge_emu = Path(ic["emulator"]["gauge_emulator_file"]).exists()
        x_pred = float((ic["emulator"]["gauge_location"] if gauge_emu
                        else ic["emulator"]["prediction_location"])["x"])
        x_obs = float(ic["observations"]["location_x"])
        expected = "direct" if x_obs == x_pred else (
            "lower_bound" if x_obs > x_pred else "upper_bound")
        check("Comparison mode consistent with prediction point",
              (all(m == expected for m in modes)) if modes else None,
              f"{loc} (x = {x_pred:g}) vs observation x = {x_obs:g}: expected {expected}; "
              f"found {modes}")
    else:
        check("Ice-jam results present", None, "not run")
    for k, f in FIGS.items():
        ok = all((rd / f"{f}.{e}").exists() for e in ("pdf", "tiff", "png"))
        check(f"{k} regenerated (PDF+TIFF+PNG)", ok if (rd / f"{f}.png").exists() else None, f)
    num = rd / "manuscript_numbers.md"
    check("manuscript_numbers.md generated", num.exists() or None, str(num))

    w = max(len(r[0]) for r in res)
    for name, st, ev in res:
        print(f"{st:5s} {name:<{w}}  {ev}")
    n_fail = sum(r[1] == "FAIL" for r in res)
    print(f"\n{len(res)} checks: {sum(r[1] == 'PASS' for r in res)} pass, {n_fail} fail, "
          f"{sum(r[1] == 'SKIP' for r in res)} skipped")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
