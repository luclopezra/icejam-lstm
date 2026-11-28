"""
Tables and figures of the LSTM ensemble from a saved run.

    python -m scripts.make_lstm_outputs --run-dir outputs/<run>

"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import plotting as P
from src.evaluation.run_io import (full_record_q95, load_run, member_history,
                                  metrics_from_run)
from src.training.ensemble import aggregate, select_members

log = logging.getLogger("lstm_outputs")

METRICS = [("NSE", "NSE", 3), ("KGE_prime", "KGE'", 3),
           ("RMSE_m3s", "RMSE (m3/s)", 1), ("MAE_m3s", "MAE (m3/s)", 1),
           ("PBIAS_pct", "PBIAS (%)", 1), ("Peak_Flow_Error_pct", "Peak error (%)", 1),
           ("NSE_high_flow_q95", "NSE_q95", 3)]


def fmt(m, s, nd):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def table2(run) -> pd.DataFrame:
    tr, va = run.training_samples(), run.validation_samples()
    rows = []
    for split, s in [("train", tr), ("valid", va)]:
        rows.append({"partition": split, "issue_first": str(s.min()),
                     "issue_last": str(s.max()), "n_samples_fit": len(s)})
    df = pd.DataFrame(rows)
    td = []
    for split in ("train", "valid", "test"):
        _, o, _ = run.series(split, 1)
        tdates, _, _ = run.series(split, 1)
        td.append({"partition": split, "target_first": str(tdates.min()),
                   "target_last": str(tdates.max()), "n_target_days_h1": len(o)})
    return pd.DataFrame(td).merge(df, on="partition", how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    run = load_run(args.run_dir)
    tdir, fdir = run.run_dir / "tables", run.run_dir / "figures"
    tdir.mkdir(exist_ok=True)
    fdir.mkdir(exist_ok=True)
    n = len(run.retained)

    # ---- Table 2 -------------------------------------------------------
    t2 = table2(run)
    t2.to_csv(tdir / "table2_partitions.csv", index=False)
    log.info("\n" + t2.to_string(index=False))

    # ---- Metrics recomputed from the saved predictions -----------------
    thr = full_record_q95(run) if run.cfg.get("evaluation", {}).get(
        "q95_threshold") == "full_record" else None
    per = metrics_from_run(run, thr)
    per["q95_threshold_m3s"] = thr
    per.to_csv(run.run_dir / "metrics" / "metrics_per_member.csv", index=False)
    ens = run.cfg["ensemble"]
    retained = select_members(per, ens.get("min_valid_nse", 0.0), ens.get("filter_horizon", "all"))
    if sorted(retained) != sorted(run.retained):
        raise RuntimeError("Member filter result differs from the training run.")
    agg = aggregate(per, retained)
    agg["q95_threshold_m3s"] = thr
    agg.to_csv(run.run_dir / "metrics" / "metrics_aggregated.csv", index=False)
    log.info(f"NSE_q95 threshold: {thr} m3/s")

    # ---- Table 3 -------------------------------------------------------
    agg.to_csv(tdir / "table3_metrics_all_h.csv", index=False)
    rep_h = run.cfg.get("evaluation", {}).get("report_horizons", [1, 2, 4, 7, 15])
    rows = []
    for split in ("train", "valid", "test"):
        for h in rep_h:
            r = agg[(agg.split == split) & (agg.h == h)]
            if r.empty:
                continue
            r = r.iloc[0]
            row = {"Period": split, "h (d)": h, "n days": int(r.n_days),
                   "n members": int(r.n_members)}
            for key, lab, nd in METRICS:
                row[lab] = fmt(r[f"{key}_mean"], r[f"{key}_sd"], nd)
            rows.append(row)
    t3 = pd.DataFrame(rows)
    t3.to_csv(tdir / "table3_metrics.csv", index=False)
    log.info("\n" + t3.to_string(index=False))

    # ---- Envelope coverage --------------------------------------------
    cov_rows = []
    for split in ("train", "valid", "test"):
        for h in rep_h:
            _, o, p = run.series(split, h)
            lo, hi = np.quantile(p, 0.05, 0), np.quantile(p, 0.95, 0)
            inside = (o >= lo) & (o <= hi)
            thr_c = thr if thr is not None else np.quantile(o, 0.95)
            hi_days = o >= thr_c
            cov_rows.append({"split": split, "h": h, "n_days": len(o),
                             "coverage_5_95": float(inside.mean()),
                             "coverage_5_95_q95days": float(inside[hi_days].mean())
                             if hi_days.any() else np.nan,
                             "n_q95days": int(hi_days.sum()), "n_members": n})
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(tdir / "envelope_coverage.csv", index=False)

    def cov_of(split, h=1):
        return float(cov[(cov.split == split) & (cov.h == h)].coverage_5_95.iloc[0])

    # ---- Figures (h = 1, retained members) -----------------------------
    t, o, p = run.series("train", 1)
    P.plot_hydrograph(t, o, p, f"Training period, lead time 1 d "
                      f"(targets {t.min()} to {t.max()})",
                      fdir / "fig03_hydrograph_train", date_fmt="%Y",
                      locator_years=5, coverage=cov_of("train"))
    t, o, p = run.series("test", 1)
    P.plot_hydrograph(t, o, p, f"Test period, lead time 1 d "
                      f"(targets {t.min()} to {t.max()})",
                      fdir / "fig04_hydrograph_test", date_fmt="%Y-%m",
                      coverage=cov_of("test"))
    P.plot_scatter_one_to_one(o, p.mean(0), "Test period, lead time 1 d",
                              fdir / "figS3_scatter_test")
    P.plot_residuals(t, o, p.mean(0), "Test period residuals, lead time 1 d "
                     "(ensemble mean)", fdir / "figS4_residuals_test")
    years = [y for y in run.cfg["evaluation"]["breakup_zoom_years"]
             if y in set(t.astype("datetime64[Y]").astype(int) + 1970)]
    P.plot_breakup_zoom(t, o, p, years, fdir / "figS9_breakup_zoom")
    t, o, p = run.series("valid", 1)
    P.plot_hydrograph(t, o, p, f"Validation period, lead time 1 d "
                      f"(targets {t.min()} to {t.max()})",
                      fdir / "figS2_hydrograph_valid", date_fmt="%Y",
                      coverage=cov_of("valid"))
    s0 = run.retained[0]
    P.plot_training_history(member_history(run.run_dir, s0),
                            f"Training history, member seed {s0}",
                            fdir / "figS1_training_history")

    nums = {"n_members_trained": len(run.seeds), "n_members_retained": n,
            "q95_threshold_full_record_m3s": thr,
            "seeds_excluded": [s for s in run.seeds if s not in run.retained]}
    for split in ("train", "valid", "test"):
        _, o, p = run.series(split, 1)
        nums[f"coverage_{split}_h1"] = cov_of(split)
        nums[f"max_obs_{split}"] = float(np.max(o))
        tt, _, _ = run.series(split, 1)
        nums[f"date_max_obs_{split}"] = str(tt[np.argmax(o)])
    with open(tdir / "lstm_numbers.json", "w") as f:
        json.dump(nums, f, indent=2)
    log.info(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
