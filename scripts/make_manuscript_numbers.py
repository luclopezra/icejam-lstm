"""
    python -m scripts.make_manuscript_numbers --run-dir outputs/<run>

"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# Values printed in the submitted manuscript (HYDROL84148, R0), for tracking.
R0 = {
    "n_members_retained": "9 of 10",
    "NSE_test_h1": "0.974 ± 0.004", "KGE_test_h1": "0.967 ± 0.018",
    "RMSE_test_h1": "91.6 ± 6.4", "PBIAS_test_h1": "−0.9 ± 2.3",
    "NSEq95_test_h1": "0.839 ± 0.026", "PeakErr_test_h1": "−1.9 ± 2.5",
    "NSE_train_h1": "0.971 ± 0.002", "NSE_valid_h1": "0.975 ± 0.001",
    "coverage_test_h1": "'encloses the observed series'",
    "max_test": "≈ 4,600 m3/s, 'late April 2020'",
    "test_days": "2,666", "train_days": "18,627",
    "q95_threshold": "95th percentile of the test split (value not given)",
    "FI_Athabasca": "(120.2 ± 0.2) × 10^-4, 'two orders of magnitude'",
    "FI_Clearwater": "(13.3 ± 0.5) × 10^-4",
    "RF_test_h1": "NSE 0.992, RMSE 50.8", "Persistence_test_h1": "NSE 0.978, RMSE 85.6",
    "MLR_test_h1": "NSE 0.982, RMSE 77.8",
    "GEV": "xi 0.2741, loc 582.26, scale 276.20 (method not stated)",
    "toe_range": "550–650 'm chainage'",
    "lag": "4–5 days (no source)",
    "WL_2026_event_day": "26 Apr: median 243.52, P10–P90 [242.53, 244.39], obs 243.66",
    "WL_2025": "12 Apr median 242.77 vs 242.55; 13 Apr 242.98 vs 242.86",
}


def fmt(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    rows = []

    def add(key, r1, src):
        rows.append({"quantity": key, "R0_manuscript": R0.get(key, ""),
                     "R1_result": r1, "source": src})

    used = json.load(open(rd / "config_used.json"))
    if used.get("evaluation", {}).get("q95_threshold") == "full_record":
        from src.evaluation.run_io import full_record_q95, load_run
        add("q95_threshold", f"{full_record_q95(load_run(rd)):.0f} m3/s (95th percentile of the full "
            "record; same for every period, lead time and model)",
            "predictions_all_issues.npz (run_io.full_record_q95)")
    agg = pd.read_csv(rd / "metrics/metrics_aggregated.csv")
    ret = json.load(open(rd / "metrics/retained_members.json"))
    add("n_members_retained", f"{len(ret['seeds_retained'])} of {len(ret['seeds_all'])} "
        f"({ret['criterion']})", "metrics/retained_members.json")
    for split in ("train", "valid", "test"):
        for h in (1, 2, 4, 7, 15):
            r = agg[(agg.split == split) & (agg.h == h)]
            if r.empty:
                continue
            r = r.iloc[0]
            if split == "test" or h == 1:
                add(f"NSE_{split}_h{h}", fmt(r.NSE_mean, r.NSE_sd), "metrics/metrics_aggregated.csv")
            if split == "test":
                add(f"KGE_{split}_h{h}", fmt(r.KGE_prime_mean, r.KGE_prime_sd), "idem (KGE')")
                add(f"RMSE_{split}_h{h}", fmt(r.RMSE_m3s_mean, r.RMSE_m3s_sd, 1), "idem")
                add(f"PBIAS_{split}_h{h}", fmt(r.PBIAS_pct_mean, r.PBIAS_pct_sd, 1), "idem")
                add(f"NSEq95_{split}_h{h}", fmt(r.NSE_high_flow_q95_mean,
                                                 r.NSE_high_flow_q95_sd), "idem")
                add(f"PeakErr_{split}_h{h}", fmt(r.Peak_Flow_Error_pct_mean,
                                                  r.Peak_Flow_Error_pct_sd, 1), "idem")
    t2 = rd / "tables/table2_partitions.csv"
    if t2.exists():
        t = pd.read_csv(t2).set_index("partition")
        add("train_days", f"{int(t.loc['train', 'n_samples_fit'])} samples "
            f"(targets {t.loc['train', 'target_first']}–{t.loc['train', 'target_last']})",
            "tables/table2_partitions.csv")
        add("test_days", f"{int(t.loc['test', 'n_target_days_h1'])} target days "
            f"({t.loc['test', 'target_first']}–{t.loc['test', 'target_last']})", "idem")
    ln = rd / "tables/lstm_numbers.json"
    if ln.exists():
        j = json.load(open(ln))
        add("coverage_test_h1", f"{100 * j['coverage_test_h1']:.0f} % of test days",
            "tables/envelope_coverage.csv")
        add("max_test", f"{j['max_obs_test']:.0f} m3/s on {j['date_max_obs_test']}",
            "predictions_all_issues.npz")
    fi = rd / "metrics/feature_importance.csv"
    if fi.exists():
        f = pd.read_csv(fi)
        f1 = f[f.h == 1].set_index("feature")
        for k, name in (("Qobs_athabasca", "FI_Athabasca"), ("Qobs_clearwater", "FI_Clearwater")):
            if k in f1.index:
                add(name, f"({1e4 * f1.loc[k, 'mean_delta_mse']:.1f} ± "
                    f"{1e4 * f1.loc[k, 'sd_across_members']:.1f}) × 10^-4 (sd across members)",
                    "metrics/feature_importance.csv")
        add("FI_ranking_h1", ", ".join(f1.sort_values("mean_delta_mse", ascending=False).index),
            "idem")
    bm = rd / "benchmarks/benchmark_metrics_all_h.csv"
    if bm.exists():
        b = pd.read_csv(bm)

        for model, key in (("LSTM ensemble (no Q_FM)", "LSTM_table4_test_h1"),
                           ("RF (+Q_FM)", "RF_test_h1"), ("Persistence", "Persistence_test_h1"),
                           ("MLR (+Q_FM)", "MLR_test_h1"), ("RF (no Q_FM)", "RF_noQ_test_h1"),
                           ("MLR (no Q_FM)", "MLR_noQ_test_h1")):
            r = b[(b.model == model) & (b.h == 1)]
            if len(r):
                add(key, f"NSE {r.NSE.iloc[0]:.3f}, RMSE {r.RMSE_m3s.iloc[0]:.1f} "
                    f"(n = {int(r.n_days.iloc[0])})", "benchmarks/benchmark_metrics_all_h.csv")
    ij = rd / "icejam/tables"
    if (ij / "table_gev_fit.csv").exists():
        g = pd.read_csv(ij / "table_gev_fit.csv").iloc[0]
        add("GEV", f"xi {g.xi_Coles:.4f}, loc {g['loc']:.2f}, scale {g.scale:.2f} ({g.method})",
            "icejam/tables/table_gev_fit.csv")
    add("toe_range", "550–800, RIVICE cross-section index (50 m)", "config/icejam_config.yaml")
    if (ij / "table_wl_base.csv").exists():
        w = pd.read_csv(ij / "table_wl_base.csv")
        for _, r in w.iterrows():
            obs = ""
            if "obs_daily_max" in r and pd.notna(r.get("obs_daily_max")):
                if r.get("obs_mode") == "direct":
                    obs = f"; obs max {r.obs_daily_max:.2f}, PIT {r.PIT_daily_max:.2f}, CRPS {r.CRPS_daily_max_m:.2f} m"
                else:

                    only_mean = (pd.notna(r.get("obs_daily_min"))
                                 and r.obs_daily_min == r.obs_daily_mean == r.obs_daily_max)
                    lab = "obs daily mean (only a daily mean available)" if only_mean else "obs max"
                    obs = (f"; {lab} {r.obs_daily_max:.2f} (lower bound), "
                           f"P(WL ≥ obs) {r.P_pred_ge_obs_max:.2f}")
            add(f"WL_{r.case}_{r.date}_issue{r.issue_date}",
                f"median {r.wl_median:.2f}, P10–P90 [{r.wl_q10:.2f}, {r.wl_q90:.2f}]{obs}",
                "icejam/tables/table_wl_base.csv")
            # Discharge interval of the retained members for this case, and the
            # part sampled (cut at the emulator domain)
            add(f"Q_{r.case}_{r.date}_issue{r.issue_date}",
                f"LSTM interval [{r.q_interval_lo:.1f}, {r.q_interval_hi:.1f}] m3/s; "
                f"sampled [{r.q_lo_used:.1f}, {r.q_hi_used:.1f}] m3/s "
                f"(emulator domain {r.domain_lo:.1f}–{r.domain_hi:.1f})",
                "icejam/tables/table_wl_base.csv")
    lag = rd / "lag_analysis/lag_summary.json"
    if lag.exists():
        l = json.load(open(lag))
        add("lag", f"median {l['median']} d (IQR {l['p25']}–{l['p75']}; range {l['min']}–"
            f"{l['max']}; n = {l['n_years']} years)", "lag_analysis/lag_summary.json")
    df = pd.DataFrame(rows)
    df.to_json(rd / "manuscript_numbers.json", orient="records", indent=1, force_ascii=False)
    # UTF-8: the R0 values contain "−", "≈" and "×" (cp1252, the Windows
    # default, cannot write "−")
    with open(rd / "manuscript_numbers.md", "w", encoding="utf-8") as f:
        f.write("| Quantity | R0 (submitted) | R1 (this run) | Source |\n|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['quantity']} | {r['R0_manuscript']} | {r['R1_result']} | {r['source']} |\n")
    print(f"Wrote {rd / 'manuscript_numbers.md'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
