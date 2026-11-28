"""
Export the multi-horizon ensemble forecasts of selected issue dates.

    python -m scripts.run_forecast --run-dir outputs/<run> \
        --issue-dates 2026-04-20 2026-04-25 [--output-csv <file>]

"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.run_io import load_run


def forecast_rows(run, issue_dates) -> pd.DataFrame:
    """One row per (issue date, lead time) with the retained members' forecasts."""
    rows = []
    for iss in issue_dates:
        t = np.datetime64(iss, "D")
        i = np.where(run.issue == t)[0]
        if not len(i):
            print(f"Issue date {iss} not available in this run")
            continue
        i = int(i[0])
        P = run.preds[run.retained_idx][:, i, :]          # (n_m, H)
        for j, h in enumerate(run.horizons):
            v = P[:, j]
            row = {"issue_date": str(iss), "lead_days": int(h),
                   "target_date": str(t + np.timedelta64(int(h), "D")),
                   "Q_obs": run.obs[i, j]}
            row.update({f"Q_seed_{s}": float(x) for s, x in zip(run.retained, v)})
            row.update({"Q_mean": v.mean(), "Q_median": np.median(v),
                        "Q_sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                        "Q_q05": np.quantile(v, 0.05), "Q_q95": np.quantile(v, 0.95),
                        "Q_min": v.min(), "Q_max": v.max()})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--issue-dates", nargs="+", required=True)
    ap.add_argument("--output-csv", default=None)
    a = ap.parse_args()
    run = load_run(a.run_dir)
    df = forecast_rows(run, a.issue_dates)
    out = Path(a.output_csv or Path(a.run_dir) / "forecasts_by_issue.csv")
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
