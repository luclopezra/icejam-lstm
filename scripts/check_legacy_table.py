
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.legacy import dewpoint_violations, monthly_anomaly_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/DATA26.csv")
    ap.add_argument("--out-dir", default="outputs/legacy_checks")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.input)
    by_year, summary = dewpoint_violations(df)
    by_year.to_csv(out / "legacy_dewpoint_by_year.csv", float_format="%.4g")
    z = monthly_anomaly_z(df)
    z.to_csv(out / "legacy_monthly_z.csv", float_format="%.3g")
    first = summary.get("first_day_of_first_consistent_run")
    if first:
        after = z.loc[first:]
        summary["t2m_monthly_z_after_change"] = {
            "min": float(after["t2m"].min()), "max": float(after["t2m"].max())}
    summary["input"] = a.input
    with open(out / "legacy_checks.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
