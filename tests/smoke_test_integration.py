from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.integration.scenario_builder import build_scenarios_from_forecasts
from src.integration.stochastic_model import (
    load_pickle_model,
    run_scenarios,
    summary_dataframe,
)
from src.utils.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("integration_smoke")


def _make_synthetic_forecasts(path: Path) -> None:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-04-08", "2025-04-18", freq="D")
    n_members = 5
    base = np.linspace(900, 1900, len(dates))
    df = pd.DataFrame({"Date": dates})
    members = []
    for i in range(n_members):
        col = f"Q_pred_seed_{1000+i}"
        df[col] = base + rng.normal(0, 50, len(dates))
        members.append(col)
    df["Q_pred_mean"] = df[members].mean(axis=1)
    df["Q_pred_median"] = df[members].median(axis=1)
    df["Q_pred_std"] = df[members].std(axis=1)
    df["Q_pred_q05"] = df[members].quantile(0.05, axis=1)
    df["Q_pred_q95"] = df[members].quantile(0.95, axis=1)
    df["Q_pred_min"] = df[members].min(axis=1)
    df["Q_pred_max"] = df[members].max(axis=1)
    df.to_csv(path, index=False)
    log.info(f"Wrote synthetic LSTM forecast -> {path}")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="icejam_int_"))
    log.info(f"Temp dir: {tmp}")

    forecasts_csv = tmp / "forecasts.csv"
    _make_synthetic_forecasts(forecasts_csv)

    cfg = load_config(ROOT / "config/icejam_config.yaml")
    # Override the model path so the test uses the uploaded model
    cfg["paths"]["trained_model"] = "/mnt/user-data/uploads/trained_model.pkl"

    scenarios_cfg = {
        "scenarios": [
            {
                "date": "2025-04-10",
                "toe_lower": 530,
                "toe_upper": 630,
                "obs_min": 240.40,
                "obs_max": 240.50,
                "actual_value": 242.95,
            },
            {
                "date": "2025-04-13",
                "toe_lower": 550,
                "toe_upper": 650,
                "obs_min": 240.40,
                "obs_max": 240.50,
                "actual_value": 242.95,
            },
        ]
    }

    scenarios = build_scenarios_from_forecasts(
        forecasts_csv=forecasts_csv,
        boundary_conditions=scenarios_cfg["scenarios"],
        window_size=cfg["window"]["size"],
        use_full_ensemble=cfg["window"]["use_full_ensemble"],
    )
    log.info(f"Built {len(scenarios)} scenarios:")
    for s in scenarios:
        log.info(f"  {s}")

    model = load_pickle_model(cfg["paths"]["trained_model"])
    results = run_scenarios(
        scenarios=scenarios, model=model, config=cfg,
        base_seed=42, n_samples=cfg["monte_carlo"]["n_samples"],
    )

    summary = summary_dataframe(results)
    log.info("Summary:\n" + summary.to_string(index=False))

    summary.to_csv(tmp / "summary.csv", index=False)
    log.info("INTEGRATION SMOKE TEST PASSED.")
    log.info(f"Inspect outputs under: {tmp}")


if __name__ == "__main__":
    main()
