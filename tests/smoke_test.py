
from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Make project root importable when running from anywhere
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.data_processing import build_datasets, load_raw_dataframe
from src.utils.reproducibility import get_seed_list
from src.training.ensemble import (
    TrainingConfig,
    save_ensemble_results,
    train_ensemble,
)
from src.evaluation.plotting import plot_hydrograph
from src.utils.data_processing import inverse_transform_target

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("smoke")


def _make_synthetic_csv(path: Path, n_years: int = 30) -> None:
    """Generate a synthetic daily streamflow + meteo CSV."""
    rng = np.random.default_rng(0)
    dates = pd.date_range(start=f"{2026 - n_years}-01-01", periods=n_years * 365, freq="D")

    # Annual sinusoidal pattern + noise
    doy = dates.dayofyear.values
    seasonal = 500 + 800 * np.exp(-((doy - 170) ** 2) / 1500.0)

    Qatha = seasonal + rng.normal(0, 50, size=len(dates))
    Qclear = 0.2 * seasonal + rng.normal(0, 20, size=len(dates))
    # Target = lagged combination + noise
    Qfm = 0.95 * np.roll(Qatha, 1) + 0.8 * np.roll(Qclear, 1) + rng.normal(0, 30, size=len(dates))

    df = pd.DataFrame(
        {
            "Year": dates.year,
            "Month": dates.month,
            "Day": dates.day,
            "Qobs_fortmcmurray": Qfm,
            "Qobs_athabasca": Qatha,
            "Qobs_clearwater": Qclear,
            "t2m": 5 + 20 * np.sin(2 * np.pi * doy / 365.0) + rng.normal(0, 2, size=len(dates)),
            "sd": np.clip(50 - doy / 4 + rng.normal(0, 5, size=len(dates)), 0, None),
        }
    )
    df.to_csv(path, index=False)
    log.info(f"Wrote synthetic CSV: {path} ({df.shape})")


def main() -> None:
    tmpdir = Path(tempfile.mkdtemp(prefix="icejam_smoke_"))
    log.info(f"Working in temp dir: {tmpdir}")

    csv_path = tmpdir / "synth.csv"
    _make_synthetic_csv(csv_path, n_years=30)

    df = load_raw_dataframe(csv_path)
    splits = build_datasets(
        df=df,
        target_col="Qobs_fortmcmurray",
        feature_cols=["Qobs_athabasca", "Qobs_clearwater", "t2m", "sd"],
        train_end="2010-12-31",
        valid_end="2018-12-31",
        window_size=60,
        forecast_horizon=1,
    )

    cfg = TrainingConfig(
        window_size=60,
        lstm_units=(8,),
        dropout_rates=(0.0,),
        epochs=2,
        batch_size=256,
        patience_early_stop=5,
    )
    seeds = get_seed_list(n_seeds=2, base_seed=42)

    members, predictions = train_ensemble(
        splits=splits,
        cfg=cfg,
        seeds=seeds,
        output_dir=tmpdir / "models",
    )
    save_ensemble_results(members, tmpdir / "metrics")

    y_test_obs = inverse_transform_target(splits.y_test, splits.scaler_target)
    plot_hydrograph(
        time=splits.time_test,
        obs=y_test_obs,
        sim_ensemble=predictions["y_pred_test"],
        title="Smoke test hydrograph",
        out_path=tmpdir / "hydrograph_test.png",
    )

    log.info("SMOKE TEST PASSED.")
    log.info(f"Inspect outputs under: {tmpdir}")
    # Cleanup is left to the user / OS so the user can inspect outputs.


if __name__ == "__main__":
    main()
