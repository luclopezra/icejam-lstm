"""
End-to-end ice-jam flood prediction script.

Usage
-----

    python -m scripts.run_icejam_prediction \\
        --forecasts outputs/run_20260601_120000/forecasts.csv \\
        --scenarios config/scenarios.yaml \\
        --icejam-config config/icejam_config.yaml \\
        --output-dir outputs/run_20260601_120000/icejam

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.integration.plotting import (
    plot_parameter_distributions,
    plot_scenario_results,
    plot_summary_across_dates,
)
from src.integration.scenario_builder import build_scenarios_from_forecasts
from src.integration.stochastic_model import (
    load_pickle_model,
    run_scenarios,
    summary_dataframe,
)
from src.utils.config import load_config


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(),
        ],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run ice-jam flood prediction from LSTM forecasts."
    )
    p.add_argument(
        "--forecasts",
        type=str,
        required=True,
        help="Path to the LSTM ensemble forecast CSV (run_forecast.py output).",
    )
    p.add_argument(
        "--scenarios",
        type=str,
        default="config/scenarios.yaml",
        help="Path to YAML file with per-date boundary conditions.",
    )
    p.add_argument(
        "--icejam-config",
        type=str,
        default="config/icejam_config.yaml",
        help="Path to YAML file with stochastic / ML model configuration.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Where to write CSV results, plots and logs.",
    )
    return p.parse_args()


def _gev_curve(
    shape: float,
    loc: float,
    scale: float,
    n_points: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-compute the GEV curve for plotting (exceedance probability vs Q)."""
    ep = np.logspace(-2, 0, n_points)  # exceedance probabilities from 0.01 to 1
    # Q from inverse of: ep = 1 - exp(-(1 + shape*(Q-loc)/scale)^(-1/shape))
    q = loc + (scale / shape) * (np.power(-np.log(1 - ep), -shape) - 1)
    return ep, q


def _gringorten_positions(values: np.ndarray) -> np.ndarray:
    """Gringorten plotting positions for a series of ranked values."""
    n = len(values)
    ranks = np.arange(1, n + 1)
    return (ranks - 0.44) / (n + 0.12)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    (output_dir / "per_scenario").mkdir(exist_ok=True)

    setup_logging(output_dir / "icejam_run.log")
    logger = logging.getLogger("icejam")

    icejam_cfg = load_config(args.icejam_config)
    with open(args.scenarios, "r") as f:
        scenarios_cfg = yaml.safe_load(f)

    logger.info(f"Forecast file: {args.forecasts}")
    logger.info(f"Number of scenarios in YAML: {len(scenarios_cfg['scenarios'])}")
    logger.info(f"Output dir: {output_dir}")

    # 1. Build scenarios from LSTM ensemble forecasts
    scenarios = build_scenarios_from_forecasts(
        forecasts_csv=args.forecasts,
        boundary_conditions=scenarios_cfg["scenarios"],
        window_size=icejam_cfg["window"]["size"],
        use_full_ensemble=icejam_cfg["window"]["use_full_ensemble"],
    )

    # 2. Load the pre-trained DTR+AdaBoost regressor 
    model = load_pickle_model(icejam_cfg["paths"]["trained_model"])

    # 3. Run Monte-Carlo simulations for every scenario 
    results = run_scenarios(
        scenarios=scenarios,
        model=model,
        config=icejam_cfg,
        base_seed=icejam_cfg["monte_carlo"]["base_seed"],
        n_samples=icejam_cfg["monte_carlo"]["n_samples"],
    )

    # 4. Save tidy summary table 
    summary = summary_dataframe(results)
    summary_path = output_dir / "icejam_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary table -> {summary_path}")
    logger.info("\n" + summary.to_string(index=False))

    # 5. Per-scenario raw predictions 
    for r in results:
        out_csv = output_dir / "per_scenario" / f"predictions_{r.inputs.date}.csv"
        r.predictions.to_csv(out_csv, index=False)

    # 6. Plots 
    observed_peaks = np.array(icejam_cfg["observed_peak_flow"], dtype=float)
    observed_peaks_sorted = np.sort(observed_peaks)[::-1]
    plotting_pos = _gringorten_positions(observed_peaks_sorted)
    gev_curve = _gev_curve(
        shape=icejam_cfg["gev"]["shape"],
        loc=icejam_cfg["gev"]["loc"],
        scale=icejam_cfg["gev"]["scale"],
    )

    for r in results:
        plot_parameter_distributions(
            r, out_path=output_dir / "figures" / f"params_{r.inputs.date}.png"
        )
        plot_scenario_results(
            r,
            observed_peaks=observed_peaks_sorted,
            observed_plotting_pos=plotting_pos,
            gev_curve=gev_curve,
            out_path=output_dir / "figures" / f"result_{r.inputs.date}.png",
        )

    plot_summary_across_dates(
        summary, out_path=output_dir / "figures" / "summary_across_dates.png"
    )

    logger.info("Done. All outputs under: %s", output_dir)


if __name__ == "__main__":
    main()
