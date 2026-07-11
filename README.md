# Ice-Jam LSTM + Stochastic Flood Forecasting

Reproducible end-to-end framework for ice-jam flood prediction on the Athabasca River at Fort McMurray, Alberta, Canada.

This repository accompanies the manuscript **"Integrating Long Short-Term Memory streamflow Forecasts into a Machine Learning Model for Ice Jam Flood Prediction"** submitted to the *Journal of Hydrology*. 

## Pipeline

```
        ┌─────────────────────────────────────────────────────────┐
        │  STAGE 1 — LSTM ensemble streamflow forecasting         │
        │  (scripts/run_ensemble_training.py + run_forecast.py)   │
        │                                                         │
        │  • Ensemble of N LSTMs trained with N different seeds   │
        │  • Reports mean ± std of all metrics                    │
        │  • Outputs daily Q predictions per ensemble member      │
        └────────────────────────────┬────────────────────────────┘
                                     │
                                     │  forecasts.csv
                                     │  (one column per ensemble member)
                                     ▼
        ┌─────────────────────────────────────────────────────────┐
        │  STAGE 2 — Stochastic + ML ice-jam water-level forecast │
        │  (scripts/run_icejam_prediction.py)                     │
        │                                                         │
        │  • 4-day moving window on LSTM ensemble                 │
        │  • Monte-Carlo sampling (Q, Vice, ice parameters, toe)  │
        │  • DTR + AdaBoost regressor (trained_model.pkl)         │
        │  • Water level distribution + exceedance probability    │
        └─────────────────────────────────────────────────────────┘
```
## Project structure

```
icejam-lstm/
├── config/
│   ├── config.yaml              # LSTM training configuration
│   ├── icejam_config.yaml       # Stochastic + ML model configuration
│   └── scenarios.yaml           # Per-date boundary conditions
├── data/
│   └── raw/                     # Place input CSV + trained_model.pkl here
├── outputs/                     # Each run creates a sub-folder here
├── scripts/
│   ├── run_ensemble_training.py # Stage 1a: train LSTM ensemble
│   ├── run_forecast.py          # Stage 1b: generate forecasts
│   └── run_icejam_prediction.py # Stage 2: ice-jam water-level prediction
├── src/
│   ├── utils/
│   │   ├── reproducibility.py   # Seed control
│   │   ├── metrics.py           # Hydrological metrics
│   │   ├── data_processing.py   # Loading, scaling, windowing
│   │   └── config.py
│   ├── models/lstm_model.py
│   ├── training/ensemble.py     # LSTM ensemble training loop
│   ├── evaluation/              # LSTM diagnostics
│   │   ├── plotting.py
│   │   └── feature_importance.py
│   └── integration/             # Stochastic + ML ice-jam model
│       ├── stochastic_model.py  # Monte-Carlo scenario engine
│       ├── scenario_builder.py  # LSTM forecasts -> scenario inputs
│       └── plotting.py          # Scenario / water-level plots
├── tests/
│   ├── smoke_test.py            # End-to-end LSTM pipeline test
│   └── smoke_test_integration.py# End-to-end integration test
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Tested with Python 3.10 and 3.11 on Linux, macOS, and Windows.

```bash
git clone https://github.com/<your-username>/icejam-lstm.git
cd icejam-lstm
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

## Input data

Place these two artifacts in `data/raw/`:

1. **`DATA26.csv`** — merged HYDAT + ERA5 + GEPS daily time series, with columns:
   `Year, Month, Day, Qobs_fortmcmurray, Qobs_athabasca, Qobs_clearwater, tsn, d2m, t2m, sd, sp, u10, v10, cddm`.

   > **Note:** You may replace `DATA26.csv` with another dataset, provided it is modified to match the required column names, structure, and format expected by the code.

2. **`trained_model.pkl`** — pre-trained DTR + AdaBoost regressor for water-level prediction from ice-jam parameters (Kowshal et al., 2025). Feature order (must match): `PS, ST, Vice, x, PC, FT, h, Vd, Ve, n8, K1, K2, Q, W`.

## Running the full pipeline

### Stage 1a — Train the LSTM ensemble

```bash
python -m scripts.run_ensemble_training --config config/config.yaml
```

This produces `outputs/run_YYYYMMDD_HHMMSS/` containing models, metrics, and diagnostic plots.

### Stage 1b — Generate LSTM forecasts for the breakup window

```bash
python -m scripts.run_forecast \
    --run-dir outputs/run_YYYYMMDD_HHMMSS \
    --start-date 2025-04-10 \
    --end-date 2025-04-24
```

This produces `forecasts.csv` with one column per ensemble member plus mean / std / quantile summaries.

### Stage 2 — Ice-jam water-level prediction

Edit `config/scenarios.yaml` to set per-date boundary conditions (ice-jam toe range, observed water-level range, critical level), then:

```bash
python -m scripts.run_icejam_prediction \
    --forecasts outputs/run_YYYYMMDD_HHMMSS/forecasts.csv \
    --scenarios config/scenarios.yaml \
    --icejam-config config/icejam_config.yaml \
    --output-dir outputs/run_YYYYMMDD_HHMMSS/icejam
```

Outputs (`outputs/.../icejam/`):

```
├── icejam_summary.csv               # One row per date with predicted WL statistics
├── icejam_run.log
├── per_scenario/
│   ├── predictions_<date>.csv       # All 1000 Monte-Carlo samples for each date
│   └── ...
└── figures/
    ├── params_<date>.png            # Ice-jam parameter distributions
    ├── result_<date>.png            # 5-panel figure 
    └── summary_across_dates.png     # Cross-date WL envelope
```

The summary CSV includes for each date:

| Column | Meaning |
|---|---|
| `wl_mean`, `wl_median`, `wl_std` | Distribution statistics of predicted water level |
| `wl_q05`, `wl_q10`, `wl_q90`, `wl_q95` | Quantiles |
| `wl_p_exceed_obs_max` | P( WL > observed max ) — flood probability |
| `wl_p_exceed_actual` | P( WL > critical / reference level ) |

## End-to-end uncertainty propagation

The Q range `[Min_flow, Max_flow]` fed into each Monte-Carlo scenario can be defined two ways (set `window.use_full_ensemble` in `icejam_config.yaml`):

1. `true` (default, recommended): pool **all** LSTM ensemble members within the 4-day window. This propagates LSTM epistemic uncertainty into the stochastic model.
2. `false`: use only the ensemble-mean trace. This reproduces the original paper exactly.

Switching between the two lets you quantify how much of the predicted water-level uncertainty comes from the LSTM vs the stochastic ice-jam parameters – a useful diagnostic to add to the manuscript.

## How this repository addresses peer-review concerns

| Reviewer concern | How this code addresses it |
|---|---|
| Random seed and reproducibility | `src/utils/reproducibility.py` fixes seeds across NumPy, Python `random`, TensorFlow, and `PYTHONHASHSEED`, and enables `enable_op_determinism()`. Seeds derived from a single `base_seed`. |
| Single-run metrics may be cherry-picked | `src/training/ensemble.py` trains N independent LSTMs and reports mean ± std of metrics. |
| Potentially inflated metrics due to data leakage | `forecast_horizon` parameter makes the prediction lead time explicit. |
| Only NSE/KGE reported | `compute_all_metrics()` returns NSE, KGE, RMSE, MAE, PBIAS, peak-flow error, high-flow NSE. |
| Missing scatter / residual diagnostics | `src/evaluation/plotting.py` adds 1:1 scatter and residual plots. |
| Lack of architectural detail in manuscript | All hyperparameters externalized in `config/*.yaml`; each run logs `config_used.json`. |
| Feature importance based on a single shuffle | `permutation_importance()` repeats N times and reports mean ± std of ΔMSE. |
| Hard-coded constants in `forecasting_parameter()` | GEV parameters, Vice equation, ice-parameter ranges all moved to `icejam_config.yaml`. |
| No uncertainty propagation to water levels | LSTM ensemble feeds the stochastic model; predicted water levels include both LSTM and Monte-Carlo uncertainty. |

## Smoke tests

Two end-to-end tests verify the pipeline without requiring real data:

```bash
# LSTM-only pipeline test
python tests/smoke_test.py

# Full integration test (uses the real trained_model.pkl)
python tests/smoke_test_integration.py
```

## Citation

If you use this code, please cite the accompanying manuscript:

> López-Rativa, L.C., Das, A., Kowshal, A., Morales-Marín, L.A., Lindenschmidt, K.-E. (2026). Integrating Long Short-Term Memory streamflow Forecasts into a Machine Learning Model for Ice Jam Flood Prediction. *Journal of Hydrology* (under review).

## Key references

- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Kratzert, F., Gauch, M., Klotz, D., & Nearing, G. (2024). HESS Opinions: Never train a Long Short-Term Memory (LSTM) network on a single basin. *Hydrology and Earth System Sciences*, 28, 4187–4201.
- Kowshal, A., Das, A., & Lindenschmidt, K.-E. (2025). Ice-jam flood predictions using an interpretable machine learning approach. *Environmental Modelling & Software*, 192, 106534.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049.

## License

MIT — see [LICENSE](LICENSE).
