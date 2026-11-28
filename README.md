# icejam-lstm

Code for coupling daily discharge forecasts from an ensemble of Long Short-Term
Memory (LSTM) networks with a stochastic machine learning model of ice-jam
water levels, applied to the Athabasca River at Fort McMurray (Alberta,
Canada).

1. An ensemble of LSTM networks forecasts the daily discharge at Fort McMurray
   (gauge 07DA001) 1–15 days ahead from upstream discharge (07BE001, 07CD001)
   and ERA5 reanalysis variables, without the discharge of the target gauge.
2. The forecasts issued on one date define a discharge interval. A Monte Carlo
   model samples the discharge in that interval and the river ice parameters,
   and an emulator of the RIVICE hydraulic model (Kowshal et al., 2025) gives
   the distribution of the jam water level at the Athabasca–Clearwater
   confluence, conditional on a jam forming.

Version history: `v1.0.0` is the code of the original submission to *Journal
of Hydrology*; `v2.0.0` is the code of the revised manuscript.

## Installation

```bash
conda env create -f environment.yml
conda activate icejam
```

Python 3.11, TensorFlow 2.10–2.15 and scikit-learn 1.6.1 (the version stored in
the emulator file). `requirements.txt` lists the same packages for pip.

## Repository layout

```
config/            settings of every step (YAML)
  config.yaml        LSTM: predictors, window, architecture, partitions, member filter
  data_sources.yaml  input files, stations, ERA5 box, datum of 07DA001
  icejam_config.yaml ice-jam model: emulator, parameter ranges, GEV, domain
  scenarios.yaml     analysed days, issue dates and sensitivity runs
src/               library code
  data/              readers (HYDAT, Water Office, ERA5), dataset assembly
  models/            LSTM architecture
  training/          ensemble training, partitions, member filter
  evaluation/        metrics and plots of the discharge forecasts
  integration/       Monte Carlo sampling, emulator, water-level statistics
  utils/             metrics, figure style, I/O
scripts/           command-line entry points (python -m scripts.<name>)
tests/             unit tests (pytest)
data/raw/          emulator and RIVICE cross-sections (third-party, see below)
data/processed/    input table DATA26_v3.csv, its manifest (SHA-256) and QC
data/external/     downloads; each folder has a README with the source
outputs/R1_final/  results of the run used in the article
```

## Data

| Data | In this repository | Source |
|---|---|---|
| Daily discharge and levels, approved (HYDAT, version of 2026-10-19) | No (1.3 GB) | Environment and Climate Change Canada; see `DATA_SOURCES.md` |
| Real-time discharge and levels of 2026 (Water Office) | Yes, `data/external/wsc_realtime/` | Environment and Climate Change Canada.  |
| ERA5 single levels, hourly | No (131 MB) | Copernicus Climate Change Service; request script `scripts/era5_cds_request.py` |
| CHIRPS v3 daily precipitation, box average | Yes, `data/processed/chirps_v3_box_daily.csv` | Climate Hazards Center |
| Input table `DATA26_v3.csv` (1958–2026) | Yes | Built by `scripts/build_dataset.py` |
| 07BE001 daily means, 11 March – 1 May 2026 | **Withheld** | Government of Alberta (rivers.alberta.ca) |



## Pipeline

```
 official data (HYDAT, Water Office, ERA5)
        │  scripts/build_dataset.py
        ▼
 data/processed/DATA26_v3.csv  (+ manifest, QC, levels of 07DA001 in CGVD2013)
        │  scripts/run_ensemble_training.py
        ▼
 LSTM ensemble: 10 seeds × one network per lead time (direct strategy),
 365-day window, targets Q(t+1 … t+15), purged partitions by target date,
 members retained by their validation NSE  ──►  predictions_all_issues.npz
        │                 │
        │                 ▼  make_lstm_outputs / run_feature_importance / run_benchmarks
        │            skill by lead time, feature importance, reference models
        ▼
 scripts/run_icejam_prediction.py
   forecasts of one issue date → discharge interval [Q_min, Q_max]
   → Q ~ GEV (L-moments) truncated to the interval and to the emulator domain
   → ice volume rate and width = f(Q), 10 river ice parameters, toe location
   → emulator (AdaBoost.R2) → distribution of the water level at the confluence
   → comparison with the level observed downstream at 07DA001 (lower bound)
```

Run everything:

```bash
python -m scripts.run_all --run-name R1_final
```

or step by step:

```bash
python -m scripts.build_dataset --sources config/data_sources.yaml
python -m scripts.run_ensemble_training --config config/config.yaml --run-name R1_final
#   150 networks, resumable; to share the work between processes:
#   ... --only-h 1 2 3 4 5   (process 1), ... --only-h 6 7 8 9 10 (process 2), ...
#   then once more without --only-h to assemble the ensemble
python -m scripts.make_lstm_outputs      --run-dir outputs/R1_final
python -m scripts.run_feature_importance --run-dir outputs/R1_final
python -m scripts.run_benchmarks --config config/config.yaml --lstm-run outputs/R1_final --output-dir outputs/R1_final/benchmarks
python -m scripts.run_icejam_prediction  --run-dir outputs/R1_final
python -m scripts.run_lag_analysis --output-dir outputs/R1_final/lag_analysis
python -m scripts.make_regime_table --input data/processed/DATA26_v3.csv --out outputs/R1_final/regime/tableS1_regime.csv
python -m scripts.make_manuscript_numbers --run-dir outputs/R1_final
python -m scripts.verify_consistency --run-dir outputs/R1_final
```

To apply the member filter of a configuration to a finished run without
retraining: `python -m scripts.run_ensemble_training --config config/config.yaml --reselect outputs/<run>`.

Training takes about 35 h. The trained networks of the article are in
`outputs/R1_final/models/`, so the later steps can be run without retraining.

## Results included (`outputs/R1_final/`)

| Folder or file | Content |
|---|---|
| `models/` | weights of the 150 networks (10 seeds × 15 lead times) |
| `metrics/`, `tables/` | skill by partition and lead time, feature importance |
| `benchmarks/` | persistence, multiple linear regression and random forest by lead time |
| `icejam/tables/` | water-level statistics, sensitivity runs, variance shares, emulator description |
| `icejam/per_scenario/` | the 1,000 Monte Carlo samples and predicted levels of each scenario |
| `lag_analysis/`, `regime/` | end of ice effects at the two gauges; monthly regime |
| `manuscript_numbers.md` | every number quoted in the article, with the file it comes from |



## Tests

```bash
python -m pytest -q tests
```

## Licence and third-party files

The code is released under the MIT licence (`LICENSE`).

The files in `data/raw/` are **not** covered by the MIT licence:

- `trained_model.pkl`, the emulator of the stochastic ice-jam model, and
- `toe.xlsx`, the RIVICE cross-sections of the modelled reach,

belong to the authors of Kowshal et al. (2025) and are redistributed with
their permission. Cite Kowshal et al. (2025) when you use them:

> Kowshal, A., Das, A., & Lindenschmidt, K.-E. (2025). Ice-jam flood predictions
> using an interpretable machine learning approach. *Environmental Modelling &
> Software*, 192, 106534. https://doi.org/10.1016/j.envsoft.2025.106534

The external data keep the terms of their providers (see `DATA_SOURCES.md`).

## Citation

Cite the Zenodo record of the version you use. All versions:
https://doi.org/10.5281/zenodo.21339177
