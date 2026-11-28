"""
Emulator of the ice-jam water level at gauge 07DA001.

    python -m scripts.train_gauge_emulator \
        --dataset data/external/kowshal_dataset/stochastic_dataset.csv \
        [--target-col WL_Gauge] [--control-col WL_Confluence]

References
----------
Drucker, H. (1997). Improving regressors using boosting techniques.
    Proc. 14th ICML, 107-115.
Razavi, S., Tolson, B.A., Burn, D.H. (2012). Review of surrogate modeling in
    water resources. Water Resour. Res. 48, W07401. doi:10.1029/2011WR011527
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.integration.stochastic_model import EXPECTED_FEATURE_ORDER, load_pickle_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target-col", default="WL_Gauge")
    ap.add_argument("--control-col", default="WL_Confluence")
    ap.add_argument("--reference-model", default="data/raw/trained_model.pkl")
    ap.add_argument("--out", default="data/processed/emulator_gauge_07DA001.pkl")
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()

    df = pd.read_csv(a.dataset)
    missing = [c for c in EXPECTED_FEATURE_ORDER + [a.target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset lacks columns {missing}")
    ref = load_pickle_model(a.reference_model)
    template = clone(ref)            # identical hyper-parameters, unfitted
    X = df[EXPECTED_FEATURE_ORDER]
    report = {"dataset": a.dataset, "n_scenarios": int(len(df)),
              "hyperparameters": {k: str(v) for k, v in template.get_params().items()},
              "test_size": a.test_size}

    def fit_eval(col):
        y = df[col].to_numpy(float)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=a.test_size,
                                              random_state=42)
        m = clone(template).fit(Xtr, ytr)
        p = m.predict(Xte)
        return m, Xte, yte, p, {"R2": r2_score(yte, p),
                                "RMSE_m": float(np.sqrt(mean_squared_error(yte, p))),
                                "MAE_m": float(mean_absolute_error(yte, p)),
                                "n_train": int(len(ytr)), "n_test": int(len(yte))}

    gauge, _, _, _, met_g = fit_eval(a.target_col)
    report["gauge_test_metrics"] = met_g
    if a.control_col in df.columns:
        _, Xte, yte, p_new, met_c = fit_eval(a.control_col)
        p_ref = ref.predict(Xte)
        report["control_confluence_test_metrics"] = met_c
        report["control_vs_trained_model_pkl"] = {
            "RMSE_between_predictions_m": float(np.sqrt(np.mean((p_new - p_ref) ** 2))),
            "R2_reference_model_on_same_test": r2_score(yte, p_ref)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(gauge, open(out, "wb"))
    json.dump(report, open(out.with_name(out.stem + "_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
