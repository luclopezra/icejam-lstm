"""
Train the multi-horizon LSTM ensemble.

Usage (from the project root)
-----------------------------
    python -m scripts.run_ensemble_training --config config/config.yaml \
        --run-name lstm_R1

Outputs under ``outputs/<run-name>/``:
    config_used.json             resolved configuration + data file SHA-256
    models/model_seed_<s>.weights.h5, models/history_seed_<s>.json
    predictions_all_issues.npz   obs and member predictions, every issue date
    metrics/metrics_per_member.csv   seed x split x h
    metrics/retained_members.json    validation filter result
    metrics/metrics_aggregated.csv   mean/sd/min/max over retained members
    run.log

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

from src.utils.config import load_config
from src.utils.data_processing import build_datasets, load_raw_dataframe
from src.utils.reproducibility import get_seed_list
from src.training.ensemble import (
    TrainingConfig,
    aggregate,
    metrics_per_member,
    save_predictions,
    select_members,
    selection_criterion,
    train_ensemble,
)
import pandas as pd


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )


def training_config(cfg: dict) -> TrainingConfig:
    return TrainingConfig(
        window_size=cfg["model"]["window_size"],
        lstm_units=tuple(cfg["model"]["lstm_units"]),
        dropout_rates=tuple(cfg["model"]["dropout_rates"]),
        dense_units=tuple(cfg["model"].get("dense_units", [])),
        learning_rate=cfg["model"]["learning_rate"],
        epochs=cfg["training"]["epochs"],
        batch_size=cfg["training"]["batch_size"],
        patience_early_stop=cfg["training"]["patience_early_stop"],
        patience_lr=cfg["training"]["patience_lr"],
        lr_factor=cfg["training"]["lr_factor"],
        output_activation=cfg["model"].get("output_activation", "relu"),
        loss=cfg["model"].get("loss", "mse"),
        n_outputs=int(cfg["data"]["n_horizons"]),
        strategy=cfg["model"].get("strategy", "direct"),
    )


def load_splits(cfg: dict):
    df = load_raw_dataframe(cfg["paths"]["input_csv"])
    return build_datasets(
        df=df,
        target_col=cfg["data"]["target_col"],
        feature_cols=cfg["data"]["feature_cols"],
        train_end=cfg["data"]["train_end"],
        valid_end=cfg["data"]["valid_end"],
        test_end=cfg["data"].get("test_end"),
        window_size=cfg["model"]["window_size"],
        n_horizons=cfg["data"]["n_horizons"],
    )


def write_selection(out: Path, ens_cfg: dict, per_member, seeds, members_info,
                    log) -> list:
    mvn = ens_cfg.get("min_valid_nse", 0.0)
    hz = ens_cfg.get("filter_horizon", "all")
    retained = select_members(per_member, mvn, hz)
    v = per_member[per_member.split == "valid"]
    worst = v.groupby("seed").NSE.min()
    with open(out / "metrics" / "retained_members.json", "w") as f:
        json.dump({"criterion": selection_criterion(mvn, hz),
                   "seeds_all": seeds, "seeds_retained": retained,
                   "min_valid_nse_any_h": {int(s): float(worst[s]) for s in worst.index},
                   "members": members_info}, f, indent=2)
    agg = aggregate(per_member, retained)
    agg.to_csv(out / "metrics" / "metrics_aggregated.csv", index=False)
    log.info(f"Retained {len(retained)}/{len(seeds)} members ({selection_criterion(mvn, hz)}): "
             f"{retained}")
    t = agg[(agg.split == "test") & (agg.h.isin([1, 2, 4, 7, 15]))]
    log.info("\n" + t[["h", "n_members", "NSE_mean", "NSE_sd", "KGE_prime_mean",
                       "RMSE_m3s_mean"]].to_string(index=False))
    return retained


def reselect(run_dir: Path, cfg: dict, config_file: str = "") -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    log = logging.getLogger("reselect")
    used = json.load(open(run_dir / "config_used.json"))
    old = json.load(open(run_dir / "metrics" / "retained_members.json"))
    per_member = pd.read_csv(run_dir / "metrics" / "metrics_per_member.csv")
    prev = dict(used["ensemble"])
    prev_eval = dict(used.get("evaluation", {}))
    for k in ("min_valid_nse", "filter_horizon"):
        used["ensemble"][k] = cfg["ensemble"].get(k, used["ensemble"].get(k))
    used["evaluation"] = dict(cfg.get("evaluation", prev_eval))
    used["_provenance"]["reselected"] = {
        "when": datetime.now().isoformat(timespec="seconds"),
        "config_file": config_file,
        "previous_criterion": old["criterion"],
        "previous_retained": old["seeds_retained"],
        "previous_ensemble_block": prev,
        "previous_evaluation_block": prev_eval}
    with open(run_dir / "config_used.json", "w") as f:
        json.dump(used, f, indent=2, default=str)
    write_selection(run_dir, used["ensemble"], per_member, old["seeds_all"],
                    old.get("members", []), log)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the R1 LSTM ensemble.")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--reselect", default=None, metavar="RUN_DIR",
                    help="re-apply the member filter to a finished run and exit")
    ap.add_argument("--only-h", nargs="+", type=int, default=None,
                    help="direct strategy: train only these lead times (e.g. to "
                         "run several processes in parallel) and exit; run again "
                         "without --only-h to assemble")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.reselect:
        reselect(Path(args.reselect), cfg, args.config)
        return
    run_name = args.run_name or datetime.now().strftime("lstm_R1_%Y%m%d_%H%M%S")
    out = Path(cfg["paths"]["output_dir"]) / run_name
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)
    tag = "" if not args.only_h else "_h" + "-".join(str(h) for h in args.only_h)
    setup_logging(out / f"run{tag}.log")
    log = logging.getLogger("train")
    log.info(f"Run: {run_name} -> {out}")

    data_sha = sha256(cfg["paths"]["input_csv"])
    prev = out / "config_used.json"
    if prev.exists():
        # a resumed or parallel run must use the same data file
        old_sha = json.load(open(prev))["_provenance"]["input_csv_sha256"]
        if old_sha != data_sha and any((out / "models").glob("preds_seed_*.npy")):
            raise RuntimeError("Input data changed since this run started; use a new "
                               "--run-name or delete the run directory.")
    resolved = dict(cfg)
    resolved["_provenance"] = {
        "config_file": str(args.config),
        "input_csv_sha256": data_sha,
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    if not args.only_h or not prev.exists():
        with open(prev, "w") as f:
            json.dump(resolved, f, indent=2, default=str)

    splits = load_splits(cfg)
    tcfg = training_config(cfg)
    seeds = get_seed_list(cfg["ensemble"]["n_members"], cfg["ensemble"]["base_seed"])
    log.info(f"Ensemble seeds: {seeds}")
    with open(out / "models" / "architecture.json", "w") as f:
        json.dump(tcfg.arch(splits.X_train.shape[2]), f, indent=2)
    with open(out / "models" / "strategy.json", "w") as f:
        json.dump({"strategy": tcfg.strategy, "horizons": [int(h) for h in splits.horizons],
                   "weights": "model_seed_<s>_h<h>.weights.h5" if tcfg.strategy == "direct"
                   else "model_seed_<s>.weights.h5"}, f, indent=2)

    members, preds = train_ensemble(splits, tcfg, seeds, out / "models", args.only_h)
    if args.only_h:
        log.info(f"Trained lead times {args.only_h}; run again without --only-h "
                 "to assemble the ensemble.")
        return
    save_predictions(splits, preds, seeds, out / "predictions_all_issues.npz")

    thr = None
    if cfg["evaluation"].get("q95_threshold") == "full_record":
        from src.utils.data_processing import inverse_transform_target
        import numpy as np
        o = inverse_transform_target(splits.Y_all[:, 0], splits.scaler_target)
        td = splits.target_dates()[:, 0]
        thr = float(np.nanquantile(o[td <= splits.test_end], 0.95))
        log.info(f"NSE_q95 threshold (full record): {thr:.1f} m3/s")
    per_member = metrics_per_member(splits, preds, seeds, thr)
    per_member.to_csv(out / "metrics" / "metrics_per_member.csv", index=False)
    write_selection(out, cfg["ensemble"], per_member, seeds,
                    [m.__dict__ | {"history": None} for m in members], log)
    log.info(f"Done: {out}")


if __name__ == "__main__":
    main()
