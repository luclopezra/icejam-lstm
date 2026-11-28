"""
Permutation feature importance over the retained members.

    python -m scripts.run_feature_importance --run-dir outputs/<run>

"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_ensemble_training import load_splits, sha256
from src.evaluation.feature_importance import (
    aggregate_importance,
    permutation_importance_member,
)
from src.models.lstm_model import load_member_model
from src.training.ensemble import weights_file
from src.evaluation.run_io import run_strategy

log = logging.getLogger("fi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    run_dir = Path(args.run_dir)
    cfg = json.load(open(run_dir / "config_used.json"))
    if sha256(cfg["paths"]["input_csv"]) != cfg["_provenance"]["input_csv_sha256"]:
        raise RuntimeError("Input data changed since training; re-train first.")
    splits = load_splits(cfg)
    arch = json.load(open(run_dir / "models" / "architecture.json"))
    retained = json.load(open(run_dir / "metrics" / "retained_members.json"))["seeds_retained"]
    hs = cfg["evaluation"].get("fi_horizons", [1])
    n_rep = int(cfg["evaluation"].get("fi_repeats", 10))

    test = splits.split_mask("test")
    rows = np.any(test[:, [h - 1 for h in hs]], axis=1)
    X, Y = splits.X_all[rows], splits.Y_all[rows]
    masks = {h: test[rows, h - 1] for h in hs}
    log.info(f"FI on {X.shape[0]} issue dates; horizons {hs}; "
             f"{len(retained)} members x {n_rep} shuffles")

    frames = []
    direct = run_strategy(run_dir) == "direct"
    for s in retained:
        log.info(f"Member seed={s}")
        if direct:
            # one single-output network per lead time: permute for each h
            # with the network of that h (its output column 0 = lead h)
            for h in hs:
                model = load_member_model(weights_file(run_dir / "models", s, h), arch)
                df = permutation_importance_member(model, X, Y[:, [h - 1]], {1: masks[h]},
                                                   splits.feature_names, n_rep,
                                                   seed=int(cfg["ensemble"]["base_seed"]))
                df["h"] = h
                df.insert(0, "seed", s)
                frames.append(df)
        else:
            model = load_member_model(weights_file(run_dir / "models", s), arch)
            df = permutation_importance_member(model, X, Y, masks,
                                               splits.feature_names, n_rep,
                                               seed=int(cfg["ensemble"]["base_seed"]))
            df.insert(0, "seed", s)
            frames.append(df)
    per = pd.concat(frames, ignore_index=True)
    (run_dir / "metrics").mkdir(exist_ok=True)
    per.to_csv(run_dir / "metrics" / "feature_importance_per_member.csv", index=False)
    agg = aggregate_importance(per)
    agg.to_csv(run_dir / "metrics" / "feature_importance.csv", index=False)
    log.info("\n" + agg.to_string(index=False))

    from scripts.plot_feature_importance import plot_two_panel
    plot_two_panel(agg[agg.h == hs[0]], run_dir / "figures" / "fig05_feature_importance",
                   h=hs[0], n_members=len(retained))


if __name__ == "__main__":
    main()
