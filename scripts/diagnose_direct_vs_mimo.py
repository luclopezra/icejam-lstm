"""
Strategies: Ben Taieb, S., Bontempi, G., Atiya, A.F., Sorjamaa, A. (2012).
Expert Systems with Applications 39(8), 7067-7083.
doi:10.1016/j.eswa.2012.01.039
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_ensemble_training import load_splits, sha256, training_config
from src.training.ensemble import train_single_member
from src.utils.metrics import compute_all_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimo-run", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 4, 7, 15])
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    log = logging.getLogger("diagnose")
    run = Path(a.mimo_run)
    cfg = json.load(open(run / "config_used.json"))
    if sha256(cfg["paths"]["input_csv"]) != cfg["_provenance"]["input_csv_sha256"]:
        raise RuntimeError("Input data changed since the MIMO run.")
    z = np.load(run / "predictions_all_issues.npz", allow_pickle=True)
    seeds_all = [int(s) for s in z["seeds"]]
    seeds = a.seeds or seeds_all[:1]
    splits = load_splits(cfg)
    if not np.array_equal(splits.issue_all.astype("datetime64[D]"),
                          z["issue_dates"].astype("datetime64[D]")):
        raise RuntimeError("Issue dates differ from the MIMO run.")
    tcfg = training_config(cfg)
    tcfg.strategy = "direct"
    out = Path(a.out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    thr = None
    if cfg.get("evaluation", {}).get("q95_threshold") == "full_record":
        from src.evaluation.run_io import full_record_q95, load_run
        thr = full_record_q95(load_run(run))
    obs = z["obs"].astype(float)
    rows = []
    for s in seeds:
        k = seeds_all.index(s)
        for h in a.horizons:
            j = list(splits.horizons).index(h)
            log.info(f"seed {s}, h = {h}")
            m, p = train_single_member(splits, tcfg, s, out / "models", h)
            with open(out / "models" / f"history_seed_{s}_h{h}.json", "w") as f:
                json.dump(m.__dict__, f)
            for split in ("valid", "test"):
                mask = splits.split_mask(split)[:, j]
                for name, pred in (("MIMO (15 outputs)", z["preds"][k, :, j]),
                                   ("direct (1 output)", p[:, 0])):
                    met = compute_all_metrics(obs[mask, j], pred[mask], thr)
                    rows.append({"seed": s, "h": h, "split": split, "strategy": name,
                                 "n_days": int(mask.sum()), **met})
            pd.DataFrame(rows).to_csv(out / "direct_vs_mimo.csv", index=False)
    df = pd.DataFrame(rows)
    summ = df.groupby(["split", "h", "strategy"])[
        ["NSE", "KGE_prime", "RMSE_m3s", "NSE_high_flow_q95", "Peak_Flow_Error_pct"]].mean()
    summ.to_csv(out / "direct_vs_mimo_summary.csv")
    log.info("\n" + summ.round(3).to_string())
    json.dump({"mimo_run": str(run), "seeds": seeds, "horizons": a.horizons,
               "q95_threshold": thr, "criterion": "choose on validation"},
              open(out / "settings.json", "w"), indent=2)


if __name__ == "__main__":
    main()
