
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class RunData:
    run_dir: Path
    cfg: dict
    issue: np.ndarray        
    horizons: np.ndarray     
    obs: np.ndarray          
    preds: np.ndarray        
    seeds: list
    retained: list
    train_end: np.datetime64
    valid_end: np.datetime64
    test_end: np.datetime64

    @property
    def retained_idx(self) -> list:
        return [self.seeds.index(s) for s in self.retained]

    def target_dates(self) -> np.ndarray:
        return self.issue[:, None] + self.horizons[None, :].astype("timedelta64[D]")

    def split_mask(self, split: str) -> np.ndarray:
        td = self.target_dates()
        if split == "train":
            m = td <= self.train_end
        elif split == "valid":
            m = (td > self.train_end) & (td <= self.valid_end)
        elif split == "test":
            m = (td > self.valid_end) & (td <= self.test_end)
        else:
            raise ValueError(split)
        return m & np.isfinite(self.obs)

    def series(self, split: str, h: int = 1, retained_only: bool = True):
        j = int(h) - 1
        m = self.split_mask(split)[:, j]
        idx = self.retained_idx if retained_only else list(range(len(self.seeds)))
        return (self.target_dates()[m, j], self.obs[m, j],
                self.preds[idx][:, m, j])

    def training_samples(self) -> np.ndarray:
        last = self.issue + np.timedelta64(int(self.horizons.max()), "D")
        return self.issue[(last <= self.train_end) & np.all(np.isfinite(self.obs), 1)]

    def validation_samples(self) -> np.ndarray:
        first = self.issue + np.timedelta64(1, "D")
        last = self.issue + np.timedelta64(int(self.horizons.max()), "D")
        ok = (first > self.train_end) & (last <= self.valid_end) & \
            np.all(np.isfinite(self.obs), 1)
        return self.issue[ok]


def full_record_q95(run: "RunData") -> float:
    td = run.target_dates()[:, 0]
    o = run.obs[:, 0]
    ok = np.isfinite(o) & (td <= run.test_end)
    return float(np.quantile(o[ok], 0.95))


def metrics_from_run(run: "RunData", q95_threshold: float | None):
    from src.utils.metrics import compute_all_metrics
    rows = []
    for split in ("train", "valid", "test"):
        mask = run.split_mask(split)
        for j, h in enumerate(run.horizons):
            m = mask[:, j]
            for k, seed in enumerate(run.seeds):
                rows.append({"seed": seed, "split": split, "h": int(h),
                             "n_days": int(m.sum()),
                             **compute_all_metrics(run.obs[m, j], run.preds[k, m, j],
                                                   q95_threshold)})
    return pd.DataFrame(rows)


def load_run(run_dir: str | Path) -> RunData:
    run_dir = Path(run_dir)
    z = np.load(run_dir / "predictions_all_issues.npz")
    with open(run_dir / "config_used.json") as f:
        cfg = json.load(f)
    with open(run_dir / "metrics" / "retained_members.json") as f:
        ret = json.load(f)
    return RunData(
        run_dir=run_dir, cfg=cfg,
        issue=z["issue_dates"].astype("datetime64[D]"),
        horizons=z["horizons"].astype(int),
        obs=z["obs"].astype(float), preds=z["preds"].astype(float),
        seeds=[int(s) for s in z["seeds"]],
        retained=[int(s) for s in ret["seeds_retained"]],
        train_end=np.datetime64(str(z["train_end"]), "D"),
        valid_end=np.datetime64(str(z["valid_end"]), "D"),
        test_end=np.datetime64(str(z["test_end"]), "D"),
    )


def run_strategy(run_dir: str | Path) -> str:
    f = Path(run_dir) / "models" / "strategy.json"
    return json.load(open(f))["strategy"] if f.exists() else "mimo"


def member_history(run_dir: str | Path, seed: int, h: int = 1) -> dict:
    d = Path(run_dir) / "models"
    f = d / (f"history_seed_{seed}_h{h}.json" if run_strategy(run_dir) == "direct"
             else f"history_seed_{seed}.json")
    with open(f) as fh:
        return json.load(fh)["history"]
