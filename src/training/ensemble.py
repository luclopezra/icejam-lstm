"""
Ensemble training and evaluation.

References
----------
Nash, J.E., Sutcliffe, J.V. (1970). J. Hydrol. 10(3), 282-290.
Schaefli, B., Gupta, H.V. (2007). Hydrol. Process. 21, 2075-2080.
    doi:10.1002/hyp.6825
Reimers, N., Gurevych, I. (2017). EMNLP 2017, 338-348.
    doi:10.18653/v1/D17-1035
Bouthillier, X. et al. (2021). Accounting for variance in machine learning
    benchmarks. Proceedings of MLSys 3, 747-769.
Kratzert, F. et al. (2019). HESS 23, 5089-5110. doi:10.5194/hess-23-5089-2019
Kratzert, F. et al. (2024). HESS 28, 4187-4201. doi:10.5194/hess-28-4187-2024
Ben Taieb, S., Bontempi, G., Atiya, A.F., Sorjamaa, A. (2012). A review and
    comparison of strategies for multi-step ahead time series forecasting
    based on the NN5 forecasting competition. Expert Systems with
    Applications 39(8), 7067-7083. doi:10.1016/j.eswa.2012.01.039

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.models.lstm_model import (
    build_lstm_model,
    get_callbacks,
    save_member_weights,
)
from src.utils.data_processing import DataSplits, inverse_transform_target
from src.utils.metrics import compute_all_metrics
from src.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)

SPLITS = ("train", "valid", "test")


@dataclass
class TrainingConfig:

    window_size: int = 365
    lstm_units: tuple = (20, 20)
    dropout_rates: tuple = (0.1, 0.0)
    dense_units: tuple = ()
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 512
    patience_early_stop: int = 20
    patience_lr: int = 4
    lr_factor: float = 0.7
    output_activation: str = "relu"
    loss: str = "mse"
    n_outputs: int = 15          # number of lead times H
    strategy: str = "direct"     # "direct" (one network per h) or "mimo"

    def arch(self, n_features: int) -> dict:
        return dict(
            window_size=self.window_size, n_features=n_features,
            lstm_units=tuple(self.lstm_units),
            dropout_rates=tuple(self.dropout_rates),
            dense_units=tuple(self.dense_units),
            output_activation=self.output_activation,
            learning_rate=self.learning_rate, loss=self.loss,
            n_outputs=1 if self.strategy == "direct" else self.n_outputs,
        )


def weights_file(output_dir, seed: int, h: int | None = None) -> Path:
    """model_seed_<s>.weights.h5 (MIMO) or model_seed_<s>_h<h>.weights.h5 (direct)."""
    tag = f"model_seed_{seed}" + (f"_h{h}" if h is not None else "")
    return Path(output_dir) / f"{tag}.weights.h5"


@dataclass
class EnsembleMember:
    seed: int
    weights_path: str
    epochs_run: int
    best_epoch: int
    history: Dict[str, list] = field(default_factory=dict)


def train_single_member(splits: DataSplits, cfg: TrainingConfig, seed: int,
                        output_dir: Path, h: int | None = None):
    set_global_seed(seed)
    n_features = splits.X_train.shape[2]
    model = build_lstm_model(**cfg.arch(n_features))
    if h is None:
        y_tr, y_va = splits.Y_train, splits.Y_valid
    else:
        j = list(splits.horizons).index(h)
        y_tr, y_va = splits.Y_train[:, [j]], splits.Y_valid[:, [j]]
    callbacks = get_callbacks(
        patience_early_stop=cfg.patience_early_stop,
        patience_lr=cfg.patience_lr,
        lr_factor=cfg.lr_factor,
        checkpoint_path=None,
    )
    logger.info(f"[seed={seed}{'' if h is None else f', h={h}'}] Starting training "
                f"({splits.X_train.shape[0]} train / "
                f"{splits.X_valid.shape[0]} valid samples)...")
    hist = model.fit(
        splits.X_train, y_tr,
        validation_data=(splits.X_valid, y_va),
        epochs=cfg.epochs, batch_size=cfg.batch_size,
        callbacks=callbacks, verbose=2,
    )
    weights_path = save_member_weights(model, weights_file(output_dir, seed, h))
    val = np.asarray(hist.history.get("val_loss", [np.nan]))
    member = EnsembleMember(
        seed=int(seed), weights_path=str(weights_path),
        epochs_run=len(val), best_epoch=int(np.nanargmin(val)) + 1,
        history={k: [float(v) for v in vv] for k, vv in hist.history.items()},
    )
    y_scaled = model.predict(splits.X_all, verbose=0, batch_size=1024)
    pred = inverse_transform_target(y_scaled, splits.scaler_target)
    return member, pred.astype("float32")


def _history_file(output_dir, seed, h=None) -> Path:
    return Path(output_dir) / (f"history_seed_{seed}" + (f"_h{h}" if h else "") + ".json")


def _train_or_resume(splits, cfg, seed, output_dir, h=None):

    tag = f"seed_{seed}" + (f"_h{h}" if h is not None else "")
    cache = Path(output_dir) / f"preds_{tag}.npy"
    hist = _history_file(output_dir, seed, h)
    if cache.exists() and hist.exists() and weights_file(output_dir, seed, h).exists():
        logger.info(f"[{tag}] already trained: reloading predictions")
        with open(hist) as f:
            m = EnsembleMember(**json.load(f))
        return m, np.load(cache)
    m, p = train_single_member(splits, cfg, seed, output_dir, h)
    with open(hist, "w") as f:
        json.dump(asdict(m), f)
    np.save(cache, p)
    return m, p


def train_ensemble(splits: DataSplits, cfg: TrainingConfig, seeds: List[int],
                   output_dir: Path, only_h: List[int] | None = None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    members, preds = [], []
    for i, seed in enumerate(seeds):
        logger.info(f"=== Ensemble member {i+1}/{len(seeds)} (seed={seed}, "
                    f"strategy={cfg.strategy}) ===")
        if cfg.strategy == "direct":
            hs = [int(h) for h in splits.horizons]
            if only_h:
                hs = [h for h in hs if h in set(only_h)]
            cols, parts = [], []
            for h in hs:
                m, p = _train_or_resume(splits, cfg, seed, output_dir, h)
                cols.append(p[:, 0])
                parts.append(m)
            if only_h:
                continue
            p = np.stack(cols, axis=1)
            m = EnsembleMember(
                seed=int(seed),
                weights_path=str(output_dir / f"model_seed_{seed}_h{{h}}.weights.h5"),
                epochs_run=int(sum(x.epochs_run for x in parts)),
                best_epoch=int(parts[0].best_epoch),
                history={})
        elif cfg.strategy == "mimo":
            m, p = _train_or_resume(splits, cfg, seed, output_dir)
        else:
            raise ValueError(f"Unknown strategy {cfg.strategy!r}")
        members.append(m)
        preds.append(p)
    if only_h:
        return None, None
    return members, np.stack(preds, axis=0)


def save_predictions(splits: DataSplits, preds: np.ndarray, seeds: List[int],
                     path: Path) -> None:
    obs = inverse_transform_target(splits.Y_all, splits.scaler_target)
    np.savez_compressed(
        path,
        issue_dates=splits.issue_all.astype("datetime64[D]").astype(str),
        horizons=splits.horizons,
        obs=obs.astype("float32"),
        preds=preds.astype("float32"),
        seeds=np.asarray(seeds, dtype=np.int64),
        train_end=str(splits.train_end), valid_end=str(splits.valid_end),
        test_end=str(splits.test_end),
    )
    logger.info(f"Saved all-issue predictions -> {path}")


def metrics_per_member(splits: DataSplits, preds: np.ndarray,
                       seeds: List[int], q95_threshold: float | None = None) -> pd.DataFrame:
    obs = inverse_transform_target(splits.Y_all, splits.scaler_target)
    rows = []
    for split in SPLITS:
        mask = splits.split_mask(split)
        for j, h in enumerate(splits.horizons):
            m = mask[:, j]
            for k, seed in enumerate(seeds):
                met = compute_all_metrics(obs[m, j], preds[k, m, j], q95_threshold)
                rows.append({"seed": int(seed), "split": split, "h": int(h),
                             "n_days": int(m.sum()), **met})
    return pd.DataFrame(rows)


def select_members(per_member: pd.DataFrame, min_valid_nse: float = 0.0,
                   horizon="all") -> List[int]:
    v = per_member[per_member.split == "valid"]
    if horizon != "all":
        hs = [horizon] if np.isscalar(horizon) else list(horizon)
        v = v[v.h.isin([int(h) for h in hs])]
    worst = v.groupby("seed").apply(lambda g: g.loc[g.NSE.idxmin(), ["h", "NSE"]])
    seeds_in_order = list(dict.fromkeys(per_member.seed.astype(int).tolist()))
    keep = [s for s in seeds_in_order if s in worst.index and worst.loc[s, "NSE"] >= min_valid_nse]
    for s in seeds_in_order:
        if s in worst.index and worst.loc[s, "NSE"] < min_valid_nse:
            logger.warning(
                f"Member seed={s} excluded: NSE_valid(h={int(worst.loc[s, 'h'])}) = "
                f"{worst.loc[s, 'NSE']:.3f} < {min_valid_nse}")
    return keep


def selection_criterion(min_valid_nse: float = 0.0, horizon="all") -> str:
    hs = "every h" if horizon == "all" else f"h={horizon}"
    return f"NSE_valid >= {min_valid_nse} at {hs}"


def aggregate(per_member: pd.DataFrame, retained: List[int]) -> pd.DataFrame:
    d = per_member[per_member.seed.isin(retained)]
    metric_cols = [c for c in d.columns if c not in ("seed", "split", "h", "n_days")]
    g = d.groupby(["split", "h"])
    out = []
    for (split, h), grp in g:
        row = {"split": split, "h": int(h), "n_days": int(grp.n_days.iloc[0]),
               "n_members": int(len(grp))}
        for c in metric_cols:
            v = grp[c].astype(float).dropna()
            row[f"{c}_mean"] = float(v.mean()) if len(v) else np.nan
            row[f"{c}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            row[f"{c}_min"] = float(v.min()) if len(v) else np.nan
            row[f"{c}_max"] = float(v.max()) if len(v) else np.nan
        out.append(row)
    res = pd.DataFrame(out)
    order = {s: i for i, s in enumerate(SPLITS)}
    return res.sort_values(["split", "h"], key=lambda c: c.map(order)
                           if c.name == "split" else c).reset_index(drop=True)


def envelope_coverage(splits: DataSplits, preds: np.ndarray,
                      retained_idx: List[int], split: str = "test",
                      h: int = 1, q_lo: float = 0.05, q_hi: float = 0.95,
                      q95_threshold: float | None = None) -> Dict[str, float]:
    obs = inverse_transform_target(splits.Y_all, splits.scaler_target)
    j = h - 1
    m = splits.split_mask(split)[:, j]
    p = preds[retained_idx][:, m, j]
    lo, hi = np.quantile(p, q_lo, axis=0), np.quantile(p, q_hi, axis=0)
    o = obs[m, j]
    inside = (o >= lo) & (o <= hi)
    out = {"split": split, "h": h, "n_days": int(m.sum()),
           "coverage_5_95": float(np.mean(inside))}
    thr = np.quantile(o, 0.95) if q95_threshold is None else q95_threshold
    hi_days = o >= thr
    out["coverage_5_95_q95days"] = float(np.mean(inside[hi_days]))
    out["n_q95days"] = int(hi_days.sum())
    return out
