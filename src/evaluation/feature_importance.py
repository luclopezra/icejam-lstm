"""
Permutation feature importance.

References
----------
Breiman, L. (2001). Random forests. Machine Learning 45, 5-32.
    doi:10.1023/A:1010933404324
Fisher, A., Rudin, C., Dominici, F. (2019). All models are wrong, but many
    are useful. JMLR 20(177), 1-81.
Strobl, C. et al. (2008). Conditional variable importance for random
    forests. BMC Bioinformatics 9, 307. doi:10.1186/1471-2105-9-307
Hooker, G., Mentch, L., Zhou, S. (2021). Unrestricted permutation forces
    extrapolation. Statistics and Computing 31, 82.
    doi:10.1007/s11222-021-10057-z
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def permutation_importance_member(model, X: np.ndarray, Y: np.ndarray,
                                  masks: dict, feature_names: Sequence[str],
                                  n_repeats: int, seed: int) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    base = model.predict(X, verbose=0, batch_size=1024)
    base_mse = {h: float(np.mean((base[m, h - 1] - Y[m, h - 1]) ** 2))
                for h, m in masks.items()}
    rows = []
    for f_idx, fname in enumerate(feature_names):
        for r in range(n_repeats):
            Xp = X.copy()
            col = Xp[:, :, f_idx].ravel()
            rng.shuffle(col)
            Xp[:, :, f_idx] = col.reshape(Xp.shape[:2])
            pred = model.predict(Xp, verbose=0, batch_size=1024)
            for h, m in masks.items():
                mse = float(np.mean((pred[m, h - 1] - Y[m, h - 1]) ** 2))
                rows.append({"feature": fname, "h": h, "repeat": r,
                             "delta_mse": mse - base_mse[h],
                             "baseline_mse": base_mse[h]})
        logger.info(f"  {fname}: done")
    return pd.DataFrame(rows)


def aggregate_importance(per_member: pd.DataFrame) -> pd.DataFrame:
    """Mean/sd across members of the per-member mean dMSE, per feature and h."""
    pm = (per_member.groupby(["seed", "feature", "h"])["delta_mse"]
          .agg(member_mean="mean", shuffle_sd="std").reset_index())
    g = pm.groupby(["feature", "h"])
    out = g["member_mean"].agg(mean_delta_mse="mean", sd_across_members="std",
                               min_member="min", max_member="max",
                               n_members="count").reset_index()
    out["mean_shuffle_sd"] = g["shuffle_sd"].mean().values
    out["clearly_positive"] = (out.mean_delta_mse - out.sd_across_members) > 0
    out["all_members_positive"] = out["min_member"] > 0
    return out.sort_values(["h", "mean_delta_mse"], ascending=[True, False])
