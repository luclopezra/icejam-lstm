"""

* estimator type and hyper-parameters (AdaBoost.R2, Drucker, 1997);
* number of training samples per tree (root ``n_node_samples``);
* the scikit-learn version stored in the pickle;
* the input domain: for each feature, the range of split thresholds. A tree
  ensemble is piecewise constant and does not extrapolate: outside the
  range of its split thresholds its output no longer varies with that
  feature (Hastie, Tibshirani and Friedman, 2009, ch. 9-10). Q is
  therefore restricted to this range (scenario builder);
* the distribution of the training targets implied by the leaves (weighted
  by samples). It indicates the location of the predicted water level.

References
----------
Drucker, H. (1997). Improving regressors using boosting techniques.
    Proc. 14th ICML, 107-115.
Hastie, T., Tibshirani, R., Friedman, J. (2009). The Elements of
    Statistical Learning, 2nd ed. Springer. doi:10.1007/978-0-387-84858-7
Kowshal, A., Das, A., Lindenschmidt, K.-E. (2025). Environmental
    Modelling & Software 192, 106534. doi:10.1016/j.envsoft.2025.106534
Strobl, C., Boulesteix, A.-L., Zeileis, A., Hothorn, T. (2007). Bias in
    random forest variable importance measures. BMC Bioinformatics 8, 25.
    doi:10.1186/1471-2105-8-25
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def sklearn_version_in_pickle(path: str | Path) -> str | None:
    b = Path(path).read_bytes()
    m = re.search(rb"_sklearn_version\x94\x8c.(\d+\.\d+\.\d+)", b)
    return m.group(1).decode() if m else None


def feature_domain(model) -> pd.DataFrame:
    """Min/max split threshold of every feature over all trees."""
    names = list(model.feature_names_in_)
    lo = {n: np.inf for n in names}
    hi = {n: -np.inf for n in names}
    for est in model.estimators_:
        t = est.tree_
        for f, thr in zip(t.feature, t.threshold):
            if f >= 0:
                n = names[f]
                lo[n] = min(lo[n], thr)
                hi[n] = max(hi[n], thr)
    return pd.DataFrame({"feature": names,
                         "threshold_min": [lo[n] for n in names],
                         "threshold_max": [hi[n] for n in names]})


def leaf_target_distribution(model) -> dict:
    """Sample-weighted quantiles of leaf values, pooled over trees."""
    vals, w = [], []
    for est in model.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        vals.append(t.value[leaf, 0, 0])
        w.append(t.n_node_samples[leaf])
    v = np.concatenate(vals)
    w = np.concatenate(w).astype(float)
    o = np.argsort(v)
    v, cw = v[o], np.cumsum(w[o]) / w.sum()
    q = lambda p: float(v[np.searchsorted(cw, p)])
    return {"leaf_min": float(v.min()), "leaf_max": float(v.max()),
            "leaf_q01": q(0.01), "leaf_q50": q(0.5), "leaf_q99": q(0.99),
            "share_below_241m": float(w[o][v < 241.0].sum() / w.sum())}


def describe(model, pickle_path: str | Path) -> dict:
    est0 = model.estimators_[0]
    return {
        "estimator": type(model).__name__,
        "base_estimator": type(est0).__name__,
        "n_estimators": int(model.n_estimators),
        "learning_rate": float(model.learning_rate),
        "loss": model.loss,
        "random_state": model.random_state,
        "max_depth": int(est0.get_params()["max_depth"]),
        "n_features": int(model.n_features_in_),
        "feature_order": list(model.feature_names_in_),
        "training_samples_per_tree": int(est0.tree_.n_node_samples[0]),
        "implied_scenarios_if_80_20_split":
            round(est0.tree_.n_node_samples[0] / 0.8),
        "sklearn_version_in_pickle": sklearn_version_in_pickle(pickle_path),
        # Impurity-based importances stored in the fitted model (weighted mean
        # over the boosted trees). They describe how the emulator splits its
        # training data; they are biased towards inputs with many distinct
        # values (Strobl et al., 2007) and are reported only to interpret the
        # variance shares of the Monte-Carlo inputs.
        "impurity_importance": {f: round(float(v), 4) for f, v in
                                zip(model.feature_names_in_, model.feature_importances_)},
        **leaf_target_distribution(model),
    }
