"""
Data loading and preprocessing utilities.

References
----------
Ben Taieb, S., Bontempi, G., Atiya, A.F., Sorjamaa, A. (2012). A review and
    comparison of strategies for multi-step ahead time series forecasting
    based on the NN5 forecasting competition. Expert Systems with
    Applications 39(8), 7067-7083. doi:10.1016/j.eswa.2012.01.039
Bergmeir, C., Benitez, J.M. (2012). On the use of cross-validation for time
    series predictor evaluation. Information Sciences 191, 192-213.
    doi:10.1016/j.ins.2011.12.028
Roberts, D.R. et al. (2017). Cross-validation strategies for data with
    temporal, spatial, hierarchical, or phylogenetic structure. Ecography
    40(8), 913-929. doi:10.1111/ecog.02881
Lopez de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
    chapter 7 (purging of overlapping labels).

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


@dataclass
class DataSplits:
    """
    Container for the multi-horizon samples.

    Arrays with suffix ``_train``/``_valid`` are the purged training and
    validation samples used by ``model.fit``. ``X_all``/``Y_all`` hold *every*
    issue date for which a full input window exists. They are used to
    predict once and then evaluate by target date (see ``targets_for``).
    All target arrays are in scaled units; use ``inverse_transform_target``.
    """

    X_train: np.ndarray          # (n_train, L, n_features) float32
    Y_train: np.ndarray          # (n_train, H) float32
    issue_train: np.ndarray      # (n_train,) datetime64[D]

    X_valid: np.ndarray
    Y_valid: np.ndarray
    issue_valid: np.ndarray

    X_all: np.ndarray            # (n_issue, L, n_features)
    Y_all: np.ndarray            # (n_issue, H) - NaN where target missing
    issue_all: np.ndarray        # (n_issue,) datetime64[D]

    horizons: np.ndarray         # (H,) = 1..H
    feature_names: list
    target_name: str
    scaler_target: MinMaxScaler
    scaler_features: MinMaxScaler
    train_end: np.datetime64
    valid_end: np.datetime64
    test_end: np.datetime64
    window_size: int

    # ------------------------------------------------------------------
    def target_dates(self) -> np.ndarray:
        """(n_issue, H) array of target dates t + h."""
        return (
            self.issue_all[:, None]
            + self.horizons[None, :].astype("timedelta64[D]")
        )

    def split_mask(self, split: str) -> np.ndarray:
        """
        Boolean mask (n_issue, H): True where the TARGET date t+h belongs to
        ``split`` ('train', 'valid', 'test') and the observation exists.
        """
        td = self.target_dates()
        if split == "train":
            m = td <= self.train_end
        elif split == "valid":
            m = (td > self.train_end) & (td <= self.valid_end)
        elif split == "test":
            m = (td > self.valid_end) & (td <= self.test_end)
        else:
            raise ValueError(f"Unknown split '{split}'")
        return m & np.isfinite(self.Y_all)


def load_raw_dataframe(input_csv: Path | str) -> pd.DataFrame:
    """
    Load the daily table. Must contain ``Year``, ``Month``, ``Day`` plus the
    target and predictor columns. Extra columns (quality flags, data status)
    are kept and ignored by the model.
    """
    df = pd.read_csv(input_csv)
    required = {"Year", "Month", "Day"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Input CSV must contain columns {required}; got {set(df.columns)}"
        )
    df.index = pd.to_datetime(df[["Year", "Month", "Day"]])
    df = df.drop(columns=["Year", "Month", "Day"]).sort_index()
    if df.index.has_duplicates:
        raise ValueError("Duplicated dates in input CSV.")
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    if len(full) != len(df):
        logger.warning(
            f"Input CSV has {len(full) - len(df)} missing calendar days; "
            "they are inserted as NaN (samples touching them are dropped)."
        )
        df = df.reindex(full)
    logger.info(
        f"Loaded data from {input_csv}: {df.shape[0]} rows, "
        f"{df.shape[1]} columns, range {df.index.min().date()} -> "
        f"{df.index.max().date()}"
    )
    return df


def _scale(df: pd.DataFrame, target_col: str, feature_cols: list[str],
           train_end: np.datetime64):
    """Fit MinMax scalers on rows <= train_end (inclusive) and transform."""
    time = df.index.values.astype("datetime64[D]")
    fit_rows = time <= train_end
    if fit_rows.sum() == 0:
        raise ValueError("No rows on or before train_end.")

    scaler_target = MinMaxScaler()
    y = df[target_col].to_numpy(dtype=float).reshape(-1, 1)
    scaler_target.fit(y[fit_rows & np.isfinite(y[:, 0])])
    y_scaled = scaler_target.transform(y)[:, 0]

    scaler_features = MinMaxScaler()
    Xf = df[feature_cols].to_numpy(dtype=float)
    ok = fit_rows & np.all(np.isfinite(Xf), axis=1)
    scaler_features.fit(Xf[ok])
    X_scaled = scaler_features.transform(Xf)
    return time, X_scaled.astype("float32"), y_scaled.astype("float32"), \
        scaler_target, scaler_features


def build_datasets(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    train_end: str,
    valid_end: str,
    test_end: Optional[str] = None,
    window_size: int = 365,
    n_horizons: int = 15,
    forecast_horizon: Optional[int] = None,
) -> DataSplits:
    """
    Build purged multi-horizon samples.

    """
    if forecast_horizon is not None:
        n_horizons = int(forecast_horizon)
    H = int(n_horizons)
    L = int(window_size)

    cols = [target_col] + list(feature_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from dataframe: {missing}")

    tr_end = np.datetime64(train_end, "D")
    va_end = np.datetime64(valid_end, "D")
    te_end = np.datetime64(test_end, "D") if test_end else \
        df.index.values.astype("datetime64[D]")[-1]

    time, Xs, ys, sc_t, sc_f = _scale(df, target_col, list(feature_cols), tr_end)
    T = len(time)
    if T <= L:
        raise ValueError(f"Series length {T} must exceed window size {L}.")

    issue_idx = np.arange(L - 1, T)
    windows = sliding_window_view(Xs, window_shape=L, axis=0)  # (T-L+1, F, L)
    windows = np.ascontiguousarray(np.transpose(windows, (0, 2, 1)))  # (n, L, F)

    Y = np.full((len(issue_idx), H), np.nan, dtype="float32")
    for h in range(1, H + 1):
        tgt = issue_idx + h
        ok = tgt < T
        Y[ok, h - 1] = ys[tgt[ok]]

    issue_dates = time[issue_idx]
    inputs_ok = np.all(np.isfinite(windows), axis=(1, 2))
    if (~inputs_ok).any():
        logger.warning(f"{(~inputs_ok).sum()} issue dates dropped (NaN inputs).")
    windows, Y, issue_dates = windows[inputs_ok], Y[inputs_ok], issue_dates[inputs_ok]

    horizons = np.arange(1, H + 1)
    first_tgt = issue_dates + np.timedelta64(1, "D")
    last_tgt = issue_dates + np.timedelta64(H, "D")
    complete = np.all(np.isfinite(Y), axis=1)

    train_mask = complete & (last_tgt <= tr_end)
    valid_mask = complete & (first_tgt > tr_end) & (last_tgt <= va_end)

    splits = DataSplits(
        X_train=windows[train_mask], Y_train=Y[train_mask],
        issue_train=issue_dates[train_mask],
        X_valid=windows[valid_mask], Y_valid=Y[valid_mask],
        issue_valid=issue_dates[valid_mask],
        X_all=windows, Y_all=Y, issue_all=issue_dates,
        horizons=horizons, feature_names=list(feature_cols),
        target_name=target_col, scaler_target=sc_t, scaler_features=sc_f,
        train_end=tr_end, valid_end=va_end, test_end=te_end, window_size=L,
    )
    n_test_dates = int(((time > va_end) & (time <= te_end)).sum())
    logger.info(
        f"Samples (purged) -> train: {splits.X_train.shape}, "
        f"valid: {splits.X_valid.shape}; all issue dates: {windows.shape[0]}"
    )
    logger.info(
        f"Issue dates for training: {splits.issue_train.min()} -> "
        f"{splits.issue_train.max()}; validation: {splits.issue_valid.min()} -> "
        f"{splits.issue_valid.max()}"
    )
    logger.info(
        f"Test target dates: {va_end + np.timedelta64(1, 'D')} -> {te_end} "
        f"({n_test_dates} days); horizons h = 1..{H}; window L = {L} d."
    )
    return splits


def windows_for_issue_dates(
    splits: DataSplits, issue_dates: list[str] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    req = np.asarray(pd.to_datetime(issue_dates).values.astype("datetime64[D]"))
    pos = {d: i for i, d in enumerate(splits.issue_all)}
    keep = [d for d in req if d in pos]
    missing = [str(d) for d in req if d not in pos]
    if missing:
        logger.warning(f"Issue dates without a full input window: {missing}")
    idx = np.array([pos[d] for d in keep], dtype=int)
    return splits.X_all[idx], np.asarray(keep)


def inverse_transform_target(
    y_scaled: np.ndarray, scaler_target: MinMaxScaler
) -> np.ndarray:
    """Convert scaled values (any shape) back to discharge units (m3/s)."""
    y = np.asarray(y_scaled, dtype=float)
    shp = y.shape
    out = scaler_target.inverse_transform(y.reshape(-1, 1)).reshape(shp)
    return out
