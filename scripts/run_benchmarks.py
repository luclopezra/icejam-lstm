"""
Benchmark models for Table 4.

    python -m scripts.run_benchmarks --config config/config.yaml \
        --lstm-run outputs/<run> [--output-dir outputs/benchmarks_R1]

Reference models (same predictors as the LSTM, taken on the issue date t):
    Persistence      Q_FM(t+h) = Q_FM(t)
    MLR (+Q_FM)      linear regression, predictors at t plus Q_FM(t)
    RF  (+Q_FM)      random forest (Breiman, 2001), 200 trees, depth 20
    MLR (no Q_FM)    same predictors as the LSTM (no target-gauge input)
    RF  (no Q_FM)

References
----------
Breiman, L. (2001). Random forests. Machine Learning 45, 5-32.
Schaefli, B., Gupta, H.V. (2007). Do Nash values have value? Hydrological
    Processes 21, 2075-2080 (choice of benchmark models).
Ben Taieb, S. et al. (2012). Expert Systems with Applications 39, 7067-7083.
Meinshausen, N. (2006). Quantile regression forests. JMLR 7, 983-999.
Newey, W.K., West, K.D. (1987). A simple, positive semi-definite,
    heteroskedasticity and autocorrelation consistent covariance matrix.
    Econometrica 55(3), 703-708.
Newey, W.K., West, K.D. (1994). Automatic lag selection in covariance matrix
    estimation. Review of Economic Studies 61(4), 631-653.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.utils.config import load_config
from src.utils.data_processing import load_raw_dataframe
from src.utils.metrics import compute_all_metrics
from scipy.stats import norm

log = logging.getLogger("benchmarks")
INTERVAL_H = (1, 7)
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
QS_ALL = tuple(sorted({0.05, 0.95} | {round(0.5 - c / 2, 3) for c in LEVELS}
                      | {round(0.5 + c / 2, 3) for c in LEVELS}))


def ols_hac(X: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    """OLS with Newey-West (Bartlett) standard errors; lag = floor(4 (n/100)^(2/9))."""
    from scipy import stats
    n = len(y)
    Xc = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    u = y - Xc @ beta
    L = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    XtXi = np.linalg.inv(Xc.T @ Xc)
    Xu = Xc * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=n - Xc.shape[1])
    sx = np.r_[np.nan, X.std(axis=0)]
    return pd.DataFrame({"term": ["intercept"] + names, "coef": beta, "se_HAC": se,
                         "t": t, "p": p, "std_coef": beta * sx / y.std(),
                         "nw_lag": L, "n": n})


def qrf_quantiles(rf, X_tr, y_tr, X_te, qs=(0.05, 0.95)) -> np.ndarray:
    """Quantile regression forest (Meinshausen, 2006) from a fitted sklearn RF."""
    leaves_tr = rf.apply(X_tr)            
    leaves_te = rf.apply(X_te)
    n_te, n_trees = leaves_te.shape
    W = np.zeros((n_te, len(y_tr)))
    for t in range(n_trees):
        lt = leaves_tr[:, t]
        uniq, inv, counts = np.unique(lt, return_inverse=True, return_counts=True)
        pos = {leaf: i for i, leaf in enumerate(uniq)}
        idx = np.array([pos.get(l, -1) for l in leaves_te[:, t]])
        ok = idx >= 0
        member = (inv[None, :] == idx[ok][:, None])
        W[ok] += member / counts[idx[ok]][:, None]
    W /= n_trees
    order = np.argsort(y_tr)
    ys, Ws = y_tr[order], np.cumsum(W[:, order], axis=1)
    out = np.empty((n_te, len(qs)))
    for k, q in enumerate(qs):
        out[:, k] = ys[np.argmax(Ws >= q * Ws[:, -1:], axis=1)]
    return out


def tabular(df: pd.DataFrame, target: str, feats: list[str], H: int):
    """X at issue date t (features and Q_FM(t)); Y[:, h-1] = Q_FM(t+h)."""
    X_feat = df[feats].to_numpy(float)
    q = df[target].to_numpy(float)
    T = len(df)
    Y = np.full((T, H), np.nan)
    for h in range(1, H + 1):
        Y[:-h, h - 1] = q[h:]
    issue = df.index.values.astype("datetime64[D]")
    return issue, X_feat, q, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--lstm-run", default=None,
                    help="LSTM run dir; its test dates and metrics are added.")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--rf-trees", type=int, default=200)
    ap.add_argument("--rf-max-depth", type=int, default=20)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.output_dir or Path(cfg["paths"]["output_dir"]) / "benchmarks_R1")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.FileHandler(out / "benchmarks.log", "w"),
                                  logging.StreamHandler()])
    seed = int(cfg["ensemble"]["base_seed"])
    H = int(cfg["data"]["n_horizons"])
    tr_end = np.datetime64(cfg["data"]["train_end"], "D")
    va_end = np.datetime64(cfg["data"]["valid_end"], "D")
    te_end = np.datetime64(cfg["data"]["test_end"], "D")

    df = load_raw_dataframe(cfg["paths"]["input_csv"])
    target, feats = cfg["data"]["target_col"], cfg["data"]["feature_cols"]
    issue, Xf, q, Y = tabular(df, target, feats, H)
    ok_x = np.all(np.isfinite(Xf), 1) & np.isfinite(q)
    first_issue = issue[0] + np.timedelta64(int(cfg["model"]["window_size"]) - 1, "D")

    rows, preds_out, coef_rows, cov_rows, lvl_rows = [], {}, [], [], []

    def add_levels(model_name, h, obs, intervals, thr):
        """intervals: {nominal level: (lo, hi)} -> rows of coverage_by_level.csv"""
        hi_days = obs >= thr if thr else np.zeros(len(obs), bool)
        for c, (lo_, hi_) in sorted(intervals.items()):
            ins = (obs >= lo_) & (obs <= hi_)
            lvl_rows.append({"model": model_name, "h": h, "nominal": c,
                             "coverage_all": float(ins.mean()), "n_days": int(len(obs)),
                             "coverage_q95days": float(ins[hi_days].mean()) if hi_days.any() else np.nan,
                             "n_q95days": int(hi_days.sum()),
                             "mean_width_m3s": float(np.mean(hi_ - lo_))})
    run, lstm_dates, common = None, {}, {}
    if a.lstm_run:
        from src.evaluation.run_io import full_record_q95, load_run
        run = load_run(a.lstm_run)
        lstm_dates = {h: run.series("test", h)[0] for h in range(1, H + 1)}
    # Same NSE_q95 threshold as the LSTM: 95th percentile of the full record
    tgt1 = issue + np.timedelta64(1, "D")
    rec = Y[:, 0][np.isfinite(Y[:, 0]) & (tgt1 <= te_end) & (issue >= first_issue)]
    q95_full = float(np.quantile(rec, 0.95)) if cfg["evaluation"].get(
        "q95_threshold") == "full_record" else None
    if run is not None and q95_full is not None:
        q95_lstm = full_record_q95(run)
        log.info(f"NSE_q95 threshold: benchmark record {q95_full}, LSTM run {q95_lstm}; "
                 "the LSTM value is used for every model")
        q95_full = q95_lstm
    else:
        log.info(f"NSE_q95 threshold: {q95_full}")
    for h in range(1, H + 1):
        tgt = issue + np.timedelta64(h, "D")
        y = Y[:, h - 1]
        base = ok_x & np.isfinite(y) & (issue >= first_issue)
        m_tr = base & (tgt <= tr_end)
        m_te = base & (tgt > va_end) & (tgt <= te_end)
        if run is not None:
            m_te &= np.isin(tgt, lstm_dates[h])
            common[h] = tgt[m_te]
        variants = {
            "Persistence": None,
            "MLR (+Q_FM)": ("mlr", True), "RF (+Q_FM)": ("rf", True),
            "MLR (no Q_FM)": ("mlr", False), "RF (no Q_FM)": ("rf", False),
        }
        for name, spec in variants.items():
            if spec is None:
                p = q[m_te]
            else:
                kind, with_q = spec
                X = np.column_stack([Xf, q]) if with_q else Xf
                names = list(feats) + (["Q_FM(t)"] if with_q else [])
                model = LinearRegression() if kind == "mlr" else RandomForestRegressor(
                    n_estimators=a.rf_trees, max_depth=a.rf_max_depth,
                    random_state=seed, n_jobs=-1)
                model.fit(X[m_tr], y[m_tr])
                p = model.predict(X[m_te])
                if h in INTERVAL_H:
                    if kind == "mlr":
                        resid_sd = np.std(y[m_tr] - model.predict(X[m_tr]), ddof=X.shape[1] + 1)
                        lo, hi = p - 1.6449 * resid_sd, p + 1.6449 * resid_sd
                        ivs = {c: (p - norm.ppf(0.5 + c / 2) * resid_sd,
                                   p + norm.ppf(0.5 + c / 2) * resid_sd) for c in LEVELS}
                        if h == 1:
                            c = ols_hac(X[m_tr], y[m_tr], names)
                            c.insert(0, "model", name)
                            coef_rows.append(c)
                    else:
                        qq = qrf_quantiles(model, X[m_tr], y[m_tr], X[m_te], qs=QS_ALL)
                        col = {round(qv, 3): k for k, qv in enumerate(QS_ALL)}
                        lo, hi = qq[:, col[0.05]], qq[:, col[0.95]]
                        ivs = {c: (qq[:, col[round(0.5 - c / 2, 3)]], qq[:, col[round(0.5 + c / 2, 3)]])
                               for c in LEVELS}
                    obs_te = y[m_te]
                    thr = q95_full
                    inside = (obs_te >= lo) & (obs_te <= hi)
                    cov_rows.append({"model": name, "h": h, "n_days": int(m_te.sum()),
                                     "interval": "MLR normal 5-95 %" if kind == "mlr"
                                     else "QRF 5-95 %",
                                     "coverage_5_95": float(inside.mean()),
                                     "coverage_5_95_q95days": float(inside[obs_te >= thr].mean()),
                                     "mean_width_m3s": float(np.mean(hi - lo))})
                    add_levels(name.replace("RF", "QRF") if kind == "rf" else name, h, obs_te, ivs, thr)
            met = compute_all_metrics(y[m_te], p, q95_full)
            rows.append({"model": name, "h": h, "n_days": int(m_te.sum()),
                         "target_first": str(tgt[m_te].min()),
                         "target_last": str(tgt[m_te].max()), **met})
            preds_out[(name, h)] = pd.DataFrame(
                {"target_date": tgt[m_te], "Q_obs": y[m_te], "Q_sim": p})
        log.info(f"h={h} done ({int(m_te.sum())} test days)")

    res = pd.DataFrame(rows)
    if coef_rows:
        pd.concat(coef_rows).to_csv(out / "mlr_coefficients_h1_HAC.csv", index=False)
    if run is not None:
        excluded = []
        for h in range(1, H + 1):
            d, o, pm = run.series("test", h)
            sel = np.isin(d, common[h])
            if int(sel.sum()) != len(common[h]):
                raise RuntimeError(f"h={h}: the reference test dates are not all LSTM test dates")
            excluded += [{"h": h, "target_date": str(t)} for t in d[~sel]]
            d, o, pm = d[sel], o[sel], pm[:, sel]
            met_m = pd.DataFrame([compute_all_metrics(o, pm[k], q95_full)
                                  for k in range(pm.shape[0])])
            row = {"model": "LSTM ensemble (no Q_FM)", "h": h, "n_days": len(o),
                   "target_first": str(d.min()), "target_last": str(d.max())}
            for k in ["NSE", "KGE_prime", "RMSE_m3s", "MAE_m3s", "PBIAS_pct",
                      "Peak_Flow_Error_pct", "NSE_high_flow_q95"]:
                v = met_m[k].astype(float).dropna()   # mean and sd as in Table 3
                row[k] = float(v.mean()) if len(v) else np.nan
                row[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            res = pd.concat([res, pd.DataFrame([row])], ignore_index=True)
            if h in INTERVAL_H:
                lo, hi = np.quantile(pm, 0.05, 0), np.quantile(pm, 0.95, 0)
                inside = (o >= lo) & (o <= hi)
                cov_rows.append({"model": "LSTM ensemble (member 5-95 %)", "h": h,
                                 "n_days": len(o), "interval": "member envelope",
                                 "coverage_5_95": float(inside.mean()),
                                 "coverage_5_95_q95days": float(inside[o >= q95_full].mean())
                                 if q95_full else np.nan,
                                 "mean_width_m3s": float(np.mean(hi - lo))})
                srt, m_ = np.sort(pm, axis=0), pm.shape[0]
                add_levels("LSTM ensemble (members)", h, o,
                           {(m_ + 1 - 2 * i) / (m_ + 1): (srt[i - 1], srt[m_ - i])
                            for i in range(1, m_ // 2 + 1)}, q95_full)
            log.info(f"LSTM h={h}: {len(o)} of {len(sel)} test days (those of the references)")
        pd.DataFrame(excluded, columns=["h", "target_date"]).to_csv(
            out / "test_days_excluded.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(out / "interval_coverage.csv", index=False)
    lvl = pd.DataFrame(lvl_rows)
    lvl.to_csv(out / "coverage_by_level.csv", index=False)
    if len(lvl):
        from src.evaluation.plot_coverage import plot_coverage_levels
        plot_coverage_levels(lvl, out.parent / "figures" / "figS12_coverage_levels", q95_full)
    if run is not None:
        # Check: same number of test days for every model and h
        chk = res.groupby("h").n_days.nunique()
        if (chk > 1).any():
            log.warning(f"Different test-day counts per h: {chk[chk > 1].to_dict()}")
    res.to_csv(out / "benchmark_metrics_all_h.csv", index=False)
    for (name, h), d in preds_out.items():
        if h in (1, 7):
            d.to_csv(out / "predictions" / f"{name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'with')}_h{h}.csv", index=False)

    rep = cfg["evaluation"].get("report_horizons", [1, 2, 4, 7, 15])
    t4 = res[res.h.isin(rep)].copy()

    def f(r, k, nd):
        v = f"{r[k]:.{nd}f}"
        if f"{k}_sd" in r and pd.notna(r.get(f"{k}_sd")):
            v += f" ± {r[f'{k}_sd']:.{nd}f}"
        return v
    tab = pd.DataFrame([{
        "Model": r.model, "h (d)": int(r.h), "n days": int(r.n_days),
        "NSE": f(r, "NSE", 3), "KGE'": f(r, "KGE_prime", 3),
        "RMSE (m3/s)": f(r, "RMSE_m3s", 1), "PBIAS (%)": f(r, "PBIAS_pct", 2),
        "NSE_q95": f(r, "NSE_high_flow_q95", 3)} for _, r in t4.iterrows()])
    tab = tab.sort_values(["h (d)", "Model"])
    tab.to_csv(out / "table4_benchmarks.csv", index=False)
    log.info("\n" + tab.to_string(index=False))
    json.dump({"config": a.config, "lstm_run": a.lstm_run,
               "rf_trees": a.rf_trees, "rf_max_depth": a.rf_max_depth,
               "seed": seed}, open(out / "benchmark_settings.json", "w"), indent=2)


if __name__ == "__main__":
    main()
