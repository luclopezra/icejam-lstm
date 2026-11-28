"""
Coverage of central prediction intervals against their nominal level

"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import figstyle as fs  # noqa: E402

STYLE = {
    "MLR (+Q_FM)": dict(color=fs.C_OBS, ls="-", marker="o", label="MLR with Q_FM"),
    "MLR (no Q_FM)": dict(color=fs.C_OBS, ls="--", marker="o", mfc="white", label="MLR without Q_FM"),
    "QRF (+Q_FM)": dict(color=fs.C_ALT, ls="-", marker="s", label="QRF with Q_FM"),
    "QRF (no Q_FM)": dict(color=fs.C_ALT, ls="--", marker="s", mfc="white", label="QRF without Q_FM"),
    "LSTM ensemble (members)": dict(color=fs.C_SIM, ls="-", marker="D", label="LSTM members"),
}


def plot_coverage_levels(lvl: pd.DataFrame, out_base: Path, threshold: float | None) -> None:
    fs.apply()
    hs = sorted(lvl.h.unique())
    fig, axes = plt.subplots(len(hs), 2, figsize=(fs.WIDTH_ONEHALF, 0.42 * fs.WIDTH_ONEHALF * len(hs)),
                             sharex=True, sharey=True, squeeze=False)
    cols = [("coverage_all", "All test days"),
            ("coverage_q95days", f"Days with Q ≥ {threshold:,.0f} m³ s⁻¹" if threshold else "High flows")]
    for i, h in enumerate(hs):
        for j, (col, title) in enumerate(cols):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=fs.C_GREY, lw=0.8, zorder=0)
            for model, st in STYLE.items():
                d = lvl[(lvl.model == model) & (lvl.h == h)].sort_values("nominal")
                if len(d):
                    ax.plot(d.nominal, d[col], ms=3.5, lw=1.0, **st)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"h = {h} d – {title}")
            if i == len(hs) - 1:
                ax.set_xlabel("Nominal coverage")
            if j == 0:
                ax.set_ylabel("Observed coverage")
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, out_base)
    plt.close(fig)
