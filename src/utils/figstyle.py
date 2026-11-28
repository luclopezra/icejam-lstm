"""
Publication figure style.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  

logger = logging.getLogger(__name__)
for _n in ("fontTools", "fontTools.subset", "matplotlib", "PIL"):
    logging.getLogger(_n).setLevel(logging.WARNING)

MM = 1 / 25.4
WIDTH_SINGLE = 90 * MM
WIDTH_ONEHALF = 140 * MM
WIDTH_DOUBLE = 190 * MM


C_OBS = "#0072B2"     # blue  - observations
C_SIM = "#D55E00"     # vermillion - simulations / ensemble
C_ALT = "#009E73"     # green
C_GREY = "#7F7F7F"
C_BAND = "#E69F00"    # orange

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.1,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,  
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,            
}


def apply() -> None:
    """Activate the publication style."""
    plt.rcParams.update(RC)


def save(fig, out_base: str | Path, formats=("pdf", "tiff", "png"),
         dpi_raster: int = 1000, dpi_preview: int = 300) -> list[str]:
    """
    Save ``fig`` as <out_base>.pdf (vector), .tiff (1000 dpi, LZW) and .png
    (300 dpi preview). Returns the written paths.
    """
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        p = out_base.with_suffix(f".{fmt}")
        kw = {}
        if fmt == "tiff":
            kw = {"dpi": dpi_raster,
                  "pil_kwargs": {"compression": "tiff_lzw"}}
        elif fmt == "png":
            kw = {"dpi": dpi_preview}
        fig.savefig(p, **kw)
        written.append(str(p))
    plt.close(fig)
    logger.info(f"Saved figure -> {out_base} ({', '.join(formats)})")
    return written
