"""
Box-mean daily precipitation from CHIRPS v3.

    python -m scripts.extract_chirps_box --src-dir path/to/CHIRPS_v3_daily

References
----------
Funk, C., Peterson, P., Harrison, L., et al. (2026). The Climate Hazards Center
    Infrared Precipitation with Stations, Version 3. Scientific Data 13, 718.
    https://doi.org/10.1038/s41597-026-07096-4
Climate Hazards Center (2025). CHIRPS3 data repository.
    https://doi.org/10.15780/G2JQ0P
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

BOX = {"west": -113.25, "south": 54.75, "east": -111.25, "north": 56.75}
WINTER_MONTHS = [11, 12, 1, 2, 3, 4, 5]


def box_window(transform) -> Window:
    """Pixel window of the box (edges rounded to the nearest pixel edge)."""
    c0 = round((BOX["west"] - transform.c) / transform.a)
    c1 = round((BOX["east"] - transform.c) / transform.a)
    r0 = round((BOX["north"] - transform.f) / transform.e)
    r1 = round((BOX["south"] - transform.f) / transform.e)
    return Window(c0, r0, c1 - c0, r1 - r0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out", default="data/processed/chirps_v3_box_daily.csv")
    ap.add_argument("--start", default="1990-11-01")
    ap.add_argument("--end", default="2026-05-31")
    ap.add_argument("--all-months", action="store_true",
                    help="read every month (default: November to May only)")
    a = ap.parse_args()
    src = Path(a.src_dir)
    dates = pd.date_range(a.start, a.end, freq="D")
    if not a.all_months:
        dates = dates[dates.month.isin(WINTER_MONTHS)]

    rows, missing, invalid = [], [], []
    win = shape = transform0 = None
    for d in dates:
        f = src / f"chirps-v3.0.rnl.{d:%Y.%m.%d}.tif"
        if not f.exists():
            missing.append(str(d.date()))
            continue
        with rasterio.open(f) as r:
            if transform0 is None:
                transform0 = r.transform
                win = box_window(r.transform)
            elif r.transform != transform0:
                invalid.append(f"{d.date()}: different grid")
                continue
            arr = r.read(1, window=win).astype("float64")
        shape = shape or arr.shape
        if arr.shape != shape or (arr < 0).any():
            invalid.append(f"{d.date()}: no-data pixels in the box")
            continue
        rows.append((d.date(), float(arr.mean())))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["date", "P_chirps_mm"]).to_csv(out, index=False, float_format="%.4f")
    t = transform0
    manifest = {
        "product": "CHIRPS v3.0 daily rnl (chirps-v3.0.rnl.YYYY.MM.DD.tif)",
        "source_dir": str(src),
        "doi_dataset": "10.15780/G2JQ0P",
        "doi_paper": "10.1038/s41597-026-07096-4",
        "box": BOX,
        "window_pixels": {"col_off": win.col_off, "row_off": win.row_off,
                          "width": win.width, "height": win.height} if win else None,
        "pixel_centre_extent": None if t is None else {
            "west": t.c + (win.col_off + 0.5) * t.a, "east": t.c + (win.col_off + win.width - 0.5) * t.a,
            "north": t.f + (win.row_off + 0.5) * t.e, "south": t.f + (win.row_off + win.height - 0.5) * t.e},
        "aggregation": "unweighted mean of the pixels in the box (as the ERA5 grid points)",
        "period": [a.start, a.end],
        "months": "all" if a.all_months else WINTER_MONTHS,
        "days_requested": len(dates),
        "days_written": len(rows),
        "missing_files": missing,
        "invalid_days": invalid,
        "output": str(out),
        "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "rasterio": rasterio.__version__,
        "python": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out}: {len(rows)} days; missing {len(missing)}, invalid {len(invalid)}; "
          f"window {win}; mean {np.mean([r[1] for r in rows]):.3f} mm/day")


if __name__ == "__main__":
    main()
