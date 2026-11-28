"""
Download the ERA5 files used by build_dataset.py (run by the author).

    pip install "cdsapi>=0.7"         # and configure ~/.cdsapirc (CDS account)
    python -m scripts.era5_cds_request --years 1958 2026

Dataset: "ERA5 hourly data on single levels from 1940 to present",
Copernicus Climate Change Service, doi:10.24381/cds.adbb2d47 (Hersbach et
al., 2023).
"""
from __future__ import annotations

import argparse
from pathlib import Path

VARIABLES = ["2m_temperature", "2m_dewpoint_temperature",
             "temperature_of_snow_layer", "snow_depth", "surface_pressure",
             "10m_u_component_of_wind", "10m_v_component_of_wind"]
TIMES = ["00:00", "06:00", "12:00", "18:00"]
AREA = [56.75, -113.25, 54.75, -111.25]


def request(year: int) -> dict:
    months = [f"{m:02d}" for m in (range(1, 6) if year == 2026 else range(1, 13))]
    return {"product_type": ["reanalysis"], "variable": VARIABLES,
            "year": [str(year)], "month": months,
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": TIMES,
            "area": AREA, "data_format": "netcdf", "download_format": "zip"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs=2, type=int, default=[1958, 2026])
    ap.add_argument("--out-dir", default="data/external/era5")
    a = ap.parse_args()
    import cdsapi
    c = cdsapi.Client()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for y in range(a.years[0], a.years[1] + 1):
        f = out / f"ERA5_Canada_{y}.zip"
        if f.exists():
            print(f"exists: {f}")
            continue
        c.retrieve("reanalysis-era5-single-levels", request(y), str(f))
        print(f"saved: {f}")


if __name__ == "__main__":
    main()
