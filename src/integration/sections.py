"""
RIVICE cross-section table of the Athabasca River model at Fort McMurray.

    Cascade Rapids   section    0   distance      0 m
    Confluence       section  530   distance 26 500 m   (emulator prediction point)
    Gauge (07DA001)  section  635   distance 31 750 m
    Inglish Island   section 1032   distance 51 600 m

The toe range U[550, 800] therefore spans 27.5-40.0 km from Cascade Rapids, and the gauge lies 5.25 km
downstream of the confluence.

Reference
---------
Kowshal, A., Das, A., Lindenschmidt, K.-E. (2025). Environmental Modelling &
    Software 192, 106534. doi:10.1016/j.envsoft.2025.106534
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_sections(path: str | Path) -> pd.DataFrame:
    """Columns: distance_m, section, name (name may be empty)."""
    df = pd.read_excel(path, sheet_name=0)
    df = df.iloc[:, :3]
    df.columns = ["distance_m", "section", "name"]
    df = df.dropna(subset=["section"]).astype({"section": int})
    df["name"] = df["name"].where(df["name"].notna(), "")
    return df.reset_index(drop=True)


def named_sections(df: pd.DataFrame) -> dict:
    """{name: (section, distance_m)} for the named sections."""
    s = df[df["name"].astype(str).str.len() > 0]
    return {str(r.name).strip(): (int(r.section), float(r.distance_m)) for r in s.itertuples()}


def distance_km(df: pd.DataFrame, section: int) -> float:
    row = df.loc[df["section"] == int(section), "distance_m"]
    if row.empty:
        raise KeyError(f"Section {section} not in the cross-section table")
    return float(row.iloc[0]) / 1000.0
