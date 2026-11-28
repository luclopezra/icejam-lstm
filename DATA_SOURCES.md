# External data (download manually)

All files go under `data/external/`. `scripts/build_dataset.py` reads them
using the paths in `config/data_sources.yaml`. It writes
`data/processed/DATA26_v3.csv` and a manifest with the SHA-256 of every
file. Record the download date of each file in your notes, because the
provisional data of Water Office change over time.

| # | Data | Official source | Version | Period | Format / resolution | Location and file name |
|---|---|---|---|---|---|---|
| 1 | HYDAT database: approved daily discharge, levels, symbols (B, E, A…), annual instantaneous peaks, datum conversions for 07DA001, 07BE001, 07CD001 | ECCC, National Water Data Archive: <https://collaboration.cmc.ec.gc.ca/cmc/hydrometrics/www/> (landing page: canada.ca, "National Water Data Archive: HYDAT") | The most recent release, file `Hydat_sqlite3_YYYYMMDD.zip`. The release date is stored in the database (table `VERSION`) and copied to the manifest | Whole record (1913– for 07BE001, 1957– for 07DA001) | SQLite (unzipped), daily | `data/external/hydat/Hydat.sqlite3` |
| 2 | Approved daily **discharge and water level** after the end of the HYDAT release (e.g. 2025, shown as "final" on Water Office) | Water Office, Historical Data: <https://wateroffice.ec.gc.ca/search/historical_e.html> → station → Data type "Daily", select **both** Discharge and Water level → CSV | As published on the download date | From the first day missing in HYDAT to the last approved day | CSV as downloaded (`ID,PARAM,Date,Value,SYM`; PARAM 1 = discharge, 2 = level), daily | `data/external/wsc_historical/07DA001_daily.csv` (discharge + level), `07BE001_daily.csv`, `07CD001_daily.csv` (discharge). For 07DA001 the 2025 daily levels are needed: see the note below |
| 3 | Provisional discharge, unit values | Water Office, Real-Time Data: <https://wateroffice.ec.gc.ca/report/real_time_e.html?stn=07DA001> (and `stn=07BE001`, `stn=07CD001`) → parameter Discharge → Download CSV | Provisional, as on the download date | Last approved day + 1 → **2026-05-10** (must include 2026-01-01 … 2026-05-05) | CSV as downloaded, unit values (5–15 min) | `data/external/wsc_realtime/07DA001_QR_*.csv`, `07BE001_QR_*.csv`, `07CD001_QR_*.csv` |
| 3b | Daily mean discharge of 07BE001 for the days without Water Office discharge | Supplied for rivers.alberta.ca (Government of Alberta) | not yet approved by WSC | The file covers 2026-03-09 → 2026-05-06 | `Date (MST);Value (m³/s)`, daily means| `data/external/rivers_alberta/07BE001-Faltante.csv` , read through `supplementary_daily` in `config/data_sources.yaml`; status label in the table: `provisional (daily mean supplied by rivers.alberta.ca staff; received 2026-11-06)`.  |
| 4 | Provisional water level of 07DA001, unit values |  parameter Water level | Provisional; | **as much of 2025-04-01 → 2026-05-10 as Water Office still offers** | CSV, unit values | `data/external/wsc_realtime/07DA001_HG_*.csv` ( 2026-01-01 → 2026-11-01 MST; complete for 20 Apr–3 May 2026, partial on 4–5 May) |
| 5 | ERA5 single levels: `2m_temperature`, `2m_dewpoint_temperature`, `temperature_of_snow_layer`, `snow_depth`, `surface_pressure`, `10m_u_component_of_wind`, `10m_v_component_of_wind` | Copernicus CDS, dataset "ERA5 hourly data on single levels from 1940 to present" (`reanalysis-era5-single-levels`), doi:10.24381/cds.adbb2d47 | Product type "reanalysis"  | **1958-01-01 → 2026-05-06 00 UTC** (the author's files: 1957-01-01 → 2026-10-30 12 UTC) | NetCDF4 inside one ZIP per year, **6-hourly (00, 06, 12, 18 UTC)**, 0.25°, area N 56.75 / W −113.25 / S 54.75 / E −111.25 (`scripts/check_era5_daily_stats.py`, monthly ZIPs in `data/external/era5_daily_stats/`) | `data/external/era5/ERA5_Canada_YYYY.zip`, one file per year (pattern `ERA5_Canada_[0-9][0-9][0-9][0-9].zip`, so that the monthly daily-statistics ZIPs `ERA5_Canada_YYYY-MM.zip` are never read as inputs); only the member `data_stream-oper_stepType-instant.nc` is read (the `…accum.nc` member, with total precipitation, is not used). Ready-made request: `python -m scripts.era5_cds_request --years 1958 2026` |



**Optional inputs** (used automatically if present; the analysis runs without them):

| # | Data | Source | Location |
|---|---|---|---|
| 6 | Stochastic RIVICE dataset of Kowshal et al. (2025): 14 inputs (`PS, ST, Vice, x, PC, FT, h, Vd, Ve, n8, K1, K2, Q, W`) + `WL_Gauge` + `WL_Confluence` | A. Kowshal or the other coauthors of Kowshal et al. (2025): A. Das, K.-E. Lindenschmidt | `data/external/kowshal_dataset/stochastic_dataset.csv`, then `python -m scripts.train_gauge_emulator --dataset …` |

## Project files

These are not downloads. The SHA-256 identifies the exact file. `DATA26.csv` is not distributed.

| File | Original location | Copy used by the code | SHA-256 | Use |
|---|---|---|---|---|
| `DATA26.csv` (legacy table of R0) | original submission (not distributed) | `data/raw/DATA26.csv` | `3b0b8554491eb011cde1e123b635fd51f4f2db349317274047400a17ea7f1353` | Interim verification only (`src/data/legacy.py`), comparison with the rebuilt table, `check_legacy_table` |
| `trained_model.pkl` (emulator of Kowshal et al., 2025) | authors of Kowshal et al. (2025), redistributed with their permission | `data/raw/trained_model.pkl` | `f0968d7d361c2e1cf3bc00b00e3630027d37499be0210f7f5a7af3700efed816` | Ice-jam chain |
| `toe.xlsx` (RIVICE cross-section table: distance from Cascade Rapids, section number, named sections) | authors of Kowshal et al. (2025), redistributed with their permission | `data/raw/toe.xlsx` | `3ad4d02aec6b9100750d3896abf7fd8db219e4a06434587367b24ad85608f48a` | Positions of the confluence (530, 26.5 km), the gauge (635, 31.75 km) and the toe range (27.5–40.0 km); checked by `verify_consistency` |

## Datum of the 07DA001 water levels

WSC publishes 07DA001 in an **assumed datum**. The only conversions that can
be verified are the ones on the station page:

* to **CGVD2013 (epoch 2010): add 235.776 m**. This conversion is derived from
  a 27 h 7 min GNSS PPP observation on 2016-10-25, with precision ± 0.022 m,
  and was published in 2016;
* to the approximate Geodetic Survey of Canada datum: add 235.821 m. WSC
  states that the derivation metadata are unavailable.

R1 uses CGVD2013 (+235.776 m). It is stored in `config/data_sources.yaml`
and applied by `build_dataset.py`. Water levels typed by hand in R0
(`config/scenarios.yaml` R0) are no longer used. The datum of the RIVICE
geometry behind the emulator is not documented in Kowshal et al. (2025), so
an ambiguity of up to ≈ 0.05 m between CGVD2013 and the GSC datum remains
and is stated in the manuscript.

07DA001 is about 5 km downstream of the confluence, where the emulator
predicts (co-authors' confirmation; Kowshal et al., 2025). Its
level is therefore used as a lower bound of the predicted confluence level
(`config/icejam_config.yaml → observations`).

