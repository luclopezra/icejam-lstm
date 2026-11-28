Water Office > Real-Time Data > station > Download (unit values, 5-15 min, provisional):
https://wateroffice.ec.gc.ca/report/real_time_e.html?stn=07DA001  (also stn=07BE001, stn=07CD001)
config/data_sources.yaml reads them with glob patterns:
    07DA001_QR_*.csv   discharge, parameter 47 (must include 2026-01-01..2026-05-05)
    07BE001_QR_*.csv   discharge, parameter 47 (same period)
    07CD001_QR_*.csv   discharge, parameter 47 (same period)
    07DA001_HG_*.csv   water level, parameter 46 (must include 2026-04-20..2026-05-05;
                       published in ASSUMED datum, converted to CGVD2013 by +235.776 m in the code)

