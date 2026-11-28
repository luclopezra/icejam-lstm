| Quantity | R0 (submitted) | R1 (this run) | Source |
|---|---|---|---|
| q95_threshold | 95th percentile of the test split (value not given) | 1700 m3/s (95th percentile of the full record; same for every period, lead time and model) | predictions_all_issues.npz (run_io.full_record_q95) |
| n_members_retained | 9 of 10 | 7 of 10 (NSE_valid >= 0.0 at every h) | metrics/retained_members.json |
| NSE_train_h1 | 0.971 ± 0.002 | 0.972 ± 0.002 | metrics/metrics_aggregated.csv |
| NSE_valid_h1 | 0.975 ± 0.001 | 0.974 ± 0.002 | metrics/metrics_aggregated.csv |
| NSE_test_h1 | 0.974 ± 0.004 | 0.981 ± 0.002 | metrics/metrics_aggregated.csv |
| KGE_test_h1 | 0.967 ± 0.018 | 0.968 ± 0.008 | idem (KGE') |
| RMSE_test_h1 | 91.6 ± 6.4 | 79.9 ± 4.0 | idem |
| PBIAS_test_h1 | −0.9 ± 2.3 | -2.1 ± 0.5 | idem |
| NSEq95_test_h1 | 0.839 ± 0.026 | 0.873 ± 0.022 | idem |
| PeakErr_test_h1 | −1.9 ± 2.5 | -2.0 ± 2.7 | idem |
| NSE_test_h2 |  | 0.970 ± 0.004 | metrics/metrics_aggregated.csv |
| KGE_test_h2 |  | 0.957 ± 0.011 | idem (KGE') |
| RMSE_test_h2 |  | 98.8 ± 7.4 | idem |
| PBIAS_test_h2 |  | -1.8 ± 0.7 | idem |
| NSEq95_test_h2 |  | 0.728 ± 0.052 | idem |
| PeakErr_test_h2 |  | -4.9 ± 2.7 | idem |
| NSE_test_h4 |  | 0.907 ± 0.007 | metrics/metrics_aggregated.csv |
| KGE_test_h4 |  | 0.917 ± 0.012 | idem (KGE') |
| RMSE_test_h4 |  | 174.7 ± 6.3 | idem |
| PBIAS_test_h4 |  | 0.1 ± 1.3 | idem |
| NSEq95_test_h4 |  | -0.106 ± 0.088 | idem |
| PeakErr_test_h4 |  | -21.0 ± 3.4 | idem |
| NSE_test_h7 |  | 0.825 ± 0.008 | metrics/metrics_aggregated.csv |
| KGE_test_h7 |  | 0.856 ± 0.018 | idem (KGE') |
| RMSE_test_h7 |  | 239.9 ± 5.2 | idem |
| PBIAS_test_h7 |  | 3.1 ± 1.4 | idem |
| NSEq95_test_h7 |  | -1.122 ± 0.115 | idem |
| PeakErr_test_h7 |  | -41.1 ± 4.0 | idem |
| NSE_test_h15 |  | 0.731 ± 0.010 | metrics/metrics_aggregated.csv |
| KGE_test_h15 |  | 0.796 ± 0.008 | idem (KGE') |
| RMSE_test_h15 |  | 297.3 ± 5.5 | idem |
| PBIAS_test_h15 |  | 9.0 ± 1.5 | idem |
| NSEq95_test_h15 |  | -2.080 ± 0.135 | idem |
| PeakErr_test_h15 |  | -58.3 ± 1.8 | idem |
| train_days | 18,627 | 17647 samples (targets 1959-01-01–2008-12-31) | tables/table2_partitions.csv |
| test_days | 2,666 | 2658 target days (2019-01-01–2026-04-19) | idem |
| coverage_test_h1 | 'encloses the observed series' | 32 % of test days | tables/envelope_coverage.csv |
| max_test | ≈ 4,600 m3/s, 'late April 2020' | 4610 m3/s on 2023-06-25 | predictions_all_issues.npz |
| FI_Athabasca | (120.2 ± 0.2) × 10^-4, 'two orders of magnitude' | (113.8 ± 3.8) × 10^-4 (sd across members) | metrics/feature_importance.csv |
| FI_Clearwater | (13.3 ± 0.5) × 10^-4 | (14.7 ± 1.8) × 10^-4 (sd across members) | metrics/feature_importance.csv |
| FI_ranking_h1 |  | Qobs_athabasca, Qobs_clearwater, t2m, d2m, tsn, sp, sd, v10, u10 | idem |
| LSTM_table4_test_h1 |  | NSE 0.980, RMSE 79.9 (n = 2657) | benchmarks/benchmark_metrics_all_h.csv |
| RF_test_h1 | NSE 0.992, RMSE 50.8 | NSE 0.992, RMSE 49.7 (n = 2657) | benchmarks/benchmark_metrics_all_h.csv |
| Persistence_test_h1 | NSE 0.978, RMSE 85.6 | NSE 0.978, RMSE 84.5 (n = 2657) | benchmarks/benchmark_metrics_all_h.csv |
| MLR_test_h1 | NSE 0.982, RMSE 77.8 | NSE 0.991, RMSE 53.3 (n = 2657) | benchmarks/benchmark_metrics_all_h.csv |
| RF_noQ_test_h1 |  | NSE 0.969, RMSE 101.2 (n = 2657) | benchmarks/benchmark_metrics_all_h.csv |
| MLR_noQ_test_h1 |  | NSE 0.973, RMSE 93.5 (n = 2657) | benchmarks/benchmark_metrics_all_h.csv |
| GEV | xi 0.2741, loc 582.26, scale 276.20 (method not stated) | xi 0.2835, loc 581.42, scale 275.60 (L-moments) | icejam/tables/table_gev_fit.csv |
| toe_range | 550–650 'm chainage' | 550–800, RIVICE cross-section index (50 m) | config/icejam_config.yaml |
| WL_reference_2025_2025-04-12_issue2025-04-10 |  | median 242.13, P10–P90 [242.04, 242.94]; obs daily mean (only a daily mean available) 238.17 (lower bound), P(WL ≥ obs) 1.00 | icejam/tables/table_wl_base.csv |
| Q_reference_2025_2025-04-12_issue2025-04-10 |  | LSTM interval [237.8, 354.2] m3/s; sampled [250.6, 354.2] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_reference_2025_2025-04-13_issue2025-04-11 |  | median 242.14, P10–P90 [242.05, 243.05]; obs daily mean (only a daily mean available) 238.29 (lower bound), P(WL ≥ obs) 1.00 | icejam/tables/table_wl_base.csv |
| Q_reference_2025_2025-04-13_issue2025-04-11 |  | LSTM interval [286.3, 382.1] m3/s; sampled [286.3, 382.1] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_event_2026_2026-04-26_issue2026-04-24 |  | median 243.67, P10–P90 [243.06, 244.38]; obs max 238.93 (lower bound), P(WL ≥ obs) 1.00 | icejam/tables/table_wl_base.csv |
| Q_event_2026_2026-04-26_issue2026-04-24 |  | LSTM interval [681.6, 988.2] m3/s; sampled [681.6, 988.2] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_event_2026_2026-04-26_issue2026-04-20 |  | median 242.93, P10–P90 [242.45, 243.99]; obs max 238.93 (lower bound), P(WL ≥ obs) 1.00 | icejam/tables/table_wl_base.csv |
| Q_event_2026_2026-04-26_issue2026-04-20 |  | LSTM interval [492.9, 701.7] m3/s; sampled [492.9, 701.7] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_event_2026_2026-04-27_issue2026-04-25 |  | median 243.66, P10–P90 [243.11, 244.39]; obs max 243.23 (lower bound), P(WL ≥ obs) 0.83 | icejam/tables/table_wl_base.csv |
| Q_event_2026_2026-04-27_issue2026-04-25 |  | LSTM interval [698.8, 984.0] m3/s; sampled [698.8, 984.0] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_event_2026_2026-04-27_issue2026-04-20 |  | median 242.90, P10–P90 [242.44, 243.96]; obs max 243.23 (lower bound), P(WL ≥ obs) 0.30 | icejam/tables/table_wl_base.csv |
| Q_event_2026_2026-04-27_issue2026-04-20 |  | LSTM interval [492.9, 701.7] m3/s; sampled [492.9, 701.7] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_event_2026_2026-04-28_issue2026-04-26 |  | median 243.75, P10–P90 [243.19, 244.38]; obs max 243.03 (lower bound), P(WL ≥ obs) 0.97 | icejam/tables/table_wl_base.csv |
| Q_event_2026_2026-04-28_issue2026-04-26 |  | LSTM interval [723.6, 973.3] m3/s; sampled [723.6, 973.3] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_event_2026_2026-04-28_issue2026-04-20 |  | median 242.94, P10–P90 [242.46, 244.07]; obs max 243.03 (lower bound), P(WL ≥ obs) 0.43 | icejam/tables/table_wl_base.csv |
| Q_event_2026_2026-04-28_issue2026-04-20 |  | LSTM interval [499.4, 704.4] m3/s; sampled [499.4, 704.4] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_consistency_2020_2020-04-26_issue2020-04-24 |  | median 244.35, P10–P90 [243.42, 245.16]; obs daily mean (only a daily mean available) 241.86 (lower bound), P(WL ≥ obs) 1.00 | icejam/tables/table_wl_base.csv |
| Q_consistency_2020_2020-04-26_issue2020-04-24 |  | LSTM interval [877.1, 1364.5] m3/s; sampled [877.1, 1364.5] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| WL_consistency_2020_2020-04-27_issue2020-04-25 |  | median 245.21, P10–P90 [243.96, 246.53] | icejam/tables/table_wl_base.csv |
| Q_consistency_2020_2020-04-27_issue2020-04-25 |  | LSTM interval [1110.6, 1844.2] m3/s; sampled [1110.6, 1844.2] m3/s (emulator domain 250.6–2926.0) | icejam/tables/table_wl_base.csv |
| lag | 4–5 days (no source) | median 4.0 d (IQR 1.75–9.0; range -56.0–20.0; n = 68 years) | lag_analysis/lag_summary.json |
