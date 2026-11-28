"""
Run the whole pipeline in dependency order.

    python -m scripts.run_all --run-name R1_final              # everything
    python -m scripts.run_all --run-name R1_final --from lstm_outputs
    python -m scripts.run_all --config config/config_interim.yaml \
        --run-name interim_verification_lstm --skip data lag regime

Steps (each depends only on the outputs of earlier steps):
  data          scripts.build_dataset          -> data/processed/DATA26_v3.csv
  train         scripts.run_ensemble_training  -> outputs/<run>/ (weights, predictions)
  lstm_outputs  scripts.make_lstm_outputs      -> Table 2, Table 3, Figs 3, 4, S1-S4, S9
  fi            scripts.run_feature_importance -> Fig. 5
  benchmarks    scripts.run_benchmarks         -> Table 4
  icejam        scripts.run_icejam_prediction  -> Figs 6-9, S5-S8, S10, WL tables
  lag           scripts.run_lag_analysis       -> travel-time table (C8)
  regime        scripts.make_regime_table      -> Table S1 (R4-06)
  numbers       scripts.make_manuscript_numbers-> outputs/<run>/manuscript_numbers.md
  verify        scripts.verify_consistency     -> PASS/FAIL checks of the whole chain
"""
from __future__ import annotations

import argparse
import subprocess
import sys

STEPS = ["data", "train", "lstm_outputs", "fi", "benchmarks", "icejam", "lag",
         "regime", "numbers", "verify"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--from", dest="start", default="data", choices=STEPS)
    ap.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    run_dir = f"{cfg['paths']['output_dir']}/{a.run_name}"
    py = [sys.executable, "-m"]
    cmds = {
        "data": py + ["scripts.build_dataset", "--sources", "config/data_sources.yaml",
                      "--out", cfg["paths"]["input_csv"]],
        "train": py + ["scripts.run_ensemble_training", "--config", a.config,
                       "--run-name", a.run_name],
        "lstm_outputs": py + ["scripts.make_lstm_outputs", "--run-dir", run_dir],
        "fi": py + ["scripts.run_feature_importance", "--run-dir", run_dir],
        "benchmarks": py + ["scripts.run_benchmarks", "--config", a.config,
                            "--lstm-run", run_dir, "--output-dir", f"{run_dir}/benchmarks"],
        "icejam": py + ["scripts.run_icejam_prediction", "--run-dir", run_dir],
        "lag": py + ["scripts.run_lag_analysis", "--output-dir", f"{run_dir}/lag_analysis"],
        "regime": py + ["scripts.make_regime_table", "--input", cfg["paths"]["input_csv"],
                        "--out", f"{run_dir}/regime/tableS1_regime.csv",
                        # CHIRPS v3 box mean (scripts/extract_chirps_box.py; CHANGELOG row 39)
                        "--precip-csv", "data/processed/chirps_v3_box_daily.csv",
                        # 07DA001 daily levels (CHANGELOG row 41)
                        "--levels-csv", "data/processed/levels_07DA001_daily.csv"],
        "numbers": py + ["scripts.make_manuscript_numbers", "--run-dir", run_dir],
        "verify": py + ["scripts.verify_consistency", "--run-dir", run_dir],
    }
    for step in STEPS[STEPS.index(a.start):]:
        if step in a.skip:
            print(f"== skip {step}")
            continue
        print(f"== {step}: {' '.join(cmds[step][2:])}", flush=True)
        r = subprocess.run(cmds[step])
        if r.returncode != 0:
            sys.exit(f"Step '{step}' failed (exit {r.returncode}).")


if __name__ == "__main__":
    main()
