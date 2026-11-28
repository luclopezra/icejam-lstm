"""
Ice-jam water-level prediction driven by the LSTM ensemble.

    python -m scripts.run_icejam_prediction --run-dir outputs/<lstm run> \
        [--icejam-config config/icejam_config.yaml] \
        [--scenarios config/scenarios.yaml] [--output-dir <run>/icejam]

"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.run_io import load_run
from src.integration import plotting as IP
from src.integration.emulator_info import describe, feature_domain
from src.integration.gev import GEVParams, fit_gev_lmoments
from src.integration.scenario_builder import build_scenario, observation_for
from src.integration.stochastic_model import (
    load_pickle_model,
    run_scenarios,
    summary_dataframe,
)

log = logging.getLogger("icejam")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--icejam-config", default="config/icejam_config.yaml")
    ap.add_argument("--scenarios", default="config/scenarios.yaml")
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args()
    run = load_run(a.run_dir)
    out = Path(a.output_dir or run.run_dir / "icejam")
    for sub in ("tables", "figures", "per_scenario"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.FileHandler(out / "icejam_run.log", "w"),
                                  logging.StreamHandler()])
    cfg = yaml.safe_load(open(a.icejam_config))
    cases = yaml.safe_load(open(a.scenarios))["cases"]

    # ---- Emulator: gauge emulator (Option 1) if available, else the pickle
    emu = cfg["emulator"]
    gauge_file = Path(emu.get("gauge_emulator_file", ""))
    if gauge_file.is_file():
        model_path, loc = gauge_file, emu["gauge_location"]
    else:
        model_path, loc = Path(emu["model_file"]), emu["prediction_location"]
    model = load_pickle_model(model_path)
    info = describe(model, model_path)
    info["file"] = str(model_path)
    info["prediction_location"] = loc
    sec_file = Path(emu.get("sections_file", ""))
    if sec_file.is_file():
        from src.integration.sections import distance_km, named_sections, read_sections
        sec = read_sections(sec_file)
        info["sections_file"] = str(sec_file)
        info["named_sections"] = {k: {"section": v[0], "distance_km": v[1] / 1000}
                                  for k, v in named_sections(sec).items()}
        info["prediction_location_km"] = distance_km(sec, loc["x"])
        info["toe_base_km"] = [distance_km(sec, x) for x in cfg["toe"]["base"]]
        info["observation_location_km"] = distance_km(sec, cfg["observations"]["location_x"])
    dom = feature_domain(model)
    dom.to_csv(out / "tables" / "table_emulator_domain.csv", index=False)
    json.dump(info, open(out / "tables" / "table_emulator.json", "w"), indent=2)
    pd.DataFrame([{k: (v if not isinstance(v, (list, dict)) else json.dumps(v))
                   for k, v in info.items()}]).T.to_csv(
        out / "tables" / "table_emulator.csv", header=["value"])
    domain = {r.feature: (r.threshold_min, r.threshold_max) for r in dom.itertuples()}
    log.info(f"Emulator: {model_path} predicting at {loc['name']} (x = {loc['x']})")

    # ---- GEV ------------------------------------------------------------
    flows = np.asarray(cfg["event_flows"], float)
    if cfg["gev"]["method"] == "lmoments":
        gev = fit_gev_lmoments(flows)
    else:
        g = cfg["gev"]["legacy_R0"]
        gev = GEVParams(xi=g["xi"], loc=g["loc"], scale=g["scale"], method="legacy R0")
    pd.DataFrame([{"method": gev.method, "xi_Coles": gev.xi, "loc": gev.loc,
                   "scale": gev.scale, "n_flows": len(flows),
                   **{f"legacy_R0_{k}": v for k, v in cfg["gev"]["legacy_R0"].items()}}]
                 ).to_csv(out / "tables" / "table_gev_fit.csv", index=False)
    log.info(f"GEV ({gev.method}): xi={gev.xi:.4f}, loc={gev.loc:.2f}, scale={gev.scale:.2f}")

    # ---- Observations -------------------------------------------------
    ocfg = cfg["observations"]
    levels = None
    if Path(ocfg["levels_file"]).is_file():
        levels = pd.read_csv(ocfg["levels_file"], parse_dates=["date"]).set_index("date")
    else:
        log.warning(f"No observed levels ({ocfg['levels_file']}); scenarios run "
                    "without verification.")

    def q_obs(day):
        """Observed daily discharge at 07DA001 from the model table (via run)."""
        d = np.datetime64(day, "D")
        i = np.where(run.issue == d - np.timedelta64(1, "D"))[0]
        return float(run.obs[i[0], 0]) if len(i) and np.isfinite(run.obs[i[0], 0]) else None

    # ---- Build scenarios ----------------------------------------------
    offsets = cfg["window"]["offsets_days"]
    base_toe = cfg["toe"]["base"]
    scen = []
    for case, c in cases.items():
        for day in c["days"]:
            obs = observation_for(day, levels, ocfg, float(loc["x"]))
            issues = [str(np.datetime64(day, "D") - np.timedelta64(2, "D"))] + \
                c.get("extra_issues", [])
            for iss in issues:
                try:
                    scen.append(build_scenario(run, case, "base", day, iss, base_toe,
                                               offsets, obs=obs))
                except (KeyError, ValueError) as e:
                    log.warning(f"Skip {case} {day} issue {iss}: {e}")
            iss = issues[0]
            if np.datetime64(iss, "D") not in set(run.issue):
                continue
            sens = dict(cfg["toe"]["sensitivity"]) | dict(c.get("diagnostic_toe", {}))
            for lab, rng in sens.items():
                scen.append(build_scenario(run, case, lab, day, iss, rng, offsets, obs=obs))
            for lab, offs in cfg["window"]["sensitivity_offsets"].items():
                if list(offs) != list(offsets):
                    scen.append(build_scenario(run, case, f"window {lab}", day, iss,
                                               base_toe, offs, obs=obs))
            scen.append(build_scenario(run, case, "Q uniform in interval", day, iss,
                                       base_toe, offsets, q_mode="uniform", obs=obs))
            qo = q_obs(day)
            if qo is not None:
                scen.append(build_scenario(run, case, "observed Q (diagnostic)", day,
                                           iss, base_toe, offsets, q_mode="fixed",
                                           fixed_q=qo, obs=obs))
        if c.get("lead_series_day"):
            d = np.datetime64(c["lead_series_day"], "D")
            for k in range(13, 1, -1):
                iss = str(d - np.timedelta64(k, "D"))
                try:
                    scen.append(build_scenario(run, case, f"lead series d-{k}",
                                               str(d), iss, base_toe, offsets,
                                               obs=observation_for(str(d), levels, ocfg,
                                                                   float(loc["x"]))))
                except (KeyError, ValueError) as e:
                    log.warning(f"Skip lead series {iss}: {e}")
    if not scen:
        raise RuntimeError("No scenario could be built from this LSTM run.")

    results = run_scenarios(scen, model, cfg, gev, domain,
                            base_seed=cfg["monte_carlo"]["base_seed"],
                            n_samples=cfg["monte_carlo"]["n_samples"])
    pd.DataFrame(getattr(run_scenarios, "skipped", [])).to_csv(
        out / "tables" / "table_not_evaluated.csv", index=False)
    # Member forecasts behind every scenario (reviewer R4-21: mean vs median,
    # discharge per member), one row per issue date and lead time.
    from scripts.run_forecast import forecast_rows
    forecast_rows(run, sorted({r.inputs.issue_date for r in results})).to_csv(
        out / "tables" / "forecasts_by_issue.csv", index=False)
    summ = summary_dataframe(results)
    summ.insert(2, "prediction_location", loc["name"])
    summ.to_csv(out / "tables" / "icejam_summary_all.csv", index=False)
    for r in results:
        r.predictions.to_csv(out / "per_scenario" /
                             f"predictions_{r.inputs.case}_{r.inputs.date}_"
                             f"{slug(r.inputs.label)}_issue{r.inputs.issue_date}.csv",
                             index=False)

    base = summ[summ.label == "base"]
    base.to_csv(out / "tables" / "table_wl_base.csv", index=False)
    summ[~summ.label.isin(["base"]) & ~summ.label.str.startswith("lead series")].to_csv(
        out / "tables" / "table_sensitivity.csv", index=False)
    summ[summ.label.str.startswith("lead series") |
         ((summ.label == "base") & (summ.case == "event_2026"))].to_csv(
        out / "tables" / "table_lead_series.csv", index=False)
    scols = [c for c in summ.columns if c.startswith("S_")]
    base[["case", "date", "issue_date"] + scols].to_csv(
        out / "tables" / "table_variance_shares.csv", index=False)
    log.info("\n" + base[["case", "date", "issue_date", "wl_median", "wl_q10",
                          "wl_q90"]].to_string(index=False))

    # ---- Figures --------------------------------------------------------
    def find(case, date, label="base", issue=None):
        for r in results:
            i = r.inputs
            if i.case == case and i.date == date and i.label == label and \
                    (issue is None or i.issue_date == issue):
                return r
        return None

    fdir = out / "figures"
    plname = loc["name"]
    first_issue = lambda d: str(np.datetime64(d, "D") - np.timedelta64(2, "D"))
    ref, ev = cases.get("reference_2025", {}), cases.get("event_2026", {})
    ra = find("reference_2025", ref.get("figure_days", {}).get("params", ""),
              issue=first_issue(ref.get("figure_days", {}).get("params", "2000-01-03")))
    rb = find("event_2026", ev.get("figure_days", {}).get("params", ""),
              issue=first_issue(ev.get("figure_days", {}).get("params", "2000-01-03")))
    if ra is not None and rb is not None:
        IP.plot_parameter_distributions_two_days(
            ra, rb, fdir / "fig06_parameters_two_days",
            f"Reference case, {ra.inputs.date}", f"Ice-jam event, {rb.inputs.date}")
    mapping = {"reference_2025": {"2025-04-13": "fig07", "2025-04-12": "figS7"},
               "event_2026": {"2026-04-27": "fig08", "2026-04-26": "figS8",
                              "2026-04-28": "figS8b"},
               "consistency_2020": {"2020-04-27": "figS10", "2020-04-26": "figS10b"}}
    params_map = {("reference_2025", "2025-04-12"): "figS5",
                  ("event_2026", "2026-04-26"): "figS6"}
    for case, days in mapping.items():
        for day, tag in days.items():
            r = find(case, day, issue=first_issue(day))
            if r is None:
                continue
            IP.plot_scenario_results(
                r, flows, gev, plname, fdir / f"{tag}_result_{day}",
                title=f"{cases[case]['description']}\n{day} "
                      f"(forecast issued {r.inputs.issue_date})")
    for (case, day), tag in params_map.items():
        r = find(case, day, issue=first_issue(day))
        if r is not None:
            IP.plot_parameter_distributions(r, fdir / f"{tag}_parameters_{day}")
    fig9 = base[base.case.isin(["reference_2025", "event_2026"]) &
                (base.issue_date == base.date.map(first_issue))]
    if len(fig9):
        datum = ocfg["datum"] if levels is not None else "emulator datum"
        IP.plot_summary_across_dates(
            fig9, fdir / "fig09_summary_across_dates",
            f"Predicted peak level ({plname})" +
            (f"\nvs observed level ({ocfg['name']})" if levels is not None else ""),
            datum)
    log.info(f"Done: {out}")


if __name__ == "__main__":
    main()
