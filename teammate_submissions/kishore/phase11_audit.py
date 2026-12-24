"""Read-only Phase 11 target and predictive-signal audit."""

import os
import json

import numpy as np
import pandas as pd


PROJECT = os.path.dirname(__file__)
DATA = os.path.join(PROJECT, "FIRELINE_dataset_bundle (3)", "data")
TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")


def audit():
    truth = pd.read_csv(os.path.join(DATA, "calibration_truth.csv"))
    truth_cal = truth[truth.scenario_id == "CAL01"].copy()
    catalog = pd.read_csv(os.path.join(DATA, "scenario_catalog.csv"))
    thermal = pd.read_csv(os.path.join(DATA, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA, "weather_packets.csv"))

    report = {
        "labelled_scenarios_with_truth": sorted(truth.scenario_id.unique()),
        "catalog_scenarios": catalog.scenario_id.tolist(),
        "blind_labels_not_read": True,
        "target_distributions": {},
        "target_overlap": {},
        "thermal_scenarios": sorted(thermal.scenario_id.unique()),
        "weather_scenarios": sorted(weather.scenario_id.unique()),
    }
    for cutoff in (18, 30, 42, 54, 66):
        frame = truth_cal[truth_cal.cutoff_step == cutoff]
        report["target_distributions"][cutoff] = {
            target: int(frame[target].sum()) for target in TARGETS
        }
    for a, b in (("burning_now", "affected_now"),
                 ("burning_now", "new_affected_3"),
                 ("burning_now", "new_affected_6"),
                 ("affected_now", "new_affected_3"),
                 ("affected_now", "new_affected_6")):
        report["target_overlap"][f"{a}/{b}"] = int(
            ((truth_cal[a] == 1) & (truth_cal[b] == 1)).sum())

    pct = thermal.thermal_unit.astype(str).str.lower().eq("pct")
    thermal_values = pd.to_numeric(thermal.thermal_value, errors="coerce")
    fraction = thermal.thermal_unit.astype(str).str.lower().eq("fraction")
    normalized = thermal_values.copy()
    normalized[pct] = thermal_values[pct] / 100
    normalized[(pct & ((thermal_values < 0) | (thermal_values > 100)))] = np.nan
    normalized[(fraction & ((thermal_values < 0) | (thermal_values > 1)))] = np.nan
    report["thermal_valid_normalized"] = int(normalized.notna().sum())
    report["thermal_normalized_out_of_range_or_invalid"] = int(normalized.isna().sum())
    report["independent_labelled_scenarios_available"] = len(
        report["labelled_scenarios_with_truth"]) > 1
    report["thermal_direction_by_checkpoint"] = {}
    # Permitted packet thermal means versus targets, to expose possible sign/reversal.
    th = thermal[thermal.scenario_id == "CAL01"].copy()
    th["v"] = pd.to_numeric(th.thermal_value, errors="coerce")
    pct = th.thermal_unit.astype(str).str.lower().eq("pct")
    th.loc[pct, "v"] = th.loc[pct, "v"] / 100
    th.loc[(th.v < 0) | (th.v > 1), "v"] = np.nan
    for cutoff in (18, 30, 42, 54, 66):
        permitted = th[
            (th.available_step <= cutoff) & (th.event_step <= cutoff)]
        mean = permitted.groupby("cell_id").v.mean()
        joined = truth_cal[truth_cal.cutoff_step == cutoff].merge(
            mean.rename("thermal"), on="cell_id", how="left")
        target_medians = {}
        for target in TARGETS:
            target_medians[target] = {
                str(label): (None if joined[joined[target] == label]["thermal"].dropna().empty
                             else float(joined[joined[target] == label]["thermal"].median()))
                for label in (0, 1)
            }
        report["thermal_direction_by_checkpoint"][cutoff] = target_medians
    with open(os.path.join(PROJECT, "phase11_target_audit.json"),
              "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(report)
    print("Independent labelled scenarios: none beyond CAL01 in calibration_truth.csv.")
    print("BLIND01/BLIND02 packet observations exist, but no truth labels are in "
          "calibration_truth.csv and this audit does not read/use blind labels.")
    return report


if __name__ == "__main__":
    audit()
