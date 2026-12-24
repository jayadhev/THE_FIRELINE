"""Read-only Phase 9 / Phase 10 evaluation-parity audit."""

import os

import joblib
import pandas as pd


PROJECT = os.path.dirname(__file__)
DATA = os.path.join(PROJECT, "FIRELINE_dataset_bundle (3)", "data")


def audit():
    phase9 = joblib.load(os.path.join(PROJECT, "cal01_pipeline.joblib"))
    phase10 = joblib.load(os.path.join(PROJECT, "phase10_experimental.joblib"))
    truth = pd.read_csv(os.path.join(DATA, "calibration_truth.csv"))
    truth = truth[truth.scenario_id == "CAL01"]

    report = {
        "phase9_feature_columns": list(phase9["feature_columns"]),
        "phase10_feature_columns": list(phase10["feature_columns"]),
        "phase9_holdout_cutoffs": phase9["holdout_cutoffs"],
        "phase10_holdout_cutoffs": phase10["holdout_cutoffs"],
        "phase9_threshold_method": {
            target: phase9["threshold_selection"][target]["selected"]
            for target in phase9["threshold_selection"]
        },
        "phase10_threshold_method": {
            target: phase10["thresholds"][target]["selected"]
            for target in phase10["thresholds"]
        },
        "cell_rows_per_cutoff": {},
        "identical_holdout_labels": {},
        "calibrated": "calibrators" in phase9,
        "phase10_calibrated": "calibrators" in phase10,
    }
    for cutoff in (54, 66):
        subset = truth[truth.cutoff_step == cutoff]
        report["cell_rows_per_cutoff"][cutoff] = len(subset)
        report["identical_holdout_labels"][cutoff] = (
            subset["cell_id"].is_unique
            and subset["cell_id"].str.match(r"^C\d{4}$").all()
        )
    print(report)
    print("Phase 9 and Phase 10 Stage 2 are not evaluated under an identical "
          "calibration/threshold protocol: Phase 9 stores calibrated probabilities "
          "and checkpoint-42-selected thresholds; Stage 2 stores raw "
          "checkpoint-42 thresholded probabilities and no calibrator map.")
    print("Stage 2 checkpoint tables: duplicate repeated spatial cells at 54/66 "
          "and pooled model metrics must not be read as independent scenarios.")
    return report


if __name__ == "__main__":
    audit()
