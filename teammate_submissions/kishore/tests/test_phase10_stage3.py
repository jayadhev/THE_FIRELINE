import os

import joblib
import pandas as pd


PROJECT = r"C:\ooty hackss\forest"
DATA = os.path.join(PROJECT, "FIRELINE_dataset_bundle (3)", "data")


def test_evaluation_audit_holdouts_are_complete_and_unique():
    truth = pd.read_csv(os.path.join(DATA, "calibration_truth.csv"))
    truth = truth[truth.scenario_id == "CAL01"]
    for cutoff in (54, 66):
        subset = truth[truth.cutoff_step == cutoff]
        assert len(subset) == 4096
        assert subset.cell_id.is_unique


def test_stage3_artifacts_exist_and_are_separate():
    baseline = os.path.join(PROJECT, "cal01_pipeline.joblib")
    stage2 = os.path.join(PROJECT, "phase10_experimental.joblib")
    assert os.path.exists(baseline)
    assert os.path.exists(stage2)
    for model in ("random_forest", "extra_trees", "hist_gradient_boosting"):
        path = os.path.join(PROJECT, f"phase10_stage3_{model}.joblib")
        assert os.path.exists(path)
        artifact = joblib.load(path)
        assert set(artifact["models"]) == {
            "burning_now", "affected_now", "new_affected_3", "new_affected_6"}
