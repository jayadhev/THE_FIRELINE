import os

import joblib
import numpy as np


PROJECT = r"C:\ooty hackss\forest"


def test_stage4_artifact_is_separate_and_target_specific():
    path = os.path.join(PROJECT, "phase10_stage4_target_specific.joblib")
    assert os.path.exists(path)
    artifact = joblib.load(path)
    assert set(artifact["selected"]) == {
        "burning_now", "affected_now", "new_affected_3", "new_affected_6"}
    assert set(artifact["models"]) == set(artifact["selected"])


def test_stage4_probability_and_metrics_shapes():
    path = os.path.join(PROJECT, "phase10_stage4_target_specific.joblib")
    artifact = joblib.load(path)
    for target, result in artifact["results"].items():
        assert set(result["checkpoints"]) == {54, 66}
        assert 0 <= result["threshold"] <= 1
        for cutoff in (54, 66):
            metrics = result["checkpoints"][cutoff]
            for field in ("precision", "recall", "f1", "f2",
                          "roc_auc", "pr_auc", "brier"):
                value = metrics[field]
                assert value is None or (np.isfinite(value) and value >= 0)
            cm = metrics["confusion_matrix"]
            assert len(cm) == 2 and sum(map(sum, cm)) == 4096
