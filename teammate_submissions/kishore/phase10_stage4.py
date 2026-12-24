"""Phase 10 Stage 4: target-specific Stage 3 candidate selection."""

import os
import time
import psutil

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)

from modules.ai_model import PHASE10_FEATURE_COLUMNS, extract_checkpoint_features


PROJECT = os.path.dirname(__file__)
DATA = os.path.join(PROJECT, "FIRELINE_dataset_bundle (3)", "data")
TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
CANDIDATES = ("random_forest", "extra_trees", "hist_gradient_boosting")


def positive_prob(model, frame):
    raw = model.predict_proba(frame[list(PHASE10_FEATURE_COLUMNS)])
    classes = list(model.named_steps["model"].classes_)
    return raw[:, classes.index(1)]


def sigmoid_prob(calibrator, raw):
    return calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]


def f2_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        return 0.5
    precision, recall = precision[:-1], recall[:-1]
    f2 = np.divide(
        5 * precision * recall, 4 * precision + recall,
        out=np.zeros_like(precision),
        where=(4 * precision + recall) > 0)
    return float(thresholds[int(np.argmax(f2))])


def metrics(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(labels, predicted, labels=[0, 1])
    precision = precision_score(labels, predicted, zero_division=0)
    recall = recall_score(labels, predicted, zero_division=0)
    f1 = f1_score(labels, predicted, zero_division=0)
    f2 = (5 * precision * recall / (4 * precision + recall)
          if 4 * precision + recall else 0)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "roc_auc": float(roc_auc_score(labels, probabilities))
        if np.unique(labels).size > 1 else None,
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "confusion_matrix": cm.tolist(),
        "false_positive_count": int(cm[0, 1]),
        "false_negative_count": int(cm[1, 0]),
    }


def frame_with_truth(cutoff, terrain, thermal, weather, historical, truth):
    features = extract_checkpoint_features(
        "CAL01", cutoff, terrain, thermal, weather,
        historical_transitions=historical)
    labels = truth[truth.cutoff_step == cutoff][[
        "cell_id", "burning_now", "affected_now",
        "new_affected_3", "new_affected_6"]]
    frame = features.merge(labels, on="cell_id", how="inner", validate="one_to_one")
    assert len(frame) == 4096
    assert frame.cell_id.is_unique
    assert {"scenario_id", "cutoff_step", "cell_id"} <= set(frame.columns)
    return frame


def run():
    terrain = pd.read_csv(os.path.join(DATA, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(DATA, "historical_transitions.csv"))
    truth = pd.read_csv(os.path.join(DATA, "calibration_truth.csv"))
    truth = truth[truth.scenario_id == "CAL01"]

    feature_started = time.perf_counter()
    calibration = frame_with_truth(
        42, terrain, thermal, weather, historical, truth)
    holdouts = {
        54: frame_with_truth(
            54, terrain, thermal, weather, historical, truth),
        66: frame_with_truth(
            66, terrain, thermal, weather, historical, truth),
    }
    feature_time = time.perf_counter() - feature_started

    artifacts = {
        name: joblib.load(os.path.join(PROJECT,
                                       f"phase10_stage3_{name}.joblib"))
        for name in CANDIDATES
    }
    selected = {}
    candidate_calibration = {}
    for target in TARGETS:
        y_cal = calibration[target].to_numpy(int)
        candidate_scores = {}
        for name, artifact in artifacts.items():
            model = artifact["models"][target]
            calibrator = artifact["calibrators"][target]
            probability = sigmoid_prob(
                calibrator, positive_prob(model, calibration))
            candidate_scores[name] = {
                "brier": float(brier_score_loss(y_cal, probability)),
                "pr_auc": float(average_precision_score(y_cal, probability)),
                "threshold": f2_threshold(y_cal, probability),
            }
        # Selection is checkpoint-42-only.  Balanced PR-AUC and Brier,
        # with Brier as the tie-breaker, avoids 54/66 selection.
        ranking = sorted(
            candidate_scores,
            key=lambda name: (
                candidate_scores[name]["brier"]
                - 0.1 * candidate_scores[name]["pr_auc"]))
        selected[target] = ranking[0]
        candidate_calibration[target] = candidate_scores

    chosen_models = {}
    chosen_calibrators = {}
    chosen_thresholds = {}
    results = {}
    for target, name in selected.items():
        artifact = artifacts[name]
        model = artifact["models"][target]
        calibrator = artifact["calibrators"][target]
        y_cal = calibration[target].to_numpy(int)
        raw_cal = positive_prob(model, calibration)
        probability_cal = sigmoid_prob(calibrator, raw_cal)
        threshold = f2_threshold(y_cal, probability_cal)
        chosen_models[target] = model
        chosen_calibrators[target] = calibrator
        chosen_thresholds[target] = threshold
        results[target] = {"model": name, "threshold": threshold,
                           "candidate_calibration": candidate_calibration[target],
                           "checkpoints": {}}
        for cutoff, frame in holdouts.items():
            y = frame[target].to_numpy(int)
            probability = sigmoid_prob(
                calibrator, positive_prob(model, frame))
            results[target]["checkpoints"][cutoff] = metrics(
                y, probability, threshold)

    artifact = os.path.join(PROJECT, "phase10_stage4_target_specific.joblib")
    joblib.dump({
        "selected": selected,
        "models": chosen_models,
        "calibrators": chosen_calibrators,
        "thresholds": chosen_thresholds,
        "results": results,
        "feature_columns": list(PHASE10_FEATURE_COLUMNS),
        "train_cutoffs": [18, 30],
        "calibration_cutoffs": [42],
        "holdout_cutoffs": [54, 66],
    }, artifact)

    print("feature_generation_seconds", feature_time)
    print("peak_rss_mb", psutil.Process().memory_info().rss / 1048576)
    print("artifact_bytes", os.path.getsize(artifact))
    print("selected", selected)
    print("results", results)


if __name__ == "__main__":
    run()
