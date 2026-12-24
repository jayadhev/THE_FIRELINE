"""Phase 10 Stage 3 target/model experiments; artifacts are separate."""

from __future__ import annotations

import os
import time
import psutil

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.experimental import enable_hist_gradient_boosting  # noqa
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from modules.ai_model import PHASE10_FEATURE_COLUMNS, extract_checkpoint_features


PROJECT = os.path.dirname(__file__)
DATA = os.path.join(PROJECT, "FIRELINE_dataset_bundle (3)", "data")
TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")


def sigmoid_calibrate(raw, labels):
    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(np.asarray(raw).reshape(-1, 1), np.asarray(labels))
    return calibrator


def calibrated_probability(calibrator, raw):
    return calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]


def f2_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        return 0.5
    precision = precision[:-1]
    recall = recall[:-1]
    f2 = np.divide(
        5 * precision * recall,
        4 * precision + recall,
        out=np.zeros_like(precision),
        where=(4 * precision + recall) > 0)
    return float(thresholds[int(np.argmax(f2))])


def build_frame(cutoff, terrain, thermal, weather, historical, truth):
    features = extract_checkpoint_features(
        "CAL01", cutoff, terrain, thermal, weather,
        historical_transitions=historical)
    labels = truth[truth.cutoff_step == cutoff][[
        "cell_id", "burning_now", "affected_now",
        "new_affected_3", "new_affected_6"]]
    return features.merge(labels, on="cell_id", how="inner")


def make_model(name, random_state=42):
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=random_state)
    elif name == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=random_state)
    elif name == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=150, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=random_state)
    else:
        raise ValueError(name)
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def positive_prob(model, frame):
    raw = model.predict_proba(frame[list(PHASE10_FEATURE_COLUMNS)])
    classes = list(model.named_steps["model"].classes_)
    return raw[:, classes.index(1)]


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


def run(model_names=("random_forest", "extra_trees", "hist_gradient_boosting")):
    terrain = pd.read_csv(os.path.join(DATA, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(DATA, "historical_transitions.csv"))
    truth = pd.read_csv(os.path.join(DATA, "calibration_truth.csv"))
    truth = truth[truth.scenario_id == "CAL01"]

    train = pd.concat([
        build_frame(18, terrain, thermal, weather, historical, truth),
        build_frame(30, terrain, thermal, weather, historical, truth),
    ], ignore_index=True)
    calibration = build_frame(42, terrain, thermal, weather, historical, truth)
    holdouts = {
        54: build_frame(54, terrain, thermal, weather, historical, truth),
        66: build_frame(66, terrain, thermal, weather, historical, truth),
    }

    results = {}
    timings = {}
    for model_name in model_names:
        started = time.perf_counter()
        results[model_name] = {}
        fitted_models = {}
        fitted_calibrators = {}
        fitted_thresholds = {}
        for target in TARGETS:
            model = make_model(model_name)
            y_train = train[target].astype(int)
            if model_name == "hist_gradient_boosting":
                weights = np.where(y_train == 1,
                                   1 / max(y_train.mean(), 1e-6),
                                   1 / max(1-y_train.mean(), 1e-6))
                model.fit(train[list(PHASE10_FEATURE_COLUMNS)], y_train,
                          model__sample_weight=weights)
            else:
                model.fit(train[list(PHASE10_FEATURE_COLUMNS)], y_train)

            raw_cal = positive_prob(model, calibration)
            y_cal = calibration[target].to_numpy(int)
            calibrator = sigmoid_calibrate(raw_cal, y_cal)
            cal_prob = calibrated_probability(calibrator, raw_cal)
            threshold = f2_threshold(y_cal, cal_prob)
            fitted_models[target] = model
            fitted_calibrators[target] = calibrator
            fitted_thresholds[target] = threshold
            results[model_name][target] = {
                "threshold": threshold,
                "checkpoints": {},
            }
            for cutoff, frame in holdouts.items():
                prob = calibrated_probability(
                    calibrator, positive_prob(model, frame))
                labels = frame[target].to_numpy(int)
                results[model_name][target]["checkpoints"][cutoff] = metrics(
                    labels, prob, threshold)
        timings[model_name] = time.perf_counter() - started
        artifact = os.path.join(PROJECT, f"phase10_stage3_{model_name}.joblib")
        joblib.dump({
            "model_name": model_name,
            "models": fitted_models,
            "calibrators": fitted_calibrators,
            "thresholds": fitted_thresholds,
            "results": results[model_name],
            "feature_columns": list(PHASE10_FEATURE_COLUMNS),
            "train_cutoffs": [18, 30],
            "calibration_cutoffs": [42],
            "holdout_cutoffs": [54, 66],
        }, artifact)
    return results, timings


if __name__ == "__main__":
    results, timings = run()
    print(timings)
    print(results)
