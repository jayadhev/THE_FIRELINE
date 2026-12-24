"""Scenario-separated and checkpoint-separated evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


def validate_scenario_separation(train_scenarios, test_scenarios):
    train = set(train_scenarios)
    test = set(test_scenarios)
    if train & test:
        raise ValueError("scenario leakage: train/test scenario overlap")
    return True


def checkpoint_metrics(labels, probabilities, threshold):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(labels, predicted, labels=[0, 1])
    precision = precision_score(labels, predicted, zero_division=0)
    recall = recall_score(labels, predicted, zero_division=0)
    f1 = f1_score(labels, predicted, zero_division=0)
    f2 = (5 * precision * recall / (4 * precision + recall)
          if 4 * precision + recall else 0)
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities))
        if np.unique(labels).size > 1 else None,
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "brier": float(brier_score_loss(labels, probabilities)),
        "confusion_matrix": cm.tolist(),
        "false_positive_count": int(cm[0, 1]),
        "false_negative_count": int(cm[1, 0]),
    }


def evaluate_by_scenario(frame, probability_column,
                         target_column, scenario_column="scenario_id",
                         threshold=0.5):
    report = {}
    for scenario, subset in frame.groupby(scenario_column):
        report[str(scenario)] = checkpoint_metrics(
            subset[target_column].to_numpy(int),
            subset[probability_column].to_numpy(float),
            threshold)
    return report
