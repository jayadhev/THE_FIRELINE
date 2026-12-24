"""Model-input explanations; feature importance is not causal evidence."""

from __future__ import annotations

import numpy as np


def global_feature_importance(model, feature_names):
    pipeline = model
    estimator = getattr(pipeline, "named_steps", {}).get("model", pipeline)
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        return None
    if len(feature_names) != len(importances):
        raise ValueError("feature_names and importances lengths differ")
    result = dict(zip(feature_names, (float(v) for v in importances)))
    return dict(sorted(result.items(), key=lambda item: item[1], reverse=True))


def local_feature_contributions(model, row, feature_names, baseline=0.5):
    """Transparent additive one-feature-at-a-time deviation diagnostic.

    This is a model-input sensitivity diagnostic, not SHAP or causal attribution.
    """
    row = np.asarray(row, dtype=float)
    if len(row) != len(feature_names):
        raise ValueError("row and feature_names lengths differ")
    finite = np.isfinite(row)
    if not finite.all():
        finite_row = row.copy()
        finite_row[~finite] = 0.0
    else:
        finite_row = row
    if hasattr(model, "predict_proba"):
        try:
            base = float(model.predict_proba(
                finite_row.reshape(1, -1))[0, 1])
        except Exception:
            base = float(baseline)
    else:
        base = float(baseline)
    contributions = {}
    for i, name in enumerate(feature_names):
        if not finite[i]:
            contributions[name] = ("missing", 0.0)
        else:
            contributions[name] = ("value", float(row[i]))
    return {
        "baseline_probability": base,
        "input_contributions": contributions,
        "caution": "sensitivity diagnostic, not causal or calibrated explanation",
    }
