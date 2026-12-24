import numpy as np
import pandas as pd

from modules.dataset_validation import (
    adapt_units, validate_grid_frame, validate_resources_frame,
    validate_temporal_packets,
)
from modules.scenario_evaluation import (
    checkpoint_metrics, validate_scenario_separation,
)
from modules.explainability import global_feature_importance


def test_dataset_adapters_and_grid_validation():
    frame = pd.DataFrame({
        "cell_id": [f"C{i:04d}" for i in range(4096)]
    })
    assert validate_grid_frame(frame)["rows"] == 4096
    packets = pd.DataFrame({
        "scenario_id": ["CAL01", "CAL01"],
        "available_step": [18, 30],
        "event_step": [18, 29],
    })
    validate_temporal_packets(packets, "CAL01", 30)
    try:
        validate_temporal_packets(packets, "CAL01", 18)
    except ValueError:
        pass
    else:
        raise AssertionError("future packet should fail")


def test_explicit_unit_adapter():
    frame = pd.DataFrame({"wind": [36.0, 72.0]})
    converted = adapt_units(frame, "wind", "km/h", "m/s")
    np.testing.assert_allclose(converted["wind"], [10.0, 20.0])
    try:
        adapt_units(frame, "wind", "unknown", "m/s")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown units must fail")


def test_resources_validation():
    resources = pd.DataFrame({
        "unit_id": ["U1"],
        "start_cell": ["C0000"],
        "speed_m_per_min": [90],
        "capacity_cells": [8],
        "cooldown_min": [30],
    })
    assert validate_resources_frame(resources)["units"] == 1


def test_scenario_separation_and_checkpoint_metrics():
    assert validate_scenario_separation(["A"], ["B"])
    try:
        validate_scenario_separation(["A"], ["A"])
    except ValueError:
        pass
    else:
        raise AssertionError("scenario overlap must fail")
    metrics = checkpoint_metrics(
        [0, 0, 1, 1], [0.1, 0.8, 0.7, 0.9], 0.5)
    assert set(metrics["confusion_matrix"][0]) <= {0, 1}


def test_explainability_is_not_causal():
    class PipelineLike:
        named_steps = {}
    result = global_feature_importance(PipelineLike(), ["a"])
    assert result is None
