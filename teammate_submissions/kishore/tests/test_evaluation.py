import numpy as np

from modules.evaluation import evaluate_scenarios, NOT_CONTAINED


def test_evaluation_independent_and_not_contained():
    baseline = {"final_fire_grid": np.ones((64, 64), dtype=int),
                "contained": False}
    optimized = {"final_fire_grid": np.zeros((64, 64), dtype=int),
                 "contained": True, "containment_time_min": 60}
    baseline_snapshot = baseline["final_fire_grid"].copy()
    result = evaluate_scenarios(baseline, optimized)
    assert np.array_equal(baseline["final_fire_grid"], baseline_snapshot)
    assert result["baseline"]["containment_time_min"] is NOT_CONTAINED
