import numpy as np
import pytest

from modules.integration import apply_suppression_update, coordinate_with_risk
from modules.agents import initialize_agents, coordinate_agents
from modules.optimizer import optimize_resources
from modules.evaluation import evaluate_scenarios


def test_suppression_adapter_reaches_update_fire():
    fire = np.zeros((64, 64), dtype=int)
    fire[10, 10] = 1

    def update_fire(grid, terrain, weather, suppression=None):
        result = grid.copy()
        for r, c in suppression.get("cells", []):
            result[r, c] = 0
        return result

    suppression = {"type": "cell_allocations", "cells": [(10, 10)]}
    updated = apply_suppression_update(
        update_fire, fire, {}, {}, suppression)
    assert updated[10, 10] == 0
    assert updated.shape == (64, 64)


def test_suppression_schema_adapter():
    def update_fire(grid, terrain, weather, suppression=None):
        return grid + suppression

    with pytest.raises(ValueError):
        apply_suppression_update(
            update_fire, np.zeros((64, 64), dtype=int),
            {}, {}, {"cells": [(1, 1)]},
            suppression_adapter=lambda payload: 3 * np.ones((64, 64), dtype=int))


def test_risk_agent_and_optimizer_connection():
    fire = np.zeros((64, 64), dtype=int)
    fire[10, 10] = 1
    risk = np.full((64, 64), 0.2)
    agents = initialize_agents(3)
    updated, suppression, allocation = coordinate_with_risk(
        fire, risk, agents, {}, coordinate_agents, optimize_resources)
    assert suppression["type"] == "cell_allocations"
    assert allocation["constraints"]


def test_evaluation_burned_states_and_fairness():
    baseline_grid = np.zeros((64, 64), dtype=int)
    baseline_grid[0, 0:2] = 2
    optimized_grid = np.zeros((64, 64), dtype=int)
    optimized_grid[0, 0] = 2
    baseline = {
        "initial_fire_grid": np.zeros((64, 64), dtype=int),
        "terrain": np.zeros((64, 64)),
        "weather": np.zeros((64, 64)),
        "resources": 3,
        "duration": 720,
        "final_fire_grid": baseline_grid,
        "contained": False,
    }
    optimized = {**baseline, "final_fire_grid": optimized_grid,
                 "contained": True, "containment_time_min": 300}
    report = evaluate_scenarios(baseline, optimized)
    assert report["fair_comparison"]
    assert report["baseline"]["total_burned_area_ha"] == 2
    assert report["optimized"]["total_burned_area_ha"] == 1
    assert report["suppression_effectiveness"]["burned_area_absolute_reduction_ha"] == 1
