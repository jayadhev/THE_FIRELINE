import copy
import os

import numpy as np

from modules.agents import initialize_agents
from modules.orchestration import (
    load_resource_agents, prepare_ai_cycle, run_fair_comparison,
)


def test_resources_csv_loads_actual_unit_constraints():
    path = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data\resources.csv"
    agents = load_resource_agents(path)
    assert len(agents) == 6
    assert all(0 <= r < 64 and 0 <= c < 64
               for r, c in (agent["position"] for agent in agents))


def test_prepare_ai_cycle_grid_and_resource_constraints():
    fire = np.zeros((64, 64), dtype=int)
    fire[10, 10] = 1
    risk = np.full((64, 64), 0.7)
    agents = initialize_agents(3)
    allocation, updated, suppression = prepare_ai_cycle(
        fire, risk, agents, {})
    assert suppression["type"] == "cell_allocations"
    assert all(0 <= r < 64 and 0 <= c < 64
               for r, c in suppression["cells"])
    assert len(suppression["cells"]) == len(set(suppression["cells"]))


def test_fair_comparison_rejects_mismatched_initial_conditions():
    baseline = {"initial_fire_grid": np.zeros((64,64), dtype=int),
                "terrain": np.zeros((64,64)),
                "weather": np.zeros((64,64)),
                "resources": 3,
                "duration": 720,
                "suppression": None}
    ai = copy.deepcopy(baseline)
    ai["terrain"] = np.ones((64,64))
    ai["suppression"] = {"type": "cell_allocations",
                         "cells": [], "allocations": []}
    try:
        run_fair_comparison(lambda s, x: {}, lambda s, x: {},
                            baseline, ai)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched initial conditions must fail")


def test_fair_comparison_deep_copies_and_seeds():
    scenario = {
        "initial_fire_grid": np.zeros((64,64), dtype=int),
        "terrain": np.zeros((64,64)),
        "weather": np.zeros((64,64)),
        "resources": 3,
        "duration": 720,
        "suppression": {"type": "cell_allocations",
                        "cells": [], "allocations": []},
    }
    calls = []
    def runner(scenario, suppression):
        calls.append((scenario["seed"], suppression))
        return {"active": 0}
    result = run_fair_comparison(
        runner, runner, scenario, copy.deepcopy(scenario), seeds=[1,2])
    assert len(result["baseline"]) == 2
    assert len(result["ai_assisted"]) == 2
    assert [seed for seed, _ in calls[:2]] == [1, 2]
