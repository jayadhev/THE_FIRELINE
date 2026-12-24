
"""Integration orchestration for already-provided FIRELINE team callables.

No Sudheer/Jayadhev source is present in this workspace. This module makes
no assumptions about a missing scenario runner or simulation schema. It only
coordinates supplied callables and neutral repository payloads.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from modules.kishore.agents import coordinate_agents
from modules.kishore.integration import apply_suppression_update
from modules.kishore.optimizer import optimize_resources


GRID_SHAPE = (64, 64)
NEUTRAL_SUPPRESSION = "cell_allocations"


def validate_probability_grid(grid, name="probability"):
    array = np.asarray(grid, dtype=float)
    if array.shape != GRID_SHAPE:
        raise ValueError(f"{name} must have shape {GRID_SHAPE}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    if ((array < 0) | (array > 1)).any():
        raise ValueError(f"{name} values must be in [0,1]")
    return array


def load_resource_agents(resources_csv):
    table = pd.read_csv(resources_csv)
    required = {
        "unit_id", "start_cell", "speed_m_per_min",
        "capacity_cells", "cooldown_min"
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            f"resources.csv missing columns: {sorted(missing)}"
        )

    agents = []
    for _, row in table.iterrows():
        cell = str(row["start_cell"])
        number = int(cell[1:])
        agents.append({
            "id": str(row["unit_id"]),
            "position": divmod(number, 64),
            "status": "idle",
            "capacity": int(row["capacity_cells"]),
            "cooldown": int(row["cooldown_min"]),
            "target": None,
            "travel_distance_m": 0.0,
            "available_resources": int(row["capacity_cells"]),
            "cooldown_remaining": 0,
            "speed_m_per_min": int(row["speed_m_per_min"]),
        })
    return agents


def prepare_ai_cycle(
    fire_grid,
    risk_map,
    agents,
    resources,
    coordinate=coordinate_agents,
    optimize=optimize_resources,
):
    fire = np.asarray(fire_grid)
    risk = validate_probability_grid(risk_map, "risk_map")

    if fire.shape != GRID_SHAPE:
        raise ValueError("fire_grid must have shape (64,64)")
    if not set(np.unique(fire)).issubset({0, 1, 2}):
        raise ValueError("fire_grid contains invalid states")

    allocation = optimize(fire, risk, agents)
    updated_agents, suppression = coordinate(
        fire, risk, agents, resources
    )

    if suppression.get("type") != NEUTRAL_SUPPRESSION:
        raise ValueError(
            "coordinate_agents returned unexpected suppression type"
        )

    for cell in suppression["cells"]:
        r, c = cell
        if not (0 <= r < 64 and 0 <= c < 64):
            raise ValueError(
                "suppression contains out-of-grid coordinate"
            )

    return allocation, updated_agents, suppression


def apply_supplied_update(
    update_fire,
    fire_grid,
    terrain,
    weather,
    suppression,
    suppression_adapter=None,
):
    """Delegate to a supplied teammate update_fire contract."""
    return apply_suppression_update(
        update_fire,
        fire_grid,
        terrain,
        weather,
        suppression,
        suppression_adapter=suppression_adapter,
    )


def _fingerprint(value):
    array = np.asarray(value)
    if array.dtype != object:
        return (array.shape, array.dtype.str, array.tobytes())
    return repr(value)


def run_fair_comparison(
    baseline_runner,
    ai_runner,
    baseline_scenario,
    ai_scenario,
    seeds=None,
    baseline_suppression=None,
):
    """Run supplied baseline/AI runners with deep-copy identical scenarios.

    Each runner must accept (scenario, suppression). Baseline is run with
    None; AI is run with a caller-supplied neutral suppression payload.
    """
    for field in (
        "initial_fire_grid",
        "terrain",
        "weather",
        "resources",
        "duration",
        "simulation_duration",
        "duration_minutes",
    ):
        if field in baseline_scenario or field in ai_scenario:
            if field not in baseline_scenario or field not in ai_scenario:
                raise ValueError(
                    f"identical comparison missing {field}"
                )

            if _fingerprint(baseline_scenario[field]) != _fingerprint(
                ai_scenario[field]
            ):
                raise ValueError(
                    f"identical comparison mismatch: {field}"
                )

    seeds = [None] if seeds is None else list(seeds)
    baseline_results = []
    ai_results = []

    if not callable(baseline_runner) or not callable(ai_runner):
        raise TypeError(
            "baseline_runner and ai_runner must be callable"
        )

    for seed in seeds:
        baseline_copy = copy.deepcopy(baseline_scenario)
        ai_copy = copy.deepcopy(ai_scenario)

        if seed is not None:
            baseline_copy["seed"] = seed
            ai_copy["seed"] = seed

        baseline_results.append(
            baseline_runner(baseline_copy, baseline_suppression)
        )

    ai_suppression = ai_scenario.get("suppression")
    if ai_suppression is None:
        raise ValueError(
            "AI scenario must contain prepared neutral suppression"
        )

    for seed in seeds:
        ai_copy = copy.deepcopy(ai_scenario)

        if seed is not None:
            ai_copy["seed"] = seed

        ai_results.append(
            ai_runner(ai_copy, ai_suppression)
        )

    return {
        "baseline": baseline_results,
        "ai_assisted": ai_results,
        "seeds": seeds,
        "fair_initial_conditions": True,
    }
