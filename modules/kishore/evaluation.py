"""Independent baseline/optimized scenario evaluation."""

from __future__ import annotations

import copy

import numpy as np

NOT_CONTAINED = "NOT CONTAINED"


def _metric(scenario, *names, default=None):
    if not isinstance(scenario, dict):
        return default
    for name in names:
        if name in scenario:
            return scenario[name]
    metrics = scenario.get("metrics", {})
    if isinstance(metrics, dict):
        for name in names:
            if name in metrics:
                return metrics[name]
    return default


def _from_grid(grid):
    grid = np.asarray(grid)
    active = int(np.sum(grid == 1))
    burned = int(np.sum((grid == 1) | (grid == 2)))
    area_ha = burned * (100 * 100) / 10000
    return active, area_ha


def _normalise_result(scenario, result=None):
    if result is None:
        result = scenario
    active, area_ha = _from_grid(_metric(scenario, "final_fire_grid", "fire_grid",
                                         default=np.zeros((64, 64), dtype=int)))
    final_grid = _metric(scenario, "final_fire_grid", "fire_grid")
    if final_grid is not None:
        active, area_ha = _from_grid(final_grid)

    contained = _metric(scenario, "containment_time_min", "contained_time_min",
                        "containment_min", default=None)
    contained_bool = _metric(scenario, "contained", default=None)
    if contained is None and contained_bool is False:
        contained = NOT_CONTAINED
    if contained is None and contained_bool is True:
        contained = NOT_CONTAINED

    consumed = _metric(scenario, "resources_consumed", "resources_used", default=0)
    travel = _metric(scenario, "total_agent_travel_distance_m", "travel_distance_m",
                     "agent_travel_distance_m", default=0)
    result = {
        "total_burned_area_ha": _metric(scenario, "total_burned_area_ha",
                                         "burned_area_ha", default=area_ha),
        "containment_time_min": contained,
        "resources_consumed": consumed,
        "total_agent_travel_distance_m": travel,
        "remaining_active_fire_cells": _metric(scenario, "remaining_active_fire_cells",
                                               default=active),
    }
    effectiveness = _metric(scenario, "suppression_effectiveness",
                            "suppression_effectiveness_pct", default=None)
    if effectiveness is not None:
        result["suppression_effectiveness"] = effectiveness
    return result


def _scenario_fingerprint(value):
    array = np.asarray(value)
    if array.dtype != object:
        return (array.shape, array.dtype.str, array.tobytes())
    return repr(value)


def _identical_initial_conditions(baseline, optimized):
    fields = ("initial_fire_grid", "terrain", "weather",
              "resources", "resources_inventory", "duration",
              "simulation_duration", "duration_minutes")
    mismatches = []
    for field in fields:
        if field not in baseline or field not in optimized:
            continue
        try:
            if _scenario_fingerprint(baseline[field]) != _scenario_fingerprint(optimized[field]):
                mismatches.append(field)
        except Exception:
            if baseline[field] != optimized[field]:
                mismatches.append(field)
    return mismatches


def evaluate_scenarios(baseline, optimized):
    """Compare two scenarios using independent deep copies.

    ``baseline`` and ``optimized`` may contain a callable ``simulate`` and/or
    measured result fields.  A callable is invoked as ``simulate(copy)`` with
    a deep copy of the scenario; integrations should use a scenario dictionary
    rather than relying on a team simulation interface that is not present in
    this workspace.
    """
    baseline_copy = copy.deepcopy(baseline)
    optimized_copy = copy.deepcopy(optimized)

    for name, scenario in (("baseline", baseline_copy), ("optimized", optimized_copy)):
        simulate = scenario.get("simulate") if isinstance(scenario, dict) else None
        if callable(simulate):
            scenario_result = simulate(copy.deepcopy(scenario))
            if isinstance(scenario_result, dict):
                scenario.update(scenario_result)

    baseline_result = _normalise_result(baseline_copy)
    optimized_result = _normalise_result(optimized_copy)
    mismatches = _identical_initial_conditions(baseline_copy, optimized_copy)
    baseline_burned = baseline_result["total_burned_area_ha"]
    optimized_burned = optimized_result["total_burned_area_ha"]
    if baseline_burned > 0:
        reduction = (baseline_burned - optimized_burned) / baseline_burned
    else:
        reduction = 0.0 if optimized_burned == 0 else float("nan")
    return {
        "baseline": baseline_result,
        "optimized": optimized_result,
        "fair_comparison": not mismatches,
        "initial_condition_mismatches": mismatches,
        "suppression_effectiveness": {
            "burned_area_fraction_reduction": float(reduction),
            "burned_area_absolute_reduction_ha": float(
                baseline_burned - optimized_burned),
        },
    }

