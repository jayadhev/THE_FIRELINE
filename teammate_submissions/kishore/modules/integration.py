"""Adapters for connecting FIRELINE predictions and agents to a team simulator.

No Sudheer update_fire module is present in this workspace.  This module does
not assume a suppression schema.  Callers must supply ``suppression_adapter``
when their simulator does not accept the neutral agents payload documented in
agents.py.
"""

from __future__ import annotations

import inspect
from typing import Callable

import numpy as np


GRID_SHAPE = (64, 64)


def validate_grid(name, value):
    array = np.asarray(value)
    if array.shape != GRID_SHAPE:
        raise ValueError(f"{name} must have shape {GRID_SHAPE}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    return array


def apply_suppression_update(
        update_fire: Callable,
        fire_grid,
        terrain,
        weather,
        suppression,
        suppression_adapter=None):
    """Call the supplied update_fire without changing teammate signatures.

    ``suppression_adapter`` may translate the neutral agent payload to the
    confirmed team schema.  This function passes that translated representation
    only to a simulator that explicitly declares a ``suppression`` parameter,
    or to a four-or-more-parameter callable as its fourth positional argument.
    """
    fire = validate_grid("fire_grid", fire_grid)
    translated = suppression
    if suppression_adapter is not None:
        translated = suppression_adapter(suppression)

    signature = inspect.signature(update_fire)
    parameters = signature.parameters
    if "suppression" in parameters:
        result = update_fire(fire, terrain, weather, suppression=translated)
    elif len(parameters) >= 4:
        result = update_fire(fire, terrain, weather, translated)
    else:
        raise TypeError(
            "update_fire must accept suppression as keyword or fourth positional argument")

    if isinstance(result, tuple):
        result = result[0]
    validate_grid("updated fire_grid", result)
    states = np.unique(np.asarray(result))
    if not set(states).issubset({0, 1, 2}):
        raise ValueError("update_fire returned invalid fire states")
    return result


def coordinate_with_risk(fire_grid, risk_map, agents, resources,
                         coordinate_agents, optimize_resources=None):
    """Connect a risk map and fire grid to existing coordination/optimizer APIs."""
    fire = validate_grid("fire_grid", fire_grid)
    risk = validate_grid("risk_map", risk_map)
    if not ((risk >= 0) & (risk <= 1)).all():
        raise ValueError("risk_map probabilities must be in [0,1]")
    allocation = None
    if optimize_resources is not None:
        allocation = optimize_resources(fire, risk, agents)
    updated_agents, suppression = coordinate_agents(fire, risk, agents, resources)
    return updated_agents, suppression, allocation
