"""Fireline agent state and suppression assignment."""

from __future__ import annotations

import copy
import math
from typing import Iterable

import numpy as np
import pandas as pd


def _cell_to_rc(cell):
    if isinstance(cell, (tuple, list, np.ndarray)) and len(cell) >= 2:
        return int(cell[0]), int(cell[1])
    if isinstance(cell, str) and cell.startswith("C"):
        n = int(cell[1:])
        return divmod(n, 64)
    raise ValueError("cell must be (row, col) or C####")


def initialize_agents(number_of_agents=3):
    """Create agents.  Defaults align with resources.csv when 3 units are used."""
    number_of_agents = int(number_of_agents)
    defaults = (
        ("U1", (0, 0), 8, 30),
        ("U2", (63, 63), 10, 40),
        ("U3", (63, 0), 12, 45),
    )
    agents = []
    for i in range(number_of_agents):
        unit_id, pos, capacity, cooldown = (defaults[i] if i < len(defaults)
                                            else (f"U{i+1}", (i % 64, i // 64), 8, 30))
        agents.append({
            "id": unit_id,
            "position": pos,
            "status": "idle",
            "capacity": int(capacity),
            "cooldown": int(cooldown),
            "target": None,
            "travel_distance_m": 0.0,
            "available_resources": int(capacity),
            "cooldown_remaining": 0,
            "speed_m_per_min": (90, 80, 70)[i] if i < 3 else 75,
        })
    return agents


def _resources_table(resources):
    if isinstance(resources, pd.DataFrame):
        return resources
    if isinstance(resources, dict):
        try:
            return pd.DataFrame(resources)
        except Exception:
            return None
    return None


def coordinate_agents(fire_grid, risk_map, agents, resources):
    """Assign agents to targets and return ``(agents, suppression)``.

    Suppression is intentionally a documented, integration-neutral payload:
    ``{"type": "cell_allocations", "allocations": [...], "cells": [(r,c),...]}``.
    Each allocation is ``{"agent_id", "cell", "capacity", "minutes"}``.
    Until Sudheer provides a shared schema, this payload is not passed directly
    to an unknown ``update_fire`` implementation.
    """
    fire = np.asarray(fire_grid)
    risk = np.asarray(risk_map, dtype=float)
    if fire.shape != risk.shape:
        raise ValueError("fire_grid and risk_map must have matching dimensions")
    agents = copy.deepcopy(agents)
    candidates = [(r, c) for r, c in zip(*np.where(fire == 1))]
    if not candidates:
        candidates = [(r, c) for r, c in zip(*np.where(risk >= 0.60))]
    used = set()
    allocations = []
    suppression_cells = []
    rt = _resources_table(resources)

    for agent in agents:
        if agent.get("cooldown_remaining", 0) > 0:
            agent["status"] = "cooldown"
            continue
        available = int(agent.get("available_resources", agent.get("capacity", 0)))
        if available <= 0:
            agent["status"] = "unavailable"
            continue
        best = None
        best_score = -math.inf
        for r, c in candidates:
            if (r, c) in used:
                continue
            pr, pc = agent["position"]
            distance = 100 * math.hypot(r - pr, c - pc)
            score = 2.0 * float(risk[r, c]) + (1.0 if fire[r, c] == 1 else 0)
            score -= distance / (100 * 64)
            if score > best_score:
                best_score, best = score, (r, c)
        if best is None:
            agent["status"] = "idle"
            agent["target"] = None
            continue
        r, c = best
        pr, pc = agent["position"]
        distance = 100 * math.hypot(r - pr, c - pc)
        agent["position"] = (r, c)
        agent["travel_distance_m"] = float(agent.get("travel_distance_m", 0)) + distance
        agent["target"] = (r, c)
        agent["status"] = "suppressing"
        agent["available_resources"] = max(0, available - 1)
        used.add(best)
        suppression_cells.append(best)
        allocations.append({
            "agent_id": agent["id"], "cell": best, "capacity": 1,
            "minutes": agent.get("cooldown", 30),
        })

    suppression = {
        "type": "cell_allocations",
        "allocations": allocations,
        "cells": suppression_cells,
    }
    return agents, suppression

