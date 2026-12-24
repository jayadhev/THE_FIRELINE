"""Transparent resource allocation for active fires and risk targets."""

from __future__ import annotations

import copy
import math

import numpy as np


def optimize_resources(fire_grid, risk_map, agents):
    """Allocate at most one unique cell per available agent.

    Objective: maximise ``2*active + risk - 0.01*distance_km``.
    Constraints: grid bounds, positive available capacity, no cooldown,
    and no duplicate target.  The return is a coordinate/dict allocation
    accepted by ``agents.coordinate_agents``-style integrations.
    """
    fire = np.asarray(fire_grid)
    risk = np.asarray(risk_map, dtype=float)
    if fire.shape != risk.shape:
        raise ValueError("fire_grid and risk_map must have matching dimensions")
    agents = copy.deepcopy(agents)
    cells = [(r, c) for r, c in zip(*np.where(fire == 1))]
    if not cells:
        cells = [(r, c) for r, c in zip(*np.where(risk > 0))]

    allocations = {}
    assigned = set()
    details = []
    for agent in sorted(agents, key=lambda a: a["id"]):
        if agent.get("cooldown_remaining", 0) > 0:
            continue
        available = int(agent.get("available_resources", agent.get("capacity", 0)))
        if available <= 0:
            continue
        position = tuple(agent.get("position", (0, 0)))
        best, best_score = None, -math.inf
        for r, c in cells:
            if (r, c) in assigned:
                continue
            distance_m = 100 * math.hypot(r - position[0], c - position[1])
            active = 2.0 if fire[r, c] == 1 else 0.0
            score = active + float(risk[r, c]) - 0.01 * (distance_m / 1000)
            if score > best_score:
                best, best_score = (r, c), score
        if best is None:
            continue
        assigned.add(best)
        allocations.setdefault(agent["id"], []).append(best)
        details.append({
            "agent_id": agent["id"], "cell": best, "capacity": 1,
            "distance_m": 100 * math.hypot(best[0] - position[0], best[1] - position[1]),
        })
    return {
        "allocations": allocations,
        "details": details,
        "objective": "maximize 2*active + risk - 0.01*distance_km",
        "constraints": ["capacity > 0", "cooldown_remaining == 0",
                        "unique targets", "targets within 64x64 grid"],
    }

