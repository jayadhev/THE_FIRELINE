
"""
THE FIRELINE - AI Integrated Simulation Controller

DEMO mode:
    AI disabled.
    Uses the existing simulation engine.

OFFICIAL mode:
    Kishore AI-assisted suppression.
    Sudheer official terrain and weather validation.
    Gradual firefighting agent movement.

Agents travel using their official speed and suppress only after arrival.
Assigned targets are reserved to prevent duplicate agent assignments.

IMPORTANT:
Sudheer's terrain and weather adapters are used for data validation.
The existing WildfireSimulation remains responsible for fire propagation.
"""

import copy
import math
from pathlib import Path

import numpy as np

from modules.simulation import WildfireSimulation
from config import GRID_SIZE

from modules.kishore.orchestration import (
    load_resource_agents,
    prepare_ai_cycle,
)

from modules.kishore_compatibility import (
    build_kishore_risk_map,
)

from modules.terrain_compatibility import (
    build_sudheer_terrain,
    build_sudheer_weather_summary,
)


CELL_SIZE_M = 100
STEP_MINUTES = 10


class SimulationController:

    def __init__(
        self,
        dataset,
        ai_enabled=False,
        scenario_id="CAL01",
        cutoff_step=18
    ):

        self.dataset = dataset.copy()

        self.ai_enabled = bool(ai_enabled)
        self.scenario_id = scenario_id
        self.cutoff_step = cutoff_step

        # -----------------------------------
        # MAIN FIRE SIMULATION ENGINE
        # -----------------------------------

        self.simulation = WildfireSimulation(
            dataframe=self.dataset,
            grid_size=GRID_SIZE
        )

        # -----------------------------------
        # SUDHEER OFFICIAL TERRAIN INTEGRATION
        # -----------------------------------

        self.sudheer_terrain = None
        self.sudheer_weather = None

        if self.ai_enabled:

            # Reuse the already-loaded official dataset.
            # No additional environment reconstruction.

            self.sudheer_terrain = build_sudheer_terrain(
                self.dataset
            )

            self.sudheer_weather = build_sudheer_weather_summary(
                self.dataset
            )

            if self.sudheer_terrain["grid_shape"] != (
                GRID_SIZE,
                GRID_SIZE
            ):
                raise ValueError(
                    "Sudheer terrain grid dimensions do not match "
                    "the simulation grid."
                )

        # -----------------------------------
        # SIMULATION HISTORY
        # -----------------------------------

        self.history = []
        self.initial_statistics = {}
        self.ai_risk_map = None

        self.last_ai_result = {
            "enabled": self.ai_enabled,
            "assignments": [],
            "status": "not_started"
        }

        # -----------------------------------
        # FIREFIGHTING AGENTS
        # -----------------------------------

        self.agents = []
        self.initial_agents = []

        if self.ai_enabled:

            project_root = Path(__file__).resolve().parent.parent

            resources_path = (
                project_root
                / "data"
                / "official"
                / "blackout"
                / "core_reference"
                / "resources.csv"
            )

            if not resources_path.exists():
                raise FileNotFoundError(
                    f"Official resources file not found: {resources_path}"
                )

            self.agents = load_resource_agents(
                str(resources_path)
            )

            if not self.agents:
                raise ValueError(
                    "No official firefighting agents were loaded."
                )

            self.initial_agents = copy.deepcopy(self.agents)

    # -----------------------------------
    # LOAD AND CACHE AI RISK MAP
    # -----------------------------------

    def _get_ai_risk_map(self):

        if self.ai_risk_map is None:

            # Reuse the existing official dataset.
            # Kishore no longer rebuilds thermal/weather fusion.

            self.ai_risk_map = build_kishore_risk_map(
                self.dataset
            )

            if self.ai_risk_map.shape != (
                GRID_SIZE,
                GRID_SIZE
            ):
                raise ValueError(
                    "Invalid AI risk-map dimensions."
                )

        return self.ai_risk_map

    # -----------------------------------
    # UPDATE AGENT COOLDOWNS
    # -----------------------------------

    def _decrement_cooldowns(self):

        for agent in self.agents:

            remaining = int(
                agent.get("cooldown_remaining", 0)
            )

            if remaining > 0:

                agent["cooldown_remaining"] = remaining - 1

                if agent["cooldown_remaining"] == 0:

                    if agent.get("target") is None:
                        agent["status"] = "idle"

    # -----------------------------------
    # ASSIGN NEW TARGETS WITHOUT TELEPORTING
    # -----------------------------------

    def _assign_targets(self, fire_grid, risk_map):

        eligible_agents = [
            agent for agent in self.agents
            if (
                agent.get("target") is None
                and int(agent.get("cooldown_remaining", 0)) == 0
                and int(
                    agent.get(
                        "available_resources",
                        agent.get("capacity", 0)
                    )
                ) > 0
            )
        ]

        if not eligible_agents:
            return None, []

        # Exclude cells already assigned to other agents.
        available_fire_grid = fire_grid.copy()

        for existing_agent in self.agents:

            existing_target = existing_agent.get("target")

            if existing_target is not None:

                r, c = map(int, existing_target)
                available_fire_grid[r, c] = 0

        allocation, _, suppression = prepare_ai_cycle(
            fire_grid=available_fire_grid,
            risk_map=risk_map,
            agents=eligible_agents,
            resources=self.agents
        )

        assigned = []

        for item in suppression["allocations"]:

            agent_id = item["agent_id"]

            agent = next(
                (
                    a for a in self.agents
                    if a["id"] == agent_id
                ),
                None
            )

            if agent is None or agent.get("target") is not None:
                continue

            target = (
                int(item["cell"][0]),
                int(item["cell"][1])
            )

            row, col = target

            if fire_grid[row, col] != 1:
                continue

            # Extra safety check: never assign a reserved target.
            if any(
                other["id"] != agent_id
                and other.get("target") == target
                for other in self.agents
            ):
                continue

            available = int(
                agent.get(
                    "available_resources",
                    agent.get("capacity", 0)
                )
            )

            if available <= 0:
                continue

            agent["target"] = target
            agent["status"] = "traveling"
            agent["available_resources"] = available - 1

            assigned.append({
                "agent_id": agent_id,
                "cell": [row, col],
                "status": "traveling",
                "capacity": int(item.get("capacity", 1)),
                "cooldown_minutes": int(
                    item.get(
                        "minutes",
                        agent.get("cooldown", 30)
                    )
                )
            })

        return allocation, assigned

    # -----------------------------------
    # MOVE AGENTS USING OFFICIAL SPEED
    # -----------------------------------

    def _move_agents(self, fire_grid):

        arrived_cells = []
        arrived_agents = []
        moving_agents = []

        for agent in self.agents:

            target = agent.get("target")

            if target is None:
                continue

            if int(agent.get("cooldown_remaining", 0)) > 0:
                continue

            position = agent["position"]

            current_row = float(position[0])
            current_col = float(position[1])

            target_row = float(target[0])
            target_col = float(target[1])

            row_difference = target_row - current_row
            col_difference = target_col - current_col

            distance_cells = math.hypot(
                row_difference,
                col_difference
            )

            distance_m = distance_cells * CELL_SIZE_M

            speed = float(
                agent.get("speed_m_per_min", 0)
            )

            if speed <= 0:

                agent["status"] = "unavailable"
                continue

            maximum_distance_m = speed * STEP_MINUTES

            if distance_m <= maximum_distance_m or distance_m == 0:

                actual_distance = distance_m

                agent["position"] = (
                    int(target_row),
                    int(target_col)
                )

                row = int(target_row)
                col = int(target_col)

                if fire_grid[row, col] == 1:

                    arrived_cells.append((row, col))
                    arrived_agents.append(agent["id"])

                    # Release the target after successful arrival.
                    agent["target"] = None

                    cooldown_minutes = int(
                        agent.get("cooldown", 30)
                    )

                    cooldown_steps = max(
                        1,
                        math.ceil(
                            cooldown_minutes / STEP_MINUTES
                        )
                    )

                    agent["cooldown_remaining"] = cooldown_steps
                    agent["status"] = "cooldown"

                else:

                    agent["target"] = None
                    agent["status"] = "idle"

            else:

                actual_distance = maximum_distance_m

                movement_ratio = (
                    maximum_distance_m / distance_m
                )

                new_row = (
                    current_row
                    + row_difference * movement_ratio
                )

                new_col = (
                    current_col
                    + col_difference * movement_ratio
                )

                agent["position"] = (
                    new_row,
                    new_col
                )

                agent["status"] = "traveling"

                moving_agents.append(agent["id"])

            agent["travel_distance_m"] = float(
                agent.get("travel_distance_m", 0)
            ) + actual_distance

        return arrived_cells, arrived_agents, moving_agents

    # -----------------------------------
    # RUN AI FIREFIGHTING CYCLE
    # -----------------------------------

    def _prepare_ai_suppression(self):

        if not self.ai_enabled:

            return [], {
                "enabled": False,
                "status": "disabled",
                "assignments": [],
                "agents": []
            }

        self._decrement_cooldowns()

        fire_grid = self.simulation.fire_grid.copy()

        burning_count = int(
            np.count_nonzero(fire_grid == 1)
        )

        allocation = None
        new_assignments = []

        if burning_count > 0:

            risk_map = self._get_ai_risk_map()

            allocation, new_assignments = self._assign_targets(
                fire_grid,
                risk_map
            )

        arrived_cells, arrived_agents, moving_agents = (
            self._move_agents(fire_grid)
        )

        result = {
            "enabled": True,
            "status": (
                "suppressing" if arrived_cells
                else "traveling" if moving_agents
                else "active" if new_assignments
                else "no_assignment" if burning_count > 0
                else "no_active_fire"
            ),
            "burning_cells_before_suppression": burning_count,
            "assignments": new_assignments,
            "arrived_agents": arrived_agents,
            "moving_agents": moving_agents,
            "suppressed_targets": len(arrived_cells),
            "optimizer_allocation": allocation,
            "agents": copy.deepcopy(self.agents)
        }

        self.last_ai_result = result

        return arrived_cells, result

    # -----------------------------------
    # START SIMULATION
    # -----------------------------------

    def start(self, row=32, col=32):

        self.simulation.reset()

        self.simulation.ignite(
            int(row),
            int(col)
        )

        self.history = []

        if self.ai_enabled:
            self.agents = copy.deepcopy(self.initial_agents)

        self.last_ai_result = {
            "enabled": self.ai_enabled,
            "assignments": [],
            "status": "started",
            "agents": copy.deepcopy(self.agents)
        }

        statistics = self.simulation.get_statistics()

        self.initial_statistics = statistics.copy()
        self.history.append(statistics.copy())

        return {
            "message": "Simulation started",
            "statistics": statistics,
            "fire_grid": self.simulation.get_fire_grid(),
            "ai": self.last_ai_result
        }

    # -----------------------------------
    # RUN ONE SIMULATION STEP
    # -----------------------------------

    def step(self):

        suppression_cells, ai_result = (
            self._prepare_ai_suppression()
        )

        self.simulation.simulate_step(
            suppression_cells=suppression_cells
        )

        statistics = self.simulation.get_statistics()

        self.history.append(statistics.copy())

        return {
            "statistics": statistics,
            "fire_grid": self.simulation.get_fire_grid(),
            "ai": ai_result
        }

    # -----------------------------------
    # RESET SIMULATION
    # -----------------------------------

    def reset(self):

        statistics = self.simulation.reset()

        self.history = []
        self.initial_statistics = {}

        if self.ai_enabled:
            self.agents = copy.deepcopy(self.initial_agents)

        self.last_ai_result = {
            "enabled": self.ai_enabled,
            "assignments": [],
            "status": "reset",
            "agents": copy.deepcopy(self.agents)
        }

        return {
            "message": "Simulation reset",
            "statistics": statistics,
            "fire_grid": self.simulation.get_fire_grid(),
            "ai": self.last_ai_result
        }

    # -----------------------------------
    # GET STATISTICS
    # -----------------------------------

    def get_statistics(self):
        return self.simulation.get_statistics()

    # -----------------------------------
    # GET FIRE GRID
    # -----------------------------------

    def get_grid(self):
        return self.simulation.get_fire_grid()

    # -----------------------------------
    # GET HISTORY
    # -----------------------------------

    def get_history(self):
        return self.history

    # -----------------------------------
    # GET COMPARISON
    # -----------------------------------

    def get_comparison(self):

        current = self.simulation.get_statistics()

        initial = self.initial_statistics or {
            "burning_cells": 0,
            "burned_percentage": 0
        }

        return {
            "initial_burning_cells": initial["burning_cells"],
            "current_burning_cells": current["burning_cells"],
            "initial_burned_percentage": initial["burned_percentage"],
            "current_burned_percentage": current["burned_percentage"],
            "additional_burning_cells": (
                current["burning_cells"] - initial["burning_cells"]
            )
        }
