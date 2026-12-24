
"""
THE FIRELINE - Simulation Controller

Controls the existing WildfireSimulation engine.
Does not create a duplicate simulation engine.
"""

from modules.simulation import WildfireSimulation
from config import GRID_SIZE, RANDOM_SEED


class SimulationController:

    def __init__(self, dataset):

        self.dataset = dataset.copy()

        self.simulation = WildfireSimulation(
            dataframe=self.dataset,
            grid_size=GRID_SIZE
        )

        self.history = []
        self.initial_statistics = {}

    def start(self, row=32, col=32):

        self.simulation.reset()
        self.simulation.ignite(int(row), int(col))

        self.history = []

        statistics = self.simulation.get_statistics()

        self.initial_statistics = statistics.copy()

        self.history.append(statistics.copy())

        return {
            "message": "Simulation started",
            "statistics": statistics,
            "fire_grid": self.simulation.get_fire_grid()
        }

    def step(self):

        self.simulation.simulate_step()

        statistics = self.simulation.get_statistics()

        self.history.append(statistics.copy())

        return {
            "statistics": statistics,
            "fire_grid": self.simulation.get_fire_grid()
        }

    def reset(self):

        statistics = self.simulation.reset()

        self.history = []
        self.initial_statistics = {}

        return {
            "message": "Simulation reset",
            "statistics": statistics,
            "fire_grid": self.simulation.get_fire_grid()
        }

    def get_statistics(self):

        return self.simulation.get_statistics()

    def get_grid(self):

        return self.simulation.get_fire_grid()

    def get_history(self):

        return self.history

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
