
"""
THE_FIRELINE
Dataset-Integrated Wildfire Simulation Engine

Features:
1. 64x64 wildfire grid
2. Dataset-based environmental parameters
3. Temperature and humidity influence
4. Wind speed and direction influence
5. Vegetation and fuel moisture influence
6. Fire spread simulation
7. Simulation statistics
"""

import numpy as np


class WildfireSimulation:

    def __init__(self, dataframe, grid_size=64):

        self.grid_size = grid_size
        self.data = dataframe.copy()

        self.fire_grid = np.zeros(
            (grid_size, grid_size),
            dtype=int
        )

        self.time_step = 0
        self.random_generator = np.random.default_rng(42)

        self.environment = {}

        self._load_environment()

    # -----------------------------------
    # LOAD ENVIRONMENTAL DATA
    # -----------------------------------

    def _load_environment(self):

        required_columns = [
            "row",
            "col",
            "temperature",
            "humidity",
            "wind_speed",
            "wind_direction",
            "vegetation_density",
            "fuel_moisture",
            "slope"
        ]

        missing = [
            column for column in required_columns
            if column not in self.data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing dataset columns: {missing}"
            )

        for _, cell in self.data.iterrows():

            row = int(cell["row"])
            col = int(cell["col"])

            if not (
                0 <= row < self.grid_size
                and 0 <= col < self.grid_size
            ):
                raise ValueError(
                    f"Invalid grid coordinate: ({row}, {col})"
                )

            self.environment[(row, col)] = {

                "temperature": float(cell["temperature"]),
                "humidity": float(cell["humidity"]),
                "wind_speed": float(cell["wind_speed"]),
                "wind_direction": float(cell["wind_direction"]),
                "vegetation": float(cell["vegetation_density"]),
                "fuel_moisture": float(cell["fuel_moisture"]),
                "slope": float(cell["slope"])

            }

        expected_cells = self.grid_size ** 2

        if len(self.environment) != expected_cells:
            raise ValueError(
                f"Expected {expected_cells} unique cells, "
                f"found {len(self.environment)}"
            )

    # -----------------------------------
    # IGNITE INITIAL FIRE
    # -----------------------------------

    def ignite(self, row, col):

        if not (
            0 <= row < self.grid_size
            and 0 <= col < self.grid_size
        ):
            raise ValueError("Invalid ignition coordinates")

        self.fire_grid[row, col] = 1

        return True

    # -----------------------------------
    # CALCULATE FIRE SPREAD PROBABILITY
    # -----------------------------------

    def calculate_spread_probability(
        self,
        row,
        col,
        source_row=None,
        source_col=None
    ):

        env = self.environment[(row, col)]

        temperature_factor = np.clip(
            (env["temperature"] - 15) / 30,
            0,
            1
        )

        humidity_factor = 1 - np.clip(
            env["humidity"] / 100,
            0,
            1
        )

        wind_speed_factor = np.clip(
            env["wind_speed"] / 40,
            0,
            1
        )

        vegetation_factor = np.clip(
            env["vegetation"] / 100,
            0,
            1
        )

        moisture_factor = 1 - np.clip(
            env["fuel_moisture"] / 100,
            0,
            1
        )

        slope_factor = np.clip(
            env["slope"] / 45,
            0,
            1
        )

        # Base environmental probability

        probability = (

            0.20 * temperature_factor
            + 0.15 * humidity_factor
            + 0.15 * wind_speed_factor
            + 0.20 * vegetation_factor
            + 0.15 * moisture_factor
            + 0.15 * slope_factor

        )

        # Wind direction influence
        # Wind direction is interpreted as meteorological
        # direction FROM which wind is blowing.

        if source_row is not None and source_col is not None:

            dr = row - source_row
            dc = col - source_col

            # Convert movement direction to compass bearing
            movement_bearing = (
                np.degrees(np.arctan2(dc, -dr)) + 360
            ) % 360

            wind_towards = (
                env["wind_direction"] + 180
            ) % 360

            angle_difference = abs(
                (movement_bearing - wind_towards + 180)
                % 360 - 180
            )

            wind_alignment = np.cos(
                np.radians(angle_difference)
            )

            wind_multiplier = (
                1 + 0.5 * wind_speed_factor * wind_alignment
            )

            probability *= wind_multiplier

        return float(
            np.clip(probability, 0, 0.85)
        )

    # -----------------------------------
    # RUN ONE SIMULATION STEP
    # -----------------------------------

    def simulate_step(self):

        new_grid = self.fire_grid.copy()

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        burning_positions = np.argwhere(
            self.fire_grid == 1
        )

        for source_row, source_col in burning_positions:

            for dr, dc in directions:

                row = source_row + dr
                col = source_col + dc

                if not (
                    0 <= row < self.grid_size
                    and 0 <= col < self.grid_size
                ):
                    continue

                if new_grid[row, col] == 1:
                    continue

                probability = self.calculate_spread_probability(
                    row,
                    col,
                    source_row,
                    source_col
                )

                random_value = self.random_generator.random()

                if random_value < probability:

                    new_grid[row, col] = 1

        self.fire_grid = new_grid

        self.time_step += 1

        return self.fire_grid.copy()

    # -----------------------------------
    # GET SIMULATION STATISTICS
    # -----------------------------------

    def get_statistics(self):

        burning_cells = int(
            np.sum(self.fire_grid)
        )

        total_cells = self.grid_size ** 2

        burned_percentage = (
            burning_cells / total_cells
        ) * 100

        return {

            "time_step": self.time_step,

            "burning_cells": burning_cells,

            "total_cells": total_cells,

            "burned_percentage": round(
                burned_percentage,
                2
            ),

            "simulation_time_minutes": self.time_step * 10

        }

    # -----------------------------------
    # RESET SIMULATION
    # -----------------------------------

    def reset(self):

        self.fire_grid = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=int
        )

        self.time_step = 0

        self.random_generator = np.random.default_rng(42)

        return self.get_statistics()

    # -----------------------------------
    # GET CURRENT FIRE GRID
    # -----------------------------------

    def get_fire_grid(self):

        return self.fire_grid.tolist()


# -----------------------------------
# STANDALONE TEST
# -----------------------------------

if __name__ == "__main__":

    from modules.data_loader import load_data

    print("\nTHE_FIRELINE SIMULATION")
    print("=" * 40)

    dataset = load_data()

    simulation = WildfireSimulation(
        dataframe=dataset,
        grid_size=64
    )

    simulation.ignite(32, 32)

    print("\nInitial statistics:")
    print(simulation.get_statistics())

    print("\nRunning simulation...\n")

    for step in range(5):

        simulation.simulate_step()

        print(
            f"Step {step + 1}: "
            f"{simulation.get_statistics()}"
        )

    print("\nSimulation completed successfully!")
