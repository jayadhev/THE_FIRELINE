
"""
THE_FIRELINE
Dataset-Integrated Wildfire Simulation Engine

Features:
1. 64x64 wildfire grid
2. Dataset-based environmental parameters
3. Temperature, humidity and wind influence
4. Vegetation, fuel moisture and slope influence
5. Optional AI-assisted fire suppression
6. Suppression memory to prevent reignition
7. Separate burning, burned and suppressed statistics
8. Configurable burning duration

Fire states:
0 = Unburned
1 = Burning
2 = Burned

NOTE:
Burn duration is a prototype assumption, not an
officially calibrated physical parameter.
"""

import numpy as np


class WildfireSimulation:

    DEFAULT_BURN_DURATION_STEPS = 6

    def __init__(self, dataframe, grid_size=64):

        self.grid_size = grid_size
        self.data = dataframe.copy()

        self.fire_grid = np.zeros(
            (grid_size, grid_size),
            dtype=int
        )

        # Tracks how long each cell has been burning.
        self.burn_age_grid = np.zeros(
            (grid_size, grid_size),
            dtype=int
        )

        # Prototype assumption: 6 steps = 60 simulated minutes.
        self.burn_duration_steps = self.DEFAULT_BURN_DURATION_STEPS

        # Suppression is separate from burning and burned states.
        self.suppressed_grid = np.zeros(
            (grid_size, grid_size),
            dtype=bool
        )

        self.last_suppressed_cells = []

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

            coordinate = (row, col)

            if coordinate in self.environment:
                raise ValueError(
                    f"Duplicate grid coordinate: {coordinate}"
                )

            self.environment[coordinate] = {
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

        row = int(row)
        col = int(col)

        if not (
            0 <= row < self.grid_size
            and 0 <= col < self.grid_size
        ):
            raise ValueError("Invalid ignition coordinates")

        if self.suppressed_grid[row, col]:
            return False

        if self.fire_grid[row, col] == 2:
            return False

        # Start the burn-age counter only for a newly burning cell.
        if self.fire_grid[row, col] == 0:
            self.burn_age_grid[row, col] = 0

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

        probability = (
            0.20 * temperature_factor
            + 0.15 * humidity_factor
            + 0.15 * wind_speed_factor
            + 0.20 * vegetation_factor
            + 0.15 * moisture_factor
            + 0.15 * slope_factor
        )

        # Wind direction is meteorological direction FROM.
        if source_row is not None and source_col is not None:

            dr = row - source_row
            dc = col - source_col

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

    def simulate_step(self, suppression_cells=None):
        """
        Run one fire-spread step.

        Suppression:
            Extinguishes assigned burning cells using a
            simplified prototype containment rule.

        Burn duration:
            Existing burning cells age by one step.
            Cells reaching burn_duration_steps become burned.
            Newly ignited cells start at age zero.
        """

        # -----------------------------------
        # 1. APPLY AI SUPPRESSION
        # -----------------------------------

        suppressed_this_step = []

        if suppression_cells is not None:

            for cell in suppression_cells:

                if len(cell) != 2:
                    raise ValueError(
                        "Each suppression target must be (row, col)"
                    )

                row, col = int(cell[0]), int(cell[1])

                if not (
                    0 <= row < self.grid_size
                    and 0 <= col < self.grid_size
                ):
                    raise ValueError(
                        f"Invalid suppression coordinate: {(row, col)}"
                    )

                if self.fire_grid[row, col] == 1:

                    self.fire_grid[row, col] = 0
                    self.burn_age_grid[row, col] = 0
                    self.suppressed_grid[row, col] = True

                    suppressed_this_step.append((row, col))

        self.last_suppressed_cells = suppressed_this_step

        # Snapshot after suppression.
        previous_grid = self.fire_grid.copy()

        # -----------------------------------
        # 2. UPDATE BURNING AGE
        # -----------------------------------

        new_age_grid = self.burn_age_grid.copy()

        existing_burning = previous_grid == 1

        new_age_grid[existing_burning] += 1

        # -----------------------------------
        # 3. CALCULATE FIRE SPREAD
        # -----------------------------------

        new_grid = previous_grid.copy()

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        burning_positions = np.argwhere(
            existing_burning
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

                # Do not ignite burning or burned cells.
                if new_grid[row, col] != 0:
                    continue

                # Suppressed cells cannot reignite.
                if self.suppressed_grid[row, col]:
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

        # -----------------------------------
        # 4. INITIALIZE NEWLY IGNITED CELLS
        # -----------------------------------

        newly_ignited = (
            (new_grid == 1)
            & (previous_grid == 0)
        )

        new_age_grid[newly_ignited] = 0

        # -----------------------------------
        # 5. TRANSITION BURNING TO BURNED
        # -----------------------------------

        expired_cells = (
            (new_grid == 1)
            & (new_age_grid >= self.burn_duration_steps)
        )

        new_grid[expired_cells] = 2

        # Preserve age for burned cells for inspection.
        # Their state prevents further spread or reignition.

        # -----------------------------------
        # 6. SAVE UPDATED STATE
        # -----------------------------------

        self.fire_grid = new_grid
        self.burn_age_grid = new_age_grid

        self.time_step += 1

        return self.fire_grid.copy()

    # -----------------------------------
    # GET SIMULATION STATISTICS
    # -----------------------------------

    def get_statistics(self):

        burning_cells = int(
            np.count_nonzero(self.fire_grid == 1)
        )

        burned_cells = int(
            np.count_nonzero(self.fire_grid == 2)
        )

        suppressed_cells = int(
            np.count_nonzero(self.suppressed_grid)
        )

        total_cells = self.grid_size ** 2

        affected_cells = burning_cells + burned_cells

        return {
            "time_step": self.time_step,
            "burning_cells": burning_cells,
            "burned_cells": burned_cells,
            "suppressed_cells": suppressed_cells,
            "total_cells": total_cells,
            "burned_percentage": round(
                affected_cells / total_cells * 100,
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

        self.burn_age_grid = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=int
        )

        self.suppressed_grid = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=bool
        )

        self.last_suppressed_cells = []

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

    for step in range(10):

        simulation.simulate_step()

        print(
            f"Step {step + 1}: "
            f"{simulation.get_statistics()}"
        )

    print("\nSimulation completed successfully!")
