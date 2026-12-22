
"""
THE FIRELINE - OFFICIAL SIMULATION INTEGRATION TEST

Tests the official environmental dataset with the existing
WildfireSimulation class without modifying simulation.py.
"""

from pathlib import Path

import pandas as pd

from modules.simulation import WildfireSimulation


DATASET_PATH = Path(
    "outputs/official_simulation_CAL01_step18.csv"
)

GRID_SIZE = 64

# Official scenario initial ignition cell C2015.
IGNITION_ROW = 31
IGNITION_COL = 31

NUMBER_OF_STEPS = 10


def main():

    print("=" * 60)
    print("THE FIRELINE - OFFICIAL SIMULATION TEST")
    print("=" * 60)

    # 1. Load official dataset.
    print("\n1. Loading official dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH)

    print("Dataset loaded:", len(data), "cells")

    # 2. Initialize simulation.
    print("\n2. Initializing wildfire simulation...")

    simulation = WildfireSimulation(
        dataframe=data,
        grid_size=GRID_SIZE
    )

    print("Simulation initialized successfully.")
    print("Environmental cells:", len(simulation.environment))

    # 3. Ignite official initial ignition cell.
    print("\n3. Igniting initial fire...")

    simulation.ignite(
        IGNITION_ROW,
        IGNITION_COL
    )

    initial_grid = simulation.get_fire_grid()

    assert initial_grid[IGNITION_ROW][IGNITION_COL] == 1

    print(
        f"Initial ignition: row {IGNITION_ROW}, "
        f"column {IGNITION_COL}"
    )

    print("Initial statistics:")
    print(simulation.get_statistics())

    # 4. Run fire-spread simulation.
    print(
        f"\n4. Running {NUMBER_OF_STEPS} simulation steps..."
    )

    for step in range(1, NUMBER_OF_STEPS + 1):

        fire_grid = simulation.simulate_step()

        assert len(fire_grid) == GRID_SIZE
        assert all(len(row) == GRID_SIZE for row in fire_grid)

        assert all(
            value in (0, 1)
            for row in fire_grid
            for value in row
        )

        statistics = simulation.get_statistics()

        print(
            f"Step {step:02d} | "
            f"Active fire cells: {statistics['burning_cells']} | "
            f"Burned percentage: "
            f"{statistics['burned_percentage']}%"
        )

    # 5. Final validation.
    print("\n5. Final validation...")

    final_grid = simulation.get_fire_grid()
    final_statistics = simulation.get_statistics()

    assert simulation.time_step == NUMBER_OF_STEPS
    assert final_grid[IGNITION_ROW][IGNITION_COL] == 1
    assert final_statistics["total_cells"] == GRID_SIZE ** 2

    print("\nFINAL SIMULATION STATISTICS")
    print("-" * 45)

    for key, value in final_statistics.items():
        print(f"{key}: {value}")

    print("\nINTEGRATION TEST PASSED")
    print("Official dataset successfully ran through")
    print("the existing WildfireSimulation engine.")

    print("\nNote: This confirms software compatibility,")
    print("not scientific validation of fire predictions.")


if __name__ == "__main__":
    main()
