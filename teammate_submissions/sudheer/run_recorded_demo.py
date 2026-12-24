from pathlib import Path

import numpy as np

from modules.data_processor import load_and_process_data
from modules.terrain import create_terrain
from modules.fire_physics import (
    create_fire_grid,
    ignite_initial_fire,
    update_fire,
    UNBURNED,
    BURNING,
    BURNED
)

from modules.simulation_recorder import (
    save_grid_snapshot,
    save_simulation_summary
)

from modules.visualization import (
    plot_terrain,
    plot_fire_grid,
    plot_simulation_log
)


# --------------------------------
# PROJECT CONFIGURATION
# --------------------------------

DATA_PATH = "data/demo_environment_clean.csv"

TOTAL_STEPS = 6
INTERVAL_MINUTES = 10

OUTPUT_DIR = Path("outputs")


def get_simulation_record(fire_grid, step):
    """Calculate the number of cells in each fire state."""

    return {
        "step": step,
        "elapsed_minutes": step * INTERVAL_MINUTES,
        "burning_cells": int(np.sum(fire_grid == BURNING)),
        "burned_cells": int(np.sum(fire_grid == BURNED)),
        "unburned_cells": int(np.sum(fire_grid == UNBURNED)),
        "data_type": "SYNTHETIC_DEMO"
    }


def run_simulation():

    print("\n====================================")
    print("       THE FIRELINE")
    print("   INTEGRATED DEMO RUNNER")
    print("====================================")

    # STEP 1: LOAD DATASET

    print("\n[1/5] Loading environmental dataset...")

    dataset_result = load_and_process_data(DATA_PATH)

    dataframe = dataset_result["data"]

    print("Dataset loaded successfully.")
    print("Records:", len(dataframe))
    print("Data type: SYNTHETIC_DEMO")

    # STEP 2: GENERATE TERRAIN

    print("\n[2/5] Generating terrain...")

    terrain = create_terrain(seed=42)

    print("Terrain generated.")
    print("Grid:", terrain["grid_shape"])
    print("Resolution:", terrain["resolution_m"], "metres")

    # STEP 3: INITIALIZE FIRE GRID

    print("\n[3/5] Initializing fire grid...")

    fire_grid = create_fire_grid()

    fire_grid = ignite_initial_fire(
        fire_grid,
        row=32,
        col=32
    )

    print("Initial fire cell created at row 32, column 32.")

    # STEP 4: LOAD DEMONSTRATION WEATHER

    print("\n[4/5] Loading demonstration weather...")

    weather = {
        "temperature_c": 30.0,
        "humidity_pct": 45.0,
        "wind_speed_m_s": 5.0,
        "wind_direction_deg": 90.0
    }

    print("Weather:", weather)

    # STEP 5: RUN AND RECORD SIMULATION

    print("\n[5/5] Running integrated simulation...")

    records = []

    # Save terrain visualization once.
    plot_terrain(terrain)

    # Record initial state.
    record = get_simulation_record(fire_grid, 0)
    records.append(record)

    save_grid_snapshot(fire_grid, 0)
    plot_fire_grid(fire_grid, 0)

    print(
        f"STEP 0 | Time: 0 min | "
        f"Burning: {record['burning_cells']} | "
        f"Burned: {record['burned_cells']} | "
        f"Unburned: {record['unburned_cells']}"
    )

    # Run the remaining simulation steps.
    for step in range(1, TOTAL_STEPS + 1):

        fire_grid = update_fire(
            fire_grid,
            terrain,
            weather
        )

        record = get_simulation_record(fire_grid, step)
        records.append(record)

        # Save complete grid state.
        save_grid_snapshot(fire_grid, step)

        # Save corresponding image.
        plot_fire_grid(fire_grid, step)

        print(
            f"STEP {step} | "
            f"Time: {step * INTERVAL_MINUTES} min | "
            f"Burning: {record['burning_cells']} | "
            f"Burned: {record['burned_cells']} | "
            f"Unburned: {record['unburned_cells']}"
        )

    # SAVE SUMMARY

    summary_path = save_simulation_summary(records)

    # CREATE SUMMARY VISUALIZATION
    plot_simulation_log(str(summary_path))

    print("\n====================================")
    print("       SIMULATION COMPLETED")
    print("====================================")

    print("\nSaved simulation summary:", summary_path)
    print("Saved grid snapshots: outputs/grid_snapshots/")
    print("Saved visualizations: outputs/visualizations/")

    print("\nSimulation summary:")

    for record in records:
        print(record)

    print(
        "\nNOTE: Educational synthetic demonstration. "
        "Not a real-world wildfire forecast."
    )


if __name__ == "__main__":
    run_simulation()