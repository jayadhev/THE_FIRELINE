
from pathlib import Path
import pandas as pd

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


# ==========================================
# THE FIRELINE - SIMULATION RUNNER
# Educational synthetic demonstration only
# ==========================================

GRID_SIZE = 64
SIMULATION_INTERVAL_MINUTES = 10
TOTAL_STEPS = 6
RANDOM_SEED = 42


def run_simulation():

    print("\n====================================")
    print("       THE FIRELINE")
    print("   SIMULATION INITIALIZATION")
    print("====================================\n")

    # STEP 1: Load environmental dataset

    print("[1/5] Loading environmental dataset...")

    data_path = Path("data/demo_environment_clean.csv")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    processed = load_and_process_data(str(data_path))
    environmental_data = processed["data"]

    print("Dataset loaded successfully.")
    print("Number of records:", len(environmental_data))

    # STEP 2: Generate synthetic terrain

    print("\n[2/5] Generating terrain...")

    terrain = create_terrain(seed=RANDOM_SEED)

    print("Terrain generated.")
    print("Grid shape:", terrain["elevation_m"].shape)
    print("Resolution:", terrain["resolution_m"], "metres")
    print("Data type:", terrain["data_type"])

    # STEP 3: Create initial fire grid

    print("\n[3/5] Initializing simulation grid...")

    fire_grid = create_fire_grid()

    fire_grid = ignite_initial_fire(
        fire_grid,
        row=32,
        col=32
    )

    print("Grid initialized.")
    print("Grid dimensions:", fire_grid.shape)

    # STEP 4: Define demonstration weather

    weather = {
        "temperature_c": 30.0,
        "humidity_pct": 45.0,
        "wind_speed_m_s": 5.0,
        "wind_direction_deg": 90.0
    }

    print("\n[4/5] Demonstration weather loaded.")
    print("Weather:", weather)

    # STEP 5: Run simulation and record results

    print("\n[5/5] Running simulation...\n")

    simulation_log = []

    for step in range(TOTAL_STEPS + 1):

        elapsed_minutes = (
            step * SIMULATION_INTERVAL_MINUTES
        )

        burning_count = int(
            (fire_grid == BURNING).sum()
        )

        burned_count = int(
            (fire_grid == BURNED).sum()
        )

        unburned_count = int(
            (fire_grid == UNBURNED).sum()
        )

        simulation_log.append({
            "step": step,
            "elapsed_minutes": elapsed_minutes,
            "burning_cells": burning_count,
            "burned_cells": burned_count,
            "unburned_cells": unburned_count,
            "data_type": "SYNTHETIC_DEMO"
        })

        print(
            f"STEP {step} | "
            f"Time: {elapsed_minutes} minutes | "
            f"Burning: {burning_count} | "
            f"Burned: {burned_count} | "
            f"Unburned: {unburned_count}"
        )

        # Advance the simulation except after the final log
        if step < TOTAL_STEPS:
            fire_grid = update_fire(
                fire_grid,
                terrain,
                weather
            )

    # Save simulation log

    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    log_df = pd.DataFrame(simulation_log)

    output_path = output_folder / "simulation_log.csv"

    log_df.to_csv(output_path, index=False)

    print("\n====================================")
    print("       SIMULATION COMPLETED")
    print("====================================")

    print("\nSaved output:", output_path)
    print("\nSimulation summary:")
    print(log_df.to_string(index=False))

    print(
        "\nNOTE: This is an educational synthetic "
        "demonstration, not a real-world fire forecast."
    )


if __name__ == "__main__":
    run_simulation()
