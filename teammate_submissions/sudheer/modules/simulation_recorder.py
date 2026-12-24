from pathlib import Path

import numpy as np
import pandas as pd


GRID_SIZE = 64


def validate_fire_grid(fire_grid):
    """Check that a fire grid has the expected shape and states."""

    grid = np.asarray(fire_grid)

    if grid.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError("Fire grid must have shape (64, 64).")

    if not np.isin(grid, [0, 1, 2]).all():
        raise ValueError("Fire grid contains invalid states.")

    return grid


def save_grid_snapshot(
    fire_grid,
    step,
    output_dir="outputs/grid_snapshots"
):
    """Save one simulation grid as a compressed NumPy file."""

    if not isinstance(step, (int, np.integer)) or step < 0:
        raise ValueError("Step must be a non-negative integer.")

    grid = validate_fire_grid(fire_grid)

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / f"step_{step:03d}.npz"

    np.savez_compressed(
        file_path,
        fire_grid=grid,
        step=step,
        data_type="SYNTHETIC_DEMO"
    )

    return file_path


def load_grid_snapshot(file_path):
    """Load a previously saved simulation grid."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Snapshot not found: {path}")

    with np.load(path, allow_pickle=False) as snapshot:
        grid = validate_fire_grid(snapshot["fire_grid"])
        step = int(snapshot["step"])
        data_type = str(snapshot["data_type"])

    return {
        "fire_grid": grid.copy(),
        "step": step,
        "data_type": data_type
    }


def save_simulation_summary(
    records,
    output_path="outputs/simulation_summary.csv"
):
    """Save simulation statistics as a CSV file."""

    required_columns = [
        "step",
        "elapsed_minutes",
        "burning_cells",
        "burned_cells",
        "unburned_cells",
        "data_type"
    ]

    if not records:
        raise ValueError("Simulation records cannot be empty.")

    dataframe = pd.DataFrame(records)

    missing = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    folder = Path(output_path)
    folder.parent.mkdir(parents=True, exist_ok=True)

    dataframe[required_columns].to_csv(folder, index=False)

    return folder