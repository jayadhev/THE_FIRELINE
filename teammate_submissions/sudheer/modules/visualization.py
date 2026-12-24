from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap


OUTPUT_DIR = Path("outputs") / "visualizations"


def create_output_folder():
    """Create the visualization output folder if it does not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_terrain(terrain):
    """Save a visualization of the synthetic terrain elevation."""
    create_output_folder()

    elevation = terrain["elevation_m"]

    if elevation.shape != (64, 64):
        raise ValueError("Terrain elevation must have shape (64, 64).")

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        elevation,
        cmap="terrain",
        origin="upper"
    )

    fig.colorbar(image, ax=ax, label="Elevation (metres)")
    ax.set_title("THE FIRELINE - Synthetic Terrain")
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "terrain_map.png", dpi=150)
    plt.close(fig)


def plot_fire_grid(fire_grid, step=0):
    """Save a visualization of the current fire-state grid."""
    create_output_folder()

    if fire_grid.shape != (64, 64):
        raise ValueError("Fire grid must have shape (64, 64).")

    if not np.isin(fire_grid, [0, 1, 2]).all():
        raise ValueError("Fire grid contains an invalid state.")

    fire_colors = ListedColormap([
        "#3A9D5D",  # 0: Unburned
        "#E63946",  # 1: Burning
        "#555555"   # 2: Burned
    ])

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        fire_grid,
        cmap=fire_colors,
        vmin=0,
        vmax=2,
        origin="upper"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=[0, 1, 2]
    )

    colorbar.ax.set_yticklabels([
        "Unburned",
        "Burning",
        "Burned"
    ])

    ax.set_title(f"THE FIRELINE - Fire Grid | Step {step}")
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"fire_grid_step_{step:03d}.png",
        dpi=150
    )
    plt.close(fig)


def plot_simulation_log(csv_path="outputs/simulation_log.csv"):
    """Plot burning, burned and unburned cell counts over time."""
    create_output_folder()

    csv_file = Path(csv_path)

    if not csv_file.exists():
        raise FileNotFoundError(f"Simulation log not found: {csv_file}")

    data = pd.read_csv(csv_file)

    required_columns = [
        "elapsed_minutes",
        "burning_cells",
        "burned_cells",
        "unburned_cells"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns in simulation log: {missing}")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        data["elapsed_minutes"],
        data["burning_cells"],
        marker="o",
        label="Burning cells"
    )

    ax.plot(
        data["elapsed_minutes"],
        data["burned_cells"],
        marker="o",
        label="Burned cells"
    )

    ax.plot(
        data["elapsed_minutes"],
        data["unburned_cells"],
        marker="o",
        label="Unburned cells"
    )

    ax.set_title("THE FIRELINE - Simulation Summary")
    ax.set_xlabel("Elapsed Time (minutes)")
    ax.set_ylabel("Number of Grid Cells")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "simulation_summary.png", dpi=150)
    plt.close(fig)