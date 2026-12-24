from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path("outputs/environment_visualizations")


def create_output_folder():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_environment_grid(
    environment_grids,
    variable,
    title,
    colorbar_label,
    filename
):
    """Create a map for one environmental variable."""

    create_output_folder()

    if variable not in environment_grids:
        raise KeyError(f"Environmental grid not found: {variable}")

    grid = environment_grids[variable]

    if grid.shape != (64, 64):
        raise ValueError("Environmental grid must be 64x64.")

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        grid,
        cmap="viridis",
        origin="upper"
    )

    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label
    )

    ax.set_title(title)
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_observation_coverage(environment_grids):
    """Show which grid cells contain observations."""

    create_output_folder()

    count_grid = environment_grids["observation_count"]

    if count_grid.shape != (64, 64):
        raise ValueError("Observation grid must be 64x64.")

    coverage = count_grid > 0

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        coverage,
        cmap="Greens",
        origin="upper",
        vmin=0,
        vmax=1
    )

    fig.colorbar(
        image,
        ax=ax,
        ticks=[0, 1],
        label="Observation available"
    )

    ax.set_title("Environmental Observation Coverage")
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "observation_coverage.png",
        dpi=150
    )

    plt.close(fig)


def create_environment_report(environment_grids):
    """Create a CSV report for environmental grid coverage."""

    create_output_folder()

    rows = []

    for variable, grid in environment_grids.items():

        if not isinstance(grid, np.ndarray):
            continue

        valid = np.isfinite(grid)

        rows.append({
            "variable": variable,
            "total_cells": int(grid.size),
            "valid_cells": int(valid.sum()),
            "missing_cells": int((~valid).sum()),
            "coverage_pct": round(
                float(valid.mean() * 100), 2
            ),
            "minimum": (
                float(np.nanmin(grid))
                if valid.any() else np.nan
            ),
            "maximum": (
                float(np.nanmax(grid))
                if valid.any() else np.nan
            ),
            "mean": (
                float(np.nanmean(grid))
                if valid.any() else np.nan
            ),
            "data_type": "SYNTHETIC_DEMO"
        })

    import pandas as pd

    report = pd.DataFrame(rows)

    report_path = OUTPUT_DIR / "environment_report.csv"

    report.to_csv(report_path, index=False)

    return report