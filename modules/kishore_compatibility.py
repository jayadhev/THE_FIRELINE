
"""Adapter connecting official FIRELINE data to Kishore's AI risk model."""

import numpy as np

from modules.official_simulation_adapter import (
    calculate_slope,
    CELL_SIZE_METERS,
    GRID_SIZE,
)

from modules.kishore.ai_model import predict_risk


def build_kishore_risk_map(dataframe):
    """Generate Kishore's 64x64 risk map from an existing official dataset."""

    # Work on a copy to protect the controller's original dataset.
    dataframe = dataframe.copy()

    required = [
        "cell_id",
        "row",
        "col",
        "elevation",
        "fuel_density",
        "fuel_moisture",
        "wind_speed",
        "temp_c",
        "humidity_pct",
    ]

    missing = [
        column for column in required
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Official dataset missing columns: {missing}"
        )

    if len(dataframe) != GRID_SIZE * GRID_SIZE:
        raise ValueError(
            "Official dataset does not contain 4096 cells."
        )

    if dataframe["cell_id"].duplicated().any():
        raise ValueError("Duplicate official cell IDs detected.")

    if dataframe[["row", "col"]].duplicated().any():
        raise ValueError("Duplicate grid coordinates detected.")

    dataframe = dataframe.sort_values(
        ["row", "col"]
    ).reset_index(drop=True)

    elevation_grid = dataframe.pivot(
        index="row",
        columns="col",
        values="elevation",
    ).to_numpy(dtype=float)

    if elevation_grid.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError("Invalid elevation grid dimensions.")

    if not np.isfinite(elevation_grid).all():
        raise ValueError("Invalid official elevation values.")

    slope_grid = calculate_slope(
        elevation_grid,
        CELL_SIZE_METERS,
    )

    # Kishore expects slope in the terrain dataframe.
    dataframe["slope_deg"] = [
        slope_grid[int(row), int(col)]
        for row, col in zip(dataframe["row"], dataframe["col"])
    ]

    if dataframe[required].isna().any().any():
        raise ValueError("Missing official AI input values.")

    if not np.isfinite(
        dataframe[required[4:]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite official AI input values.")

    risk_map = predict_risk(
        terrain=dataframe,
        weather=dataframe,
    )

    risk_map = np.asarray(risk_map, dtype=float)

    if risk_map.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError(
            f"Invalid Kishore risk-map shape: {risk_map.shape}"
        )

    if not np.isfinite(risk_map).all():
        raise ValueError(
            "Kishore risk map contains non-finite values."
        )

    if np.any((risk_map < 0) | (risk_map > 1)):
        raise ValueError(
            "Kishore risk values are outside [0, 1]."
        )

    return risk_map
