
"""
THE_FIRELINE
Official Dataset to Simulation Adapter

Converts the integrated official environmental dataset
into the format expected by WildfireSimulation.

Assumptions:
1. Fuel density is used as a 0-100 fuel availability proxy.
2. Fuel moisture is converted from fraction to percentage.
3. Wind direction remains meteorological FROM direction.
4. Slope is calculated from the 100-metre elevation grid.
5. Missing thermal observations remain missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from modules.official_environment_builder import build_environment


GRID_SIZE = 64
CELL_SIZE_METERS = 100.0


def calculate_slope(elevation_grid, cell_size=CELL_SIZE_METERS):
    """
    Calculate terrain slope in degrees using elevation gradients.
    """

    dz_drow, dz_dcol = np.gradient(
        elevation_grid,
        cell_size,
        cell_size
    )

    slope_radians = np.arctan(
        np.sqrt(dz_drow ** 2 + dz_dcol ** 2)
    )

    return np.degrees(slope_radians)


def validate_grid(data):
    """
    Validate the official 64x64 terrain grid.
    """

    expected_cells = GRID_SIZE * GRID_SIZE

    if len(data) != expected_cells:
        raise ValueError(
            f"Expected {expected_cells} cells, found {len(data)}"
        )

    if data["cell_id"].nunique() != expected_cells:
        raise ValueError(
            "Duplicate or missing cell IDs detected."
        )

    if data.duplicated(subset=["row", "col"]).any():
        raise ValueError(
            "Duplicate row/column coordinates detected."
        )

    expected_coordinates = {
        (row, col)
        for row in range(GRID_SIZE)
        for col in range(GRID_SIZE)
    }

    actual_coordinates = set(
        zip(
            data["row"].astype(int),
            data["col"].astype(int)
        )
    )

    if actual_coordinates != expected_coordinates:
        raise ValueError(
            "Grid coordinates are incomplete or invalid."
        )


def add_slope(data):
    """
    Calculate slope from the official elevation grid.
    """

    print("\nCalculating terrain slope...")

    elevation_grid = (
        data.pivot(
            index="row",
            columns="col",
            values="elevation"
        )
        .sort_index()
        .sort_index(axis=1)
        .to_numpy(dtype=float)
    )

    expected_shape = (GRID_SIZE, GRID_SIZE)

    if elevation_grid.shape != expected_shape:
        raise ValueError(
            f"Unexpected elevation grid shape: {elevation_grid.shape}"
        )

    if not np.isfinite(elevation_grid).all():
        raise ValueError(
            "Elevation grid contains missing or invalid values."
        )

    slope_grid = calculate_slope(
        elevation_grid,
        CELL_SIZE_METERS
    )

    data["slope"] = [
        float(slope_grid[int(row), int(col)])
        for row, col in zip(data["row"], data["col"])
    ]

    return data


def map_environment_variables(data):
    """
    Map official environmental variables to simulation fields.
    """

    print("Mapping environmental variables...")

    # Temperature in degrees Celsius.
    data["temperature"] = data["temp_c"]

    # Relative humidity in percentage.
    data["humidity"] = data["humidity_pct"]

    # Wind speed already normalized to metres per second.
    data["wind_speed"] = data["wind_speed"]

    # Preserve meteorological FROM direction.
    # simulation.py already adds 180 degrees internally.
    data["wind_direction"] = data["wind_from_deg"]

    # Fuel density is a proxy for fuel availability.
    # It is not a direct vegetation measurement.
    data["vegetation_density"] = (
        data["fuel_density"] * 100.0
    )

    # Convert fractional fuel moisture to percentage.
    data["fuel_moisture"] = (
        data["fuel_moisture"] * 100.0
    )

    return data


def validate_simulation_data(data):
    """
    Validate all fields required by WildfireSimulation.
    """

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

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing simulation columns: {missing_columns}"
        )

    missing_values = data[required_columns].isna().sum()

    if missing_values.any():
        raise ValueError(
            "Missing simulation values:\n"
            + missing_values[missing_values > 0].to_string()
        )

    values = data[required_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values found in simulation fields."
        )

    if not data["humidity"].between(0, 100).all():
        raise ValueError("Humidity must be between 0 and 100.")

    if not data["fuel_moisture"].between(0, 100).all():
        raise ValueError("Fuel moisture must be between 0 and 100.")

    if not data["vegetation_density"].between(0, 100).all():
        raise ValueError(
            "Fuel availability proxy must be between 0 and 100."
        )

    if not data["wind_direction"].between(0, 360).all():
        raise ValueError(
            "Wind direction must be between 0 and 360 degrees."
        )

    if (data["wind_speed"] < 0).any():
        raise ValueError("Negative wind speed detected.")

    if (data["slope"] < 0).any():
        raise ValueError("Negative slope detected.")

    if (data["slope"] >= 90).any():
        raise ValueError("Invalid slope value detected.")


def build_simulation_dataset(
    scenario_id="CAL01",
    cutoff_step=18
):
    """
    Build the official simulation dataset.
    """

    print("\nTHE FIRELINE - OFFICIAL SIMULATION ADAPTER")
    print("=" * 55)

    print("\nLoading integrated official environment...")

    # IMPORTANT:
    # build_environment returns (environment_dataframe, output_file).
    data, environment_file = build_environment(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step
    )

    data = data.copy()

    print("\nEnvironment source:", environment_file)

    # Validate original grid.
    validate_grid(data)

    # Calculate terrain slope.
    data = add_slope(data)

    # Map official variables.
    data = map_environment_variables(data)

    # Validate simulation fields.
    validate_simulation_data(data)

    # Sort grid consistently.
    data = data.sort_values(
        ["row", "col"]
    ).reset_index(drop=True)

    print("\nADAPTER VALIDATION PASSED")
    print("=" * 45)

    print("Scenario:", scenario_id)
    print("Cutoff step:", cutoff_step)
    print("Total grid cells:", len(data))
    print("Unique cell IDs:", data["cell_id"].nunique())

    print("\nENVIRONMENTAL RANGES")
    print("-" * 45)

    print(
        "Temperature:",
        round(data["temperature"].min(), 2),
        "to",
        round(data["temperature"].max(), 2),
        "degrees C"
    )

    print(
        "Humidity:",
        round(data["humidity"].min(), 2),
        "to",
        round(data["humidity"].max(), 2),
        "%"
    )

    print(
        "Wind speed:",
        round(data["wind_speed"].min(), 2),
        "to",
        round(data["wind_speed"].max(), 2),
        "m/s"
    )

    print(
        "Fuel availability proxy:",
        round(data["vegetation_density"].min(), 2),
        "to",
        round(data["vegetation_density"].max(), 2)
    )

    print(
        "Fuel moisture:",
        round(data["fuel_moisture"].min(), 2),
        "to",
        round(data["fuel_moisture"].max(), 2),
        "%"
    )

    print(
        "Slope:",
        round(data["slope"].min(), 2),
        "to",
        round(data["slope"].max(), 2),
        "degrees"
    )

    print(
        "Thermal observations:",
        int(data["thermal_observed"].sum())
    )

    print(
        "Cells without thermal observations:",
        int((~data["thermal_observed"]).sum())
    )

    print("\nSIMULATION DATA SAMPLE")
    print("-" * 45)

    display_columns = [
        "cell_id",
        "row",
        "col",
        "temperature",
        "humidity",
        "wind_speed",
        "wind_direction",
        "vegetation_density",
        "fuel_moisture",
        "slope",
        "thermal_observed"
    ]

    print(
        data[display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nOfficial simulation dataset is ready.")

    return data


if __name__ == "__main__":

    dataset = build_simulation_dataset(
        scenario_id="CAL01",
        cutoff_step=18
    )

    output_directory = Path("outputs")
    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory
        / "official_simulation_CAL01_step18.csv"
    )

    dataset.to_csv(
        output_path,
        index=False
    )

    print("\nSaved official simulation dataset:")
    print(output_path.resolve())

    print("\nADAPTER TEST COMPLETED SUCCESSFULLY")
