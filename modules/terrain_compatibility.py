
"""Compatibility adapters for official data and Sudheer's modules."""

import numpy as np

from modules.official_simulation_adapter import (
    calculate_slope,
    GRID_SIZE,
    CELL_SIZE_METERS,
)

from modules.sudheer.fire_physics import (
    validate_terrain,
    validate_weather,
)


def build_sudheer_terrain(dataframe):
    """Build and validate Sudheer-format terrain from an existing dataset."""

    required = {
        "row", "col", "elevation", "fuel_density", "land_cover"
    }

    missing = required.difference(dataframe.columns)

    if missing:
        raise ValueError(
            f"Official terrain is missing columns: {sorted(missing)}"
        )

    if len(dataframe) != GRID_SIZE * GRID_SIZE:
        raise ValueError("Expected exactly 4096 terrain cells.")

    if dataframe.duplicated(subset=["row", "col"]).any():
        raise ValueError("Duplicate terrain coordinates found.")

    elevation = np.full((GRID_SIZE, GRID_SIZE), np.nan)
    fuel = np.full((GRID_SIZE, GRID_SIZE), np.nan)
    vegetation = np.full((GRID_SIZE, GRID_SIZE), np.nan)

    vegetation_mapping = {
        "forest": 1.0,
        "shrub": 0.75,
        "grass": 0.50,
        "rock": 0.0,
    }

    for _, cell in dataframe.iterrows():

        row = int(cell["row"])
        col = int(cell["col"])

        if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
            raise ValueError("Invalid terrain coordinates.")

        cover = str(cell["land_cover"]).strip().lower()

        if cover not in vegetation_mapping:
            raise ValueError(
                f"Unknown land-cover category: {cover}"
            )

        elevation[row, col] = float(cell["elevation"])
        fuel[row, col] = float(cell["fuel_density"])
        vegetation[row, col] = vegetation_mapping[cover]

    slope = calculate_slope(
        elevation,
        CELL_SIZE_METERS
    )

    terrain = {
        "elevation_m": elevation,
        "slope_deg": slope,
        "vegetation": vegetation,
        "fuel": fuel,
        "grid_shape": (GRID_SIZE, GRID_SIZE),
        "resolution_m": CELL_SIZE_METERS,
        "data_type": "OFFICIAL_DATA_WITH_LAND_COVER_PROXY",
    }

    validate_terrain(terrain)

    return terrain


def build_sudheer_weather_summary(dataframe):
    """Build and validate weather summary from an existing dataset."""

    columns = [
        "temp_c",
        "humidity_pct",
        "wind_speed",
        "wind_from_deg",
    ]

    missing = set(columns).difference(dataframe.columns)

    if missing:
        raise ValueError(
            f"Official weather is missing columns: {sorted(missing)}"
        )

    if dataframe[columns].isna().any().any():
        raise ValueError("Official weather contains missing values.")

    directions = np.radians(
        dataframe["wind_from_deg"].to_numpy(dtype=float)
    )

    sin_mean = np.sin(directions).mean()
    cos_mean = np.cos(directions).mean()

    direction_mean = (
        np.degrees(np.arctan2(sin_mean, cos_mean)) + 360
    ) % 360

    weather = {
        "temperature_c": float(dataframe["temp_c"].mean()),
        "humidity_pct": float(dataframe["humidity_pct"].mean()),
        "wind_speed_m_s": float(dataframe["wind_speed"].mean()),
        "wind_direction_deg": float(direction_mean),
    }

    validate_weather(weather)

    return weather
