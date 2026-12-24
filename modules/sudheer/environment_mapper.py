from pathlib import Path

import numpy as np


GRID_SIZE = 64

ENVIRONMENT_COLUMNS = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_m_s",
    "rainfall_mm",
    "soil_moisture",
    "elevation_m"
]


def create_environment_grids(dataframe, grid_size=GRID_SIZE):
    """
    Convert environmental observations into demonstration grids.

    Each observation is assigned to a grid cell using its
    latitude and longitude.

    Multiple observations in one cell are averaged.
    Cells without observations remain NaN.
    """

    if grid_size <= 0:
        raise ValueError("Grid size must be positive.")

    required_columns = [
        "latitude",
        "longitude"
    ] + ENVIRONMENT_COLUMNS

    missing = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Missing environmental columns: {missing}"
        )

    data = dataframe[required_columns].copy()

    # Convert coordinate and measurement columns to numbers.
    for column in required_columns:
        data[column] = np.asarray(
            data[column]
        )

        data[column] = (
            __import__("pandas")
            .to_numeric(data[column], errors="coerce")
        )

    # Keep only observations with valid coordinates.
    data = data.dropna(
        subset=["latitude", "longitude"]
    )

    if data.empty:
        raise ValueError(
            "No valid latitude and longitude observations."
        )

    latitudes = data["latitude"].to_numpy(dtype=float)
    longitudes = data["longitude"].to_numpy(dtype=float)

    if (
        not np.isfinite(latitudes).all()
        or not np.isfinite(longitudes).all()
    ):
        raise ValueError("Coordinates must be finite.")

    min_lat = latitudes.min()
    max_lat = latitudes.max()
    min_lon = longitudes.min()
    max_lon = longitudes.max()

    # Map coordinates into row and column indices.
    if max_lat == min_lat:
        rows = np.zeros(len(data), dtype=int)
    else:
        rows = (
            (latitudes - min_lat)
            / (max_lat - min_lat)
            * (grid_size - 1)
        ).astype(int)

    if max_lon == min_lon:
        cols = np.zeros(len(data), dtype=int)
    else:
        cols = (
            (longitudes - min_lon)
            / (max_lon - min_lon)
            * (grid_size - 1)
        ).astype(int)

    rows = np.clip(rows, 0, grid_size - 1)
    cols = np.clip(cols, 0, grid_size - 1)

    observation_count = np.zeros(
        (grid_size, grid_size),
        dtype=np.int32
    )

    np.add.at(
        observation_count,
        (rows, cols),
        1
    )

    environment_grids = {}

    for column in ENVIRONMENT_COLUMNS:

        values = data[column].to_numpy(dtype=float)

        valid = np.isfinite(values)

        totals = np.zeros(
            (grid_size, grid_size),
            dtype=float
        )

        counts = np.zeros(
            (grid_size, grid_size),
            dtype=np.int32
        )

        np.add.at(
            totals,
            (rows[valid], cols[valid]),
            values[valid]
        )

        np.add.at(
            counts,
            (rows[valid], cols[valid]),
            1
        )

        grid = np.full(
            (grid_size, grid_size),
            np.nan,
            dtype=float
        )

        np.divide(
            totals,
            counts,
            out=grid,
            where=counts > 0
        )

        environment_grids[column] = grid

    environment_grids["observation_count"] = (
        observation_count
    )

    environment_grids["metadata"] = {
        "grid_shape": (grid_size, grid_size),
        "data_type": "SYNTHETIC_DEMO",
        "minimum_latitude": float(min_lat),
        "maximum_latitude": float(max_lat),
        "minimum_longitude": float(min_lon),
        "maximum_longitude": float(max_lon),
        "valid_observations": int(len(data))
    }

    return environment_grids


def save_environment_grids(
    environment_grids,
    output_path="outputs/environment_grids.npz"
):
    """Save environmental grids in compressed NumPy format."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        key: value
        for key, value in environment_grids.items()
        if isinstance(value, np.ndarray)
    }

    arrays["data_type"] = np.array("SYNTHETIC_DEMO")

    np.savez_compressed(path, **arrays)

    return path