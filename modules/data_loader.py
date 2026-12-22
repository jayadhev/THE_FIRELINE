
"""
THE_FIRELINE - Data Loader

Supports:
1. DEMO: Synthetic demonstration dataset.
2. OFFICIAL: Validated integrated official simulation dataset.

The existing WildfireSimulation interface is preserved.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DEMO_DIR = BASE_DIR / "data" / "demo"
OUTPUT_DIR = BASE_DIR / "outputs"

OFFICIAL_DATASET = (
    OUTPUT_DIR / "official_simulation_CAL01_step18.csv"
)

GRID_SIZE = 64
EXPECTED_CELLS = GRID_SIZE * GRID_SIZE

SIMULATION_COLUMNS = [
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

DEMO_COLUMNS = [
    "row",
    "col",
    "elevation",
    "slope",
    "vegetation_density",
    "fuel_moisture",
    "wind_speed",
    "wind_direction",
    "temperature",
    "humidity",
    "historical_fire"
]


def generate_demo_data():
    """
    Generate synthetic demonstration data.
    This is not official wildfire data.
    """

    rng = np.random.default_rng(42)

    rows = []

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):

            rows.append({
                "row": row,
                "col": col,
                "elevation": rng.uniform(100, 1500),
                "slope": rng.uniform(0, 45),
                "vegetation_density": rng.uniform(0, 100),
                "fuel_moisture": rng.uniform(5, 80),
                "wind_speed": rng.uniform(0, 40),
                "wind_direction": rng.uniform(0, 360),
                "temperature": rng.uniform(15, 45),
                "humidity": rng.uniform(10, 95),
                "historical_fire": int(rng.random() < 0.05)
            })

    return pd.DataFrame(rows)


def validate_grid(df):
    """
    Validate the 64x64 grid structure.
    """

    if df.empty:
        raise ValueError("Dataset is empty.")

    if len(df) != EXPECTED_CELLS:
        raise ValueError(
            f"Expected {EXPECTED_CELLS} cells, found {len(df)}."
        )

    if df[["row", "col"]].isna().any().any():
        raise ValueError("Missing grid coordinates.")

    if df.duplicated(subset=["row", "col"]).any():
        raise ValueError("Duplicate grid coordinates.")

    rows = set(df["row"].astype(int))
    cols = set(df["col"].astype(int))

    if rows != set(range(GRID_SIZE)):
        raise ValueError("Invalid row coordinates.")

    if cols != set(range(GRID_SIZE)):
        raise ValueError("Invalid column coordinates.")

    coordinates = set(
        zip(df["row"].astype(int), df["col"].astype(int))
    )

    expected = {
        (row, col)
        for row in range(GRID_SIZE)
        for col in range(GRID_SIZE)
    }

    if coordinates != expected:
        raise ValueError("Incomplete grid coordinates.")


def validate_simulation_data(df):
    """
    Validate columns required by WildfireSimulation.
    """

    missing = [
        column
        for column in SIMULATION_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing simulation columns: {missing}"
        )

    validate_grid(df)

    if df[SIMULATION_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values found in simulation variables."
        )

    values = df[SIMULATION_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite simulation values detected."
        )

    if not df["humidity"].between(0, 100).all():
        raise ValueError("Invalid humidity values.")

    if not df["fuel_moisture"].between(0, 100).all():
        raise ValueError("Invalid fuel moisture values.")

    if not df["vegetation_density"].between(0, 100).all():
        raise ValueError("Invalid fuel availability values.")

    if not df["wind_direction"].between(0, 360).all():
        raise ValueError("Invalid wind direction values.")

    if (df["wind_speed"] < 0).any():
        raise ValueError("Negative wind speed detected.")

    if (df["slope"] < 0).any():
        raise ValueError("Negative slope detected.")

    return True


def validate_demo_data(df):
    """
    Validate the original synthetic demo dataset.
    """

    missing = [
        column
        for column in DEMO_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing demo columns: {missing}"
        )

    validate_grid(df)

    if df[DEMO_COLUMNS].isna().any().any():
        raise ValueError("Missing values in demo dataset.")

    validate_simulation_data(df)

    return True


def load_data(mode=None):
    """
    Load the selected dataset.

    DEMO:
        Synthetic demonstration dataset.

    OFFICIAL:
        Validated CAL01 official simulation dataset.
    """

    mode = (
        mode or os.getenv("FIRELINE_DATA_MODE", "DEMO")
    ).upper()

    if mode == "DEMO":

        DEMO_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        demo_file = DEMO_DIR / "demo_wildfire_data.csv"

        if demo_file.exists():
            df = pd.read_csv(demo_file)
        else:
            df = generate_demo_data()
            df.to_csv(demo_file, index=False)

        validate_demo_data(df)

        source = "SYNTHETIC DEMO DATA"

    elif mode == "OFFICIAL":

        if not OFFICIAL_DATASET.exists():
            raise FileNotFoundError(
                "Official simulation dataset not found:\n"
                f"{OFFICIAL_DATASET}\n"
                "Run modules.official_simulation_adapter first."
            )

        df = pd.read_csv(OFFICIAL_DATASET)

        validate_simulation_data(df)

        source = "OFFICIAL CAL01 DATA - CHECKPOINT 18"

    else:
        raise ValueError(
            "Invalid data mode. Choose DEMO or OFFICIAL."
        )

    df = df.sort_values(
        ["row", "col"]
    ).reset_index(drop=True)

    print("\nTHE FIRELINE DATA LOADER")
    print("=" * 45)
    print("Data source:", source)
    print("Total grid cells:", len(df))
    print("Dataset shape:", df.shape)
    print("Grid validation: PASSED")

    return df


if __name__ == "__main__":

    data = load_data()

    print("\nFirst five records:")
    print(data.head())

    print("\nData loading successful!")
