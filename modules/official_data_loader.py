
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

OFFICIAL_DIR = (
    BASE_DIR
    / "data"
    / "official"
    / "blackout"
)

TERRAIN_FILE = (
    OFFICIAL_DIR
    / "core_reference"
    / "terrain.csv"
)


def load_official_terrain():

    if not TERRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Terrain file not found: {TERRAIN_FILE}"
        )

    df = pd.read_csv(TERRAIN_FILE)

    required_columns = [
        "cell_id",
        "x_m",
        "y_m",
        "elevation",
        "elevation_unit",
        "fuel_density",
        "fuel_moisture",
        "land_cover",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing terrain columns: {missing_columns}"
        )

    # Remove exact duplicate records only
    df = df.drop_duplicates().copy()

    # Ensure every cell ID is unique
    if df["cell_id"].duplicated().any():
        raise ValueError(
            "Conflicting duplicate cell IDs detected."
        )

    # Convert elevation from feet to metres
    df["elevation"] = pd.to_numeric(
        df["elevation"],
        errors="coerce"
    )

    units = df["elevation_unit"].str.lower().str.strip()

    invalid_units = ~units.isin(["m", "ft"])

    if invalid_units.any():
        raise ValueError(
            "Unknown elevation units detected."
        )

    feet_mask = units == "ft"

    df.loc[feet_mask, "elevation"] *= 0.3048

    # Replace invalid fuel-density sentinel
    df["fuel_density"] = pd.to_numeric(
        df["fuel_density"],
        errors="coerce"
    )

    df.loc[
        df["fuel_density"] == -999,
        "fuel_density"
    ] = np.nan

    # Validate fuel density range
    df.loc[
        ~df["fuel_density"].between(0, 1),
        "fuel_density"
    ] = np.nan

    # Validate fuel moisture range
    df["fuel_moisture"] = pd.to_numeric(
        df["fuel_moisture"],
        errors="coerce"
    )

    df.loc[
        ~df["fuel_moisture"].between(0, 1),
        "fuel_moisture"
    ] = np.nan

    # Convert coordinates into grid positions
    df["row"] = (df["y_m"] / 100).round().astype(int)
    df["col"] = (df["x_m"] / 100).round().astype(int)

    # Validate grid boundaries
    if not df["row"].between(0, 63).all():
        raise ValueError("Invalid row coordinates.")

    if not df["col"].between(0, 63).all():
        raise ValueError("Invalid column coordinates.")

    # Verify cell ID mapping
    df["cell_number"] = (
        df["row"] * 64 + df["col"]
    )

    expected_ids = (
        "C"
        + df["cell_number"].astype(str).str.zfill(4)
    )

    if not (df["cell_id"] == expected_ids).all():
        raise ValueError(
            "Cell ID and coordinate mapping mismatch."
        )

    # Verify complete grid
    if len(df) != 4096:
        raise ValueError(
            f"Expected 4096 cells, found {len(df)}."
        )

    if df[["row", "col"]].duplicated().any():
        raise ValueError(
            "Duplicate grid positions detected."
        )

    # Fill missing terrain values using transparent
    # dataset-wide median imputation for this baseline.
    # Keep flags so imputed values remain identifiable.
    df["fuel_density_imputed"] = (
        df["fuel_density"].isna()
    )

    df["fuel_moisture_imputed"] = (
        df["fuel_moisture"].isna()
    )

    df["elevation_imputed"] = (
        df["elevation"].isna()
    )

    for column in [
        "elevation",
        "fuel_density",
        "fuel_moisture",
    ]:
        median_value = df[column].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Cannot impute {column}: no valid values."
            )

        df[column] = df[column].fillna(median_value)

    # Sort in simulation row-major order
    df = df.sort_values(
        ["row", "col"]
    ).reset_index(drop=True)

    return df


if __name__ == "__main__":

    print("\nTHE FIRELINE OFFICIAL TERRAIN LOADER")
    print("=" * 45)

    terrain = load_official_terrain()

    print("\nTerrain loaded successfully.")

    print("Total cells:", len(terrain))
    print("Grid rows:", terrain["row"].nunique())
    print("Grid columns:", terrain["col"].nunique())

    print(
        "Elevation range (m):",
        round(terrain["elevation"].min(), 2),
        "to",
        round(terrain["elevation"].max(), 2)
    )

    print(
        "Fuel density range:",
        round(terrain["fuel_density"].min(), 3),
        "to",
        round(terrain["fuel_density"].max(), 3)
    )

    print(
        "Missing fuel density filled:",
        int(terrain["fuel_density_imputed"].sum())
    )

    print(
        "Missing fuel moisture filled:",
        int(terrain["fuel_moisture_imputed"].sum())
    )

    print(
        "Missing elevation filled:",
        int(terrain["elevation_imputed"].sum())
    )

    print("\nFirst five cells:")

    print(
        terrain[
            [
                "cell_id",
                "row",
                "col",
                "elevation",
                "fuel_density",
                "fuel_moisture",
                "land_cover",
            ]
        ].head().to_string(index=False)
    )

    print("\nOFFICIAL TERRAIN TEST COMPLETED!")
