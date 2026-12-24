import pandas as pd
import numpy as np
from pathlib import Path
STANDARD_COLUMNS = {
    "latitude": "latitude",
    "longitude": "longitude",

    "temperature": "temperature_c",
    "temperature_c": "temperature_c",

    "humidity": "humidity_pct",
    "humidity_pct": "humidity_pct",

    "wind speed": "wind_speed_m_s",
    "wind_speed_m_s": "wind_speed_m_s",

    "wind direction": "wind_direction_deg",
    "wind_direction_deg": "wind_direction_deg",

    "rainfall mm": "rainfall_mm",
    "rainfall_mm": "rainfall_mm",

    "soil moisture": "soil_moisture",
    "soil_moisture": "soil_moisture",

    "elevation m": "elevation_m",
    "elevation_m": "elevation_m",

    "data type": "data_type",
    "data_type": "data_type"
}
def standardize_columns(df):
    df = df.copy()

    df.columns = [
        str(column).strip().lower().replace("_", " ")
        for column in df.columns
    ]

    df = df.rename(
        columns={
            key.replace("_", " "): value
            for key, value in STANDARD_COLUMNS.items()
        }
    )

    return df

def validate_coordinates(df):
    df = df.copy()

    if "latitude" in df.columns:
        df.loc[
            ~df["latitude"].between(-90, 90),
            "latitude"
        ] = np.nan

    if "longitude" in df.columns:
        df.loc[
            ~df["longitude"].between(-180, 180),
            "longitude"
        ] = np.nan

    return df

def remove_duplicates(df):
    before = len(df)

    df = df.drop_duplicates().copy()

    removed = before - len(df)

    return df, removed

def load_and_process_data(data_path):
    """
    Load, clean and validate an environmental CSV dataset.
    """

    # Load original CSV
    df = pd.read_csv(data_path)

    original_rows = len(df)

    # Standardise column names
    df = standardize_columns(df)

    # Remove exact duplicates
    df, duplicates_removed = remove_duplicates(df)

    # Validate coordinates
    df = validate_coordinates(df)

    # Convert environmental columns to numeric
    numeric_columns = [
        "temperature_c",
        "humidity_pct",
        "wind_speed_m_s",
        "wind_direction_deg",
        "rainfall_mm",
        "soil_moisture",
        "elevation_m",
        "vegetation",
        "fuel"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # Validate humidity
    if "humidity_pct" in df.columns:
        df.loc[
            ~df["humidity_pct"].between(0, 100),
            "humidity_pct"
        ] = np.nan

    # Validate wind speed
    if "wind_speed_m_s" in df.columns:
        df.loc[
            df["wind_speed_m_s"] < 0,
            "wind_speed_m_s"
        ] = np.nan

    # Validate wind direction
    if "wind_direction_deg" in df.columns:
        df.loc[
            ~df["wind_direction_deg"].between(0, 360),
            "wind_direction_deg"
        ] = np.nan

    # Validate rainfall
    if "rainfall_mm" in df.columns:
        df.loc[
            df["rainfall_mm"] < 0,
            "rainfall_mm"
        ] = np.nan

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
            utc=True
        )
    if "timestamp" in df.columns:
        df["hour_utc"] = df["timestamp"].dt.hour
        df["day_of_year"] = df["timestamp"].dt.day_of_year
        df["month"] = df["timestamp"].dt.month

    missing_before = df.isna().sum().to_dict()

    for column in numeric_columns:
        if column in df.columns:
            median_value = df[column].median()

            if pd.notna(median_value):
                df[column] = df[column].fillna(median_value)

    report = {
        "original_rows": original_rows,
        "final_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "missing_values_before_imputation": missing_before,
        "remaining_missing_values": df.isna().sum().to_dict(),
        "columns": list(df.columns)
    }

    metadata = {
        "source_file": str(data_path),
        "data_type": "SYNTHETIC_DEMO",
        "grid_shape": (64, 64),
        "grid_resolution_m": 100
    }
    spatial_summary = {
        "latitude_min": (
            df["latitude"].min()
            if "latitude" in df.columns else None
        ),
        "latitude_max": (
            df["latitude"].max()
            if "latitude" in df.columns else None
        ),
        "longitude_min": (
            df["longitude"].min()
            if "longitude" in df.columns else None
        ),
        "longitude_max": (
            df["longitude"].max()
            if "longitude" in df.columns else None
        )
    }

    return {
        "data": df,
        "report": report,
        "metadata": metadata,
        "spatial_summary": spatial_summary
    }