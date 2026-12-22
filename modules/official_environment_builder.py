
from pathlib import Path

import pandas as pd

from modules.official_sensor_fusion import build_thermal_grid
from modules.official_weather_fusion import build_weather_grid


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_environment(scenario_id="CAL01", cutoff_step=18):

    print("\nLoading thermal grid...")
    thermal = build_thermal_grid(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step
    )

    print("Loading weather grid...")
    weather = build_weather_grid(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step
    )

    # Keep only weather fields and their interpolation metadata.
    weather_columns = [
        "cell_id",
        "wind_speed",
        "wind_speed_stations_used",
        "wind_speed_nearest_distance_m",
        "wind_from_deg",
        "wind_direction_stations_used",
        "wind_direction_nearest_distance_m",
        "temp_c",
        "temp_c_stations_used",
        "temp_c_nearest_distance_m",
        "humidity_pct",
        "humidity_pct_stations_used",
        "humidity_pct_nearest_distance_m",
        "weather_scenario_id",
        "weather_cutoff_step"
    ]

    weather = weather[weather_columns].copy()

    print("Combining environmental data...")

    environment = thermal.merge(
        weather,
        on="cell_id",
        how="left",
        validate="one_to_one"
    )

    # Add scenario and checkpoint information.
    environment["scenario_id"] = scenario_id
    environment["cutoff_step"] = cutoff_step

    # Validation checks.
    assert len(environment) == 4096, (
        "Expected exactly 4096 terrain cells."
    )

    assert environment["cell_id"].nunique() == 4096, (
        "Duplicate cell IDs found."
    )

    assert environment["wind_speed"].notna().all(), (
        "Some cells are missing interpolated wind speed."
    )

    assert environment["wind_from_deg"].notna().all(), (
        "Some cells are missing interpolated wind direction."
    )

    assert environment["temp_c"].notna().all(), (
        "Some cells are missing interpolated temperature."
    )

    assert environment["humidity_pct"].notna().all(), (
        "Some cells are missing interpolated humidity."
    )

    # Save the integrated dataset.
    output_file = (
        OUTPUT_DIR
        / f"official_environment_{scenario_id}_step{cutoff_step}.csv"
    )

    environment.to_csv(output_file, index=False)

    return environment, output_file


if __name__ == "__main__":

    print("=" * 60)
    print("THE FIRELINE - ENVIRONMENTAL DATA INTEGRATION")
    print("=" * 60)

    environment, output_file = build_environment(
        scenario_id="CAL01",
        cutoff_step=18
    )

    print("\nINTEGRATION SUMMARY")
    print("-" * 60)

    print("Scenario:", "CAL01")
    print("Checkpoint:", 18)
    print("Total cells:", len(environment))
    print("Total columns:", len(environment.columns))

    print(
        "Thermal coverage:",
        round(environment["thermal_observed"].mean() * 100, 2),
        "%"
    )

    print(
        "Cells without thermal readings:",
        int(environment["thermal_value"].isna().sum())
    )

    print(
        "Weather coverage:",
        round(
            environment[
                ["wind_speed", "wind_from_deg", "temp_c", "humidity_pct"]
            ].notna().all(axis=1).mean() * 100,
            2
        ),
        "%"
    )

    print("\nENVIRONMENTAL DATA SAMPLE")
    print("-" * 60)

    display_columns = [
        "cell_id",
        "elevation",
        "fuel_density",
        "fuel_moisture",
        "thermal_value",
        "thermal_observed",
        "thermal_age_steps",
        "wind_speed",
        "wind_from_deg",
        "temp_c",
        "humidity_pct"
    ]

    print(
        environment[display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nMISSING VALUE SUMMARY")
    print("-" * 60)
    print(environment.isna().sum().to_string())

    print("\nSAVED FILE:")
    print(output_file.resolve())

    print("\nENVIRONMENTAL DATA INTEGRATION COMPLETED!")
