
import numpy as np
import pandas as pd

from modules.official_data_loader import load_official_terrain
from modules.official_weather_loader import load_weather_packets


NEAREST_STATIONS = 4
IDW_POWER = 2


def latest_station_values(weather, column):

    data = weather.copy()

    # Exclude extreme wind readings from baseline interpolation.
    if column == "wind_speed":
        data = data[
            data["wind_speed_quality_flag"] == "valid"
        ].copy()

    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

    data = data.dropna(subset=[column])

    data = data.sort_values(
        ["event_step", "available_step", "packet_id"]
    )

    latest = data.drop_duplicates(
        subset=["station_id"],
        keep="last"
    )

    return latest.reset_index(drop=True)


def get_nearest_stations(terrain, stations):

    cell_coordinates = terrain[
        ["x_m", "y_m"]
    ].to_numpy(dtype=float)

    station_coordinates = stations[
        ["x_m", "y_m"]
    ].to_numpy(dtype=float)

    if len(stations) == 0:
        raise ValueError("No valid weather stations available.")

    # Correct Euclidean distance calculation.
    differences = (
        cell_coordinates[:, None, :]
        - station_coordinates[None, :, :]
    )

    distances = np.sqrt(
        np.sum(differences ** 2, axis=2)
    )

    nearest_count = min(
        NEAREST_STATIONS,
        len(stations)
    )

    nearest_indices = np.argsort(
        distances,
        axis=1
    )[:, :nearest_count]

    nearest_distances = np.take_along_axis(
        distances,
        nearest_indices,
        axis=1
    )

    return nearest_indices, nearest_distances


def interpolate_variable(terrain, stations, column):

    result = np.full(len(terrain), np.nan)
    stations_used = np.zeros(len(terrain), dtype=int)
    nearest_distance = np.full(len(terrain), np.nan)

    if stations.empty:
        return result, stations_used, nearest_distance

    indices, distances = get_nearest_stations(
        terrain,
        stations
    )

    values = stations[column].to_numpy(dtype=float)

    for i in range(len(terrain)):

        selected_indices = indices[i]
        selected_distances = distances[i]

        selected_values = values[selected_indices]

        valid = (
            np.isfinite(selected_values)
            & np.isfinite(selected_distances)
        )

        if not np.any(valid):
            continue

        selected_values = selected_values[valid]
        selected_distances = selected_distances[valid]

        stations_used[i] = len(selected_values)
        nearest_distance[i] = np.min(selected_distances)

        # Exact station location: use its observation directly.
        exact = selected_distances == 0

        if np.any(exact):
            result[i] = selected_values[exact][0]
            continue

        weights = 1 / (
            selected_distances ** IDW_POWER
        )

        result[i] = np.sum(
            weights * selected_values
        ) / np.sum(weights)

    return result, stations_used, nearest_distance


def interpolate_wind_direction(terrain, stations):

    result = np.full(len(terrain), np.nan)
    stations_used = np.zeros(len(terrain), dtype=int)
    nearest_distance = np.full(len(terrain), np.nan)

    if stations.empty:
        return result, stations_used, nearest_distance

    indices, distances = get_nearest_stations(
        terrain,
        stations
    )

    directions = stations[
        "wind_from_deg"
    ].to_numpy(dtype=float)

    for i in range(len(terrain)):

        selected_indices = indices[i]
        selected_distances = distances[i]

        selected_directions = directions[selected_indices]

        valid = (
            np.isfinite(selected_directions)
            & np.isfinite(selected_distances)
            & (selected_directions >= 0)
            & (selected_directions <= 360)
        )

        if not np.any(valid):
            continue

        selected_directions = selected_directions[valid]
        selected_distances = selected_distances[valid]

        stations_used[i] = len(selected_directions)
        nearest_distance[i] = np.min(selected_distances)

        exact = selected_distances == 0

        if np.any(exact):
            result[i] = selected_directions[exact][0] % 360
            continue

        weights = 1 / (
            selected_distances ** IDW_POWER
        )

        # Meteorological direction FROM:
        # u = sin(theta), v = cos(theta)
        radians = np.radians(selected_directions)

        u = np.sum(weights * np.sin(radians))
        v = np.sum(weights * np.cos(radians))

        result[i] = np.degrees(
            np.arctan2(u, v)
        ) % 360

    return result, stations_used, nearest_distance


def build_weather_grid(
    scenario_id="CAL01",
    cutoff_step=18
):

    print("Loading terrain...")
    terrain = load_official_terrain()

    print("Loading weather packets...")
    weather = load_weather_packets(
        scenario_id,
        cutoff_step
    )

    if weather.empty:
        raise ValueError(
            "No weather packets available for this scenario and cutoff."
        )

    result = terrain[
        ["cell_id", "row", "col", "x_m", "y_m"]
    ].copy()

    variables = [
        "wind_speed",
        "temp_c",
        "humidity_pct"
    ]

    for column in variables:

        print("Interpolating", column, "...")

        stations = latest_station_values(
            weather,
            column
        )

        values, used, distance = interpolate_variable(
            terrain,
            stations,
            column
        )

        result[column] = values
        result[f"{column}_stations_used"] = used
        result[f"{column}_nearest_distance_m"] = distance

    print("Interpolating wind direction...")

    direction_stations = latest_station_values(
        weather,
        "wind_from_deg"
    )

    directions, used, distance = interpolate_wind_direction(
        terrain,
        direction_stations
    )

    result["wind_from_deg"] = directions

    result["wind_direction_stations_used"] = used

    result["wind_direction_nearest_distance_m"] = distance

    result["weather_scenario_id"] = scenario_id
    result["weather_cutoff_step"] = cutoff_step

    return result


if __name__ == "__main__":

    print("=" * 60)
    print("THE FIRELINE - OFFICIAL WEATHER FUSION")
    print("=" * 60)

    weather_grid = build_weather_grid(
        scenario_id="CAL01",
        cutoff_step=18
    )

    print("\nWEATHER FUSION SUMMARY")
    print("-" * 60)

    print("Total grid cells:", len(weather_grid))

    for column in [
        "wind_speed",
        "wind_from_deg",
        "temp_c",
        "humidity_pct"
    ]:

        print("\n", column)

        print(
            weather_grid[column].describe()
        )

    print("\nWEATHER GRID SAMPLE")
    print("-" * 60)

    print(
        weather_grid[
            [
                "cell_id",
                "wind_speed",
                "wind_from_deg",
                "temp_c",
                "humidity_pct"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nWEATHER FUSION TEST COMPLETED!")
