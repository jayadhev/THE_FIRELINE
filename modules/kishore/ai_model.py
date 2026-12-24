"""Transparent wildfire-risk and partial-observation models.

The public risk interface accepts pandas objects or NumPy arrays.  Packet
functions are deliberately gated by ``available_step`` and use ``event_step``
only as the measurement timestamp.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd

GRID_SHAPE = (64, 64)
CELL_SIZE_M = 100
INVALID = (-999.0, -9999.0)
_FEATURE_CACHE = {}


def _cache_fingerprint(table):
    table = _table(table)
    if table is None:
        return None
    hashes = pd.util.hash_pandas_object(table, index=False)
    return (len(table), int(hashes.to_numpy(dtype=np.uint64).sum(dtype=np.uint64)))


def clear_feature_cache():
    """Clear deterministic checkpoint-feature cache entries."""
    _FEATURE_CACHE.clear()


def _clean(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return np.nan if not math.isfinite(x) or x in INVALID else x


def _rows_cols(cell_id):
    if isinstance(cell_id, str) and cell_id.startswith("C"):
        n = int(cell_id[1:])
        return divmod(n, 64)
    return None


def _table(data):
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, pd.Series):
        return data.to_frame()
    if isinstance(data, (dict, np.ndarray)):
        try:
            return pd.DataFrame(data)
        except Exception:
            pass
    return None


def _terrain_to_grids(terrain):
    table = _table(terrain)
    grids = {}
    if table is not None and "cell_id" in table.columns:
        table = table.drop_duplicates("cell_id")
        for _, row in table.iterrows():
            rc = _rows_cols(row["cell_id"])
            if rc is None:
                continue
            grids.setdefault("rows", set()).add(rc)
            for source, target in (
                ("fuel_density", "fuel"), ("fuel_moisture", "moisture"),
                ("elevation", "elevation"), ("slope_deg", "slope"),
            ):
                if source in table.columns:
                    grids.setdefault(target, np.full(GRID_SHAPE, np.nan))[rc] = _clean(row[source])
    elif isinstance(terrain, np.ndarray):
        arr = np.asarray(terrain, dtype=float)
        if arr.shape == GRID_SHAPE:
            grids["elevation"] = arr
        elif arr.ndim == 3 and arr.shape[:2] == GRID_SHAPE:
            for i, name in enumerate(("fuel", "moisture", "slope", "elevation")):
                if i < arr.shape[2]:
                    grids[name] = arr[:, :, i]
    return grids


def _slope_from_elevation(elevation):
    padded = np.pad(np.where(np.isfinite(elevation), elevation, np.nan), 1, mode="edge")
    vertical = np.diff(padded, axis=0)[1:-1, 1:-1]
    horizontal = np.diff(padded, axis=1)[1:-1, 1:-1]
    if elevation.shape != GRID_SHAPE:
        raise ValueError("elevation grid must be 64x64")
    # padded diff is 65x66 and slicing below is shaped 64x64
    vertical = np.diff(padded, axis=0)[1:-1, 1:-1] if padded.shape[0] >= 66 else np.full(GRID_SHAPE, np.nan)
    horizontal = np.diff(padded, axis=1)[1:-1, 1:-1] if padded.shape[1] >= 66 else np.full(GRID_SHAPE, np.nan)
    # Use direct four-neighbour finite differences, robust to padding.
    dx = np.full(GRID_SHAPE, np.nan)
    dy = np.full(GRID_SHAPE, np.nan)
    dx[:, 1:-1] = (elevation[:, 2:] - elevation[:, :-2]) / (2 * CELL_SIZE_M)
    dy[1:-1, :] = (elevation[2:, :] - elevation[:-2, :]) / (2 * CELL_SIZE_M)
    dx[:, 0] = (elevation[:, 1] - elevation[:, 0]) / CELL_SIZE_M
    dx[:, -1] = (elevation[:, -1] - elevation[:, -2]) / CELL_SIZE_M
    dy[0, :] = (elevation[1, :] - elevation[0, :]) / CELL_SIZE_M
    dy[-1, :] = (elevation[-1, :] - elevation[-2, :]) / CELL_SIZE_M
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def _weather_to_grid(weather):
    table = _table(weather)
    out = {name: np.full(GRID_SHAPE, np.nan) for name in ("wind", "temperature", "humidity")}
    if table is None:
        arr = np.asarray(weather, dtype=float)
        if arr.shape == GRID_SHAPE:
            out["temperature"] = arr
        elif arr.ndim == 3 and arr.shape[:2] == GRID_SHAPE:
            for i, name in enumerate(("wind", "temperature", "humidity")):
                if i < arr.shape[2]:
                    out[name] = arr[:, :, i]
        return out
    if {"row", "col"} <= set(table.columns):
        for _, row in table.iterrows():
            r, c = int(row["row"]), int(row["col"])
            if 0 <= r < 64 and 0 <= c < 64:
                out["wind"][r, c] = _clean(row.get("wind_speed", row.get("wind", np.nan)))
                out["temperature"][r, c] = _clean(row.get("temp_c", row.get("temperature", np.nan)))
                out["humidity"][r, c] = _clean(row.get("humidity_pct", row.get("humidity", np.nan)))
        return out
    if {"x_m", "y_m"} <= set(table.columns):
        yy, xx = np.mgrid[0:64, 0:64]
        xq, yq = xx * 100, yy * 100
        for name, source in (("wind", "wind_speed"), ("temperature", "temp_c"), ("humidity", "humidity_pct")):
            if source not in table.columns:
                continue
            valid = table[source].apply(_clean).notna()
            stations = table.loc[valid]
            if stations.empty:
                continue
            sx = stations["x_m"].to_numpy(float)
            sy = stations["y_m"].to_numpy(float)
            sv = np.array([_clean(v) for v in stations[source]], float)
            dist2 = (xq[..., None] - sx) ** 2 + (yq[..., None] - sy) ** 2
            nearest = np.argmin(dist2, axis=-1)
            out[name] = sv[nearest]
        return out
    # 64x64 named grids or arrays.
    for name, candidates in (
        ("wind", ("wind", "wind_speed")),
        ("temperature", ("temperature", "temp_c")),
        ("humidity", ("humidity", "humidity_pct")),
    ):
        for candidate in candidates:
            if candidate in table.columns and table[candidate].notna().sum() >= 4096:
                out[name] = table[candidate].to_numpy(float).reshape(GRID_SHAPE)
    return out


def _fill(grid, default):
    grid = np.asarray(grid, dtype=float)
    if grid.shape != GRID_SHAPE:
        grid = np.resize(grid, GRID_SHAPE)
    finite = np.isfinite(grid)
    if finite.any():
        fallback = np.nanmedian(grid)
    else:
        fallback = default
    grid = grid.copy()
    grid[~finite] = fallback
    return grid


def predict_risk(terrain, weather):
    """Return a 64x64 wildfire susceptibility map in [0, 1]."""
    tg = _terrain_to_grids(terrain)
    elevation = tg.get("elevation")
    if elevation is not None:
        elevation = _fill(elevation, 1500)
        slope = tg.get("slope")
        if slope is None:
            slope = _slope_from_elevation(elevation)
    else:
        slope = np.full(GRID_SHAPE, 0.0)
    fuel = _fill(tg.get("fuel", np.full(GRID_SHAPE, np.nan)), 0.5)
    moisture = _fill(tg.get("moisture", np.full(GRID_SHAPE, np.nan)), 0.25)
    wg = _weather_to_grid(weather)
    wind = _fill(wg["wind"], 5.0)
    temp = _fill(wg["temperature"], 20.0)
    humidity = _fill(wg["humidity"], 50.0)
    if np.nanmax(wind) > 80:
        wind = wind / 3.6  # accept km/h
    # Transparent additive model; monotonic features are scaled to [0,1].
    score = (
        0.30 * np.clip(fuel, 0, 1)
        + 0.18 * np.clip(slope / 45, 0, 1)
        + 0.16 * np.clip((temp - 0) / 50, 0, 1)
        + 0.16 * np.clip((100 - humidity) / 100, 0, 1)
        + 0.12 * np.clip(wind / 20, 0, 1)
        + 0.08 * (1 - np.clip(moisture, 0, 1))
    )
    return np.clip(score, 0, 1)


def estimate_sensor_reliability(packets, truth=None, scenario_id=None):
    table = _table(packets)
    if table is None:
        return {}
    table = table.copy()
    if scenario_id is not None and "scenario_id" in table:
        table = table[table.scenario_id == scenario_id]
    table["thermal_value"] = table["thermal_value"].apply(_clean) if "thermal_value" in table else np.nan
    reliability = {}
    for source, group in table.groupby("source_id"):
        finite = group["thermal_value"].dropna()
        quality = group["quality_hint"].apply(_clean).dropna() if "quality_hint" in group else pd.Series(dtype=float)
        agreement = float(quality.mean()) if not quality.empty else (0.5 if finite.empty else 0.8)
        reliability[source] = float(np.clip(agreement, 0, 1))
    return reliability


sensor_reliability_estimation = estimate_sensor_reliability


def detect_conflicting_observations(packets, available_step=None, scenario_id=None):
    table = _table(packets)
    if table is None:
        return pd.DataFrame()
    table = table.copy()
    if scenario_id is not None and "scenario_id" in table:
        table = table[table.scenario_id == scenario_id]
    if available_step is not None and "available_step" in table:
        table = table[pd.to_numeric(table.available_step, errors="coerce") <= available_step]
    if "thermal_unit" in table:
        pct = table["thermal_unit"].astype(str).str.lower().eq("pct")
        table.loc[pct, "thermal_value"] = pd.to_numeric(table.loc[pct, "thermal_value"], errors="coerce") / 100
    table["thermal_value"] = table["thermal_value"].apply(_clean)
    grouped = table.dropna(subset=["thermal_value"]).groupby(["cell_id", "event_step"])
    conflicts = []
    for (cell, step), group in grouped:
        sources = group["source_id"].nunique() if "source_id" in group else 1
        spread = float(group["thermal_value"].max() - group["thermal_value"].min())
        if sources > 1 and spread > 0.25:
            conflicts.append({"cell_id": cell, "event_step": step, "spread": spread,
                              "packet_count": len(group)})
    return pd.DataFrame(conflicts)


conflicting_observation_detection = detect_conflicting_observations


def reconstruct_hidden_fire_state(packets, cutoff_step, scenario_id=None, fire_grid=None):
    table = _table(packets)
    if table is None:
        state = np.zeros(GRID_SHAPE, dtype=np.int8) if fire_grid is None else np.asarray(fire_grid).copy()
        return state
    table = table.copy()
    if scenario_id is not None and "scenario_id" in table:
        table = table[table.scenario_id == scenario_id]
    if "available_step" in table:
        table = table[pd.to_numeric(table.available_step, errors="coerce") <= cutoff_step]
    state = np.zeros(GRID_SHAPE, dtype=np.int8) if fire_grid is None else np.asarray(fire_grid).copy()
    if "thermal_value" not in table:
        return state
    pct = table["thermal_unit"].astype(str).str.lower().eq("pct") if "thermal_unit" in table else False
    table["thermal_value"] = table["thermal_value"].apply(_clean)
    table.loc[pct, "thermal_value"] /= 100
    for _, row in table.iterrows():
        rc = _rows_cols(row.get("cell_id"))
        if rc is None or not np.isfinite(row["thermal_value"]):
            continue
        if row["thermal_value"] >= 0.55:
            state[rc] = 1
    return state


hidden_fire_state_reconstruction = reconstruct_hidden_fire_state


def cell_level_burning_probability(fire_grid, terrain=None, weather=None,
                                   thermal_packets=None, available_step=None, scenario_id=None):
    grid = np.asarray(fire_grid, dtype=float)
    if grid.shape != GRID_SHAPE:
        grid = np.resize(grid, GRID_SHAPE)
    probability = np.clip((grid == 1).astype(float), 0, 1)
    if terrain is not None:
        probability = np.maximum(probability, predict_risk(terrain, weather) * 0.35)
    if thermal_packets is not None:
        table = _table(thermal_packets)
        if table is not None:
            table = table.copy()
            if scenario_id is not None and "scenario_id" in table:
                table = table[table.scenario_id == scenario_id]
            if available_step is not None:
                table = table[pd.to_numeric(table.available_step, errors="coerce") <= available_step]
            for _, row in table.iterrows():
                rc = _rows_cols(row.get("cell_id"))
                value = _clean(row.get("thermal_value"))
                if rc is None or not np.isfinite(value):
                    continue
                if str(row.get("thermal_unit", "")).lower() == "pct":
                    value /= 100
                quality = _clean(row.get("quality_hint"))
                quality = 0.5 if not np.isfinite(quality) else np.clip(quality, 0, 1)
                probability[rc] = max(probability[rc], np.clip(value, 0, 1) * quality)
    return np.clip(probability, 0, 1)


predict_burning_probability = cell_level_burning_probability


def _spread_probability(fire_grid, terrain, weather, horizon_steps):
    active = np.asarray(fire_grid)
    if active.shape != GRID_SHAPE:
        active = np.resize(active, GRID_SHAPE)
    risk = predict_risk(terrain, weather)
    seed = (active == 1).astype(float)
    neighbour = np.zeros(GRID_SHAPE)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)):
        shifted = np.zeros(GRID_SHAPE)
        rs = slice(max(dr, 0), min(GRID_SHAPE[0], GRID_SHAPE[0] + dr))
        cs = slice(max(dc, 0), min(GRID_SHAPE[1], GRID_SHAPE[1] + dc))
        src_r = slice(max(-dr, 0), min(GRID_SHAPE[0], GRID_SHAPE[0] - dr))
        src_c = slice(max(-dc, 0), min(GRID_SHAPE[1], GRID_SHAPE[1] - dc))
        shifted[rs, cs] = seed[src_r, src_c]
        neighbour = np.maximum(neighbour, shifted)
    horizon_factor = 0.45 if horizon_steps <= 3 else 0.70
    return np.clip(neighbour * risk * horizon_factor, 0, 1)


def spread_probability_30(fire_grid, terrain, weather):
    return _spread_probability(fire_grid, terrain, weather, 3)


def spread_probability_60(fire_grid, terrain, weather):
    return _spread_probability(fire_grid, terrain, weather, 6)


# ---------------------------------------------------------------------------
# CAL01 data pipeline and calibrated model training
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = (
    "fuel_density", "fuel_moisture", "elevation",
    "slope_proxy", "thermal_mean", "thermal_weighted",
    "thermal_count", "thermal_source_count", "thermal_spread",
    "sensor_quality", "coverage", "conflict",
    "wind_speed", "wind_toward", "temperature", "humidity",
    "historical_ignition_prior",
)
PHASE10_FEATURE_COLUMNS = FEATURE_COLUMNS + (
    "thermal_packet_age", "thermal_change", "weather_change",
    "missing_thermal", "missing_weather", "active_neighbor_count",
    "high_thermal_neighbor_count", "local_thermal_intensity",
    "distance_to_thermal_m", "terrain_aspect_deg",
)


def _terrain_by_cell(terrain):
    """Aggregate duplicate terrain rows and derive slope from 100 m elevation grid."""
    table = _table(terrain)
    if table is None or "cell_id" not in table.columns:
        raise ValueError("terrain must contain cell_id")
    table = table.copy()
    numeric = [c for c in table.columns
               if c not in ("cell_id", "land_cover", "elevation_unit")]
    for column in numeric:
        table[column] = table[column].apply(_clean)

    def first_valid(group, column):
        values = group[column].dropna()
        return float(values.median()) if not values.empty else np.nan

    rows = {}
    numeric_medians = table.groupby("cell_id", sort=False)[
        [c for c in ("fuel_density", "fuel_moisture", "elevation", "x_m", "y_m")
         if c in table.columns]].median(numeric_only=True)
    land_cover = (table.groupby("cell_id", sort=False)["land_cover"]
                  .agg(lambda values: values.dropna().iloc[0]
                       if values.dropna().size else "")
                  if "land_cover" in table.columns else None)
    for cell in numeric_medians.index:
        rows[cell] = numeric_medians.loc[cell].to_dict()
        rows[cell]["land_cover"] = (
            land_cover.loc[cell] if land_cover is not None else "")
    result = pd.DataFrame.from_dict(rows, orient="index")

    elevation_grid = np.full(GRID_SHAPE, np.nan)
    for cell, location in result.iterrows():
        rc = _rows_cols(cell)
        if rc is not None:
            elevation_grid[rc] = _clean(location["elevation"])

    finite = np.isfinite(elevation_grid)
    if finite.any():
        yy, xx = np.mgrid[0:64, 0:64]
        known_y, known_x = np.where(finite)
        missing_y, missing_x = np.where(~finite)
        if len(missing_y):
            distance = (
                (missing_y[:, None] - known_y[None, :]) ** 2
                + (missing_x[:, None] - known_x[None, :]) ** 2
            )
            nearest = np.argmin(distance, axis=1)
            elevation_grid[missing_y, missing_x] = elevation_grid[
                known_y[nearest], known_x[nearest]]
    else:
        elevation_grid[:] = 1500.0

    dy, dx = np.gradient(elevation_grid, CELL_SIZE_M, CELL_SIZE_M)
    slope_grid = np.degrees(np.arctan(np.hypot(dx, dy)))
    aspect_grid = (np.degrees(np.arctan2(dy, dx)) + 180) % 360
    slope_values = {}
    aspect_values = {}
    for cell in result.index:
        rc = _rows_cols(cell)
        slope_values[cell] = float(slope_grid[rc]) if rc is not None else np.nan
        aspect_values[cell] = float(aspect_grid[rc]) if rc is not None else np.nan
    result["slope_deg"] = pd.Series(slope_values)
    result["aspect_deg"] = pd.Series(aspect_values)
    return result


def _normalize_thermal(table):
    table = table.copy()
    table["thermal_value"] = table["thermal_value"].apply(_clean)
    units = table["thermal_unit"].astype(str).str.lower() if "thermal_unit" in table else ""
    pct = units.str.contains("pct") if hasattr(units, "str") else pd.Series(False, index=table.index)
    table.loc[pct, "thermal_value"] = pd.to_numeric(
        table.loc[pct, "thermal_value"], errors="coerce") / 100.0
    table["thermal_value"] = table["thermal_value"].clip(0, 1)
    table["quality_hint"] = table["quality_hint"].apply(_clean) if "quality_hint" in table else 0.5
    table["quality_hint"] = table["quality_hint"].fillna(0.5).clip(0, 1)
    return table


def _weather_at_cutoff(weather_packets, scenario_id, cutoff_step, terrain,
                       terrain_index=None):
    packets = _table(weather_packets)
    if packets is None:
        return pd.DataFrame()
    packets = packets.copy()
    packets = packets[
        (packets["scenario_id"] == scenario_id)
        & (pd.to_numeric(packets["available_step"], errors="coerce") <= cutoff_step)
        & (pd.to_numeric(packets["event_step"], errors="coerce") <= cutoff_step)
    ]
    if packets.empty:
        return pd.DataFrame()

    terrain_index = terrain_index if terrain_index is not None else _terrain_by_cell(terrain)
    # Packet weather is station-centred; nearest station for each cell is used.
    sx = pd.to_numeric(packets["x_m"], errors="coerce").to_numpy(float)
    sy = pd.to_numeric(packets["y_m"], errors="coerce").to_numpy(float)
    for column in ("wind_speed", "wind_from_deg", "temp_c", "humidity_pct"):
        packets[column] = packets[column].apply(_clean)

    # Convert km/h to m/s when station values are clearly in km/h.
    if packets["wind_speed"].notna().any() and packets["wind_speed"].median() > 80:
        packets["wind_speed"] /= 3.6

    # Keep latest packet per station (event time, then arrival) to avoid leakage.
    packets = packets.sort_values(["station_id", "event_step", "available_step"])
    packets = packets.groupby("station_id", as_index=False).tail(1)
    stations_x = pd.to_numeric(packets["x_m"], errors="coerce").to_numpy(float)
    stations_y = pd.to_numeric(packets["y_m"], errors="coerce").to_numpy(float)

    cells = terrain_index.index.to_numpy()
    locations = terrain_index[["x_m", "y_m"]].to_numpy(float)
    finite_station = np.isfinite(stations_x) & np.isfinite(stations_y)
    rows = []
    if finite_station.any() and np.isfinite(locations).all(axis=1).any():
        station_points = np.column_stack(
            (stations_x[finite_station], stations_y[finite_station]))
        station_indices = np.flatnonzero(finite_station)
        valid_locations = np.isfinite(locations).all(axis=1)
        nearest_station = np.empty(len(cells), dtype=int)
        nearest_station[:] = -1
        if valid_locations.any():
            # Chunked to avoid a large full 4096 x station broadcast.
            for start in range(0, valid_locations.sum(), 512):
                valid_ids = np.flatnonzero(valid_locations)[start:start+512]
                distances = (
                    locations[valid_ids, None, 0] - station_points[None, :, 0]
                ) ** 2 + (
                    locations[valid_ids, None, 1] - station_points[None, :, 1]
                ) ** 2
                nearest_station[valid_ids] = station_indices[
                    np.argmin(distances, axis=1)]
    else:
        nearest_station = np.full(len(cells), -1, dtype=int)
    for i, cell in enumerate(cells):
        station_index = nearest_station[i]
        if station_index < 0:
            rows.append({"cell_id": cell, "wind_speed": np.nan,
                         "temperature": np.nan, "humidity": np.nan,
                         "wind_toward": np.nan})
            continue
        station = packets.iloc[station_index]
        rows.append({
            "cell_id": cell,
            "wind_speed": _clean(station["wind_speed"]),
            "temperature": _clean(station["temp_c"]),
            "humidity": _clean(station["humidity_pct"]),
            "wind_toward": _clean(station["wind_from_deg"]),
        })
    return pd.DataFrame(rows).set_index("cell_id")


def _historical_prior(historical_transitions):
    table = _table(historical_transitions)
    if table is None or "ignited_next_step" not in table.columns:
        return None
    table = table.copy()
    for column in ("fuel_density", "moisture", "slope_deg",
                   "wind_toward_target_ms", "distance_m"):
        if column in table:
            table[column] = table[column].apply(_clean)
    table["ignited_next_step"] = pd.to_numeric(
        table["ignited_next_step"], errors="coerce")
    table = table.dropna(subset=["ignited_next_step"])
    if table.empty:
        return None
    global_rate = float(table["ignited_next_step"].mean())
    columns = [c for c in ("fuel_density", "moisture", "slope_deg",
                           "wind_toward_target_ms", "distance_m")
               if c in table]
    binned = table.dropna(subset=[c for c in columns]).copy()
    widths = {
        "fuel_density": 0.1, "moisture": 0.1, "slope_deg": 10.0,
        "wind_toward_target_ms": 5.0, "distance_m": 100.0,
    }
    for column in columns:
        binned["_b_" + column] = (
            binned[column] / widths.get(column, 1.0)
        ).round().astype(int)
    bin_columns = ["_b_" + column for column in columns]
    lookup = binned.groupby(bin_columns)["ignited_next_step"].mean().to_dict()
    lookup_keys = list(lookup)
    cache = {}
    lookup_matrix = None
    lookup_nearest = None
    if lookup_keys:
        try:
            from sklearn.neighbors import NearestNeighbors
            lookup_matrix = np.asarray(lookup_keys, dtype=float)
            lookup_nearest = NearestNeighbors(
                n_neighbors=1, metric="manhattan", algorithm="ball_tree")
            lookup_nearest.fit(lookup_matrix)
        except Exception:
            lookup_matrix = None
            lookup_nearest = None

    def nearest_prior(row):
        key = tuple(
            int(round(_clean(row[column]) / widths.get(column, 1.0)))
            if np.isfinite(_clean(row[column])) else None
            for column in columns
        )
        if key in cache:
            return cache[key]
        if key in lookup:
            value = float(lookup[key])
        else:
            if (lookup_nearest is not None
                    and all(part is not None for part in key)):
                index = int(lookup_nearest.kneighbors(
                    np.asarray(key, dtype=float).reshape(1, -1),
                    return_distance=False)[0, 0])
                nearest_key = lookup_keys[index]
                value = float(lookup[nearest_key])
            else:
                value = global_rate
        cache[key] = value
        return value

    return nearest_prior, global_rate


def extract_checkpoint_features(
        scenario_id, cutoff_step, terrain, thermal_packets,
        weather_packets, sensor_sources=None, historical_transitions=None):
    """Extract 64x64 checkpoint features using only available observations.

    `available_step <= cutoff_step` is enforced.  `event_step <= cutoff_step`
    prevents future measurement-time packets even if arrival metadata is late.
    """
    cache_key = (
        str(scenario_id), int(cutoff_step),
        _cache_fingerprint(terrain),
        _cache_fingerprint(thermal_packets),
        _cache_fingerprint(weather_packets),
        _cache_fingerprint(historical_transitions),
    )
    if cache_key in _FEATURE_CACHE:
        return _FEATURE_CACHE[cache_key].copy(deep=True)

    terrain_index = _terrain_by_cell(terrain)
    weather = _weather_at_cutoff(
        weather_packets, scenario_id, cutoff_step, terrain,
        terrain_index=terrain_index)
    prior_weather_cutoff = max(0, int(cutoff_step) - 12)
    previous_weather = _weather_at_cutoff(
        weather_packets, scenario_id, prior_weather_cutoff, terrain,
        terrain_index=terrain_index)

    thermal = _table(thermal_packets)
    if thermal is None:
        thermal = pd.DataFrame(columns=["scenario_id", "available_step", "event_step"])
    thermal = thermal[
        (thermal["scenario_id"] == scenario_id)
        & (pd.to_numeric(thermal["available_step"], errors="coerce") <= cutoff_step)
        & (pd.to_numeric(thermal["event_step"], errors="coerce") <= cutoff_step)
    ].copy()
    thermal = _normalize_thermal(thermal)
    previous_cutoff = max(0, int(cutoff_step) - 12)
    previous_thermal = _table(thermal_packets)
    if previous_thermal is None:
        previous_thermal = pd.DataFrame(
            columns=["scenario_id", "available_step", "event_step"])
    previous_thermal = previous_thermal[
        (previous_thermal["scenario_id"] == scenario_id)
        & (pd.to_numeric(previous_thermal["available_step"], errors="coerce")
           <= previous_cutoff)
        & (pd.to_numeric(previous_thermal["event_step"], errors="coerce")
           <= previous_cutoff)
    ].copy()
    previous_thermal = _normalize_thermal(previous_thermal)
    previous_thermal_by_cell = {
        cell: group for cell, group in
        previous_thermal.groupby("cell_id", sort=False)
    }

    thermal_by_cell = {
        cell: group for cell, group in thermal.groupby("cell_id", sort=False)
    }
    thermal_grid = np.zeros(GRID_SHAPE)
    for cell, group in thermal_by_cell.items():
        rc = _rows_cols(cell)
        values = group["thermal_value"].dropna()
        if rc is not None and not values.empty:
            thermal_grid[rc] = float(values.mean())
    active_high = thermal_grid >= 0.55

    reliability = estimate_sensor_reliability(
        thermal, scenario_id=scenario_id)
    prior_lookup = None
    if historical_transitions is not None:
        prior_lookup = _historical_prior(historical_transitions)

    features = []
    for cell, row in terrain_index.iterrows():
        rc = _rows_cols(cell)
        if rc is None:
            continue
        observations = thermal_by_cell.get(cell, thermal.iloc[:0])
        values = observations["thermal_value"].dropna()
        qualities = observations["quality_hint"].dropna()
        if values.empty:
            mean = weighted = np.nan
            count = source_count = 0
            spread = conflict = np.nan
            sensor_quality = np.nan
        else:
            mean = float(values.mean())
            weights = observations.loc[values.index, "quality_hint"].to_numpy(float)
            weights = np.where(np.isfinite(weights) & (weights >= 0), weights, 0)
            weighted = (float(np.average(values.to_numpy(float), weights=weights))
                        if weights.sum() > 0 else mean)
            count = len(values)
            source_count = observations["source_id"].nunique() if "source_id" in observations else 0
            spread = float(values.max() - values.min())
            conflict = float(spread > 0.25)
            source_rel = [reliability.get(source, 0.5)
                          for source in observations["source_id"].dropna().unique()]
            sensor_quality = float(np.mean(source_rel)) if source_rel else float(qualities.mean())

        wr = weather.loc[cell] if cell in weather.index else None
        elevation = _clean(row.get("elevation"))
        elevation_grid = _fill(np.asarray([elevation]).reshape(1, 1), elevation if np.isfinite(elevation) else 1500)
        slope_proxy = _clean(row.get("slope_deg"))
        if not np.isfinite(slope_proxy):
            slope_proxy = np.nan
        prior_row = pd.Series({
            "fuel_density": _clean(row.get("fuel_density")),
            "moisture": _clean(row.get("fuel_moisture")),
            "slope_deg": slope_proxy,
            "wind_toward_target_ms": _clean(wr["wind_toward"]) if wr is not None else np.nan,
            "distance_m": 100.0,
        })
        prior = np.nan
        if prior_lookup is not None:
            prior = prior_lookup[0](prior_row)

        neighbor_cells = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                nr, nc = rc[0] + dr, rc[1] + dc
                if 0 <= nr < 64 and 0 <= nc < 64:
                    neighbor_cells.append((nr, nc))
        active_neighbor_count = sum(
            1 for nr, nc in neighbor_cells if active_high[nr, nc])
        high_thermal_neighbor_count = sum(
            1 for nr, nc in neighbor_cells
            if thermal_grid[nr, nc] >= 0.55)
        neighbor_intensity = (
            float(np.mean([thermal_grid[nr, nc] for nr, nc in neighbor_cells]))
            if neighbor_cells else 0.0)

        high_rows, high_cols = np.where(active_high)
        if len(high_rows):
            distance_to_thermal_m = float(100 * np.min(
                np.hypot(high_rows - rc[0], high_cols - rc[1])))
        else:
            distance_to_thermal_m = np.nan

        recent_event_steps = pd.to_numeric(
            observations["event_step"], errors="coerce").dropna()
        thermal_packet_age = (
            float(int(cutoff_step) - recent_event_steps.max())
            if not recent_event_steps.empty else np.nan)
        previous_observations = previous_thermal_by_cell.get(cell,
                                                             previous_thermal.iloc[:0])
        previous_values = previous_observations["thermal_value"].dropna()
        thermal_change = (
            float(mean - previous_values.mean())
            if values.size and not previous_values.empty else np.nan)

        wr_previous = (previous_weather.loc[cell]
                       if cell in previous_weather.index else None)
        weather_change = np.nan
        if wr is not None and wr_previous is not None:
            current = np.array([
                _clean(wr["wind_speed"]), _clean(wr["temperature"]),
                _clean(wr["humidity"])])
            previous = np.array([
                _clean(wr_previous["wind_speed"]),
                _clean(wr_previous["temperature"]),
                _clean(wr_previous["humidity"])])
            if np.isfinite(current).all() and np.isfinite(previous).all():
                weather_change = float(np.linalg.norm(current - previous))

        features.append({
            "scenario_id": scenario_id,
            "cutoff_step": int(cutoff_step),
            "cell_id": cell,
            "row": rc[0], "col": rc[1],
            "fuel_density": _clean(row.get("fuel_density")),
            "fuel_moisture": _clean(row.get("fuel_moisture")),
            "elevation": elevation,
            "slope_proxy": slope_proxy,
            "thermal_mean": mean,
            "thermal_weighted": weighted,
            "thermal_count": count,
            "thermal_source_count": source_count,
            "thermal_spread": spread,
            "sensor_quality": sensor_quality,
            "coverage": float(count > 0),
            "conflict": conflict,
            "wind_speed": _clean(wr["wind_speed"]) if wr is not None else np.nan,
            "wind_toward": _clean(wr["wind_toward"]) if wr is not None else np.nan,
            "temperature": _clean(wr["temperature"]) if wr is not None else np.nan,
            "humidity": _clean(wr["humidity"]) if wr is not None else np.nan,
            "historical_ignition_prior": prior,
            "thermal_packet_age": thermal_packet_age,
            "thermal_change": thermal_change,
            "weather_change": weather_change,
            "missing_thermal": float(values.empty),
            "missing_weather": float(
                wr is None or not np.isfinite(np.array([
                    _clean(wr["wind_speed"]), _clean(wr["temperature"]),
                    _clean(wr["humidity"])], dtype=float)).all()),
            "active_neighbor_count": float(active_neighbor_count),
            "high_thermal_neighbor_count": float(high_thermal_neighbor_count),
            "local_thermal_intensity": neighbor_intensity,
            "distance_to_thermal_m": distance_to_thermal_m,
            "terrain_aspect_deg": _clean(row.get("aspect_deg")),
        })
    result = pd.DataFrame(features)
    if len(_FEATURE_CACHE) >= 8:
        _FEATURE_CACHE.pop(next(iter(_FEATURE_CACHE)))
    _FEATURE_CACHE[cache_key] = result.copy(deep=True)
    return result


def select_calibration_thresholds(labels, probabilities):
    """Compare thresholds using calibration-checkpoint labels only."""
    from sklearn.metrics import (
        precision_recall_curve, precision_score, recall_score, f1_score,
        confusion_matrix,
    )

    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)

    candidates = {"0.5": 0.5}

    if len(thresholds):
        valid_precision = precision[:-1]
        valid_recall = recall[:-1]
        f1 = np.divide(
            2 * valid_precision * valid_recall,
            valid_precision + valid_recall,
            out=np.zeros_like(valid_precision),
            where=(valid_precision + valid_recall) > 0)
        f2 = np.divide(
            5 * valid_precision * valid_recall,
            4 * valid_precision + valid_recall,
            out=np.zeros_like(valid_precision),
            where=(4 * valid_precision + valid_recall) > 0)
        candidates["pr_optimal_f1"] = float(thresholds[int(np.argmax(f1))])
        candidates["pr_optimal_f2"] = float(thresholds[int(np.argmax(f2))])
        balanced = np.minimum(valid_precision, valid_recall)
        candidates["pr_precision_recall_balanced"] = float(
            thresholds[int(np.argmax(balanced))])
        eligible = np.flatnonzero(valid_recall >= 0.50)
        if len(eligible):
            candidates["pr_f1_recall50"] = float(
                thresholds[eligible[int(np.argmax(f1[eligible]))]])

    report = {}
    for name, threshold in candidates.items():
        predicted = (probabilities >= threshold).astype(int)
        report[name] = {
            "threshold": float(threshold),
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall": float(recall_score(labels, predicted, zero_division=0)),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
            "f2": float((5 * recall_score(labels, predicted, zero_division=0) *
                         precision_score(labels, predicted, zero_division=0)) /
                        (4 * precision_score(labels, predicted, zero_division=0) +
                         recall_score(labels, predicted, zero_division=0))
                        if (4 * precision_score(labels, predicted, zero_division=0) +
                            recall_score(labels, predicted, zero_division=0)) > 0 else 0),
            "confusion_matrix": confusion_matrix(labels, predicted).tolist(),
        }
    return candidates, report


def train_cal01_models(data_dir, random_state=42):
    """Train CAL01 models; checkpoint 42 is calibration-only and 54/66 are holdout."""
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, confusion_matrix,
            brier_score_loss,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.isotonic import IsotonicRegression
    except ImportError as exc:
        raise ImportError("scikit-learn is required: pip install scikit-learn") from exc

    import os
    data_dir = os.fspath(data_dir)
    truth = pd.read_csv(os.path.join(data_dir, "calibration_truth.csv"))
    truth = truth[truth["scenario_id"] == "CAL01"].copy()
    terrain = pd.read_csv(os.path.join(data_dir, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(data_dir, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(data_dir, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(data_dir, "historical_transitions.csv"))

    train_cutoffs = [18, 30]
    calibration_cutoffs = [42]
    holdout_cutoffs = [54, 66]

    def build(cutoffs):
        frames = []
        for cutoff in cutoffs:
            features = extract_checkpoint_features(
                "CAL01", cutoff, terrain, thermal, weather,
                historical_transitions=historical)
            labels = truth[truth["cutoff_step"] == cutoff][[
                "cell_id", "burning_now", "affected_now",
                "new_affected_3", "new_affected_6"]]
            frames.append(features.merge(labels, on="cell_id", how="inner"))
        return pd.concat(frames, ignore_index=True)

    train = build(train_cutoffs)
    calibration = build(calibration_cutoffs)
    test = build(holdout_cutoffs)
    targets = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")

    def positive_probability(model, frame):
        probabilities = model.predict_proba(frame[list(FEATURE_COLUMNS)])
        classes = list(model.named_steps["model"].classes_)
        index = classes.index(1) if 1 in classes else len(classes) - 1
        return probabilities[:, index]

    def fit_calibrator(method, raw, labels):
        if method == "sigmoid":
            model = LogisticRegression(max_iter=1000)
            model.fit(np.asarray(raw).reshape(-1, 1), labels)
            return model
        model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        model.fit(raw, labels)
        return model

    def apply_calibrator(method, calibrator, raw):
        if method == "sigmoid":
            return calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]
        return calibrator.predict(np.asarray(raw))

    models = {}
    calibrators = {}
    calibration_metrics = {}
    metrics = {}
    predictions = {}
    feature_importance = {}
    threshold_selection = {}
    old_threshold_metrics = {}
    for target in targets:
        y_train = train[target].astype(int)
        y_calibration = calibration[target].astype(int)
        y_test = test[target].astype(int)
        if y_train.nunique() < 2:
            continue

        alternative_configuration = target in ("burning_now", "affected_now")
        forest_configuration = (
            dict(n_estimators=300, max_depth=12, min_samples_leaf=5,
                 class_weight="balanced")
            if alternative_configuration else
            dict(n_estimators=150, max_depth=16, min_samples_leaf=3,
                 class_weight="balanced_subsample")
        )
        pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_jobs=-1, random_state=random_state, **forest_configuration)),
        ])
        pipeline.fit(train[list(FEATURE_COLUMNS)], y_train)
        raw_calibration = positive_probability(pipeline, calibration)

        candidates = {}
        if y_calibration.nunique() > 1:
            for method in ("sigmoid", "isotonic"):
                calibrator = fit_calibrator(method, raw_calibration, y_calibration)
                candidates[method] = apply_calibrator(method, calibrator, raw_calibration)
            selected = min(
                candidates,
                key=lambda method: brier_score_loss(y_calibration, candidates[method]))
        else:
            selected = "sigmoid"
        calibrator = fit_calibrator(selected, raw_calibration, y_calibration)
        calibrators[target] = {"method": selected, "calibrator": calibrator}
        if selected not in candidates:
            candidates[selected] = apply_calibrator(
                selected, calibrator, raw_calibration)
        raw_test = positive_probability(pipeline, test)
        probability = apply_calibrator(selected, calibrator, raw_test)
        calibrated_calibration = apply_calibrator(
            selected, calibrator, raw_calibration)
        threshold_candidates, threshold_report = select_calibration_thresholds(
            y_calibration, calibrated_calibration)
        final_threshold = threshold_candidates["pr_optimal_f2"]
        selected_threshold_name = "pr_optimal_f2"
        threshold_selection[target] = {
            "candidates": threshold_candidates,
            "calibration_report": threshold_report,
            "selected": selected_threshold_name,
            "selected_threshold": float(final_threshold),
        }

        def holdout_metrics(predicted):
            return {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision": float(precision_score(y_test, predicted, zero_division=0)),
            "recall": float(recall_score(y_test, predicted, zero_division=0)),
            "f1": float(f1_score(y_test, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probability))
            if y_test.nunique() > 1 else None,
            "pr_auc": float(average_precision_score(y_test, probability))
            if y_test.nunique() > 1 else None,
            "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
            "brier": float(brier_score_loss(y_test, probability)),
            "positive_fraction_train": float(y_train.mean()),
            "positive_fraction_calibration": float(y_calibration.mean()),
            "positive_fraction_test": float(y_test.mean()),
            "false_negatives": int(((y_test == 1) & (predicted == 0)).sum()),
            }

        old_threshold_metrics[target] = holdout_metrics(
            (probability >= 0.5).astype(int))
        predicted = (probability >= final_threshold).astype(int)
        metrics[target] = holdout_metrics(predicted)
        metrics[target]["threshold"] = float(final_threshold)
        metrics[target]["threshold_selection"] = selected_threshold_name
        old_threshold_metrics[target]["threshold"] = 0.5
        calibration_metrics[target] = {
            "method": selected,
            "brier": float(brier_score_loss(y_calibration,
                                             candidates[selected]))
            if y_calibration.nunique() > 0 else None,
        }
        models[target] = pipeline
        predictions[target] = probability
        importances = pipeline.named_steps["model"].feature_importances_
        feature_importance[target] = dict(sorted(
            zip(FEATURE_COLUMNS, (float(v) for v in importances)),
            key=lambda item: item[1], reverse=True))

    rule_probability = (
        0.45 * test["thermal_weighted"].fillna(0)
        + 0.25 * test["coverage"]
        + 0.15 * test["historical_ignition_prior"].fillna(
            test["historical_ignition_prior"].median())
        + 0.15 * test["fuel_density"].fillna(test["fuel_density"].median())
    ).clip(0, 1)
    rule_metrics = {}
    for target in targets:
        y_test = test[target].astype(int)
        predicted = (rule_probability >= 0.5).astype(int)
        rule_metrics[target] = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision": float(precision_score(y_test, predicted, zero_division=0)),
            "recall": float(recall_score(y_test, predicted, zero_division=0)),
            "f1": float(f1_score(y_test, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, rule_probability))
            if y_test.nunique() > 1 else None,
            "pr_auc": float(average_precision_score(y_test, rule_probability))
            if y_test.nunique() > 1 else None,
            "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        }

    return {
        "models": models,
        "calibrators": calibrators,
        "metrics": metrics,
        "old_0_5_metrics": old_threshold_metrics,
        "threshold_selection": threshold_selection,
        "calibration_metrics": calibration_metrics,
        "rule_metrics": rule_metrics,
        "model_configuration": {
            target: ("300-trees depth-12 leaf-5 balanced"
                     if target in ("burning_now", "affected_now")
                     else "150-trees depth-16 leaf-3 balanced-subsample")
            for target in targets
        },
        "train_cutoffs": train_cutoffs,
        "calibration_cutoffs": calibration_cutoffs,
        "holdout_cutoffs": holdout_cutoffs,
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_importance": feature_importance,
        "test_frame": test,
        "predictions": predictions,
    }


def predict_checkpoint_probability_maps(
        scenario_id, cutoff_step, terrain, thermal_packets, weather_packets,
        models, historical_transitions=None, calibrators=None):
    """Produce 64x64 maps for burning, affected and 30/60-minute new spread."""
    features = extract_checkpoint_features(
        scenario_id, cutoff_step, terrain, thermal_packets, weather_packets,
        historical_transitions=historical_transitions)

    def probability(target):
        model = models.get(target)
        if model is None:
            return np.zeros(GRID_SHAPE)
        imputer = model.named_steps.get("impute")
        fitted_columns = getattr(imputer, "feature_names_in_", None)
        prediction_columns = (list(fitted_columns)
                              if fitted_columns is not None
                              else list(FEATURE_COLUMNS))
        probabilities = model.predict_proba(features[prediction_columns])
        classes = list(model.named_steps["model"].classes_)
        index = classes.index(1) if 1 in classes else len(classes) - 1
        values = probabilities[:, index]
        calibration = (calibrators or {}).get(target)
        if calibration:
            calibrator = calibration["calibrator"]
            if calibration["method"] == "sigmoid":
                values = calibrator.predict_proba(
                    np.asarray(values).reshape(-1, 1))[:, 1]
            else:
                values = calibrator.predict(values)
        grid = np.zeros(GRID_SHAPE)
        for value, cell in zip(values, features["cell_id"]):
            rc = _rows_cols(cell)
            if rc is not None:
                grid[rc] = np.clip(value, 0, 1)
        return grid

    burning = probability("burning_now")
    affected = probability("affected_now")
    new_30 = probability("new_affected_3")
    new_60 = probability("new_affected_6")
    unaffected = np.clip(1 - affected, 0, 1)
    # A longer-horizon forecast must not assign lower new-spread probability
    # than an included shorter horizon.
    new_60 = np.maximum(new_60, new_30)
    new_30 = np.clip(new_30 * unaffected, 0, 1)
    new_60 = np.clip(new_60 * unaffected, 0, 1)
    return {
        "active_burning": burning,
        "cumulative_affected": affected,
        "new_spread_30": new_30,
        "new_spread_60": new_60,
    }


def train_phase10_experimental(data_dir, output_artifact=None, random_state=42):
    """Train a separate Phase 10 experimental pipeline; never overwrites baseline."""
    import os
    import joblib
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, brier_score_loss,
        confusion_matrix,
    )

    data_dir = os.fspath(data_dir)
    truth = pd.read_csv(os.path.join(data_dir, "calibration_truth.csv"))
    truth = truth[truth["scenario_id"] == "CAL01"].copy()
    terrain = pd.read_csv(os.path.join(data_dir, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(data_dir, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(data_dir, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(data_dir, "historical_transitions.csv"))

    def build(cutoff):
        features = extract_checkpoint_features(
            "CAL01", cutoff, terrain, thermal, weather,
            historical_transitions=historical)
        labels = truth[truth["cutoff_step"] == cutoff][[
            "cell_id", "burning_now", "affected_now",
            "new_affected_3", "new_affected_6"]]
        return features.merge(labels, on="cell_id", how="inner")

    train = pd.concat([build(18), build(30)], ignore_index=True)
    calibration = build(42)
    holdouts = {54: build(54), 66: build(66)}
    targets = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
    models = {}
    metrics = {}
    thresholds = {}
    for target in targets:
        pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300 if target in ("burning_now", "affected_now") else 150,
                max_depth=12 if target in ("burning_now", "affected_now") else 16,
                min_samples_leaf=5 if target in ("burning_now", "affected_now") else 3,
                class_weight="balanced",
                n_jobs=-1, random_state=random_state)),
        ])
        pipeline.fit(train[list(PHASE10_FEATURE_COLUMNS)],
                     train[target].astype(int))
        raw_calibration = pipeline.predict_proba(
            calibration[list(PHASE10_FEATURE_COLUMNS)])
        classes = list(pipeline.named_steps["model"].classes_)
        positive_index = classes.index(1)
        raw_calibration = raw_calibration[:, positive_index]
        candidates, report = select_calibration_thresholds(
            calibration[target].to_numpy(int), raw_calibration)
        threshold = candidates["pr_optimal_f2"]
        thresholds[target] = {
            "selected": "pr_optimal_f2",
            "threshold": float(threshold),
            "calibration_report": report,
        }
        models[target] = pipeline

        metrics[target] = {}
        for cutoff, frame in holdouts.items():
            probabilities = pipeline.predict_proba(
                frame[list(PHASE10_FEATURE_COLUMNS)])[:, positive_index]
            predicted = (probabilities >= threshold).astype(int)
            labels = frame[target].to_numpy(int)
            metrics[target][cutoff] = {
                "accuracy": float(accuracy_score(labels, predicted)),
                "precision": float(precision_score(labels, predicted, zero_division=0)),
                "recall": float(recall_score(labels, predicted, zero_division=0)),
                "f1": float(f1_score(labels, predicted, zero_division=0)),
                "f2": float(5 * recall_score(labels, predicted, zero_division=0)
                            * precision_score(labels, predicted, zero_division=0)
                            / max(4 * precision_score(labels, predicted, zero_division=0)
                                  + recall_score(labels, predicted, zero_division=0), 1e-12)),
                "roc_auc": float(roc_auc_score(labels, probabilities))
                if np.unique(labels).size > 1 else None,
                "pr_auc": float(average_precision_score(labels, probabilities)),
                "brier": float(brier_score_loss(labels, probabilities)),
                "confusion_matrix": confusion_matrix(labels, predicted).tolist(),
                "false_positive_count": int(confusion_matrix(labels, predicted)[0, 1]),
                "false_negative_count": int(confusion_matrix(labels, predicted)[1, 0]),
            }

    result = {
        "models": models,
        "feature_columns": list(PHASE10_FEATURE_COLUMNS),
        "train_cutoffs": [18, 30],
        "calibration_cutoffs": [42],
        "holdout_cutoffs": [54, 66],
        "thresholds": thresholds,
        "metrics": metrics,
    }
    if output_artifact:
        os.makedirs(os.path.dirname(os.path.abspath(output_artifact)), exist_ok=True)
        joblib.dump(result, output_artifact)
    return result


def infer_blind_scenarios(data_dir, trained, output_csv=None):
    """Infer BLIND01/BLIND02 at supplied checkpoints and optionally export CSV."""
    import os
    data_dir = os.path.abspath(os.fspath(data_dir))
    terrain = pd.read_csv(os.path.join(data_dir, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(data_dir, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(data_dir, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(data_dir, "historical_transitions.csv"))
    checkpoints = pd.read_csv(os.path.join(data_dir, "checkpoints.csv"))
    catalog = pd.read_csv(os.path.join(data_dir, "scenario_catalog.csv"))

    blind_scenarios = catalog.loc[
        catalog["split"].str.lower().eq("blind"), "scenario_id"].tolist()
    records = []
    maps = {}
    for scenario_id in blind_scenarios:
        scenario_checkpoints = checkpoints[
            checkpoints["scenario_id"] == scenario_id]
        maps[scenario_id] = {}
        for cutoff in sorted(scenario_checkpoints["cutoff_step"].unique()):
            checkpoint_maps = predict_checkpoint_probability_maps(
                scenario_id, int(cutoff), terrain, thermal, weather,
                trained["models"], historical_transitions=historical,
                calibrators=trained.get("calibrators"))
            maps[scenario_id][int(cutoff)] = checkpoint_maps
            for rc in range(64):
                for col in range(64):
                    cell_id = f"C{rc * 64 + col:04d}"
                    records.append({
                        "scenario_id": scenario_id,
                        "cutoff_step": int(cutoff),
                        "cell_id": cell_id,
                        "burning_probability": float(
                            np.clip(checkpoint_maps["active_burning"][rc, col], 0, 1)),
                        "affected_probability": float(
                            np.clip(checkpoint_maps["cumulative_affected"][rc, col], 0, 1)),
                        "new_affected_30_probability": float(
                            np.clip(checkpoint_maps["new_spread_30"][rc, col], 0, 1)),
                        "new_affected_60_probability": float(
                            np.clip(checkpoint_maps["new_spread_60"][rc, col], 0, 1)),
                    })
    export = pd.DataFrame(records)
    if output_csv is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        export.to_csv(output_csv, index=False)
    return export, maps

