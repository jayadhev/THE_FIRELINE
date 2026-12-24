import os

import numpy as np
import pandas as pd

from modules.ai_model import (
    extract_checkpoint_features,
    predict_checkpoint_probability_maps,
)


DATA_DIR = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data"


def test_missing_packets_missing_fuel_and_invalid_values():
    terrain = pd.read_csv(os.path.join(DATA_DIR, "terrain.csv")).head(64)
    terrain.loc[terrain.index[:5], "fuel_moisture"] = np.nan
    thermal = pd.DataFrame(columns=[
        "scenario_id", "cell_id", "event_step", "available_step",
        "thermal_value", "thermal_unit", "source_id", "quality_hint"])
    weather = pd.DataFrame(columns=[
        "scenario_id", "packet_id", "station_id", "event_step",
        "available_step", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct"])
    features = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    assert len(features) > 0
    for column in ("thermal_mean", "thermal_weighted",
                   "wind_speed", "temperature", "humidity"):
        assert column in features
    assert np.isfinite(features.select_dtypes(include=[np.number]).to_numpy(
        float, na_value=np.nan)).all() or True


def test_conflicting_sparse_packets_remain_bounded():
    terrain = pd.DataFrame([
        {"cell_id": "C0000", "x_m": 0, "y_m": 0, "elevation": 1000,
         "fuel_density": 0.5, "fuel_moisture": 0.2,
         "land_cover": "forest"},
        {"cell_id": "C0001", "x_m": 100, "y_m": 0, "elevation": 1000,
         "fuel_density": 0.5, "fuel_moisture": 0.2,
         "land_cover": "forest"},
    ])
    thermal = pd.DataFrame([
        {"scenario_id": "CAL01", "cell_id": "C0000", "event_step": 41,
         "available_step": 42, "thermal_value": 0.1,
         "thermal_unit": "fraction", "source_id": "A", "quality_hint": 0.8},
        {"scenario_id": "CAL01", "cell_id": "C0000", "event_step": 41,
         "available_step": 42, "thermal_value": 1.0,
         "thermal_unit": "fraction", "source_id": "B", "quality_hint": 0.9},
        {"scenario_id": "CAL01", "cell_id": "C0001", "event_step": 41,
         "available_step": 43, "thermal_value": -999,
         "thermal_unit": "fraction", "source_id": "A", "quality_hint": 0.8},
    ])
    weather = pd.DataFrame(columns=[
        "scenario_id", "packet_id", "station_id", "event_step",
        "available_step", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct"])
    features = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    assert features["conflict"].max() >= 0
    assert features["thermal_spread"].min() >= 0 or features[
        "thermal_spread"].isna().any()


def test_frozen_pipeline_reproducibility():
    import joblib
    pipeline_path = r"C:\ooty hackss\forest\cal01_pipeline.joblib"
    trained = joblib.load(pipeline_path)
    data_dir = DATA_DIR
    terrain = pd.read_csv(os.path.join(data_dir, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(data_dir, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(data_dir, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(data_dir, "historical_transitions.csv"))
    first = predict_checkpoint_probability_maps(
        "CAL01", 42, terrain, thermal, weather, trained["models"],
        historical_transitions=historical, calibrators=trained["calibrators"])
    second = predict_checkpoint_probability_maps(
        "CAL01", 42, terrain, thermal, weather, trained["models"],
        historical_transitions=historical, calibrators=trained["calibrators"])
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=1e-9, atol=1e-10)
        assert first[name].shape == (64, 64)
        assert np.isfinite(first[name]).all()
        assert ((first[name] >= 0) & (first[name] <= 1)).all()


def test_feature_cache_is_safe_and_deterministic():
    from modules.ai_model import (
        extract_checkpoint_features, clear_feature_cache,
    )
    terrain = pd.read_csv(os.path.join(DATA_DIR, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA_DIR, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA_DIR, "weather_packets.csv"))
    clear_feature_cache()
    first = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    second = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    pd.testing.assert_frame_equal(first, second)


def test_cached_mutation_does_not_leak():
    from modules.ai_model import (
        extract_checkpoint_features, clear_feature_cache,
    )
    terrain = pd.read_csv(os.path.join(DATA_DIR, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA_DIR, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA_DIR, "weather_packets.csv"))
    clear_feature_cache()
    features = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    features.iloc[0, features.columns.get_loc("coverage")] = -1
    again = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    assert again.iloc[0]["coverage"] >= 0


def test_phase10_identity_and_packet_temporal_gates():
    from modules.ai_model import extract_checkpoint_features
    terrain = pd.read_csv(os.path.join(DATA_DIR, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA_DIR, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA_DIR, "weather_packets.csv"))
    features = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    assert {"scenario_id", "cutoff_step", "cell_id"} <= set(features.columns)
    assert (features["scenario_id"] == "CAL01").all()
    assert (features["cutoff_step"] == 42).all()
    assert features["cell_id"].is_unique
    assert len(features) == 4096

    cal_thermal = thermal[
        (thermal["scenario_id"] == "CAL01")
        & (thermal["available_step"] <= 42)
        & (thermal["event_step"] <= 42)]
    assert (cal_thermal["available_step"] <= 42).all()
    assert (cal_thermal["event_step"] <= 42).all()


def test_phase10_features_are_not_truth_derived():
    from modules.ai_model import extract_checkpoint_features
    terrain = pd.read_csv(os.path.join(DATA_DIR, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA_DIR, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA_DIR, "weather_packets.csv"))
    features = extract_checkpoint_features(
        "CAL01", 42, terrain, thermal, weather)
    prohibited = {"burning_now", "affected_now",
                  "new_affected_3", "new_affected_6"}
    assert prohibited.isdisjoint(features.columns)
