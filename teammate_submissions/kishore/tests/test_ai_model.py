import numpy as np
import pandas as pd
import inspect

from modules.ai_model import (
    predict_risk,
    detect_conflicting_observations,
    reconstruct_hidden_fire_state,
    extract_checkpoint_features,
)


def test_risk_shape_and_range():
    terrain = pd.DataFrame({
        "cell_id": [f"C{i:04d}" for i in range(4096)],
        "elevation": np.arange(4096),
        "fuel_density": np.linspace(0.1, 0.9, 4096),
        "fuel_moisture": np.full(4096, 0.2),
    })
    weather = pd.DataFrame({
        "x_m": np.tile(np.arange(0, 6400, 100), 64),
        "y_m": np.repeat(np.arange(0, 6400, 100), 64),
        "wind_speed": np.full(4096, 10),
        "temp_c": np.full(4096, 25),
        "humidity_pct": np.full(4096, 40),
    })
    risk = predict_risk(terrain, weather)
    assert risk.shape == (64, 64)
    assert risk.min() >= 0 and risk.max() <= 1


def test_missing_and_conflict_packet_availability():
    packets = pd.DataFrame([
        {"cell_id": "C0000", "event_step": 17, "available_step": 18,
         "thermal_value": 0.1, "thermal_unit": "fraction", "source_id": "A",
         "quality_hint": 0.8},
        {"cell_id": "C0000", "event_step": 17, "available_step": 18,
         "thermal_value": 0.9, "thermal_unit": "fraction", "source_id": "B",
         "quality_hint": 0.8},
        {"cell_id": "C0001", "event_step": 17, "available_step": 30,
         "thermal_value": 1.0, "thermal_unit": "fraction", "source_id": "A",
         "quality_hint": 0.8},
    ])
    assert len(detect_conflicting_observations(packets, available_step=18)) == 1
    state = reconstruct_hidden_fire_state(packets, 18)
    assert state.shape == (64, 64)


def test_checkpoint_feature_extraction_respects_arrival_and_duplicates():
    terrain = pd.DataFrame([
        {
            "cell_id": "C0000", "x_m": 0, "y_m": 0,
            "elevation": 1000, "fuel_density": 0.5,
            "fuel_moisture": 0.2, "land_cover": "forest",
        },
        {
            "cell_id": "C0000", "x_m": 0, "y_m": 0,
            "elevation": 1000, "fuel_density": 0.5,
            "fuel_moisture": 0.2, "land_cover": "forest",
        },
    ])
    thermal = pd.DataFrame([
        {"scenario_id": "CAL01", "cell_id": "C0000", "event_step": 17,
         "available_step": 18, "thermal_value": 50,
         "thermal_unit": "pct", "source_id": "A", "quality_hint": 0.8},
        {"scenario_id": "CAL01", "cell_id": "C0000", "event_step": 17,
         "available_step": 19, "thermal_value": 0.9,
         "thermal_unit": "fraction", "source_id": "B", "quality_hint": 0.9},
    ])
    weather = pd.DataFrame(columns=[
        "scenario_id", "packet_id", "station_id", "event_step",
        "available_step", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct"])
    features = extract_checkpoint_features(
        "CAL01", 18, terrain, thermal, weather)
    assert features.loc[features.cell_id == "C0000", "thermal_mean"].iloc[0] == 0.5
    assert features.loc[features.cell_id == "C0000", "coverage"].iloc[0] == 1


def test_checkpoint_feature_extraction_excludes_future_arrival():
    terrain = pd.DataFrame([
        {"cell_id": "C0000", "x_m": 0, "y_m": 0, "elevation": 1000,
         "fuel_density": 0.5, "fuel_moisture": 0.2, "land_cover": "forest"}
    ])
    thermal = pd.DataFrame([
        {"scenario_id": "CAL01", "cell_id": "C0000", "event_step": 17,
         "available_step": 19, "thermal_value": 0.9,
         "thermal_unit": "fraction", "source_id": "A", "quality_hint": 0.9}
    ])
    weather = pd.DataFrame(columns=[
        "scenario_id", "packet_id", "station_id", "event_step",
        "available_step", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct"])
    features = extract_checkpoint_features(
        "CAL01", 18, terrain, thermal, weather)
    assert features.iloc[0]["coverage"] == 0
    assert np.isnan(features.iloc[0]["thermal_mean"])


def test_feature_extraction_is_deterministic_and_training_holdout_disjoint():
    terrain = pd.DataFrame([
        {"cell_id": "C0000", "x_m": 0, "y_m": 0, "elevation": 1000,
         "fuel_density": 0.5, "fuel_moisture": 0.2, "land_cover": "forest"}
    ])
    thermal = pd.DataFrame(columns=[
        "scenario_id", "cell_id", "event_step", "available_step",
        "thermal_value", "thermal_unit", "source_id", "quality_hint"])
    weather = pd.DataFrame(columns=[
        "scenario_id", "packet_id", "station_id", "event_step",
        "available_step", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct"])
    first = extract_checkpoint_features(
        "CAL01", 18, terrain, thermal, weather)
    second = extract_checkpoint_features(
        "CAL01", 18, terrain, thermal, weather)
    pd.testing.assert_frame_equal(first, second)

    from modules.ai_model import train_cal01_models
    source = inspect.getsource(train_cal01_models)
    assert "train_cutoffs = [18, 30]" in source
    assert "calibration_cutoffs = [42]" in source
    assert "[54, 66]" in source
    assert "BLIND01.csv" not in source and "BLIND02.csv" not in source


def test_slope_is_derived_from_100m_elevation_grid():
    terrain = pd.DataFrame([
        {"cell_id": f"C{i:04d}", "x_m": (i % 64) * 100,
         "y_m": (i // 64) * 100,
         "elevation": 1000 + (i // 64) * 100,
         "fuel_density": 0.5, "fuel_moisture": 0.2,
         "land_cover": "forest"}
        for i in range(4096)
    ])
    terrain.loc[terrain.cell_id == "C0001", "elevation"] = np.nan
    features = extract_checkpoint_features(
        "CAL01", 18, terrain,
        pd.DataFrame(columns=["scenario_id", "cell_id", "event_step",
                              "available_step", "thermal_value", "thermal_unit",
                              "source_id", "quality_hint"]),
        pd.DataFrame(columns=["scenario_id", "packet_id", "station_id",
                              "event_step", "available_step", "x_m", "y_m",
                              "wind_speed", "speed_unit", "wind_from_deg",
                              "temp_c", "humidity_pct"]))
    assert "slope_proxy" in features
    assert features["slope_proxy"].notna().all()
    assert features["slope_proxy"].max() > 0


def test_blind_export_shape_duplicates_ranges_and_checkpoints(monkeypatch, tmp_path):
    import modules.ai_model as ai
    data_dir = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data"
    catalog = pd.read_csv(data_dir + "\\scenario_catalog.csv")
    checkpoints = pd.read_csv(data_dir + "\\checkpoints.csv")

    def fake_maps(scenario_id, cutoff_step, *args, **kwargs):
        return {
            "active_burning": np.full((64, 64), 0.25),
            "cumulative_affected": np.full((64, 64), 0.40),
            "new_spread_30": np.full((64, 64), 0.10),
            "new_spread_60": np.full((64, 64), 0.20),
        }

    monkeypatch.setattr(ai, "predict_checkpoint_probability_maps", fake_maps)
    trained = {"models": {}, "calibrators": {}}
    export, maps = ai.infer_blind_scenarios(
        data_dir, trained, str(tmp_path / "blind.csv"))
    expected_scenarios = catalog[catalog.split.str.lower() == "blind"].scenario_id.tolist()
    expected_rows = 4096 * len(checkpoints[
        checkpoints.scenario_id.isin(expected_scenarios)])
    assert len(export) == expected_rows
    assert not export.duplicated(["scenario_id", "cutoff_step", "cell_id"]).any()
    assert export.groupby(["scenario_id", "cutoff_step"]).size().eq(4096).all()
    probability_columns = [
        "burning_probability", "affected_probability",
        "new_affected_30_probability", "new_affected_60_probability"]
    assert export[probability_columns].min().min() >= 0
    assert export[probability_columns].max().max() <= 1
    assert set(maps) == set(expected_scenarios)


def test_cal01_calibration_and_holdout_are_separated():
    from modules.ai_model import train_cal01_models
    data_dir = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data"
    trained = train_cal01_models(data_dir)
    assert trained["train_cutoffs"] == [18, 30]
    assert trained["calibration_cutoffs"] == [42]
    assert trained["holdout_cutoffs"] == [54, 66]
    assert set(trained["calibrators"]).issubset(set(trained["metrics"]))
    for target, metrics in trained["metrics"].items():
        assert 0 <= metrics["brier"] <= 1
        assert metrics["false_negatives"] >= 0


def test_threshold_selection_uses_given_labels_only_and_is_finite():
    from modules.ai_model import select_calibration_thresholds
    labels = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.4, 0.8, 0.9])
    candidates, report = select_calibration_thresholds(labels, probabilities)
    assert set(candidates) >= {"0.5", "pr_optimal_f1", "pr_optimal_f2",
                               "pr_precision_recall_balanced"}
    for name, values in report.items():
        assert 0 <= values["precision"] <= 1
        assert 0 <= values["recall"] <= 1
        assert len(values["confusion_matrix"]) == 2


def test_new_forecast_targets_do_not_overlap_affected():
    data_dir = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data"
    truth = pd.read_csv(data_dir + "\\calibration_truth.csv")
    truth = truth[truth.scenario_id == "CAL01"]
    assert not ((truth.new_affected_3 == 1) & (truth.affected_now == 1)).any()
    assert not ((truth.new_affected_6 == 1) & (truth.affected_now == 1)).any()


def test_probability_threshold_selection_and_rare_positives_are_bounded():
    from modules.ai_model import select_calibration_thresholds
    labels = np.array([0] * 95 + [1] * 5)
    probabilities = np.linspace(0.01, 0.99, 100)
    candidates, report = select_calibration_thresholds(labels, probabilities)
    assert "pr_optimal_f2" in candidates
    assert "pr_f1_recall50" in candidates
    for result in report.values():
        assert 0 <= result["precision"] <= 1
        assert 0 <= result["recall"] <= 1
        assert 0 <= result["f1"] <= 1


def test_forecast_horizon_consistency_helper():
    data_dir = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data"
    truth = pd.read_csv(data_dir + "\\calibration_truth.csv")
    truth = truth[truth.scenario_id == "CAL01"]
    assert not ((truth.new_affected_3 == 1) & (truth.affected_now == 1)).any()
    assert not ((truth.new_affected_6 == 1) & (truth.affected_now == 1)).any()


def test_visualization_dependency_and_probability_map(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from modules.visualization import plot_probability_maps

    maps = {
        "active_burning": np.full((64, 64), 0.2),
        "cumulative_affected": np.full((64, 64), 0.3),
        "new_spread_30": np.full((64, 64), 0.1),
        "new_spread_60": np.full((64, 64), 0.15),
    }
    plot_probability_maps(maps, str(tmp_path), "CAL01", 42)
    assert (tmp_path / "CAL01_42_probability_maps.png").exists()


def test_risk_classification_boundaries():
    from modules.visualization import classify_risk
    probabilities = np.array([[0.299, 0.300], [0.599, 0.600]])
    categories = classify_risk(probabilities)
    assert categories.tolist() == [[0, 1], [1, 2]]


def test_spatial_ground_truth_alignment(tmp_path):
    from modules.visualization import plot_cal01_spatial_comparison
    data_dir = r"C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data"
    truth = pd.read_csv(data_dir + "\\calibration_truth.csv")
    truth = truth[truth.scenario_id == "CAL01"]
    predictions = {}
    for cutoff in (54, 66):
        predictions[cutoff] = {
            "active_burning": np.full((64, 64), 0.25),
            "cumulative_affected": np.full((64, 64), 0.40),
            "new_spread_30": np.full((64, 64), 0.10),
            "new_spread_60": np.full((64, 64), 0.20),
        }
    plot_cal01_spatial_comparison(truth, predictions, str(tmp_path))
    assert (tmp_path / "CAL01_54_spatial_comparison.png").exists()
    assert (tmp_path / "CAL01_66_spatial_comparison.png").exists()

