import os

import numpy as np
import pandas as pd


PROJECT = r"C:\ooty hackss\forest"


def test_advanced_weather_unit_normalization():
    from phase10_advanced import normalize_weather_packets
    packets = pd.DataFrame({
        "wind_speed": [36.0, 10.0, 400.0, -999.0],
        "speed_unit": ["km/h", "m/s", "m/s", "km/h"],
        "wind_from_deg": [90.0, 400.0, 180.0, -999.0],
        "temp_c": [25.0, 100.0, 20.0, -999.0],
        "humidity_pct": [50.0, 120.0, 40.0, -999.0],
    })
    normalized = normalize_weather_packets(packets)
    assert np.isclose(normalized["wind_speed_mps"].iloc[0], 10.0)
    assert np.isclose(normalized["wind_speed_mps"].iloc[1], 10.0)
    assert np.isnan(normalized["wind_speed_mps"].iloc[2])
    assert np.isnan(normalized["wind_speed_mps"].iloc[3])
    assert np.isnan(normalized["wind_from_deg"].iloc[1])
    assert np.isnan(normalized["temp_c"].iloc[1])
    assert np.isnan(normalized["humidity_pct"].iloc[1])


def test_advanced_thermal_unit_normalization():
    from phase10_advanced import clean_thermal
    packets = pd.DataFrame({
        "scenario_id": ["CAL01"] * 4,
        "cell_id": ["C0000"] * 4,
        "event_step": [41] * 4,
        "available_step": [42] * 4,
        "thermal_value": [50.0, 101.0, 0.5, 1.1],
        "thermal_unit": ["pct", "pct", "fraction", "fraction"],
        "quality_hint": [0.8] * 4,
        "cutoff": [42] * 4,
    })
    normalized = clean_thermal(packets)
    assert np.isclose(normalized["thermal_value"].iloc[0], 0.5)
    assert normalized["thermal_value"].isna().sum() >= 2


def test_advanced_artifact_is_separate_and_probabilities_bounded():
    import joblib
    path = os.path.join(PROJECT, "phase10_advanced.joblib")
    assert os.path.exists(path)
    artifact = joblib.load(path)
    assert "models" in artifact and "calibrators" in artifact
    for target, model_results in artifact["results"].items():
        for model_name, result in model_results.items():
            assert 0 <= result["threshold"] <= 1
            for cutoff in (54, 66):
                metrics = result["checkpoints"][cutoff]
                assert 0 <= metrics["precision"] <= 1
                assert 0 <= metrics["recall"] <= 1


def test_phase11_target_audit_no_blind_labels_and_one_labelled_scenario():
    import json
    import phase11_audit
    report = phase11_audit.audit()
    assert report["labelled_scenarios_with_truth"] == ["CAL01"]
    assert not report["independent_labelled_scenarios_available"]
    audit_path = os.path.join(PROJECT, "phase11_target_audit.json")
    assert os.path.exists(audit_path)
    with open(audit_path, encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["blind_labels_not_read"]
