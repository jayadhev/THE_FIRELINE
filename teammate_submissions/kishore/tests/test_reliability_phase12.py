import numpy as np
import pandas as pd

from modules.reliability import (
    combine_uncertainty, distribution_shift_score, input_quality_report,
    normalize_thermal_values, normalize_wind_speeds,
)


def test_thermal_and_wind_unit_normalization():
    thermal = normalize_thermal_values(
        [50, 101, 0.5, 1.1, -1],
        ["pct", "pct", "fraction", "fraction", "fraction"])
    assert np.isclose(thermal.iloc[0], 0.5)
    assert np.isnan(thermal.iloc[1])
    assert np.isclose(thermal.iloc[2], 0.5)
    assert np.isnan(thermal.iloc[3])
    wind = normalize_wind_speeds([36, 10, 400, -1],
                                  ["km/h", "m/s", "m/s", "km/h"])
    assert np.isclose(wind.iloc[0], 10)
    assert np.isclose(wind.iloc[1], 10)
    assert np.isnan(wind.iloc[2])
    assert np.isnan(wind.iloc[3])


def test_missing_packets_and_cutoff_fail_safely():
    report = input_quality_report(pd.DataFrame(), pd.DataFrame(), cutoff_step=42)
    assert report["confidence"] == "low"
    probability = np.full((64, 64), 0.8)
    adjusted = combine_uncertainty(probability, report)
    assert adjusted.shape == (64, 64)
    assert np.isfinite(adjusted).all()
    assert ((adjusted >= 0) & (adjusted <= 1)).all()
    assert np.isclose(adjusted.mean(), 0.575)


def test_uncertainty_and_invalid_probability():
    report = input_quality_report(
        pd.DataFrame({"thermal_value": [0.2, 0.3]}),
        pd.DataFrame({"wind_speed": [10.0, np.nan]}),
        cutoff_step=42)
    assert report["confidence"] in ("low", "medium", "normal")
    try:
        combine_uncertainty(np.full((64, 64), 2), report)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range probabilities must fail")


def test_distribution_shift_score():
    reference = pd.DataFrame({"wind": [10.0, 11.0, 9.0],
                              "temperature": [20.0, 21.0, 19.0]})
    current = pd.DataFrame({"wind": [30.0, 31.0, 29.0],
                            "temperature": [20.0, 21.0, 19.0]})
    result = distribution_shift_score(reference, current)
    assert result["column_scores"]["wind"] > 1
    assert result["column_scores"]["temperature"] == 0


def test_stale_and_conflict_diagnostics():
    from modules.reliability import stale_observation_report, conflict_diagnostic
    packets = pd.DataFrame({
        "cell_id": ["C0000", "C0000", "C0001"],
        "source_id": ["A", "B", "A"],
        "event_step": [40, 40, 41],
        "available_step": [42, 42, 42],
        "thermal_value": [0.1, 0.9, 0.2],
    })
    stale = stale_observation_report(packets, 42)
    assert stale["packet_count"] == 3
    conflict = conflict_diagnostic(packets)
    assert conflict["conflicting_cells"] >= 1


def test_spatial_postprocess_preserves_raw_and_bounds():
    from modules.visualization import spatial_probability_postprocess
    raw = np.zeros((64, 64))
    raw[32, 32] = 0.9
    unchanged = spatial_probability_postprocess(raw, "none")
    np.testing.assert_array_equal(raw, unchanged)
    processed = spatial_probability_postprocess(raw, "neighbor_majority")
    assert processed.shape == (64,64)
    assert ((processed >= 0) & (processed <= 1)).all()
