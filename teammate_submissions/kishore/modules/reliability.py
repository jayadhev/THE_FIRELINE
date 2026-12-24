"""Input validation, unit normalization and uncertainty helpers.

This module is intentionally independent from the frozen prediction pipelines.
It does not infer unavailable rainfall or fabricate sensor metadata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


THERMAL_UNITS = {"fraction", "pct"}
KNOWN_WIND_UNITS = {"km/h", "m/s", "m_per_s"}


def normalize_thermal_values(values, units):
    values = pd.to_numeric(pd.Series(values), errors="coerce")
    units = pd.Series(units).astype(str).str.lower()
    normalized = pd.Series(np.nan, index=values.index, dtype=float)
    pct = units.str.contains("pct", na=False)
    fraction = units.str.contains("fraction", na=False)
    normalized.loc[pct] = values.loc[pct] / 100.0
    normalized.loc[pct & ((values < 0) | (values > 100))] = np.nan
    normalized.loc[fraction] = values.loc[fraction]
    normalized.loc[fraction & ((values < 0) | (values > 1))] = np.nan
    return normalized


def normalize_wind_speeds(values, units):
    values = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    units = pd.Series(units).astype(str).str.lower()
    normalized = values.copy().astype(float)
    kmh = units.str.contains("km/h|kmh|km", regex=True, na=False)
    normalized.loc[kmh] = values.loc[kmh] / 3.6
    mps = units.str.contains(r"m/s|m_per_s", regex=True, na=False)
    normalized.loc[~(kmh | mps)] = np.nan
    normalized[(normalized < 0) | (normalized > 60)] = np.nan
    return normalized


def sensor_packet_quality(packet_frame):
    if packet_frame is None:
        return {
            "packet_count": 0, "valid_fraction": 0.0,
            "missing_fraction": 1.0, "quality": "insufficient",
        }
    frame = packet_frame
    count = len(frame)
    if count == 0:
        return {
            "packet_count": 0, "valid_fraction": 0.0,
            "missing_fraction": 1.0, "quality": "insufficient",
        }
    value_columns = [c for c in ("thermal_value", "wind_speed",
                                 "temp_c", "humidity_pct")
                     if c in frame.columns]
    if not value_columns:
        valid = pd.Series(False, index=frame.index)
    else:
        valid = pd.concat([pd.to_numeric(frame[c], errors="coerce").notna()
                           for c in value_columns], axis=1).any(axis=1)
    valid_fraction = float(valid.mean())
    return {
        "packet_count": count,
        "valid_fraction": valid_fraction,
        "missing_fraction": 1.0 - valid_fraction,
        "quality": ("good" if valid_fraction >= 0.8 else
                    "limited" if valid_fraction >= 0.3 else "insufficient"),
    }


def input_quality_report(thermal_packets=None, weather_packets=None,
                         cutoff_step=None):
    if thermal_packets is None:
        thermal_packets = pd.DataFrame()
    if weather_packets is None:
        weather_packets = pd.DataFrame()
    thermal = thermal_packets
    weather = weather_packets
    if cutoff_step is not None:
        if "available_step" in thermal:
            thermal = thermal[pd.to_numeric(
                thermal["available_step"], errors="coerce") <= cutoff_step]
        if "available_step" in weather:
            weather = weather[pd.to_numeric(
                weather["available_step"], errors="coerce") <= cutoff_step]
    thermal_quality = sensor_packet_quality(thermal)
    weather_quality = sensor_packet_quality(weather)
    insufficient = (thermal_quality["quality"] == "insufficient"
                    or weather_quality["quality"] == "insufficient")
    return {
        "thermal": thermal_quality,
        "weather": weather_quality,
        "cutoff_step": cutoff_step,
        "confidence": ("low" if insufficient else
                       "medium" if ("limited" in (
                           thermal_quality["quality"], weather_quality["quality"]))
                       else "normal"),
    }


def combine_uncertainty(probability, input_report):
    probability = np.asarray(probability, dtype=float)
    if probability.shape != (64, 64):
        raise ValueError("probability must have shape (64,64)")
    if not np.isfinite(probability).all():
        raise ValueError("probability contains nonfinite values")
    if np.any(probability < 0) or np.any(probability > 1):
        raise ValueError("probability values must be in [0,1]")
    confidence = input_report.get("confidence", "low")
    if confidence == "low":
        # Move predictions toward neutral and mark conservative uncertainty.
        adjusted = 0.5 + (probability - 0.5) * 0.25
    elif confidence == "medium":
        adjusted = 0.5 + (probability - 0.5) * 0.65
    else:
        adjusted = probability
    return np.clip(adjusted, 0, 1)


def distribution_shift_score(reference, current, columns=None):
    reference = pd.DataFrame(reference)
    current = pd.DataFrame(current)
    columns = columns or [
        c for c in reference.columns
        if c in current.columns and pd.api.types.is_numeric_dtype(reference[c])
    ]
    scores = {}
    for column in columns:
        ref = pd.to_numeric(reference[column], errors="coerce").dropna()
        cur = pd.to_numeric(current[column], errors="coerce").dropna()
        if ref.empty or cur.empty:
            scores[column] = np.nan
            continue
        scale = max(float(ref.std()), float(cur.std()), 1e-6)
        scores[column] = abs(float(cur.mean()) - float(ref.mean())) / scale
    finite = [v for v in scores.values() if np.isfinite(v)]
    return {
        "column_scores": scores,
        "max_standardized_mean_shift": max(finite) if finite else np.nan,
    }


def stale_observation_report(packets, cutoff_step, event_column="event_step",
                            available_column="available_step"):
    """Summarize permitted packet age and spatial coverage."""
    if packets is None:
        packets = pd.DataFrame()
    if packets.empty:
        return {
            "packet_count": 0, "oldest_age_steps": None,
            "mean_age_steps": None, "coverage_fraction": 0.0,
        }
    frame = packets.copy()
    if available_column in frame:
        frame = frame[pd.to_numeric(
            frame[available_column], errors="coerce") <= cutoff_step]
    if event_column in frame:
        frame = frame[pd.to_numeric(
            frame[event_column], errors="coerce") <= cutoff_step]
    if frame.empty:
        return {
            "packet_count": 0, "oldest_age_steps": None,
            "mean_age_steps": None, "coverage_fraction": 0.0,
        }
    events = pd.to_numeric(frame[event_column], errors="coerce")
    ages = cutoff_step - events
    ages = ages[np.isfinite(ages) & (ages >= 0)]
    if "cell_id" in frame:
        covered = frame["cell_id"].astype(str).nunique()
        coverage_fraction = covered / 4096
    else:
        coverage_fraction = np.nan
    return {
        "packet_count": len(frame),
        "oldest_age_steps": (float(ages.max()) if not ages.empty else None),
        "mean_age_steps": (float(ages.mean()) if not ages.empty else None),
        "coverage_fraction": float(coverage_fraction),
    }


def conflict_diagnostic(packets, value_column="thermal_value",
                       cell_column="cell_id", source_column="source_id"):
    if packets is None or packets.empty:
        return {"conflict_fraction": 0.0, "conflicting_cells": 0}
    frame = packets[[c for c in (cell_column, source_column, value_column)
                     if c in packets]]
    if not {cell_column, value_column}.issubset(frame.columns):
        return {"conflict_fraction": 0.0, "conflicting_cells": 0}
    frame = frame.copy()
    frame["_value"] = pd.to_numeric(frame[value_column], errors="coerce")
    frame = frame.dropna(subset=["_value"])
    counts = frame.groupby(cell_column)["_value"].agg(
        lambda values: float(values.max() - values.min()))
    conflicting = int((counts > 0.25).sum())
    total = int(counts.size)
    return {
        "conflict_fraction": conflicting / total if total else 0.0,
        "conflicting_cells": conflicting,
    }
