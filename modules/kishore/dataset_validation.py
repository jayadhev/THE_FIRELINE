"""Explicit adapters and validation for FIRELINE-style datasets.

Unknown units and target meanings are not guessed.  Callers must provide
explicit schemas/adapters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


CORE_GRID_SHAPE = (64, 64)


def validate_grid_frame(frame, scenario_id=None):
    required = {"cell_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"grid frame missing columns: {sorted(missing)}")
    if frame["cell_id"].duplicated().any():
        raise ValueError("grid frame contains duplicate cell_id")
    if len(frame) != 4096:
        raise ValueError(f"grid frame has {len(frame)} rows; expected 4096")
    ids = set(frame["cell_id"].astype(str))
    expected = {f"C{i:04d}" for i in range(4096)}
    if ids != expected:
        raise ValueError("grid frame cell_id values do not cover C0000-C4095")
    if scenario_id is not None and "scenario_id" in frame:
        if not (frame["scenario_id"] == scenario_id).all():
            raise ValueError("grid frame contains unexpected scenario_id")
    return {"rows": len(frame), "unique_cells": len(ids),
            "scenario_id": scenario_id}


def validate_temporal_packets(frame, scenario_id=None, cutoff_step=None,
                              required=("available_step", "event_step")):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"packet frame missing columns: {sorted(missing)}")
    if scenario_id is not None and "scenario_id" in frame:
        frame = frame[frame["scenario_id"] == scenario_id]
    available = pd.to_numeric(frame["available_step"], errors="coerce")
    event = pd.to_numeric(frame["event_step"], errors="coerce")
    if (event > available).fillna(False).any():
        raise ValueError("packet event_step cannot be later than available_step")
    if cutoff_step is not None:
        if (available > cutoff_step).any():
            raise ValueError("packet frame contains observations beyond cutoff")
        if (event > cutoff_step).any():
            raise ValueError("packet frame contains event measurements beyond cutoff")
    return {"rows": len(frame), "scenario_id": scenario_id,
            "cutoff_step": cutoff_step}


def validate_resources_frame(frame):
    required = {"unit_id", "start_cell", "speed_m_per_min",
                "capacity_cells", "cooldown_min"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"resources frame missing columns: {sorted(missing)}")
    if frame["unit_id"].duplicated().any():
        raise ValueError("resources unit_id values must be unique")
    for column in ("speed_m_per_min", "capacity_cells", "cooldown_min"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or (values < 0).any():
            raise ValueError(f"{column} must contain nonnegative numeric values")
    for cell in frame["start_cell"].astype(str):
        if not cell.startswith("C"):
            raise ValueError("start_cell must use C#### encoding")
        number = int(cell[1:])
        if not 0 <= number < 4096:
            raise ValueError("start_cell outside C0000-C4095")
    return {"units": len(frame), "required_columns": sorted(required)}


def adapt_units(frame, column, from_unit, to_unit):
    """Explicit unit adapter; unsupported conversions fail clearly."""
    supported = {
        ("km/h", "m/s"): lambda values: values / 3.6,
        ("m/s", "km/h"): lambda values: values * 3.6,
        ("pct", "fraction"): lambda values: values / 100,
        ("fraction", "pct"): lambda values: values * 100,
    }
    converter = supported.get((from_unit, to_unit))
    if converter is None:
        raise ValueError(f"unsupported unit conversion: {from_unit} -> {to_unit}")
    result = frame.copy()
    result[column] = converter(pd.to_numeric(result[column], errors="coerce"))
    return result
