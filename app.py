
import os
import io
import numpy as np
import pandas as pd

from flask import Flask, jsonify, request, render_template, Response

from modules.data_loader import load_data
from modules.simulation_controller import SimulationController


# ============================================================
# FLASK INITIALIZATION
# ============================================================

app = Flask(__name__)


# ============================================================
# JSON SERIALIZATION
# ============================================================

def make_json_safe(value):
    """Convert NumPy and nested Python values into JSON-safe data."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, pd.DataFrame):
        return make_json_safe(value.to_dict(orient="records"))

    if isinstance(value, pd.Series):
        return make_json_safe(value.to_dict())

    return value


def json_response(data, status=200):
    return jsonify(make_json_safe(data)), status


# ============================================================
# DATA INITIALIZATION
# ============================================================

DATA_MODE = os.getenv("FIRELINE_DATA_MODE", "DEMO").upper()

if DATA_MODE not in ("DEMO", "OFFICIAL"):
    raise ValueError("FIRELINE_DATA_MODE must be DEMO or OFFICIAL")

dataset = load_data(DATA_MODE)

AI_ENABLED = DATA_MODE == "OFFICIAL"

controller = SimulationController(
    dataset,
    ai_enabled=AI_ENABLED
)

if DATA_MODE == "OFFICIAL":
    DATA_SOURCE = "OFFICIAL CAL01 DATA - CHECKPOINT 18"
    DEFAULT_ROW = 31
    DEFAULT_COL = 31
else:
    DATA_SOURCE = "SYNTHETIC DEMO DATA"
    DEFAULT_ROW = 32
    DEFAULT_COL = 32


# ============================================================
# DATA COLUMN COMPATIBILITY
# ============================================================

def get_column_mean(*column_names):
    """Return the mean of the first available dataset column."""

    for name in column_names:
        if name in dataset.columns:
            value = pd.to_numeric(
                dataset[name], errors="coerce"
            ).mean()

            if pd.notna(value):
                return float(value)

    return 0.0


def get_cell_value(cell, *column_names):
    """Read the first available cell field."""

    for name in column_names:
        if name in cell.index and pd.notna(cell[name]):
            return float(cell[name])

    return 0.0


def classify_risk(score):
    """Relative visualization categories, not calibrated probabilities."""

    if score < 0.408:
        return "LOW"
    elif score < 0.472:
        return "MODERATE"
    elif score < 0.539:
        return "HIGH"
    else:
        return "EXTREME"


# ============================================================
# AI RISK MAP CACHE
# ============================================================

_AI_RISK_MAP_CACHE = None


def get_ai_risk_map():
    global _AI_RISK_MAP_CACHE

    if _AI_RISK_MAP_CACHE is None:
        from modules.kishore_compatibility import (
            build_kishore_risk_map
        )

        risk_map = build_kishore_risk_map(
            scenario_id="CAL01",
            cutoff_step=18
        )

        risk_map = np.asarray(risk_map, dtype=float)

        if risk_map.shape != (64, 64):
            raise ValueError(
                f"Invalid AI risk map shape: {risk_map.shape}"
            )

        if not np.isfinite(risk_map).all():
            raise ValueError("AI risk map contains invalid values")

        if np.any(risk_map < 0) or np.any(risk_map > 1):
            raise ValueError("AI risk scores must be between 0 and 1")

        _AI_RISK_MAP_CACHE = risk_map

    return _AI_RISK_MAP_CACHE


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


# ============================================================
# ENVIRONMENT API
# ============================================================

@app.route("/api/environment", methods=["GET"])
def environment():
    try:
        averages = {
            "temperature": get_column_mean(
                "temp_c", "temperature"
            ),
            "humidity": get_column_mean(
                "humidity_pct", "humidity"
            ),
            "wind_speed": get_column_mean(
                "wind_speed"
            ),
            "vegetation_density": get_column_mean(
                "fuel_density", "vegetation_density"
            ) * (100 if "fuel_density" in dataset.columns else 1),
            "fuel_moisture": get_column_mean(
                "fuel_moisture"
            ),
            "slope": get_column_mean(
                "slope", "slope_deg"
            )
        }

        return json_response({
            "data_source": DATA_SOURCE,
            "data_mode": DATA_MODE,
            "total_cells": len(dataset),
            "grid_size": 64,
            "resolution_m": 100,
            "time_step_minutes": 10,
            "ai_enabled": AI_ENABLED,
            "wind_speed_unit": "m/s",
            "averages": averages,
            "default_ignition": {
                "row": DEFAULT_ROW,
                "col": DEFAULT_COL
            },
            "columns": list(dataset.columns)
        })

    except Exception as error:
        app.logger.exception("Environment API failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# STATISTICS API
# ============================================================

@app.route("/api/statistics", methods=["GET"])
def statistics():
    try:
        return json_response(controller.get_statistics())

    except Exception as error:
        app.logger.exception("Statistics API failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# GRID API
# ============================================================

@app.route("/api/grid", methods=["GET"])
def grid():
    try:
        return json_response({
            "fire_grid": controller.get_grid()
        })

    except Exception as error:
        app.logger.exception("Grid API failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# HISTORY API
# ============================================================

@app.route("/api/history", methods=["GET"])
def history():
    try:
        return json_response({
            "history": controller.get_history()
        })

    except Exception as error:
        app.logger.exception("History API failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# COMPARISON API
# ============================================================

@app.route("/api/compare", methods=["GET"])
def compare():
    try:
        return json_response(controller.get_comparison())

    except Exception as error:
        app.logger.exception("Comparison API failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# START SIMULATION
# ============================================================

@app.route("/api/start", methods=["POST"])
def start_simulation():
    try:
        data = request.get_json(silent=True) or {}

        row = int(data.get("row", DEFAULT_ROW))
        col = int(data.get("col", DEFAULT_COL))

        if not (0 <= row < 64 and 0 <= col < 64):
            return json_response({
                "error": "Ignition coordinates must be between 0 and 63"
            }, 400)

        return json_response(controller.start(row, col))

    except Exception as error:
        app.logger.exception("Simulation start failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# SIMULATION STEP
# ============================================================

@app.route("/api/step", methods=["POST"])
def next_step():
    try:
        return json_response(controller.step())

    except Exception as error:
        app.logger.exception("Simulation step failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# RESET SIMULATION
# ============================================================

@app.route("/api/reset", methods=["POST"])
def reset_simulation():
    try:
        return json_response(controller.reset())

    except Exception as error:
        app.logger.exception("Simulation reset failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# AI RISK MAP API
# ============================================================

@app.route("/api/ai-risk-map", methods=["GET"])
def ai_risk_map():
    try:
        risk = get_ai_risk_map()

        cells = []

        for row in range(64):
            for col in range(64):
                score = float(risk[row, col])

                cells.append({
                    "row": row,
                    "col": col,
                    "risk": score,
                    "level": classify_risk(score)
                })

        return json_response({
            "success": True,
            "model": "Kishore AI Risk Prediction",
            "scenario": "CAL01",
            "checkpoint": 18,
            "score_type": "susceptibility_score_not_calibrated_probability",
            "minimum": float(np.min(risk)),
            "maximum": float(np.max(risk)),
            "mean": float(np.mean(risk)),
            "cells": cells
        })

    except Exception as error:
        app.logger.exception("AI risk map failed")
        return json_response({
            "success": False,
            "error": str(error)
        }, 500)


# ============================================================
# RISK MAP API
# ============================================================

@app.route("/api/risk-map", methods=["GET"])
def risk_map():
    try:
        risk = get_ai_risk_map()

        cells = []

        for row in range(64):
            for col in range(64):
                score = float(risk[row, col])

                cells.append({
                    "row": row,
                    "col": col,
                    "risk": score,
                    "level": classify_risk(score)
                })

        return json_response({
            "success": True,
            "cells": cells,
            "source": "Kishore AI",
            "score_type": "relative susceptibility score"
        })

    except Exception as error:
        app.logger.exception("Risk map failed")
        return json_response({
            "success": False,
            "error": str(error)
        }, 500)


# ============================================================
# CELL INSPECTION API
# ============================================================

@app.route("/api/cell/<int:row>/<int:col>", methods=["GET"])
def inspect_cell(row, col):
    try:
        if not (0 <= row < 64 and 0 <= col < 64):
            return json_response({
                "error": "Invalid cell coordinates"
            }, 400)

        matches = dataset[
            (dataset["row"] == row) &
            (dataset["col"] == col)
        ]

        if matches.empty:
            return json_response({
                "error": "Cell not found"
            }, 404)

        cell = matches.iloc[0]

        score = float(get_ai_risk_map()[row, col])

        fire_state = int(
            controller.simulation.fire_grid[row, col]
        )

        fuel_density = get_cell_value(
            cell, "fuel_density", "vegetation_density"
        )

        if (
            "fuel_density" in dataset.columns
            and pd.notna(cell.get("fuel_density"))
        ):
            fuel_density *= 100

        return json_response({
            "cell_id": str(cell.get(
                "cell_id", f"R{row}C{col}"
            )),
            "row": row,
            "col": col,
            "temperature": get_cell_value(
                cell, "temp_c", "temperature"
            ),
            "humidity": get_cell_value(
                cell, "humidity_pct", "humidity"
            ),
            "wind_speed": get_cell_value(
                cell, "wind_speed"
            ),
            "vegetation_density": fuel_density,
            "fuel_moisture": get_cell_value(
                cell, "fuel_moisture"
            ),
            "slope": get_cell_value(
                cell, "slope", "slope_deg"
            ),
            "risk_score": score * 100,
            "risk_level": classify_risk(score),
            "burning": fire_state == 1,
            "fire_state": fire_state
        })

    except Exception as error:
        app.logger.exception("Cell inspection failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# AGENTS API
# ============================================================

@app.route("/api/agents", methods=["GET"])
def agents():
    try:
        agent_list = getattr(controller, "agents", [])

        return json_response({
            "success": True,
            "ai_enabled": AI_ENABLED,
            "agent_count": len(agent_list),
            "agents": agent_list
        })

    except Exception as error:
        app.logger.exception("Agents API failed")
        return json_response({
            "success": False,
            "error": str(error)
        }, 500)


# ============================================================
# DATASET API
# ============================================================

@app.route("/api/dataset", methods=["GET"])
def dataset_info():
    try:
        return json_response({
            "data_source": DATA_SOURCE,
            "rows": len(dataset),
            "columns": list(dataset.columns),
            "missing_values": int(dataset.isna().sum().sum()),
            "duplicate_rows": int(dataset.duplicated().sum())
        })

    except Exception as error:
        app.logger.exception("Dataset API failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# CSV REPORT
# ============================================================

@app.route("/api/report", methods=["GET"])
def download_report():
    try:
        output = io.StringIO()

        pd.DataFrame(
            controller.get_history()
        ).to_csv(output, index=False)

        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition":
                    "attachment; filename=fireline_report.csv"
            }
        )

    except Exception as error:
        app.logger.exception("Report generation failed")
        return json_response({"error": str(error)}, 500)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/api/health", methods=["GET"])
def health():
    return json_response({
        "status": "healthy",
        "project": "THE FIRELINE",
        "data_mode": DATA_MODE,
        "ai_enabled": AI_ENABLED,
        "grid_size": 64
    })


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
