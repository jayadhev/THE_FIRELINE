
import os
import io

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template, Response

from modules.data_loader import load_data
from modules.simulation_controller import SimulationController


app = Flask(__name__)

# ==================================================
# DATA MODE AND INITIALIZATION
# ==================================================

DATA_MODE = os.getenv("FIRELINE_DATA_MODE", "DEMO").upper()

dataset = load_data(DATA_MODE)
controller = SimulationController(dataset)

if DATA_MODE == "OFFICIAL":
    DATA_SOURCE = "OFFICIAL CAL01 DATA - CHECKPOINT 18"
    WIND_UNIT = "m/s"
    DEFAULT_ROW = 31
    DEFAULT_COL = 31
else:
    DATA_SOURCE = "SYNTHETIC DEMO DATA"
    WIND_UNIT = "km/h"
    DEFAULT_ROW = 32
    DEFAULT_COL = 32


# ==================================================
# RISK CALCULATION
# ==================================================

def calculate_risk(cell):

    temperature = float(cell["temperature"])
    humidity = float(cell["humidity"])
    wind_speed = float(cell["wind_speed"])
    vegetation = float(cell["vegetation_density"])
    moisture = float(cell["fuel_moisture"])
    slope = float(cell["slope"])

    score = (
        0.20 * max(0, min(1, (temperature - 15) / 30))
        + 0.15 * max(0, min(1, 1 - humidity / 100))
        + 0.15 * max(0, min(1, wind_speed / 40))
        + 0.20 * max(0, min(1, vegetation / 100))
        + 0.15 * max(0, min(1, 1 - moisture / 100))
        + 0.15 * max(0, min(1, slope / 45))
    )

    risk_score = round(score * 100, 2)

    if score < 0.25:
        level = "LOW"
    elif score < 0.45:
        level = "MODERATE"
    elif score < 0.65:
        level = "HIGH"
    else:
        level = "EXTREME"

    return risk_score, level


# ==================================================
# JSON VALUE CLEANING
# ==================================================

def clean_value(value):

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/")
def dashboard():
    return render_template("index.html")


# ==================================================
# START SIMULATION
# ==================================================

@app.route("/api/start", methods=["POST"])
def start_simulation():

    data = request.get_json(silent=True) or {}

    row = data.get("row", DEFAULT_ROW)
    col = data.get("col", DEFAULT_COL)

    try:
        row = int(row)
        col = int(col)

        if not (0 <= row < 64 and 0 <= col < 64):
            return jsonify({
                "error": "Coordinates must be between 0 and 63."
            }), 400

        result = controller.start(row, col)
        return jsonify(result)

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# ==================================================
# NEXT SIMULATION STEP
# ==================================================

@app.route("/api/step", methods=["POST"])
def next_step():

    try:
        result = controller.step()
        return jsonify(result)

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# ==================================================
# RESET SIMULATION
# ==================================================

@app.route("/api/reset", methods=["POST"])
def reset_simulation():

    try:
        result = controller.reset()
        return jsonify(result)

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# ==================================================
# STATISTICS
# ==================================================

@app.route("/api/statistics")
def statistics():
    return jsonify(controller.get_statistics())


# ==================================================
# FIRE GRID
# ==================================================

@app.route("/api/grid")
def fire_grid():

    return jsonify({
        "fire_grid": controller.get_grid()
    })


# ==================================================
# SIMULATION HISTORY
# ==================================================

@app.route("/api/history")
def simulation_history():
    return jsonify(controller.get_history())


# ==================================================
# ENVIRONMENTAL INFORMATION
# ==================================================

@app.route("/api/environment")
def environment():

    averages = {
        "temperature": round(float(dataset["temperature"].mean()), 2),
        "humidity": round(float(dataset["humidity"].mean()), 2),
        "wind_speed": round(float(dataset["wind_speed"].mean()), 2),
        "vegetation_density": round(
            float(dataset["vegetation_density"].mean()), 2
        ),
        "fuel_moisture": round(
            float(dataset["fuel_moisture"].mean()), 2
        ),
        "slope": round(float(dataset["slope"].mean()), 2)
    }

    return jsonify({
        "data_mode": DATA_MODE,
        "data_source": DATA_SOURCE,
        "total_cells": len(dataset),
        "grid_size": "64 x 64",
        "wind_speed_unit": WIND_UNIT,
        "default_ignition": {
            "row": DEFAULT_ROW,
            "col": DEFAULT_COL
        },
        "averages": averages,
        "columns": list(dataset.columns)
    })


# ==================================================
# WILDFIRE RISK MAP
# ==================================================

@app.route("/api/risk-map")
def risk_map():

    risk_values = []

    for _, cell in dataset.iterrows():

        score, level = calculate_risk(cell)

        risk_values.append({
            "row": int(cell["row"]),
            "col": int(cell["col"]),
            "risk": round(score / 100, 4),
            "risk_score": score,
            "level": level
        })

    return jsonify(risk_values)


# ==================================================
# INDIVIDUAL GRID CELL INSPECTION
# ==================================================

@app.route("/api/cell/<int:row>/<int:col>")
def cell_details(row, col):

    if not (0 <= row < 64 and 0 <= col < 64):
        return jsonify({
            "error": "Invalid cell coordinates"
        }), 400

    cell = dataset[
        (dataset["row"] == row)
        & (dataset["col"] == col)
    ]

    if cell.empty:
        return jsonify({
            "error": "Cell not found"
        }), 404

    cell_data = cell.iloc[0].to_dict()

    risk_score, risk_level = calculate_risk(cell.iloc[0])

    current_grid = controller.get_grid()
    is_burning = bool(current_grid[row][col])

    cell_data["risk_score"] = risk_score
    cell_data["risk_level"] = risk_level
    cell_data["burning"] = is_burning

    cleaned_data = {
        key: clean_value(value)
        for key, value in cell_data.items()
    }

    return jsonify(cleaned_data)


# ==================================================
# SIMULATION COMPARISON
# ==================================================

@app.route("/api/compare")
def compare():
    return jsonify(controller.get_comparison())


# ==================================================
# DOWNLOAD CSV REPORT
# ==================================================

@app.route("/api/report")
def download_report():

    report = pd.DataFrame(controller.get_history())

    if report.empty:
        report = pd.DataFrame([
            controller.get_statistics()
        ])

    output = io.StringIO()
    report.to_csv(output, index=False)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=fireline_report.csv"
        }
    )


# ==================================================
# RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
