
import os
import io

import pandas as pd
from flask import Flask, jsonify, request, render_template, Response

from modules.data_loader import load_data
from modules.simulation_controller import SimulationController


app = Flask(__name__)

# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

DATA_MODE = os.getenv("FIRELINE_DATA_MODE", "DEMO").upper()

dataset = load_data(DATA_MODE)
controller = SimulationController(dataset)

if DATA_MODE == "OFFICIAL":
    DATA_SOURCE = "OFFICIAL CAL01 DATA - CHECKPOINT 18"
    DEFAULT_ROW = 31
    DEFAULT_COL = 31
    WIND_SPEED_UNIT = "m/s"
else:
    DATA_SOURCE = "SYNTHETIC DEMO DATA"
    DEFAULT_ROW = 32
    DEFAULT_COL = 32
    WIND_SPEED_UNIT = "m/s"


# --------------------------------------------------
# RISK CALCULATION
# --------------------------------------------------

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

    if score < 0.25:
        level = "LOW"
    elif score < 0.50:
        level = "MODERATE"
    elif score < 0.75:
        level = "HIGH"
    else:
        level = "EXTREME"

    return score, level


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

@app.route("/")
def dashboard():
    return render_template("index.html")


# --------------------------------------------------
# START SIMULATION
# --------------------------------------------------

@app.route("/api/start", methods=["POST"])
def start_simulation():

    data = request.get_json(silent=True) or {}

    row = data.get("row", DEFAULT_ROW)
    col = data.get("col", DEFAULT_COL)

    try:
        result = controller.start(int(row), int(col))
        return jsonify(result)

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# --------------------------------------------------
# NEXT STEP
# --------------------------------------------------

@app.route("/api/step", methods=["POST"])
def next_step():

    try:
        return jsonify(controller.step())

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# --------------------------------------------------
# RESET
# --------------------------------------------------

@app.route("/api/reset", methods=["POST"])
def reset_simulation():

    try:
        return jsonify(controller.reset())

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

@app.route("/api/statistics")
def statistics():
    return jsonify(controller.get_statistics())


# --------------------------------------------------
# FIRE GRID
# --------------------------------------------------

@app.route("/api/grid")
def fire_grid():
    return jsonify({
        "fire_grid": controller.get_grid()
    })


# --------------------------------------------------
# HISTORY
# --------------------------------------------------

@app.route("/api/history")
def simulation_history():
    return jsonify(controller.get_history())


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

@app.route("/api/environment")
def environment():

    averages = {}

    columns = [
        "temperature",
        "humidity",
        "wind_speed",
        "vegetation_density",
        "fuel_moisture",
        "slope"
    ]

    for column in columns:
        averages[column] = round(
            float(dataset[column].mean()), 2
        )

    return jsonify({
        "data_mode": DATA_MODE,
        "data_source": DATA_SOURCE,
        "total_cells": len(dataset),
        "grid_size": "64 x 64",
        "wind_speed_unit": WIND_SPEED_UNIT,
        "default_ignition": {
            "row": DEFAULT_ROW,
            "col": DEFAULT_COL
        },
        "averages": averages,
        "columns": list(dataset.columns)
    })


# --------------------------------------------------
# RISK MAP
# --------------------------------------------------

@app.route("/api/risk-map")
def risk_map():

    risk_values = []

    for _, cell in dataset.iterrows():

        score, level = calculate_risk(cell)

        risk_values.append({
            "row": int(cell["row"]),
            "col": int(cell["col"]),
            "risk": round(score, 4),
            "level": level
        })

    return jsonify(risk_values)


# --------------------------------------------------
# CELL INSPECTION
# --------------------------------------------------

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

    result = cell.iloc[0].to_dict()

    score, level = calculate_risk(cell.iloc[0])

    result["risk_score"] = round(score * 100, 2)
    result["risk_level"] = level

    grid = controller.get_grid()
    result["burning"] = bool(grid[row][col] == 1)

    return jsonify(result)


# --------------------------------------------------
# COMPARISON
# --------------------------------------------------

@app.route("/api/compare")
def compare():
    return jsonify(controller.get_comparison())


# --------------------------------------------------
# REPORT
# --------------------------------------------------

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


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
