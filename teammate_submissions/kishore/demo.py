"""Offline FIRELINE AI demonstration using CAL01 only."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

from modules.ai_model import (
    train_cal01_models,
    predict_checkpoint_probability_maps,
)
from modules.visualization import (
    plot_probability_maps, plot_risk_categories, classify_risk,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",
                        default=os.path.join(
                            os.path.dirname(__file__),
                            "FIRELINE_dataset_bundle (3)", "data"))
    parser.add_argument("--checkpoint", type=int, default=42)
    parser.add_argument("--output-dir",
                        default=os.path.join(os.path.dirname(__file__),
                                             "visualizations"))
    args = parser.parse_args()
    if args.checkpoint not in (18, 30, 42, 54, 66):
        raise ValueError("checkpoint must be a supplied CAL01 checkpoint")

    pipeline_path = os.path.join(os.path.dirname(__file__), "cal01_pipeline.joblib")
    if os.path.exists(pipeline_path):
        trained = joblib.load(pipeline_path)
    else:
        trained = train_cal01_models(args.data_dir)
        joblib.dump(trained, pipeline_path)
    terrain = pd.read_csv(os.path.join(args.data_dir, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(args.data_dir, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(args.data_dir, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(args.data_dir,
                                           "historical_transitions.csv"))

    maps = predict_checkpoint_probability_maps(
        "CAL01", args.checkpoint, terrain, thermal, weather,
        trained["models"], historical_transitions=historical,
        calibrators=trained["calibrators"])
    os.makedirs(args.output_dir, exist_ok=True)
    plot_probability_maps(maps, args.output_dir, "CAL01", args.checkpoint)
    plot_risk_categories(
        maps["active_burning"], args.output_dir,
        title=f"CAL01 checkpoint {args.checkpoint}: burning risk classes")

    print("CAL01 demonstration")
    print("Selected checkpoint:", args.checkpoint)
    print("Forecasts are conditional on packet observations available <= cutoff.")
    explanations = {
        "active_burning": "Predicted probability that each cell is actively burning.",
        "cumulative_affected": "Predicted probability that each cell is cumulatively affected.",
        "new_spread_30": "Predicted probability of newly affected 30-minute spread.",
        "new_spread_60": "Predicted probability of newly affected 60-minute spread.",
    }
    for name, grid in maps.items():
        print(name, explanations[name])
        print("  shape=", grid.shape,
              "range=", (round(float(grid.min()), 4),
                         round(float(grid.max()), 4)),
              "mean=", round(float(grid.mean()), 4))
    categories = classify_risk(maps["active_burning"])
    print("High-risk burning cells (p >= 0.60):",
          int(np.sum(categories == 2)))
    print("Risk categories are visualization levels, not calibrated operational safety.")
    print("saved", os.path.join(args.output_dir,
                                f"CAL01_{args.checkpoint}_probability_maps.png"))


if __name__ == "__main__":
    main()
