"""Generate CAL01 holdout actual-versus-predicted spatial comparisons."""

import os

import pandas as pd

from modules.ai_model import (
    train_cal01_models, predict_checkpoint_probability_maps,
)
from modules.visualization import plot_cal01_spatial_comparison


def main():
    project = os.path.dirname(__file__)
    data_dir = os.path.join(project, "FIRELINE_dataset_bundle (3)", "data")
    output_dir = os.path.join(project, "visualizations", "spatial")
    trained = train_cal01_models(data_dir)
    terrain = pd.read_csv(os.path.join(data_dir, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(data_dir, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(data_dir, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(data_dir, "historical_transitions.csv"))
    truth = pd.read_csv(os.path.join(data_dir, "calibration_truth.csv"))
    truth = truth[truth["scenario_id"] == "CAL01"]

    predictions = {}
    for cutoff in (54, 66):
        predictions[cutoff] = predict_checkpoint_probability_maps(
            "CAL01", cutoff, terrain, thermal, weather,
            trained["models"], historical_transitions=historical,
            calibrators=trained["calibrators"])
    plot_cal01_spatial_comparison(truth, predictions, output_dir)
    print("Spatial comparisons saved to", output_dir)


if __name__ == "__main__":
    main()
