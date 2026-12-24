"""Generate measured CAL01 holdout visualizations."""

import os

from modules.ai_model import train_cal01_models
from modules.visualization import plot_cal01_analysis


def main():
    project = os.path.dirname(__file__)
    data_dir = os.path.join(project, "FIRELINE_dataset_bundle (3)", "data")
    output_dir = os.path.join(project, "visualizations", "cal01")
    trained = train_cal01_models(data_dir)
    plot_cal01_analysis(trained, output_dir)
    print("CAL01 visualizations saved to", output_dir)


if __name__ == "__main__":
    main()
