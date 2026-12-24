import unittest
import tempfile

from pathlib import Path

from modules.data_processor import load_and_process_data
from modules.environment_mapper import create_environment_grids

from modules.environment_visualization import (
    plot_environment_grid,
    plot_observation_coverage,
    create_environment_report
)


class TestEnvironmentVisualization(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.original_output = Path(
            "outputs/environment_visualizations"
        )

        result = load_and_process_data(
            "data/demo_environment_clean.csv"
        )

        self.grids = create_environment_grids(result["data"])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_temperature_map(self):
        plot_environment_grid(
            self.grids,
            "temperature_c",
            "Temperature Map",
            "Temperature (C)",
            "temperature.png"
        )

        self.assertTrue(
            (self.original_output / "temperature.png").exists()
        )

    def test_observation_coverage(self):
        plot_observation_coverage(self.grids)

        self.assertTrue(
            (self.original_output / "observation_coverage.png").exists()
        )

    def test_environment_report(self):
        report = create_environment_report(self.grids)

        self.assertGreater(len(report), 0)

        self.assertIn("coverage_pct", report.columns)

    def test_invalid_variable(self):
        with self.assertRaises(KeyError):
            plot_environment_grid(
                self.grids,
                "unknown_variable",
                "Unknown",
                "Unknown",
                "unknown.png"
            )


if __name__ == "__main__":
    unittest.main()