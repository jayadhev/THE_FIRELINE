import unittest
import tempfile

from pathlib import Path

import numpy as np

from modules.data_processor import load_and_process_data

from modules.environment_mapper import (
    create_environment_grids,
    save_environment_grids
)


class TestEnvironmentMapper(unittest.TestCase):

    def setUp(self):
        result = load_and_process_data(
            "data/demo_environment_clean.csv"
        )

        self.data = result["data"]

    def test_environment_grid_shapes(self):

        grids = create_environment_grids(self.data)

        for column in [
            "temperature_c",
            "humidity_pct",
            "wind_speed_m_s",
            "rainfall_mm",
            "soil_moisture",
            "elevation_m"
        ]:

            self.assertEqual(
                grids[column].shape,
                (64, 64)
            )

    def test_observation_count(self):

        grids = create_environment_grids(self.data)

        self.assertEqual(
            grids["observation_count"].shape,
            (64, 64)
        )

        self.assertGreater(
            grids["observation_count"].sum(),
            0
        )

    def test_save_environment_grids(self):

        grids = create_environment_grids(self.data)

        with tempfile.TemporaryDirectory() as temp_dir:

            output_path = (
                Path(temp_dir) / "environment_grids.npz"
            )

            result = save_environment_grids(
                grids,
                output_path
            )

            self.assertTrue(result.exists())

            with np.load(result) as saved:

                self.assertEqual(
                    saved["temperature_c"].shape,
                    (64, 64)
                )


if __name__ == "__main__":
    unittest.main()