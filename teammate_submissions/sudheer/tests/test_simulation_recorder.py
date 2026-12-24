import unittest
import tempfile
from pathlib import Path

import numpy as np

from modules.fire_physics import create_fire_grid, ignite_initial_fire
from modules.simulation_recorder import (
    validate_fire_grid,
    save_grid_snapshot,
    load_grid_snapshot,
    save_simulation_summary
)


class TestSimulationRecorder(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

        self.fire_grid = ignite_initial_fire(create_fire_grid())

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_grid_validation(self):
        result = validate_fire_grid(self.fire_grid)

        self.assertEqual(result.shape, (64, 64))

    def test_invalid_grid_shape(self):
        invalid_grid = np.zeros((32, 32))

        with self.assertRaises(ValueError):
            validate_fire_grid(invalid_grid)

    def test_save_snapshot(self):
        path = save_grid_snapshot(
            self.fire_grid,
            0,
            self.output_dir
        )

        self.assertTrue(path.exists())

    def test_load_snapshot(self):
        path = save_grid_snapshot(
            self.fire_grid,
            0,
            self.output_dir
        )

        result = load_grid_snapshot(path)

        np.testing.assert_array_equal(
            result["fire_grid"],
            self.fire_grid
        )

        self.assertEqual(result["step"], 0)
        self.assertEqual(result["data_type"], "SYNTHETIC_DEMO")

    def test_invalid_step(self):
        with self.assertRaises(ValueError):
            save_grid_snapshot(
                self.fire_grid,
                -1,
                self.output_dir
            )

    def test_save_summary(self):
        records = [
            {
                "step": 0,
                "elapsed_minutes": 0,
                "burning_cells": 1,
                "burned_cells": 0,
                "unburned_cells": 4095,
                "data_type": "SYNTHETIC_DEMO"
            }
        ]

        path = self.output_dir / "summary.csv"

        result = save_simulation_summary(
            records,
            path
        )

        self.assertTrue(result.exists())


if __name__ == "__main__":
    unittest.main()