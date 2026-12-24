
import unittest
import numpy as np

from modules.terrain import create_terrain


class TestTerrain(unittest.TestCase):

    def test_grid_dimensions(self):
        terrain = create_terrain()

        self.assertEqual(
            terrain["elevation_m"].shape,
            (64, 64)
        )

        self.assertEqual(
            terrain["slope_deg"].shape,
            (64, 64)
        )

        self.assertEqual(
            terrain["vegetation"].shape,
            (64, 64)
        )

        self.assertEqual(
            terrain["fuel"].shape,
            (64, 64)
        )

    def test_elevation_values(self):
        terrain = create_terrain()

        self.assertTrue(
            np.all(np.isfinite(terrain["elevation_m"]))
        )

    def test_slope_values(self):
        terrain = create_terrain()

        self.assertTrue(
            np.all(terrain["slope_deg"] >= 0)
        )

    def test_vegetation_range(self):
        terrain = create_terrain()

        self.assertTrue(
            np.all(terrain["vegetation"] >= 0)
        )

        self.assertTrue(
            np.all(terrain["vegetation"] <= 1)
        )

    def test_fuel_range(self):
        terrain = create_terrain()

        self.assertTrue(
            np.all(terrain["fuel"] >= 0)
        )

        self.assertTrue(
            np.all(terrain["fuel"] <= 1)
        )

    def test_reproducibility(self):
        terrain_1 = create_terrain(seed=42)
        terrain_2 = create_terrain(seed=42)

        np.testing.assert_array_equal(
            terrain_1["elevation_m"],
            terrain_2["elevation_m"]
        )


if __name__ == "__main__":
    unittest.main()
