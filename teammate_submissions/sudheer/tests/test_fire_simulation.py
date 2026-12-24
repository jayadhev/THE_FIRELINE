
import unittest
import numpy as np

from modules.fire_physics import (
    create_fire_grid,
    ignite_initial_fire,
    update_fire,
    UNBURNED,
    BURNING,
    BURNED
)

from modules.terrain import create_terrain


class TestFireSimulation(unittest.TestCase):

    def setUp(self):
        self.terrain = create_terrain()

        self.weather = {
            "temperature_c": 30.0,
            "humidity_pct": 45.0,
            "wind_speed_m_s": 5.0,
            "wind_direction_deg": 90.0
        }

        self.fire_grid = create_fire_grid()

    def test_one_simulation_step(self):
        fire = ignite_initial_fire(self.fire_grid)

        updated = update_fire(
            fire,
            self.terrain,
            self.weather
        )

        self.assertEqual(updated.shape, (64, 64))

        self.assertEqual(
            np.sum(updated == BURNED),
            1
        )

    def test_original_grid_is_unchanged(self):
        fire = ignite_initial_fire(self.fire_grid)

        original = fire.copy()

        update_fire(
            fire,
            self.terrain,
            self.weather
        )

        np.testing.assert_array_equal(
            fire,
            original
        )

    def test_suppression_interface(self):
        fire = ignite_initial_fire(self.fire_grid)

        mask = np.zeros((64, 64), dtype=bool)

        suppression = {
            "mask": mask,
            "intensity": np.zeros((64, 64)),
            "effectiveness": 0.8
        }

        updated = update_fire(
            fire,
            self.terrain,
            self.weather,
            suppression
        )

        self.assertEqual(updated.shape, (64, 64))

    def test_invalid_weather(self):
        fire = ignite_initial_fire(self.fire_grid)

        invalid_weather = {
            "temperature_c": 30.0,
            "humidity_pct": 150.0,
            "wind_speed_m_s": 5.0,
            "wind_direction_deg": 90.0
        }

        with self.assertRaises(ValueError):
            update_fire(
                fire,
                self.terrain,
                invalid_weather
            )

    def test_invalid_suppression_mask(self):
        fire = ignite_initial_fire(self.fire_grid)

        suppression = {
            "mask": np.zeros((32, 32), dtype=bool)
        }

        with self.assertRaises(ValueError):
            update_fire(
                fire,
                self.terrain,
                self.weather,
                suppression
            )


if __name__ == "__main__":
    unittest.main()
