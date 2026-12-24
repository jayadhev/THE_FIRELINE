
import unittest
import numpy as np

from modules.fire_physics import (
    create_fire_grid,
    ignite_initial_fire,
    UNBURNED,
    BURNING,
    BURNED
)


class TestFirePhysics(unittest.TestCase):

    def test_initial_grid_shape(self):
        fire_grid = create_fire_grid()

        self.assertEqual(fire_grid.shape, (64, 64))

    def test_initial_grid_is_empty(self):
        fire_grid = create_fire_grid()

        self.assertTrue(
            np.all(fire_grid == UNBURNED)
        )

    def test_initial_ignition(self):
        fire_grid = create_fire_grid()

        updated_grid = ignite_initial_fire(
            fire_grid,
            32,
            32
        )

        self.assertEqual(
            updated_grid[32, 32],
            BURNING
        )

    def test_only_one_initial_fire_cell(self):
        fire_grid = create_fire_grid()

        updated_grid = ignite_initial_fire(fire_grid)

        self.assertEqual(
            np.sum(updated_grid == BURNING),
            1
        )

    def test_original_grid_unchanged(self):
        fire_grid = create_fire_grid()

        updated_grid = ignite_initial_fire(fire_grid)

        self.assertTrue(
            np.all(fire_grid == UNBURNED)
        )

    def test_invalid_coordinates(self):
        fire_grid = create_fire_grid()

        with self.assertRaises(ValueError):
            ignite_initial_fire(fire_grid, 70, 32)

    def test_invalid_state_rejected(self):
        fire_grid = create_fire_grid()
        fire_grid[10, 10] = 5

        from modules.fire_physics import update_fire

        with self.assertRaises(ValueError):
            update_fire(
                fire_grid,
                {},
                {}
            )


if __name__ == "__main__":
    unittest.main()
