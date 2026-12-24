import unittest
from pathlib import Path
import shutil

import numpy as np

from modules.terrain import create_terrain
from modules.fire_physics import create_fire_grid, ignite_initial_fire, update_fire
from modules.visualization import (
    plot_terrain,
    plot_fire_grid,
    plot_simulation_log
)


class TestVisualization(unittest.TestCase):

    def setUp(self):
        self.output_dir = Path("outputs/visualizations")
        self.terrain = create_terrain()
        self.fire_grid = create_fire_grid()

    def test_terrain_visualization(self):
        plot_terrain(self.terrain)

        self.assertTrue(
            (self.output_dir / "terrain_map.png").exists()
        )

    def test_fire_grid_visualization(self):
        fire = ignite_initial_fire(self.fire_grid)

        plot_fire_grid(fire, step=0)

        self.assertTrue(
            (self.output_dir / "fire_grid_step_000.png").exists()
        )

    def test_simulation_log_visualization(self):
        plot_simulation_log()

        self.assertTrue(
            (self.output_dir / "simulation_summary.png").exists()
        )


if __name__ == "__main__":
    unittest.main()