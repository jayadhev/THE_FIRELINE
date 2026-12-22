
import numpy as np
import pytest

from modules.data_loader import load_data
from modules.simulation import WildfireSimulation


@pytest.fixture
def simulation():
    data = load_data()
    return WildfireSimulation(data)


def test_dataset_loads():
    data = load_data()

    assert len(data) == 4096
    assert not data.empty


def test_simulation_initialization(simulation):
    grid = simulation.get_fire_grid()

    assert len(grid) == 64
    assert all(len(row) == 64 for row in grid)
    assert simulation.time_step == 0


def test_ignition(simulation):
    simulation.ignite(32, 32)

    grid = np.array(simulation.get_fire_grid())

    assert grid[32, 32] == 1
    assert np.sum(grid == 1) == 1


def test_simulation_step(simulation):
    simulation.ignite(32, 32)
    simulation.simulate_step()

    grid = np.array(simulation.get_fire_grid())

    assert simulation.time_step == 1
    assert grid.shape == (64, 64)
    assert grid[32, 32] == 1
    assert np.all(np.isin(grid, [0, 1]))


def test_statistics(simulation):
    simulation.ignite(32, 32)

    stats = simulation.get_statistics()

    assert stats["burning_cells"] == 1
    assert stats["total_cells"] == 4096
    assert stats["time_step"] == 0


def test_reset(simulation):
    simulation.ignite(32, 32)
    simulation.simulate_step()
    simulation.reset()

    grid = np.array(simulation.get_fire_grid())

    assert simulation.time_step == 0
    assert np.all(grid == 0)
