import numpy as np

from modules.optimizer import optimize_resources
from modules.agents import initialize_agents


def test_unique_capacity_constrained_allocation():
    fire = np.zeros((64, 64), dtype=int)
    fire[1, 1] = 1
    risk = np.zeros((64, 64))
    risk[2, 2] = 0.9
    allocation = optimize_resources(fire, risk, initialize_agents(3))
    targets = [cell for values in allocation["allocations"].values() for cell in values]
    assert len(targets) == len(set(targets))
    assert all(0 <= r < 64 and 0 <= c < 64 for r, c in targets)

