import numpy as np

from modules.agents import initialize_agents, coordinate_agents


def test_initialize_and_coordinate():
    agents = initialize_agents(3)
    fire = np.zeros((64, 64), dtype=int)
    fire[10, 10] = 1
    fire[20, 20] = 1
    risk = np.full((64, 64), 0.5)
    updated, suppression = coordinate_agents(fire, risk, agents, {})
    assert len(updated) == 3
    assert suppression["type"] == "cell_allocations"
    assert len(suppression["cells"]) <= 3
    assert len(set(suppression["cells"])) == len(suppression["cells"])

