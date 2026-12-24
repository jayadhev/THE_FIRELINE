
import numpy as np


def create_terrain(seed=42):
    """
    Generate a synthetic 64x64 hilly terrain.

    All terrain arrays use:
    - Grid size: 64 x 64
    - Resolution: 100 metres per cell

    This is DEMO terrain, not real geographic data.
    """

    rng = np.random.default_rng(seed)

    grid_size = 64
    resolution = 100

    # Create coordinate grids
    x = np.linspace(-3, 3, grid_size)
    y = np.linspace(-3, 3, grid_size)

    X, Y = np.meshgrid(x, y)

    # Generate synthetic hills
    hill_1 = 700 * np.exp(-((X + 1.2)**2 + (Y + 0.8)**2))
    hill_2 = 450 * np.exp(-((X - 1.0)**2 + (Y - 1.0)**2))
    hill_3 = 300 * np.exp(-((X - 0.5)**2 + (Y + 1.5)**2))

    # Add small terrain variations
    noise = rng.normal(0, 8, (grid_size, grid_size))

    elevation = 500 + hill_1 + hill_2 + hill_3 + noise

    # Calculate terrain gradients
    gradient_y, gradient_x = np.gradient(
        elevation,
        resolution,
        resolution
    )

    # Calculate slope in degrees
    slope = np.degrees(
        np.arctan(
            np.sqrt(gradient_x**2 + gradient_y**2)
        )
    )

    # Generate vegetation density (0 to 1)
    vegetation = rng.uniform(
        0.3,
        0.9,
        (grid_size, grid_size)
    )

    # Generate fuel availability (0 to 1)
    fuel = np.clip(
        vegetation * rng.uniform(
            0.7,
            1.0,
            (grid_size, grid_size)
        ),
        0,
        1
    )

    terrain = {
        "elevation_m": elevation,
        "slope_deg": slope,
        "vegetation": vegetation,
        "fuel": fuel,
        "grid_shape": (grid_size, grid_size),
        "resolution_m": resolution,
        "data_type": "SYNTHETIC_DEMO"
    }

    return terrain
