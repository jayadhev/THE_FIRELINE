
import numpy as np

# Fire states
UNBURNED = 0
BURNING = 1
BURNED = 2

GRID_SIZE = 64


def create_fire_grid():
    """Create an empty 64x64 fire grid."""

    return np.zeros(
        (GRID_SIZE, GRID_SIZE),
        dtype=np.int8
    )


def ignite_initial_fire(fire_grid, row=32, col=32):
    """Initialize one demonstration fire cell."""

    fire_grid = np.asarray(fire_grid)

    if fire_grid.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError("Fire grid must be (64, 64).")

    if not np.isin(
        fire_grid,
        [UNBURNED, BURNING, BURNED]
    ).all():
        raise ValueError("Invalid fire state.")

    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        raise ValueError("Fire coordinates are outside the grid.")

    if fire_grid[row, col] != UNBURNED:
        raise ValueError("Initial fire cell must be unburned.")

    updated_grid = fire_grid.copy()
    updated_grid[row, col] = BURNING

    return updated_grid


def validate_terrain(terrain):
    """Validate all required terrain arrays."""

    required_fields = [
        "elevation_m",
        "slope_deg",
        "vegetation",
        "fuel"
    ]

    if not isinstance(terrain, dict):
        raise ValueError("Terrain must be a dictionary.")

    for field in required_fields:

        if field not in terrain:
            raise ValueError(f"Missing terrain field: {field}")

        values = np.asarray(terrain[field])

        if values.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(f"Invalid terrain shape: {field}")

        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite terrain values: {field}")

    if np.any(terrain["slope_deg"] < 0):
        raise ValueError("Slope cannot be negative.")

    for field in ["vegetation", "fuel"]:
        values = np.asarray(terrain[field])

        if np.any((values < 0) | (values > 1)):
            raise ValueError(f"{field} must be between 0 and 1.")

    return True


def validate_weather(weather):
    """Validate demonstration weather inputs."""

    required_fields = [
        "temperature_c",
        "humidity_pct",
        "wind_speed_m_s",
        "wind_direction_deg"
    ]

    if not isinstance(weather, dict):
        raise ValueError("Weather must be a dictionary.")

    for field in required_fields:
        if field not in weather:
            raise ValueError(f"Missing weather field: {field}")

        if not np.isfinite(weather[field]):
            raise ValueError(f"Invalid weather value: {field}")

    if not -50 <= weather["temperature_c"] <= 70:
        raise ValueError("Temperature is outside the accepted demo range.")

    if not 0 <= weather["humidity_pct"] <= 100:
        raise ValueError("Humidity must be between 0 and 100.")

    if weather["wind_speed_m_s"] < 0:
        raise ValueError("Wind speed cannot be negative.")

    if not 0 <= weather["wind_direction_deg"] <= 360:
        raise ValueError("Invalid wind direction.")

    return True


def validate_suppression(suppression):
    """Validate the suppression interface."""

    if suppression is None:
        return True

    if not isinstance(suppression, dict):
        raise ValueError("Suppression must be a dictionary.")

    if "mask" not in suppression:
        raise ValueError("Suppression requires a mask.")

    mask = np.asarray(suppression["mask"])

    if mask.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError("Suppression mask must be (64, 64).")

    if mask.dtype != np.bool_:
        raise ValueError("Suppression mask must be boolean.")

    if "intensity" in suppression:

        intensity = np.asarray(suppression["intensity"])

        if intensity.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError("Invalid suppression intensity shape.")

        if not np.isfinite(intensity).all():
            raise ValueError("Invalid suppression intensity values.")

        if np.any((intensity < 0) | (intensity > 1)):
            raise ValueError("Suppression intensity must be between 0 and 1.")

    if "effectiveness" in suppression:

        effectiveness = suppression["effectiveness"]

        if not np.isfinite(effectiveness):
            raise ValueError("Invalid suppression effectiveness.")

        if not 0 <= effectiveness <= 1:
            raise ValueError("Effectiveness must be between 0 and 1.")

    return True


def update_fire(fire_grid, terrain, weather, suppression=None):
    """
    Advance the basic fire-state simulation by one step.

    Current behaviour:
    - Validate all inputs.
    - Burning cells transition to burned.
    - Unburned cells remain unburned.

    Actual fire-spread behaviour will be developed separately.
    This is an educational synthetic model, not a real-world
    wildfire forecasting system.
    """

    fire_grid = np.asarray(fire_grid)

    if fire_grid.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError("Fire grid must be (64, 64).")

    if not np.isin(
        fire_grid,
        [UNBURNED, BURNING, BURNED]
    ).all():
        raise ValueError("Fire grid contains an invalid state.")

    validate_terrain(terrain)
    validate_weather(weather)
    validate_suppression(suppression)

    updated_grid = fire_grid.copy()

    # Transition current burning cells to burned
    updated_grid[fire_grid == BURNING] = BURNED

    return updated_grid
