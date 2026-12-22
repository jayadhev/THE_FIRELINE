
"""
THE FIRELINE - Central Configuration
"""

import os
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DEMO_DATA_DIR = DATA_DIR / "demo"
OFFICIAL_DATA_DIR = DATA_DIR / "official"
OUTPUT_DIR = BASE_DIR / "outputs"

# Simulation configuration
GRID_SIZE = 64
CELL_SIZE_METERS = 100
STEP_DURATION_MINUTES = 10

# Fire state definitions
FIRE_UNBURNED = 0
FIRE_BURNING = 1
FIRE_BURNED = 2

# Default ignition location
DEFAULT_IGNITION_ROW = 32
DEFAULT_IGNITION_COL = 32

# Data configuration
DATA_MODE = os.getenv("FIRELINE_DATA_MODE", "DEMO").upper()

# Reproducibility
RANDOM_SEED = 42

# Create output directory if needed
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
