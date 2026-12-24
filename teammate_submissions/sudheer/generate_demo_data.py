
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible synthetic DEMO data
rng = np.random.default_rng(42)

# Create output folder
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Number of sample records
n = 100

# Generate clean environmental dataset
clean_data = pd.DataFrame({
    "latitude": rng.uniform(10.0, 11.0, n),
    "longitude": rng.uniform(76.0, 77.0, n),
    "timestamp": pd.date_range(
        start="2026-01-01",
        periods=n,
        freq="h",
        tz="UTC"
    ),
    "temperature_c": rng.uniform(18, 40, n),
    "humidity_pct": rng.uniform(25, 95, n),
    "wind_speed_m_s": rng.uniform(0, 12, n),
    "wind_direction_deg": rng.uniform(0, 360, n),
    "rainfall_mm": rng.uniform(0, 20, n),
    "soil_moisture": rng.uniform(0.1, 0.9, n),
    "elevation_m": rng.uniform(200, 2500, n),
    "vegetation": rng.uniform(0, 1, n),
    "fuel": rng.uniform(0, 1, n)
})

clean_data["data_type"] = "SYNTHETIC_DEMO"

# Save clean dataset
clean_data.to_csv(
    DATA_DIR / "demo_environment_clean.csv",
    index=False
)

# Create messy dataset from a copy
messy_data = clean_data.copy()

# Add missing values
messy_data.loc[5, "temperature_c"] = np.nan
messy_data.loc[10, "humidity_pct"] = np.nan
messy_data.loc[15, "wind_speed_m_s"] = np.nan
messy_data.loc[20, "rainfall_mm"] = np.nan

# Add deliberately invalid records
messy_data.loc[25, "latitude"] = 120
messy_data.loc[30, "longitude"] = 250
messy_data.loc[35, "humidity_pct"] = 150

# Add duplicate record
messy_data = pd.concat(
    [messy_data, messy_data.iloc[[0]]],
    ignore_index=True
)

# Change some column names to test standardisation
messy_data = messy_data.rename(columns={
    "latitude": "Latitude",
    "longitude": "Longitude",
    "temperature_c": "Temperature",
    "humidity_pct": "Humidity",
    "wind_speed_m_s": "Wind Speed"
})

# Save messy dataset
messy_data.to_csv(
    DATA_DIR / "demo_environment_messy.csv",
    index=False
)

print("Synthetic DEMO datasets created successfully!")
print("Clean dataset:", len(clean_data), "records")
print("Messy dataset:", len(messy_data), "records")
print("Output folder:", DATA_DIR.resolve())
