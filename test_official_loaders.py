
from modules.official_data_loader import load_official_terrain
from modules.official_weather_loader import load_weather_packets
from modules.official_thermal_loader import load_thermal_packets

print("\nTHE FIRELINE - INTEGRATED DATA TEST")
print("=" * 48)

# 1. Terrain
terrain = load_official_terrain()

print("\nTERRAIN")
print("Rows:", len(terrain))
print("Columns:", list(terrain.columns))

# 2. Weather
weather = load_weather_packets(
    scenario_id="CAL01",
    cutoff_step=18
)

print("\nWEATHER")
print("Packets:", len(weather))
print("Latest available step:", weather["available_step"].max())

# 3. Thermal
thermal = load_thermal_packets(
    scenario_id="CAL01",
    cutoff_step=18
)

print("\nTHERMAL")
print("Packets:", len(thermal))
print("Latest available step:", thermal["available_step"].max())

# 4. Basic integrity checks
assert len(terrain) == 4096
assert weather["available_step"].max() <= 18
assert thermal["available_step"].max() <= 18

assert weather["speed_unit"].eq("m/s").all()
assert thermal["thermal_unit"].eq("pct").all()

print("\nALL THREE LOADERS PASSED!")
print("Official data is ready for the next integration stage.")
