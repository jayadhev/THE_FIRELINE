
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = BASE_DIR / "data" / "official" / "blackout"

REFERENCE_WEATHER = OFFICIAL_DIR / "core_reference" / "weather.csv"
WEATHER_PACKETS = OFFICIAL_DIR / "weather_packets.csv"


def convert_wind_to_ms(df):
    df = df.copy()

    df["wind_speed"] = pd.to_numeric(
        df["wind_speed"], errors="coerce"
    )

    units = df["speed_unit"].str.lower().str.strip()

    if (~units.isin(["m/s", "km/h"])).any():
        raise ValueError("Unknown wind speed units found.")

    df["wind_speed_original"] = df["wind_speed"]
    df["speed_unit_original"] = df["speed_unit"]

    kmh_mask = units == "km/h"
    df.loc[kmh_mask, "wind_speed"] /= 3.6

    df["speed_unit"] = "m/s"
    df["wind_speed_quality_flag"] = "valid"

    df.loc[
        df["wind_speed"] > 30,
        "wind_speed_quality_flag"
    ] = "extreme_review"

    df.loc[
        df["wind_speed"] < 0,
        "wind_speed"
    ] = pd.NA

    df.loc[
        df["wind_speed"].isna(),
        "wind_speed_quality_flag"
    ] = "missing_or_invalid"

    return df


def load_reference_weather():
    if not REFERENCE_WEATHER.exists():
        raise FileNotFoundError(REFERENCE_WEATHER)

    return convert_wind_to_ms(
        pd.read_csv(REFERENCE_WEATHER)
    )


def load_weather_packets(scenario_id, cutoff_step):
    if not WEATHER_PACKETS.exists():
        raise FileNotFoundError(WEATHER_PACKETS)

    df = pd.read_csv(WEATHER_PACKETS)

    required = [
        "scenario_id", "packet_id", "station_id",
        "event_step", "available_step", "x_m", "y_m",
        "wind_speed", "speed_unit", "wind_from_deg",
        "temp_c", "humidity_pct"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing weather columns: {missing}")

    df = df[df["scenario_id"] == scenario_id].copy()

    if df.empty:
        raise ValueError(f"No weather packets found for {scenario_id}")

    df = df[df["available_step"] <= cutoff_step].copy()
    df = convert_wind_to_ms(df)

    for column in ["wind_from_deg", "temp_c", "humidity_pct"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df.loc[
        ~df["wind_from_deg"].between(0, 360),
        "wind_from_deg"
    ] = pd.NA

    df.loc[
        ~df["humidity_pct"].between(0, 100),
        "humidity_pct"
    ] = pd.NA

    return df.sort_values(
        ["available_step", "event_step", "packet_id"]
    ).reset_index(drop=True)


if __name__ == "__main__":

    print("\nTHE FIRELINE OFFICIAL WEATHER PROCESSOR")
    print("=" * 48)

    reference = load_reference_weather()

    print("\nREFERENCE WEATHER")
    print("Records:", len(reference))
    print("Stations:", reference["station_id"].nunique())
    print("Wind unit:", reference["speed_unit"].unique())
    print("Missing wind:", reference["wind_speed"].isna().sum())

    packets = load_weather_packets("CAL01", 18)

    print("\nCAL01 WEATHER AT STEP 18")
    print("Packets:", len(packets))
    print("Latest available step:", packets["available_step"].max())
    print("Wind units:", packets["speed_unit"].unique())

    print("\nWind quality flags:")
    print(packets["wind_speed_quality_flag"].value_counts())

    print("\nExtreme readings:")
    extreme = packets[
        packets["wind_speed_quality_flag"] == "extreme_review"
    ]

    if extreme.empty:
        print("No extreme readings.")
    else:
        print(
            extreme[
                [
                    "packet_id", "station_id",
                    "wind_speed_original",
                    "speed_unit_original",
                    "wind_speed",
                    "wind_speed_quality_flag"
                ]
            ].to_string(index=False)
        )

    print("\nWEATHER PROCESSOR TEST COMPLETED!")
