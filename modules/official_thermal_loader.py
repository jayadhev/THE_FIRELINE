
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = BASE_DIR / "data" / "official" / "blackout"
THERMAL_PACKETS = OFFICIAL_DIR / "thermal_packets.csv"


def load_thermal_packets(scenario_id, cutoff_step):

    if not THERMAL_PACKETS.exists():
        raise FileNotFoundError(THERMAL_PACKETS)

    df = pd.read_csv(THERMAL_PACKETS)

    required = [
        "scenario_id",
        "packet_id",
        "source_id",
        "cell_id",
        "event_step",
        "available_step",
        "thermal_value",
        "thermal_unit",
        "quality_hint"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing thermal columns: {missing}")

    # Select requested scenario
    df = df[df["scenario_id"] == scenario_id].copy()

    if df.empty:
        raise ValueError(f"No thermal packets found for {scenario_id}")

    # Only use observations that have occurred AND arrived by cutoff.
    df = df[
        (df["event_step"] <= cutoff_step)
        & (df["available_step"] <= cutoff_step)
    ].copy()

    # Convert numeric fields
    df["thermal_value"] = pd.to_numeric(
        df["thermal_value"], errors="coerce"
    )

    df["quality_hint"] = pd.to_numeric(
        df["quality_hint"], errors="coerce"
    )

    # Normalize thermal units to percentage
    units = df["thermal_unit"].str.lower().str.strip()

    invalid_units = ~units.isin(["pct", "fraction"])

    if invalid_units.any():
        raise ValueError("Unknown thermal units found.")

    fraction_mask = units == "fraction"

    df.loc[fraction_mask, "thermal_value"] *= 100

    df["thermal_unit"] = "pct"

    # Remove invalid sensor values
    df.loc[
        df["thermal_value"] == -999,
        "thermal_value"
    ] = pd.NA

    df.loc[
        ~df["thermal_value"].between(0, 100),
        "thermal_value"
    ] = pd.NA

    # Preserve missing or invalid quality information
    df.loc[
        ~df["quality_hint"].between(0, 1),
        "quality_hint"
    ] = pd.NA

    return df.sort_values(
        ["available_step", "event_step", "packet_id"]
    ).reset_index(drop=True)


if __name__ == "__main__":

    print("\nTHE FIRELINE OFFICIAL THERMAL PROCESSOR")
    print("=" * 48)

    packets = load_thermal_packets(
        scenario_id="CAL01",
        cutoff_step=18
    )

    print("\nCAL01 THERMAL DATA AT CHECKPOINT 18")

    print("Available packets:", len(packets))

    print(
        "Latest event step:",
        packets["event_step"].max()
    )

    print(
        "Latest available step:",
        packets["available_step"].max()
    )

    print(
        "Future packets included:",
        (
            (packets["event_step"] > 18)
            | (packets["available_step"] > 18)
        ).sum()
    )

    print(
        "Thermal unit:",
        packets["thermal_unit"].unique()
    )

    print(
        "Missing thermal values:",
        packets["thermal_value"].isna().sum()
    )

    print(
        "Missing quality values:",
        packets["quality_hint"].isna().sum()
    )

    print("\nThermal value statistics:")
    print(packets["thermal_value"].describe())

    print("\nSensor source distribution:")
    print(packets["source_id"].value_counts())

    print("\nSample normalized packets:")

    print(
        packets[
            [
                "packet_id",
                "source_id",
                "cell_id",
                "event_step",
                "available_step",
                "thermal_value",
                "thermal_unit",
                "quality_hint"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nTHERMAL PROCESSOR TEST COMPLETED!")
