
import pandas as pd

from modules.official_data_loader import load_official_terrain
from modules.official_thermal_loader import load_thermal_packets


def build_thermal_grid(scenario_id="CAL01", cutoff_step=18):

    # Load the complete terrain grid
    terrain = load_official_terrain().copy()

    # Load only thermal observations available at this checkpoint
    thermal = load_thermal_packets(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step
    ).copy()

    # Keep only valid readings with positive sensor quality
    valid = thermal[
        thermal["thermal_value"].notna()
        & thermal["quality_hint"].notna()
        & (thermal["quality_hint"] > 0)
    ].copy()

    if valid.empty:
        raise ValueError("No valid thermal readings available.")

    # Find the latest observation time for each cell
    latest_steps = valid.groupby("cell_id")["event_step"].max()

    valid = valid.merge(
        latest_steps.rename("latest_event_step"),
        on="cell_id"
    )

    # Keep observations from the latest event time only
    latest = valid[
        valid["event_step"] == valid["latest_event_step"]
    ].copy()

    # Quality-weighted thermal aggregation
    latest["weighted_value"] = (
        latest["thermal_value"] * latest["quality_hint"]
    )

    latest["weighted_quality"] = latest["quality_hint"]

    grouped = latest.groupby("cell_id").agg(
        weighted_sum=("weighted_value", "sum"),
        quality_sum=("weighted_quality", "sum"),
        thermal_packet_count=("packet_id", "count"),
        thermal_source_count=("source_id", "nunique"),
        latest_event_step=("event_step", "max")
    ).reset_index()

    grouped["thermal_value"] = (
        grouped["weighted_sum"] / grouped["quality_sum"]
    )

    grouped["thermal_age_steps"] = (
        cutoff_step - grouped["latest_event_step"]
    )

    grouped["thermal_observed"] = True

    grouped = grouped.drop(
        columns=["weighted_sum", "quality_sum"]
    )

    # Attach thermal observations to the terrain grid
    result = terrain.merge(
        grouped,
        on="cell_id",
        how="left"
    )

    # Distinguish observed and unobserved cells
    result["thermal_observed"] = (
        result["thermal_observed"].fillna(False).astype(bool)
    )

    result["thermal_packet_count"] = (
        result["thermal_packet_count"].fillna(0).astype(int)
    )

    result["thermal_source_count"] = (
        result["thermal_source_count"].fillna(0).astype(int)
    )

    print("\nTHERMAL GRID INTEGRATION")
    print("=" * 48)

    print("Scenario:", scenario_id)
    print("Checkpoint:", cutoff_step)
    print("Total terrain cells:", len(result))

    print(
        "Cells with valid thermal observations:",
        result["thermal_observed"].sum()
    )

    print(
        "Cells without valid thermal observations:",
        (~result["thermal_observed"]).sum()
    )

    print(
        "Thermal coverage percentage:",
        round(result["thermal_observed"].mean() * 100, 2)
    )

    print(
        "Average thermal value:",
        round(result["thermal_value"].mean(), 2)
    )

    print("\nThermal observation age:")
    print(result["thermal_age_steps"].describe())

    print("\nSample integrated cells:")
    print(
        result[
            [
                "cell_id",
                "row",
                "col",
                "thermal_value",
                "thermal_observed",
                "thermal_packet_count",
                "thermal_source_count",
                "thermal_age_steps"
            ]
        ].head(15).to_string(index=False)
    )

    return result


if __name__ == "__main__":

    grid = build_thermal_grid(
        scenario_id="CAL01",
        cutoff_step=18
    )

    print("\nTHERMAL GRID INTEGRATION COMPLETED!")
