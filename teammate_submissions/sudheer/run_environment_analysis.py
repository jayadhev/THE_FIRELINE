from modules.data_processor import load_and_process_data

from modules.environment_mapper import (
    create_environment_grids,
    save_environment_grids
)

from modules.environment_visualization import (
    plot_environment_grid,
    plot_observation_coverage,
    create_environment_report
)


def main():

    print("\n====================================")
    print(" THE FIRELINE")
    print(" ENVIRONMENTAL GRID ANALYSIS")
    print("====================================")

    # 1. Load dataset

    print("\n[1/4] Loading environmental dataset...")

    result = load_and_process_data(
        "data/demo_environment_clean.csv"
    )

    dataframe = result["data"]

    print("Records loaded:", len(dataframe))

    # 2. Create environmental grids

    print("\n[2/4] Creating environmental grids...")

    grids = create_environment_grids(dataframe)

    save_environment_grids(grids)

    print("Environmental grids created.")
    print("Grid dimensions:", grids["temperature_c"].shape)

    # 3. Generate maps

    print("\n[3/4] Generating environmental maps...")

    variables = {
        "temperature_c": (
            "Temperature Distribution",
            "Temperature (C)",
            "temperature_map.png"
        ),

        "humidity_pct": (
            "Humidity Distribution",
            "Humidity (%)",
            "humidity_map.png"
        ),

        "wind_speed_m_s": (
            "Wind Speed Distribution",
            "Wind Speed (m/s)",
            "wind_speed_map.png"
        ),

        "rainfall_mm": (
            "Rainfall Distribution",
            "Rainfall (mm)",
            "rainfall_map.png"
        ),

        "soil_moisture": (
            "Soil Moisture Distribution",
            "Soil Moisture",
            "soil_moisture_map.png"
        ),

        "elevation_m": (
            "Elevation Distribution",
            "Elevation (m)",
            "elevation_map.png"
        )
    }

    for variable, details in variables.items():

        title, label, filename = details

        plot_environment_grid(
            grids,
            variable,
            title,
            label,
            filename
        )

        print("Created:", filename)

    plot_observation_coverage(grids)

    print("Created: observation_coverage.png")

    # 4. Generate report

    print("\n[4/4] Generating environmental report...")

    report = create_environment_report(grids)

    print(report.to_string(index=False))

    print("\nENVIRONMENTAL ANALYSIS COMPLETED")

    print(
        "\nOutput folder: "
        "outputs/environment_visualizations/"
    )

    print("\nNOTE: All inputs are synthetic demonstration data.")


if __name__ == "__main__":
    main()