
import pandas as pd
from pathlib import Path

root = Path("data/official/blackout")
output = Path("outputs/blackout_schema_report.txt")

output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", encoding="utf-8") as report:

    for file_path in sorted(root.rglob("*.csv")):

        try:
            data = pd.read_csv(file_path)

            report.write("\n" + "=" * 60 + "\n")
            report.write(f"FILE: {file_path.relative_to(root)}\n")
            report.write(f"ROWS: {len(data)}\n")
            report.write(f"COLUMNS: {list(data.columns)}\n")
            report.write(f"MISSING: {data.isna().sum().to_dict()}\n")
            report.write("SAMPLE:\n")
            report.write(data.head(2).to_string(index=False))
            report.write("\n")

        except Exception as error:
            report.write(f"\nERROR reading {file_path}: {error}\n")

print("Schema report saved:", output)
