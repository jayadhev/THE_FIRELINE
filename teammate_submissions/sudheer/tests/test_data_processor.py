
import unittest
from pathlib import Path

from modules.data_processor import load_and_process_data


class TestDataProcessor(unittest.TestCase):

    def test_clean_dataset(self):
        file_path = Path("data/demo_environment_clean.csv")

        result = load_and_process_data(file_path)

        self.assertEqual(len(result["data"]), 100)
        self.assertEqual(result["metadata"]["data_type"], "SYNTHETIC_DEMO")
        self.assertIn("temperature_c", result["data"].columns)
        self.assertIn("humidity_pct", result["data"].columns)

    def test_messy_dataset(self):
        file_path = Path("data/demo_environment_messy.csv")

        result = load_and_process_data(file_path)

        self.assertEqual(result["report"]["original_rows"], 101)
        self.assertEqual(result["report"]["duplicates_removed"], 1)
        self.assertEqual(len(result["data"]), 100)

    def test_column_standardization(self):
        file_path = Path("data/demo_environment_messy.csv")

        result = load_and_process_data(file_path)

        expected_columns = [
            "rainfall_mm",
            "soil_moisture",
            "elevation_m",
            "data_type"
        ]

        for column in expected_columns:
            self.assertIn(column, result["data"].columns)

    def test_invalid_coordinates(self):
        file_path = Path("data/demo_environment_messy.csv")

        result = load_and_process_data(file_path)

        self.assertTrue(result["data"]["latitude"].isna().sum() >= 1)
        self.assertTrue(result["data"]["longitude"].isna().sum() >= 1)


if __name__ == "__main__":
    unittest.main()
