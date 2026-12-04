import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_historical as training


LOCATION = {"id": "lincoln", "name": "Lincoln", "timezone": "Europe/London"}


def sample_payload():
    dates = [
        f"{year}-12-{day:02d}"
        for year in range(training.FIRST_YEAR, training.LAST_YEAR + 1)
        for day in range(1, 26)
    ]
    return {
        "timezone": "Europe/London",
        "daily_units": dict(zip(training.VARIABLES, training.UNITS)),
        "daily": {
            "time": dates,
            "temperature_2m_mean": [2.0] * len(dates),
            "temperature_2m_min": [-1.0] * len(dates),
            "precipitation_sum": [1.0] * len(dates),
            "snowfall_sum": [0.0] * len(dates),
        },
    }


class HistoricalRecordsTests(unittest.TestCase):
    def test_rate_limit_reports_resume_guidance(self):
        location = {**LOCATION, "latitude": 53.2307, "longitude": -0.5406}
        error = HTTPError("https://example.test", 429, "Too Many Requests", {"Retry-After": "60"}, None)
        self.addCleanup(error.close)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(training, "urlopen", side_effect=error), patch.object(training.time, "sleep") as sleep:
                with self.assertRaisesRegex(ValueError, "Retry-After: 60.*completed downloads will be reused"):
                    training.download_or_load(location, Path(directory))
                sleep.assert_called_once_with(61)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_christmas_day_weather_is_only_used_for_target(self):
        payload = sample_payload()
        index = payload["daily"]["time"].index("2010-12-25")
        payload["daily"]["temperature_2m_mean"][index] = -100.0
        payload["daily"]["snowfall_sum"][index] = 2.0
        record = next(row for row in training.build_records(LOCATION, payload) if row["year"] == 2010)
        self.assertEqual(record["mean_temperature_c"], 2.0)
        self.assertEqual(record["snowfall_cm"], 0.0)
        self.assertEqual(record[training.TARGET], 1)

    def test_missing_weather_is_not_treated_as_no_snow(self):
        payload = sample_payload()
        index = payload["daily"]["time"].index("2010-12-25")
        payload["daily"]["snowfall_sum"][index] = None
        with self.assertRaisesRegex(ValueError, "missing or invalid snowfall_sum"):
            training.build_records(LOCATION, payload)

    def test_duplicate_dates_are_rejected(self):
        payload = sample_payload()
        payload["daily"]["time"][0] = payload["daily"]["time"][1]
        with self.assertRaisesRegex(ValueError, "duplicate dates"):
            training.build_records(LOCATION, payload)

    def test_years_are_held_out_for_evaluation(self):
        payload = sample_payload()
        for year in range(training.FIRST_YEAR, training.LAST_YEAR + 1, 2):
            index = payload["daily"]["time"].index(f"{year}-12-25")
            payload["daily"]["snowfall_sum"][index] = 1.0
        records = training.build_records(LOCATION, payload)
        _, metrics = training.train_and_evaluate(records)
        self.assertEqual(metrics["training_samples"], 40)
        self.assertEqual(metrics["test_samples"], 10)
        self.assertEqual(metrics["training_frequency_baseline_probability"], 0.5)
        self.assertEqual(metrics["test_snow_events"], 5)


if __name__ == "__main__":
    unittest.main()
