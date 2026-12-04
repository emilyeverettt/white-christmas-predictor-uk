"""Train a research-only model of ERA5 snowfall at city-centre grid points.

Run from the project directory:
    py -m pip install -r requirements.txt
    py scripts/train_historical.py

The target is modelled snowfall on 25 December, not observed snow or sleet
anywhere in a city. Inputs use only 1–24 December reanalysis, not forecasts.
"""

import csv
import json
import math
import pickle
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent.parent
API_URL = "https://archive-api.open-meteo.com/v1/archive"
FIRST_YEAR = 1976
LAST_YEAR = 2025
TEST_FIRST_YEAR = 2016
VARIABLES = (
    "temperature_2m_mean",
    "temperature_2m_min",
    "precipitation_sum",
    "snowfall_sum",
)
UNITS = ("°C", "°C", "mm", "cm")
FEATURES = (
    "location_id",
    "mean_temperature_c",
    "minimum_temperature_c",
    "precipitation_mm",
    "snowfall_cm",
)
TARGET = "modelled_snowfall_on_christmas"


def request_parameters(location):
    return {
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "start_date": f"{FIRST_YEAR}-12-01",
        "end_date": f"{LAST_YEAR}-12-25",
        "daily": ",".join(VARIABLES),
        "timezone": location["timezone"],
        "models": "era5",
    }


def download_or_load(location, raw_dir):
    params = request_parameters(location)
    path = raw_dir / f"{location['id']}_{FIRST_YEAR}_{LAST_YEAR}.json"
    if path.exists():
        with path.open(encoding="utf-8") as file:
            cached = json.load(file)
        if cached["request"] != params:
            raise ValueError(f"{path}: cached request does not match location or parameters")
        return cached["response"]

    url = f"{API_URL}?{urlencode(params)}"
    print(f"Downloading {location['name']}...", flush=True)
    for attempt in range(2):
        try:
            with urlopen(url, timeout=120) as response:
                payload = json.load(response)
            break
        except HTTPError as error:
            if error.code != 429:
                raise
            retry_after = error.headers.get("Retry-After")
            if attempt == 0 and retry_after and retry_after.isdigit() and int(retry_after) <= 120:
                print(f"Rate limited; retrying in {retry_after} seconds...", flush=True)
                time.sleep(int(retry_after) + 1)
                continue
            wait = f" Retry-After: {retry_after}." if retry_after else ""
            raise ValueError(
                f"Open-Meteo rate limit reached.{wait} "
                "Wait before rerunning; completed downloads will be reused."
            ) from error
    # Validate before saving so failed downloads are never cached as successes.
    build_records(location, payload)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump({
            "source": API_URL,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "request": params,
            "response": payload,
        }, file)
    return payload


def build_records(location, payload):
    if payload.get("timezone") != location["timezone"]:
        raise ValueError(f"{location['name']}: unexpected response timezone")
    daily = payload["daily"]
    dates = daily["time"]
    units = payload["daily_units"]
    for variable, expected_unit in zip(VARIABLES, UNITS):
        if units.get(variable) != expected_unit:
            raise ValueError(f"{location['name']}: unexpected unit for {variable}")
        if len(daily[variable]) != len(dates):
            raise ValueError(f"{location['name']}: inconsistent length for {variable}")
    if len(set(dates)) != len(dates):
        raise ValueError(f"{location['name']}: duplicate dates")
    index = {day: i for i, day in enumerate(dates)}

    def value(day, variable):
        if day not in index:
            raise ValueError(f"{location['name']}: missing date {day}")
        result = daily[variable][index[day]]
        if isinstance(result, bool) or not isinstance(result, (int, float)) or not math.isfinite(result):
            raise ValueError(f"{location['name']}: missing or invalid {variable} on {day}")
        if variable in ("precipitation_sum", "snowfall_sum") and result < 0:
            raise ValueError(f"{location['name']}: negative {variable} on {day}")
        return result

    records = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        days = [date(year, 12, day).isoformat() for day in range(1, 25)]
        christmas = date(year, 12, 25).isoformat()
        records.append({
            "location_id": location["id"],
            "year": year,
            "mean_temperature_c": sum(value(day, VARIABLES[0]) for day in days) / 24,
            "minimum_temperature_c": min(value(day, VARIABLES[1]) for day in days),
            "precipitation_mm": sum(value(day, VARIABLES[2]) for day in days),
            "snowfall_cm": sum(value(day, VARIABLES[3]) for day in days),
            TARGET: int(value(christmas, "snowfall_sum") > 0),
        })
    return records


def model():
    return Pipeline([
        ("features", ColumnTransformer([
            ("location", OneHotEncoder(handle_unknown="ignore"), [0]),
            ("weather", StandardScaler(), [1, 2, 3, 4]),
        ])),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def features(records):
    return [[row[name] for name in FEATURES] for row in records]


def train_and_evaluate(records):
    train = [row for row in records if row["year"] < TEST_FIRST_YEAR]
    test = [row for row in records if row["year"] >= TEST_FIRST_YEAR]
    if not train or not test:
        raise ValueError("Both training and held-out years must have records")
    train_labels = [row[TARGET] for row in train]
    test_labels = [row[TARGET] for row in test]
    if set(train_labels) != {0, 1}:
        raise ValueError("Training data needs both snowy and non-snowy Christmases")

    evaluation_model = model()
    evaluation_model.fit(features(train), train_labels)
    probabilities = evaluation_model.predict_proba(features(test))[:, 1]
    baseline = sum(train_labels) / len(train_labels)
    metrics = {
        "target": "ERA5 modelled snowfall > 0 cm on 25 December at the selected grid point",
        "limitations": "Research proxy only; not observed snow or sleet across a city.",
        "training_years": f"{FIRST_YEAR}-{TEST_FIRST_YEAR - 1}",
        "test_years": f"{TEST_FIRST_YEAR}-{LAST_YEAR}",
        "training_samples": len(train),
        "test_samples": len(test),
        "test_snow_events": sum(test_labels),
        "model_brier_score": float(brier_score_loss(test_labels, probabilities)),
        "training_frequency_baseline_probability": baseline,
        "baseline_brier_score": float(brier_score_loss(test_labels, [baseline] * len(test))),
        "note": "Lower Brier score is better. A single time split does not establish calibration.",
        "saved_model_training_years": f"{FIRST_YEAR}-{LAST_YEAR}",
    }
    final_model = model()
    final_model.fit(features(records), [row[TARGET] for row in records])
    return final_model, metrics


def main():
    with (ROOT / "data" / "locations.json").open(encoding="utf-8") as file:
        locations = json.load(file)
    ids = [location["id"] for location in locations]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Location IDs must be non-empty and unique")
    records = []
    for location in locations:
        if not location["id"].isalnum():
            raise ValueError(f"Invalid location ID: {location['id']!r}")
        payload = download_or_load(location, ROOT / "data" / "raw")
        records.extend(build_records(location, payload))

    fitted_model, metrics = train_and_evaluate(records)
    processed = ROOT / "data" / "processed"
    models = ROOT / "models"
    processed.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    with (processed / "training_data.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["location_id", "year", *FEATURES[1:], TARGET])
        writer.writeheader()
        writer.writerows(records)
    with (models / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")
    with (models / "snowfall_proxy.pkl").open("wb") as file:
        pickle.dump({"model": fitted_model, "feature_order": FEATURES, "metadata": metrics}, file)
    print(json.dumps(metrics, indent=2))
    print("Saved dataset, evaluation and research model. Do not load pickle files from untrusted sources.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        sys.exit(1)
