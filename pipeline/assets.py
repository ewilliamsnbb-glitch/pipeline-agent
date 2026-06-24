import pandas as pd
import requests
from datetime import datetime
from pathlib import Path
from dagster import asset, AssetExecutionContext

BRONZE_DIR = Path("data/bronze")

CITIES = {
    "Madrid": {"latitude": 40.4168, "longitude": -3.7038},
    "London": {"latitude": 51.5074, "longitude": -0.1278},
    "Paris":  {"latitude": 48.8566, "longitude": 2.3522},
    "Berlin": {"latitude": 52.5200, "longitude": 13.4050},
    "Rome":   {"latitude": 41.9028, "longitude": 12.4964},
}


def fetch_city_weather(city: str, coords: dict) -> dict:
    """
    Fetches current weather for one city from Open-Meteo.
    Returns a flat dict of the fields we care about.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={coords['latitude']}"
        f"&longitude={coords['longitude']}"
        f"&current_weather=true"
    )
    response = requests.get(url, timeout=10)
    response.raise_for_status()

    weather = response.json()["current_weather"]

    return {
        "city":           city,
        "temperature_c":  weather["temperature"],
        "windspeed_kmh":  weather["windspeed"],
        "weathercode":    weather["weathercode"],
        "is_day":         weather["is_day"],
        "fetch_time":     weather["time"],
    }


@asset
def raw_weather(context: AssetExecutionContext) -> pd.DataFrame:
    """
    Fetches current weather for all cities and writes raw data
    to a timestamped Parquet file in the bronze layer.
    """
    context.log.info("Starting weather ingestion for all cities")

    records = []
    for city, coords in CITIES.items():
        record = fetch_city_weather(city, coords)
        records.append(record)
        context.log.info(f"Fetched: {city} — {record['temperature_c']}°C")

    df = pd.DataFrame(records)

    # Write to bronze layer with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = BRONZE_DIR / f"weather_{timestamp}.parquet"
    df.to_parquet(output_path, index=False)

    context.log.info(f"Bronze file written: {output_path}")
    context.log.info(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    return df


from dagster import asset, AssetExecutionContext, AssetIn
import numpy as np

SILVER_DIR = Path("data/silver")

EXPECTED_COLUMNS = {
    "city":          "string",
    "temperature_c": "float64",
    "windspeed_kmh": "float64",
    "weathercode":   "int64",
    "is_day":        "int64",
    "fetch_time":    "string",
}


def _load_latest_bronze() -> pd.DataFrame:
    """
    Reads the most recently written bronze Parquet file.
    Raises if no bronze files exist.
    """
    files = sorted(BRONZE_DIR.glob("weather_*.parquet"))
    if not files:
        raise FileNotFoundError(
            "No bronze files found. Run raw_weather first."
        )
    return pd.read_parquet(files[-1]), files[-1].name


def _validate_columns(df: pd.DataFrame) -> None:
    """
    Checks that all expected columns are present.
    Raises immediately if any are missing — this is a structural problem.
    """
    missing = set(EXPECTED_COLUMNS.keys()) - set(df.columns)
    if missing:
        raise ValueError(
            f"Bronze data is missing expected columns: {missing}"
        )


def _cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Explicitly casts each column to its expected type.
    If a cast fails, the error surfaces here — not silently downstream.
    """
    df = df.copy()
    for col, dtype in EXPECTED_COLUMNS.items():
        try:
            df[col] = df[col].astype(dtype)
        except Exception as e:
            raise ValueError(
                f"Failed to cast column '{col}' to {dtype}: {e}"
            )
    return df


def _handle_nulls(df: pd.DataFrame, context: AssetExecutionContext) -> pd.DataFrame:
    """
    Checks for nulls in numeric columns.
    Logs a warning for each, fills with column median.
    In Session 5 we will quarantine these rows instead.
    """
    numeric_cols = ["temperature_c", "windspeed_kmh", "weathercode", "is_day"]
    df = df.copy()
    for col in numeric_cols:
        null_count = df[col].isna().sum()
        if null_count > 0:
            median_val = df[col].median()
            context.log.warning(
                f"Column '{col}' has {null_count} null(s) — filling with median ({median_val})"
            )
            df[col] = df[col].fillna(median_val)
    return df


@asset(deps=[raw_weather])
def silver_weather(context: AssetExecutionContext) -> pd.DataFrame:
    """
    Reads the latest bronze file, validates structure, casts types,
    handles nulls, and writes a clean Parquet file to the silver layer.
    """
    context.log.info("Starting silver transformation")

    # Load
    df, source_filename = _load_latest_bronze()
    context.log.info(f"Loaded bronze file: {source_filename} — {df.shape[0]} rows")

    # Validate structure
    _validate_columns(df)
    context.log.info("Column structure validated")

    # Cast types
    df = _cast_types(df)
    context.log.info("Types cast successfully")

    # Handle nulls
    df = _handle_nulls(df, context)

    # Add a provenance column — where did this silver row come from?
    df["source_file"] = source_filename

    # Write to silver layer
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = SILVER_DIR / f"weather_{timestamp}.parquet"
    df.to_parquet(output_path, index=False)

    context.log.info(f"Silver file written: {output_path}")
    context.log.info(f"Final shape: {df.shape[0]} rows × {df.shape[1]} columns")

    return df