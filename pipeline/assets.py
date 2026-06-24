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

import json
from pipeline.analyse import run_analysis

GOLD_DIR = Path("data/gold")
REPORTS_DIR = Path("data/reports")
REPORTS_DIR.mkdir(exist_ok=True)

QUALITY_THRESHOLDS = {
    "max_outlier_count":   2,   # fail if more than 2 outliers in any numeric column
    "max_null_rate":       0.2, # fail if more than 20% nulls in any column
    "min_row_count":       3,   # fail if fewer than 3 cities returned
}


def _check_quality(analysis, context: AssetExecutionContext) -> list[str]:
    """
    Applies threshold policy to a DatasetAnalysis object.
    Returns a list of failure reasons. Empty list means pass.
    """
    failures = []

    # Check row count
    row_count = analysis.schema_profile.n_rows
    if row_count < QUALITY_THRESHOLDS["min_row_count"]:
        failures.append(
            f"Row count too low: {row_count} < {QUALITY_THRESHOLDS['min_row_count']}"
        )

    # Check outliers
    for col_outlier in analysis.outlier_report.columns:
        if col_outlier.outlier_count > QUALITY_THRESHOLDS["max_outlier_count"]:
            failures.append(
                f"Outliers in '{col_outlier.name}': {col_outlier.outlier_count} exceed threshold of {QUALITY_THRESHOLDS['max_outlier_count']}"
            )

    # Check null rates
    for col_profile in analysis.schema_profile.columns:
        null_rate = col_profile.null_count / row_count if row_count > 0 else 0
        if null_rate > QUALITY_THRESHOLDS["max_null_rate"]:
            failures.append(
                f"Null rate in '{col_profile.name}': {null_rate:.1%} exceeds threshold of {QUALITY_THRESHOLDS['max_null_rate']:.1%}"
            )

    return failures


@asset(deps=[silver_weather])
def quality_gate(context: AssetExecutionContext) -> None:
    """
    Runs the EDA analysis layer on the latest silver dataset.
    Writes a quality report JSON.
    Raises an error if quality thresholds are breached — blocking gold promotion.
    """
    context.log.info("Loading latest silver file")

    # Load latest silver file
    files = sorted(SILVER_DIR.glob("weather_*.parquet"))
    if not files:
        raise FileNotFoundError("No silver files found.")
    latest = files[-1]
    df = pd.read_parquet(latest)
    context.log.info(f"Loaded: {latest.name} — {df.shape[0]} rows")

    # Drop the provenance column before analysis — it's metadata, not data
    df_for_analysis = df.drop(columns=["source_file"], errors="ignore")

    # Run the full EDA analysis
    context.log.info("Running EDA analysis layer")
    analysis = run_analysis(df_for_analysis, dataset_name="silver_weather")

    # Serialise the full report to JSON — always, pass or fail
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"quality_report_{timestamp}.json"
    report_path.write_text(analysis.model_dump_json(indent=2))
    context.log.info(f"Quality report written: {report_path}")

    # Apply threshold policy
    failures = _check_quality(analysis, context)

    if failures:
        failure_summary = "\n".join(f"  - {f}" for f in failures)
        context.log.error(f"Quality gate FAILED:\n{failure_summary}")
        raise ValueError(
            f"Quality gate failed with {len(failures)} issue(s):\n{failure_summary}"
        )

    context.log.info("Quality gate PASSED — silver data is clean")