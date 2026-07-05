import polars as pl
import requests
from datetime import datetime
from pathlib import Path
from dagster import asset, AssetExecutionContext

import json
from dotenv import load_dotenv
from pipeline.agent import run_agent

load_dotenv()

GOLD_DIR = Path("data/gold")
INCIDENTS_DIR = Path("data/incidents")
INCIDENTS_DIR.mkdir(exist_ok=True)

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
def raw_weather(context: AssetExecutionContext) -> pl.DataFrame:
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

    df = pl.DataFrame(records)

    # Write to bronze layer with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = BRONZE_DIR / f"weather_{timestamp}.parquet"
    df.write_parquet(output_path)

    context.log.info(f"Bronze file written: {output_path}")
    context.log.info(f"Shape: {df.height} rows × {df.width} columns")

    return df


SILVER_DIR = Path("data/silver")

EXPECTED_COLUMNS = {
    "city":          pl.Utf8,
    "temperature_c": pl.Float64,
    "windspeed_kmh": pl.Float64,
    "weathercode":   pl.Int64,
    "is_day":        pl.Int64,
    "fetch_time":    pl.Utf8,
}


def _load_latest_bronze() -> tuple[pl.DataFrame, str]:
    """
    Reads the most recently written bronze Parquet file.
    Raises if no bronze files exist.
    """
    files = sorted(BRONZE_DIR.glob("weather_*.parquet"))
    if not files:
        raise FileNotFoundError(
            "No bronze files found. Run raw_weather first."
        )
    return pl.read_parquet(files[-1]), files[-1].name


def _validate_columns(df: pl.DataFrame) -> None:
    """
    Checks that all expected columns are present.
    Raises immediately if any are missing — this is a structural problem.
    """
    missing = set(EXPECTED_COLUMNS.keys()) - set(df.columns)
    if missing:
        raise ValueError(
            f"Bronze data is missing expected columns: {missing}"
        )


def _cast_types(df: pl.DataFrame) -> pl.DataFrame:
    """
    Explicitly casts each column to its expected type.
    If a cast fails, the error surfaces here — not silently downstream.
    """
    try:
        return df.with_columns(
            [pl.col(col).cast(dtype) for col, dtype in EXPECTED_COLUMNS.items()]
        )
    except Exception as e:
        raise ValueError(f"Failed to cast columns to expected types: {e}")


def _handle_nulls(df: pl.DataFrame, context: AssetExecutionContext) -> pl.DataFrame:
    """
    Checks for nulls in numeric columns.
    Logs a warning for each, fills with column median.
    In Session 5 we will quarantine these rows instead.
    """
    numeric_cols = ["temperature_c", "windspeed_kmh", "weathercode", "is_day"]
    for col in numeric_cols:
        null_count = df[col].null_count()
        if null_count > 0:
            median_val = df[col].median()
            context.log.warning(
                f"Column '{col}' has {null_count} null(s) — filling with median ({median_val})"
            )
            df = df.with_columns(pl.col(col).fill_null(median_val))
    return df


@asset(deps=[raw_weather])
def silver_weather(context: AssetExecutionContext) -> pl.DataFrame:
    """
    Reads the latest bronze file, validates structure, casts types,
    handles nulls, and writes a clean Parquet file to the silver layer.
    """
    context.log.info("Starting silver transformation")

    # Load
    df, source_filename = _load_latest_bronze()
    context.log.info(f"Loaded bronze file: {source_filename} — {df.height} rows")

    # Validate structure
    _validate_columns(df)
    context.log.info("Column structure validated")

    # Cast types
    df = _cast_types(df)
    context.log.info("Types cast successfully")

    # Handle nulls
    df = _handle_nulls(df, context)

    # Add a provenance column — where did this silver row come from?
    df = df.with_columns(pl.lit(source_filename).alias("source_file"))

    # Write to silver layer
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = SILVER_DIR / f"weather_{timestamp}.parquet"
    df.write_parquet(output_path)

    context.log.info(f"Silver file written: {output_path}")
    context.log.info(f"Final shape: {df.height} rows × {df.width} columns")

    return df

from pipeline.analyse import run_analysis

REPORTS_DIR = Path("data/reports")
REPORTS_DIR.mkdir(exist_ok=True)

QUALITY_THRESHOLDS = {
    "max_outlier_count":   2,   # fail if more than 2 outliers in any numeric column
    "max_null_rate":       0.2, # fail if more than 20% nulls in any column
    "min_row_count":       3,   # fail if fewer than 3 cities returned
}

from pipeline.agent import run_agent, diagnose_anomaly


def _diagnose_quarantined_rows(
    full_df: pl.DataFrame,
    full_analysis,
    quarantine_df: pl.DataFrame,
    context: AssetExecutionContext,
) -> list[dict]:
    """
    Calls diagnose_anomaly() for each quarantined row's failing column.
    Returns a list of dicts ready for serialisation into the incident report.
    """
    context.log.info(
        f"Diagnosing {quarantine_df.height} quarantined row(s) with LLM"
    )

    diagnoses = []

    for row in quarantine_df.iter_rows(named=True):
        row_id = row["_row_id"]
        reason = row["_quarantine_reason"]
        # The reason looks like "temperature_c=450.0 fails validation"
        # Extract the column name (everything before the first '=')
        col_name = reason.split("=")[0].strip()

        if col_name not in full_df.columns:
            context.log.warning(
                f"Could not identify column for diagnosis: {reason}"
            )
            continue

        try:
            diagnosis = diagnose_anomaly(
                df=full_df,
                analysis=full_analysis,
                column_name=col_name,
                row_index=row_id,
            )
            diagnoses.append({
                "row_index":         int(row_id),
                "city":              row.get("city", "unknown"),
                "column":            col_name,
                "value":             row[col_name],
                "quarantine_reason": reason,
                "diagnosis":         diagnosis.model_dump(),
            })
            context.log.warning(
                f"  Diagnosis [{diagnosis.likely_cause}] for {row.get('city')}: {diagnosis.explanation[:120]}..."
            )
        except Exception as e:
            context.log.error(
                f"Diagnosis failed for row {row_id}: {e}"
            )

    return diagnoses


def _write_incident_report(
    analysis,
    failures: list[str],
    quarantine_diagnoses: list[dict],
    context: AssetExecutionContext
) -> None:
    """
    Calls the LLM agent to generate plain-English insights,
    then writes a structured incident report including
    per-row diagnoses for quarantined data.
    """
    INCIDENTS_DIR.mkdir(exist_ok=True)
    context.log.warning("Generating LLM triage report")

    try:
        insights = run_agent(analysis)
    except Exception as e:
        context.log.error(f"LLM triage failed: {e}")
        insights = []

    incident = {
        "timestamp":              datetime.now().isoformat(),
        "gate_failures":          failures,
        "llm_insights":           [i.model_dump() for i in insights],
        "quarantine_diagnoses":   quarantine_diagnoses,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    incident_path = INCIDENTS_DIR / f"incident_{timestamp}.json"
    incident_path.write_text(json.dumps(incident, indent=2))

    context.log.warning(f"Incident report written: {incident_path}")

    if insights:
        top = insights[0]
        context.log.warning(
            f"Top insight [{top.severity}]: {top.finding} — {top.recommended_action}"
        )

DEAD_LETTER_DIR = Path("data/dead_letter")

ROW_VALIDATION_RULES = {
    "temperature_c": lambda v: -90 <= v <= 60,
    "windspeed_kmh": lambda v: v >= 0,
    "weathercode":   lambda v: v >= 0,
}


def _validate_rows(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Applies row-level validation rules to the silver DataFrame.
    Returns (clean_df, quarantine_df). Both retain the '_row_id' column
    added by the caller so a quarantined row can be re-located later.
    Quarantine rows have an extra '_quarantine_reason' column.
    """
    reasons = []

    for row in df.iter_rows(named=True):
        row_reasons = []
        for col, rule in ROW_VALIDATION_RULES.items():
            value = row.get(col)
            if value is not None:
                if not rule(value):
                    row_reasons.append(f"{col}={value} fails validation")
            else:
                row_reasons.append(f"{col} is null")
        reasons.append("; ".join(row_reasons) if row_reasons else None)

    df = df.with_columns(pl.Series("_quarantine_reason", reasons, dtype=pl.Utf8))

    quarantine_df = df.filter(pl.col("_quarantine_reason").is_not_null())
    clean_df = df.filter(pl.col("_quarantine_reason").is_null()).drop("_quarantine_reason")

    return clean_df, quarantine_df


def _check_quality(analysis, row_count: int, context: AssetExecutionContext) -> list[str]:
    """
    Applies dataset-level threshold policy to a DatasetAnalysis object.
    Returns a list of failure reasons. Empty list means pass.
    """
    failures = []

    # Check row count
    if row_count < QUALITY_THRESHOLDS["min_row_count"]:
        failures.append(
            f"Row count too low after quarantine: {row_count} < {QUALITY_THRESHOLDS['min_row_count']}"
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
    Validates silver data at row level and dataset level.
    - Bad rows are quarantined to the dead-letter queue.
    - Clean rows are analysed against threshold policy.
    - If thresholds are breached, gold promotion is blocked.
    - A quality report JSON is always written.
    """
    context.log.info("Loading latest silver file")

    files = sorted(SILVER_DIR.glob("weather_*.parquet"))
    if not files:
        raise FileNotFoundError("No silver files found.")
    latest = files[-1]
    df = pl.read_parquet(latest)
    context.log.info(f"Loaded: {latest.name} — {df.height} rows")

    # Row-level validation. '_row_id' is a stable handle onto each physical
    # row (Polars has no persistent index) so a quarantined row can be
    # re-located inside full_df later for diagnosis.
    df_for_validation = df.drop("source_file", strict=False).with_row_index("_row_id")
    clean_df, quarantine_df = _validate_rows(df_for_validation)

    context.log.info(
        f"Row validation: {clean_df.height} clean, {quarantine_df.height} quarantined"
    )

    # Run EDA analysis on the FULL silver dataset (before quarantine).
    # '_row_id' is dropped here — it's a synthetic handle, not real data,
    # and shouldn't pollute schema/numeric/correlation reports.
    context.log.info("Running EDA analysis on full silver dataset")
    full_analysis = run_analysis(df_for_validation.drop("_row_id"), dataset_name="silver_weather_full")

    # Diagnose each quarantined row using the LLM
    quarantine_diagnoses = []
    if quarantine_df.height > 0:
        quarantine_diagnoses = _diagnose_quarantined_rows(
            df_for_validation, full_analysis, quarantine_df, context
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dl_path = DEAD_LETTER_DIR / f"quarantine_{timestamp}.parquet"
        quarantine_df.write_parquet(dl_path)
        context.log.warning(
            f"Quarantined {quarantine_df.height} row(s) → {dl_path}"
        )
        for row in quarantine_df.iter_rows(named=True):
            context.log.warning(
                f"  {row.get('city', 'unknown')}: {row['_quarantine_reason']}"
            )
    else:
        context.log.info("No rows quarantined")

    # Re-run analysis on clean rows for the quality gate decision
    clean_for_analysis = clean_df.drop("_row_id")
    analysis = run_analysis(clean_for_analysis, dataset_name="silver_weather") if clean_df.height > 0 else full_analysis

    # Write quality report
    REPORTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"quality_report_{timestamp}.json"
    report_path.write_text(analysis.model_dump_json(indent=2))
    context.log.info(f"Quality report written: {report_path}")

    # Dataset-level threshold check on clean rows
    failures = _check_quality(analysis, clean_df.height, context)

    if failures:
        failure_summary = "\n".join(f"  - {f}" for f in failures)
        context.log.error(f"Quality gate FAILED:\n{failure_summary}")
        _write_incident_report(analysis, failures, quarantine_diagnoses, context)
        raise ValueError(
            f"Quality gate failed with {len(failures)} issue(s):\n{failure_summary}"
        )


@asset(deps=["quality_gate"])
def gold_weather(context: AssetExecutionContext) -> pl.DataFrame:
    """
    Promotes clean silver data to the gold layer.
    Only runs if the quality gate passed.
    Writes the trusted dataset to data/gold/.
    """
    context.log.info("Promoting clean data to gold layer")

    # Load the latest clean silver file
    files = sorted(SILVER_DIR.glob("weather_*.parquet"))
    if not files:
        raise FileNotFoundError("No silver files found for gold promotion.")
    latest = files[-1]
    df = pl.read_parquet(latest).drop("source_file", strict=False)

    # Remove any quarantine column if present
    df = df.drop("_quarantine_reason", strict=False)

    # Add promotion timestamp
    df = df.with_columns(pl.lit(datetime.now().isoformat()).alias("promoted_at"))

    # Write to gold layer
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = GOLD_DIR / f"weather_{timestamp}.parquet"
    df.write_parquet(output_path)

    context.log.info(f"Gold file written: {output_path}")
    context.log.info(f"Promoted {df.height} rows to gold layer")

    return df
