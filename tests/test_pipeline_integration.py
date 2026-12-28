import time
from datetime import datetime
from pathlib import Path

import polars as pl
from dagster import materialize

from backend.pipeline.assets import (
    DEAD_LETTER_DIR,
    GOLD_DIR,
    INCIDENTS_DIR,
    SILVER_DIR,
    gold_dataset,
    quality_gate,
    raw_dataset,
    silver_dataset,
)
from backend.pipeline.datasets import ACTIVE_DATASET

# These fixtures use the weather schema, so they assume the default dataset.
DATASET_NAME = ACTIVE_DATASET.name

CLEAN_ROWS = [
    {"city": "Madrid", "temperature_c": 18.0, "windspeed_kmh": 12.0, "weathercode": 1, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "London", "temperature_c": 15.0, "windspeed_kmh": 20.0, "weathercode": 3, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "Paris", "temperature_c": 16.0, "windspeed_kmh": 18.0, "weathercode": 2, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "Berlin", "temperature_c": 14.0, "windspeed_kmh": 22.0, "weathercode": 1, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "Rome", "temperature_c": 20.0, "windspeed_kmh": 10.0, "weathercode": 0, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
]

BAD_ROW = {"temperature_c": 999.0, "windspeed_kmh": 12.0, "weathercode": 1, "is_day": 1, "fetch_time": "2026-01-01T12:00"}


def _write_silver_file(rows: list[dict]) -> Path:
    """Writes a controlled silver Parquet file directly, bypassing raw_weather/silver_weather."""
    df = pl.DataFrame(rows).with_columns(
        pl.col("temperature_c").cast(pl.Float64),
        pl.col("windspeed_kmh").cast(pl.Float64),
        pl.col("weathercode").cast(pl.Int64),
        pl.col("is_day").cast(pl.Int64),
        pl.lit("test_fixture.parquet").alias("source_file"),
    )

    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = SILVER_DIR / f"{DATASET_NAME}_{timestamp}.parquet"
    df.write_parquet(path)
    time.sleep(0.01)  # keep successive fixture filenames strictly ordered
    return path


def _make_clean_silver_file() -> Path:
    return _write_silver_file(CLEAN_ROWS)


def _poison_silver_file(n_bad_rows: int) -> Path:
    good = CLEAN_ROWS[: len(CLEAN_ROWS) - n_bad_rows]
    bad = [dict(BAD_ROW, city=f"BadCity{i}") for i in range(n_bad_rows)]
    return _write_silver_file(good + bad)


def _snapshot(directory: Path, pattern: str) -> set[str]:
    directory.mkdir(parents=True, exist_ok=True)
    return {p.name for p in directory.glob(pattern)}


def _materialize_gate_and_gold(raise_on_error: bool):
    return materialize(
        assets=[raw_dataset, silver_dataset, quality_gate, gold_dataset],
        selection=[quality_gate, gold_dataset],
        raise_on_error=raise_on_error,
    )


def test_happy_path_promotes_to_gold():
    _make_clean_silver_file()
    gold_before = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")

    result = _materialize_gate_and_gold(raise_on_error=True)

    assert result.success
    gold_after = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")
    assert gold_after - gold_before, "Expected a new gold file"


def test_quarantine_path_isolates_bad_rows():
    _poison_silver_file(n_bad_rows=2)
    dl_before = _snapshot(DEAD_LETTER_DIR, "quarantine_*.parquet")
    gold_before = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")

    result = _materialize_gate_and_gold(raise_on_error=True)

    assert result.success
    dl_after = _snapshot(DEAD_LETTER_DIR, "quarantine_*.parquet")
    gold_after = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")
    assert dl_after - dl_before, "Expected a new dead-letter file"
    assert gold_after - gold_before, "3 clean rows should still clear min_row_count and promote to gold"


def test_failure_path_blocks_gold_and_writes_incident():
    _poison_silver_file(n_bad_rows=3)
    gold_before = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")
    incidents_before = _snapshot(INCIDENTS_DIR, "incident_*.json")

    result = _materialize_gate_and_gold(raise_on_error=False)

    assert not result.success
    gold_after = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")
    incidents_after = _snapshot(INCIDENTS_DIR, "incident_*.json")
    assert not (gold_after - gold_before), "Gold should not be promoted when the quality gate fails"
    assert incidents_after - incidents_before, "Expected a new incident report"
