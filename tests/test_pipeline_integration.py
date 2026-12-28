import asyncio
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import httpx
import polars as pl
import pytest
from dagster import FilesystemIOManager, materialize

from backend.api import app
from backend.pipeline import assets
from backend.pipeline.assets import (
    BRONZE_DIR,
    DEAD_LETTER_DIR,
    GOLD_DIR,
    INCIDENTS_DIR,
    REPORTS_DIR,
    SILVER_DIR,
    gold_dataset,
    quality_gate,
    raw_dataset,
    silver_dataset,
)
from backend.pipeline.datasets import ACTIVE_DATASET, EARTHQUAKES, WEATHER

DATASET_NAME = WEATHER.name

CLEAN_ROWS = [
    {"city": "Madrid", "temperature_c": 18.0, "windspeed_kmh": 12.0, "weathercode": 1, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "London", "temperature_c": 15.0, "windspeed_kmh": 20.0, "weathercode": 3, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "Paris", "temperature_c": 16.0, "windspeed_kmh": 18.0, "weathercode": 2, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "Berlin", "temperature_c": 14.0, "windspeed_kmh": 22.0, "weathercode": 1, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
    {"city": "Rome", "temperature_c": 20.0, "windspeed_kmh": 10.0, "weathercode": 0, "is_day": 1, "fetch_time": "2026-01-01T12:00"},
]

BAD_ROW = {"temperature_c": 999.0, "windspeed_kmh": 12.0, "weathercode": 1, "is_day": 1, "fetch_time": "2026-01-01T12:00"}


@pytest.fixture(autouse=True)
def isolated_pipeline(tmp_path, monkeypatch):
    """Use disposable data and exercise the offline diagnosis fallback."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setattr(assets, "DS", WEATHER)


def _write_silver_file(rows: list[dict]) -> Path:
    """Writes a controlled silver Parquet file directly, bypassing raw_dataset/silver_dataset."""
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
    silver = _poison_silver_file(n_bad_rows=2)
    dl_before = _snapshot(DEAD_LETTER_DIR, "quarantine_*.parquet")
    gold_before = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")

    result = _materialize_gate_and_gold(raise_on_error=True)

    assert result.success
    dl_after = _snapshot(DEAD_LETTER_DIR, "quarantine_*.parquet")
    gold_after = _snapshot(GOLD_DIR, f"{DATASET_NAME}_*.parquet")
    assert dl_after - dl_before, "Expected a new dead-letter file"
    assert gold_after - gold_before, "3 clean rows should still clear min_row_count and promote to gold"

    (quarantine_name,) = dl_after - dl_before
    (gold_name,) = gold_after - gold_before
    rejected = pl.read_parquet(DEAD_LETTER_DIR / quarantine_name)
    published = pl.read_parquet(GOLD_DIR / gold_name)
    expected = ["Madrid", "London", "Paris"]
    assert pl.read_parquet(silver).height == 5
    assert rejected["city"].to_list() == ["BadCity0", "BadCity1"]
    assert all("temperature_c" in reason for reason in rejected["_quarantine_reason"])
    assert published["city"].to_list() == expected
    assert set(published.columns) == set(WEATHER.schema) | {"promoted_at"}

    if ACTIVE_DATASET == WEATHER:
        _assert_served_rows(gold_name, "city", expected)


def _assert_served_rows(filename, column, expected):
    async def get_data():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/data")

    response = asyncio.run(get_data())
    assert response.status_code == 200
    payload = response.json()
    assert payload["source_file"] == filename
    assert payload["row_count"] == len(expected)
    assert [row[column] for row in payload["rows"]] == expected


def test_new_silver_batch_does_not_replace_the_approved_rows(monkeypatch):
    _make_clean_silver_file()
    check = assets._check_quality

    def check_then_receive_another_batch(*args, **kwargs):
        failures = check(*args, **kwargs)
        _write_silver_file([dict(CLEAN_ROWS[0], city="Not evaluated")])
        return failures

    monkeypatch.setattr(assets, "_check_quality", check_then_receive_another_batch)
    assert _materialize_gate_and_gold(raise_on_error=True).success
    (gold,) = GOLD_DIR.glob("weather_*.parquet")
    assert pl.read_parquet(gold)["city"].to_list() == [r["city"] for r in CLEAN_ROWS]


def test_earthquake_job_excludes_invalid_magnitude(monkeypatch):
    rows = [
        dict(place=f"Site {i}", magnitude=3.0 + i / 10, depth_km=5.0 + i,
             gap=60.0, rms=0.1, sig=100 + i, mag_type="ml", quake_time="2026-01-01T12:00")
        for i in range(10)
    ]
    rows.insert(3, dict(rows[0], place="Invalid", magnitude=15.0))
    monkeypatch.setattr(assets, "DS", replace(EARTHQUAKES, fetch=lambda: rows))
    result = materialize([raw_dataset, silver_dataset, quality_gate, gold_dataset])
    assert result.success
    (gold,) = GOLD_DIR.glob("earthquakes_*.parquet")
    (quarantine,) = DEAD_LETTER_DIR.glob("quarantine_*.parquet")
    assert pl.read_parquet(quarantine)["place"].to_list() == ["Invalid"]
    expected = [f"Site {i}" for i in range(10)]
    assert pl.read_parquet(gold)["place"].to_list() == expected
    if ACTIVE_DATASET == EARTHQUAKES:
        _assert_served_rows(gold.name, "place", expected)


def test_gold_cannot_reuse_an_approval_from_another_run(tmp_path):
    _make_clean_silver_file()
    job = [raw_dataset, silver_dataset, quality_gate, gold_dataset]
    # Dagster can persist the last output of each asset across runs.
    resources = {"io_manager": FilesystemIOManager(base_dir=str(tmp_path / "io"))}
    assert materialize(job, selection=[quality_gate], resources=resources).success
    result = materialize(job, selection=[gold_dataset], resources=resources, raise_on_error=False)
    assert not result.success
    assert not list(GOLD_DIR.glob("*.parquet"))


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


@pytest.mark.parametrize("bad_count", [2, 3])
def test_same_second_preserves_both_batches(monkeypatch, bad_count):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 6, 24, 19, 53, 46, tzinfo=tz)

    monkeypatch.setattr(assets, "datetime", FixedClock)
    accepted = bad_count == 2
    for label in ("First", "Second"):
        rows = [dict(row, city=f"{label} {row['city']}") for row in CLEAN_ROWS[:-bad_count]]
        rows.extend(dict(BAD_ROW, city=f"{label} bad {i}") for i in range(bad_count))
        monkeypatch.setattr(assets, "DS", replace(WEATHER, fetch=lambda: rows))
        result = materialize(
            [raw_dataset, silver_dataset, quality_gate, gold_dataset],
            raise_on_error=accepted,
        )
        assert result.success == accepted

    outputs = {
        BRONZE_DIR: "weather_*.parquet",
        SILVER_DIR: "weather_*.parquet",
        DEAD_LETTER_DIR: "quarantine_*.parquet",
        REPORTS_DIR: "quality_report_*.json",
    }
    if accepted:
        outputs[GOLD_DIR] = "weather_*.parquet"
    else:
        outputs[INCIDENTS_DIR] = "incident_*.json"
    for folder, pattern in outputs.items():
        paths = sorted(folder.glob(pattern))
        assert len(paths) == 2, f"{folder} lost a batch"
        if paths[0].suffix == ".parquet":
            assert [pl.read_parquet(p)["city"][0].split()[0] for p in paths] == ["First", "Second"]

    if accepted and ACTIVE_DATASET == WEATHER:
        latest = sorted(GOLD_DIR.glob("weather_*.parquet"))[-1]
        _assert_served_rows(latest.name, "city", ["Second Madrid", "Second London", "Second Paris"])
