"""
Dataset configuration — the parameterisation layer.

The pipeline shell (ingest -> silver -> quality gate -> gold) and the serving
layer (api/dashboard) are the SAME for every dataset. Everything that differs
between datasets — where the data comes from, its schema, its validation rules,
its quality policy, how it's displayed — lives here as a `DatasetConfig`.

Swap datasets with an environment variable:

    PIPELINE_DATASET=earthquakes uv run dagster dev

Default is `weather` so the existing tests and behaviour are unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import polars as pl
import requests


@dataclass(frozen=True)
class DatasetConfig:
    """Everything the generic pipeline needs to run one dataset end-to-end."""

    name: str                                   # slug for filenames + globs: "weather"
    label: str                                  # human label: "Weather"
    icon: str                                   # emoji for the dashboard
    fetch: Callable[[], list[dict]]             # ingestion -> list of flat record dicts
    schema: dict[str, pl.DataType]              # expected columns and their types
    row_rules: dict[str, Callable[[float], bool]]  # per-column row-level validation
    thresholds: dict                            # dataset-level quality policy
    entity_column: str                          # identity column (logs, dashboard, diagnoses)
    display_columns: list[str]                  # columns shown in the dashboard table
    chart_columns: list[str] = field(default_factory=list)  # numeric columns to bar-chart

    @property
    def numeric_columns(self) -> list[str]:
        """Columns whose declared type is numeric — used for null handling."""
        return [c for c, t in self.schema.items() if t in (pl.Float64, pl.Int64)]


# --------------------------------------------------------------------------- #
# Dataset 1 — Weather (Open-Meteo)                                            #
# --------------------------------------------------------------------------- #

WEATHER_CITIES = {
    "Madrid": {"latitude": 40.4168, "longitude": -3.7038},
    "London": {"latitude": 51.5074, "longitude": -0.1278},
    "Paris":  {"latitude": 48.8566, "longitude": 2.3522},
    "Berlin": {"latitude": 52.5200, "longitude": 13.4050},
    "Rome":   {"latitude": 41.9028, "longitude": 12.4964},
}


def _fetch_weather() -> list[dict]:
    """Current weather for each city from Open-Meteo (no API key)."""
    records = []
    for city, coords in WEATHER_CITIES.items():
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={coords['latitude']}"
            f"&longitude={coords['longitude']}"
            "&current_weather=true"
        )
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        w = response.json()["current_weather"]
        records.append({
            "city":          city,
            "temperature_c": w["temperature"],
            "windspeed_kmh": w["windspeed"],
            "weathercode":   w["weathercode"],
            "is_day":        w["is_day"],
            "fetch_time":    w["time"],
        })
    return records


WEATHER = DatasetConfig(
    name="weather",
    label="Weather",
    icon="🌦️",
    fetch=_fetch_weather,
    schema={
        "city":          pl.Utf8,
        "temperature_c": pl.Float64,
        "windspeed_kmh": pl.Float64,
        "weathercode":   pl.Int64,
        "is_day":        pl.Int64,
        "fetch_time":    pl.Utf8,
    },
    row_rules={
        "temperature_c": lambda v: -90 <= v <= 60,
        "windspeed_kmh": lambda v: v >= 0,
        "weathercode":   lambda v: v >= 0,
    },
    thresholds={
        "max_outlier_count": 2,     # absolute — fine for 5 rows
        "max_null_rate":     0.2,
        "min_row_count":     3,
    },
    entity_column="city",
    display_columns=["city", "temperature_c", "windspeed_kmh", "weathercode", "is_day", "fetch_time"],
    chart_columns=["temperature_c", "windspeed_kmh"],
)


# --------------------------------------------------------------------------- #
# Dataset 2 — Earthquakes (USGS)                                             #
# --------------------------------------------------------------------------- #

# Magnitude-2.5+ over the past day. Reliably hundreds of rows, no API key.
USGS_FEED = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson"


def _fetch_earthquakes() -> list[dict]:
    """Recent earthquakes from the USGS GeoJSON summary feed (no API key)."""
    response = requests.get(USGS_FEED, timeout=15)
    response.raise_for_status()
    features = response.json()["features"]

    records = []
    for feature in features:
        props = feature.get("properties", {})
        coords = (feature.get("geometry") or {}).get("coordinates") or [None, None, None]
        depth = coords[2] if len(coords) >= 3 else None

        epoch_ms = props.get("time")
        quake_time = (
            datetime.fromtimestamp(epoch_ms / 1000, tz=timezone.utc).isoformat()
            if epoch_ms is not None else None
        )

        records.append({
            "place":      props.get("place") or "unknown",
            "magnitude":  props.get("mag"),
            "depth_km":   depth,
            "gap":        props.get("gap"),
            "rms":        props.get("rms"),
            "sig":        props.get("sig"),
            "mag_type":   props.get("magType") or "unknown",
            "quake_time": quake_time,
        })
    return records


EARTHQUAKES = DatasetConfig(
    name="earthquakes",
    label="Earthquakes",
    icon="🌋",
    fetch=_fetch_earthquakes,
    schema={
        "place":      pl.Utf8,
        "magnitude":  pl.Float64,
        "depth_km":   pl.Float64,
        "gap":        pl.Float64,
        "rms":        pl.Float64,
        "sig":        pl.Int64,
        "mag_type":   pl.Utf8,
        "quake_time": pl.Utf8,
    },
    row_rules={
        "magnitude": lambda v: -1 <= v <= 10,   # Richter realistic bounds
        "depth_km":  lambda v: 0 <= v <= 1000,  # depth in km, non-negative
        "rms":       lambda v: v >= 0,
    },
    thresholds={
        # Hundreds of heavy-tailed rows: an absolute outlier count is the wrong
        # unit. Policy is expressed as a rate instead.
        "max_outlier_pct": 25.0,
        "max_null_rate":   0.4,
        "min_row_count":   10,
    },
    entity_column="place",
    display_columns=["place", "magnitude", "depth_km", "gap", "rms", "sig", "mag_type", "quake_time"],
    chart_columns=["magnitude", "depth_km"],
)


# --------------------------------------------------------------------------- #
# Registry + active selection                                                #
# --------------------------------------------------------------------------- #

DATASETS = {cfg.name: cfg for cfg in (WEATHER, EARTHQUAKES)}


def get_active_dataset() -> DatasetConfig:
    """Resolve the active dataset from the PIPELINE_DATASET env var (default weather)."""
    name = os.environ.get("PIPELINE_DATASET", "weather").strip().lower()
    if name not in DATASETS:
        raise ValueError(
            f"Unknown PIPELINE_DATASET={name!r}. "
            f"Available: {', '.join(sorted(DATASETS))}."
        )
    return DATASETS[name]


ACTIVE_DATASET = get_active_dataset()
