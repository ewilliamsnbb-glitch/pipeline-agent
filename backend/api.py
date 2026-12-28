from datetime import datetime, timedelta
from pathlib import Path
import json
import polars as pl
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, create_model

from backend.pipeline.datasets import ACTIVE_DATASET

DS = ACTIVE_DATASET

GOLD_DIR = Path("data/gold")
INCIDENTS_DIR = Path("data/incidents")
REPORTS_DIR = Path("data/reports")

# Freshness policy — gold data older than this is considered stale.
# In production this would match the pipeline's expected run frequency.
FRESHNESS_WINDOW = timedelta(hours=2)

app = FastAPI(
    title="Pipeline Agent API",
    description="Serving layer for the self-healing data pipeline.",
    version="0.2.0",
)


# ----- Response models -----

# The row model is built dynamically from the active dataset's schema, so the
# API validates whatever dataset the pipeline is serving. Fields are Optional
# because a promoted row may still carry a null in a rarely-populated column.
_TYPE_MAP = {pl.Float64: float, pl.Int64: int, pl.Utf8: str}
_row_fields = {
    col: (_TYPE_MAP.get(dtype, str) | None, None)
    for col, dtype in DS.schema.items()
}
_row_fields["promoted_at"] = (str, ...)
DatasetRow = create_model("DatasetRow", **_row_fields)


class FreshnessInfo(BaseModel):
    is_fresh:              bool
    last_promoted_at:      str
    age_seconds:           float
    freshness_window_sec:  float
    last_healthy_run:      str | None
    staleness_reason:      str | None


class DataResponse(BaseModel):
    freshness:   FreshnessInfo
    source_file: str
    row_count:   int
    rows:        list[DatasetRow]


class HealthResponse(BaseModel):
    status:                str
    is_fresh:              bool
    last_gold_promotion:   str | None
    age_seconds:           float | None
    last_quality_report:   str | None
    recent_incident_count: int
    recent_incidents:      list[str]


# ----- Helper functions -----

def _latest_file(directory: Path, pattern: str) -> Path | None:
    """Return the most recently modified file matching the pattern."""
    if not directory.exists():
        return None
    files = sorted(directory.glob(pattern))
    return files[-1] if files else None


def _build_freshness(gold_file: Path, promoted_at: str) -> FreshnessInfo:
    """
    Calculate freshness metadata for a given gold file.
    'Fresh' means produced within the FRESHNESS_WINDOW.
    """
    promoted_dt = datetime.fromisoformat(promoted_at)
    age = datetime.now() - promoted_dt
    is_fresh = age < FRESHNESS_WINDOW

    staleness_reason = None
    if not is_fresh:
        hours_old = age.total_seconds() / 3600
        staleness_reason = (
            f"Last successful gold promotion was {hours_old:.1f} hours ago, "
            f"exceeding the freshness window of {FRESHNESS_WINDOW.total_seconds() / 3600:.1f} hours. "
            "The pipeline may have failed recent runs — check /health for incident count."
        )

    return FreshnessInfo(
        is_fresh             = is_fresh,
        last_promoted_at     = promoted_at,
        age_seconds          = age.total_seconds(),
        freshness_window_sec = FRESHNESS_WINDOW.total_seconds(),
        last_healthy_run     = promoted_at,
        staleness_reason     = staleness_reason,
    )


def _recent_incidents(limit: int = 5) -> list[str]:
    """Return the filenames of the most recent incident reports."""
    if not INCIDENTS_DIR.exists():
        return []
    files = sorted(INCIDENTS_DIR.glob("incident_*.json"), reverse=True)
    return [f.name for f in files[:limit]]


# ----- Endpoints -----

@app.get("/data", response_model=DataResponse)
def get_data():
    """
    Returns the latest gold-layer dataset with explicit freshness metadata.
    Always serves what it has — but honestly labels whether it's current.
    """
    latest = _latest_file(GOLD_DIR, f"{DS.name}_*.parquet")
    if latest is None:
        raise HTTPException(
            status_code = 404,
            detail      = "No gold data available. Pipeline has not produced trusted output yet.",
        )

    df = pd.read_parquet(latest)
    promoted_at = df["promoted_at"].iloc[0]

    return DataResponse(
        freshness   = _build_freshness(latest, promoted_at),
        source_file = latest.name,
        row_count   = len(df),
        rows        = df.to_dict(orient="records"),
    )


@app.get("/health", response_model=HealthResponse)
def get_health():
    """
    Returns the pipeline's current operational state including freshness.
    """
    latest_gold     = _latest_file(GOLD_DIR, f"{DS.name}_*.parquet")
    latest_report   = _latest_file(REPORTS_DIR, "quality_report_*.json")
    incidents       = _recent_incidents()

    is_fresh = False
    age_seconds = None
    last_promotion = None
    status = "no_data"

    if latest_gold is not None:
        df = pd.read_parquet(latest_gold)
        promoted_at = df["promoted_at"].iloc[0]
        promoted_dt = datetime.fromisoformat(promoted_at)
        age = datetime.now() - promoted_dt

        age_seconds = age.total_seconds()
        last_promotion = promoted_at
        is_fresh = age < FRESHNESS_WINDOW
        status = "healthy" if is_fresh else "stale"

    return HealthResponse(
        status                = status,
        is_fresh              = is_fresh,
        last_gold_promotion   = last_promotion,
        age_seconds           = age_seconds,
        last_quality_report   = (
            datetime.fromtimestamp(latest_report.stat().st_mtime).isoformat()
            if latest_report else None
        ),
        recent_incident_count = len(incidents),
        recent_incidents      = incidents,
    )
