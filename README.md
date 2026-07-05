# Self-Healing Data Pipeline

A production-grade data pipeline that ingests, validates, diagnoses, and serves its own data quality state — built with Dagster, FastAPI, and an LLM intelligence layer.

When something goes wrong, this pipeline does not just fail. It quarantines bad rows, generates plain-English diagnoses of what went wrong, writes a structured incident report, and continues operating in a degraded but honest state — explicitly signalling to downstream consumers when the data they are receiving is stale.

![Architecture](docs/architecture.png)

---

## Why this exists

Most data pipelines fail silently. A bad row slips into a downstream report, a stale dataset gets baked into a quarterly decision, an upstream API change goes unnoticed for days. The cost of these failures is rarely the engineering time to fix them — it is the business decisions made from data nobody questioned.

This project is a pattern for pipelines that fail loudly inside and degrade gracefully outside. Every architectural decision in it answers one question: when something breaks at 3am, will the people who need to know find out in time?

---

## What it does

- **Ingests** from any configured public API on a schedule — ships with two datasets (Open-Meteo weather and USGS earthquakes), switchable with a single environment variable
- **Cleans and types** the data with explicit Pydantic-validated contracts
- **Validates** every row against business rules and quarantines bad rows to a dead-letter queue with structured reasons
- **Analyses** every batch with the six EDA primitives from the companion [EDA agent project](https://github.com/ewilliamsnbb-glitch/EDA): schema profiling, outlier detection, correlation analysis, missingness reporting, numeric and categorical summaries
- **Diagnoses** failures with an LLM (Llama 3.3 70B via Groq), generating severity-ranked dataset-level insights and per-row anomaly diagnoses with confidence ratings
- **Promotes** only trusted data to the gold layer
- **Serves** the gold data over HTTP with explicit freshness metadata, never silently serving stale data

---

## The reusable architecture story

The intelligence layer of this pipeline — `run_analysis()`, `run_agent()`, `diagnose_anomaly()` — was not built for this project. It was lifted directly from the [EDA agent](https://github.com/ewilliamsnbb-glitch/EDA), where it powers an interactive Streamlit tool that a data analyst uses to investigate a CSV manually.

The same code, with no modifications, now runs as the automated quality-check brain of this pipeline.

That is the pitch: the same typed analysis primitives work in two fundamentally different contexts — a human-driven tool and an automated pipeline — because the underlying architecture cleanly separates analysis from agent from interface. This is reusable architecture, not one-off scripts.

---

## Datasets — one pipeline, many data sources

The medallion shell, serving layer, and dashboard are **dataset-agnostic**. Everything that differs between data sources — where the data comes from, its schema, its validation rules, its quality policy, how it's displayed — lives in a single `DatasetConfig` object in [`pipeline/datasets.py`](pipeline/datasets.py). The pipeline code never mentions a specific dataset.

Two datasets ship today:

| Dataset | Source | Shape | Quality policy |
|---|---|---|---|
| `weather` (default) | Open-Meteo | 5 cities per run | Absolute outlier count (`max_outlier_count`) |
| `earthquakes` | USGS GeoJSON feed | Hundreds of events per run | Outlier **rate** (`max_outlier_pct`) |

Switch datasets with the `PIPELINE_DATASET` environment variable — the same variable is read by the pipeline, the API, and the dashboard, so all three stay in sync:

```bash
# Default (weather)
uv run dagster dev

# Earthquakes
PIPELINE_DATASET=earthquakes uv run dagster dev
```

The two datasets demonstrate why parameterisation matters, not just that it's possible: five weather rows and several hundred earthquakes need *different quality policy*. An absolute "no more than 2 outliers" rule is right for 5 rows and nonsensical for 300 heavy-tailed seismic readings, so the quality gate accepts either an absolute count or a rate. Different data, different policy, same code.

Adding a third dataset means writing one `DatasetConfig` (a fetch function, a schema, validation rules, thresholds, display columns) and registering it — no changes to the pipeline, API, or dashboard.

The **RAG knowledge base** is shared across every dataset, but each indexed chunk is tagged with its dataset, so the dashboard's chat can answer about one dataset in isolation or the whole pipeline's history at once.

---

## Architecture

The pipeline implements a classical **medallion architecture** with three production-grade additions:

| Layer | Responsibility | Guarantee |
|---|---|---|
| Bronze | Raw data, untouched | Immutable audit trail |
| Silver | Cleaned, type-cast, validated | Structural integrity |
| Quality Gate | Threshold policy + LLM diagnosis | Bad data cannot reach gold silently |
| Dead-Letter Queue | Quarantine for invalid rows | No silent data loss |
| Gold | Trusted, promoted | Safe for downstream consumption |
| FastAPI | Serving with freshness contract | Honest degradation |

Each layer has one responsibility and one failure mode. Each layer can be tested, modified, and reasoned about independently.

---

## How failure is handled

When the quality gate detects that too much data is bad to safely promote:

1. **Bad rows go to the dead-letter queue** with a structured `quarantine_reason` per row
2. **Each quarantined row is diagnosed** by an LLM with full statistical context — `likely_cause` (data_error / genuine_extreme / insufficient_context) and `confidence` rating
3. **A dataset-level insight report** is generated, ranking findings by severity with recommended actions
4. **A timestamped incident JSON** is written to `data/incidents/` containing both layers of analysis
5. **Gold promotion is blocked** automatically
6. **The API continues serving** the previous gold dataset, but explicitly marks it as stale with an explanation

The pipeline does not silently fail. It does not silently lose data. It does not silently serve old data. Everything is communicated, audited, and recoverable.

---

## Tech stack

- **Orchestration**: Dagster (with scheduling, lineage tracking, and asset-based modelling)
- **Storage**: Parquet across all medallion layers
- **Validation**: Pydantic v2 for typed contracts at every boundary
- **Intelligence**: Llama 3.3 70B via Groq (reused from the EDA agent project)
- **Serving**: FastAPI with auto-generated OpenAPI documentation
- **Dashboard**: Streamlit with a dataset-scoped RAG chat (ChromaDB + BGE embeddings)
- **Data**: Polars (pipeline core), pandas (serving layer)
- **Testing**: pytest with end-to-end integration tests covering happy path, quarantine path, and failure path
- **Environment**: Python 3.12, uv for dependency management

---

## Project structure

pipeline-agent/

├── pipeline/

│   ├── datasets.py        # DatasetConfig abstraction: weather + earthquakes

│   ├── assets.py          # Dagster assets: bronze, silver, quality_gate, gold

│   ├── definitions.py     # Asset registration + hourly schedule

│   ├── api.py             # FastAPI serving layer with freshness contract

│   ├── dashboard.py       # Streamlit dashboard + RAG chat interface

│   ├── rag.py             # RAG knowledge base over quality/incident reports

│   ├── analyse.py         # Orchestrator (reused from EDA agent)

│   ├── eda.py             # Six analysis primitives (reused)

│   ├── agent.py           # LLM agent + diagnosis (reused)

│   └── models.py          # Pydantic contracts (reused)

├── tests/

│   └── test_pipeline_integration.py

├── docs/

│   └── architecture.png

└── data/                  # bronze/silver/gold/dead_letter/incidents/reports (gitignored)

---

## Running locally

```bash
# Install dependencies
uv sync

# Set up environment
echo "GROQ_API_KEY=your_key_here" > .env

# Create data directories
mkdir -p data/{bronze,silver,gold,dead_letter,incidents,reports}

# Launch the Dagster UI (set PIPELINE_DATASET to pick a dataset; default is weather)
uv run dagster dev

# In a second terminal, launch the API
uv run uvicorn pipeline.api:app --reload

# In a third terminal, launch the dashboard
uv run streamlit run pipeline/dashboard.py
```

To run the earthquakes dataset instead, set the same environment variable for **all three** processes, e.g. `PIPELINE_DATASET=earthquakes uv run dagster dev`.

Then visit `http://localhost:3000` for the Dagster orchestration UI, `http://localhost:8000/docs` for the API documentation, and `http://localhost:8501` for the Streamlit dashboard.

---

## Testing

```bash
uv run pytest tests/ -v
```

Three integration tests verify the full pipeline against happy, quarantine, and failure scenarios.

---

## What this demonstrates

For a strategy or technical consulting context, this project is a portfolio piece designed to show:

- **End-to-end architectural thinking** across ingestion, validation, intelligence, and serving
- **Production-realistic failure handling** — quarantine, diagnosis, alerting, graceful degradation
- **Reusable architecture** — the EDA agent's analysis layer lifted into a pipeline context without modification
- **Operational discipline** — typed contracts at every boundary, audit trails for every layer, integration tests for every path
- **Business-aware design** — threshold policies, freshness windows, and validation rules treated as configurable client decisions, not hardcoded technical defaults

The pattern is portable. The data source could be any client API. The validation rules encode any business domain. The freshness window matches any required cadence. The serving layer plugs into any downstream system.

---

## Companion project

This pipeline is the second half of a two-project portfolio. The first is the [EDA agent](https://github.com/ewilliamsnbb-glitch/EDA) — an interactive tool that uses the same analysis primitives to surface data quality issues to a human analyst. Together they demonstrate the same intelligence layer operating in two contexts: human-driven analysis and automated pipeline enforcement.
