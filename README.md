@'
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

- **Ingests** weather data hourly from a public API (Open-Meteo) — easily swappable for any client data source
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
- **Data**: pandas
- **Testing**: pytest with end-to-end integration tests covering happy path, quarantine path, and failure path
- **Environment**: Python 3.12, uv for dependency management

---

## Project structure

pipeline-agent/

├── pipeline/

│   ├── assets.py          # Dagster assets: bronze, silver, quality_gate, gold

│   ├── definitions.py     # Asset registration + hourly schedule

│   ├── api.py             # FastAPI serving layer with freshness contract

│   ├── analyse.py         # Orchestrator (reused from EDA agent)

│   ├── eda.py             # Six analysis primitives (reused)

│   ├── agent.py           # LLM agent + diagnosis (reused)

│   └── models.py          # Pydantic contracts (reused)

├── tests/

│   └── test_pipeline_integration.py

├── docs/

│   └── architecture.svg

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

# Launch the Dagster UI
uv run dagster dev

# In a second terminal, launch the API
uv run uvicorn pipeline.api:app --reload
```

Then visit `http://localhost:3000` for the Dagster orchestration UI and `http://localhost:8000/docs` for the API documentation.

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
'@ | Set-Content README.md
