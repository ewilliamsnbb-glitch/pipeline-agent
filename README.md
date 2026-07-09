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
- **Surfaces** everything through a Streamlit dashboard — live gold data, freshness state, and expandable plain-English incident reports
- **Answers questions** about its own operational history through a dataset-scoped RAG chat that retrieves from past quality and incident reports, cites the exact reports it drew from, shows a grounding-strength score, and refuses off-topic questions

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

## Ask the pipeline — RAG over its own history

Every run leaves a paper trail: a quality report on success, an incident report on failure. Over time that becomes an operational memory the pipeline can be *questioned*, not just read.

The **RAG knowledge base** ([`pipeline/rag.py`](pipeline/rag.py)) indexes every quality and incident report and exposes a chat interface in the dashboard — "What temperature anomalies has the pipeline found?", "Why was promotion to gold ever blocked?", "Which cities had bad readings?"

The retrieval is deliberately engineered, not bolted on:

- **Per-finding chunking** — each report is split into small, self-contained chunks (one per outlier, per missing-value finding, per row-level diagnosis) rather than embedded as one blurry document, so a query matches a tight, focused passage
- **Asymmetric embeddings** — `BAAI/bge-small-en-v1.5` with a query-side instruction prefix, the retrieval-tuned setup BGE is designed for
- **Cosine similarity as a grounding badge** — the top match's similarity (0–1) drives a strong / loose / no-match badge and an off-topic refusal, so the model declines to answer when nothing relevant was retrieved instead of hallucinating
- **Dataset-scoped retrieval** — every chunk is tagged with its dataset, so the chat can answer about `weather` in isolation, `earthquakes` in isolation, or the whole pipeline's history at once

### Retrieval is measured, not vibes

RAG quality is evaluated with a dedicated harness ([`eval/rag_eval.py`](eval/rag_eval.py)) that scores the retrieval half alone — no LLM call, no API key — against a hand-labelled gold set:

- **hit-rate@k** and **MRR** over 15 labelled questions (k = 1, 3, 6)
- **Off-topic controls** ("What is the capital of France?") that must stay below the grounding cut, guarding the refusal behaviour

```bash
uv run python eval/rag_eval.py
```

Any change to the embedding model, chunking, or a future re-ranker is run before and after and compared on the numbers — retrieval improvements are demonstrated, not asserted.

---

## Tech stack

- **Orchestration**: Dagster (with scheduling, lineage tracking, and asset-based modelling)
- **Storage**: Parquet across all medallion layers
- **Validation**: Pydantic v2 for typed contracts at every boundary
- **Intelligence**: Llama 3.3 70B via Groq (reused from the EDA agent project)
- **Serving**: FastAPI with auto-generated OpenAPI documentation
- **Dashboard**: Streamlit with a dataset-scoped RAG chat (ChromaDB + BGE embeddings)
- **Retrieval**: ChromaDB vector store, `BAAI/bge-small-en-v1.5` embeddings, cosine-similarity grounding
- **Data**: Polars (pipeline core), pandas (serving layer)
- **Testing**: pytest with end-to-end integration tests covering happy path, quarantine path, and failure path
- **Evaluation**: retrieval eval harness scoring hit-rate@k and MRR against a labelled gold set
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

├── eval/

│   └── rag_eval.py        # RAG retrieval eval: hit-rate@k, MRR, off-topic controls

├── tests/

│   └── test_pipeline_integration.py

├── docs/

│   ├── architecture.png

│   └── make_architecture.py   # regenerates the diagram above

└── data/                  # bronze/silver/gold/dead_letter/incidents/reports/chroma (gitignored)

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
# Pipeline integration tests
uv run pytest tests/ -v

# RAG retrieval eval (hit-rate@k, MRR, off-topic controls)
uv run python eval/rag_eval.py
```

Three integration tests verify the full pipeline against happy, quarantine, and failure scenarios. The retrieval eval scores the RAG layer against a hand-labelled gold set, so changes to embeddings or chunking are measured rather than assumed.

---

## What this demonstrates

For a strategy or technical consulting context, this project is a portfolio piece designed to show:

- **End-to-end architectural thinking** across ingestion, validation, intelligence, and serving
- **Production-realistic failure handling** — quarantine, diagnosis, alerting, graceful degradation
- **Reusable architecture** — the EDA agent's analysis layer lifted into a pipeline context without modification
- **Operational discipline** — typed contracts at every boundary, audit trails for every layer, integration tests for every path
- **Applied RAG done properly** — per-finding chunking, asymmetric retrieval embeddings, similarity-based grounding and refusal, and a retrieval eval harness that measures quality instead of assuming it
- **Business-aware design** — threshold policies, freshness windows, and validation rules treated as configurable client decisions, not hardcoded technical defaults

The pattern is portable. The data source could be any client API. The validation rules encode any business domain. The freshness window matches any required cadence. The serving layer plugs into any downstream system.

---

## Companion project

This pipeline is the second half of a two-project portfolio. The first is the [EDA agent](https://github.com/ewilliamsnbb-glitch/EDA) — an interactive tool that uses the same analysis primitives to surface data quality issues to a human analyst. Together they demonstrate the same intelligence layer operating in two contexts: human-driven analysis and automated pipeline enforcement.

---

## License

Copyright © 2026 Eric Williams. All Rights Reserved.

This repository is public for portfolio and demonstration purposes only. The code is not open source — it may be viewed, but not copied, reused, or redistributed without written permission. Third-party components remain under their own licenses. See [LICENSE](LICENSE) for full terms.
