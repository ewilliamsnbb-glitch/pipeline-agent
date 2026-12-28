# Self-Healing Data Pipeline

A Dagster pipeline for weather and earthquake data. It stores raw responses,
checks each batch, records incidents and serves the latest promoted data
through FastAPI. A Streamlit dashboard lets you inspect the results and ask
questions about past reports.

[Run locally](#run-locally) · [Datasets](#datasets) · [Quality checks](#quality-checks) · [Code map](#code-map) · [Tests](#tests)

![Pipeline architecture from ingestion through quality checks, serving and retrieval](docs/architecture.png)

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Start at the repository root.

```sh
uv sync --locked
```

For AI diagnoses and chat, copy [.env.example](.env.example) to `.env` and
set `GROQ_API_KEY` locally. These features can send findings, row details,
questions and retrieved passages to Groq. The dashboard loads the BGE embedding
model on first use and may need network access to download it.

Run each command in its own terminal from the same directory.

| Step | Command | What to check |
| --- | --- | --- |
| 1. Ingest a batch | `uv run dagster dev` | Open [Dagster](http://localhost:3000) and launch `full_pipeline_job`. |
| 2. Serve the result | `uv run uvicorn backend.api:app --reload` | Inspect [health](http://localhost:8000/health), [data](http://localhost:8000/data) or the [API docs](http://localhost:8000/docs). |
| 3. Inspect reports | `uv run python -m streamlit run frontend/dashboard.py` | Open the [dashboard](http://localhost:8501) and select **Rebuild knowledge base index** after reports exist. |

Before the first successful promotion, `/health` returns `no_data` and
`/data` returns HTTP 404. The [hourly schedule](backend/pipeline/definitions.py)
can be enabled in Dagster.

## Datasets

| `PIPELINE_DATASET` | Source | Minimum valid rows | Outlier limit |
| --- | --- | ---: | --- |
| `weather` (default) | Open-Meteo, five cities | 3 | 2 outliers |
| `earthquakes` | USGS GeoJSON feed | 10 | 25% |

Set the same environment variable in **each terminal** before launching the
three processes. In PowerShell use `$env:PIPELINE_DATASET = "earthquakes"`.
In Bash use `export PIPELINE_DATASET=earthquakes`. The dataset configuration
lives in [backend/pipeline/datasets.py](backend/pipeline/datasets.py).

## Quality checks

1. **Bronze** stores the raw batch as Parquet. **Silver** checks columns,
   casts types, handles missing numeric values and records the source filename.
2. **Quality gate** writes rejected rows to the dead-letter queue and checks
   the remaining rows against the dataset policy. Failed checks block the
   promotion and generate an incident report.
3. **Gold** receives the approved rows directly from the quality gate. Run
   both steps together so the approval belongs to the same Dagster run and
   dataset. The API computes freshness from the promotion time using a
   two-hour window.

A failed batch leaves the previous Gold file untouched. If you have data
from a version that reread Silver during promotion, run a new successful
batch before relying on the API. Existing Parquet files are preserved.

Each output is staged on the same filesystem and published with a hard
link. Use a local filesystem that supports hard links. Batches that finish
in the same second receive ordered suffixes such as `_000001` so earlier
files remain available.

## Search report history

The dashboard uses ChromaDB and `BAAI/bge-small-en-v1.5` to retrieve passages
from quality and incident reports. Each passage carries a dataset label.
The dashboard shows the matching sources and a similarity score. Groq generates
answers from the retrieved context.

The [data directory](data/README.md) contains local runtime state. A fresh
checkout starts without reports or an index.

## Code map

The dashboard uses FastAPI for live data and the Python retrieval module for
report history. Dagster runs the pipeline independently. All three processes
use the same Python environment and local data directory.

| Directory | Contents |
| --- | --- |
| [frontend/](frontend/) | [Streamlit dashboard](frontend/dashboard.py) for data, incidents and chat |
| [backend/](backend/) | [FastAPI endpoints](backend/api.py), [Groq diagnoses](backend/agent.py) and [report retrieval](backend/rag.py) |
| [backend/pipeline/](backend/pipeline/) | [Dagster assets](backend/pipeline/assets.py), [jobs and schedules](backend/pipeline/definitions.py) and [dataset policies](backend/pipeline/datasets.py) |
| [backend/analysis/](backend/analysis/) | [Report assembly](backend/analysis/analyse.py), [statistical checks](backend/analysis/eda.py) and [Pydantic models](backend/analysis/models.py) |
| [tests/](tests/) and [eval/](eval/) | Integration scenarios and retrieval evaluation |
| [docs/](docs/) | Architecture diagram and its generator |
| [data/](data/README.md) | Local batches, reports and index, excluded from Git |

## Tests

The integration tests use temporary directories and disable Groq requests.
Run with the default weather dataset and again with `PIPELINE_DATASET` set
to `earthquakes` to exercise both API schemas.

```sh
uv run --locked python -m pytest tests/ -v
```

The [retrieval evaluation](eval/rag_eval.py) measures hit rate, reciprocal
rank and off-topic rejection. Its labels refer to specific historical report
filenames. Prepare a matching local report set or update the labels and
rebuild the index before running `uv run python eval/rag_eval.py`.

## License

Copyright © 2026 Eric Williams. All Rights Reserved.

This repository is public for portfolio and demonstration purposes only.
Copying, reuse or redistribution requires written permission. Third-party
components retain their own licenses. See [LICENSE](LICENSE) for full terms.
