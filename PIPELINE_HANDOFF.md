# Pipeline Agent → Next Phase: Handoff Document

## What was built: Self-Healing Data Pipeline with RAG Layer

### Project location
- **GitHub:** `https://github.com/ewilliamsnbb-glitch/pipeline-agent`
- **Companion project:** `https://github.com/ewilliamsnbb-glitch/EDA` (the EDA Agent — its analysis and agent layers are reused here)
- **Machine 1 (consu):** `C:\Users\consu\projects\pipeline-agent`
- **Machine 2 (dedse):** `C:\Users\dedse\OneDrive\Documentos\Me\Projects\pipeline-agent`
- **Stack:** Python 3.12, uv, pandas, Pydantic v2, Dagster, FastAPI, Streamlit, ChromaDB, sentence-transformers, Groq SDK (Llama 3.3 70B), pytest

### Project structure
```
pipeline-agent/
├── pipeline/
│   ├── assets.py          # Dagster assets: raw_weather, silver_weather, quality_gate, gold_weather
│   ├── definitions.py     # Asset registration + hourly schedule
│   ├── api.py             # FastAPI serving layer with freshness contract
│   ├── dashboard.py       # Streamlit dashboard with chat-style RAG interface
│   ├── rag.py             # RAG engine: ChromaDB + sentence-transformers + Groq
│   ├── analyse.py         # Orchestrator — run_analysis() (reused from EDA Agent)
│   ├── eda.py             # Six analysis primitives (reused from EDA Agent)
│   ├── agent.py           # LLM agent — run_agent(), diagnose_anomaly() (reused)
│   └── models.py          # Pydantic contracts (reused from EDA Agent)
├── tests/
│   └── test_pipeline_integration.py   # Happy / quarantine / failure path tests
├── docs/
│   ├── architecture.svg
│   └── architecture.png
├── data/                  # ALL gitignored
│   ├── bronze/            # Raw API responses as timestamped Parquet
│   ├── silver/            # Cleaned, typed Parquet with source_file provenance
│   ├── gold/              # Promoted trusted data with promoted_at timestamp
│   ├── dead_letter/       # Quarantined rows with _quarantine_reason
│   ├── reports/           # Quality report JSONs (full DatasetAnalysis serialised)
│   ├── incidents/         # Incident JSONs (gate_failures + llm_insights + quarantine_diagnoses)
│   └── chroma/            # ChromaDB vector store for the RAG layer
├── .env                   # GROQ_API_KEY (gitignored, recreated per machine)
├── pyproject.toml
└── README.md
```

---

## The medallion architecture in this project

| Layer | Asset | Responsibility | Output |
|---|---|---|---|
| Bronze | `raw_weather` | Fetch from Open-Meteo API, write raw Parquet | `data/bronze/weather_<ts>.parquet` |
| Silver | `silver_weather` | Type cast, validate columns, handle nulls, add provenance | `data/silver/weather_<ts>.parquet` |
| Quality Gate | `quality_gate` | Row + dataset validation, LLM diagnosis on failure | `data/reports/*.json`, optionally `data/dead_letter/*.parquet` and `data/incidents/*.json` |
| Gold | `gold_weather` | Promote trusted data (only runs if gate passes) | `data/gold/weather_<ts>.parquet` |

### The data source
- **Open-Meteo API** (no key required)
- Fetches current weather for Madrid, London, Paris, Berlin, Rome
- 5 rows per run, 6 raw columns: `city`, `temperature_c`, `windspeed_kmh`, `weathercode`, `is_day`, `fetch_time`
- Silver adds a `source_file` provenance column. Gold adds a `promoted_at` timestamp.

### The quality gate logic (`assets.py`)

Two-tier validation:

**Row-level (`_validate_rows`)** — applies `ROW_VALIDATION_RULES` (e.g. temperature must be in [-90, 60], windspeed must be ≥ 0). Bad rows are split into `quarantine_df` with a `_quarantine_reason` string. Clean rows continue.

**Dataset-level (`_check_quality`)** — applies `QUALITY_THRESHOLDS` (max 2 outliers per column, max 20% null rate, min 3 rows after quarantine). Calls `run_analysis()` on clean rows and checks the resulting `DatasetAnalysis` against thresholds. Returns a list of failure reasons; empty means pass.

If thresholds are breached, the gate raises a `ValueError` (blocking gold) **and** calls `_write_incident_report()`, which generates LLM insights via `run_agent()` and per-row diagnoses via `diagnose_anomaly()` for every quarantined row.

### How the EDA Agent's intelligence layer plugs in
- **`run_analysis()`** — called inside `quality_gate` on every silver DataFrame. Returns `DatasetAnalysis`, serialised to JSON as the quality report.
- **`run_agent()`** — called inside `_write_incident_report()` when the gate fails. Generates 3–7 severity-ranked `Insight` objects.
- **`diagnose_anomaly()`** — called inside `_diagnose_quarantined_rows()` for every quarantined row. Generates a `Diagnosis` with `likely_cause`, `confidence`, `supporting_evidence`.

All three functions are imported from `pipeline.agent` and `pipeline.analyse` without modification. The reusable-architecture story is fully realised: same code, different trigger, different consequence of failure.

---

## The FastAPI serving layer (`api.py`)

Two endpoints, both with explicit Pydantic response models:

**`GET /data`** — returns the latest gold dataset with a `freshness` block:
- `is_fresh` (bool) — within FRESHNESS_WINDOW (currently 2 hours)
- `age_seconds`, `freshness_window_sec`
- `last_promoted_at`, `last_healthy_run`
- `staleness_reason` (plain-English explanation when stale)

**`GET /health`** — returns pipeline status (`healthy` / `stale` / `no_data`), age, recent incident filenames.

**Graceful degradation principle:** the API never refuses to serve. Even when stale, it returns 200 with explicit metadata. The consumer decides what to do with stale data.

---

## The Streamlit dashboard (`dashboard.py`)

Reads from FastAPI (not from disk directly — important architectural point). Five sections from top to bottom:

1. **Freshness banner** — green if fresh, amber if stale with `staleness_reason`
2. **Four KPI tiles** — status, row count, age, recent incident count
3. **Gold dataset table** — current rows
4. **Visual snapshot** — temperature and windspeed bar charts (matplotlib)
5. **Recent incidents panel** — expandable, plain-English diagnoses per quarantined row
6. **RAG chat interface** — chat-style `st.chat_message` thread, suggested follow-up questions, persistent `st.session_state.chat_history`. Answers **stream token-by-token** (`st.write_stream`), carry a **grounding-strength badge** (🟢/🟡/🔴 from the top retrieval similarity), and a **source-citation expander** showing the exact chunks each answer was drawn from (filename, finding type, match %).

The dashboard needs three processes running simultaneously, each in its own terminal:
```powershell
uv run dagster dev                              # http://localhost:3000
uv run uvicorn pipeline.api:app --reload        # http://localhost:8000
uv run streamlit run pipeline/dashboard.py      # http://localhost:8501
```

---

## The RAG layer (`rag.py`)

**Vector store:** ChromaDB persistent at `data/chroma/`, collection name `pipeline_knowledge_base`. The collection is created with `metadata={"hnsw:space": "cosine"}`, so distance maps cleanly to `similarity = 1 - distance` in `[0, 1]` — this is what powers the grounding badge. (Chroma cannot change an existing collection's metric, so a forced reindex **deletes and recreates** the collection to apply it.)

**Embedding model:** `BAAI/bge-small-en-v1.5`, runs locally, 384-dimensional vectors, no API key. BGE is an *asymmetric* retrieval model: the **query** gets an instruction prefix (`QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "`), the **documents** are embedded as-is. This is the trained-for-search path and lifts match scores versus the old MiniLM model. (Migrated from `all-MiniLM-L6-v2` in Session 13 — a model swap requires a full reindex.)

**Chunking (Session 13):** reports are no longer embedded whole. `_quality_report_chunks()` and `_incident_report_chunks()` split each report into small, self-contained natural-language chunks — one per outlier, null, LLM insight, and row diagnosis, plus a summary chunk. Each chunk carries its own filename/timestamp so it stands alone. **Why:** an embedding of a whole multi-finding report is an *average* of everything in it, so any query matches a blurred smear; one finding per vector means the query snaps to the exact passage. In practice this took 12 whole documents → 22 focused chunks and raised retrieval scores honestly (e.g. "weathercode outliers" → the exact outlier chunk at 0.79). Chunk metadata: `{type, filename, section, indexed_at}`.

**Retrieval — split from generation (Session 13):** the old single `query_knowledge_base()` is now two functions so evidence and confidence can be surfaced:
- `retrieve_context(question, n_results=6)` — does the search half. Embeds the prefixed query, retrieves top-6 chunks via cosine, returns `{status, sources, context, top_score}` where each source is `{filename, type, section, score, text}`.
- `stream_answer(question, context)` — a generator yielding the Groq answer token-by-token (`stream=True`), built to feed `st.write_stream`.
- `query_knowledge_base()` is kept as a non-streaming wrapper returning `{answer, sources, top_score}`.

**Grounding-badge thresholds:** `SIMILARITY_STRONG = 0.6`, `SIMILARITY_LOOSE = 0.5` (in `rag.py`). Tuned to BGE's higher baseline similarity: genuine matches land ≥0.65, off-topic queries top out ~0.46 (→ 🔴, and the LLM correctly refuses). Re-tune these if the embedding model changes again.

**Key design choice:** the LLM has no access to the raw pipeline state — only the retrieved chunks. This grounds the answers in actual audit records and prevents hallucination. The split-and-surface design means the dashboard can show *which* chunks were used and *how strong* the match was — a RAG answer with its receipts is auditable; one without is just a chatbot.

**`_get_api_key()` helper:** reads the GROQ key via `dotenv_values(.env)` rather than `load_dotenv()`. This was necessary because `load_dotenv()` had path resolution issues when Streamlit invoked `rag.py` from a different working directory than the project root. Worth knowing if anything similar happens elsewhere.

---

## Tests (`tests/test_pipeline_integration.py`)

Three integration tests, all using `dagster.materialize()`:

1. **`test_happy_path_promotes_to_gold`** — clean silver file, expects new gold file
2. **`test_quarantine_path_isolates_bad_rows`** — 2 bad rows, expects new dead-letter file AND new gold file (3 clean rows still pass min_row_count of 3)
3. **`test_failure_path_blocks_gold_and_writes_incident`** — 3 bad rows, expects NO new gold file AND a new incident JSON

Run with:
```powershell
uv run pytest tests/ -v
```

Test fixtures (`_make_clean_silver_file`, `_poison_silver_file`) write controlled silver files directly, then materialise just `quality_gate` and `gold_weather` to test the validation path without depending on the live API.

---

## Scheduling (`definitions.py`)

`hourly_pipeline_schedule` defined with `cron_schedule="0 * * * *"` — every hour on the hour. Ships toggled OFF by default. Visible in the Automation tab in Dagster UI. Enable manually for production.

---

## Known technical debt

### 1. ~~Pandas, not Polars~~ — DONE (Session 14)
The pipeline core is now Polars: `eda.py` (all six primitives), `assets.py` (all four medallion assets), `agent.py` (`diagnose_anomaly` / `build_diagnosis_context`), `analyse.py`, and the test fixtures. The mental model that motivated the switch:
- pandas loads everything into RAM at once
- Polars uses lazy evaluation in chunks
- DuckDB streams from disk via SQL queries

**Deliberately left on pandas:** `api.py` and `dashboard.py` — they only deserialise the small, already-promoted gold Parquet for a JSON response / table display, so Polars buys nothing there and touching them risked the RAG layer. Hence pandas stays in `pyproject.toml`.

**Migration decisions worth remembering:**
- Polars has no persistent row index. A synthetic `_row_id` column (`df.with_row_index("_row_id")`) is added in `quality_gate` right after loading silver, threaded through the clean/quarantine split, and used by `diagnose_anomaly()` to re-locate a quarantined row inside the full DataFrame (`df.filter(pl.col("_row_id") == row_index)`). It is stripped before `run_analysis()` so it never pollutes reports, and excluded from the LLM diagnosis prompt.
- `.skew(bias=False)` is required to match pandas' default (bias-corrected sample skew); Polars defaults to population skew.
- Polars' `.corr()` has no `method="spearman"`, so `correlation_report` computes Pearson via `np.corrcoef` on the pairwise-non-null overlap and Spearman via `np.corrcoef` on `.rank()`ed columns. Verified numerically identical to the pandas output.
- `value_counts(sort=True)` — Polars does not sort by count by default; pandas does.
- Dtype strings in reports changed (`Float64`/`String` vs `float64`/`object`) — visible in stored quality-report JSON and RAG-indexed text, harmless.

**Session 14 also fixed a latent bug:** `tests/test_pipeline_integration.py` had been accidentally overwritten with `definitions.py`'s content back in Session 10 (confirmed in git history — the real tests were never committed). The three integration tests were recreated against the pandas baseline first, verified green, then used as the regression guard for the migration.

### 2. Old README
The current README does not yet mention the RAG layer. Needs a section like:

> **Pipeline knowledge base** — ChromaDB vector store indexing every quality report and incident report. Queryable in plain English from the dashboard. Built on top of the freshness-aware serving layer.

The architecture diagram in `docs/architecture.png` also predates the RAG addition — the RAG box should be added beside the incident report, flowing into ChromaDB, then the LLM, then back to the dashboard.

### 3. Bilingual PDF needs Project 3 section
The portfolio PDF at `outputs/portfolio_projects.pdf` (generated earlier) covers Projects 1 and 2 only. Adding a Project 3 section about the RAG layer would complete it.

### 4. Cloud deployment not done
The project runs locally. The agreed next-phase priority after Polars is AWS deployment:
- S3 for the medallion layers (bronze/silver/gold/dead_letter)
- ECS Fargate or App Runner for the FastAPI and Streamlit containers
- Secrets Manager for the Groq key
- GitHub Actions for CI/CD running pytest on every push
- Suggested learning route: AWS Solutions Architect Associate cert, then deploy this specific project as the practical exercise.

### 5. LangGraph deferred
Discussed but deliberately postponed. The single-agent pattern in `agent.py` and the single-retrieval pattern in `rag.py` haven't yet hit a problem LangGraph would solve. Revisit when a real multi-step agent workflow is needed.

### 6. RAG quality roadmap (next, in order)
Two Tier-1 retrieval upgrades are done (chunking + BGE — see the RAG layer section), and a retrieval eval harness now exists at `eval/rag_eval.py` (run with `uv run python eval/rag_eval.py`; no API key needed — retrieval only). It scores hit-rate@1/3/6 + MRR over a 15-question gold set plus off-topic controls.

**Current baseline (Session 13):** hit-rate@1 = **100%**, MRR = **1.000**, both off-topic controls below the 0.5 badge cut. The agreed next steps:

1. **Harden the eval harness first — it's saturated.** A perfect score means it can't yet measure the re-ranker's benefit (it'll show 100% → 100%). An eval everything passes isn't measuring anything. To give it discriminating power:
   - **Chunk-level gold** — expect a specific `section` (`outlier`, `diagnosis`, …), not just a filename, so "right file, wrong finding" counts as a miss. The gold set in `rag_eval.py` is currently filename-level and lenient (many questions accept "either incident").
   - **Adversarial near-misses** — questions where two chunks compete, so *ranking order* actually matters.
   - **More data** — as pipeline runs accumulate reports, distractors grow and the task gets genuinely harder.
   - Caveat already in the file: the gold set is coupled to the current `data/` filenames (gitignored, machine-specific). The robust long-term fix is a *frozen eval fixture* — a small fixed set of report JSONs committed under `eval/` so the harness is reproducible across machines and runs.
2. **Cross-encoder re-ranker** — two-stage retrieval: pull top-20 with the BGE bi-encoder, re-rank with `cross-encoder/ms-marco-MiniLM-L-6-v2`, keep top-6. The bi-encoder embeds query and chunk separately; the cross-encoder reads them together, so relevance is far more accurate. The showcase upgrade — but only build it *after* the harness can prove it helps.
3. Lower-priority: metadata filtering by `type` (`where={"type": ...}`), inline `[filename]` citations in the prompt, HyDE/query expansion.

**Mental model carried forward:** an eval is only as useful as its hardest case. You build it to *fail* on the current system in the places you want to improve — then a passing score means something.

---

## Operational gotchas worth knowing

### `.env` history exposure
A Groq API key was previously committed to git history (Session 6 era). The key has been revoked and a new one issued. `.env` is now correctly in `.gitignore`. Future projects: add `.env` to `.gitignore` BEFORE creating the file.

### PowerShell quirks
- Use `New-Item -ItemType Directory -Force -Path foo/bar` instead of `mkdir -p`
- `Copy-Item` is silent on success — no output means it worked
- `notepad .env` is the path of least resistance for editing the env file
- Auto-reload (`uvicorn --reload`, `streamlit run`) works fine but won't always pick up changes to imported modules — sometimes a full restart is needed

### Dagster decorator gotcha
`deps=[asset_function]` fails because `@asset` turns the function into an `AssetsDefinition` object that has no `__name__`. Use `deps=["asset_name"]` (string form) instead.

### Module-level vs function-level `mkdir`
`mkdir(exist_ok=True)` at module top-level runs at import time, before Dagster sets the working directory — so the folder gets created in the wrong place. Always put `mkdir` calls INSIDE the asset functions that need them.

### `pyproject.toml` + `uv.lock` show as dirty
Whenever `uv add` runs, both files update. Always commit them together.

---

## The portfolio narrative (for interviews)

Three projects, one coherent story:

**Project 1 — EDA Agent.** Interactive data quality analysis tool. Demonstrates: typed Pydantic contracts, three-layer separation (analysis / agent / UI), LLM integration, browser UI.

**Project 2 — Self-Healing Pipeline.** Embeds the EDA Agent's analysis and agent layers as the intelligence layer of an automated medallion pipeline. Adds bronze/silver/gold orchestration, dead-letter quarantine, automated LLM triage, freshness-aware serving, integration tests, scheduling. Demonstrates: production pipeline patterns, reusable architecture, operational discipline.

**Project 3 — RAG knowledge layer.** ChromaDB vector store on top of the pipeline's quality reports and incident reports. Plain-English chat interface in the dashboard. Demonstrates: vector databases, semantic retrieval, grounded LLM answers with source citations.

**The pitch:** "I built an analysis agent, then proved its architecture was reusable by embedding it in a self-healing pipeline, then added a retrieval layer over the pipeline's institutional knowledge so non-technical stakeholders can query its history in plain English. Same typed primitives, three contexts, one coherent system."

---

## What a Claude Code session should do first

1. Read this file, the README, and `EDA_HANDOFF.md` to get oriented
2. Verify the environment: `uv sync`, `.env` exists with `GROQ_API_KEY`, data folders exist
3. Run the test suite: `uv run pytest tests/ -v` — should be 3 passing
4. Confirm the three processes start: Dagster, Uvicorn, Streamlit
5. Ask Eric which thread to pick up: Polars migration / README + diagram update / cloud deployment / something else

---

## Eric's preferences (for the teaching style to maintain)

- Mental models before code. Explain the architectural reasoning, not just the syntax.
- Concrete analogies where they help; one good one beats three mediocre.
- Spaced reinforcement of architectural patterns (typed contracts, layer separation) when natural moments arise — not lectures.
- End-of-session structured debriefs: what was built, what was learned, why it matters, how it fits.
- British English by default.
- Bilingual EN/ES support for consulting vocabulary (he targets Minsait, Accenture, Capgemini in Spain).
- Working knowledge respected: he has the EDA Agent and pipeline shipped, Python/Pydantic/LLM fundamentals solid, has identified terminal/Git/architecture as growth areas he has been actively closing.
- Cross-machine workflow (consu and dedse, both Windows + PowerShell + VS Code + uv).

---

*Stack carried forward into next phase: everything above, plus Polars and AWS to be added. New patterns to introduce: lazy evaluation, columnar processing, containerisation, cloud storage, managed orchestration.*
