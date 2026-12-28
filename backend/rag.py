"""RAG engine for the pipeline knowledge base."""

import json
import os
from pathlib import Path
from datetime import datetime

import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import dotenv_values

from backend.pipeline.datasets import DATASETS

REPORTS_DIR = Path("data/reports")
INCIDENTS_DIR = Path("data/incidents")
CHROMA_DIR = Path("data/chroma")
CHROMA_DIR.mkdir(exist_ok=True)

# BGE is an asymmetric retrieval model trained for "short question -> longer
# passage" search. It outperforms MiniLM on retrieval and supports a query-side
# instruction prefix (see QUERY_INSTRUCTION) that closes the question/document gap.
EMBEDDING_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)

# Prepended to the QUERY only (never the documents). This is how BGE asymmetric
# retrieval is meant to be used and materially lifts the match scores.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

COLLECTION_NAME = "pipeline_knowledge_base"

# Cosine distance gives a bounded, interpretable score: similarity = 1 - distance,
# which lands in [0, 1] for these embeddings. That is what powers the grounding badge.
COLLECTION_METADATA = {"hnsw:space": "cosine"}

# Similarity thresholds for the grounding-strength badge. BGE has a higher baseline
# similarity than MiniLM, so these are tuned upward to stay meaningful.
SIMILARITY_STRONG = 0.6
SIMILARITY_LOOSE = 0.5


def _get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _get_chroma_collection():
    return _get_chroma_client().get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=EMBEDDING_FN,
        metadata=COLLECTION_METADATA,
    )


def _normalise_dataset(raw) -> str:
    """Map a report's dataset label onto a registered dataset slug.

    Reports store their dataset under different keys and historical values
    ('silver_weather', 'weather', 'earthquakes'). Matching against the
    registered dataset names by substring collapses those onto one canonical
    slug ('weather', 'earthquakes'), so chunks can be filtered by dataset.
    Returns 'unknown' if nothing matches.
    """
    raw = (raw or "").lower()
    for name in DATASETS:
        if name in raw:
            return name
    return "unknown"


def _infer_incident_dataset(report) -> str:
    """Resolve an incident report's dataset slug.

    New incidents carry an explicit 'dataset' field. Legacy incidents (written
    before dataset-tagging) don't, so fall back to inferring it from the
    quarantine diagnoses' entity column — e.g. a diagnosis keyed on 'city'
    belongs to the weather dataset.
    """
    explicit = report.get("dataset")
    if explicit:
        return _normalise_dataset(explicit)

    entity_to_dataset = {cfg.entity_column: name for name, cfg in DATASETS.items()}
    for diag in report.get("quarantine_diagnoses", []):
        entity_col = diag.get("entity_column")
        if entity_col in entity_to_dataset:
            return entity_to_dataset[entity_col]
        # Pre-rename weather incidents stored the entity under a literal 'city' key.
        if "city" in diag:
            return "weather"
    return "unknown"


def _get_api_key():
    env_path = Path(__file__).parent.parent / ".env"
    env = dotenv_values(str(env_path))
    api_key = env.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found.")
    return api_key


# --- Chunking ---------------------------------------------------------------
# Instead of embedding a whole report as one vector (which averages every finding
# together and blurs the signal), we split each report into small, self-contained
# chunks — one per finding/outlier/diagnosis. Each chunk is natural-language and
# carries enough context (filename, dataset, timestamp) to stand alone, so a query
# matches a tight, focused passage rather than a diluted document.
# Each chunk is a dict: {"section": str, "text": str}.


def _quality_report_chunks(report, filename):
    schema = report.get("schema_profile", {})
    dataset = report.get("dataset_name", "unknown")
    dataset_slug = _normalise_dataset(dataset)
    n_rows = schema.get("n_rows", report.get("n_rows", "unknown"))
    n_cols = schema.get("n_columns", report.get("n_columns", "unknown"))

    chunks = [{
        "section": "summary",
        "text": (
            f"Quality report {filename} for dataset '{dataset}'. "
            f"The dataset has {n_rows} rows and {n_cols} columns. "
            "This record summarises the data quality check for one pipeline run."
        ),
    }]

    for col in report.get("outlier_report", {}).get("columns", []):
        if col.get("outlier_count", 0) > 0:
            chunks.append({
                "section": "outlier",
                "text": (
                    f"Quality report {filename}: anomaly / outlier finding. "
                    f"Column '{col['name']}' had {col['outlier_count']} outlier value(s) — "
                    "anomalies or extreme values outside the normal range. "
                    f"The expected range (IQR bounds) was {col['lower_bound']:.2f} to {col['upper_bound']:.2f}. "
                    "Values outside this range were flagged as potential data quality issues."
                ),
            })

    for col in schema.get("columns", []):
        if col.get("null_count", 0) > 0:
            chunks.append({
                "section": "null",
                "text": (
                    f"Quality report {filename}: missing-data finding. "
                    f"Column '{col['name']}' had {col['null_count']} missing or null value(s). "
                    "Missing values can indicate data collection problems or quality issues."
                ),
            })

    for chunk in chunks:
        chunk["dataset"] = dataset_slug
    return chunks


def _incident_report_chunks(report, filename):
    ts = report.get("timestamp", "unknown")
    failures = report.get("gate_failures", [])
    dataset_slug = _infer_incident_dataset(report)

    summary = (
        f"Incident report {filename} from {ts} for dataset '{dataset_slug}'. "
        "The quality gate blocked promotion to gold for this run. "
    )
    if failures:
        summary += f"Gate failure reasons: {'; '.join(failures)}. "
    summary += (
        "An incident means the pipeline detected a serious data quality problem "
        "and stopped bad data from progressing."
    )
    chunks = [{"section": "summary", "text": summary}]

    for ins in report.get("llm_insights", []):
        cols = ins.get("columns_involved", [])
        text = (
            f"Incident report {filename} ({ts}): dataset-level finding, "
            f"severity {ins.get('severity', 'unknown').upper()}. "
            f"{ins.get('finding', '')} "
            f"Recommended action: {ins.get('recommended_action', 'none given')}. "
        )
        if cols:
            text += f"Columns involved: {', '.join(cols)}."
        chunks.append({"section": "insight", "text": text})

    for diag in report.get("quarantine_diagnoses", []):
        d = diag.get("diagnosis", {})
        chunks.append({
            "section": "diagnosis",
            "text": (
                f"Incident report {filename} ({ts}): row-level diagnosis for "
                f"{diag.get('entity_column', 'entity')} {diag.get('entity', diag.get('city', 'unknown'))}. "
                f"Column '{diag.get('column', '')}' had value {diag.get('value', '')}. "
                f"Likely cause: {d.get('likely_cause', 'unknown')} "
                f"({d.get('confidence', 'unknown')} confidence). "
                f"Explanation: {d.get('explanation', '')}"
            ),
        })

    for chunk in chunks:
        chunk["dataset"] = dataset_slug
    return chunks


def index_documents(force_reindex=False):
    # A forced rebuild deletes and recreates the collection so the cosine metric
    # actually takes effect (Chroma cannot change an existing collection's metric)
    # and any stale documents are dropped.
    if force_reindex:
        try:
            _get_chroma_client().delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = _get_chroma_collection()
    existing_ids = set(collection.get()["ids"])
    documents, ids, metadatas = [], [], []
    indexed_at = datetime.now().isoformat()

    def _add(source_type, filename, chunks):
        for i, chunk in enumerate(chunks):
            doc_id = f"{source_type}_{filename}_{chunk['section']}_{i}"
            if doc_id in existing_ids and not force_reindex:
                continue
            documents.append(chunk["text"])
            ids.append(doc_id)
            metadatas.append({
                "type": source_type,
                "filename": filename,
                "section": chunk["section"],
                "dataset": chunk.get("dataset", "unknown"),
                "indexed_at": indexed_at,
            })

    for path in sorted(REPORTS_DIR.glob("quality_report_*.json")):
        try:
            report = json.loads(path.read_text())
            _add("quality_report", path.name, _quality_report_chunks(report, path.name))
        except Exception as e:
            print(f"Skipping {path.name}: {e}")

    for path in sorted(INCIDENTS_DIR.glob("incident_*.json")):
        try:
            report = json.loads(path.read_text())
            _add("incident_report", path.name, _incident_report_chunks(report, path.name))
        except Exception as e:
            print(f"Skipping {path.name}: {e}")

    if documents:
        collection.upsert(documents=documents, ids=ids, metadatas=metadatas)
    return len(documents)


def retrieve_context(question, n_results=6, dataset=None):
    """Retrieve the most relevant chunks for a question.

    If ``dataset`` is given, retrieval is restricted to chunks tagged with that
    dataset slug (e.g. "weather", "earthquakes"), so a query answers about one
    dataset in isolation. Chunks indexed before dataset-tagging carry no dataset
    metadata and are excluded by the filter — a forced reindex re-tags them.

    Returns a dict the dashboard can render directly:
      - status: "empty" | "no_match" | "ok"
      - sources: list of {filename, type, dataset, score, text}, best match first
      - context: the formatted context block to feed the LLM
      - top_score: similarity of the best match (0..1), or None
    """
    collection = _get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return {"status": "empty", "sources": [], "context": "", "top_score": None}

    query_kwargs = {
        "query_texts": [QUERY_INSTRUCTION + question],
        "n_results": min(n_results, total_docs),
    }
    if dataset:
        query_kwargs["where"] = {"dataset": dataset}

    results = collection.query(**query_kwargs)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    if not docs:
        return {"status": "no_match", "sources": [], "context": "", "top_score": None}

    sources, context_parts = [], []
    for doc, meta, dist in zip(docs, metas, dists):
        # Cosine distance -> similarity, clamped to a sane [0, 1] range.
        score = max(0.0, min(1.0, 1.0 - dist))
        sources.append({
            "filename": meta.get("filename", "unknown"),
            "type": meta.get("type", "unknown"),
            "section": meta.get("section", ""),
            "dataset": meta.get("dataset", "unknown"),
            "score": score,
            "text": doc,
        })
        context_parts.append(
            f"[{meta.get('type', 'document').replace('_', ' ').title()} - {meta.get('filename', 'unknown')}]\n{doc}"
        )

    return {
        "status": "ok",
        "sources": sources,
        "context": "\n\n---\n\n".join(context_parts),
        "top_score": sources[0]["score"],
    }


def _build_messages(question, context):
    system_prompt = (
        "You are a data quality analyst for a self-healing pipeline. "
        "Answer based ONLY on the provided reports. Be specific. "
        "Reference column names, values, and findings. If unsure, say so."
    )
    user_prompt = f"Question: {question}\n\n--- REPORTS ---\n{context}\n--- END ---\n\nAnswer:"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def stream_answer(question, context):
    """Yield the LLM answer token-by-token for a given retrieved context.

    Designed to be passed straight to Streamlit's ``st.write_stream``.
    """
    client = Groq(api_key=_get_api_key())
    stream = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=_build_messages(question, context),
        temperature=0.2,
        max_tokens=600,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def query_knowledge_base(question, n_results=4, dataset=None):
    """Non-streaming convenience wrapper.

    Returns {answer, sources, top_score}. The dashboard uses the streaming
    path (retrieve_context + stream_answer) directly; this exists for any
    caller that just wants the finished answer plus its evidence.
    """
    retrieval = retrieve_context(question, n_results, dataset=dataset)
    if retrieval["status"] == "empty":
        return {"answer": "The knowledge base is empty. Build it first.", "sources": [], "top_score": None}
    if retrieval["status"] == "no_match" or not retrieval["sources"]:
        return {"answer": "No relevant documents found.", "sources": [], "top_score": None}

    answer = "".join(stream_answer(question, retrieval["context"])).strip()
    if not answer:
        answer = "The LLM returned an empty response."
    return {"answer": answer, "sources": retrieval["sources"], "top_score": retrieval["top_score"]}
