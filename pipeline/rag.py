"""RAG engine for the pipeline knowledge base."""

import json
import os
from pathlib import Path
from datetime import datetime

import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import dotenv_values

REPORTS_DIR = Path("data/reports")
INCIDENTS_DIR = Path("data/incidents")
CHROMA_DIR = Path("data/chroma")
CHROMA_DIR.mkdir(exist_ok=True)

EMBEDDING_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


def _get_chroma_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name="pipeline_knowledge_base",
        embedding_function=EMBEDDING_FN,
    )


def _get_api_key():
    env_path = Path(__file__).parent.parent / ".env"
    env = dotenv_values(str(env_path))
    api_key = env.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found.")
    return api_key


def _quality_report_to_text(report, filename):
    lines = [f"Quality report: {filename}"]
    schema = report.get("schema_profile", {})
    lines.append(f"Dataset: {report.get('dataset_name', 'unknown')}")
    lines.append(f"Rows: {schema.get('n_rows', 'unknown')}, Columns: {schema.get('n_columns', 'unknown')}")
    for col in report.get("outlier_report", {}).get("columns", []):
        if col.get("outlier_count", 0) > 0:
            lines.append(f"Outliers in '{col['name']}': {col['outlier_count']}. IQR: {col['lower_bound']:.2f} to {col['upper_bound']:.2f}.")
    for col in report.get("schema_profile", {}).get("columns", []):
        if col.get("null_count", 0) > 0:
            lines.append(f"Nulls in '{col['name']}': {col['null_count']}.")
    return "\n".join(lines)


def _incident_report_to_text(report, filename):
    lines = [f"Incident report: {filename}"]
    lines.append(f"Timestamp: {report.get('timestamp', 'unknown')}")
    for failure in report.get("gate_failures", []):
        lines.append(f"Gate failure: {failure}")
    for insight in report.get("llm_insights", []):
        lines.append(f"LLM insight [{insight.get('severity', '').upper()}]: {insight.get('finding', '')} Action: {insight.get('recommended_action', '')}")
    for diag in report.get("quarantine_diagnoses", []):
        d = diag.get("diagnosis", {})
        lines.append(f"Row diagnosis - {diag.get('city', 'unknown')}, column '{diag.get('column', '')}', value {diag.get('value', '')}: {d.get('explanation', '')} Cause: {d.get('likely_cause', '')}. Confidence: {d.get('confidence', '')}.")
    return "\n".join(lines)


def index_documents(force_reindex=False):
    collection = _get_chroma_collection()
    existing_ids = set(collection.get()["ids"])
    documents, ids, metadatas = [], [], []
    for path in sorted(REPORTS_DIR.glob("quality_report_*.json")):
        doc_id = f"quality_{path.stem}"
        if doc_id in existing_ids and not force_reindex:
            continue
        try:
            report = json.loads(path.read_text())
            documents.append(_quality_report_to_text(report, path.name))
            ids.append(doc_id)
            metadatas.append({"type": "quality_report", "filename": path.name, "indexed_at": datetime.now().isoformat()})
        except Exception as e:
            print(f"Skipping {path.name}: {e}")
    for path in sorted(INCIDENTS_DIR.glob("incident_*.json")):
        doc_id = f"incident_{path.stem}"
        if doc_id in existing_ids and not force_reindex:
            continue
        try:
            report = json.loads(path.read_text())
            documents.append(_incident_report_to_text(report, path.name))
            ids.append(doc_id)
            metadatas.append({"type": "incident_report", "filename": path.name, "indexed_at": datetime.now().isoformat()})
        except Exception as e:
            print(f"Skipping {path.name}: {e}")
    if documents:
        collection.upsert(documents=documents, ids=ids, metadatas=metadatas)
    return len(documents)


def query_knowledge_base(question, n_results=4):
    collection = _get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return "The knowledge base is empty. Click Rebuild first."
    results = collection.query(query_texts=[question], n_results=min(n_results, total_docs))
    retrieved_docs = results["documents"][0]
    retrieved_meta = results["metadatas"][0]
    if not retrieved_docs:
        return "No relevant documents found."
    context_parts = []
    for doc, meta in zip(retrieved_docs, retrieved_meta):
        context_parts.append(f"[{meta['type'].replace('_', ' ').title()} - {meta['filename']}]\n{doc}")
    context = "\n\n---\n\n".join(context_parts)
    system_prompt = "You are a data quality analyst for a self-healing pipeline. Answer based ONLY on the provided reports. Be specific. Reference column names, values, and findings. If unsure, say so."
    user_prompt = f"Question: {question}\n\n--- REPORTS ---\n{context}\n--- END ---\n\nAnswer:"
    client = Groq(api_key=_get_api_key())
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.2,
        max_tokens=600,
    )
    content = response.choices[0].message.content
    if content is None:
        return "The LLM returned an empty response."
    return content.strip()
