"""
Streamlit dashboard for the self-healing pipeline.
Reads data from FastAPI and searches local reports through the retrieval module.
This is what a non-technical stakeholder would see.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime
import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from backend.rag import (
    index_documents,
    retrieve_context,
    stream_answer,
    SIMILARITY_STRONG,
    SIMILARITY_LOOSE,
)
from backend.pipeline.datasets import ACTIVE_DATASET

DS = ACTIVE_DATASET
API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Pipeline Agent Dashboard",
    page_icon=DS.icon,
    layout="wide",
)

st.title(f"{DS.icon} Self-Healing Pipeline — {DS.label}")
st.caption("Real-time view of the data pipeline's state and output, served via FastAPI.")


# ----- Fetch from API -----

@st.cache_data(ttl=10)
def fetch_data():
    return requests.get(f"{API_BASE}/data", timeout=10).json()

@st.cache_data(ttl=10)
def fetch_health():
    return requests.get(f"{API_BASE}/health", timeout=10).json()


try:
    data = fetch_data()
    health = fetch_health()
except requests.exceptions.RequestException as e:
    st.error(
        f"Could not reach the API at {API_BASE}. "
        "Make sure the FastAPI server is running (`uv run uvicorn backend.api:app --reload`)."
    )
    st.exception(e)
    st.stop()


# ----- Freshness banner -----

freshness = data["freshness"]
if freshness["is_fresh"]:
    age_minutes = freshness["age_seconds"] / 60
    st.success(
        f"✅ **Data is fresh.** Last gold promotion was {age_minutes:.1f} minutes ago."
    )
else:
    st.warning(
        f"⚠️ **Data is stale.** {freshness['staleness_reason']}"
    )


# ----- Top-level metrics -----

col1, col2, col3, col4 = st.columns(4)
col1.metric("Pipeline status", health["status"].upper())
col2.metric("Rows in gold", data["row_count"])
col3.metric(
    "Data age",
    f"{freshness['age_seconds'] / 60:.0f} min"
)
col4.metric("Recent incidents", health["recent_incident_count"])


# ----- Current gold dataset -----

st.subheader("Current gold dataset")
df = pd.DataFrame(data["rows"])
display_cols = [c for c in DS.display_columns if c in df.columns]
display_df = df[display_cols] if display_cols else df
st.dataframe(display_df, use_container_width=True, hide_index=True)


# ----- Visualisations -----

st.subheader("Visual snapshot")

# Bar-chart the dataset's headline numeric columns against its entity column.
# For large datasets, show only the highest-magnitude rows so the chart stays legible.
CHART_COLOURS = ["#f59e0b", "#3b82f6", "#10b981", "#ef4444"]
chart_cols = [c for c in DS.chart_columns if c in df.columns]
entity = DS.entity_column if DS.entity_column in df.columns else None

if chart_cols and entity:
    cols = st.columns(len(chart_cols))
    for i, (metric, container) in enumerate(zip(chart_cols, cols)):
        plot_df = df[[entity, metric]].dropna()
        if len(plot_df) > 15:
            plot_df = plot_df.reindex(plot_df[metric].abs().sort_values(ascending=False).index).head(15)
        with container:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(plot_df[entity].astype(str), plot_df[metric], color=CHART_COLOURS[i % len(CHART_COLOURS)])
            ax.set_ylabel(metric)
            ax.set_title(f"{metric} by {entity}")
            ax.tick_params(axis="x", labelrotation=90, labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
else:
    st.info("No chartable numeric columns configured for this dataset.")


# ----- Recent incidents -----

st.subheader("Recent incidents")

if health["recent_incident_count"] == 0:
    st.info("No recent incidents recorded. The pipeline has been healthy.")
else:
    st.warning(
        f"{health['recent_incident_count']} incident(s) recorded recently. "
        "Each represents a pipeline run where the quality gate blocked promotion. "
        "Click any incident below to read the plain-English report."
    )

    from pathlib import Path
    import json as _json

    INCIDENTS_DIR = Path("data/incidents")

    for incident_filename in health["recent_incidents"]:
        incident_path = INCIDENTS_DIR / incident_filename
        if not incident_path.exists():
            continue

        # The optional sequence distinguishes incidents within the same second.
        try:
            day, time, *sequence = incident_path.stem.removeprefix("incident_").split("_")
            dt = datetime.strptime(f"{day}_{time}", "%Y%m%d_%H%M%S")
            friendly_ts = dt.strftime("%d %b %Y at %H:%M:%S")
            if sequence:
                friendly_ts += f" (#{int(sequence[0]) + 1})"
        except ValueError:
            friendly_ts = incident_filename

        with st.expander(f"🚨 Incident on {friendly_ts}"):
            incident = _json.loads(incident_path.read_text())

            # 1. Why the gate failed
            st.markdown("**Why the quality gate failed**")
            for failure in incident.get("gate_failures", []):
                st.markdown(f"- {failure}")

            # 2. Dataset-level LLM insights
            insights = incident.get("llm_insights", [])
            if insights:
                st.markdown("**Dataset-level findings (LLM-generated)**")
                for ins in insights:
                    severity = ins.get("severity", "unknown").upper()
                    severity_colour = {
                        "HIGH":   "🔴",
                        "MEDIUM": "🟡",
                        "LOW":    "🟢",
                    }.get(severity, "⚪")
                    st.markdown(f"{severity_colour} **[{severity}]** {ins.get('finding', '')}")
                    cols_involved = ins.get("columns_involved", [])
                    if cols_involved:
                        st.caption(f"Columns involved: {', '.join(cols_involved)}")
                    action = ins.get("recommended_action")
                    if action:
                        st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;➡️ _Recommended action:_ {action}")
                    st.markdown("")

            # 3. Per-row diagnoses
            diagnoses = incident.get("quarantine_diagnoses", [])
            if diagnoses:
                st.markdown("**Quarantined rows — individual diagnoses**")
                for d in diagnoses:
                    diag = d.get("diagnosis", {})
                    entity_val = d.get("entity", d.get("city", "unknown"))
                    column = d.get("column", "")
                    value = d.get("value", "")
                    cause = diag.get("likely_cause", "unknown")
                    confidence = diag.get("confidence", "unknown")
                    explanation = diag.get("explanation", "")

                    cause_label = {
                        "data_error":           "🛠️ Likely data error",
                        "genuine_extreme":      "📈 Likely genuine extreme value",
                        "insufficient_context": "❓ Insufficient context",
                    }.get(cause, cause)

                    st.markdown(
                        f"**{entity_val}** — `{column}` = `{value}` &nbsp;&nbsp;"
                        f"{cause_label} ({confidence} confidence)"
                    )
                    st.markdown(f"> {explanation}")
                    st.markdown("")


# ----- RAG Knowledge Base — chat interface -----

st.subheader("💬 Ask the pipeline")
st.caption(
    "Ask any question about historical pipeline runs, quality issues, or data anomalies. "
    "Answers are grounded in actual quality reports and incident records."
)

# The knowledge base is shared across every dataset. By default, scope the chat
# to the active dataset so answers stay on-topic; opt out to search all history.
search_all = st.checkbox(
    f"Search across all datasets (default: only {DS.label})",
    value=False,
    help="When off, retrieval is filtered to the active dataset's reports and incidents.",
)
scope_dataset = None if search_all else DS.name

# Top row: index controls and document count
col_index, col_count, col_clear = st.columns([2, 1, 1])

with col_index:
    if st.button("🔄 Rebuild knowledge base index"):
        with st.spinner("Indexing reports and incidents..."):
            n = index_documents(force_reindex=True)
        st.success(f"Indexed {n} document(s) into the knowledge base.")

with col_count:
    try:
        from backend.rag import _get_chroma_collection
        count = _get_chroma_collection().count()
        st.metric("Documents indexed", count)
    except Exception:
        st.metric("Documents indexed", 0)

with col_clear:
    st.markdown("&nbsp;", unsafe_allow_html=True)
    if st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.rerun()

# Initialise chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def render_grounding_badge(top_score):
    """Turn the best retrieval similarity into an honest trust signal."""
    if top_score is None:
        return
    if top_score >= SIMILARITY_STRONG:
        st.caption(f"🟢 Strong match — answer is well grounded in the records ({top_score:.0%}).")
    elif top_score >= SIMILARITY_LOOSE:
        st.caption(f"🟡 Loose match — answer may be only partly grounded ({top_score:.0%}).")
    else:
        st.caption(f"🔴 Weak match — few closely related records, treat with caution ({top_score:.0%}).")


def render_sources(sources):
    """Show the receipts: which records the answer was drawn from."""
    if not sources:
        return
    with st.expander(f"📄 Answered from {len(sources)} record(s) — click to inspect"):
        for s in sources:
            type_label = s["type"].replace("_", " ").title()
            section = s.get("section", "")
            section_label = f" · {section} finding" if section and section != "summary" else ""
            dataset_label = f" · {s['dataset']}" if s.get("dataset") and s["dataset"] != "unknown" else ""
            st.markdown(f"**{type_label}**{section_label}{dataset_label} · `{s['filename']}` · match {s['score']:.0%}")
            st.caption(s["text"])

# Follow-up suggestion pools
INITIAL_SUGGESTIONS = [
    "Have there been any anomalies in the data?",
    "What columns have had quality issues?",
    "Has the pipeline ever blocked promotion to gold?",
]

FOLLOWUP_SUGGESTIONS = [
    "Can you give me more detail on the most severe issue?",
    "When did the most recent incident occur?",
    f"Which {DS.entity_column} values have been affected most often?",
    "What corrective action would you recommend?",
    "How confident is the diagnosis on those rows?",
]

# Render conversation history
chat_container = st.container()
with chat_container:
    if not st.session_state.chat_history:
        # Empty state — show initial suggestions
        st.markdown("**Try one of these to get started:**")
        sug_cols = st.columns(3)
        clicked_suggestion = None
        for col, suggestion in zip(sug_cols, INITIAL_SUGGESTIONS):
            with col:
                if st.button(suggestion, key=f"init_{suggestion}", use_container_width=True):
                    clicked_suggestion = suggestion
    else:
        clicked_suggestion = None
        for idx, msg in enumerate(st.session_state.chat_history):
            with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_grounding_badge(msg.get("top_score"))
                    render_sources(msg.get("sources", []))

        # After the last assistant message, show follow-up suggestions
        if st.session_state.chat_history[-1]["role"] == "assistant":
            st.markdown("**Follow-up questions:**")
            # Rotate through suggestions based on conversation length so they vary
            offset = len(st.session_state.chat_history) // 2
            shown_followups = [
                FOLLOWUP_SUGGESTIONS[(offset + i) % len(FOLLOWUP_SUGGESTIONS)]
                for i in range(3)
            ]
            sug_cols = st.columns(3)
            for col, suggestion in zip(sug_cols, shown_followups):
                with col:
                    if st.button(suggestion, key=f"fu_{len(st.session_state.chat_history)}_{suggestion}", use_container_width=True):
                        clicked_suggestion = suggestion

# Handle input — from either suggestion click or chat input
user_input = clicked_suggestion or st.chat_input("Ask anything about the pipeline...")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # Render the just-asked question immediately so it doesn't pop in after the answer.
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching knowledge base..."):
            retrieval = retrieve_context(user_input, dataset=scope_dataset)

        if retrieval["status"] == "empty":
            answer = "The knowledge base is empty. Click **Rebuild knowledge base index** above to get started."
            st.markdown(answer)
            sources, top_score = [], None
        elif retrieval["status"] == "no_match" or not retrieval["sources"]:
            answer = "I don't have any records that match that question."
            st.markdown(answer)
            sources, top_score = [], None
        else:
            # Stream the answer token-by-token, then show the grounding evidence.
            answer = st.write_stream(stream_answer(user_input, retrieval["context"]))
            sources, top_score = retrieval["sources"], retrieval["top_score"]
            render_grounding_badge(top_score)
            render_sources(sources)

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "top_score": top_score,
    })
    st.rerun()
    
    # ----- Footer -----

st.divider()
st.caption(
    f"Dashboard refreshed at {datetime.now().strftime('%H:%M:%S')}. "
    f"Source file: `{data['source_file']}`. "
    "Data fetched from the FastAPI serving layer — not from disk directly."
)
