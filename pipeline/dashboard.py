"""
Streamlit dashboard for the self-healing pipeline.
Reads from the FastAPI serving layer — never the file system directly.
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
from pipeline.rag import index_documents, query_knowledge_base

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Pipeline Agent Dashboard",
    page_icon="🌦️",
    layout="wide",
)

st.title("Self-Healing Pipeline — Live Dashboard")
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
        "Make sure the FastAPI server is running (`uv run uvicorn pipeline.api:app --reload`)."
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
display_df = df[["city", "temperature_c", "windspeed_kmh", "weathercode", "is_day", "fetch_time"]]
st.dataframe(display_df, use_container_width=True, hide_index=True)


# ----- Visualisations -----

st.subheader("Visual snapshot")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["city"], df["temperature_c"], color="#f59e0b")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Temperature by city")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)

with chart_col2:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["city"], df["windspeed_kmh"], color="#3b82f6")
    ax.set_ylabel("Wind speed (km/h)")
    ax.set_title("Wind speed by city")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)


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

        # Pull a friendly timestamp out of the filename: incident_YYYYMMDD_HHMMSS.json
        try:
            ts_part = incident_filename.replace("incident_", "").replace(".json", "")
            dt = datetime.strptime(ts_part, "%Y%m%d_%H%M%S")
            friendly_ts = dt.strftime("%d %b %Y at %H:%M:%S")
        except Exception:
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
                    city = d.get("city", "unknown")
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
                        f"**{city}** — `{column}` = `{value}` &nbsp;&nbsp;"
                        f"{cause_label} ({confidence} confidence)"
                    )
                    st.markdown(f"> {explanation}")
                    st.markdown("")


# ----- RAG Knowledge Base -----

st.subheader("Ask the pipeline")
st.caption(
    "Ask any question about historical pipeline runs, quality issues, or data anomalies. "
    "Answers are grounded in actual quality reports and incident records."
)

col_index, col_count = st.columns([2, 1])

with col_index:
    if st.button("Rebuild knowledge base index"):
        with st.spinner("Indexing reports and incidents..."):
            n = index_documents(force_reindex=True)
        st.success(f"Indexed {n} document(s) into the knowledge base.")

with col_count:
    try:
        from pipeline.rag import _get_chroma_collection
        count = _get_chroma_collection().count()
        st.metric("Documents indexed", count)
    except Exception:
        st.metric("Documents indexed", 0)

question = st.text_input(
    "Your question",
    placeholder="e.g. Have there been any temperature anomalies? What columns have had quality issues?"
)

if question:
    with st.spinner("Searching knowledge base and generating answer..."):
        answer = query_knowledge_base(question)
    st.markdown("**Answer:**")
    st.info(answer)

    # ----- Footer -----

st.divider()
st.caption(
    f"Dashboard refreshed at {datetime.now().strftime('%H:%M:%S')}. "
    f"Source file: `{data['source_file']}`. "
    "Data fetched from the FastAPI serving layer — not from disk directly."
)