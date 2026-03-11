"""Streamlit chat UI for the Sports News RAG system.

Features:
  4.1 -- Chat interface with message history
  4.2 -- Sidebar controls (status, top_k, team filter, reranker, manual ingest)
  4.3 -- Expandable response details (sources + latency metrics)
"""

import json
import os

import streamlit as st
import requests

API_URL = os.environ.get("RAG_API_URL", "http://rag-api:8000")

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Sports News RAG", page_icon="⚽", layout="wide")

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# API helper functions
# ---------------------------------------------------------------------------


def api_health() -> dict | None:
    """Call GET /health and return the JSON response, or None on failure."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def api_status() -> dict | None:
    """Call GET /status and return the JSON response, or None on failure."""
    try:
        resp = requests.get(f"{API_URL}/status", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def api_query_stream(query_text: str, top_k: int, team_filter: str | None):
    """Stream from POST /query/stream; yields parsed NDJSON dicts.

    Raises ``requests.RequestException`` on connection failure so the
    caller can display an error message.
    """
    payload: dict = {"query": query_text, "top_k": top_k}
    if team_filter:
        payload["team_filter"] = team_filter
    resp = requests.post(
        f"{API_URL}/query/stream", json=payload, stream=True, timeout=300
    )
    resp.raise_for_status()
    for raw_line in resp.iter_lines():
        if raw_line:
            yield json.loads(raw_line)


def api_ingest() -> dict | None:
    """Call POST /ingest to trigger manual ingestion."""
    try:
        resp = requests.post(f"{API_URL}/ingest", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Ingestion request failed: {exc}")
        return None


def api_documents() -> list | None:
    """Call GET /documents and return the list of document payloads."""
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


# ---------------------------------------------------------------------------
# 4.3 -- Response details renderer (defined before the message loop)
# ---------------------------------------------------------------------------


def render_response_details(sources: list, metrics: dict) -> None:
    """Render an expandable section with sources and latency metrics.

    Must be called inside a ``st.chat_message("assistant")`` context.
    """
    with st.expander("View sources & metrics"):
        # -- Latency metrics --------------------------------------------------
        st.subheader("Latency Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Search", f"{metrics.get('search_latency_ms', 0):.0f} ms")
        col2.metric("LLM", f"{metrics.get('llm_latency_ms', 0):.0f} ms")
        col3.metric("Total", f"{metrics.get('total_latency_ms', 0):.0f} ms")

        ctx_util = metrics.get("context_utilization", 0)
        st.write(f"**Context utilization:** {ctx_util:.1%}")

        # -- Sources -----------------------------------------------------------
        st.subheader("Sources")
        if not sources:
            st.write("No sources retrieved.")
        else:
            for i, src in enumerate(sources, start=1):
                title = src.get("title", "Untitled")
                url = src.get("url", "")
                score = src.get("score", 0.0)
                if url:
                    st.markdown(
                        f"**[Source {i}]** {title}  \n"
                        f"Score: `{score:.4f}`  \n"
                        f"[{url}]({url})"
                    )
                else:
                    st.markdown(
                        f"**[Source {i}]** {title}  \n"
                        f"Score: `{score:.4f}`"
                    )


# ---------------------------------------------------------------------------
# 4.2 -- Sidebar controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("System Status")

    health = api_health()
    if health and health.get("status") == "healthy":
        st.success("API: Healthy")
    else:
        st.error("API: Unreachable")

    status_data = api_status()
    if status_data:
        st.write(f"**Pipeline status:** {status_data.get('status', 'unknown')}")
        last_run = status_data.get("last_run")
        if last_run:
            st.write(f"**Last run:** {last_run}")
        articles = status_data.get("articles_processed", 0)
        st.write(f"**Articles processed:** {articles}")

    # Show vector count via /documents endpoint
    docs = api_documents()
    if docs is not None:
        st.write(f"**Documents in store:** {len(docs)}")

    st.divider()
    st.header("Settings")

    top_k = st.slider("Top K (context chunks)", min_value=1, max_value=20, value=5)
    team_filter_input = st.text_input(
        "Team filter", placeholder="e.g. Manchester United"
    )
    use_reranker = st.checkbox("Enable reranker", value=False)

    st.divider()

    if st.button("Trigger Manual Ingestion"):
        with st.spinner("Triggering ingestion..."):
            result = api_ingest()
        if result:
            st.success(result.get("message", "Done"))

# ---------------------------------------------------------------------------
# 4.1 -- Chat interface
# ---------------------------------------------------------------------------

st.title("Sports News RAG")
st.caption("Ask questions about recent football/soccer news.")

# Display all previous messages from history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # 4.3 -- Show expandable details for assistant messages that have them
        if msg["role"] == "assistant" and "sources" in msg:
            render_response_details(msg["sources"], msg.get("metrics", {}))

# Handle new user input
user_input = st.chat_input("Ask about football/soccer news...")

if user_input:
    # Append user message to history (rendered on rerun via the loop above)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Resolve team filter (empty string -> None)
    team_filter = team_filter_input.strip() if team_filter_input else None

    # Stream the RAG answer token-by-token so the user sees progress immediately
    sources: list = []
    metrics: dict = {}
    accumulated = ""

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        try:
            for event in api_query_stream(user_input, top_k=top_k, team_filter=team_filter):
                etype = event.get("type")

                if etype == "sources":
                    sources = event.get("sources", [])
                    search_ms = event.get("search_latency_ms", 0)
                    metrics["search_latency_ms"] = search_ms
                    # Show a brief "found N sources" note while LLM generates
                    answer_placeholder.markdown(
                        f"*Found {len(sources)} source(s) — generating answer…*"
                    )

                elif etype == "token":
                    accumulated += event.get("text", "")
                    # Live token display with blinking cursor
                    answer_placeholder.markdown(accumulated + "▌")

                elif etype == "done":
                    metrics["llm_latency_ms"] = event.get("llm_latency_ms", 0)
                    metrics["context_utilization"] = event.get("context_utilization", 0)
                    metrics["total_latency_ms"] = event.get("total_latency_ms", 0)
                    break

        except requests.RequestException as exc:
            accumulated = "Sorry, I could not get a response from the API."
            st.error(f"API request failed: {exc}")

        # Finalise answer (remove cursor)
        answer_placeholder.markdown(accumulated or "No answer returned.")

        # Show sources & metrics inline (for this new message, before rerun)
        if sources or metrics:
            render_response_details(sources, metrics)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": accumulated or "No answer returned.",
            "sources": sources,
            "metrics": metrics,
        }
    )

    st.rerun()
