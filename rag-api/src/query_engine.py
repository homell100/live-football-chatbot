"""Query engine — LLM-first pipeline with on-demand retrieval via tool use.

Flow:
  1. Call the LLM with the user message + a search_football_news tool definition.
  2a. If the LLM answers directly (greeting, off-topic): return the answer as-is.
  2b. If the LLM calls search_football_news: run the vector search, feed results
      back as a tool message, and call the LLM again for the final answer.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import AsyncIterator, List

from qdrant_client.models import Filter, FieldCondition, MatchValue

from shared.config import get_config
from shared.embeddings import embed_texts
from shared.qdrant_client_factory import get_qdrant_client

from llm_client import stream_generate, generate_with_tools
from prompt_templates import build_prompt, get_system_prompt
from reranker import rerank, is_reranker_enabled
from fixtures_tool import _is_today_query, fetch_fixtures_by_date, format_fixtures_context

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool definition for search_football_news
# ---------------------------------------------------------------------------

SEARCH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "search_football_news",
            "description": (
                "Search for Premier League match scores and goal information. "
                "The knowledge base only contains data about GOALS and WHO SCORED THEM — "
                "it does NOT contain bookings, assists, substitutions, or other statistics. "
                "Use this for any question about match scores or goalscorers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for football news or match information",
                    },
                    "team_filter": {
                        "type": "string",
                        "description": "Optional team name to restrict results to a specific club",
                    },
                },
                "required": ["query"],
            },
        },
    }
]


# ---------------------------------------------------------------------------
# Internal: vector search
# ---------------------------------------------------------------------------

def _dedup_results(results: List[dict], top_k: int) -> List[dict]:
    """Remove duplicate chunks that share the same URL, keep highest score."""
    seen: dict[str, dict] = {}
    for r in results:
        url = r.get("url") or ""
        if url not in seen or r["score"] > seen[url]["score"]:
            seen[url] = r
    deduped = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
    return deduped[:top_k]


async def _run_vector_search(
    query_text: str,
    top_k: int,
    team_filter: str | None,
) -> tuple[List[dict], float]:
    """Embed query, search Qdrant, optionally rerank, dedup. Returns (results, latency_ms)."""
    config = get_config()
    query_vector = embed_texts([query_text])[0]

    query_filter = None
    if team_filter:
        query_filter = Filter(
            must=[FieldCondition(key="teams", match=MatchValue(value=team_filter))]
        )

    reranker_enabled = is_reranker_enabled()
    search_limit = top_k * 2 if reranker_enabled else top_k

    client = get_qdrant_client()
    search_start = time.perf_counter()
    search_results = client.search(
        collection_name=config.collection_name,
        query_vector=query_vector,
        limit=search_limit,
        query_filter=query_filter,
    )
    search_latency_ms = (time.perf_counter() - search_start) * 1000

    results: List[dict] = []
    for hit in search_results:
        results.append({
            "chunk_text": hit.payload.get("chunk_text", ""),
            "source": hit.payload.get("source", ""),
            "title": hit.payload.get("title", ""),
            "url": hit.payload.get("url", ""),
            "score": hit.score,
            "published_at": hit.payload.get("published_at", ""),
            "is_live": hit.payload.get("is_live", False),
        })

    if reranker_enabled:
        results = rerank(query_text, results, top_k)

    results = _dedup_results(results, top_k)
    return results, search_latency_ms


def _format_tool_result(results: List[dict], live_context: str) -> str:
    """Serialise search results into a tool result string for the LLM."""
    parts = []
    if live_context:
        parts.append(f"[Live Data from API-Football]\n{live_context}\n")
    parts.append(build_prompt("", results).replace("Question: ", "").strip())
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def query(
    query_text: str,
    top_k: int = 5,
    team_filter: str | None = None,
) -> dict:
    """LLM-first RAG pipeline. Vector search runs only when the LLM requests it."""
    total_start = time.perf_counter()
    system_prompt = get_system_prompt()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query_text},
    ]

    # --- First LLM call: may answer directly or call the search tool ---
    first_llm_start = time.perf_counter()
    text, tool_calls = await generate_with_tools(messages, SEARCH_TOOL)
    first_llm_ms = (time.perf_counter() - first_llm_start) * 1000

    # --- Direct answer (greeting / off-topic) ---
    if tool_calls is None:
        total_latency_ms = (time.perf_counter() - total_start) * 1000
        return {
            "answer": text,
            "sources": [],
            "metrics": {
                "search_latency_ms": 0.0,
                "llm_latency_ms": first_llm_ms,
                "total_latency_ms": total_latency_ms,
                "context_utilization": 0.0,
            },
        }

    # --- Tool call: extract arguments ---
    tool_call = tool_calls[0]
    try:
        args = json.loads(tool_call.function.arguments)
    except Exception:
        args = {}
    search_query = args.get("query", query_text)
    effective_team = args.get("team_filter") or team_filter

    # --- Live fixture data (today queries) ---
    live_context = ""
    if _is_today_query(query_text):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        fixtures = await fetch_fixtures_by_date(today)
        if fixtures:
            live_context = format_fixtures_context(fixtures, today)

    # --- Vector search ---
    search_start = time.perf_counter()
    results, search_latency_ms = await _run_vector_search(search_query, top_k, effective_team)

    # --- Build messages with tool result and call LLM for final answer ---
    tool_result_text = _format_tool_result(results, live_context)

    messages.append({"role": "assistant", "tool_calls": [
        {
            "id": tool_call.id,
            "type": "function",
            "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
        }
    ]})
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": tool_result_text,
    })

    llm_start = time.perf_counter()
    final_text, _ = await generate_with_tools(messages, [])
    llm_latency_ms = (time.perf_counter() - llm_start) * 1000

    answer = final_text if final_text and not final_text.startswith("Error:") else (
        f"[Source 1] {results[0]['title']}\n{results[0].get('chunk_text', '')[:400]}"
        if results else "I couldn't retrieve information at this time."
    )

    context_utilization = _calculate_context_utilization(answer, results)
    total_latency_ms = (time.perf_counter() - total_start) * 1000

    return {
        "answer": answer,
        "sources": results,
        "metrics": {
            "search_latency_ms": search_latency_ms,
            "llm_latency_ms": llm_latency_ms,
            "total_latency_ms": total_latency_ms,
            "context_utilization": context_utilization,
        },
    }


# ---------------------------------------------------------------------------
# Streaming query
# ---------------------------------------------------------------------------

async def stream_query(
    query_text: str,
    top_k: int = 5,
    team_filter: str | None = None,
) -> AsyncIterator[str]:
    """Streaming LLM-first pipeline. Yields NDJSON lines."""
    total_start = time.perf_counter()
    system_prompt = get_system_prompt()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query_text},
    ]

    # --- First LLM call (non-streaming to detect tool use) ---
    text, tool_calls = await generate_with_tools(messages, SEARCH_TOOL)

    # --- Direct answer ---
    if tool_calls is None:
        yield json.dumps({"type": "sources", "sources": [], "search_latency_ms": 0.0}) + "\n"
        # Stream the direct answer word-by-word to keep the UI consistent
        if text:
            yield json.dumps({"type": "token", "text": text}) + "\n"
        total_latency_ms = (time.perf_counter() - total_start) * 1000
        yield json.dumps({
            "type": "done",
            "llm_latency_ms": 0.0,
            "context_utilization": 0.0,
            "total_latency_ms": total_latency_ms,
        }) + "\n"
        return

    # --- Tool call: run search ---
    tool_call = tool_calls[0]
    try:
        args = json.loads(tool_call.function.arguments)
    except Exception:
        args = {}
    search_query = args.get("query", query_text)
    effective_team = args.get("team_filter") or team_filter

    live_context = ""
    if _is_today_query(query_text):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        fixtures = await fetch_fixtures_by_date(today)
        if fixtures:
            live_context = format_fixtures_context(fixtures, today)

    search_start = time.perf_counter()
    results, search_latency_ms = await _run_vector_search(search_query, top_k, effective_team)

    yield json.dumps({"type": "sources", "sources": results, "search_latency_ms": search_latency_ms}) + "\n"

    # --- Build messages with tool result and stream final answer ---
    tool_result_text = _format_tool_result(results, live_context)

    messages.append({"role": "assistant", "tool_calls": [
        {
            "id": tool_call.id,
            "type": "function",
            "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
        }
    ]})
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": tool_result_text,
    })

    llm_start = time.perf_counter()
    accumulated = ""

    # stream_generate takes a prompt string; we need to call OpenAI with messages directly.
    # Use generate_with_tools with empty tools list to get a plain completion from the
    # full message thread, then yield it as a single token.
    final_text, _ = await generate_with_tools(messages, [])
    llm_latency_ms = (time.perf_counter() - llm_start) * 1000

    if final_text and not final_text.startswith("Error:"):
        accumulated = final_text
        yield json.dumps({"type": "token", "text": final_text}) + "\n"
    elif results:
        top = results[0]
        fallback = f"[Source 1] {top['title']}\n{top.get('chunk_text', '')[:400]}"
        accumulated = fallback
        yield json.dumps({"type": "token", "text": fallback}) + "\n"

    context_utilization = _calculate_context_utilization(accumulated, results)
    total_latency_ms = (time.perf_counter() - total_start) * 1000

    yield json.dumps({
        "type": "done",
        "llm_latency_ms": llm_latency_ms,
        "context_utilization": context_utilization,
        "total_latency_ms": total_latency_ms,
    }) + "\n"


# ---------------------------------------------------------------------------
# Context utilization (trigram overlap)
# ---------------------------------------------------------------------------

def _extract_trigrams(text: str) -> set:
    words = text.lower().split()
    if len(words) < 3:
        return set()
    return {(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)}


def _calculate_context_utilization(answer: str, context_chunks: List[dict]) -> float:
    answer_trigrams = _extract_trigrams(answer)
    if not answer_trigrams:
        return 0.0
    context_trigrams: set = set()
    for chunk in context_chunks:
        context_trigrams |= _extract_trigrams(chunk.get("chunk_text", ""))
    if not context_trigrams:
        return 0.0
    overlap = answer_trigrams & context_trigrams
    return len(overlap) / len(answer_trigrams)
