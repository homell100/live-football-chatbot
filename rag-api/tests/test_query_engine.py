"""Tests for query_engine — embed query, vector search, rerank, LLM, context utilization."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from unittest.mock import AsyncMock, patch, MagicMock


# ---------------------------------------------------------------------------
# Helpers — build fake Qdrant search results
# ---------------------------------------------------------------------------

def _make_search_result(payload, score=0.85):
    """Return a mock Qdrant ScoredPoint."""
    result = MagicMock()
    result.id = "abc123"
    result.score = score
    result.payload = payload
    return result


_DEFAULT_PAYLOAD = {
    "chunk_text": "Manchester United won the match against Chelsea 2-1 on Saturday.",
    "source": "BBC Sport",
    "title": "Premier League Results",
    "url": "https://example.com/article1",
    "published_at": "2025-01-15T10:00:00Z",
}

_DEFAULT_PAYLOAD_2 = {
    "chunk_text": "Liverpool secured a dominant victory over Arsenal with three goals in the second half.",
    "source": "Sky Sports",
    "title": "Liverpool vs Arsenal Recap",
    "url": "https://example.com/article2",
    "published_at": "2025-01-14T18:00:00Z",
}


# ---------------------------------------------------------------------------
# Test: end-to-end query with mocked dependencies
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.get_system_prompt", return_value="You are a sports assistant.")
@patch("query_engine.build_prompt", return_value="assembled prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Manchester United beat Chelsea 2-1.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_query_end_to_end(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_reranker_enabled,
):
    """Full query flow: embed -> search -> build prompt -> LLM -> return structured dict."""
    # Setup config
    mock_config.return_value.collection_name = "sports_news"

    # Setup Qdrant client
    mock_client = MagicMock()
    mock_client.search.return_value = [_make_search_result(_DEFAULT_PAYLOAD, score=0.90)]
    mock_get_client.return_value = mock_client

    from query_engine import query

    result = await query("What happened in the Premier League?")

    # Verify structure
    assert "answer" in result
    assert "sources" in result
    assert "metrics" in result
    assert result["answer"] == "Manchester United beat Chelsea 2-1."

    # Verify embed was called with the query
    mock_embed.assert_called_once_with(["What happened in the Premier League?"])

    # Verify Qdrant search was called
    mock_client.search.assert_called_once()

    # Verify build_prompt was called
    mock_build_prompt.assert_called_once()

    # Verify LLM generate was called
    mock_generate.assert_called_once()


# ---------------------------------------------------------------------------
# Test: team filter applied correctly
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Answer.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_query_with_team_filter(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_reranker_enabled,
):
    """When team_filter is provided, Qdrant search must include a MatchValue filter on 'teams'."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = [_make_search_result(_DEFAULT_PAYLOAD)]
    mock_get_client.return_value = mock_client

    from query_engine import query

    await query("Latest results?", team_filter="Manchester United")

    # Inspect the call to client.search
    search_call = mock_client.search.call_args
    query_filter = search_call.kwargs.get("query_filter") or search_call[1].get("query_filter")

    assert query_filter is not None, "Expected a query_filter when team_filter is given"


@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Answer.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_query_without_team_filter(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_reranker_enabled,
):
    """When team_filter is None, no query_filter should be passed (or it should be None)."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = [_make_search_result(_DEFAULT_PAYLOAD)]
    mock_get_client.return_value = mock_client

    from query_engine import query

    await query("Latest results?", team_filter=None)

    search_call = mock_client.search.call_args
    query_filter = search_call.kwargs.get("query_filter") or search_call[1].get("query_filter")

    assert query_filter is None, "Expected no query_filter when team_filter is None"


# ---------------------------------------------------------------------------
# Test: sources list structure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Answer text.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_sources_structure(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_reranker_enabled,
):
    """Each source dict must contain chunk_text, source, title, url, score, published_at."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = [
        _make_search_result(_DEFAULT_PAYLOAD, score=0.90),
        _make_search_result(_DEFAULT_PAYLOAD_2, score=0.85),
    ]
    mock_get_client.return_value = mock_client

    from query_engine import query

    result = await query("Football news", top_k=5)

    sources = result["sources"]
    assert len(sources) == 2

    required_keys = {"chunk_text", "source", "title", "url", "score", "published_at"}
    for source in sources:
        assert required_keys.issubset(source.keys()), f"Missing keys: {required_keys - source.keys()}"

    # Verify first source values
    assert sources[0]["chunk_text"] == _DEFAULT_PAYLOAD["chunk_text"]
    assert sources[0]["source"] == "BBC Sport"
    assert sources[0]["title"] == "Premier League Results"
    assert sources[0]["url"] == "https://example.com/article1"
    assert sources[0]["score"] == 0.90
    assert sources[0]["published_at"] == "2025-01-15T10:00:00Z"


# ---------------------------------------------------------------------------
# Test: latency metrics returned
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Some answer.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_metrics_structure(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_reranker_enabled,
):
    """Metrics dict must include search_latency_ms, llm_latency_ms, total_latency_ms, context_utilization."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = [_make_search_result(_DEFAULT_PAYLOAD)]
    mock_get_client.return_value = mock_client

    from query_engine import query

    result = await query("Test query")

    metrics = result["metrics"]
    assert "search_latency_ms" in metrics
    assert "llm_latency_ms" in metrics
    assert "total_latency_ms" in metrics
    assert "context_utilization" in metrics

    # Latencies should be non-negative floats
    assert isinstance(metrics["search_latency_ms"], float)
    assert isinstance(metrics["llm_latency_ms"], float)
    assert isinstance(metrics["total_latency_ms"], float)
    assert isinstance(metrics["context_utilization"], float)

    assert metrics["search_latency_ms"] >= 0
    assert metrics["llm_latency_ms"] >= 0
    assert metrics["total_latency_ms"] >= 0
    assert 0.0 <= metrics["context_utilization"] <= 1.0


# ---------------------------------------------------------------------------
# Test: reranker called when enabled
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=True)
@patch("query_engine.rerank")
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Reranked answer.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_reranker_called_when_enabled(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_rerank, mock_reranker_enabled,
):
    """When reranker is enabled, rerank() is called and search limit is top_k*2."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = [
        _make_search_result(_DEFAULT_PAYLOAD, score=0.90),
        _make_search_result(_DEFAULT_PAYLOAD_2, score=0.85),
    ]
    mock_get_client.return_value = mock_client

    # rerank returns the first result only
    mock_rerank.return_value = [{
        "chunk_text": _DEFAULT_PAYLOAD["chunk_text"],
        "source": "BBC Sport",
        "title": "Premier League Results",
        "url": "https://example.com/article1",
        "score": 0.95,
        "published_at": "2025-01-15T10:00:00Z",
    }]

    from query_engine import query

    result = await query("Premier League?", top_k=5)

    # rerank should have been called
    mock_rerank.assert_called_once()
    rerank_args = mock_rerank.call_args
    assert rerank_args[0][0] == "Premier League?"  # query_text
    assert rerank_args[0][2] == 5  # top_k

    # Qdrant search limit should be top_k * 2 = 10
    search_call = mock_client.search.call_args
    limit_used = search_call.kwargs.get("limit") or search_call[1].get("limit")
    assert limit_used == 10, f"Expected limit=10 (top_k*2) but got {limit_used}"


@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.rerank")
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="Answer.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_reranker_not_called_when_disabled(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_rerank, mock_reranker_enabled,
):
    """When reranker is disabled, rerank() must NOT be called and limit = top_k."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = [_make_search_result(_DEFAULT_PAYLOAD)]
    mock_get_client.return_value = mock_client

    from query_engine import query

    await query("Results?", top_k=5)

    mock_rerank.assert_not_called()

    search_call = mock_client.search.call_args
    limit_used = search_call.kwargs.get("limit") or search_call[1].get("limit")
    assert limit_used == 5, f"Expected limit=5 (top_k) but got {limit_used}"


# ---------------------------------------------------------------------------
# Test: context utilization calculation
# ---------------------------------------------------------------------------

def test_context_utilization_full_overlap():
    """If the answer is entirely drawn from context, utilization should be ~1.0."""
    from query_engine import _calculate_context_utilization

    context_chunks = [
        {"chunk_text": "Manchester United won the match against Chelsea 2-1 on Saturday."},
    ]
    answer = "Manchester United won the match against Chelsea 2-1 on Saturday."
    util = _calculate_context_utilization(answer, context_chunks)
    assert util == pytest.approx(1.0)


def test_context_utilization_no_overlap():
    """If the answer shares no trigrams with context, utilization should be 0.0."""
    from query_engine import _calculate_context_utilization

    context_chunks = [
        {"chunk_text": "Liverpool secured a dominant victory over Arsenal."},
    ]
    answer = "The weather is sunny and warm today in California."
    util = _calculate_context_utilization(answer, context_chunks)
    assert util == pytest.approx(0.0)


def test_context_utilization_partial_overlap():
    """Partial overlap produces a value between 0 and 1."""
    from query_engine import _calculate_context_utilization

    context_chunks = [
        {"chunk_text": "Manchester United won the match against Chelsea 2-1."},
    ]
    answer = "Manchester United won the match. It was a great day for football fans."
    util = _calculate_context_utilization(answer, context_chunks)
    assert 0.0 < util < 1.0


def test_context_utilization_empty_answer():
    """Empty answer should return 0.0."""
    from query_engine import _calculate_context_utilization

    context_chunks = [{"chunk_text": "Some context text here."}]
    util = _calculate_context_utilization("", context_chunks)
    assert util == 0.0


def test_context_utilization_short_answer():
    """Very short answer (fewer than 3 words = no trigrams) returns 0.0."""
    from query_engine import _calculate_context_utilization

    context_chunks = [{"chunk_text": "Some context text."}]
    util = _calculate_context_utilization("OK", context_chunks)
    assert util == 0.0


def test_context_utilization_empty_context():
    """Empty context list should return 0.0."""
    from query_engine import _calculate_context_utilization

    util = _calculate_context_utilization("This is a test answer with multiple words.", [])
    assert util == 0.0


def test_context_utilization_multiple_chunks():
    """Trigrams from multiple context chunks are all considered."""
    from query_engine import _calculate_context_utilization

    context_chunks = [
        {"chunk_text": "Manchester United won the match convincingly"},
        {"chunk_text": "a great day for football fans everywhere"},
    ]
    # Each phrase is drawn entirely from one chunk, so all trigrams match.
    answer = "Manchester United won the match convincingly"
    util_a = _calculate_context_utilization(answer, context_chunks)
    assert util_a == pytest.approx(1.0)

    answer_b = "a great day for football fans everywhere"
    util_b = _calculate_context_utilization(answer_b, context_chunks)
    assert util_b == pytest.approx(1.0)

    # Combined answer contains cross-boundary trigrams, so utilization < 1.0
    # but should be > 0.0, proving both chunks contribute.
    combined = "Manchester United won the match convincingly a great day for football fans everywhere"
    util_combined = _calculate_context_utilization(combined, context_chunks)
    assert util_combined > 0.5


# ---------------------------------------------------------------------------
# Test: query with no search results
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("query_engine.is_reranker_enabled", return_value=False)
@patch("query_engine.get_system_prompt", return_value="system")
@patch("query_engine.build_prompt", return_value="prompt")
@patch("query_engine.generate", new_callable=AsyncMock, return_value="I don't have enough information.")
@patch("query_engine.embed_texts", return_value=[[0.1, 0.2, 0.3]])
@patch("query_engine.get_qdrant_client")
@patch("query_engine.get_config")
async def test_query_no_results(
    mock_config, mock_get_client, mock_embed, mock_generate,
    mock_build_prompt, mock_sys_prompt, mock_reranker_enabled,
):
    """When Qdrant returns no results, sources list is empty and LLM is still called."""
    mock_config.return_value.collection_name = "sports_news"

    mock_client = MagicMock()
    mock_client.search.return_value = []
    mock_get_client.return_value = mock_client

    from query_engine import query

    result = await query("Something obscure?")

    assert result["sources"] == []
    assert result["answer"] == "I don't have enough information."
    mock_generate.assert_called_once()
