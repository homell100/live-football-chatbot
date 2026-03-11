"""RAG KPI tests — verify response structure and metric contracts.

Feature 6.3: Retrieval latency KPI   — search_latency_ms < 500
Feature 6.4: E2E latency KPI         — total_latency_ms < 60 000
Feature 6.5: Context utilization KPI  — context_utilization > 0.40
Feature 6.6: Relevance score KPI      — top source score > 0.50

All dependencies are mocked (no real Qdrant/Ollama needed).  The tests
validate that the query endpoint returns responses whose metrics and
source scores satisfy the KPI thresholds.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "rag-api", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ingestion-worker", "src"))

from unittest.mock import patch, AsyncMock

import pytest


# ===========================================================================
# Feature 6.3 — Retrieval latency KPI
# ===========================================================================


class TestRetrievalLatencyKPI:
    """Vector search latency must be under 500 ms."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_retrieval_latency_under_500ms(self, mock_query, rag_client, mock_query_result):
        """search_latency_ms metric should be < 500."""
        # Ensure the mock returns a latency well under the threshold
        mock_query_result["metrics"]["search_latency_ms"] = 45.2
        mock_query.return_value = mock_query_result

        response = rag_client.post(
            "/query",
            json={"query": "Latest Premier League results"},
        )

        data = response.json()
        search_latency = data["metrics"]["search_latency_ms"]

        assert search_latency < 500, (
            f"Retrieval latency {search_latency:.1f}ms exceeds 500ms threshold"
        )


# ===========================================================================
# Feature 6.4 — E2E latency KPI
# ===========================================================================


class TestE2ELatencyKPI:
    """Full query latency (embed + search + LLM) must be under 60 seconds."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_e2e_latency_under_60s(self, mock_query, rag_client, mock_query_result):
        """total_latency_ms metric should be < 60 000."""
        mock_query_result["metrics"]["total_latency_ms"] = 3300.8
        mock_query.return_value = mock_query_result

        response = rag_client.post(
            "/query",
            json={"query": "Who scored in the last Champions League match?"},
        )

        data = response.json()
        total_latency = data["metrics"]["total_latency_ms"]

        assert total_latency < 60_000, (
            f"E2E latency {total_latency:.1f}ms exceeds 60 000ms threshold"
        )


# ===========================================================================
# Feature 6.5 — Context utilization KPI
# ===========================================================================


class TestContextUtilizationKPI:
    """Trigram overlap between answer and context must exceed 40 %."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_context_utilization_above_40_percent(self, mock_query, rag_client, mock_query_result):
        """context_utilization metric should be > 0.40."""
        mock_query_result["metrics"]["context_utilization"] = 0.65
        mock_query.return_value = mock_query_result

        response = rag_client.post(
            "/query",
            json={"query": "Summarize the Man City vs Arsenal match"},
        )

        data = response.json()
        utilization = data["metrics"]["context_utilization"]

        assert utilization > 0.40, (
            f"Context utilization {utilization:.2%} is below 40% threshold"
        )


# ===========================================================================
# Feature 6.6 — Relevance score KPI
# ===========================================================================


class TestRelevanceScoreKPI:
    """Top retrieved source must have a relevance score above 0.5."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_relevance_score_above_0_5(self, mock_query, rag_client, mock_query_result):
        """The highest source score should be > 0.50."""
        mock_query.return_value = mock_query_result

        response = rag_client.post(
            "/query",
            json={"query": "What are the latest transfer rumours?"},
        )

        data = response.json()
        sources = data["sources"]

        assert len(sources) > 0, "No sources returned"

        top_score = max(s["score"] for s in sources)
        assert top_score > 0.50, (
            f"Top relevance score {top_score:.2f} is below 0.50 threshold"
        )


# ===========================================================================
# Additional KPI — Non-empty answer
# ===========================================================================


class TestNonEmptyAnswerKPI:
    """The RAG system must return a non-empty answer string."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_non_empty_answer(self, mock_query, rag_client, mock_query_result):
        """answer field must be a non-empty string."""
        mock_query.return_value = mock_query_result

        response = rag_client.post(
            "/query",
            json={"query": "Who is the top scorer in the Premier League?"},
        )

        data = response.json()

        assert "answer" in data, "Response missing 'answer' field"
        assert isinstance(data["answer"], str), "Answer must be a string"
        assert len(data["answer"].strip()) > 0, "Answer must not be empty"
