"""Integration tests — health check and end-to-end pipeline.

Feature 6.1: Health check integration (GET /health returns 200, status "healthy")
Feature 6.2: End-to-end pipeline (ingest sample articles -> query -> relevant answer with sources)

All dependencies are mocked (no real Qdrant/Ollama needed).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "rag-api", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ingestion-worker", "src"))

from datetime import datetime, timezone
from unittest.mock import patch, MagicMock, AsyncMock

import pytest

from shared.models import ArticleMeta, ExtractedEntities, FixtureMeta, MatchEvent


# ===========================================================================
# Feature 6.1 — Health check integration
# ===========================================================================


class TestHealthCheckIntegration:
    """GET /health verifies the RAG API service is alive."""

    def test_health_returns_200(self, rag_client):
        """GET /health must return HTTP 200."""
        response = rag_client.get("/health")
        assert response.status_code == 200

    def test_health_returns_healthy_status(self, rag_client):
        """GET /health response body must contain {"status": "healthy"}."""
        response = rag_client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"


# ===========================================================================
# Feature 6.2 — End-to-end pipeline (mock-based)
# ===========================================================================


class TestPipelineProducesChunks:
    """Verify that run_pipeline() creates chunks from fetched fixtures.

    All external dependencies (API-Football, spaCy, embeddings, Qdrant) are mocked.
    """

    @patch("pipeline.enforce_retention_for_chunks", return_value=0)
    @patch("pipeline.upsert_chunks", return_value=2)
    @patch("pipeline.embed_chunks", return_value=[[0.1] * 384, [0.2] * 384])
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_is_indexed_as_completed", return_value=False)
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_pipeline_produces_chunks(
        self,
        mock_fetch_fixtures,
        mock_summarize,
        mock_to_article,
        mock_indexed,
        mock_chunk,
        mock_extract,
        mock_embed,
        mock_upsert,
        mock_retention,
    ):
        """run_pipeline() should produce chunks from fetched fixtures."""
        # Arrange: one fixture
        fixture = FixtureMeta(
            fixture_id=12345,
            home_team="Manchester City",
            away_team="Arsenal",
            home_score=3,
            away_score=1,
            date=datetime(2025, 1, 15, 14, 0, 0, tzinfo=timezone.utc),
            league_name="Premier League",
            events=[
                MatchEvent(minute=15, team_name="Manchester City", player_name="Erling Haaland", event_type="Goal", detail="Normal Goal"),
                MatchEvent(minute=32, team_name="Manchester City", player_name="Erling Haaland", event_type="Goal", detail="Normal Goal"),
                MatchEvent(minute=67, team_name="Manchester City", player_name="Kevin De Bruyne", event_type="Goal", detail="Normal Goal"),
                MatchEvent(minute=78, team_name="Arsenal", player_name="Bukayo Saka", event_type="Goal", detail="Normal Goal"),
            ],
        )
        mock_fetch_fixtures.return_value = [fixture]

        # Summary generation
        mock_summarize.return_value = (
            "Manchester City defeated Arsenal 3-1 at the Etihad. "
            "Erling Haaland scored twice in a dominant first half. "
            "Kevin De Bruyne added a stunning third from long range."
        )

        # Fixture to article conversion
        mock_to_article.return_value = ArticleMeta(
            title="Manchester City 3-1 Arsenal",
            url="https://api-football.com/fixture/12345",
            published_at=datetime(2025, 1, 15, 14, 0, 0, tzinfo=timezone.utc),
            source="API-Football",
            content=(
                "Manchester City defeated Arsenal 3-1 at the Etihad. "
                "Erling Haaland scored twice in a dominant first half. "
                "Kevin De Bruyne added a stunning third from long range."
            ),
        )

        # Chunker returns 2 chunks
        mock_chunk.return_value = [
            "Manchester City defeated Arsenal 3-1 at the Etihad. Erling Haaland scored twice.",
            "Kevin De Bruyne added a stunning third from long range.",
        ]

        # Entity extractor returns entities for each chunk
        mock_extract.side_effect = [
            ExtractedEntities(
                teams=["Manchester City", "Arsenal"],
                players=["Erling Haaland"],
                competitions=["Premier League"],
            ),
            ExtractedEntities(
                teams=["Manchester City"],
                players=["Kevin De Bruyne"],
                competitions=[],
            ),
        ]

        # Act
        from pipeline import run_pipeline

        status = run_pipeline()

        # Assert
        assert status["fixtures_fetched"] == 1
        assert status["chunks_created"] == 2
        assert status["chunks_upserted"] == 2
        assert len(status["errors"]) == 0

        # Verify the full pipeline was called correctly
        mock_fetch_fixtures.assert_called_once()
        mock_summarize.assert_called_once_with(fixture)
        mock_to_article.assert_called_once()
        mock_chunk.assert_called_once()
        assert mock_extract.call_count == 2
        mock_embed.assert_called_once()
        mock_upsert.assert_called_once()
        mock_retention.assert_called_once()


class TestQueryReturnsAnswerWithSources:
    """Verify that POST /query returns an answer with sources (mocked query engine)."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_query_returns_answer_with_sources(self, mock_query, rag_client, mock_query_result):
        """POST /query should return answer, sources, and metrics."""
        mock_query.return_value = mock_query_result

        response = rag_client.post(
            "/query",
            json={"query": "What happened in the Manchester City vs Arsenal match?"},
        )

        assert response.status_code == 200
        data = response.json()

        # Answer must be present and non-empty
        assert "answer" in data
        assert len(data["answer"]) > 0

        # Sources must be present with at least one entry
        assert "sources" in data
        assert len(data["sources"]) >= 1

        # Each source must have expected fields
        for source in data["sources"]:
            assert "chunk_text" in source
            assert "url" in source
            assert "score" in source

        # Metrics must be present
        assert "metrics" in data
