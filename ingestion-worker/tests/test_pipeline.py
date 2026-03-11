"""Unit tests for pipeline.py — the ingestion pipeline orchestrator.

Tests cover:
- Full pipeline with mocked dependencies returns correct status dict
- Articles with no content are skipped
- Status dict tracks fixture count, chunk count, upsert count, deletion count
- Error in one stage doesn't crash pipeline (adds to errors list)
- get_last_status returns last run's status
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

import pytest

from shared.models import ArticleMeta, ExtractedEntities, ChunkPayload, FixtureMeta, MatchEvent
from pipeline import run_pipeline, get_last_status


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fixture(
    fixture_id=123456,
    home_team="Manchester United",
    away_team="Liverpool",
    home_score=2,
    away_score=1,
):
    """Create a minimal FixtureMeta for testing."""
    return FixtureMeta(
        fixture_id=fixture_id,
        home_team=home_team,
        away_team=away_team,
        home_score=home_score,
        away_score=away_score,
        date=datetime(2025, 6, 1, 15, 0, 0, tzinfo=timezone.utc),
        league_name="Premier League",
        events=[],
    )


def _make_article(title="Test Article", url="https://example.com/1",
                  content="Some content about football.", has_content=True):
    """Create a minimal ArticleMeta for testing."""
    return ArticleMeta(
        title=title,
        url=url,
        published_at=datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        source="api-football",
        description="A test article",
        content=content if has_content else None,
    )


def _make_entities(teams=None, players=None, competitions=None):
    """Create ExtractedEntities for testing."""
    return ExtractedEntities(
        teams=teams or [],
        players=players or [],
        competitions=competitions or [],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRunPipelineFullFlow:
    """Full pipeline with mocked dependencies returns correct status dict."""

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_full_pipeline_returns_correct_status(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """A normal run with 2 fixtures, each producing 2 chunks, returns accurate counts."""
        # Setup
        fixtures = [
            _make_fixture(fixture_id=1),
            _make_fixture(fixture_id=2),
        ]
        mock_fetch.return_value = fixtures
        mock_summarize.return_value = "Match summary"
        mock_to_article.side_effect = [
            _make_article(title="Match 1", url="api-football://fixture/1", content="Match 1 summary."),
            _make_article(title="Match 2", url="api-football://fixture/2", content="Match 2 summary."),
        ]
        mock_chunk.side_effect = [["chunk1a", "chunk1b"], ["chunk2a", "chunk2b"]]
        mock_extract.return_value = _make_entities(teams=["Arsenal"])
        mock_embed.return_value = [[0.1] * 384] * 4
        mock_upsert.return_value = 4
        mock_retention.return_value = 2

        # Act
        status = run_pipeline()

        # Assert
        assert status["fixtures_fetched"] == 2
        assert status["chunks_created"] == 4
        assert status["chunks_upserted"] == 4
        assert status["chunks_deleted"] == 2
        assert status["errors"] == []

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_pipeline_calls_dependencies_in_order(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """Verify all pipeline stages are called with correct arguments."""
        fixtures = [_make_fixture()]
        mock_fetch.return_value = fixtures
        mock_summarize.return_value = "Match summary"
        mock_to_article.return_value = _make_article(content="Test content.")
        mock_chunk.return_value = ["chunk1"]
        mock_extract.return_value = _make_entities(teams=["Liverpool"])
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.return_value = 1
        mock_retention.return_value = 0

        run_pipeline()

        mock_fetch.assert_called_once()
        mock_summarize.assert_called_once_with(fixtures[0])
        mock_to_article.assert_called_once()
        mock_chunk.assert_called_once_with("Test content.")
        mock_extract.assert_called_once_with("chunk1")
        mock_embed.assert_called_once()
        # embed_chunks should receive the list of chunk texts
        assert mock_embed.call_args[0][0] == ["chunk1"]
        mock_upsert.assert_called_once()
        mock_retention.assert_called_once()


class TestArticlesWithNoContent:
    """Articles with no content (None or empty) are skipped."""

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_articles_without_content_are_skipped(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """Articles with content=None should be skipped entirely."""
        fixtures = [_make_fixture(fixture_id=1), _make_fixture(fixture_id=2)]
        mock_fetch.return_value = fixtures
        mock_summarize.return_value = "Match summary"
        mock_to_article.side_effect = [
            _make_article(title="No content", url="api-football://fixture/1", has_content=False),
            _make_article(title="Has content", url="api-football://fixture/2", content="Real content."),
        ]
        mock_chunk.return_value = ["chunk1"]
        mock_extract.return_value = _make_entities()
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.return_value = 1
        mock_retention.return_value = 0

        status = run_pipeline()

        assert status["fixtures_fetched"] == 2
        assert status["chunks_created"] == 1
        # chunk_text only called once (for the article with content)
        mock_chunk.assert_called_once_with("Real content.")

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_all_articles_without_content_yields_zero_chunks(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """If all articles have no content, zero chunks are created and upsert is not called."""
        fixtures = [_make_fixture(fixture_id=1), _make_fixture(fixture_id=2)]
        mock_fetch.return_value = fixtures
        mock_summarize.return_value = "Match summary"
        mock_to_article.side_effect = [
            _make_article(title="None content", url="api-football://fixture/1", has_content=False),
            _make_article(title="None content 2", url="api-football://fixture/2", has_content=False),
        ]

        status = run_pipeline()

        assert status["fixtures_fetched"] == 2
        assert status["chunks_created"] == 0
        assert status["chunks_upserted"] == 0
        assert status["chunks_deleted"] == 0
        mock_chunk.assert_not_called()
        mock_embed.assert_not_called()
        mock_upsert.assert_not_called()


class TestStatusDictTracking:
    """Status dict accurately tracks fixture count, chunk count, upsert count, deletion count."""

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_zero_fixtures_fetched(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """When no fixtures are fetched, all counts are zero."""
        mock_fetch.return_value = []

        status = run_pipeline()

        assert status["fixtures_fetched"] == 0
        assert status["chunks_created"] == 0
        assert status["chunks_upserted"] == 0
        assert status["chunks_deleted"] == 0
        assert status["errors"] == []

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_status_dict_has_all_required_keys(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """Status dict must contain all required keys."""
        mock_fetch.return_value = []

        status = run_pipeline()

        required_keys = {"fixtures_fetched", "chunks_created", "chunks_upserted",
                         "chunks_deleted", "errors"}
        assert required_keys == set(status.keys())

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_chunk_payloads_carry_article_metadata(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """ChunkPayloads passed to upsert_chunks should carry the article metadata."""
        fixtures = [_make_fixture()]
        mock_fetch.return_value = fixtures
        mock_summarize.return_value = "Match summary"
        article = _make_article(title="Transfer News", url="api-football://fixture/123",
                                content="Big transfer news.")
        mock_to_article.return_value = article
        mock_chunk.return_value = ["chunk about transfer"]
        mock_extract.return_value = _make_entities(teams=["Chelsea"])
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.return_value = 1
        mock_retention.return_value = 0

        run_pipeline()

        # Inspect the ChunkPayloads passed to upsert_chunks
        payloads = mock_upsert.call_args[0][0]
        assert len(payloads) == 1
        payload = payloads[0]
        assert payload.title == "Transfer News"
        assert payload.url == "api-football://fixture/123"
        assert payload.source == "api-football"
        assert payload.chunk_text == "chunk about transfer"
        assert payload.chunk_index == 0
        assert payload.teams == ["Chelsea"]


class TestErrorHandling:
    """Error in one stage doesn't crash pipeline; adds to errors list."""

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_fetch_error_returns_status_with_error(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """If fetch_completed_matches raises, pipeline catches it and reports error."""
        mock_fetch.side_effect = Exception("Network error")

        status = run_pipeline()

        assert status["fixtures_fetched"] == 0
        assert len(status["errors"]) >= 1
        assert "Network error" in status["errors"][0]

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_embed_error_reports_but_continues(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """If embed_chunks raises, error is logged but pipeline doesn't crash."""
        mock_fetch.return_value = [_make_fixture()]
        mock_summarize.return_value = "Match summary"
        mock_to_article.return_value = _make_article(content="Some content.")
        mock_chunk.return_value = ["chunk1"]
        mock_extract.return_value = _make_entities()
        mock_embed.side_effect = Exception("Embedding model unavailable")

        status = run_pipeline()

        assert status["fixtures_fetched"] == 1
        assert status["chunks_created"] == 1
        assert status["chunks_upserted"] == 0
        assert len(status["errors"]) >= 1
        assert "Embedding model unavailable" in status["errors"][0]

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_upsert_error_reports_but_continues(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """If upsert_chunks raises, error is logged and pipeline continues to retention."""
        mock_fetch.return_value = [_make_fixture()]
        mock_summarize.return_value = "Match summary"
        mock_to_article.return_value = _make_article(content="Some content.")
        mock_chunk.return_value = ["chunk1"]
        mock_extract.return_value = _make_entities()
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.side_effect = Exception("Qdrant connection refused")
        mock_retention.return_value = 0

        status = run_pipeline()

        assert status["chunks_upserted"] == 0
        assert len(status["errors"]) >= 1
        assert "Qdrant connection refused" in status["errors"][0]

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_retention_error_reports_but_returns_status(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """If enforce_retention raises, error is logged and status still returned."""
        mock_fetch.return_value = [_make_fixture()]
        mock_summarize.return_value = "Match summary"
        mock_to_article.return_value = _make_article(content="Some content.")
        mock_chunk.return_value = ["chunk1"]
        mock_extract.return_value = _make_entities()
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.return_value = 1
        mock_retention.side_effect = Exception("Retention failure")

        status = run_pipeline()

        assert status["chunks_upserted"] == 1
        assert status["chunks_deleted"] == 0
        assert len(status["errors"]) >= 1
        assert "Retention failure" in status["errors"][0]


class TestGetLastStatus:
    """get_last_status returns the last pipeline run's status."""

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_get_last_status_returns_last_run(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """After a pipeline run, get_last_status returns the same status dict."""
        mock_fetch.return_value = [_make_fixture()]
        mock_summarize.return_value = "Match summary"
        mock_to_article.return_value = _make_article(content="Content.")
        mock_chunk.return_value = ["chunk"]
        mock_extract.return_value = _make_entities()
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.return_value = 1
        mock_retention.return_value = 0

        status = run_pipeline()
        last_status = get_last_status()

        assert last_status == status

    @patch("pipeline.enforce_retention_for_chunks")
    @patch("pipeline.upsert_chunks")
    @patch("pipeline.embed_chunks")
    @patch("pipeline.extract_entities")
    @patch("pipeline.chunk_text")
    @patch("pipeline.fixture_to_article_meta")
    @patch("pipeline.summarize_match")
    @patch("pipeline.fetch_completed_matches")
    def test_get_last_status_updates_on_subsequent_runs(
        self, mock_fetch, mock_summarize, mock_to_article, mock_chunk, mock_extract, mock_embed,
        mock_upsert, mock_retention
    ):
        """get_last_status reflects the most recent run, not a previous one."""
        # First run: 0 fixtures
        mock_fetch.return_value = []
        run_pipeline()

        # Second run: 1 fixture
        mock_fetch.return_value = [_make_fixture()]
        mock_summarize.return_value = "Match summary"
        mock_to_article.return_value = _make_article(content="Content.")
        mock_chunk.return_value = ["chunk"]
        mock_extract.return_value = _make_entities()
        mock_embed.return_value = [[0.1] * 384]
        mock_upsert.return_value = 1
        mock_retention.return_value = 0

        run_pipeline()
        last = get_last_status()

        assert last["fixtures_fetched"] == 1
        assert last["chunks_created"] == 1
