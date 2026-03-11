"""Unit tests for the indexer module (TDD — written before implementation)."""

import sys
import os
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from shared.models import ChunkPayload


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk(
    url: str = "https://example.com/article1",
    chunk_index: int = 0,
    chunk_text: str = "Some football news text.",
    published_at: datetime | None = None,
    teams: list[str] | None = None,
    players: list[str] | None = None,
    competitions: list[str] | None = None,
) -> ChunkPayload:
    return ChunkPayload(
        chunk_text=chunk_text,
        url=url,
        chunk_index=chunk_index,
        published_at=published_at or datetime(2025, 6, 1, 12, 0, 0),
        source="TestSource",
        title="Test Title",
        teams=teams or [],
        players=players or [],
        competitions=competitions or [],
    )


def _make_embedding(dim: int = 384) -> list[float]:
    return [0.1] * dim


# ---------------------------------------------------------------------------
# upsert_chunks tests
# ---------------------------------------------------------------------------

class TestUpsertChunks:
    """Tests for upsert_chunks()."""

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_upsert_creates_correct_point_structs(self, mock_get_client, mock_get_config):
        """Upserted PointStruct objects must carry the right id, vector, and payload."""
        from indexer import upsert_chunks

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        chunk = _make_chunk(
            teams=["Arsenal"],
            players=["Saka"],
            competitions=["Premier League"],
        )
        embedding = _make_embedding()

        upsert_chunks([chunk], [embedding])

        mock_client.upsert.assert_called_once()
        call_kwargs = mock_client.upsert.call_args
        points = call_kwargs.kwargs["points"]

        assert len(points) == 1
        point = points[0]

        # ID must be the MD5 hex string from ChunkPayload.point_id
        assert point.id == chunk.point_id

        # Vector must match
        assert point.vector == embedding

        # Payload fields
        payload = point.payload
        assert payload["chunk_text"] == chunk.chunk_text
        assert payload["url"] == chunk.url
        assert payload["chunk_index"] == chunk.chunk_index
        assert payload["published_at"] == chunk.published_at.isoformat()
        assert payload["source"] == chunk.source
        assert payload["title"] == chunk.title
        assert payload["teams"] == ["Arsenal"]
        assert payload["players"] == ["Saka"]
        assert payload["competitions"] == ["Premier League"]
        assert sorted(payload["all_entities"]) == sorted(["Arsenal", "Saka", "Premier League"])

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_upsert_returns_correct_count(self, mock_get_client, mock_get_config):
        """upsert_chunks must return the number of upserted points."""
        from indexer import upsert_chunks

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        chunks = [_make_chunk(chunk_index=i) for i in range(5)]
        embeddings = [_make_embedding() for _ in range(5)]

        result = upsert_chunks(chunks, embeddings)

        assert result == 5

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_upsert_empty_input(self, mock_get_client, mock_get_config):
        """upsert_chunks with empty lists must return 0 and not call client.upsert."""
        from indexer import upsert_chunks

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        result = upsert_chunks([], [])

        assert result == 0
        mock_client.upsert.assert_not_called()

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_upsert_uses_configured_collection(self, mock_get_client, mock_get_config):
        """upsert_chunks must use the collection name from config."""
        from indexer import upsert_chunks

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "my_custom_collection"
        mock_get_config.return_value = cfg

        chunks = [_make_chunk()]
        embeddings = [_make_embedding()]

        upsert_chunks(chunks, embeddings)

        call_kwargs = mock_client.upsert.call_args
        collection = call_kwargs.kwargs["collection_name"]
        assert collection == "my_custom_collection"


# ---------------------------------------------------------------------------
# enforce_retention tests
# ---------------------------------------------------------------------------

class TestEnforceRetention:
    """Tests for enforce_retention()."""

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_deletes_oldest_beyond_max(self, mock_get_client, mock_get_config):
        """Points beyond max_per_entity (sorted newest-first) must be deleted."""
        from indexer import enforce_retention

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        # Simulate 5 points; retention limit = 3 => should delete the 2 oldest
        points = []
        for i in range(5):
            p = MagicMock()
            p.id = f"id_{i}"
            p.payload = {"published_at": f"2025-06-0{i + 1}T00:00:00"}
            points.append(p)

        # scroll returns (points, None) — no next page
        mock_client.scroll.return_value = (points, None)

        deleted = enforce_retention("Arsenal", max_per_entity=3)

        # The 2 oldest (June 1 and June 2) should be deleted
        assert deleted == 2
        mock_client.delete.assert_called_once()
        delete_call = mock_client.delete.call_args
        deleted_ids = delete_call.kwargs.get("points_selector") or delete_call[1].get("points_selector")
        assert set(deleted_ids) == {"id_0", "id_1"}

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_returns_zero_when_under_limit(self, mock_get_client, mock_get_config):
        """If the entity has fewer points than the limit, nothing is deleted."""
        from indexer import enforce_retention

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        # Only 3 points, limit is 25
        points = []
        for i in range(3):
            p = MagicMock()
            p.id = f"id_{i}"
            p.payload = {"published_at": f"2025-06-0{i + 1}T00:00:00"}
            points.append(p)

        mock_client.scroll.return_value = (points, None)

        deleted = enforce_retention("Arsenal", max_per_entity=25)

        assert deleted == 0
        mock_client.delete.assert_not_called()

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_scrolls_with_correct_filter(self, mock_get_client, mock_get_config):
        """enforce_retention must scroll using a filter on the all_entities field."""
        from indexer import enforce_retention

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        mock_client.scroll.return_value = ([], None)

        enforce_retention("Real Madrid")

        mock_client.scroll.assert_called_once()
        call_kwargs = mock_client.scroll.call_args.kwargs

        assert call_kwargs["collection_name"] == "sports_news"

        # Verify filter checks all_entities for "Real Madrid"
        scroll_filter = call_kwargs["scroll_filter"]
        assert len(scroll_filter.must) == 1
        condition = scroll_filter.must[0]
        assert condition.key == "all_entities"
        assert condition.match.value == "Real Madrid"

    @patch("indexer.get_config")
    @patch("indexer.get_qdrant_client")
    def test_returns_zero_when_no_points(self, mock_get_client, mock_get_config):
        """If no points match the entity, return 0."""
        from indexer import enforce_retention

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        cfg = MagicMock()
        cfg.collection_name = "sports_news"
        mock_get_config.return_value = cfg

        mock_client.scroll.return_value = ([], None)

        deleted = enforce_retention("Nonexistent FC")

        assert deleted == 0
        mock_client.delete.assert_not_called()


# ---------------------------------------------------------------------------
# enforce_retention_for_chunks tests
# ---------------------------------------------------------------------------

class TestEnforceRetentionForChunks:
    """Tests for enforce_retention_for_chunks()."""

    @patch("indexer.enforce_retention")
    def test_processes_all_unique_entities(self, mock_enforce):
        """Must call enforce_retention once per unique entity across all chunks."""
        from indexer import enforce_retention_for_chunks

        mock_enforce.return_value = 0

        chunks = [
            _make_chunk(teams=["Arsenal", "Chelsea"], players=["Saka"]),
            _make_chunk(teams=["Arsenal"], competitions=["Premier League"]),
        ]

        enforce_retention_for_chunks(chunks)

        called_entities = {c.args[0] for c in mock_enforce.call_args_list}
        assert called_entities == {"Arsenal", "Chelsea", "Saka", "Premier League"}

    @patch("indexer.enforce_retention")
    def test_returns_total_deleted_count(self, mock_enforce):
        """Must return the sum of deletions across all entities."""
        from indexer import enforce_retention_for_chunks

        # Each entity returns 2 deletions; 2 unique entities => 4 total
        mock_enforce.return_value = 2

        chunks = [
            _make_chunk(teams=["Arsenal"], players=["Saka"]),
        ]

        total = enforce_retention_for_chunks(chunks)

        assert total == 2 * 2  # 2 entities x 2 deletions each

    @patch("indexer.enforce_retention")
    def test_empty_chunks(self, mock_enforce):
        """With no chunks, no retention calls should be made."""
        from indexer import enforce_retention_for_chunks

        result = enforce_retention_for_chunks([])

        assert result == 0
        mock_enforce.assert_not_called()

    @patch("indexer.enforce_retention")
    def test_passes_max_per_entity(self, mock_enforce):
        """max_per_entity parameter must be forwarded to enforce_retention."""
        from indexer import enforce_retention_for_chunks

        mock_enforce.return_value = 0

        chunks = [_make_chunk(teams=["Arsenal"])]

        enforce_retention_for_chunks(chunks, max_per_entity=10)

        mock_enforce.assert_called_once_with("Arsenal", max_per_entity=10)
