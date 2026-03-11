"""Unit tests for main.py — ensure_collection and run_scheduler."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from unittest.mock import patch, MagicMock, call
from qdrant_client.models import Distance, VectorParams, HnswConfigDiff, PayloadSchemaType

from main import ensure_collection


class TestEnsureCollectionCreation:
    """Tests for ensure_collection when the collection does NOT exist."""

    @patch("main.get_config")
    @patch("main.get_qdrant_client")
    def test_creates_collection_when_not_exists(self, mock_get_client, mock_get_config):
        """ensure_collection calls create_collection when collection_exists returns False."""
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        mock_get_client.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.collection_name = "sports_news"
        mock_get_config.return_value = mock_cfg

        ensure_collection()

        mock_client.collection_exists.assert_called_once_with("sports_news")
        mock_client.create_collection.assert_called_once()

    @patch("main.get_config")
    @patch("main.get_qdrant_client")
    def test_vector_params_size_384_cosine(self, mock_get_client, mock_get_config):
        """Collection is created with vector size=384 and distance=Cosine."""
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        mock_get_client.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.collection_name = "sports_news"
        mock_get_config.return_value = mock_cfg

        ensure_collection()

        create_call = mock_client.create_collection.call_args
        vectors_config = create_call.kwargs.get(
            "vectors_config", create_call[1].get("vectors_config")
        )
        assert isinstance(vectors_config, VectorParams)
        assert vectors_config.size == 384
        assert vectors_config.distance == Distance.COSINE

    @patch("main.get_config")
    @patch("main.get_qdrant_client")
    def test_hnsw_params_m16_ef100(self, mock_get_client, mock_get_config):
        """Collection is created with HNSW m=16 and ef_construct=100."""
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        mock_get_client.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.collection_name = "sports_news"
        mock_get_config.return_value = mock_cfg

        ensure_collection()

        create_call = mock_client.create_collection.call_args
        hnsw_config = create_call.kwargs.get(
            "hnsw_config", create_call[1].get("hnsw_config")
        )
        assert isinstance(hnsw_config, HnswConfigDiff)
        assert hnsw_config.m == 16
        assert hnsw_config.ef_construct == 100

    @patch("main.get_config")
    @patch("main.get_qdrant_client")
    def test_creates_payload_indexes(self, mock_get_client, mock_get_config):
        """ensure_collection creates keyword indexes on all_entities and teams."""
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        mock_get_client.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.collection_name = "sports_news"
        mock_get_config.return_value = mock_cfg

        ensure_collection()

        index_calls = mock_client.create_payload_index.call_args_list
        assert len(index_calls) == 2

        # Extract field_name and field_schema from each call
        indexed_fields = {}
        for c in index_calls:
            field_name = c.kwargs.get("field_name", c[1].get("field_name") if len(c) > 1 else c[0][1])
            field_schema = c.kwargs.get("field_schema", c[1].get("field_schema") if len(c) > 1 else c[0][2])
            indexed_fields[field_name] = field_schema

        assert "all_entities" in indexed_fields
        assert "teams" in indexed_fields
        assert indexed_fields["all_entities"] == PayloadSchemaType.KEYWORD
        assert indexed_fields["teams"] == PayloadSchemaType.KEYWORD


class TestEnsureCollectionExists:
    """Tests for ensure_collection when the collection already exists."""

    @patch("main.get_config")
    @patch("main.get_qdrant_client")
    def test_skips_creation_when_exists(self, mock_get_client, mock_get_config):
        """ensure_collection does NOT call create_collection when collection already exists."""
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_get_client.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.collection_name = "sports_news"
        mock_get_config.return_value = mock_cfg

        ensure_collection()

        mock_client.collection_exists.assert_called_once_with("sports_news")
        mock_client.create_collection.assert_not_called()

    @patch("main.get_config")
    @patch("main.get_qdrant_client")
    def test_still_creates_indexes_when_exists(self, mock_get_client, mock_get_config):
        """ensure_collection creates payload indexes even when collection already exists."""
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_get_client.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.collection_name = "sports_news"
        mock_get_config.return_value = mock_cfg

        ensure_collection()

        assert mock_client.create_payload_index.call_count == 2


class TestRunScheduler:
    """Tests for the run_scheduler function."""

    @patch("main.time")
    @patch("main.run_pipeline")
    @patch("main.ensure_collection")
    def test_calls_ensure_collection_once(self, mock_ensure, mock_pipeline, mock_time):
        """run_scheduler calls ensure_collection once at start."""
        from main import run_scheduler

        # Make the loop run once then raise to break out
        mock_time.sleep.side_effect = KeyboardInterrupt

        try:
            run_scheduler()
        except KeyboardInterrupt:
            pass

        mock_ensure.assert_called_once()

    @patch("main.time")
    @patch("main.run_pipeline")
    @patch("main.ensure_collection")
    def test_runs_pipeline_immediately(self, mock_ensure, mock_pipeline, mock_time):
        """run_scheduler calls run_pipeline before first sleep."""
        from main import run_scheduler

        mock_time.sleep.side_effect = KeyboardInterrupt

        try:
            run_scheduler()
        except KeyboardInterrupt:
            pass

        mock_pipeline.assert_called_once()

    @patch("main.time")
    @patch("main.run_pipeline")
    @patch("main.ensure_collection")
    def test_sleeps_900_seconds(self, mock_ensure, mock_pipeline, mock_time):
        """run_scheduler sleeps for 900 seconds (15 minutes) between runs."""
        from main import run_scheduler

        mock_time.sleep.side_effect = KeyboardInterrupt

        try:
            run_scheduler()
        except KeyboardInterrupt:
            pass

        mock_time.sleep.assert_called_once_with(900)

    @patch("main.time")
    @patch("main.run_pipeline")
    @patch("main.ensure_collection")
    def test_loop_runs_pipeline_multiple_times(self, mock_ensure, mock_pipeline, mock_time):
        """run_scheduler runs pipeline on each iteration of the loop."""
        from main import run_scheduler

        # Allow 3 iterations, then break
        call_count = 0

        def sleep_side_effect(seconds):
            nonlocal call_count
            call_count += 1
            if call_count >= 3:
                raise KeyboardInterrupt
            return None

        mock_time.sleep.side_effect = sleep_side_effect

        try:
            run_scheduler()
        except KeyboardInterrupt:
            pass

        assert mock_pipeline.call_count == 3
        mock_ensure.assert_called_once()
