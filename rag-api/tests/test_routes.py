"""Tests for API routes — POST /query, GET /health, GET /status, POST /ingest, GET /documents."""

import sys
import os
import importlib.util

_rag_api_src = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, _rag_api_src)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers — build a TestClient from the FastAPI app that includes the router
# ---------------------------------------------------------------------------

def _load_rag_api_main():
    """Import rag-api/src/main.py by explicit path to avoid name collision."""
    main_path = os.path.join(_rag_api_src, "main.py")
    spec = importlib.util.spec_from_file_location("rag_api_main", main_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_client():
    """Create a TestClient wrapping the FastAPI app from rag-api/src/main.py."""
    mod = _load_rag_api_main()
    return TestClient(mod.app)


# ===========================================================================
# GET /health
# ===========================================================================

class TestHealthEndpoint:
    """GET /health returns basic liveness check."""

    def test_health_returns_200(self):
        client = _make_client()
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_healthy_status(self):
        client = _make_client()
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"


# ===========================================================================
# POST /query
# ===========================================================================

class TestQueryEndpoint:
    """POST /query delegates to query_engine.query and returns its result."""

    @patch("routes.query", new_callable=AsyncMock)
    def test_query_returns_answer_and_sources(self, mock_query):
        """Valid request returns the dict produced by query_engine.query."""
        mock_query.return_value = {
            "answer": "Manchester City won 3-1.",
            "sources": [
                {"title": "Match Report", "url": "https://example.com/1", "score": 0.92}
            ],
            "metrics": {"retrieval_ms": 45, "llm_ms": 1200, "total_ms": 1250},
        }

        client = _make_client()
        response = client.post("/query", json={"query": "Who won the match?"})

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert data["answer"] == "Manchester City won 3-1."
        assert "sources" in data
        assert len(data["sources"]) == 1
        assert "metrics" in data

    @patch("routes.query", new_callable=AsyncMock)
    def test_query_passes_top_k_and_team_filter(self, mock_query):
        """top_k and team_filter from the request body are forwarded to query()."""
        mock_query.return_value = {"answer": "ok", "sources": [], "metrics": {}}

        client = _make_client()
        client.post(
            "/query",
            json={"query": "Latest results", "top_k": 3, "team_filter": "Arsenal"},
        )

        mock_query.assert_called_once_with(
            query_text="Latest results", top_k=3, team_filter="Arsenal"
        )

    @patch("routes.query", new_callable=AsyncMock)
    def test_query_default_top_k_is_5(self, mock_query):
        """When top_k is not provided, it defaults to 5."""
        mock_query.return_value = {"answer": "ok", "sources": [], "metrics": {}}

        client = _make_client()
        client.post("/query", json={"query": "test"})

        mock_query.assert_called_once_with(
            query_text="test", top_k=5, team_filter=None
        )

    def test_query_missing_body_returns_422(self):
        """Missing JSON body triggers a 422 Unprocessable Entity."""
        client = _make_client()
        response = client.post("/query")
        assert response.status_code == 422

    def test_query_missing_query_field_returns_422(self):
        """Body without required 'query' field triggers 422."""
        client = _make_client()
        response = client.post("/query", json={"top_k": 3})
        assert response.status_code == 422


# ===========================================================================
# GET /status
# ===========================================================================

class TestStatusEndpoint:
    """GET /status returns pipeline run status."""

    def test_status_returns_200(self):
        client = _make_client()
        response = client.get("/status")
        assert response.status_code == 200

    def test_status_returns_dict_with_status_key(self):
        """Response should contain at least a 'status' key."""
        client = _make_client()
        response = client.get("/status")
        data = response.json()
        assert "status" in data


# ===========================================================================
# POST /ingest
# ===========================================================================

class TestIngestEndpoint:
    """POST /ingest triggers manual ingestion."""

    def test_ingest_returns_200(self):
        client = _make_client()
        response = client.post("/ingest")
        assert response.status_code == 200

    def test_ingest_returns_message(self):
        """Response should contain a 'message' field confirming ingestion was triggered."""
        client = _make_client()
        response = client.post("/ingest")
        data = response.json()
        assert "message" in data
        assert "ingestion" in data["message"].lower() or "triggered" in data["message"].lower()


# ===========================================================================
# GET /documents
# ===========================================================================

class TestDocumentsEndpoint:
    """GET /documents returns documents from Qdrant."""

    @patch("routes.get_qdrant_client")
    def test_documents_returns_200(self, mock_get_client):
        """Even with an empty collection, endpoint returns 200."""
        mock_client = MagicMock()
        mock_client.scroll.return_value = ([], None)
        mock_get_client.return_value = mock_client

        client = _make_client()
        response = client.get("/documents")
        assert response.status_code == 200

    @patch("routes.get_qdrant_client")
    def test_documents_returns_list(self, mock_get_client):
        """Response body should be a JSON list of document payloads."""
        mock_point = MagicMock()
        mock_point.payload = {
            "chunk_text": "Arsenal beat Chelsea 2-0.",
            "teams": ["Arsenal", "Chelsea"],
            "title": "Match Report",
        }

        mock_client = MagicMock()
        mock_client.scroll.return_value = ([mock_point], None)
        mock_get_client.return_value = mock_client

        client = _make_client()
        response = client.get("/documents")
        data = response.json()

        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["chunk_text"] == "Arsenal beat Chelsea 2-0."

    @patch("routes.get_qdrant_client")
    def test_documents_scrolls_qdrant_collection(self, mock_get_client):
        """Verify scroll is called with the correct collection name and limit."""
        mock_client = MagicMock()
        mock_client.scroll.return_value = ([], None)
        mock_get_client.return_value = mock_client

        client = _make_client()
        client.get("/documents")

        mock_client.scroll.assert_called_once()
        call_kwargs = mock_client.scroll.call_args
        # Should scroll with limit=100
        assert call_kwargs.kwargs.get("limit") == 100 or (
            len(call_kwargs.args) > 1 and call_kwargs.args[1] == 100
        )
