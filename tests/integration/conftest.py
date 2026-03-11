"""Shared fixtures for integration tests.

Provides a TestClient for the RAG API FastAPI app and mock query results
with realistic data for KPI and pipeline tests.
"""

import sys
import os
import importlib.util

# ---------------------------------------------------------------------------
# Path setup — allow direct imports of rag-api and ingestion-worker modules
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "rag-api", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ingestion-worker", "src"))

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_rag_app():
    """Import rag-api/src/main.py by file path to avoid name collision."""
    main_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "rag-api", "src", "main.py"
    )
    spec = importlib.util.spec_from_file_location("rag_api_main", main_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def rag_client():
    """Create a FastAPI TestClient for the RAG API app."""
    app = _load_rag_app()
    return TestClient(app)


@pytest.fixture()
def mock_query_result():
    """Return a realistic mock query result dict matching query_engine.query() output.

    Contains an answer, multiple sources with scores, and latency metrics
    that satisfy all KPI thresholds.
    """
    return {
        "answer": (
            "Manchester City defeated Arsenal 3-1 in the Premier League match "
            "at the Etihad Stadium. Erling Haaland scored twice and Kevin De Bruyne "
            "added a third goal. Bukayo Saka scored Arsenal's only consolation goal "
            "in the second half."
        ),
        "sources": [
            {
                "chunk_text": (
                    "Manchester City defeated Arsenal 3-1 at the Etihad Stadium "
                    "in a thrilling Premier League encounter. Erling Haaland opened "
                    "the scoring in the first half with a powerful header."
                ),
                "source": "BBC Sport",
                "title": "Man City 3-1 Arsenal: Haaland stars in dominant display",
                "url": "https://example.com/match-report-1",
                "score": 0.92,
                "published_at": "2025-01-15T14:30:00+00:00",
            },
            {
                "chunk_text": (
                    "Kevin De Bruyne scored a stunning long-range goal to double "
                    "City's lead. Bukayo Saka pulled one back for Arsenal but "
                    "Haaland sealed the victory with his second goal late on."
                ),
                "source": "Sky Sports",
                "title": "Premier League: City cruise past Gunners",
                "url": "https://example.com/match-report-2",
                "score": 0.87,
                "published_at": "2025-01-15T15:00:00+00:00",
            },
            {
                "chunk_text": (
                    "The Premier League title race heats up as Manchester City "
                    "move three points clear at the top of the table following "
                    "their convincing victory over Arsenal at the Etihad Stadium."
                ),
                "source": "The Guardian",
                "title": "City open three-point gap after Arsenal win",
                "url": "https://example.com/analysis-1",
                "score": 0.78,
                "published_at": "2025-01-15T16:00:00+00:00",
            },
        ],
        "metrics": {
            "search_latency_ms": 45.2,
            "llm_latency_ms": 3200.5,
            "total_latency_ms": 3300.8,
            "context_utilization": 0.65,
        },
    }
