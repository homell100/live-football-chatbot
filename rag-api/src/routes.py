"""API routes — POST /query, GET /health, GET /status, POST /ingest,
GET /documents, POST /watch-fixture.

Provides a FastAPI ``APIRouter`` with six endpoints for the Sports News
RAG system.  The router is mounted by ``main.py``.
"""

import json
import logging
import os
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from query_engine import query, stream_query
from shared.config import get_config
from shared.qdrant_client_factory import get_qdrant_client

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    team_filter: Optional[str] = None


class WatchFixtureRequest(BaseModel):
    fixture_id: int


# ---------------------------------------------------------------------------
# Module-level state for pipeline status
# ---------------------------------------------------------------------------

_pipeline_status: dict = {
    "status": "idle",
    "last_run": None,
    "articles_processed": 0,
}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health")
async def health():
    """Liveness check — always returns healthy."""
    return {"status": "healthy"}


@router.post("/query")
async def query_endpoint(request: QueryRequest):
    """Accept a user query, run the RAG pipeline, and return an answer."""
    result = await query(
        query_text=request.query,
        top_k=request.top_k,
        team_filter=request.team_filter,
    )
    return result


@router.post("/query/stream")
async def query_stream_endpoint(request: QueryRequest):
    """Stream the RAG answer token-by-token as NDJSON.

    Yields three types of newline-delimited JSON lines:
    - ``{"type": "sources", "sources": [...], "search_latency_ms": N}``
    - ``{"type": "token", "text": "..."}``  (one per LLM chunk)
    - ``{"type": "done", "context_utilization": N, "total_latency_ms": N}``
    """
    async def _gen():
        async for line in stream_query(
            query_text=request.query,
            top_k=request.top_k,
            team_filter=request.team_filter,
        ):
            yield line

    return StreamingResponse(_gen(), media_type="application/x-ndjson")


@router.get("/status")
async def status():
    """Return the last pipeline run status."""
    return _pipeline_status


@router.post("/ingest")
async def ingest():
    """Trigger a manual ingestion run (stub)."""
    return {"message": "Ingestion triggered"}


@router.get("/documents")
async def documents():
    """Scroll the first 100 points from Qdrant and return their payloads."""
    config = get_config()
    client = get_qdrant_client()
    points, _next_offset = client.scroll(
        collection_name=config.collection_name,
        limit=100,
    )
    return [point.payload for point in points]


@router.post("/watch-fixture")
async def watch_fixture(request: WatchFixtureRequest):
    """Register a fixture for live per-minute ingestion.

    Writes the fixture ID into the shared watch file read by the ingestion
    worker's LiveMatchMonitor.  The monitor will start polling that fixture
    every 60 seconds, upsetting chunks only when new events appear, and will
    automatically stop when the match ends.

    Intended to be called by the Streamlit UI when a user wants real-time
    updates for a specific ongoing match, or automatically by the query
    engine when retrieved chunks belong to a currently live fixture.
    """
    config = get_config()
    watch_file = config.live_watch_file

    try:
        os.makedirs(os.path.dirname(watch_file), exist_ok=True)

        # Read existing IDs (or start fresh)
        if os.path.exists(watch_file):
            with open(watch_file, "r") as fh:
                data = json.load(fh)
            ids: set = {int(fid) for fid in data.get("fixture_ids", [])}
        else:
            ids = set()

        ids.add(request.fixture_id)

        with open(watch_file, "w") as fh:
            json.dump({"fixture_ids": sorted(ids)}, fh)

        logger.info("Fixture %d added to live watch list", request.fixture_id)
        return {"status": "watching", "fixture_id": request.fixture_id}

    except Exception as exc:
        logger.error("Failed to update watch file: %s", exc)
        raise HTTPException(status_code=500, detail=f"Could not update watch file: {exc}")
