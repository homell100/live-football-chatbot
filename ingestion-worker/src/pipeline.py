"""Pipeline orchestrator — fetch -> dedup -> chunk -> extract -> embed -> upsert -> enforce retention.

Orchestrates the full ingestion pipeline and tracks a module-level status dict
for the /status endpoint.
"""

import json
import logging
import os
from typing import Dict, List

from fixtures_fetcher import fetch_completed_matches, fetch_today_live_fixtures
from match_summarizer import summarize_match, fixture_to_article_meta, summarize_live_match, fixture_to_live_article_meta
from chunker import chunk_text
from entity_extractor import extract_entities
from embedder import embed_chunks
from indexer import upsert_chunks, enforce_retention_for_chunks, fixture_is_indexed_as_completed
from shared.config import get_config
from shared.models import ChunkPayload

logger = logging.getLogger(__name__)


def _register_live_fixtures_in_watch_file(fixture_ids: list) -> None:
    """Merge *fixture_ids* into the shared live-watch file (best-effort)."""
    config = get_config()
    watch_file = config.live_watch_file
    try:
        os.makedirs(os.path.dirname(watch_file), exist_ok=True)
        existing: set = set()
        if os.path.exists(watch_file):
            with open(watch_file) as fh:
                existing = {int(i) for i in json.load(fh).get("fixture_ids", [])}
        merged = existing | set(fixture_ids)
        if merged != existing:
            with open(watch_file, "w") as fh:
                json.dump({"fixture_ids": sorted(merged)}, fh)
            logger.info("Registered live fixtures in watch file: %s", set(fixture_ids) - existing)
    except Exception as exc:
        logger.warning("Could not update live watch file: %s", exc)

# Module-level status dict for the /status endpoint
_last_status: Dict = {}


def get_last_status() -> dict:
    """Return the status dict from the most recent pipeline run."""
    return _last_status


def run_pipeline() -> dict:
    """Run the full ingestion pipeline.

    Flow: fetch -> dedup -> chunk -> extract entities -> embed -> upsert -> enforce retention.

    Returns a status dict with:
    - articles_fetched: number of articles fetched
    - chunks_created: number of chunks created from all articles
    - chunks_upserted: number of chunks upserted to Qdrant
    - chunks_deleted: number of chunks deleted by retention enforcement
    - errors: list of error messages from any failed stage
    """
    global _last_status

    status: Dict = {
        "fixtures_fetched": 0,
        "fixtures_skipped": 0,
        "chunks_created": 0,
        "chunks_upserted": 0,
        "chunks_deleted": 0,
        "errors": [],
    }

    # Stage 1: Fetch fixtures and convert to ArticleMeta
    # Fixtures already indexed as completed (is_live=False) are skipped to
    # avoid redundant vector writes — completed match data never changes.
    try:
        fixtures = fetch_completed_matches()
        articles = []
        skipped = 0
        for fixture in fixtures:
            if fixture_is_indexed_as_completed(fixture.fixture_id):
                logger.info("Fixture %d already indexed as completed, skipping", fixture.fixture_id)
                skipped += 1
                continue
            summary = summarize_match(fixture)
            article = fixture_to_article_meta(fixture, summary)
            articles.append(article)
        status["fixtures_fetched"] = len(fixtures)
        status["fixtures_skipped"] = skipped
    except Exception as exc:
        logger.error("Pipeline error in fetch stage: %s", exc)
        status["errors"].append(f"Fetch error: {exc}")
        _last_status = status
        return status

    # Stage 2: Chunk + extract entities for each article
    all_payloads: List[ChunkPayload] = []
    all_chunk_texts: List[str] = []

    for article in articles:
        # Skip articles with no content
        if not article.content:
            continue

        try:
            chunks = chunk_text(article.content)
        except Exception as exc:
            logger.error("Pipeline error chunking article %s: %s", article.url, exc)
            status["errors"].append(f"Chunking error for {article.url}: {exc}")
            continue

        for chunk_index, chunk in enumerate(chunks):
            try:
                entities = extract_entities(chunk)
            except Exception as exc:
                logger.error("Pipeline error extracting entities from chunk %d of %s: %s",
                             chunk_index, article.url, exc)
                status["errors"].append(
                    f"Entity extraction error for chunk {chunk_index} of {article.url}: {exc}"
                )
                continue

            payload = ChunkPayload(
                chunk_text=chunk,
                url=article.url,
                chunk_index=chunk_index,
                published_at=article.published_at,
                source=article.source,
                title=article.title,
                teams=entities.teams,
                players=entities.players,
                competitions=entities.competitions,
            )
            all_payloads.append(payload)
            all_chunk_texts.append(chunk)

    status["chunks_created"] = len(all_payloads)

    # If no chunks were created, skip embed/upsert/retention
    if not all_payloads:
        _last_status = status
        return status

    # Stage 3: Embed all chunks
    try:
        embeddings = embed_chunks(all_chunk_texts)
    except Exception as exc:
        logger.error("Pipeline error in embedding stage: %s", exc)
        status["errors"].append(f"Embedding error: {exc}")
        _last_status = status
        return status

    # Stage 4: Upsert into Qdrant
    try:
        upserted = upsert_chunks(all_payloads, embeddings)
        status["chunks_upserted"] = upserted
    except Exception as exc:
        logger.error("Pipeline error in upsert stage: %s", exc)
        status["errors"].append(f"Upsert error: {exc}")

    # Stage 5: Enforce retention
    try:
        deleted = enforce_retention_for_chunks(all_payloads)
        status["chunks_deleted"] = deleted
    except Exception as exc:
        logger.error("Pipeline error in retention stage: %s", exc)
        status["errors"].append(f"Retention error: {exc}")

    # Stage 6: Index any currently-live fixtures found for today.
    # This gives untracked live games an initial Qdrant entry (is_live=True)
    # so that the auto-watch mechanic in rag-api can trigger on the first query.
    try:
        live_fixtures = fetch_today_live_fixtures()
        all_live_payloads: List[ChunkPayload] = []
        all_live_texts: List[str] = []
        for fixture in live_fixtures:
            if fixture_is_indexed_as_completed(fixture.fixture_id):
                logger.info("Live fixture %d already finalised, skipping", fixture.fixture_id)
                continue
            summary = summarize_live_match(fixture)
            article = fixture_to_live_article_meta(fixture, summary)
            if not article.content:
                continue
            chunks = chunk_text(article.content)
            for chunk_index, chunk in enumerate(chunks):
                entities = extract_entities(chunk)
                payload = ChunkPayload(
                    chunk_text=chunk,
                    url=article.url,
                    chunk_index=chunk_index,
                    published_at=article.published_at,
                    source=article.source,
                    title=article.title,
                    teams=entities.teams,
                    players=entities.players,
                    competitions=entities.competitions,
                    is_live=True,
                )
                all_live_payloads.append(payload)
                all_live_texts.append(chunk)
        if all_live_payloads:
            live_embeddings = embed_chunks(all_live_texts)
            upserted_live = upsert_chunks(all_live_payloads, live_embeddings)
            status["chunks_upserted"] += upserted_live
            logger.info("Indexed %d chunks from %d live fixture(s)", upserted_live, len(live_fixtures))
        if live_fixtures:
            _register_live_fixtures_in_watch_file([f.fixture_id for f in live_fixtures])
    except Exception as exc:
        logger.error("Pipeline error in live-fixture stage: %s", exc)
        status["errors"].append(f"Live fixture error: {exc}")

    _last_status = status
    return status
