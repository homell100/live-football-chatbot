"""Live match monitor — polls watched fixtures every 60 seconds.

Lifecycle
---------
1. The RAG API writes a fixture ID into the shared watch file
   (``/data/live_watch.json``) when a user queries about a live match.
2. LiveMatchMonitor reads the watch file on every poll cycle.
3. For each watched fixture it calls ``fetch_live_fixture()``:
   - If the fixture is still live AND has new events since the last poll,
     it runs a mini ingest pipeline and upserts the updated chunks.
   - If there are no new events, the poll is a no-op (no vector writes).
   - If the fixture is finished (fetch returns None), it is removed from
     the watch file automatically.
4. When the match ends, the next hourly pipeline run ingests the completed
   version, overwriting the live chunks via identical point IDs.

Change detection
----------------
``_last_event_counts`` tracks the number of events seen per fixture on the
previous poll.  Upsert only happens when the count grows, ensuring that a
poll cycle during a quiet spell (no goals/cards/subs) produces zero writes.

URL design
----------
Live chunks share the same canonical URL as completed chunks
(``api-football://fixture/{id}``).  This means point IDs are identical
between live snapshots and the final match summary.  The completed pipeline
therefore overwrites live data automatically — no extra cleanup needed.
"""

import json
import logging
import os
import threading
import time
from typing import Dict, Optional, Set

from fixtures_fetcher import fetch_live_fixture, fetch_fixture_final
from match_summarizer import summarize_live_match, fixture_to_live_article_meta
from chunker import chunk_text
from entity_extractor import extract_entities
from embedder import embed_chunks
from indexer import upsert_chunks
from shared.config import get_config
from shared.models import ChunkPayload, FixtureMeta

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 60


class LiveMatchMonitor:
    """Polls a watch list of fixture IDs every minute.

    Designed to run in a background daemon thread alongside the hourly
    ingestion scheduler.  Thread-safe status reporting via an internal lock.
    """

    def __init__(self, watch_file: Optional[str] = None):
        cfg = get_config()
        self._watch_file: str = watch_file or cfg.live_watch_file
        # Last known event count per fixture — used for change detection
        self._last_event_counts: Dict[int, int] = {}
        self._lock = threading.Lock()
        self._status: Dict = {
            "watched_fixtures": [],
            "last_poll_utc": None,
            "total_chunks_upserted": 0,
        }

    # ------------------------------------------------------------------
    # Status (read by /status endpoint via pipeline.get_live_status())
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._status)

    # ------------------------------------------------------------------
    # Watch-file helpers
    # ------------------------------------------------------------------

    def _load_watch_list(self) -> Set[int]:
        """Return the set of fixture IDs from the shared watch file."""
        if not os.path.exists(self._watch_file):
            return set()
        try:
            with open(self._watch_file, "r") as fh:
                data = json.load(fh)
            return {int(fid) for fid in data.get("fixture_ids", [])}
        except Exception as exc:
            logger.warning("Could not read watch file %s: %s", self._watch_file, exc)
            return set()

    def _remove_from_watch_file(self, fixture_id: int) -> None:
        """Remove a finished fixture from the shared watch file."""
        if not os.path.exists(self._watch_file):
            return
        try:
            with open(self._watch_file, "r") as fh:
                data = json.load(fh)
            ids: set = {int(fid) for fid in data.get("fixture_ids", [])}
            ids.discard(fixture_id)
            with open(self._watch_file, "w") as fh:
                json.dump({"fixture_ids": sorted(ids)}, fh)
        except Exception as exc:
            logger.warning("Could not update watch file after removing %d: %s", fixture_id, exc)

    # ------------------------------------------------------------------
    # Mini ingest pipeline (live variant)
    # ------------------------------------------------------------------

    def _ingest_live_fixture(self, fixture: FixtureMeta, event_count: int) -> int:
        """Chunk, embed, and upsert a single live fixture snapshot.

        Sets ``is_live=True`` on every ChunkPayload so the completed pipeline
        can distinguish live snapshots from final data in Qdrant.

        Returns the number of points upserted.
        """
        summary = summarize_live_match(fixture)
        article = fixture_to_live_article_meta(fixture, summary)

        if not article.content:
            return 0

        chunks = chunk_text(article.content)
        all_payloads = []
        all_texts = []

        for chunk_index, chunk_text_str in enumerate(chunks):
            entities = extract_entities(chunk_text_str)
            payload = ChunkPayload(
                chunk_text=chunk_text_str,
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
            all_payloads.append(payload)
            all_texts.append(chunk_text_str)

        if not all_payloads:
            return 0

        embeddings = embed_chunks(all_texts)
        upserted = upsert_chunks(all_payloads, embeddings)

        with self._lock:
            self._last_event_counts[fixture.fixture_id] = event_count

        return upserted

    def _ingest_final_fixture(self, fixture: FixtureMeta) -> int:
        """Chunk, embed, and upsert the final FT state of a fixture.

        Identical to _ingest_live_fixture but sets is_live=False so the
        completed data overwrites the live snapshot in Qdrant.
        """
        summary = summarize_live_match(fixture)
        article = fixture_to_live_article_meta(fixture, summary)

        if not article.content:
            return 0

        chunks = chunk_text(article.content)
        all_payloads = []
        all_texts = []

        for chunk_index, chunk_text_str in enumerate(chunks):
            entities = extract_entities(chunk_text_str)
            payload = ChunkPayload(
                chunk_text=chunk_text_str,
                url=article.url,
                chunk_index=chunk_index,
                published_at=article.published_at,
                source=article.source,
                title=article.title,
                teams=entities.teams,
                players=entities.players,
                competitions=entities.competitions,
                is_live=False,
            )
            all_payloads.append(payload)
            all_texts.append(chunk_text_str)

        if not all_payloads:
            return 0

        embeddings = embed_chunks(all_texts)
        return upsert_chunks(all_payloads, embeddings)

    # ------------------------------------------------------------------
    # Poll cycle
    # ------------------------------------------------------------------

    def poll_once(self) -> dict:
        """Single poll cycle: check every watched fixture and ingest if changed."""
        from datetime import datetime, timezone

        watched_ids = self._load_watch_list()
        total_upserted = 0
        still_live: Set[int] = set()

        for fixture_id in watched_ids:
            try:
                fixture = fetch_live_fixture(fixture_id)

                if fixture is None:
                    # Match ended — do one final upsert with FT state.
                    # We keep the fixture in the watch file so that when the mock
                    # game loops back to 1H, the monitor re-detects it as live
                    # (event count was popped → defaults to -1 on next poll).
                    logger.info(
                        "Fixture %d is FT; ingesting final state (watching for restart)", fixture_id
                    )
                    try:
                        final_fixture = fetch_fixture_final(fixture_id)
                        if final_fixture is not None:
                            upserted = self._ingest_final_fixture(final_fixture)
                            total_upserted += upserted
                            logger.info(
                                "Fixture %d: final state ingested (%d chunks)", fixture_id, upserted
                            )
                    except Exception as exc:
                        logger.warning(
                            "Could not ingest final state for fixture %d: %s", fixture_id, exc
                        )
                    # Reset event count so the next live cycle triggers a fresh upsert
                    self._last_event_counts.pop(fixture_id, None)
                    continue

                still_live.add(fixture_id)
                current_event_count = len(fixture.events)
                last_event_count = self._last_event_counts.get(fixture_id, -1)

                if current_event_count <= last_event_count:
                    logger.debug(
                        "Fixture %d: no new events (%d total), skipping upsert",
                        fixture_id,
                        current_event_count,
                    )
                    continue

                new_events = current_event_count - max(last_event_count, 0)
                logger.info(
                    "Fixture %d (%s %d-%d %s, min %s): %d new event(s), ingesting",
                    fixture_id,
                    fixture.home_team,
                    fixture.home_score,
                    fixture.away_score,
                    fixture.away_team,
                    fixture.match_minute,
                    new_events,
                )

                upserted = self._ingest_live_fixture(fixture, current_event_count)
                total_upserted += upserted

            except Exception as exc:
                logger.error("Error processing live fixture %d: %s", fixture_id, exc)

        with self._lock:
            self._status.update({
                "watched_fixtures": sorted(still_live),
                "last_poll_utc": datetime.now(timezone.utc).isoformat(),
                "total_chunks_upserted": self._status["total_chunks_upserted"] + total_upserted,
            })

        return {"watched": len(still_live), "chunks_upserted": total_upserted}

    # ------------------------------------------------------------------
    # Blocking run loop (intended for a daemon thread)
    # ------------------------------------------------------------------

    def run_forever(self) -> None:
        """Poll indefinitely every POLL_INTERVAL_SECONDS seconds."""
        logger.info("LiveMatchMonitor started; polling every %ds", POLL_INTERVAL_SECONDS)
        while True:
            try:
                result = self.poll_once()
                if result["watched"] > 0:
                    logger.info("Live poll: %s", result)
            except Exception:
                logger.exception("Live poll cycle failed unexpectedly")
            time.sleep(POLL_INTERVAL_SECONDS)
