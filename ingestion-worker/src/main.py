"""Main scheduler for the ingestion worker.

Ensures the Qdrant collection exists with the correct configuration,
then runs the ingestion pipeline on an hourly schedule.

A LiveMatchMonitor runs concurrently in a daemon thread, polling watched
fixtures every 60 seconds and writing updated snapshots to Qdrant only
when new events (goals, cards, substitutions) have occurred.
"""

import logging
import threading
import time

from qdrant_client.models import Distance, VectorParams, HnswConfigDiff, PayloadSchemaType

from shared.config import get_config
from shared.qdrant_client_factory import get_qdrant_client
from pipeline import run_pipeline
from live_monitor import LiveMatchMonitor

logger = logging.getLogger(__name__)


def ensure_collection() -> None:
    """Ensure the Qdrant collection exists with correct HNSW and vector config.

    Creates the collection if it does not exist (384-dim, Cosine, HNSW m=16,
    ef_construct=100). Always creates payload indexes on ``all_entities`` and
    ``teams`` (keyword type) regardless of whether the collection was just
    created or already existed.
    """
    client = get_qdrant_client()
    config = get_config()
    collection_name = config.collection_name

    if not client.collection_exists(collection_name):
        logger.info("Creating collection '%s'", collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE,
            ),
            hnsw_config=HnswConfigDiff(
                m=16,
                ef_construct=100,
            ),
        )
        logger.info("Collection '%s' created", collection_name)
    else:
        logger.info("Collection '%s' already exists, skipping creation", collection_name)

    # Always ensure payload indexes exist (idempotent operation)
    client.create_payload_index(
        collection_name=collection_name,
        field_name="all_entities",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="teams",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    # url index enables efficient fixture dedup check (fixture_is_indexed_as_completed)
    client.create_payload_index(
        collection_name=collection_name,
        field_name="url",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    # is_live index enables filtering live vs completed chunks
    client.create_payload_index(
        collection_name=collection_name,
        field_name="is_live",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    logger.info("Payload indexes ensured on 'all_entities', 'teams', 'url', 'is_live'")


def run_scheduler() -> None:
    """Run the ingestion pipeline on an hourly schedule.

    Calls ``ensure_collection`` once at startup, starts the LiveMatchMonitor
    in a background daemon thread, then enters an infinite loop that runs
    ``run_pipeline`` and sleeps for 3600 seconds (1 hour).

    The hourly pipeline fetches completed matches and skips any fixture that
    is already stored as completed in Qdrant, avoiding redundant writes.
    The live monitor handles per-minute updates for in-progress matches
    independently.
    """
    logger.info("Starting ingestion scheduler")
    ensure_collection()

    monitor = LiveMatchMonitor()
    live_thread = threading.Thread(
        target=monitor.run_forever,
        name="live-monitor",
        daemon=True,  # exits automatically when the main process exits
    )
    live_thread.start()
    logger.info("Live match monitor started in background thread")

    while True:
        logger.info("Running hourly ingestion pipeline")
        try:
            result = run_pipeline()
            logger.info("Pipeline completed: %s", result)
        except Exception:
            logger.exception("Pipeline run failed")

        time.sleep(3600)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_scheduler()
