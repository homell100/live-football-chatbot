"""Qdrant upsert with deterministic IDs and entity-based retention.

Provides three functions:
- upsert_chunks: batch-upsert ChunkPayload objects with their embeddings into Qdrant
- enforce_retention: keep at most N points per entity, deleting the oldest
- enforce_retention_for_chunks: enforce retention for every entity found in a batch of chunks
"""

from typing import List

from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct

from shared.config import get_config
from shared.models import ChunkPayload
from shared.qdrant_client_factory import get_qdrant_client


def upsert_chunks(chunks: List[ChunkPayload], embeddings: List[List[float]]) -> int:
    """Upsert chunk/embedding pairs into Qdrant.

    Each point uses the chunk's deterministic ``point_id`` (MD5 hex) as its
    string ID and carries a rich payload including an ``all_entities`` field
    that merges teams, players, and competitions for filtering.

    Returns the number of upserted points.
    """
    if not chunks:
        return 0

    client = get_qdrant_client()
    cfg = get_config()

    points: List[PointStruct] = []
    for chunk, vector in zip(chunks, embeddings):
        all_entities = list(set(chunk.teams + chunk.players + chunk.competitions))
        payload = {
            "chunk_text": chunk.chunk_text,
            "url": chunk.url,
            "chunk_index": chunk.chunk_index,
            "published_at": chunk.published_at.isoformat(),
            "source": chunk.source,
            "title": chunk.title,
            "teams": chunk.teams,
            "players": chunk.players,
            "competitions": chunk.competitions,
            "all_entities": all_entities,
            "is_live": chunk.is_live,
        }
        points.append(
            PointStruct(
                id=chunk.point_id,
                vector=vector,
                payload=payload,
            )
        )

    client.upsert(collection_name=cfg.collection_name, points=points)
    return len(points)


def fixture_is_indexed_as_completed(fixture_id: int) -> bool:
    """Return True if a final (non-live) version of the fixture exists in Qdrant.

    Scrolls for any chunk whose ``url`` matches the fixture's canonical URL
    and whose ``is_live`` payload field is False.  A single hit is enough to
    confirm the match was already fully ingested; further processing can be
    skipped to avoid redundant writes.
    """
    client = get_qdrant_client()
    cfg = get_config()
    url = f"api-football://fixture/{fixture_id}"

    result, _ = client.scroll(
        collection_name=cfg.collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="url", match=MatchValue(value=url)),
                FieldCondition(key="is_live", match=MatchValue(value=False)),
            ]
        ),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return len(result) > 0


def enforce_retention(entity: str, max_per_entity: int = 25) -> int:
    """Ensure at most *max_per_entity* points exist for a given entity.

    Scrolls all points whose ``all_entities`` field contains *entity*, sorts
    them by ``published_at`` (newest first), and deletes the oldest beyond
    the limit.

    Returns the number of deleted points.
    """
    client = get_qdrant_client()
    cfg = get_config()

    scroll_filter = Filter(
        must=[
            FieldCondition(
                key="all_entities",
                match=MatchValue(value=entity),
            )
        ]
    )

    points, _ = client.scroll(
        collection_name=cfg.collection_name,
        scroll_filter=scroll_filter,
        limit=10000,
    )

    if len(points) <= max_per_entity:
        return 0

    # Sort newest first by published_at
    sorted_points = sorted(
        points,
        key=lambda p: p.payload.get("published_at", ""),
        reverse=True,
    )

    # Points beyond the retention limit (oldest)
    to_delete = sorted_points[max_per_entity:]
    ids_to_delete = [p.id for p in to_delete]

    client.delete(
        collection_name=cfg.collection_name,
        points_selector=ids_to_delete,
    )

    return len(ids_to_delete)


def enforce_retention_for_chunks(
    chunks: List[ChunkPayload], max_per_entity: int = 25
) -> int:
    """Enforce retention for every unique entity found across *chunks*.

    Returns the total number of deleted points across all entities.
    """
    if not chunks:
        return 0

    # Collect unique entities from all chunks
    all_entities: set[str] = set()
    for chunk in chunks:
        all_entities.update(chunk.teams)
        all_entities.update(chunk.players)
        all_entities.update(chunk.competitions)

    total_deleted = 0
    for entity in all_entities:
        total_deleted += enforce_retention(entity, max_per_entity=max_per_entity)

    return total_deleted
