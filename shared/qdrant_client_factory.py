"""Singleton factory for QdrantClient.

Usage:
    from shared.qdrant_client_factory import get_qdrant_client
    client = get_qdrant_client()
"""

from qdrant_client import QdrantClient

from shared.config import get_config

_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Return a singleton QdrantClient configured from environment variables."""
    global _client
    if _client is None:
        cfg = get_config()
        _client = QdrantClient(host=cfg.qdrant_host, port=cfg.qdrant_port, timeout=30)
    return _client


def _reset_client() -> None:
    """Reset the singleton (used in tests only)."""
    global _client
    _client = None
