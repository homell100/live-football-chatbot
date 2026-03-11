"""Unit tests for shared.qdrant_client_factory — singleton QdrantClient factory."""

from unittest.mock import patch, MagicMock

import pytest

from shared.qdrant_client_factory import get_qdrant_client, _reset_client


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the module-level singleton before every test so tests are isolated."""
    _reset_client()
    yield
    _reset_client()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@patch("shared.qdrant_client_factory.QdrantClient")
def test_returns_qdrant_client_instance(mock_qdrant_cls):
    """get_qdrant_client() should return whatever QdrantClient(...) produces."""
    mock_instance = MagicMock()
    mock_qdrant_cls.return_value = mock_instance

    client = get_qdrant_client()

    assert client is mock_instance


@patch("shared.qdrant_client_factory.QdrantClient")
def test_singleton_returns_same_instance(mock_qdrant_cls):
    """Calling get_qdrant_client() twice must return the exact same object."""
    mock_instance = MagicMock()
    mock_qdrant_cls.return_value = mock_instance

    first = get_qdrant_client()
    second = get_qdrant_client()

    assert first is second


@patch("shared.qdrant_client_factory.QdrantClient")
def test_singleton_constructs_client_only_once(mock_qdrant_cls):
    """QdrantClient should be instantiated exactly once regardless of how many
    times get_qdrant_client() is called."""
    get_qdrant_client()
    get_qdrant_client()
    get_qdrant_client()

    mock_qdrant_cls.assert_called_once()


@patch("shared.qdrant_client_factory.QdrantClient")
def test_client_uses_config_host_and_port(mock_qdrant_cls):
    """The factory must pass host and port from get_config() to QdrantClient."""
    get_qdrant_client()

    mock_qdrant_cls.assert_called_once_with(
        host="localhost",
        port=6333,
    )


@patch("shared.qdrant_client_factory.QdrantClient")
def test_client_uses_custom_config(mock_qdrant_cls, monkeypatch):
    """When env vars override config, the factory should forward those values."""
    monkeypatch.setenv("QDRANT_HOST", "qdrant-server")
    monkeypatch.setenv("QDRANT_PORT", "6334")

    get_qdrant_client()

    mock_qdrant_cls.assert_called_once_with(
        host="qdrant-server",
        port=6334,
    )


@patch("shared.qdrant_client_factory.QdrantClient")
def test_reset_allows_new_instance(mock_qdrant_cls):
    """After _reset_client(), a fresh QdrantClient should be created."""
    first_instance = MagicMock()
    second_instance = MagicMock()
    mock_qdrant_cls.side_effect = [first_instance, second_instance]

    first = get_qdrant_client()
    _reset_client()
    second = get_qdrant_client()

    assert first is not second
    assert mock_qdrant_cls.call_count == 2
