import os
import pytest
from shared.config import get_config


class TestConfigDefaults:
    """When no env vars are set, config returns sensible defaults."""

    def test_qdrant_host_default(self, monkeypatch):
        monkeypatch.delenv("QDRANT_HOST", raising=False)
        cfg = get_config()
        assert cfg.qdrant_host == "localhost"

    def test_qdrant_port_default(self, monkeypatch):
        monkeypatch.delenv("QDRANT_PORT", raising=False)
        cfg = get_config()
        assert cfg.qdrant_port == 6333

    def test_ollama_host_default(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
        cfg = get_config()
        assert cfg.ollama_host == "http://localhost:11434"

    def test_collection_name_default(self, monkeypatch):
        monkeypatch.delenv("COLLECTION_NAME", raising=False)
        cfg = get_config()
        assert cfg.collection_name == "sports_news"

    def test_api_football_key_default_empty(self, monkeypatch):
        monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
        cfg = get_config()
        assert cfg.api_football_key == ""

    def test_api_football_host_default(self, monkeypatch):
        monkeypatch.delenv("API_FOOTBALL_HOST", raising=False)
        cfg = get_config()
        assert cfg.api_football_host == "v3.football.api-sports.io"

    def test_api_football_league_id_default(self, monkeypatch):
        monkeypatch.delenv("API_FOOTBALL_LEAGUE_ID", raising=False)
        cfg = get_config()
        assert cfg.api_football_league_id == 39


class TestConfigEnvOverride:
    """When env vars are set, config reads their values."""

    def test_qdrant_host_override(self, monkeypatch):
        monkeypatch.setenv("QDRANT_HOST", "qdrant-server")
        cfg = get_config()
        assert cfg.qdrant_host == "qdrant-server"

    def test_qdrant_port_override(self, monkeypatch):
        monkeypatch.setenv("QDRANT_PORT", "6334")
        cfg = get_config()
        assert cfg.qdrant_port == 6334

    def test_ollama_host_override(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
        cfg = get_config()
        assert cfg.ollama_host == "http://ollama:11434"

    def test_collection_name_override(self, monkeypatch):
        monkeypatch.setenv("COLLECTION_NAME", "my_collection")
        cfg = get_config()
        assert cfg.collection_name == "my_collection"

    def test_api_football_key_override(self, monkeypatch):
        monkeypatch.setenv("API_FOOTBALL_KEY", "abc123secret")
        cfg = get_config()
        assert cfg.api_football_key == "abc123secret"

    def test_api_football_host_override(self, monkeypatch):
        monkeypatch.setenv("API_FOOTBALL_HOST", "custom.api.host")
        cfg = get_config()
        assert cfg.api_football_host == "custom.api.host"

    def test_api_football_league_id_override(self, monkeypatch):
        monkeypatch.setenv("API_FOOTBALL_LEAGUE_ID", "140")
        cfg = get_config()
        assert cfg.api_football_league_id == 140


class TestConfigTypes:
    """All config fields have correct types."""

    def test_all_fields_correct_types(self, monkeypatch):
        monkeypatch.setenv("API_FOOTBALL_KEY", "test-key")
        cfg = get_config()
        assert isinstance(cfg.qdrant_host, str)
        assert isinstance(cfg.qdrant_port, int)
        assert isinstance(cfg.ollama_host, str)
        assert isinstance(cfg.collection_name, str)
        assert isinstance(cfg.api_football_key, str)
        assert isinstance(cfg.api_football_host, str)
        assert isinstance(cfg.api_football_league_id, int)


class TestConfigConsistency:
    """Calling get_config multiple times returns consistent results."""

    def test_consistent_results(self, monkeypatch):
        monkeypatch.setenv("COLLECTION_NAME", "test_col")
        cfg1 = get_config()
        cfg2 = get_config()
        assert cfg1.collection_name == cfg2.collection_name
        assert cfg1.qdrant_host == cfg2.qdrant_host
