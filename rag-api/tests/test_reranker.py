"""Tests for the reranker module — BGE-Reranker-Base lazy-loaded singleton."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from unittest.mock import patch, MagicMock

import pytest

from reranker import is_reranker_enabled, rerank
import reranker as reranker_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(text: str, score: float, **extra) -> dict:
    """Build a minimal result dict used by rerank()."""
    return {"chunk_text": text, "score": score, **extra}


# ---------------------------------------------------------------------------
# is_reranker_enabled
# ---------------------------------------------------------------------------

class TestIsRerankerEnabled:
    """Tests for is_reranker_enabled()."""

    def test_disabled_by_default(self):
        """When RERANKER_ENABLED is not set, the reranker should be disabled."""
        env = os.environ.copy()
        env.pop("RERANKER_ENABLED", None)
        with patch.dict(os.environ, env, clear=True):
            assert is_reranker_enabled() is False

    def test_enabled_when_env_true(self):
        """RERANKER_ENABLED='true' enables the reranker."""
        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            assert is_reranker_enabled() is True

    def test_enabled_case_insensitive(self):
        """RERANKER_ENABLED='True' or 'TRUE' should also enable the reranker."""
        for value in ("True", "TRUE", "tRuE"):
            with patch.dict(os.environ, {"RERANKER_ENABLED": value}):
                assert is_reranker_enabled() is True

    def test_disabled_when_env_false(self):
        """Explicit 'false' keeps the reranker disabled."""
        with patch.dict(os.environ, {"RERANKER_ENABLED": "false"}):
            assert is_reranker_enabled() is False

    def test_disabled_when_env_garbage(self):
        """Non-'true' values should keep the reranker disabled."""
        for value in ("yes", "1", "enabled", ""):
            with patch.dict(os.environ, {"RERANKER_ENABLED": value}):
                assert is_reranker_enabled() is False


# ---------------------------------------------------------------------------
# rerank — disabled path
# ---------------------------------------------------------------------------

class TestRerankDisabled:
    """When reranker is disabled, rerank() should pass-through results."""

    def test_returns_first_top_k_unchanged(self):
        """Disabled reranker returns the first top_k results as-is."""
        results = [
            _make_result("a", 0.9),
            _make_result("b", 0.8),
            _make_result("c", 0.7),
            _make_result("d", 0.6),
        ]
        with patch.dict(os.environ, {"RERANKER_ENABLED": "false"}):
            out = rerank("some query", results, top_k=2)

        assert len(out) == 2
        assert out[0]["chunk_text"] == "a"
        assert out[1]["chunk_text"] == "b"
        # Scores must remain unchanged
        assert out[0]["score"] == 0.9
        assert out[1]["score"] == 0.8

    def test_returns_all_when_top_k_exceeds_length(self):
        """If top_k > len(results), return all results."""
        results = [_make_result("x", 0.5)]
        with patch.dict(os.environ, {"RERANKER_ENABLED": "false"}):
            out = rerank("query", results, top_k=10)

        assert len(out) == 1

    def test_preserves_extra_fields(self):
        """Extra fields in result dicts must be preserved."""
        results = [_make_result("text", 0.9, url="http://example.com", source="BBC")]
        with patch.dict(os.environ, {"RERANKER_ENABLED": "false"}):
            out = rerank("q", results, top_k=5)

        assert out[0]["url"] == "http://example.com"
        assert out[0]["source"] == "BBC"


# ---------------------------------------------------------------------------
# rerank — enabled path (CrossEncoder mocked)
# ---------------------------------------------------------------------------

class TestRerankEnabled:
    """When reranker is enabled, rerank() should use CrossEncoder to reorder."""

    @patch("reranker.CrossEncoder")
    def test_reorders_by_reranker_score(self, mock_ce_class):
        """Results should be sorted by CrossEncoder scores, highest first."""
        # Setup mock CrossEncoder instance
        mock_model = MagicMock()
        mock_ce_class.return_value = mock_model
        # predict returns scores in the order of input pairs
        # We'll have 3 results; the reranker should reverse the original order
        mock_model.predict.return_value = [0.1, 0.9, 0.5]

        results = [
            _make_result("low", 0.9),   # will get reranker score 0.1
            _make_result("high", 0.2),  # will get reranker score 0.9
            _make_result("mid", 0.5),   # will get reranker score 0.5
        ]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            # Reset the singleton so the mock is used
            reranker_mod._reranker_model = None
            out = reranker_mod.rerank("football news", results, top_k=3)

        assert len(out) == 3
        assert out[0]["chunk_text"] == "high"
        assert out[1]["chunk_text"] == "mid"
        assert out[2]["chunk_text"] == "low"

    @patch("reranker.CrossEncoder")
    def test_updates_score_field(self, mock_ce_class):
        """The score field should be updated with the reranker score."""
        mock_model = MagicMock()
        mock_ce_class.return_value = mock_model
        mock_model.predict.return_value = [0.75, 0.25]

        results = [
            _make_result("a", 0.9),
            _make_result("b", 0.8),
        ]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            reranker_mod._reranker_model = None
            out = reranker_mod.rerank("query", results, top_k=2)

        assert out[0]["score"] == 0.75
        assert out[1]["score"] == 0.25

    @patch("reranker.CrossEncoder")
    def test_respects_top_k_limit(self, mock_ce_class):
        """Only top_k results should be returned after reranking."""
        mock_model = MagicMock()
        mock_ce_class.return_value = mock_model
        mock_model.predict.return_value = [0.3, 0.9, 0.1, 0.7]

        results = [
            _make_result("a", 0.9),
            _make_result("b", 0.8),
            _make_result("c", 0.7),
            _make_result("d", 0.6),
        ]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            reranker_mod._reranker_model = None
            out = reranker_mod.rerank("query", results, top_k=2)

        assert len(out) == 2
        # b (0.9) and d (0.7) are top-2 reranker scores
        assert out[0]["chunk_text"] == "b"
        assert out[1]["chunk_text"] == "d"

    @patch("reranker.CrossEncoder")
    def test_preserves_extra_fields_after_rerank(self, mock_ce_class):
        """Extra fields in result dicts must survive reranking."""
        mock_model = MagicMock()
        mock_ce_class.return_value = mock_model
        mock_model.predict.return_value = [0.8]

        results = [_make_result("text", 0.5, url="http://x.com", title="Title")]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            reranker_mod._reranker_model = None
            out = reranker_mod.rerank("q", results, top_k=5)

        assert out[0]["url"] == "http://x.com"
        assert out[0]["title"] == "Title"

    @patch("reranker.CrossEncoder")
    def test_predict_called_with_correct_pairs(self, mock_ce_class):
        """CrossEncoder.predict must receive (query, chunk_text) pairs."""
        mock_model = MagicMock()
        mock_ce_class.return_value = mock_model
        mock_model.predict.return_value = [0.5, 0.6]

        results = [
            _make_result("first chunk", 0.9),
            _make_result("second chunk", 0.8),
        ]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            reranker_mod._reranker_model = None
            reranker_mod.rerank("my query", results, top_k=2)

        mock_model.predict.assert_called_once_with(
            [("my query", "first chunk"), ("my query", "second chunk")]
        )


# ---------------------------------------------------------------------------
# Lazy-loading / singleton behaviour
# ---------------------------------------------------------------------------

class TestLazyLoading:
    """The CrossEncoder model should only be loaded when reranker is enabled."""

    @patch("reranker.CrossEncoder")
    def test_model_not_loaded_when_disabled(self, mock_ce_class):
        """CrossEncoder should NOT be instantiated when reranker is disabled."""
        results = [_make_result("text", 0.5)]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "false"}):
            reranker_mod._reranker_model = None
            reranker_mod.rerank("query", results, top_k=5)

        mock_ce_class.assert_not_called()

    @patch("reranker.CrossEncoder")
    def test_model_loaded_once_on_first_enabled_call(self, mock_ce_class):
        """CrossEncoder should be instantiated once and reused (singleton)."""
        mock_model = MagicMock()
        mock_ce_class.return_value = mock_model
        mock_model.predict.return_value = [0.5]

        results = [_make_result("text", 0.5)]

        with patch.dict(os.environ, {"RERANKER_ENABLED": "true"}):
            reranker_mod._reranker_model = None

            reranker_mod.rerank("q1", results, top_k=5)
            reranker_mod.rerank("q2", results, top_k=5)

        # CrossEncoder constructor called exactly once (singleton)
        assert mock_ce_class.call_count == 1
        mock_ce_class.assert_called_once_with("BAAI/bge-reranker-base")
