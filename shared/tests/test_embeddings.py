import numpy as np
import pytest
from unittest.mock import patch, MagicMock

EMBEDDING_DIM = 384
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _make_fake_embeddings(texts):
    """Return deterministic fake embeddings shaped (len(texts), 384)."""
    return np.array(
        [[float(i)] * EMBEDDING_DIM for i in range(len(texts))],
        dtype=np.float32,
    )


@pytest.fixture(autouse=True)
def _reset_embedding_singleton():
    """Reset the lazy-loaded model before each test."""
    import shared.embeddings as mod

    mod._model = None
    yield
    mod._model = None


@pytest.fixture
def mock_sentence_transformer():
    """Patch SentenceTransformer so no real model is downloaded."""
    with patch("shared.embeddings.SentenceTransformer") as mock_cls:
        mock_model = MagicMock()
        mock_model.encode.side_effect = _make_fake_embeddings
        mock_cls.return_value = mock_model
        yield mock_cls, mock_model


class TestLazyLoading:
    """The model should only be loaded when embed_texts() is first called."""

    def test_model_not_loaded_on_import(self):
        with patch("shared.embeddings.SentenceTransformer") as mock_cls:
            import importlib
            import shared.embeddings as mod

            importlib.reload(mod)
            mock_cls.assert_not_called()
            mod._model = None

    def test_model_loaded_on_first_call(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        mock_cls, _ = mock_sentence_transformer
        embed_texts(["hello"])
        mock_cls.assert_called_once_with(MODEL_NAME)

    def test_model_loaded_only_once(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        mock_cls, _ = mock_sentence_transformer
        embed_texts(["hello"])
        embed_texts(["world"])
        mock_cls.assert_called_once()


class TestOutputShape:
    """embed_texts() must return 384-dim float vectors."""

    def test_single_text_returns_384_dim(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        result = embed_texts(["test sentence"])
        assert len(result) == 1
        assert len(result[0]) == EMBEDDING_DIM

    def test_elements_are_floats(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        result = embed_texts(["test sentence"])
        assert all(isinstance(v, float) for v in result[0])


class TestBatchInput:
    """Passing multiple strings should return one embedding per string."""

    def test_batch_count_matches_input(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        texts = ["text one", "text two", "text three"]
        result = embed_texts(texts)
        assert len(result) == len(texts)

    def test_each_embedding_is_384_dim(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        texts = ["alpha", "beta", "gamma", "delta"]
        result = embed_texts(texts)
        for emb in result:
            assert len(emb) == EMBEDDING_DIM


class TestDeterminism:
    """Same input should produce the same embeddings."""

    def test_same_input_same_output(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        result1 = embed_texts(["deterministic test"])
        result2 = embed_texts(["deterministic test"])
        assert result1 == result2


class TestEmptyInput:
    """Empty input list should return an empty list."""

    def test_empty_list_returns_empty(self, mock_sentence_transformer):
        from shared.embeddings import embed_texts

        result = embed_texts([])
        assert result == []
