"""Tests for the batch embedder module."""

import sys
import os
from unittest.mock import patch
from typing import List

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embedder import embed_chunks

EMBEDDING_DIM = 384


def _fake_embed_texts(texts: List[str]) -> List[List[float]]:
    """Return deterministic fake embeddings with correct dimensionality."""
    return [[float(i)] * EMBEDDING_DIM for i, _ in enumerate(texts)]


class TestEmbedChunksReturnShape:
    """Tests that embed_chunks returns the correct number and shape of embeddings."""

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_single_chunk_returns_one_embedding(self, mock_embed):
        chunks = ["Manchester United won the match."]
        result = embed_chunks(chunks)
        assert len(result) == 1

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_multiple_chunks_returns_matching_count(self, mock_embed):
        chunks = [
            "Manchester United won the match.",
            "Liverpool scored in the second half.",
            "The Premier League table is tight.",
        ]
        result = embed_chunks(chunks)
        assert len(result) == len(chunks)

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_each_embedding_has_384_dimensions(self, mock_embed):
        chunks = ["Chelsea signed a new player.", "Arsenal lost the derby."]
        result = embed_chunks(chunks)
        for embedding in result:
            assert len(embedding) == EMBEDDING_DIM

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_embeddings_are_lists_of_floats(self, mock_embed):
        chunks = ["Real Madrid advances to the final."]
        result = embed_chunks(chunks)
        for embedding in result:
            assert isinstance(embedding, list)
            assert all(isinstance(v, float) for v in embedding)


class TestEmbedChunksEmptyInput:
    """Tests that embed_chunks handles empty input correctly."""

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_empty_list_returns_empty_list(self, mock_embed):
        result = embed_chunks([])
        assert result == []

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_empty_input_delegates_to_embed_texts(self, mock_embed):
        """Empty input should still delegate to embed_texts (which handles it)."""
        embed_chunks([])
        mock_embed.assert_called_once_with([])


class TestEmbedChunksDelegation:
    """Tests that embed_chunks correctly delegates to shared.embeddings.embed_texts."""

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_delegates_to_shared_embed_texts(self, mock_embed):
        chunks = ["Barcelona won La Liga."]
        embed_chunks(chunks)
        mock_embed.assert_called_once_with(chunks)

    @patch("embedder.embed_texts", side_effect=_fake_embed_texts)
    def test_returns_exact_output_from_embed_texts(self, mock_embed):
        chunks = ["Bayern Munich beat Dortmund.", "PSG drew with Lyon."]
        result = embed_chunks(chunks)
        expected = _fake_embed_texts(chunks)
        assert result == expected


class TestEmbedChunksValidation:
    """Tests that embed_chunks validates output count matches input count."""

    @patch("embedder.embed_texts")
    def test_raises_on_count_mismatch(self, mock_embed):
        """If embed_texts returns fewer embeddings than chunks, raise ValueError."""
        mock_embed.return_value = [[0.0] * EMBEDDING_DIM]  # 1 embedding for 3 chunks
        chunks = ["chunk1", "chunk2", "chunk3"]
        with pytest.raises(ValueError, match="mismatch"):
            embed_chunks(chunks)

    @patch("embedder.embed_texts")
    def test_raises_on_extra_embeddings(self, mock_embed):
        """If embed_texts returns more embeddings than chunks, raise ValueError."""
        mock_embed.return_value = [[0.0] * EMBEDDING_DIM] * 5  # 5 embeddings for 2 chunks
        chunks = ["chunk1", "chunk2"]
        with pytest.raises(ValueError, match="mismatch"):
            embed_chunks(chunks)
