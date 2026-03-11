"""Tests for the semantic chunker module."""

import sys
import os
from unittest.mock import patch, MagicMock
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from chunker import chunk_text


class TestChunkTextEmptyInput:
    """Tests for empty text input."""

    def test_empty_string_returns_empty_list(self):
        result = chunk_text("")
        assert result == []

    def test_whitespace_only_returns_empty_list(self):
        result = chunk_text("   ")
        assert result == []


class TestChunkTextShortText:
    """Tests for short text (< 3 sentences) — should return single chunk."""

    def test_single_sentence_returns_single_chunk(self):
        text = "Manchester United won the match."
        result = chunk_text(text)
        assert result == [text]

    def test_two_sentences_returns_single_chunk(self):
        text = "Manchester United won the match. They scored three goals."
        result = chunk_text(text)
        assert result == [text]

    def test_single_sentence_with_exclamation(self):
        text = "What a goal by Messi!"
        result = chunk_text(text)
        assert result == [text]

    def test_two_sentences_mixed_punctuation(self):
        text = "Is the Premier League the best? Many fans think so."
        result = chunk_text(text)
        assert result == [text]


class TestChunkTextLongText:
    """Tests for long text (3+ sentences) — should use SemanticChunker."""

    @patch("chunker._get_chunker")
    def test_long_text_calls_semantic_chunker(self, mock_get_chunker):
        """Long text with 5+ sentences about different topics returns multiple chunks."""
        mock_chunker = MagicMock()
        mock_doc_1 = MagicMock()
        mock_doc_1.page_content = "Manchester United signed a new striker. The transfer fee was 50 million euros."
        mock_doc_2 = MagicMock()
        mock_doc_2.page_content = "Barcelona won La Liga last season. They dominated the competition. Their manager received an award."
        mock_chunker.create_documents.return_value = [mock_doc_1, mock_doc_2]
        mock_get_chunker.return_value = mock_chunker

        text = (
            "Manchester United signed a new striker. The transfer fee was 50 million euros. "
            "Barcelona won La Liga last season. They dominated the competition. "
            "Their manager received an award."
        )

        result = chunk_text(text)

        assert len(result) == 2
        assert result[0] == mock_doc_1.page_content
        assert result[1] == mock_doc_2.page_content
        mock_chunker.create_documents.assert_called_once_with([text])

    @patch("chunker._get_chunker")
    def test_three_sentences_triggers_chunking(self, mock_get_chunker):
        """Exactly 3 sentences should trigger semantic chunking."""
        mock_chunker = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_content = "First. Second. Third."
        mock_chunker.create_documents.return_value = [mock_doc]
        mock_get_chunker.return_value = mock_chunker

        text = "First sentence here. Second sentence here. Third sentence here."
        result = chunk_text(text)

        assert len(result) == 1
        mock_chunker.create_documents.assert_called_once_with([text])

    @patch("chunker._get_chunker")
    def test_chunker_returns_page_content_strings(self, mock_get_chunker):
        """Result should be a list of strings, not Document objects."""
        mock_chunker = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_content = "Some chunk text."
        mock_chunker.create_documents.return_value = [mock_doc]
        mock_get_chunker.return_value = mock_chunker

        text = "Sentence one. Sentence two. Sentence three."
        result = chunk_text(text)

        assert all(isinstance(item, str) for item in result)
