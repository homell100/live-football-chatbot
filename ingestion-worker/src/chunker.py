"""Semantic chunker for splitting article text into chunks.

Uses langchain_experimental's SemanticChunker with bge-small-en-v1.5
embeddings. Short texts (< 3 sentences) are returned as a single chunk
without invoking the chunker.
"""

import re
from typing import List

from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# Module-level singletons (lazy-loaded)
_embeddings = None
_chunker = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return a lazy-loaded singleton HuggingFaceEmbeddings instance."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
        )
    return _embeddings


def _get_chunker() -> SemanticChunker:
    """Return a lazy-loaded singleton SemanticChunker instance."""
    global _chunker
    if _chunker is None:
        _chunker = SemanticChunker(
            embeddings=_get_embeddings(),
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=85,
        )
    return _chunker


def _count_sentences(text: str) -> int:
    """Count sentences by splitting on sentence-ending punctuation followed by a space or end of string."""
    # Split on '. ', '! ', '? ' and also handle end-of-string cases
    parts = re.split(r'[.!?](?:\s|$)', text)
    # Filter out empty strings that result from splitting
    return len([p for p in parts if p.strip()])


def chunk_text(text: str) -> List[str]:
    """Split article text into semantic chunks.

    Args:
        text: The article text to chunk.

    Returns:
        A list of text chunks. Empty list for empty input,
        single-element list for short text (< 3 sentences),
        or multiple chunks from SemanticChunker for longer text.
    """
    # Handle empty or whitespace-only text
    if not text or not text.strip():
        return []

    # Short text guard: < 3 sentences, return as single chunk
    if _count_sentences(text) < 3:
        return [text]

    # Use SemanticChunker for longer text
    chunker = _get_chunker()
    documents = chunker.create_documents([text])
    return [doc.page_content for doc in documents]
