"""Batch embedder — delegates to the shared embedding wrapper."""

from typing import List

from shared.embeddings import embed_texts


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """Embed a list of text chunks into 384-dim float vectors.

    Delegates to ``shared.embeddings.embed_texts`` and validates that the
    number of returned embeddings matches the number of input chunks.

    Args:
        chunks: List of text strings to embed.

    Returns:
        List of embedding vectors (each a list of 384 floats), one per chunk.

    Raises:
        ValueError: If the number of embeddings returned does not match the
            number of input chunks.
    """
    embeddings = embed_texts(chunks)

    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Embedding count mismatch: got {len(embeddings)} embeddings "
            f"for {len(chunks)} chunks"
        )

    return embeddings
