"""Optional BGE-Reranker-Base for reranking vector search results.

The reranker uses a CrossEncoder model to rescore (query, chunk_text) pairs,
producing more accurate relevance rankings than pure vector similarity alone.

- Lazy-loaded singleton: the model is only downloaded/loaded on first use.
- Disabled by default: set RERANKER_ENABLED=true to activate.
"""

import os
from typing import List

from sentence_transformers import CrossEncoder

# ---------------------------------------------------------------------------
# Singleton state
# ---------------------------------------------------------------------------

_reranker_model: CrossEncoder | None = None

_RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def is_reranker_enabled() -> bool:
    """Return True when the RERANKER_ENABLED env var is set to 'true' (case-insensitive)."""
    return os.getenv("RERANKER_ENABLED", "false").lower() == "true"


def _get_model() -> CrossEncoder:
    """Return the singleton CrossEncoder, instantiating it on first call."""
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = CrossEncoder(_RERANKER_MODEL_NAME)
    return _reranker_model


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def rerank(query: str, results: List[dict], top_k: int) -> List[dict]:
    """Rerank *results* for *query* and return the top *top_k*.

    Each element of *results* must contain at least:
      - ``chunk_text`` (str): the text passage.
      - ``score`` (float): the original retrieval score.

    When the reranker is **disabled**, the first *top_k* results are returned
    unchanged (simple truncation).

    When **enabled**, every (query, chunk_text) pair is scored by the
    CrossEncoder and results are sorted by descending reranker score.  The
    ``score`` field of each returned dict is replaced with the reranker score.
    """
    if not is_reranker_enabled():
        return results[:top_k]

    model = _get_model()

    # Build (query, passage) pairs for the CrossEncoder
    pairs = [(query, r["chunk_text"]) for r in results]
    scores = model.predict(pairs)

    # Attach reranker scores and sort descending
    for result, reranker_score in zip(results, scores):
        result["score"] = float(reranker_score)

    sorted_results = sorted(results, key=lambda r: r["score"], reverse=True)
    return sorted_results[:top_k]
