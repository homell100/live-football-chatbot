"""Tests for prompt_templates module — TDD RED phase."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from prompt_templates import SYSTEM_PROMPT, build_prompt, get_system_prompt


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT constant
# ---------------------------------------------------------------------------

class TestSystemPrompt:
    """Verify SYSTEM_PROMPT contains the required instructions."""

    def test_instructs_to_use_only_context(self):
        assert "context" in SYSTEM_PROMPT.lower()

    def test_instructs_to_cite_sources(self):
        assert "[Source" in SYSTEM_PROMPT or "[source" in SYSTEM_PROMPT.lower()

    def test_instructs_to_be_concise(self):
        assert "concise" in SYSTEM_PROMPT.lower()

    def test_instructs_factual(self):
        assert "factual" in SYSTEM_PROMPT.lower()

    def test_instructs_fallback_when_no_info(self):
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "don't have enough information" in prompt_lower or "do not have enough information" in prompt_lower


# ---------------------------------------------------------------------------
# get_system_prompt()
# ---------------------------------------------------------------------------

class TestGetSystemPrompt:
    """get_system_prompt should return the module-level constant."""

    def test_returns_non_empty_string(self):
        result = get_system_prompt()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_returns_system_prompt_constant(self):
        assert get_system_prompt() == SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# build_prompt()
# ---------------------------------------------------------------------------

class TestBuildPrompt:
    """build_prompt should combine system prompt, formatted context, and query."""

    @pytest.fixture()
    def single_chunk(self):
        return [
            {
                "chunk_text": "Manchester United beat Chelsea 2-1.",
                "source": "BBC Sport",
                "title": "Premier League Results",
                "score": 0.85,
            }
        ]

    @pytest.fixture()
    def multiple_chunks(self):
        return [
            {
                "chunk_text": "Manchester United beat Chelsea 2-1.",
                "source": "BBC Sport",
                "title": "Premier League Results",
                "score": 0.85,
            },
            {
                "chunk_text": "Barcelona signed a new midfielder.",
                "source": "ESPN",
                "title": "Transfer News",
                "score": 0.72,
            },
            {
                "chunk_text": "The World Cup draw was announced today.",
                "source": "FIFA.com",
                "title": "World Cup Update",
                "score": 0.68,
            },
        ]

    # -- basic structure --------------------------------------------------

    def test_includes_system_prompt(self, single_chunk):
        result = build_prompt("What happened?", single_chunk)
        assert SYSTEM_PROMPT in result

    def test_includes_query_at_end(self, single_chunk):
        query = "What happened in the Premier League?"
        result = build_prompt(query, single_chunk)
        # The query must appear after all context chunks
        assert result.strip().endswith(query) or query in result.split("[Source")[-1]

    def test_includes_query(self, single_chunk):
        query = "What happened in the Premier League?"
        result = build_prompt(query, single_chunk)
        assert query in result

    # -- numbered sources -------------------------------------------------

    def test_single_source_numbered(self, single_chunk):
        result = build_prompt("query", single_chunk)
        assert "[Source 1]" in result

    def test_multiple_sources_numbered_correctly(self, multiple_chunks):
        result = build_prompt("query", multiple_chunks)
        assert "[Source 1]" in result
        assert "[Source 2]" in result
        assert "[Source 3]" in result

    def test_source_header_contains_title_and_source(self, single_chunk):
        result = build_prompt("query", single_chunk)
        assert "Premier League Results" in result
        assert "BBC Sport" in result

    def test_source_header_contains_score(self, single_chunk):
        result = build_prompt("query", single_chunk)
        assert "0.85" in result

    def test_score_formatting_two_decimals(self, multiple_chunks):
        result = build_prompt("query", multiple_chunks)
        assert "0.85" in result
        assert "0.72" in result
        assert "0.68" in result

    def test_chunk_text_included(self, single_chunk):
        result = build_prompt("query", single_chunk)
        assert "Manchester United beat Chelsea 2-1." in result

    def test_all_chunk_texts_included(self, multiple_chunks):
        result = build_prompt("query", multiple_chunks)
        assert "Manchester United beat Chelsea 2-1." in result
        assert "Barcelona signed a new midfielder." in result
        assert "The World Cup draw was announced today." in result

    # -- edge: empty context ----------------------------------------------

    def test_empty_context_returns_prompt_with_query(self):
        result = build_prompt("Any news?", [])
        assert "Any news?" in result
        assert SYSTEM_PROMPT in result

    def test_empty_context_no_source_headers(self):
        result = build_prompt("Any news?", [])
        # No numbered source headers like [Source 1], [Source 2], etc.
        # (the system prompt itself may mention [Source N] as an instruction)
        import re
        assert not re.search(r"\[Source \d+\]", result)

    # -- ordering: system prompt -> context -> query ----------------------

    def test_ordering_system_before_context_before_query(self, single_chunk):
        query = "Tell me about Manchester United."
        result = build_prompt(query, single_chunk)
        sys_idx = result.index(SYSTEM_PROMPT[:20])
        src_idx = result.index("[Source 1]")
        query_idx = result.rindex(query)
        assert sys_idx < src_idx < query_idx
