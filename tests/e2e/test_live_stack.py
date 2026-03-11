"""Live E2E tests against the running Docker Compose stack.

Requires the ``live_stack`` session fixture (conftest.py) which starts all
containers and tears them down after the session.

Run with::

    pytest tests/e2e/ -m e2e -v

Tests are grouped into three classes:

- ``TestHealthAndStatus``  — basic endpoint sanity checks
- ``TestStreamingQuery``   — NDJSON stream structure and latency KPIs
- ``TestDockerLogs``       — no uncaught exceptions in rag-api logs
"""

import json
import time

import pytest
import requests

STREAM_URL = "http://localhost:8000/query/stream"
HEALTH_URL = "http://localhost:8000/health"
STATUS_URL = "http://localhost:8000/status"

STANDARD_QUERY = "What are the latest Premier League results?"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def collect_stream(query: str, top_k: int = 5) -> list[dict]:
    """POST to /query/stream, collect all NDJSON events, and return them."""
    resp = requests.post(
        STREAM_URL,
        json={"query": query, "top_k": top_k},
        stream=True,
        timeout=300,
    )
    resp.raise_for_status()
    return [json.loads(line) for line in resp.iter_lines() if line]


# ---------------------------------------------------------------------------
# Class A — Health & Status
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestHealthAndStatus:
    """Basic endpoint sanity: /health and /status respond correctly."""

    def test_health_returns_200(self, live_stack):
        r = requests.get(HEALTH_URL, timeout=10)
        assert r.status_code == 200

    def test_health_body_is_healthy(self, live_stack):
        r = requests.get(HEALTH_URL, timeout=10)
        assert r.json().get("status") == "healthy"

    def test_status_returns_200(self, live_stack):
        r = requests.get(STATUS_URL, timeout=10)
        assert r.status_code == 200

    def test_status_body_is_dict(self, live_stack):
        r = requests.get(STATUS_URL, timeout=10)
        assert isinstance(r.json(), dict)


# ---------------------------------------------------------------------------
# Class B — Streaming Query
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestStreamingQuery:
    """NDJSON stream structure, KPI thresholds, and answer quality."""

    def test_stream_returns_sources_event(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        types = [e.get("type") for e in events]
        assert "sources" in types, f"No 'sources' event in stream. Got types: {types}"

    def test_stream_returns_done_event(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        types = [e.get("type") for e in events]
        assert "done" in types, f"No 'done' event in stream. Got types: {types}"

    def test_stream_produces_token_events(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        tokens = [e for e in events if e.get("type") == "token"]
        assert len(tokens) > 0, (
            "No 'token' events received — LLM stream may have failed. "
            f"Events seen: {[e.get('type') for e in events]}"
        )

    def test_answer_is_not_error(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        answer = "".join(
            e.get("text", "") for e in events if e.get("type") == "token"
        )
        assert not answer.startswith("Error:"), f"LLM returned error string: {answer[:200]}"
        assert len(answer.strip()) > 20, f"Answer too short ({len(answer)} chars): {answer!r}"

    def test_sources_event_contains_list(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        sources_evt = next((e for e in events if e.get("type") == "sources"), None)
        assert sources_evt is not None
        assert isinstance(sources_evt.get("sources"), list)

    def test_done_event_contains_latency_fields(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        done_evt = next((e for e in events if e.get("type") == "done"), None)
        assert done_evt is not None
        assert "total_latency_ms" in done_evt
        assert "llm_latency_ms" in done_evt

    # --- KPI thresholds ---

    def test_search_latency_under_500ms(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        sources_evt = next((e for e in events if e.get("type") == "sources"), None)
        assert sources_evt is not None
        latency = sources_evt.get("search_latency_ms", float("inf"))
        assert latency < 500, (
            f"Vector search latency {latency:.1f}ms exceeds 500ms threshold"
        )

    def test_total_wall_time_under_30s(self, live_stack):
        start = time.monotonic()
        collect_stream(STANDARD_QUERY)
        elapsed_ms = (time.monotonic() - start) * 1000
        assert elapsed_ms < 30_000, (
            f"Full stream wall time {elapsed_ms:.0f}ms exceeds 30s threshold"
        )

    def test_done_event_total_latency_under_30s(self, live_stack):
        events = collect_stream(STANDARD_QUERY)
        done_evt = next((e for e in events if e.get("type") == "done"), None)
        assert done_evt is not None
        total_ms = done_evt.get("total_latency_ms", float("inf"))
        assert total_ms < 30_000, (
            f"Reported total_latency_ms {total_ms:.0f}ms exceeds 30s"
        )


# ---------------------------------------------------------------------------
# Class C — Demo Query Tests
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestDemoQueries:
    """Validates the three user-facing demo queries against the live stack.

    Because mock games loop indefinitely, these tests are timing-independent.
    The live monitor ensures that at least one poll (≤60 s after stack start)
    has upserted live data into Qdrant before the e2e suite runs.
    """

    def _answer(self, query: str) -> str:
        """Return the assembled LLM answer for *query*."""
        events = collect_stream(query)
        return "".join(
            e.get("text", "") for e in events if e.get("type") == "token"
        )

    def test_hello_returns_non_empty_response(self, live_stack):
        answer = self._answer("Hello")
        assert len(answer.strip()) > 0, "Empty response to 'Hello'"

    def test_running_games_mentions_live_matches(self, live_stack):
        answer = self._answer("Are there any games running")
        lower = answer.lower()
        # The two live fixtures involve Arsenal, Chelsea, Liverpool, Manchester City.
        # At least two of the four team names must appear in the answer.
        teams = ["arsenal", "chelsea", "liverpool", "manchester city", "man city"]
        matches_found = sum(1 for t in teams if t in lower)
        assert matches_found >= 2, (
            f"Expected at least 2 team names in answer about running games. "
            f"Got: {answer[:400]}"
        )

    def test_running_games_indicates_live_status(self, live_stack):
        answer = self._answer("Are there any games running")
        lower = answer.lower()
        live_indicators = ["live", "running", "in progress", "currently", "playing"]
        assert any(kw in lower for kw in live_indicators), (
            f"Answer does not indicate any game is live/running. Got: {answer[:400]}"
        )

    def test_scores_of_running_games_contains_numbers(self, live_stack):
        answer = self._answer("What are the scores of those games?")
        import re
        # A score answer must contain at least one digit (0–9)
        assert re.search(r"\d", answer), (
            f"Score answer contains no digits. Got: {answer[:400]}"
        )

    def test_scores_mentions_both_fixtures(self, live_stack):
        answer = self._answer("What are the scores of those games?")
        lower = answer.lower()
        # Fixture 999999: Arsenal vs Chelsea   Fixture 999998: Liverpool vs Man City
        fixture_a = any(t in lower for t in ["arsenal", "chelsea"])
        fixture_b = any(t in lower for t in ["liverpool", "manchester city", "man city"])
        assert fixture_a and fixture_b, (
            f"Score answer should mention both fixtures. Got: {answer[:400]}"
        )


# ---------------------------------------------------------------------------
# Class D — Docker Log Assertions
# ---------------------------------------------------------------------------


@pytest.mark.e2e
class TestDockerLogs:
    """Check rag-api logs after a real query: no crashes, no timeout errors."""

    def test_rag_api_logs_no_traceback(self, live_stack, docker_logs):
        collect_stream(STANDARD_QUERY)
        logs = docker_logs("rag-api")
        assert "Traceback (most recent call last)" not in logs, (
            "Uncaught exception found in rag-api logs"
        )

    def test_rag_api_logs_no_qdrant_timeout(self, live_stack, docker_logs):
        collect_stream(STANDARD_QUERY)
        logs = docker_logs("rag-api")
        assert "ResponseHandlingException" not in logs
        # A genuine Qdrant timeout surfaces as a ConnectTimeout or ReadTimeout
        assert "ConnectTimeout" not in logs

    def test_rag_api_logs_no_llm_http_error(self, live_stack, docker_logs):
        collect_stream(STANDARD_QUERY)
        logs = docker_logs("rag-api")
        assert "HTTPStatusError" not in logs
