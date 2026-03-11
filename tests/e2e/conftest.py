"""Session-scoped fixtures for live E2E tests.

Starts the full Docker Compose stack once per pytest session, waits for
rag-api to pass its /health check, then tears the stack down on exit.

Usage
-----
Run only E2E tests (containers start automatically)::

    pytest tests/e2e/ -m e2e -v

Skip E2E tests (fast unit/integration suite)::

    pytest --ignore=tests/e2e/
"""

import os
import subprocess
import time

import pytest
import requests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAG_API_BASE = "http://localhost:8000"


def _wait_healthy(url: str, timeout: int = 420, interval: int = 5) -> None:
    """Poll *url* until HTTP 200 is returned or *timeout* seconds elapse."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=5).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(interval)
    raise TimeoutError(
        f"Service at {url} did not become healthy within {timeout}s. "
        "Check 'docker compose logs' for details."
    )


@pytest.fixture(scope="session")
def live_stack():
    """Start docker compose, wait for rag-api /health, yield, then tear down."""
    subprocess.run(
        ["docker", "compose", "up", "-d"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    _wait_healthy(f"{RAG_API_BASE}/health", timeout=120)

    yield RAG_API_BASE
    subprocess.run(
        ["docker", "compose", "down"],
        cwd=PROJECT_ROOT,
        check=False,  # don't fail teardown on error
    )


@pytest.fixture(scope="session")
def docker_logs():
    """Return a callable ``docker_logs(service, tail=200) -> str``."""

    def _get(service: str, tail: int = 200) -> str:
        result = subprocess.run(
            ["docker", "compose", "logs", service, f"--tail={tail}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        return result.stdout

    return _get
