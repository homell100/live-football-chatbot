"""Tests for LLM client — async OpenAI chat completions."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from openai import APITimeoutError, APIStatusError


def _make_completion_response(text: str) -> MagicMock:
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _make_stream_chunk(text: str) -> MagicMock:
    delta = MagicMock()
    delta.content = text
    choice = MagicMock()
    choice.delta = delta
    chunk = MagicMock()
    chunk.choices = [choice]
    return chunk


async def _async_chunks(texts):
    for t in texts:
        yield _make_stream_chunk(t)


@pytest.mark.asyncio
async def test_generate_returns_response_text():
    """generate() returns the content from choices[0].message.content."""
    expected = "Football is a team sport."
    mock_completions = AsyncMock()
    mock_completions.create = AsyncMock(return_value=_make_completion_response(expected))

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import generate
        result = await generate("What is football?")

    assert result == expected


@pytest.mark.asyncio
async def test_generate_sends_system_and_user_messages():
    """generate() builds messages=[system, user] when system_prompt is given."""
    mock_completions = AsyncMock()
    mock_completions.create = AsyncMock(return_value=_make_completion_response("ok"))

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import generate
        await generate("Hello", system_prompt="You are a sports expert.")

    call_kwargs = mock_completions.create.call_args.kwargs
    messages = call_kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "You are a sports expert."}
    assert messages[1] == {"role": "user", "content": "Hello"}


@pytest.mark.asyncio
async def test_generate_omits_system_message_when_empty():
    """When system_prompt is empty, only a user message is sent."""
    mock_completions = AsyncMock()
    mock_completions.create = AsyncMock(return_value=_make_completion_response("ok"))

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import generate
        await generate("Hello")

    messages = mock_completions.create.call_args.kwargs["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


@pytest.mark.asyncio
async def test_generate_uses_model_from_config():
    """generate() passes config.openai_model to the API call."""
    mock_completions = AsyncMock()
    mock_completions.create = AsyncMock(return_value=_make_completion_response("ok"))

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    mock_config = MagicMock()
    mock_config.openai_api_key = "sk-test"
    mock_config.openai_model = "gpt-4o-mini"

    with patch("llm_client.AsyncOpenAI", return_value=mock_client), \
         patch("llm_client.get_config", return_value=mock_config):
        from llm_client import generate
        await generate("test")

    assert mock_completions.create.call_args.kwargs["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_generate_timeout_returns_error_string():
    """On APITimeoutError, generate() returns an error string."""
    mock_completions = AsyncMock()
    mock_completions.create.side_effect = APITimeoutError(request=MagicMock())

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import generate
        result = await generate("test")

    assert isinstance(result, str)
    assert "error" in result.lower()


@pytest.mark.asyncio
async def test_generate_api_status_error_returns_error_string():
    """On APIStatusError, generate() returns an error string with the status code."""
    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_response.headers = {}
    mock_response.text = "rate limit"

    mock_completions = AsyncMock()
    mock_completions.create.side_effect = APIStatusError(
        "rate limit", response=mock_response, body={}
    )

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import generate
        result = await generate("test")

    assert isinstance(result, str)
    assert "error" in result.lower()
    assert "429" in result


@pytest.mark.asyncio
async def test_stream_generate_yields_tokens():
    """stream_generate() yields each token from the API stream."""
    mock_completions = AsyncMock()
    mock_completions.create = AsyncMock(return_value=_async_chunks(["Hello", " world"]))

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import stream_generate
        tokens = [t async for t in stream_generate("test")]

    assert tokens == ["Hello", " world"]


@pytest.mark.asyncio
async def test_stream_generate_timeout_yields_error():
    """On APITimeoutError, stream_generate() yields a single error string."""
    mock_completions = AsyncMock()
    mock_completions.create.side_effect = APITimeoutError(request=MagicMock())

    mock_client = MagicMock()
    mock_client.chat.completions = mock_completions

    with patch("llm_client.AsyncOpenAI", return_value=mock_client):
        from llm_client import stream_generate
        tokens = [t async for t in stream_generate("test")]

    assert len(tokens) == 1
    assert "error" in tokens[0].lower()
