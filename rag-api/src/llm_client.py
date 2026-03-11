"""LLM client — async OpenAI chat completions (gpt-4o-mini by default).

Provides ``generate`` (non-streaming), ``stream_generate`` (token-by-token
async generator), and ``generate_with_tools`` (function/tool calling).
On any error, functions return/yield an error string so callers handle
failures gracefully without crashing.
"""

from typing import AsyncIterator, List

from openai import AsyncOpenAI, APITimeoutError, APIStatusError

from shared.config import get_config


async def generate(prompt: str, system_prompt: str = "") -> str:
    """Send *prompt* to OpenAI and return the generated text."""
    config = get_config()
    client = AsyncOpenAI(api_key=config.openai_api_key)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = await client.chat.completions.create(
            model=config.openai_model,
            messages=messages,
            temperature=0.3,
            max_tokens=400,
            timeout=30.0,
        )
        return response.choices[0].message.content or ""
    except APITimeoutError:
        return "Error: LLM request timed out after 30 seconds."
    except APIStatusError as exc:
        return f"Error: LLM returned HTTP {exc.status_code}."
    except Exception as exc:
        return f"Error: LLM request failed — {exc}"


async def stream_generate(
    prompt: str, system_prompt: str = ""
) -> AsyncIterator[str]:
    """Stream text chunks from OpenAI as they are generated."""
    config = get_config()
    client = AsyncOpenAI(api_key=config.openai_api_key)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        stream = await client.chat.completions.create(
            model=config.openai_model,
            messages=messages,
            temperature=0.3,
            max_tokens=400,
            stream=True,
            timeout=30.0,
        )
        async for chunk in stream:
            text = chunk.choices[0].delta.content
            if text:
                yield text
    except APITimeoutError:
        yield "Error: LLM stream timed out."
    except APIStatusError as exc:
        yield f"Error: LLM returned HTTP {exc.status_code}."
    except Exception as exc:
        yield f"Error: LLM stream failed — {exc}"


async def generate_with_tools(
    messages: List[dict],
    tools: List[dict],
) -> tuple:
    """Call the LLM with tool definitions and return (text, tool_calls).

    The LLM will either answer directly or request one or more tool calls.

    Returns
    -------
    tuple
        ``(text, None)`` when the LLM answered directly.
        ``(None, tool_calls)`` when the LLM requested tool execution.
        ``("Error: ...", None)`` on failure.
    """
    config = get_config()
    client = AsyncOpenAI(api_key=config.openai_api_key)

    try:
        kwargs = dict(
            model=config.openai_model,
            messages=messages,
            temperature=0.3,
            max_tokens=400,
            timeout=30.0,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        if tools and choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            return (None, choice.message.tool_calls)
        return (choice.message.content or "", None)
    except APITimeoutError:
        return ("Error: LLM request timed out after 30 seconds.", None)
    except APIStatusError as exc:
        return (f"Error: LLM returned HTTP {exc.status_code}.", None)
    except Exception as exc:
        return (f"Error: LLM request failed — {exc}", None)