"""Prompt templates for the Sports News RAG system.

Provides a system prompt that instructs the LLM to answer only from the
provided context, cite sources using [Source N] notation, remain concise
and factual, and gracefully handle insufficient information.
"""

from datetime import datetime, timezone
from typing import List


SYSTEM_PROMPT = (
    "You are a friendly football assistant specialising in the Premier League.\n\n"
    "- For greetings or small talk (e.g. 'Hello', 'Hi', 'How are you'): respond warmly and briefly, "
    "then ask what Premier League topic the user would like to know about. Do NOT call any tool.\n"
    "- For any question about football, matches, scores, fixtures, players, or teams: "
    "call the search_football_news tool to retrieve current information before answering.\n"
    "- IMPORTANT — the search_football_news tool only contains data about GOALS and WHO SCORED THEM. "
    "It does NOT have information about bookings, assists, substitutions, possession, shots, or other statistics. "
    "If asked about anything beyond goals and scorers, say honestly that this data is not available.\n"
    "- When answering with retrieved context: cite sources as [Source N], be factual and concise, "
    "and always include full match details (teams, score, competition, status) when the context provides them.\n"
    "- NEVER fabricate match results, scores, or statistics.\n"
    "- NEVER say a match has ended if the context says it is live, or vice versa.\n"
    "- If the context contains no relevant information for a football question, say so honestly."
)


def get_system_prompt() -> str:
    """Return the system prompt with the current UTC date injected."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"Today's date is {today} (UTC).\n\n{SYSTEM_PROMPT}"


def build_prompt(query: str, context_chunks: List[dict]) -> str:
    """Build a full prompt combining system instructions, context, and query.

    Parameters
    ----------
    query:
        The user's natural-language question.
    context_chunks:
        A list of dicts, each containing ``chunk_text``, ``source``,
        ``title``, and ``score`` (float) keys.

    Returns
    -------
    str
        The assembled prompt string with the structure:
        system prompt -> formatted context -> user query.
    """
    parts: list[str] = []

    if context_chunks:
        # Emit a prominent live-match summary block so the LLM cannot miss it
        live_chunks = [c for c in context_chunks if c.get("is_live", False)]
        if live_chunks:
            live_lines = ["=== MATCHES CURRENTLY LIVE RIGHT NOW ==="]
            for c in live_chunks:
                live_lines.append(f"  LIVE: {c['title']}")
            live_lines.append("=========================================")
            parts.append("\n".join(live_lines))
            parts.append("")

        parts.append("Context:")
        for idx, chunk in enumerate(context_chunks, start=1):
            score = f"{chunk['score']:.2f}"
            published_at = chunk.get("published_at", "")
            is_live = chunk.get("is_live", False)
            if is_live:
                date_part = ", LIVE NOW"
            else:
                date_str = published_at.split("T")[0] if published_at else ""
                date_part = f", Date: {date_str}" if date_str else ""
            status_tag = "LIVE MATCH" if is_live else "COMPLETED MATCH"
            header = f"[Source {idx}] [{status_tag}] {chunk['title']} ({chunk['source']}{date_part})"
            parts.append(header)
            # Prepend live status directly into the body so the LLM reads it as content
            body = chunk["chunk_text"]
            if is_live:
                body = f"** STATUS: LIVE AND IN PROGRESS RIGHT NOW. **\n{body}"
            else:
                body = f"** STATUS: COMPLETED (FINAL RESULT). **\n{body}"
            parts.append(body)
            parts.append("")  # blank line between sources

    parts.append(f"Question: {query}")

    return "\n".join(parts)
