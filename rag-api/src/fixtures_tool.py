"""Live fixtures tool — fetches today's scheduled matches directly from API-Football.

Called by the query engine when the user query is about today's fixtures,
bypassing the vector store to always return fresh data.
"""

import logging
from typing import List

import httpx

from shared.config import get_config

logger = logging.getLogger(__name__)


def _is_today_query(query_text: str) -> bool:
    """Return True if the query is asking about today's or live matches."""
    keywords = {
        "today", "tonight", "this evening",
        "matches today", "games today", "fixtures today",
        "right now", "playing now", "live", "currently playing",
        "who is playing", "what's on", "whats on",
    }
    lower = query_text.lower()
    return any(kw in lower for kw in keywords)


async def fetch_fixtures_by_date(date: str) -> List[dict]:
    """Call API-Football GET /fixtures for a specific date and league.

    Returns a list of raw fixture dicts from the API response.
    """
    config = get_config()
    url = f"{config.api_football_scheme}://{config.api_football_host}/fixtures"
    headers = {"x-apisports-key": config.api_football_key}

    params = {
        "date": date,
        "league": config.api_football_league_id,
        "season": config.api_football_season,
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=headers, params=params)
            resp.raise_for_status()
            return resp.json().get("response", [])
    except Exception as exc:
        logger.warning("fixtures_tool: API-Football request failed: %s", exc)
        return []


def format_fixtures_context(fixtures: List[dict], date: str) -> str:
    """Format raw fixture dicts into a readable context block for the LLM."""
    if not fixtures:
        return f"No fixtures found for {date} in the configured league."

    lines = [f"Fixtures for {date}:"]
    for f in fixtures:
        home = f["teams"]["home"]["name"]
        away = f["teams"]["away"]["name"]
        league = f["league"]["name"]
        status = f["fixture"]["status"]["short"]
        kick_off = f["fixture"].get("date", "")[:16].replace("T", " ")

        if status == "FT":
            h_score = f["goals"]["home"]
            a_score = f["goals"]["away"]
            lines.append(f"  • {home} {h_score}-{a_score} {away} ({league}) — Full Time")
        elif status in {"1H", "HT", "2H", "ET"}:
            h_score = f["goals"]["home"]
            a_score = f["goals"]["away"]
            elapsed = f["fixture"]["status"].get("elapsed", "?")
            lines.append(f"  • {home} {h_score}-{a_score} {away} ({league}) — LIVE {elapsed}'")
        else:
            lines.append(f"  • {home} vs {away} ({league}) — Kick-off {kick_off} UTC")

    return "\n".join(lines)
