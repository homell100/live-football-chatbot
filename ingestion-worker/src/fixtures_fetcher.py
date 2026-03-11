"""Fetch fixtures and events from api-football."""

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import requests

from shared.config import get_config
from shared.models import FixtureMeta, MatchEvent

# API-Football status codes that indicate a match is currently in progress
LIVE_STATUSES = {"1H", "HT", "2H", "ET", "BT", "P", "SUSP", "INT"}

logger = logging.getLogger(__name__)


def _get_headers() -> dict:
    """Get API headers with authentication key."""
    config = get_config()
    return {
        "x-apisports-key": config.api_football_key,
    }


def _get_base_url() -> str:
    """Get API base URL from config."""
    config = get_config()
    return f"{config.api_football_scheme}://{config.api_football_host}"



def fetch_fixtures_by_date(date: str) -> List[dict]:
    """Fetch fixtures for a given date (YYYY-MM-DD) for configured league.

    Endpoint: GET /fixtures?date={date}&league={league_id}&season={season}
    Returns list of fixture dictionaries with basic info.
    """
    config = get_config()
    base_url = _get_base_url()

    params = {
        "date": date,
        "league": config.api_football_league_id,
        "season": config.api_football_season,
    }

    try:
        response = requests.get(
            f"{base_url}/fixtures",
            headers=_get_headers(),
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.error("Failed to fetch fixtures for date %s: %s", date, exc)
        return []

    fixtures = data.get("response", [])
    logger.info("Fetched %d fixtures for date %s", len(fixtures), date)
    return fixtures


def fetch_fixture_events(fixture_id: int) -> List[MatchEvent]:
    """Fetch events for a specific fixture.

    Endpoint: GET /fixtures/events?fixture={fixture_id}
    Returns list of MatchEvent objects (goals, cards, subs).
    """
    base_url = _get_base_url()

    try:
        response = requests.get(
            f"{base_url}/fixtures/events",
            headers=_get_headers(),
            params={"fixture": fixture_id},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.error("Failed to fetch events for fixture %d: %s", fixture_id, exc)
        return []

    raw_events = data.get("response", [])
    events: List[MatchEvent] = []

    for event in raw_events:
        try:
            match_event = MatchEvent(
                minute=event["time"]["elapsed"],
                extra_time=event["time"].get("extra"),
                team_name=event["team"]["name"],
                player_name=event["player"]["name"] or "Unknown",
                assist_name=event.get("assist", {}).get("name"),
                event_type=event["type"],
                detail=event["detail"],
            )
            events.append(match_event)
        except Exception as exc:
            logger.warning("Skipping malformed event: %s", exc)
            continue

    logger.info("Fetched %d events for fixture %d", len(events), fixture_id)
    return events


def _parse_fixture(
    fixture_data: dict,
    events: List[MatchEvent],
    is_live: bool = False,
    match_minute: Optional[int] = None,
    match_status: str = "FT",
) -> FixtureMeta:
    """Parse raw fixture data into FixtureMeta model."""
    fixture_info = fixture_data["fixture"]
    teams = fixture_data["teams"]
    goals = fixture_data["goals"]
    league = fixture_data["league"]

    # mock_meta is injected by the mock API and carries real-time duration info
    mock_meta = fixture_data.get("mock_meta") or {}
    total_duration_minutes = mock_meta.get("total_duration_minutes")
    time_remaining_minutes = mock_meta.get("time_remaining_minutes")

    return FixtureMeta(
        fixture_id=fixture_info["id"],
        home_team=teams["home"]["name"],
        away_team=teams["away"]["name"],
        home_score=goals["home"] or 0,
        away_score=goals["away"] or 0,
        date=datetime.fromisoformat(fixture_info["date"].replace("Z", "+00:00")),
        league_name=league["name"],
        events=events,
        is_live=is_live,
        match_minute=match_minute,
        match_status=match_status,
        total_duration_minutes=total_duration_minutes,
        time_remaining_minutes=time_remaining_minutes,
    )


def fetch_live_fixture(fixture_id: int) -> Optional[FixtureMeta]:
    """Fetch the current live state of a specific fixture.

    Calls GET /fixtures?id={fixture_id}, checks whether the match is still
    in progress (status in LIVE_STATUSES), fetches its events, and returns
    a FixtureMeta with is_live=True.

    Returns None if the fixture is finished, not found, or the request fails.
    This signals the LiveMatchMonitor to stop watching the fixture.
    """
    base_url = _get_base_url()

    try:
        response = requests.get(
            f"{base_url}/fixtures",
            headers=_get_headers(),
            params={"id": fixture_id},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.error("Failed to fetch fixture %d: %s", fixture_id, exc)
        return None

    fixtures_data = data.get("response", [])
    if not fixtures_data:
        logger.warning("No fixture found for id %d", fixture_id)
        return None

    fixture_data = fixtures_data[0]
    status_info = fixture_data["fixture"]["status"]
    status_short = status_info["short"]

    if status_short not in LIVE_STATUSES:
        logger.info("Fixture %d is no longer live (status: %s)", fixture_id, status_short)
        return None

    elapsed = status_info.get("elapsed")
    events = fetch_fixture_events(fixture_id)

    try:
        return _parse_fixture(
            fixture_data,
            events,
            is_live=True,
            match_minute=elapsed,
            match_status=status_short,
        )
    except Exception as exc:
        logger.warning("Failed to parse live fixture %d: %s", fixture_id, exc)
        return None


def fetch_today_fixtures() -> List[FixtureMeta]:
    """Fetch today's scheduled (not-started) fixtures for configured league.

    Returns fixtures with status NS (Not Started) so users can ask
    "what matches are today?" before they kick off.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    logger.info("Fetching today's scheduled fixtures for date: %s", today)

    fixtures_data = fetch_fixtures_by_date(today)

    scheduled = [
        f for f in fixtures_data
        if f.get("fixture", {}).get("status", {}).get("short") in {"NS", "TBD"}
    ]
    logger.info("Found %d scheduled matches for today", len(scheduled))

    results: List[FixtureMeta] = []
    for fixture_data in scheduled:
        fixture_id = fixture_data["fixture"]["id"]
        try:
            fixture_meta = _parse_fixture(fixture_data, events=[], match_status="NS")
            results.append(fixture_meta)
        except Exception as exc:
            logger.warning("Skipping malformed fixture %d: %s", fixture_id, exc)
            continue

    logger.info("Successfully processed %d scheduled matches for today", len(results))
    return results


def fetch_fixture_final(fixture_id: int) -> Optional[FixtureMeta]:
    """Fetch the final state of a fixture regardless of its live/FT status.

    Used by LiveMatchMonitor to do one last upsert when a match transitions
    to FT.  Unlike fetch_live_fixture, this returns the fixture even when the
    status is not in LIVE_STATUSES.

    Returns None if the fixture is not found or the request fails.
    """
    base_url = _get_base_url()

    try:
        response = requests.get(
            f"{base_url}/fixtures",
            headers=_get_headers(),
            params={"id": fixture_id},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.error("Failed to fetch final state for fixture %d: %s", fixture_id, exc)
        return None

    fixtures_data = data.get("response", [])
    if not fixtures_data:
        return None

    fixture_data = fixtures_data[0]
    status_short = fixture_data["fixture"]["status"]["short"]
    events = fetch_fixture_events(fixture_id)

    try:
        return _parse_fixture(
            fixture_data,
            events,
            is_live=False,
            match_minute=90,
            match_status=status_short,
        )
    except Exception as exc:
        logger.warning("Failed to parse final fixture %d: %s", fixture_id, exc)
        return None


def fetch_today_live_fixtures() -> List[FixtureMeta]:
    """Fetch fixtures currently in progress for today.

    Used by the batch pipeline to do an initial indexing of live matches so
    that the auto-watch mechanic in rag-api can trigger on the first query
    about an untracked game.

    Returns a list of FixtureMeta with is_live=True for each in-progress match.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    logger.info("Fetching today's live fixtures for date: %s", today)

    fixtures_data = fetch_fixtures_by_date(today)
    live_data = [
        f for f in fixtures_data
        if f.get("fixture", {}).get("status", {}).get("short") in LIVE_STATUSES
    ]
    logger.info("Found %d live fixtures for today", len(live_data))

    results: List[FixtureMeta] = []
    for fixture_data in live_data:
        fixture_id = fixture_data["fixture"]["id"]
        status_info = fixture_data["fixture"]["status"]
        events = fetch_fixture_events(fixture_id)
        try:
            meta = _parse_fixture(
                fixture_data,
                events,
                is_live=True,
                match_minute=status_info.get("elapsed"),
                match_status=status_info["short"],
            )
            results.append(meta)
        except Exception as exc:
            logger.warning("Skipping live fixture %d: %s", fixture_id, exc)

    logger.info("Successfully processed %d live fixtures for today", len(results))
    return results


def fetch_completed_matches() -> List[FixtureMeta]:
    """Main entry point: fetch recent completed matches with events.

    Looks back up to 7 days to find completed matches (status "FT"),
    stopping as soon as at least one match-day with results is found.
    This ensures the vector store is never empty on days without matches.

    Request budget: up to 7 date queries + N event queries.
    """
    now = datetime.now(timezone.utc)
    fixtures_data = []
    for days_back in range(0, 8):
        date = (now - timedelta(days=days_back)).strftime("%Y-%m-%d")
        logger.info("Fetching completed matches for date: %s", date)
        day_fixtures = fetch_fixtures_by_date(date)
        completed_on_date = [
            f for f in day_fixtures
            if f.get("fixture", {}).get("status", {}).get("short") == "FT"
        ]
        if completed_on_date:
            logger.info("Found %d completed matches on %s", len(completed_on_date), date)
            fixtures_data.extend(completed_on_date)

    # Filter to completed matches only
    completed = fixtures_data
    logger.info("Found %d completed matches out of %d total", len(completed), len(fixtures_data))

    results: List[FixtureMeta] = []

    for fixture_data in completed:
        fixture_id = fixture_data["fixture"]["id"]
        events = fetch_fixture_events(fixture_id)

        try:
            fixture_meta = _parse_fixture(fixture_data, events)
            results.append(fixture_meta)
        except Exception as exc:
            logger.warning("Skipping malformed fixture %d: %s", fixture_id, exc)
            continue

    logger.info("Successfully processed %d completed matches", len(results))
    return results
