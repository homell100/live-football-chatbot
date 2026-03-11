import sys
import os
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

import pytest

# Ensure the shared package and ingestion-worker src are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixtures_fetcher import (
    fetch_fixtures_by_date,
    fetch_fixture_events,
    fetch_completed_matches,
    _get_current_season,
)
from shared.models import FixtureMeta, MatchEvent


def _make_fixture_response(
    fixture_id=123456,
    home_team="Manchester United",
    away_team="Liverpool",
    home_score=2,
    away_score=1,
    date="2025-06-01T15:00:00+00:00",
    status_short="FT",
    league_name="Premier League",
):
    """Helper to build a single fixture dict matching api-football shape."""
    return {
        "fixture": {
            "id": fixture_id,
            "date": date,
            "status": {"short": status_short},
        },
        "teams": {
            "home": {"name": home_team},
            "away": {"name": away_team},
        },
        "goals": {
            "home": home_score,
            "away": away_score,
        },
        "league": {
            "name": league_name,
        },
    }


def _make_event_response(
    elapsed=25,
    extra=None,
    team_name="Manchester United",
    player_name="Marcus Rashford",
    assist_name=None,
    event_type="Goal",
    detail="Normal Goal",
):
    """Helper to build a single event dict matching api-football shape."""
    return {
        "time": {
            "elapsed": elapsed,
            "extra": extra,
        },
        "team": {"name": team_name},
        "player": {"name": player_name},
        "assist": {"name": assist_name} if assist_name else {},
        "type": event_type,
        "detail": detail,
    }


def _mock_response(response_data, status_code=200):
    """Create a mock requests.Response returning given response data."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    resp.json.return_value = {"response": response_data}
    return resp


# ---------- Test: _get_current_season ----------

@patch("fixtures_fetcher.datetime")
def test_current_season_after_august(mock_datetime):
    """After August, season year is current year."""
    mock_now = MagicMock()
    mock_now.month = 10
    mock_now.year = 2025
    mock_datetime.now.return_value = mock_now
    mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)

    season = _get_current_season()

    assert season == 2025


@patch("fixtures_fetcher.datetime")
def test_current_season_before_august(mock_datetime):
    """Before August, season year is previous year."""
    mock_now = MagicMock()
    mock_now.month = 3
    mock_now.year = 2025
    mock_datetime.now.return_value = mock_now
    mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)

    season = _get_current_season()

    assert season == 2024


# ---------- Test: fetch_fixtures_by_date ----------

@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_fixtures_returns_list(mock_config, mock_get):
    """fetch_fixtures_by_date returns list of fixture dicts."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    fixtures = [
        _make_fixture_response(fixture_id=1),
        _make_fixture_response(fixture_id=2),
    ]
    mock_get.return_value = _mock_response(fixtures)

    result = fetch_fixtures_by_date("2025-06-01")

    assert len(result) == 2
    assert result[0]["fixture"]["id"] == 1
    assert result[1]["fixture"]["id"] == 2


@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_fixtures_correct_headers(mock_config, mock_get):
    """fetch_fixtures_by_date sends correct API key in headers."""
    mock_config.return_value.api_football_key = "my-api-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    mock_get.return_value = _mock_response([])

    fetch_fixtures_by_date("2025-06-01")

    mock_get.assert_called_once()
    call_kwargs = mock_get.call_args[1]
    assert call_kwargs["headers"]["x-apisports-key"] == "my-api-key"


@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_fixtures_correct_params(mock_config, mock_get):
    """fetch_fixtures_by_date sends correct query parameters."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    mock_get.return_value = _mock_response([])

    fetch_fixtures_by_date("2025-06-15")

    call_kwargs = mock_get.call_args[1]
    assert call_kwargs["params"]["date"] == "2025-06-15"
    assert call_kwargs["params"]["league"] == 39


@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_fixtures_http_error_returns_empty(mock_config, mock_get):
    """On HTTP error, return an empty list."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    mock_get.return_value = _mock_response([], status_code=500)

    result = fetch_fixtures_by_date("2025-06-01")

    assert result == []


# ---------- Test: fetch_fixture_events ----------

@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_events_returns_match_events(mock_config, mock_get):
    """fetch_fixture_events returns list of MatchEvent objects."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    events = [
        _make_event_response(elapsed=25, player_name="Rashford", event_type="Goal"),
        _make_event_response(elapsed=45, player_name="Salah", event_type="Goal"),
    ]
    mock_get.return_value = _mock_response(events)

    result = fetch_fixture_events(123456)

    assert len(result) == 2
    assert all(isinstance(e, MatchEvent) for e in result)
    assert result[0].player_name == "Rashford"
    assert result[1].player_name == "Salah"


@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_events_parses_all_fields(mock_config, mock_get):
    """All event fields are correctly parsed."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    events = [
        _make_event_response(
            elapsed=78,
            extra=2,
            team_name="Liverpool",
            player_name="Mohamed Salah",
            assist_name="Trent Alexander-Arnold",
            event_type="Goal",
            detail="Normal Goal",
        ),
    ]
    mock_get.return_value = _mock_response(events)

    result = fetch_fixture_events(123456)

    assert len(result) == 1
    event = result[0]
    assert event.minute == 78
    assert event.extra_time == 2
    assert event.team_name == "Liverpool"
    assert event.player_name == "Mohamed Salah"
    assert event.assist_name == "Trent Alexander-Arnold"
    assert event.event_type == "Goal"
    assert event.detail == "Normal Goal"


@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_events_handles_null_player(mock_config, mock_get):
    """Events with null player name use 'Unknown'."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    events = [{"time": {"elapsed": 30}, "team": {"name": "Team A"}, "player": {"name": None}, "type": "Card", "detail": "Yellow Card"}]
    mock_get.return_value = _mock_response(events)

    result = fetch_fixture_events(123456)

    assert len(result) == 1
    assert result[0].player_name == "Unknown"


@patch("fixtures_fetcher.requests.get")
@patch("fixtures_fetcher.get_config")
def test_fetch_events_http_error_returns_empty(mock_config, mock_get):
    """On HTTP error, return an empty list."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_get.return_value = _mock_response([], status_code=500)

    result = fetch_fixture_events(123456)

    assert result == []


# ---------- Test: fetch_completed_matches ----------

@patch("fixtures_fetcher.fetch_fixture_events")
@patch("fixtures_fetcher.fetch_fixtures_by_date")
@patch("fixtures_fetcher.get_config")
def test_fetch_completed_matches_filters_finished(mock_config, mock_fetch_fixtures, mock_fetch_events):
    """Only completed matches (status FT) are returned."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    fixtures = [
        _make_fixture_response(fixture_id=1, status_short="FT"),
        _make_fixture_response(fixture_id=2, status_short="NS"),  # Not started
        _make_fixture_response(fixture_id=3, status_short="FT"),
        _make_fixture_response(fixture_id=4, status_short="LIVE"),
    ]
    mock_fetch_fixtures.return_value = fixtures
    mock_fetch_events.return_value = []

    result = fetch_completed_matches()

    assert len(result) == 2
    assert all(isinstance(f, FixtureMeta) for f in result)


@patch("fixtures_fetcher.fetch_fixture_events")
@patch("fixtures_fetcher.fetch_fixtures_by_date")
@patch("fixtures_fetcher.get_config")
def test_fetch_completed_matches_includes_events(mock_config, mock_fetch_fixtures, mock_fetch_events):
    """Completed matches include their events."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    fixtures = [_make_fixture_response(fixture_id=123, status_short="FT")]
    mock_fetch_fixtures.return_value = fixtures
    mock_fetch_events.return_value = [
        MatchEvent(minute=25, team_name="Man Utd", player_name="Rashford", event_type="Goal", detail="Normal Goal"),
    ]

    result = fetch_completed_matches()

    assert len(result) == 1
    assert len(result[0].events) == 1
    assert result[0].events[0].player_name == "Rashford"


@patch("fixtures_fetcher.fetch_fixture_events")
@patch("fixtures_fetcher.fetch_fixtures_by_date")
@patch("fixtures_fetcher.get_config")
def test_fetch_completed_matches_parses_fixture_meta(mock_config, mock_fetch_fixtures, mock_fetch_events):
    """FixtureMeta fields are correctly populated."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    fixtures = [
        _make_fixture_response(
            fixture_id=999,
            home_team="Arsenal",
            away_team="Chelsea",
            home_score=3,
            away_score=2,
            date="2025-06-15T17:30:00+00:00",
            league_name="Premier League",
            status_short="FT",
        )
    ]
    mock_fetch_fixtures.return_value = fixtures
    mock_fetch_events.return_value = []

    result = fetch_completed_matches()

    assert len(result) == 1
    fixture = result[0]
    assert fixture.fixture_id == 999
    assert fixture.home_team == "Arsenal"
    assert fixture.away_team == "Chelsea"
    assert fixture.home_score == 3
    assert fixture.away_score == 2
    assert fixture.league_name == "Premier League"
    assert fixture.date == datetime(2025, 6, 15, 17, 30, tzinfo=timezone.utc)


@patch("fixtures_fetcher.fetch_fixture_events")
@patch("fixtures_fetcher.fetch_fixtures_by_date")
@patch("fixtures_fetcher.get_config")
def test_fetch_completed_matches_empty_response(mock_config, mock_fetch_fixtures, mock_fetch_events):
    """No matches returns empty list."""
    mock_config.return_value.api_football_key = "test-key"
    mock_config.return_value.api_football_host = "v3.football.api-sports.io"
    mock_config.return_value.api_football_league_id = 39
    mock_fetch_fixtures.return_value = []
    mock_fetch_events.return_value = []

    result = fetch_completed_matches()

    assert result == []
