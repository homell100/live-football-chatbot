import sys
import os
from datetime import datetime, timezone

import pytest

# Ensure the shared package and ingestion-worker src are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from match_summarizer import (
    summarize_match,
    fixture_to_article_meta,
    _format_event_time,
    _format_goal,
    _format_card,
    _format_substitution,
)
from shared.models import FixtureMeta, MatchEvent, ArticleMeta


def _make_fixture(
    fixture_id=123456,
    home_team="Manchester United",
    away_team="Liverpool",
    home_score=2,
    away_score=1,
    date=None,
    league_name="Premier League",
    events=None,
):
    """Helper to build a FixtureMeta for testing."""
    if date is None:
        date = datetime(2025, 6, 15, 15, 0, tzinfo=timezone.utc)
    if events is None:
        events = []
    return FixtureMeta(
        fixture_id=fixture_id,
        home_team=home_team,
        away_team=away_team,
        home_score=home_score,
        away_score=away_score,
        date=date,
        league_name=league_name,
        events=events,
    )


def _make_event(
    minute=25,
    extra_time=None,
    team_name="Manchester United",
    player_name="Marcus Rashford",
    assist_name=None,
    event_type="Goal",
    detail="Normal Goal",
):
    """Helper to build a MatchEvent for testing."""
    return MatchEvent(
        minute=minute,
        extra_time=extra_time,
        team_name=team_name,
        player_name=player_name,
        assist_name=assist_name,
        event_type=event_type,
        detail=detail,
    )


# ---------- Test: _format_event_time ----------

def test_format_event_time_regular():
    """Regular time formats as minute'."""
    event = _make_event(minute=45)
    assert _format_event_time(event) == "45'"


def test_format_event_time_extra():
    """Extra time formats as minute+extra'."""
    event = _make_event(minute=90, extra_time=3)
    assert _format_event_time(event) == "90+3'"


# ---------- Test: _format_goal ----------

def test_format_goal_without_assist():
    """Goal without assist formats correctly."""
    event = _make_event(minute=25, player_name="Rashford", team_name="Man Utd")
    result = _format_goal(event)
    assert "Rashford scored for Man Utd at 25'" in result
    assert "assist" not in result


def test_format_goal_with_assist():
    """Goal with assist includes assist info."""
    event = _make_event(minute=78, player_name="Salah", team_name="Liverpool", assist_name="Alexander-Arnold")
    result = _format_goal(event)
    assert "Salah scored for Liverpool at 78'" in result
    assert "assist: Alexander-Arnold" in result


# ---------- Test: _format_card ----------

def test_format_yellow_card():
    """Yellow card formats correctly."""
    event = _make_event(minute=34, player_name="Van Dijk", team_name="Liverpool", event_type="Card", detail="Yellow Card")
    result = _format_card(event)
    assert "Van Dijk (Liverpool) received a yellow card at 34'" in result


def test_format_red_card():
    """Red card formats correctly."""
    event = _make_event(minute=67, player_name="Casemiro", team_name="Man Utd", event_type="Card", detail="Red Card")
    result = _format_card(event)
    assert "Casemiro (Man Utd) received a red card at 67'" in result


# ---------- Test: _format_substitution ----------

def test_format_substitution_with_replaced_player():
    """Substitution with replaced player name."""
    event = _make_event(minute=65, player_name="Garnacho", team_name="Man Utd", assist_name="Antony", event_type="subst")
    result = _format_substitution(event)
    assert "Garnacho replaced Antony at 65' for Man Utd" in result


def test_format_substitution_without_replaced_player():
    """Substitution without replaced player name."""
    event = _make_event(minute=72, player_name="Nunez", team_name="Liverpool", event_type="subst")
    result = _format_substitution(event)
    assert "Nunez came on at 72' for Liverpool" in result


# ---------- Test: summarize_match ----------

def test_summarize_match_header():
    """Summary includes match header with teams, score, and date."""
    fixture = _make_fixture(
        home_team="Arsenal",
        away_team="Chelsea",
        home_score=3,
        away_score=2,
        date=datetime(2025, 5, 10, 15, 0, tzinfo=timezone.utc),
        league_name="Premier League",
    )
    result = summarize_match(fixture)
    assert "Premier League Match Report" in result
    assert "Arsenal 3-2 Chelsea" in result
    assert "2025-05-10" in result


def test_summarize_match_with_goals():
    """Summary includes goals section."""
    events = [
        _make_event(minute=25, player_name="Rashford", team_name="Man Utd", event_type="Goal"),
        _make_event(minute=78, player_name="Fernandes", team_name="Man Utd", event_type="Goal", assist_name="Rashford"),
    ]
    fixture = _make_fixture(events=events)
    result = summarize_match(fixture)
    assert "Goals:" in result
    assert "Rashford scored" in result
    assert "Fernandes scored" in result


def test_summarize_match_with_cards():
    """Summary includes cards section."""
    events = [
        _make_event(minute=34, player_name="Van Dijk", team_name="Liverpool", event_type="Card", detail="Yellow Card"),
    ]
    fixture = _make_fixture(events=events)
    result = summarize_match(fixture)
    assert "Cards:" in result
    assert "Van Dijk" in result
    assert "yellow card" in result


def test_summarize_match_with_substitutions():
    """Summary includes substitutions section."""
    events = [
        _make_event(minute=65, player_name="Garnacho", team_name="Man Utd", assist_name="Antony", event_type="subst"),
    ]
    fixture = _make_fixture(events=events)
    result = summarize_match(fixture)
    assert "Substitutions:" in result
    assert "Garnacho replaced Antony" in result


def test_summarize_match_home_win():
    """Summary indicates home team won."""
    fixture = _make_fixture(home_team="Arsenal", away_team="Chelsea", home_score=2, away_score=0)
    result = summarize_match(fixture)
    assert "Arsenal won the match at home" in result


def test_summarize_match_away_win():
    """Summary indicates away team won."""
    fixture = _make_fixture(home_team="Arsenal", away_team="Chelsea", home_score=0, away_score=1)
    result = summarize_match(fixture)
    assert "Chelsea won the match away" in result


def test_summarize_match_draw():
    """Summary indicates draw."""
    fixture = _make_fixture(home_score=1, away_score=1)
    result = summarize_match(fixture)
    assert "ended in a draw" in result


def test_summarize_match_events_sorted_by_time():
    """Events are sorted chronologically."""
    events = [
        _make_event(minute=78, player_name="Late Goal"),
        _make_event(minute=5, player_name="Early Goal"),
        _make_event(minute=45, player_name="First Half Goal"),
    ]
    fixture = _make_fixture(events=events)
    result = summarize_match(fixture)

    early_pos = result.find("Early Goal")
    first_half_pos = result.find("First Half Goal")
    late_pos = result.find("Late Goal")

    assert early_pos < first_half_pos < late_pos


def test_summarize_match_no_events():
    """Summary works with no events."""
    fixture = _make_fixture(events=[])
    result = summarize_match(fixture)
    assert "Premier League Match Report" in result
    assert "Goals:" not in result
    assert "Cards:" not in result
    assert "Substitutions:" not in result


# ---------- Test: fixture_to_article_meta ----------

def test_fixture_to_article_meta_title():
    """Title includes teams, score, and league."""
    fixture = _make_fixture(
        home_team="Man City",
        away_team="Tottenham",
        home_score=4,
        away_score=0,
        league_name="Premier League",
    )
    summary = "Test summary"
    result = fixture_to_article_meta(fixture, summary)

    assert result.title == "Man City 4-0 Tottenham - Premier League"


def test_fixture_to_article_meta_url():
    """URL is api-football://fixture/{id} format."""
    fixture = _make_fixture(fixture_id=999888)
    summary = "Test summary"
    result = fixture_to_article_meta(fixture, summary)

    assert result.url == "api-football://fixture/999888"


def test_fixture_to_article_meta_source():
    """Source is api-football."""
    fixture = _make_fixture()
    summary = "Test summary"
    result = fixture_to_article_meta(fixture, summary)

    assert result.source == "api-football"


def test_fixture_to_article_meta_published_at():
    """published_at is the fixture date."""
    fixture_date = datetime(2025, 6, 20, 18, 30, tzinfo=timezone.utc)
    fixture = _make_fixture(date=fixture_date)
    summary = "Test summary"
    result = fixture_to_article_meta(fixture, summary)

    assert result.published_at == fixture_date


def test_fixture_to_article_meta_content():
    """Content is the generated summary."""
    fixture = _make_fixture()
    summary = "This is the full match summary with all events."
    result = fixture_to_article_meta(fixture, summary)

    assert result.content == summary


def test_fixture_to_article_meta_description():
    """Description includes league and date."""
    fixture = _make_fixture(
        league_name="Premier League",
        date=datetime(2025, 6, 15, 15, 0, tzinfo=timezone.utc),
    )
    summary = "Test summary"
    result = fixture_to_article_meta(fixture, summary)

    assert "Premier League" in result.description
    assert "2025-06-15" in result.description


def test_fixture_to_article_meta_returns_article_meta():
    """Returns an ArticleMeta instance."""
    fixture = _make_fixture()
    summary = "Test summary"
    result = fixture_to_article_meta(fixture, summary)

    assert isinstance(result, ArticleMeta)
