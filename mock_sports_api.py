"""
mock_sports_api.py — Stateful API-Football mock server for local testing.

Live fixtures (loop indefinitely — real-time durations):
  Fixture 999999 — Arsenal vs Chelsea    (5-minute game, 15 s reset delay)
  Fixture 999998 — Liverpool vs Man City (2-minute game, 15 s reset delay)

Historical fixtures (always FT, all events immediately visible):
  Fixture 999997 — Arsenal 3-1 Man United       (2026-03-08)
  Fixture 999996 — Chelsea 0-2 Liverpool        (2026-03-07)
  Fixture 999995 — Manchester City 4-1 Chelsea  (2026-03-06)
  Fixture 999994 — Liverpool 1-1 Arsenal        (2026-03-05)

Date filtering:
  GET /fixtures?date=YYYY-MM-DD  returns fixtures whose date matches.
  GET /fixtures?id=N             returns that specific fixture.
  GET /fixtures/events?fixture=N returns all events for that fixture.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from fastapi import FastAPI, Query, Request

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class FixtureScenario:
    """A live fixture whose state progresses over real time and then loops."""
    fixture_id: int
    home_team: str
    away_team: str
    league_name: str
    fixture_date: str          # ISO datetime, e.g. "2026-03-09T12:00:00"
    first_half_real: int       # seconds until HT
    half_time_real: int        # seconds until 2H
    second_half_real: int      # seconds until FT
    event_reveal_interval: int # seconds between event reveals
    reset_delay_seconds: int   # seconds after FT before game loops
    pre_start_delay_seconds: int = 0  # seconds to stay in NS before kickoff
    scripted_events: List[dict] = field(default_factory=list)

    @property
    def date_str(self) -> str:
        return self.fixture_date[:10]

    @property
    def total_duration_minutes(self) -> int:
        """Real-time duration of one full game cycle, in whole minutes."""
        return self.second_half_real // 60


@dataclass
class HistoricalFixture:
    """A completed fixture — always FT, all events immediately visible."""
    fixture_id: int
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    league_name: str
    fixture_date: str   # ISO datetime, e.g. "2026-03-08T15:00:00"
    events: List[dict] = field(default_factory=list)

    @property
    def date_str(self) -> str:
        return self.fixture_date[:10]

    def to_fixture_object(self) -> dict:
        return {
            "fixture": {
                "id": self.fixture_id,
                "date": self.fixture_date,
                "status": {"short": "FT", "elapsed": None},
            },
            "teams": {
                "home": {"name": self.home_team},
                "away": {"name": self.away_team},
            },
            "goals": {"home": self.home_score, "away": self.away_score},
            "league": {"name": self.league_name},
            "mock_meta": {
                "total_duration_minutes": None,
                "time_remaining_minutes": 0,
            },
        }


# ---------------------------------------------------------------------------
# Live fixture definitions
# ---------------------------------------------------------------------------

FIXTURE_999999 = FixtureScenario(
    fixture_id=999999,
    home_team="Arsenal",
    away_team="Chelsea",
    league_name="Premier League",
    fixture_date="2026-03-09T12:00:00",
    first_half_real=150,
    half_time_real=180,
    second_half_real=300,
    event_reveal_interval=30,
    reset_delay_seconds=15,
    scripted_events=[
        {"time": {"elapsed": 12, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Bukayo Saka"}, "assist": {"name": "Martin Odegaard"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 33, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Cole Palmer"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
        {"time": {"elapsed": 38, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Kai Havertz"}, "assist": {"name": "Bukayo Saka"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 55, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Nicolas Jackson"}, "assist": {"name": "Reece James"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 67, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Mykhailo Mudryk"}, "assist": {"name": None}, "type": "subst", "detail": "Substitution 1"},
        {"time": {"elapsed": 78, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Cole Palmer"}, "assist": {"name": "Mudryk"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 85, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Ben White"}, "assist": {"name": None}, "type": "Card", "detail": "Red Card"},
    ],
)

FIXTURE_999998 = FixtureScenario(
    fixture_id=999998,
    home_team="Liverpool",
    away_team="Manchester City",
    league_name="Premier League",
    fixture_date="2026-03-09T14:00:00",
    first_half_real=60,
    half_time_real=90,
    second_half_real=120,
    event_reveal_interval=20,
    reset_delay_seconds=15,
    scripted_events=[
        {"time": {"elapsed": 22, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Mohamed Salah"}, "assist": {"name": "Trent Alexander-Arnold"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 34, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Rodri"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
        {"time": {"elapsed": 45, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Erling Haaland"}, "assist": {"name": "Kevin De Bruyne"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 58, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Trent Alexander-Arnold"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
        {"time": {"elapsed": 63, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Phil Foden"}, "assist": {"name": "Erling Haaland"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 71, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Luis Diaz"}, "assist": {"name": "Mohamed Salah"}, "type": "Goal", "detail": "Normal Goal"},
        {"time": {"elapsed": 80, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Kevin De Bruyne"}, "assist": {"name": None}, "type": "subst", "detail": "Substitution 1"},
        {"time": {"elapsed": 88, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Darwin Nunez"}, "assist": {"name": "Luis Diaz"}, "type": "Goal", "detail": "Normal Goal"},
    ],
)

LIVE_FIXTURES: Dict[int, FixtureScenario] = {
    f.fixture_id: f for f in [FIXTURE_999999, FIXTURE_999998]
}

# ---------------------------------------------------------------------------
# Historical fixture definitions
# ---------------------------------------------------------------------------

HISTORICAL_FIXTURES: Dict[int, HistoricalFixture] = {
    h.fixture_id: h for h in [
        HistoricalFixture(
            fixture_id=999997,
            home_team="Arsenal",
            away_team="Manchester United",
            home_score=3,
            away_score=1,
            league_name="Premier League",
            fixture_date="2026-03-08T15:00:00",
            events=[
                {"time": {"elapsed": 8,  "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Bukayo Saka"}, "assist": {"name": "Gabriel Martinelli"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 27, "extra": None}, "team": {"name": "Manchester United"}, "player": {"name": "Bruno Fernandes"}, "assist": {"name": "Rasmus Hojlund"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 34, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Kai Havertz"}, "assist": {"name": "Bukayo Saka"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 55, "extra": None}, "team": {"name": "Manchester United"}, "player": {"name": "Marcus Rashford"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
                {"time": {"elapsed": 72, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Leandro Trossard"}, "assist": {"name": "Martin Odegaard"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 89, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Gabriel Magalhaes"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
            ],
        ),
        HistoricalFixture(
            fixture_id=999996,
            home_team="Chelsea",
            away_team="Liverpool",
            home_score=0,
            away_score=2,
            league_name="Premier League",
            fixture_date="2026-03-07T17:30:00",
            events=[
                {"time": {"elapsed": 19, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Mohamed Salah"}, "assist": {"name": "Andrew Robertson"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 41, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Enzo Fernandez"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
                {"time": {"elapsed": 63, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Darwin Nunez"}, "assist": {"name": "Luis Diaz"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 77, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Noni Madueke"}, "assist": {"name": None}, "type": "subst", "detail": "Substitution 1"},
                {"time": {"elapsed": 88, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Cole Palmer"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
            ],
        ),
        HistoricalFixture(
            fixture_id=999995,
            home_team="Manchester City",
            away_team="Chelsea",
            home_score=4,
            away_score=1,
            league_name="Premier League",
            fixture_date="2026-03-06T20:00:00",
            events=[
                {"time": {"elapsed": 11, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Erling Haaland"}, "assist": {"name": "Kevin De Bruyne"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 29, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Phil Foden"}, "assist": {"name": "Erling Haaland"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 44, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Nicolas Jackson"}, "assist": {"name": "Cole Palmer"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 58, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Kevin De Bruyne"}, "assist": {"name": "Phil Foden"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 74, "extra": None}, "team": {"name": "Chelsea"}, "player": {"name": "Reece James"}, "assist": {"name": None}, "type": "Card", "detail": "Red Card"},
                {"time": {"elapsed": 83, "extra": None}, "team": {"name": "Manchester City"}, "player": {"name": "Erling Haaland"}, "assist": {"name": "Bernardo Silva"}, "type": "Goal", "detail": "Normal Goal"},
            ],
        ),
        HistoricalFixture(
            fixture_id=999994,
            home_team="Liverpool",
            away_team="Arsenal",
            home_score=1,
            away_score=1,
            league_name="Premier League",
            fixture_date="2026-03-05T12:30:00",
            events=[
                {"time": {"elapsed": 35, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Cody Gakpo"}, "assist": {"name": "Trent Alexander-Arnold"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 47, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Gabriel Martinelli"}, "assist": {"name": "Declan Rice"}, "type": "Goal", "detail": "Normal Goal"},
                {"time": {"elapsed": 61, "extra": None}, "team": {"name": "Arsenal"}, "player": {"name": "Bukayo Saka"}, "assist": {"name": None}, "type": "Card", "detail": "Yellow Card"},
                {"time": {"elapsed": 78, "extra": None}, "team": {"name": "Liverpool"}, "player": {"name": "Harvey Elliott"}, "assist": {"name": None}, "type": "subst", "detail": "Substitution 1"},
            ],
        ),
    ]
}

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="API-Football Mock", version="1.0.0")

# Per-fixture game start times (reset on each loop).
# Fixtures with pre_start_delay_seconds > 0 get a future start time so that
# elapsed is negative during the NS phase before kickoff.
_game_start_times: Dict[int, float] = {
    fid: time.time() + scenario.pre_start_delay_seconds
    for fid, scenario in LIVE_FIXTURES.items()
}
# Loop counter per fixture (for diagnostics)
_loop_counts: Dict[int, int] = {fid: 0 for fid in LIVE_FIXTURES}


# ---------------------------------------------------------------------------
# Live fixture state helpers
# ---------------------------------------------------------------------------

def _fixture_elapsed(scenario: FixtureScenario) -> float:
    """Seconds elapsed since this fixture's current game cycle started."""
    return time.time() - _game_start_times[scenario.fixture_id]


def _maybe_loop(scenario: FixtureScenario) -> None:
    """Reset the game if it has been in FT long enough (looping mode)."""
    elapsed = _fixture_elapsed(scenario)
    loop_threshold = scenario.second_half_real + scenario.reset_delay_seconds
    if elapsed >= loop_threshold:
        _game_start_times[scenario.fixture_id] = time.time()
        _loop_counts[scenario.fixture_id] += 1
        logger.info(
            "Fixture %d restarted (loop #%d)",
            scenario.fixture_id,
            _loop_counts[scenario.fixture_id],
        )


def _get_match_state(scenario: FixtureScenario) -> dict:
    _maybe_loop(scenario)
    elapsed = _fixture_elapsed(scenario)
    if elapsed < 0:
        return {"status": "NS", "minute": 0}
    if elapsed < scenario.first_half_real:
        status = "1H"
        minute = max(1, int(elapsed / scenario.first_half_real * 45))
    elif elapsed < scenario.half_time_real:
        status = "HT"
        minute = 45
    elif elapsed < scenario.second_half_real:
        status = "2H"
        second_elapsed = elapsed - scenario.half_time_real
        second_duration = scenario.second_half_real - scenario.half_time_real
        minute = 45 + max(1, int(second_elapsed / second_duration * 45))
    else:
        status = "FT"
        minute = 90
    return {"status": status, "minute": minute}


def _visible_events(scenario: FixtureScenario) -> list:
    _maybe_loop(scenario)
    elapsed = _fixture_elapsed(scenario)
    if elapsed < 0:
        return []
    n = min(len(scenario.scripted_events), int(elapsed / scenario.event_reveal_interval))
    return scenario.scripted_events[:n]


def _current_score(scenario: FixtureScenario) -> dict:
    home, away = 0, 0
    for evt in _visible_events(scenario):
        if evt["type"] == "Goal":
            if evt["team"]["name"] == scenario.home_team:
                home += 1
            else:
                away += 1
    return {"home": home, "away": away}


def _build_live_fixture_object(scenario: FixtureScenario) -> dict:
    state = _get_match_state(scenario)
    score = _current_score(scenario)
    elapsed = _fixture_elapsed(scenario)
    time_remaining_seconds = max(0.0, scenario.second_half_real - elapsed)
    import math
    from datetime import datetime as _dt
    time_remaining_minutes = math.ceil(time_remaining_seconds / 60) if state["status"] != "FT" else 0
    # Use today's date so date-filtered queries always find active live fixtures
    today_prefix = _dt.now().strftime("%Y-%m-%d")
    fixture_date_today = f"{today_prefix}T{scenario.fixture_date[11:]}"
    return {
        "fixture": {
            "id": scenario.fixture_id,
            "date": fixture_date_today,
            "status": {
                "short": state["status"],
                "elapsed": state["minute"] if state["status"] != "FT" else None,
            },
        },
        "teams": {
            "home": {"name": scenario.home_team},
            "away": {"name": scenario.away_team},
        },
        "goals": {"home": score["home"], "away": score["away"]},
        "league": {"name": scenario.league_name},
        "mock_meta": {
            "total_duration_minutes": scenario.total_duration_minutes,
            "time_remaining_minutes": time_remaining_minutes,
        },
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/fixtures")
def get_fixtures(
    request: Request,
    date: Optional[str] = Query(None),
    league: Optional[int] = Query(None),
    season: Optional[int] = Query(None),
    id: Optional[int] = Query(None),
):
    api_key = request.headers.get("x-apisports-key", "<none>")
    logger.info("GET /fixtures | date=%s id=%s key=%s…", date, id, api_key[:6] if len(api_key) >= 6 else api_key)

    # Pattern 2: lookup by specific fixture id (live or historical)
    if id is not None:
        if id in LIVE_FIXTURES:
            return {"response": [_build_live_fixture_object(LIVE_FIXTURES[id])]}
        if id in HISTORICAL_FIXTURES:
            return {"response": [HISTORICAL_FIXTURES[id].to_fixture_object()]}
        return {"response": []}

    # Pattern 1: lookup by date
    response = []
    if date:
        from datetime import datetime as _dt2
        today_date = _dt2.now().strftime("%Y-%m-%d")
        for scenario in LIVE_FIXTURES.values():
            # Live fixtures are always "today" — include them whenever today is requested
            if scenario.date_str == date or date == today_date:
                response.append(_build_live_fixture_object(scenario))
        for hist in HISTORICAL_FIXTURES.values():
            if hist.date_str == date:
                response.append(hist.to_fixture_object())
    else:
        # No date filter — return everything
        response = [_build_live_fixture_object(s) for s in LIVE_FIXTURES.values()]
        response += [h.to_fixture_object() for h in HISTORICAL_FIXTURES.values()]

    return {"response": response}


@app.get("/fixtures/events")
def get_fixture_events(
    request: Request,
    fixture: Optional[int] = Query(None),
):
    api_key = request.headers.get("x-apisports-key", "<none>")
    logger.info("GET /fixtures/events | fixture=%s key=%s…", fixture, api_key[:6] if len(api_key) >= 6 else api_key)

    if fixture in LIVE_FIXTURES:
        scenario = LIVE_FIXTURES[fixture]
        events = _visible_events(scenario)
        logger.info(
            "Returning %d/%d events (elapsed=%.1fs)",
            len(events),
            len(scenario.scripted_events),
            _fixture_elapsed(scenario),
        )
        return {"response": events}

    if fixture in HISTORICAL_FIXTURES:
        events = HISTORICAL_FIXTURES[fixture].events
        logger.info("Returning all %d events for historical fixture %d", len(events), fixture)
        return {"response": events}

    return {"response": []}


# ---------------------------------------------------------------------------
# Status endpoint
# ---------------------------------------------------------------------------

@app.get("/_mock/status")
def mock_status():
    result = {"live": {}, "historical": {}}
    for fid, scenario in LIVE_FIXTURES.items():
        state = _get_match_state(scenario)
        score = _current_score(scenario)
        events = _visible_events(scenario)
        elapsed = _fixture_elapsed(scenario)
        time_remaining = max(0.0, scenario.second_half_real - elapsed)
        result["live"][fid] = {
            "match": f"{scenario.home_team} vs {scenario.away_team}",
            "status": state["status"],
            "minute": state["minute"],
            "score": f"{score['home']}–{score['away']}" if state["status"] != "NS" else "not started",
            "pre_start_delay_seconds": scenario.pre_start_delay_seconds,
            "events_visible": len(events),
            "elapsed_seconds": round(elapsed, 1),
            "seconds_until_ft": round(time_remaining, 1),
            "total_duration_minutes": scenario.total_duration_minutes,
            "loop_count": _loop_counts[fid],
        }
    for fid, hist in HISTORICAL_FIXTURES.items():
        result["historical"][fid] = {
            "match": f"{hist.home_team} vs {hist.away_team}",
            "date": hist.date_str,
            "score": f"{hist.home_score}–{hist.away_score}",
        }
    return result
