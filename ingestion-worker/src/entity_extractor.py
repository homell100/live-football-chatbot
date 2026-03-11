"""Entity extraction using spaCy NER and curated football dictionaries.

Extracts teams, players, and competitions from text using:
1. A curated dictionary of ~40 major football clubs with alias normalisation
2. A curated dictionary of major football competitions with alias normalisation
3. spaCy ``en_core_web_sm`` NER for PERSON entities (players)

The spaCy model is lazy-loaded as a module-level singleton to avoid
reloading on every call.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import spacy
from spacy.language import Language

# ---------------------------------------------------------------------------
# Allow importing shared.models regardless of how the module is invoked
# ---------------------------------------------------------------------------
import os, sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from shared.models import ExtractedEntities

# ---------------------------------------------------------------------------
# Lazy-loaded spaCy singleton
# ---------------------------------------------------------------------------
_nlp: Language | None = None


def _get_nlp() -> Language:
    """Return the shared spaCy model, loading it on first call."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ---------------------------------------------------------------------------
# Curated dictionaries — alias → canonical name
# Keys are stored in **lowercase** for case-insensitive matching.
# ---------------------------------------------------------------------------

# ~40 major football clubs
TEAM_ALIASES: Dict[str, str] = {
    # England – Premier League
    "man utd": "Manchester United",
    "man united": "Manchester United",
    "manchester united": "Manchester United",
    "man city": "Manchester City",
    "manchester city": "Manchester City",
    "liverpool": "Liverpool",
    "chelsea": "Chelsea",
    "arsenal": "Arsenal",
    "tottenham": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",
    "spurs": "Tottenham Hotspur",
    "newcastle": "Newcastle United",
    "newcastle united": "Newcastle United",
    "aston villa": "Aston Villa",
    "west ham": "West Ham United",
    "west ham united": "West Ham United",
    "brighton": "Brighton & Hove Albion",
    "brighton and hove albion": "Brighton & Hove Albion",
    "everton": "Everton",
    "nottingham forest": "Nottingham Forest",
    "wolverhampton": "Wolverhampton Wanderers",
    "wolves": "Wolverhampton Wanderers",
    "crystal palace": "Crystal Palace",
    "fulham": "Fulham",
    "bournemouth": "AFC Bournemouth",
    "brentford": "Brentford",
    "leicester": "Leicester City",
    "leicester city": "Leicester City",
    "leeds": "Leeds United",
    "leeds united": "Leeds United",
    # Spain – La Liga
    "barcelona": "Barcelona",
    "barca": "Barcelona",
    "fc barcelona": "Barcelona",
    "real madrid": "Real Madrid",
    "real": "Real Madrid",
    "atletico madrid": "Atletico Madrid",
    "atletico": "Atletico Madrid",
    "sevilla": "Sevilla",
    "real sociedad": "Real Sociedad",
    "villarreal": "Villarreal",
    "real betis": "Real Betis",
    # Germany – Bundesliga
    "bayern munich": "Bayern Munich",
    "bayern": "Bayern Munich",
    "borussia dortmund": "Borussia Dortmund",
    "dortmund": "Borussia Dortmund",
    "bvb": "Borussia Dortmund",
    "rb leipzig": "RB Leipzig",
    "leipzig": "RB Leipzig",
    "bayer leverkusen": "Bayer Leverkusen",
    "leverkusen": "Bayer Leverkusen",
    # Italy – Serie A
    "juventus": "Juventus",
    "juve": "Juventus",
    "ac milan": "AC Milan",
    "milan": "AC Milan",
    "inter milan": "Inter Milan",
    "inter": "Inter Milan",
    "internazionale": "Inter Milan",
    "napoli": "Napoli",
    "roma": "AS Roma",
    "as roma": "AS Roma",
    "lazio": "Lazio",
    # France – Ligue 1
    "psg": "Paris Saint-Germain",
    "paris saint-germain": "Paris Saint-Germain",
    "paris saint germain": "Paris Saint-Germain",
    "marseille": "Olympique de Marseille",
    "olympique de marseille": "Olympique de Marseille",
    "lyon": "Olympique Lyonnais",
    "olympique lyonnais": "Olympique Lyonnais",
    "monaco": "AS Monaco",
    "as monaco": "AS Monaco",
    # Portugal
    "benfica": "Benfica",
    "porto": "FC Porto",
    "fc porto": "FC Porto",
    "sporting": "Sporting CP",
    "sporting cp": "Sporting CP",
    # Netherlands
    "ajax": "Ajax",
    "psv": "PSV Eindhoven",
    "psv eindhoven": "PSV Eindhoven",
    "feyenoord": "Feyenoord",
    # Others
    "celtic": "Celtic",
    "rangers": "Rangers",
    "galatasaray": "Galatasaray",
    "fenerbahce": "Fenerbahce",
}

# Major football competitions
COMPETITION_ALIASES: Dict[str, str] = {
    "premier league": "Premier League",
    "epl": "Premier League",
    "english premier league": "Premier League",
    "champions league": "UEFA Champions League",
    "ucl": "UEFA Champions League",
    "uefa champions league": "UEFA Champions League",
    "europa league": "Europa League",
    "uefa europa league": "Europa League",
    "conference league": "Conference League",
    "uefa conference league": "Conference League",
    "la liga": "La Liga",
    "serie a": "Serie A",
    "bundesliga": "Bundesliga",
    "ligue 1": "Ligue 1",
    "fa cup": "FA Cup",
    "league cup": "League Cup",
    "carabao cup": "League Cup",
    "efl cup": "League Cup",
    "world cup": "World Cup",
    "fifa world cup": "World Cup",
    "euro": "Euro",
    "european championship": "Euro",
    "copa america": "Copa America",
    "copa américa": "Copa America",
    "copa del rey": "Copa del Rey",
    "dfb-pokal": "DFB-Pokal",
    "coppa italia": "Coppa Italia",
    "coupe de france": "Coupe de France",
    "super cup": "Super Cup",
    "uefa super cup": "UEFA Super Cup",
    "community shield": "Community Shield",
    "club world cup": "Club World Cup",
    "nations league": "Nations League",
    "uefa nations league": "Nations League",
    "africa cup of nations": "Africa Cup of Nations",
    "afcon": "Africa Cup of Nations",
    "eredivisie": "Eredivisie",
    "primeira liga": "Primeira Liga",
    "liga mx": "Liga MX",
    "mls": "MLS",
    "major league soccer": "MLS",
    "j-league": "J-League",
    "saudi pro league": "Saudi Pro League",
}

# ---------------------------------------------------------------------------
# Pre-compile lookup structures for efficient matching
# ---------------------------------------------------------------------------

def _build_sorted_keys(aliases: Dict[str, str]) -> List[str]:
    """Return alias keys sorted longest-first (greedy matching)."""
    return sorted(aliases.keys(), key=len, reverse=True)


_TEAM_KEYS: List[str] = _build_sorted_keys(TEAM_ALIASES)
_COMP_KEYS: List[str] = _build_sorted_keys(COMPETITION_ALIASES)


def _build_pattern(keys: List[str]) -> re.Pattern[str]:
    """Build a single compiled regex that matches any of the given keys.

    Word boundaries (``\\b``) ensure partial words are not matched.
    The pattern is case-insensitive.
    """
    escaped = [re.escape(k) for k in keys]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


_TEAM_PATTERN: re.Pattern[str] = _build_pattern(_TEAM_KEYS)
_COMP_PATTERN: re.Pattern[str] = _build_pattern(_COMP_KEYS)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_entities(text: str) -> ExtractedEntities:
    """Extract football entities from *text*.

    Returns an :class:`ExtractedEntities` instance with deduplicated lists
    of teams, players, and competitions.
    """
    if not text or not text.strip():
        return ExtractedEntities()

    teams = _extract_from_dict(text, _TEAM_PATTERN, TEAM_ALIASES)
    competitions = _extract_from_dict(text, _COMP_PATTERN, COMPETITION_ALIASES)
    players = _extract_players(text, teams, competitions)

    return ExtractedEntities(
        teams=sorted(teams),
        players=sorted(players),
        competitions=sorted(competitions),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_from_dict(
    text: str,
    pattern: re.Pattern[str],
    aliases: Dict[str, str],
) -> List[str]:
    """Find all dictionary matches in *text* and return canonical names (deduped)."""
    seen: set[str] = set()
    results: List[str] = []
    for match in pattern.finditer(text):
        canonical = aliases[match.group(0).lower()]
        if canonical not in seen:
            seen.add(canonical)
            results.append(canonical)
    return results


def _extract_players(
    text: str,
    teams: List[str],
    competitions: List[str],
) -> List[str]:
    """Use spaCy NER to extract PERSON entities as player names.

    Entities that overlap with already-detected team or competition names
    are excluded to avoid false positives.
    """
    nlp = _get_nlp()
    doc = nlp(text)

    # Build a set of known non-player strings for filtering
    non_players: set[str] = set()
    for name in teams:
        non_players.add(name.lower())
    for name in competitions:
        non_players.add(name.lower())
    # Also add all alias keys to filter out partial matches
    for key in TEAM_ALIASES:
        non_players.add(key)
    for key in COMPETITION_ALIASES:
        non_players.add(key)

    seen: set[str] = set()
    results: List[str] = []
    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        name = ent.text.strip()
        if not name:
            continue
        if name.lower() in non_players:
            continue
        if name not in seen:
            seen.add(name)
            results.append(name)

    return results
