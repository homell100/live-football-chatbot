"""Tests for entity_extractor module — TDD Step 1.

These tests define the expected behaviour of extract_entities()
before any implementation exists.
"""

import sys, os

# ---------------------------------------------------------------------------
# Path setup so that both `shared` and `ingestion-worker/src` are importable
# when running from the repo root with:
#   python -m pytest ingestion-worker/tests/test_entity_extractor.py
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INGESTION_SRC = os.path.join(REPO_ROOT, "ingestion-worker", "src")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if INGESTION_SRC not in sys.path:
    sys.path.insert(0, INGESTION_SRC)

import pytest
from shared.models import ExtractedEntities
from entity_extractor import extract_entities


# ── Team detection ─────────────────────────────────────────────────────────

class TestTeamDetection:
    """Dictionary-based team detection."""

    def test_known_teams_detected(self):
        result = extract_entities("Arsenal beat Chelsea 2-1 at the Emirates.")
        assert "Arsenal" in result.teams
        assert "Chelsea" in result.teams

    def test_multiple_teams_in_same_sentence(self):
        result = extract_entities("Liverpool defeated Barcelona in a thrilling match.")
        assert "Liverpool" in result.teams
        assert "Barcelona" in result.teams

    def test_team_not_duplicated(self):
        result = extract_entities("Arsenal scored first and then Arsenal scored again.")
        assert result.teams.count("Arsenal") == 1

    def test_teams_from_different_leagues(self):
        result = extract_entities(
            "Bayern Munich will face PSG in the semifinal, "
            "while Juventus takes on AC Milan."
        )
        assert "Bayern Munich" in result.teams
        assert "Paris Saint-Germain" in result.teams  # "PSG" normalised
        assert "Juventus" in result.teams
        assert "AC Milan" in result.teams


# ── Alias normalisation ───────────────────────────────────────────────────

class TestAliasNormalisation:
    """Aliases must resolve to their canonical name."""

    def test_man_utd_normalised(self):
        result = extract_entities("Man Utd signed a new striker.")
        assert "Manchester United" in result.teams
        assert "Man Utd" not in result.teams

    def test_man_united_normalised(self):
        result = extract_entities("Man United are top of the league.")
        assert "Manchester United" in result.teams

    def test_man_city_normalised(self):
        result = extract_entities("Man City won the title again.")
        assert "Manchester City" in result.teams

    def test_barca_normalised(self):
        result = extract_entities("Barca drew with Real Madrid.")
        assert "Barcelona" in result.teams
        assert "Real Madrid" in result.teams

    def test_fc_barcelona_normalised(self):
        result = extract_entities("FC Barcelona announced a new coach.")
        assert "Barcelona" in result.teams

    def test_real_normalised(self):
        result = extract_entities("Real are the favourites to win.")
        assert "Real Madrid" in result.teams

    def test_bayern_normalised(self):
        result = extract_entities("Bayern crushed the opposition 5-0.")
        assert "Bayern Munich" in result.teams

    def test_juve_normalised(self):
        result = extract_entities("Juve qualified for the next round.")
        assert "Juventus" in result.teams

    def test_spurs_normalised(self):
        result = extract_entities("Spurs lost at home last night.")
        assert "Tottenham Hotspur" in result.teams

    def test_tottenham_normalised(self):
        result = extract_entities("Tottenham are rebuilding their squad.")
        assert "Tottenham Hotspur" in result.teams


# ── Case-insensitive matching ─────────────────────────────────────────────

class TestCaseInsensitive:
    """Dictionary lookups must be case-insensitive."""

    def test_lowercase_alias(self):
        result = extract_entities("man utd won the match convincingly.")
        assert "Manchester United" in result.teams

    def test_uppercase_alias(self):
        result = extract_entities("MAN UTD WON THE MATCH CONVINCINGLY.")
        assert "Manchester United" in result.teams

    def test_mixed_case_competition(self):
        result = extract_entities("The champions league final is tomorrow.")
        assert "UEFA Champions League" in result.competitions


# ── Player detection (spaCy NER) ──────────────────────────────────────────

class TestPlayerDetection:
    """PERSON entities from spaCy NER should land in `players`."""

    def test_player_detected(self):
        result = extract_entities("Harry Kane scored a stunning goal from outside the box.")
        assert "Harry Kane" in result.players

    def test_multiple_players(self):
        # Use names the small spaCy model reliably detects as PERSON
        result = extract_entities(
            "David Beckham and Cristiano Ronaldo both scored in the final."
        )
        has_beckham = any("Beckham" in p for p in result.players)
        has_ronaldo = any("Ronaldo" in p for p in result.players)
        assert has_beckham, f"Expected Beckham in players, got {result.players}"
        assert has_ronaldo, f"Expected Ronaldo in players, got {result.players}"

    def test_player_not_duplicated(self):
        result = extract_entities(
            "Harry Kane scored first. Later Harry Kane scored again."
        )
        # Count occurrences of any entry containing "Kane"
        kane_count = sum(1 for p in result.players if "Kane" in p)
        assert kane_count == 1, f"Expected 1 Kane entry, got {kane_count} in {result.players}"


# ── Competition detection ─────────────────────────────────────────────────

class TestCompetitionDetection:
    """Known competitions must be detected and normalised."""

    def test_champions_league(self):
        result = extract_entities("They won the Champions League last year.")
        assert "UEFA Champions League" in result.competitions

    def test_ucl_alias(self):
        result = extract_entities("The UCL draw was exciting.")
        assert "UEFA Champions League" in result.competitions

    def test_premier_league(self):
        result = extract_entities("The Premier League season starts in August.")
        assert "Premier League" in result.competitions

    def test_epl_alias(self):
        result = extract_entities("EPL clubs spend the most money.")
        assert "Premier League" in result.competitions

    def test_la_liga(self):
        result = extract_entities("La Liga has some of the best teams.")
        assert "La Liga" in result.competitions

    def test_serie_a(self):
        result = extract_entities("Serie A is very competitive this season.")
        assert "Serie A" in result.competitions

    def test_bundesliga(self):
        result = extract_entities("Bundesliga games are always exciting.")
        assert "Bundesliga" in result.competitions

    def test_fa_cup(self):
        result = extract_entities("The FA Cup third round starts this weekend.")
        assert "FA Cup" in result.competitions

    def test_world_cup(self):
        result = extract_entities("The World Cup is held every four years.")
        assert "World Cup" in result.competitions

    def test_europa_league(self):
        result = extract_entities("They are playing in the Europa League this season.")
        assert "Europa League" in result.competitions

    def test_copa_america(self):
        result = extract_entities("Copa America is the oldest continental tournament.")
        assert "Copa America" in result.competitions

    def test_ligue_1(self):
        result = extract_entities("Ligue 1 is dominated by PSG.")
        assert "Ligue 1" in result.competitions
        assert "Paris Saint-Germain" in result.teams

    def test_euro(self):
        result = extract_entities("Euro 2024 will be held in Germany.")
        assert "Euro" in result.competitions


# ── Edge cases ────────────────────────────────────────────────────────────

class TestEdgeCases:
    """Boundary / edge-case behaviour."""

    def test_empty_text(self):
        result = extract_entities("")
        assert result.teams == []
        assert result.players == []
        assert result.competitions == []

    def test_no_entities(self):
        result = extract_entities("The weather today is sunny and warm.")
        assert result.teams == []
        assert result.competitions == []

    def test_return_type(self):
        result = extract_entities("Arsenal won the league.")
        assert isinstance(result, ExtractedEntities)

    def test_all_entities_computed_field(self):
        result = extract_entities(
            "Harry Kane helped Tottenham win the Premier League."
        )
        all_ents = result.all_entities
        assert "Tottenham Hotspur" in all_ents
        assert "Premier League" in all_ents
        # Harry Kane should appear somewhere (players or all_entities)
        has_kane = "Harry Kane" in all_ents or any("Kane" in e for e in all_ents)
        assert has_kane

    def test_combined_extraction(self):
        """Full sentence with teams, players, and competition."""
        result = extract_entities(
            "Cristiano Ronaldo scored for Manchester United in the Champions League."
        )
        assert "Manchester United" in result.teams
        assert "UEFA Champions League" in result.competitions
        # Ronaldo should be detected as a player
        has_ronaldo = any("Ronaldo" in p for p in result.players)
        assert has_ronaldo
