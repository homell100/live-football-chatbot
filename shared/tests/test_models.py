import hashlib
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from shared.models import ArticleMeta, ExtractedEntities, ChunkPayload, MatchEvent, FixtureMeta


# ── ArticleMeta ──────────────────────────────────────────────────────────────


class TestArticleMetaSerialization:
    """ArticleMeta serializes to dict (for Qdrant payload) and JSON (for API)."""

    def test_serialize_to_dict(self):
        meta = ArticleMeta(
            title="Match Day",
            url="https://example.com/2",
            published_at=datetime(2025, 1, 15, tzinfo=timezone.utc),
            source="BBC Sport",
        )
        data = meta.model_dump()
        assert isinstance(data, dict)
        assert data["title"] == "Match Day"
        assert data["url"] == "https://example.com/2"
        assert data["source"] == "BBC Sport"

    def test_serialize_to_json(self):
        meta = ArticleMeta(
            title="Transfer News",
            url="https://example.com/3",
            published_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            source="Sky Sports",
        )
        json_str = meta.model_dump_json()
        assert isinstance(json_str, str)
        assert "Transfer News" in json_str


class TestArticleMetaValidation:
    """Required fields are enforced and types validated."""

    def test_missing_title_raises(self):
        with pytest.raises(ValidationError):
            ArticleMeta(
                url="https://example.com/1",
                published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                source="ESPN",
            )

    def test_missing_url_raises(self):
        with pytest.raises(ValidationError):
            ArticleMeta(
                title="Title",
                published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                source="ESPN",
            )

    def test_missing_published_at_raises(self):
        with pytest.raises(ValidationError):
            ArticleMeta(
                title="Title",
                url="https://example.com/1",
                source="ESPN",
            )

    def test_missing_source_raises(self):
        with pytest.raises(ValidationError):
            ArticleMeta(
                title="Title",
                url="https://example.com/1",
                published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            )


class TestArticleMetaEdgeCases:
    """Optional fields and edge cases."""

    def test_description_optional_defaults_none(self):
        meta = ArticleMeta(
            title="Title",
            url="https://example.com/1",
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
        )
        assert meta.description is None

    def test_description_can_be_set(self):
        meta = ArticleMeta(
            title="Title",
            url="https://example.com/1",
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
            description="A detailed article about football.",
        )
        assert meta.description == "A detailed article about football."

    def test_content_optional_defaults_none(self):
        meta = ArticleMeta(
            title="Title",
            url="https://example.com/1",
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
        )
        assert meta.content is None


# ── ExtractedEntities ────────────────────────────────────────────────────────


class TestExtractedEntitiesSerialization:
    """ExtractedEntities accepts lists and serializes correctly."""

    def test_serialize_to_dict(self):
        entities = ExtractedEntities(
            teams=["Arsenal"],
            players=["Bukayo Saka"],
            competitions=["FA Cup"],
        )
        data = entities.model_dump()
        assert data["teams"] == ["Arsenal"]
        assert data["players"] == ["Bukayo Saka"]
        assert data["competitions"] == ["FA Cup"]


class TestExtractedEntitiesDefaults:
    """Empty lists as defaults when no entities are provided."""

    def test_defaults_to_empty_lists(self):
        entities = ExtractedEntities()
        assert entities.teams == []
        assert entities.players == []
        assert entities.competitions == []


class TestExtractedEntitiesAllEntities:
    """all_entities combines all entity types into a single list."""

    def test_all_entities_combines_types(self):
        entities = ExtractedEntities(
            teams=["Chelsea", "Tottenham"],
            players=["Harry Kane"],
            competitions=["Champions League"],
        )
        all_ents = entities.all_entities
        assert "Chelsea" in all_ents
        assert "Tottenham" in all_ents
        assert "Harry Kane" in all_ents
        assert "Champions League" in all_ents
        assert len(all_ents) == 4

    def test_all_entities_empty_when_no_entities(self):
        entities = ExtractedEntities()
        assert entities.all_entities == []

    def test_all_entities_deduplicates(self):
        entities = ExtractedEntities(
            teams=["Chelsea"],
            players=["Chelsea"],  # same name appears in two categories
            competitions=[],
        )
        all_ents = entities.all_entities
        assert len(all_ents) == len(set(all_ents))


# ── ChunkPayload ─────────────────────────────────────────────────────────────


class TestChunkPayloadConstruction:
    """ChunkPayload composed with all required fields."""

    def test_full_construction(self):
        payload = ChunkPayload(
            chunk_text="Manchester United defeated Liverpool 2-1.",
            url="https://example.com/article/1",
            chunk_index=0,
            published_at=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
            source="ESPN",
            title="Match Recap",
            teams=["Manchester United", "Liverpool"],
            players=["Marcus Rashford"],
            competitions=["Premier League"],
        )
        assert payload.chunk_text == "Manchester United defeated Liverpool 2-1."
        assert payload.url == "https://example.com/article/1"
        assert payload.chunk_index == 0
        assert payload.teams == ["Manchester United", "Liverpool"]
        assert payload.title == "Match Recap"


class TestChunkPayloadValidation:
    """Required fields enforced on ChunkPayload."""

    def test_missing_chunk_text_raises(self):
        with pytest.raises(ValidationError):
            ChunkPayload(
                url="https://example.com/1",
                chunk_index=0,
                published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                source="ESPN",
                title="Title",
            )

    def test_missing_url_raises(self):
        with pytest.raises(ValidationError):
            ChunkPayload(
                chunk_text="Some text",
                chunk_index=0,
                published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                source="ESPN",
                title="Title",
            )

    def test_missing_chunk_index_raises(self):
        with pytest.raises(ValidationError):
            ChunkPayload(
                chunk_text="Some text",
                url="https://example.com/1",
                published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                source="ESPN",
                title="Title",
            )


class TestChunkPayloadDeterministicId:
    """ChunkPayload generates a deterministic ID from url + chunk_index."""

    def test_deterministic_id_is_md5(self):
        payload = ChunkPayload(
            chunk_text="Text",
            url="https://example.com/article/1",
            chunk_index=0,
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
            title="Title",
        )
        expected = hashlib.md5("https://example.com/article/10".encode()).hexdigest()
        assert payload.point_id == expected

    def test_same_inputs_produce_same_id(self):
        kwargs = dict(
            chunk_text="Text",
            url="https://example.com/1",
            chunk_index=3,
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
            title="Title",
        )
        p1 = ChunkPayload(**kwargs)
        p2 = ChunkPayload(**kwargs)
        assert p1.point_id == p2.point_id

    def test_different_chunk_index_produces_different_id(self):
        common = dict(
            chunk_text="Text",
            url="https://example.com/1",
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
            title="Title",
        )
        p1 = ChunkPayload(chunk_index=0, **common)
        p2 = ChunkPayload(chunk_index=1, **common)
        assert p1.point_id != p2.point_id

    def test_different_url_produces_different_id(self):
        common = dict(
            chunk_text="Text",
            chunk_index=0,
            published_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source="ESPN",
            title="Title",
        )
        p1 = ChunkPayload(url="https://a.com/1", **common)
        p2 = ChunkPayload(url="https://b.com/1", **common)
        assert p1.point_id != p2.point_id


# ── MatchEvent ──────────────────────────────────────────────────────────────


class TestMatchEventConstruction:
    """MatchEvent holds event data from fixtures."""

    def test_full_construction(self):
        event = MatchEvent(
            minute=25,
            extra_time=None,
            team_name="Manchester United",
            player_name="Marcus Rashford",
            assist_name="Bruno Fernandes",
            event_type="Goal",
            detail="Normal Goal",
        )
        assert event.minute == 25
        assert event.extra_time is None
        assert event.team_name == "Manchester United"
        assert event.player_name == "Marcus Rashford"
        assert event.assist_name == "Bruno Fernandes"
        assert event.event_type == "Goal"
        assert event.detail == "Normal Goal"

    def test_extra_time_set(self):
        event = MatchEvent(
            minute=90,
            extra_time=3,
            team_name="Liverpool",
            player_name="Mohamed Salah",
            event_type="Goal",
            detail="Normal Goal",
        )
        assert event.extra_time == 3

    def test_assist_name_optional(self):
        event = MatchEvent(
            minute=45,
            team_name="Arsenal",
            player_name="Bukayo Saka",
            event_type="Goal",
            detail="Normal Goal",
        )
        assert event.assist_name is None


class TestMatchEventValidation:
    """Required fields enforced on MatchEvent."""

    def test_missing_minute_raises(self):
        with pytest.raises(ValidationError):
            MatchEvent(
                team_name="Chelsea",
                player_name="Cole Palmer",
                event_type="Goal",
                detail="Normal Goal",
            )

    def test_missing_team_name_raises(self):
        with pytest.raises(ValidationError):
            MatchEvent(
                minute=30,
                player_name="Cole Palmer",
                event_type="Goal",
                detail="Normal Goal",
            )

    def test_missing_player_name_raises(self):
        with pytest.raises(ValidationError):
            MatchEvent(
                minute=30,
                team_name="Chelsea",
                event_type="Goal",
                detail="Normal Goal",
            )


class TestMatchEventSerialization:
    """MatchEvent serializes to dict."""

    def test_serialize_to_dict(self):
        event = MatchEvent(
            minute=78,
            team_name="Tottenham",
            player_name="Son Heung-min",
            event_type="Goal",
            detail="Penalty",
        )
        data = event.model_dump()
        assert data["minute"] == 78
        assert data["team_name"] == "Tottenham"
        assert data["player_name"] == "Son Heung-min"


# ── FixtureMeta ─────────────────────────────────────────────────────────────


class TestFixtureMetaConstruction:
    """FixtureMeta holds match data."""

    def test_full_construction(self):
        fixture = FixtureMeta(
            fixture_id=123456,
            home_team="Manchester United",
            away_team="Liverpool",
            home_score=2,
            away_score=1,
            date=datetime(2025, 6, 15, 15, 0, tzinfo=timezone.utc),
            league_name="Premier League",
            events=[],
        )
        assert fixture.fixture_id == 123456
        assert fixture.home_team == "Manchester United"
        assert fixture.away_team == "Liverpool"
        assert fixture.home_score == 2
        assert fixture.away_score == 1
        assert fixture.league_name == "Premier League"

    def test_events_default_empty(self):
        fixture = FixtureMeta(
            fixture_id=123,
            home_team="Arsenal",
            away_team="Chelsea",
            home_score=0,
            away_score=0,
            date=datetime(2025, 1, 1, tzinfo=timezone.utc),
            league_name="Premier League",
        )
        assert fixture.events == []

    def test_events_can_be_set(self):
        event = MatchEvent(
            minute=25,
            team_name="Arsenal",
            player_name="Saka",
            event_type="Goal",
            detail="Normal Goal",
        )
        fixture = FixtureMeta(
            fixture_id=123,
            home_team="Arsenal",
            away_team="Chelsea",
            home_score=1,
            away_score=0,
            date=datetime(2025, 1, 1, tzinfo=timezone.utc),
            league_name="Premier League",
            events=[event],
        )
        assert len(fixture.events) == 1
        assert fixture.events[0].player_name == "Saka"


class TestFixtureMetaValidation:
    """Required fields enforced on FixtureMeta."""

    def test_missing_fixture_id_raises(self):
        with pytest.raises(ValidationError):
            FixtureMeta(
                home_team="Arsenal",
                away_team="Chelsea",
                home_score=0,
                away_score=0,
                date=datetime(2025, 1, 1, tzinfo=timezone.utc),
                league_name="Premier League",
            )

    def test_missing_home_team_raises(self):
        with pytest.raises(ValidationError):
            FixtureMeta(
                fixture_id=123,
                away_team="Chelsea",
                home_score=0,
                away_score=0,
                date=datetime(2025, 1, 1, tzinfo=timezone.utc),
                league_name="Premier League",
            )

    def test_missing_league_name_raises(self):
        with pytest.raises(ValidationError):
            FixtureMeta(
                fixture_id=123,
                home_team="Arsenal",
                away_team="Chelsea",
                home_score=0,
                away_score=0,
                date=datetime(2025, 1, 1, tzinfo=timezone.utc),
            )


class TestFixtureMetaSerialization:
    """FixtureMeta serializes to dict with nested events."""

    def test_serialize_to_dict(self):
        event = MatchEvent(
            minute=30,
            team_name="Man City",
            player_name="Haaland",
            event_type="Goal",
            detail="Normal Goal",
        )
        fixture = FixtureMeta(
            fixture_id=999,
            home_team="Man City",
            away_team="Tottenham",
            home_score=3,
            away_score=0,
            date=datetime(2025, 6, 1, tzinfo=timezone.utc),
            league_name="Premier League",
            events=[event],
        )
        data = fixture.model_dump()
        assert data["fixture_id"] == 999
        assert data["home_team"] == "Man City"
        assert len(data["events"]) == 1
        assert data["events"][0]["player_name"] == "Haaland"
