import hashlib
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, computed_field


class MatchEvent(BaseModel):
    """Single event in a match (goal, card, substitution)."""
    minute: int
    extra_time: Optional[int] = None
    team_name: str
    player_name: str
    assist_name: Optional[str] = None
    event_type: str  # "Goal", "Card", "subst"
    detail: str  # "Normal Goal", "Yellow Card", "Red Card", "Substitution 1"


class FixtureMeta(BaseModel):
    """Metadata for a football match/fixture."""
    fixture_id: int
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    date: datetime
    league_name: str
    events: List[MatchEvent] = []
    # Live-match fields — default to completed-match values
    is_live: bool = False
    match_minute: Optional[int] = None  # Elapsed minutes if currently live
    match_status: str = "FT"           # API-Football status short code
    # Real-time duration metadata (populated from mock_meta in API response)
    total_duration_minutes: Optional[int] = None   # Total real-time game length in minutes
    time_remaining_minutes: Optional[int] = None   # Approx real minutes until FT


class ArticleMeta(BaseModel):
    title: str
    url: str
    published_at: datetime
    source: str
    description: Optional[str] = None
    content: Optional[str] = None


class ExtractedEntities(BaseModel):
    teams: List[str] = []
    players: List[str] = []
    competitions: List[str] = []

    @computed_field
    @property
    def all_entities(self) -> List[str]:
        return list(set(self.teams + self.players + self.competitions))


class ChunkPayload(BaseModel):
    chunk_text: str
    url: str
    chunk_index: int
    published_at: datetime
    source: str
    title: str
    teams: List[str] = []
    players: List[str] = []
    competitions: List[str] = []
    is_live: bool = False  # True for live snapshots; False for final completed data

    @computed_field
    @property
    def point_id(self) -> str:
        raw = f"{self.url}{self.chunk_index}"
        return hashlib.md5(raw.encode()).hexdigest()
