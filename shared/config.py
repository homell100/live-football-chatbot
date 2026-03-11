import os


class Config:
    def __init__(self):
        self.qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.collection_name: str = os.getenv("COLLECTION_NAME", "sports_news")
        self.api_football_key: str = os.getenv("API_FOOTBALL_KEY", "")
        self.api_football_host: str = os.getenv("API_FOOTBALL_HOST", "v3.football.api-sports.io")
        self.api_football_scheme: str = os.getenv("API_FOOTBALL_SCHEME", "https")
        self.api_football_league_id: int = int(os.getenv("API_FOOTBALL_LEAGUE_ID", "39"))
        # Override the season year; defaults to 2024 (last season on free plan).
        # Paid plans can set this to the current year.
        self.api_football_season: int = int(os.getenv("API_FOOTBALL_SEASON", "2024"))
        # Path to the shared JSON file that the RAG API writes and the live
        # monitor reads to know which fixtures to watch per-minute.
        self.live_watch_file: str = os.getenv("LIVE_WATCH_FILE", "/data/live_watch.json")


def get_config() -> Config:
    return Config()
