"""Settings read from the environment (and a local, git-ignored .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class MissingApiKeyError(RuntimeError):
    """Raised when a football-data.org call is attempted without a key."""


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    football_data_api_key: str | None
    football_data_calls_per_minute: int

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    def require_api_key(self) -> str:
        if not self.football_data_api_key:
            raise MissingApiKeyError(
                "FOOTBALL_DATA_API_KEY is not set. Copy .env.example to .env and add your "
                "free key from https://www.football-data.org/client/register"
            )
        return self.football_data_api_key


def load_settings(env_file: str | os.PathLike[str] | None = ".env") -> Settings:
    """Load settings. Real environment variables win over values in the .env file."""
    if env_file is not None:
        load_dotenv(env_file, override=False)
    key = os.getenv("FOOTBALL_DATA_API_KEY", "").strip() or None
    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        football_data_api_key=key,
        football_data_calls_per_minute=int(os.getenv("FOOTBALL_DATA_CALLS_PER_MINUTE", "10")),
    )
