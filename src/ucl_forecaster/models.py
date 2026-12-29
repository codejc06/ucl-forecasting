"""The one match record every source is converted into."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import date


@dataclass(frozen=True)
class Match:
    """A single played (or scheduled) match.

    ``home_goals``/``away_goals`` are the score after 90 minutes (plus stoppage time).
    That is what a Poisson / Dixon-Coles model should be fit on: extra time is 30 minutes
    of tired football and a shootout is not goals at all. Extra time and penalties are
    kept in separate fields so knockout winners can still be worked out.
    """

    source: str  # "openfootball" | "football-data"
    competition: str  # "UCL", "ENG1", ...
    season: str  # "2025-26"
    stage: str  # "League, Matchday 1", "Round of 16", ...
    date: date
    home_team: str  # name exactly as the source spells it
    away_team: str
    home_country: str | None
    away_country: str | None
    home_goals: int | None  # None = not played yet
    away_goals: int | None
    home_goals_ht: int | None = None
    away_goals_ht: int | None = None
    home_goals_aet: int | None = None  # score after 120 min, only if extra time was played
    away_goals_aet: int | None = None
    home_pens: int | None = None
    away_pens: int | None = None
    neutral: bool = False  # finals are at a neutral venue
    source_id: str | None = None
    kickoff: str | None = None  # UTC time as ISO text, when the source gives it

    @property
    def played(self) -> bool:
        return self.home_goals is not None and self.away_goals is not None

    def to_row(self) -> dict[str, object]:
        row = asdict(self)
        row["date"] = self.date.isoformat()
        return row

    @classmethod
    def columns(cls) -> list[str]:
        return [f.name for f in fields(cls)]
