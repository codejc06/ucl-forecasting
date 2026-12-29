"""Squads, lineups, appearances and market values from the transfermarkt-datasets project.

https://github.com/dcaribou/transfermarkt-datasets publishes these tables as CSV files, collected
from Transfermarkt. They are downloaded when needed into data/cache/ and are never committed.

The project stopped updating in July 2026: the last market values are from 12 June 2026 and there
is nothing from the 2026-27 season. History starts in 2012-13 (lineups in 2013-14).
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterator
from importlib import resources
from pathlib import Path

import pandas as pd
import requests

from ..models import Match

log = logging.getLogger(__name__)

BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
COLUMNS = {
    "games": ["game_id", "competition_id", "season", "round", "date", "home_club_id",
              "away_club_id", "home_club_goals", "away_club_goals"],
    "appearances": ["game_id", "player_id", "player_club_id", "date", "competition_id",
                    "minutes_played"],
    "player_valuations": ["player_id", "date", "market_value_in_eur", "current_club_id"],
    "transfers": ["player_id", "transfer_date", "to_club_id"],
    "players": ["player_id", "name", "date_of_birth"],
    "game_lineups": ["game_id", "date", "player_id", "club_id", "type"],
}  # fmt: skip
# Their league code -> ours, with the country.
LEAGUES = {
    "GB1": ("ENG1", "ENG"), "ES1": ("ESP1", "ESP"), "L1": ("GER1", "GER"), "IT1": ("ITA1", "ITA"),
    "FR1": ("FRA1", "FRA"), "PO1": ("POR1", "POR"), "NL1": ("NED1", "NED"),
}  # fmt: skip


def load_table(name: str, cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    """One table with the columns we use. Downloaded once, then read from the cache."""
    path = cache_dir / "transfermarkt" / f"{name}.csv.gz"
    if refresh or not path.exists():
        log.info("downloading %s", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with requests.get(f"{BASE}/{name}.csv.gz", stream=True, timeout=60) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part.replace(path)  # a broken download never looks like a finished one
    df = pd.read_csv(path, usecols=COLUMNS[name], low_memory=False, compression="gzip")
    for c in ("date", "transfer_date", "date_of_birth"):
        if c in df:
            df[c] = pd.to_datetime(df[c].astype("string").str[:10], errors="coerce")
    return df


def club_ids() -> dict[int, str]:
    """Transfermarkt club id -> our team id, from the hand-checked data/clubs.csv."""
    text = resources.files("ucl_forecaster").joinpath("data/clubs.csv").read_text("utf-8")
    rows = csv.DictReader(text.splitlines())
    return {int(r["transfermarkt_id"]): r["team_id"] for r in rows if r["transfermarkt_id"]}


def domestic_matches(games: pd.DataFrame, first: int, last: int) -> Iterator[Match]:
    """League results for the seasons starting in `first`..`last`. Teams are already our ids."""
    ours = club_ids()
    g = games[games["competition_id"].isin(LEAGUES) & games["season"].between(first, last)]
    for r in g.dropna(subset=["home_club_goals", "away_club_goals", "date"]).itertuples():
        competition, country = LEAGUES[r.competition_id]
        yield Match(
            source="transfermarkt",
            competition=competition,
            season=f"{r.season}-{(r.season + 1) % 100:02d}",
            stage=str(r.round),
            date=r.date.date(),
            home_team=ours[int(r.home_club_id)],
            away_team=ours[int(r.away_club_id)],
            home_country=country,
            away_country=country,
            home_goals=int(r.home_club_goals),
            away_goals=int(r.away_club_goals),
        )
