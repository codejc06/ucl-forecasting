"""Squad profiles for the season being played.

football-data.org lists today's squads. Transfermarkt has each player's value and knockout
minutes. The two are joined on date of birth plus name, which is safe: two professionals born on
the same day rarely share a name as well.
"""

from __future__ import annotations

import logging
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from .sources.transfermarkt import club_ids
from .squads import MIN_SQUAD, SquadTables, SquadTracker
from .teams import normalize

log = logging.getLogger(__name__)
SAME_NAME = 0.6  # similarity needed, given that the date of birth is the same


def _alike(a: str, b: str) -> float:
    a, b = normalize(a), normalize(b)
    shared = set(a.split()) & set(b.split())
    return 1.0 if shared else SequenceMatcher(None, a, b).ratio()


def match_players(squads: pd.DataFrame, players: pd.DataFrame) -> pd.Series:
    """Transfermarkt player id for every row of `squads` (columns player, born), or missing."""
    by_birthday = {
        d: g for d, g in players.dropna(subset=["date_of_birth"]).groupby("date_of_birth")
    }
    ids = []
    for r in squads.itertuples():
        same_day = by_birthday.get(r.born) if pd.notna(r.born) else None
        best, found = SAME_NAME, pd.NA
        if same_day is not None:
            for c in same_day.itertuples():
                like = _alike(r.player, str(c.name))
                if like >= best and (like > best or found is pd.NA):
                    best, found = like, c.player_id
        ids.append(found)
    return pd.Series(ids, index=squads.index, dtype="Int64")


def current_profiles(
    path: Path, names: pd.DataFrame, tables: SquadTables, day: pd.Timestamp
) -> pd.DataFrame:
    """One row per club, like `squads.squad_table`. `names`: the pipeline's team_names.csv."""
    squads = pd.read_csv(path, parse_dates=["born"], keep_default_na=False, na_values=[""])
    ours = names[names["source"] == "football-data"].set_index("raw_name")["team_id"].to_dict()
    squads["club"] = squads["club"].map(ours)
    squads["id"] = match_players(squads, tables.players)
    theirs = {team: tm for tm, team in club_ids().items()}
    tracker = SquadTracker(tables)
    tracker.advance(day)
    rows = []
    for club, g in squads.groupby("club"):
        players = g["id"].dropna().astype(int).drop_duplicates().to_numpy()
        listed: np.ndarray | None = players
        if len(players) < MIN_SQUAD:
            log.warning(
                "%s: only %d players matched, using its last known squad", club, len(players)
            )
            listed = None
        profile = tracker.profile(theirs[str(club)], listed)
        rows.append(
            {"club": club, "date": day, "players": len(g), "matched": len(players), **profile}
        )
    return pd.DataFrame(rows)
