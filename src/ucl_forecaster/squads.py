"""How strong is a club's squad on a given day, using only what was known before that day?

`SquadTracker` walks through appearances, transfers, market values and lineups in date order and
keeps the latest state of every player: which club, what value, how many Champions League knockout
minutes. Asking it for a club's profile on a day reads that state, so a later event cannot get in.

A profile has these features:

* **value**: log of the total market value of the 11 most valuable players
* **squad_value**: the same for the whole squad
* **depth**: the same for players 12 to 18
* **experience**: log of the average knockout minutes the 18 most valuable players had played
* **age**: average age of the 11 most valuable players
* **availability**: share of the usual starting XI's value that started the last three matches
* **stability**: share of the starting XI that is kept from one match to the next

Market values are the ones from before 1 July of the season (`summer`) or the newest (`latest`).
The live forecast only has the summer ones, because the data stopped in July 2026, so the model
uses summer values for past seasons too. That way it is tested on what it really gets to see.

Availability and stability need lineups, which don't exist for 2026-27.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .sources.transfermarkt import club_ids, load_table

FEATURES = ["value", "squad_value", "depth", "experience", "age", "availability", "stability"]
LINEUP_FEATURES = ["availability", "stability"]
KNOCKOUT = r"last 16|quarter|semi|^final|intermediate"  # rounds of the Champions League proper
MAX_GAP_DAYS = 400  # a player not heard of for this long has left the squad
MIN_SQUAD = 14  # fewer known players than this and we don't trust the profile
USUAL_MATCHES, LAST_MATCHES, STABLE_MATCHES = 20, 3, 6


@dataclass
class SquadTables:
    """The raw tables. Anything built from them goes through SquadTracker."""

    games: pd.DataFrame
    appearances: pd.DataFrame
    player_valuations: pd.DataFrame
    transfers: pd.DataFrame
    players: pd.DataFrame
    game_lineups: pd.DataFrame | None = None  # large, and only needed for the lineup features

    @classmethod
    def load(cls, cache_dir: Path, lineups: bool = False) -> SquadTables:
        names = ["games", "appearances", "player_valuations", "transfers", "players"]
        tables = {n: load_table(n, cache_dir) for n in names}
        return cls(
            **tables, game_lineups=load_table("game_lineups", cache_dir) if lineups else None
        )


class _Events:
    """Columns sorted by date, handed out in slices."""

    def __init__(self, df: pd.DataFrame):
        df = df.dropna(subset=["date"]).sort_values("date", kind="stable")
        self.day = df["date"].to_numpy("datetime64[D]")
        self.columns = {c: df[c].to_numpy() for c in df.columns if c != "date"}
        self.at = 0

    def until(self, day: np.datetime64) -> dict[str, np.ndarray]:
        """Everything before `day` that was not handed out yet."""
        end = int(np.searchsorted(self.day, day, side="left"))
        start, self.at = self.at, max(end, self.at)
        return {c: v[start : self.at] for c, v in self.columns.items()} | {
            "day": self.day[start : self.at]
        }


class SquadTracker:
    """Ask for days in ascending order: `advance(day)`, then `profile(club, ...)`."""

    def __init__(self, t: SquadTables):
        ids = np.unique(
            np.concatenate(
                [t.appearances["player_id"], t.player_valuations["player_id"],
                 t.transfers["player_id"], t.players["player_id"]]
            )
        )  # fmt: skip
        self.ids = ids
        born = t.players.drop_duplicates("player_id").set_index("player_id")["date_of_birth"]
        self.born = born.reindex(ids).to_numpy("datetime64[D]")
        n = len(ids)
        self.club = np.full(n, -1)
        self.seen = np.full(n, np.datetime64("1900-01-01"))
        self.latest = np.zeros(n)
        self.summer = np.zeros(n)
        self.knockout = np.zeros(n)
        self.day: np.datetime64 | None = None
        self._summer_year: int | None = None

        def member(df: pd.DataFrame, date: str, club: str) -> pd.DataFrame:
            out = df[[date, "player_id", club]].set_axis(["date", "player", "club"], axis=1)
            out = out.dropna()
            return out.assign(
                player=np.searchsorted(ids, out["player"]), club=out["club"].astype(int)
            )

        # Same day, last one wins: playing for a club is the strongest evidence.
        moves = [
            member(t.transfers, "transfer_date", "to_club_id"),
            member(t.player_valuations, "date", "current_club_id"),
            member(t.appearances, "date", "player_club_id"),
        ]
        self._members = _Events(pd.concat(moves, ignore_index=True))
        v = t.player_valuations.dropna(subset=["market_value_in_eur"])
        self._values = _Events(
            pd.DataFrame({"date": v["date"], "player": np.searchsorted(ids, v["player_id"]),
                          "value": v["market_value_in_eur"].astype(float)})
        )  # fmt: skip
        g = t.games
        ko = g["round"].astype(str).str.lower().str.contains(KNOCKOUT)
        ko_games = g.loc[(g["competition_id"] == "CL") & ko, "game_id"]
        a = t.appearances[t.appearances["game_id"].isin(ko_games)]
        self._minutes = _Events(
            pd.DataFrame({"date": a["date"], "player": np.searchsorted(ids, a["player_id"]),
                          "minutes": a["minutes_played"].astype(float)})
        )  # fmt: skip
        self._starts: _Events | None = None
        self.lineups: dict[int, list[np.ndarray]] = defaultdict(list)
        if t.game_lineups is not None:
            s = t.game_lineups
            s = s[(s["type"] == "starting_lineup") & s["club_id"].isin(club_ids())]
            s = s[s["player_id"].isin(ids)].sort_values(["date", "game_id", "club_id"])
            self._starts = _Events(
                pd.DataFrame({"date": s["date"], "player": np.searchsorted(ids, s["player_id"]),
                              "club": s["club_id"], "game": s["game_id"]})
            )  # fmt: skip

    # --- time ------------------------------------------------------------------------------
    def advance(self, day: pd.Timestamp) -> None:
        d = np.datetime64(day, "D")
        if self.day is not None and d < self.day:
            raise ValueError("SquadTracker only moves forward: start a new one")
        start = day.year if day.month >= 7 else day.year - 1  # the year this season began
        if start != self._summer_year:
            self._ingest(np.datetime64(f"{start}-07-01"))
            self.summer = self.latest.copy()
            self._summer_year = start
        self._ingest(d)
        self.day = d

    def _ingest(self, day: np.datetime64) -> None:
        e = self._members.until(day)
        self.club[e["player"]] = e["club"]  # events are in date order, so the last one stays
        self.seen[e["player"]] = e["day"]
        e = self._values.until(day)
        self.latest[e["player"]] = e["value"]
        e = self._minutes.until(day)
        np.add.at(self.knockout, e["player"], e["minutes"])
        if self._starts is not None:
            e = self._starts.until(day)
            if len(e["game"]):
                change = np.flatnonzero((np.diff(e["game"]) != 0) | (np.diff(e["club"]) != 0)) + 1
                for club, eleven in zip(
                    e["club"][np.r_[0, change]], np.split(e["player"], change), strict=True
                ):
                    self.lineups[int(club)].append(eleven)

    # --- reading ---------------------------------------------------------------------------
    def members(self, club: int) -> np.ndarray:
        assert self.day is not None
        recent = self.day - self.seen < np.timedelta64(MAX_GAP_DAYS, "D")
        return np.flatnonzero((self.club == club) & recent)

    def profile(
        self, club: int, players: np.ndarray | None = None, values: str = "summer"
    ) -> dict[str, float]:
        """The features, NaN where unknown. `players`: the squad's Transfermarkt player ids if it
        is known from elsewhere, otherwise it is worked out from the events."""
        out = dict.fromkeys([*FEATURES, "top11_eur", "squad_eur"], np.nan)
        squad = self.members(club) if players is None else np.searchsorted(self.ids, players)
        value = (self.summer if values == "summer" else self.latest)[squad]
        if len(squad) < MIN_SQUAD or (value > 0).sum() < 11:
            return out
        order = np.argsort(-value, kind="stable")
        squad, value = squad[order], value[order]
        top11, bench = value[:11].sum(), value[11:18].sum()
        ages = (self.day - self.born[squad[:11]]) / np.timedelta64(365, "D")
        out |= {
            "value": np.log(top11),
            "squad_value": np.log(value.sum()),
            "depth": np.log(max(bench, 1e5)),
            "experience": np.log1p(self.knockout[squad[:18]].mean()),
            "age": float(np.nanmean(ages)),
            "top11_eur": top11,
            "squad_eur": value.sum(),
        }
        return out | self._lineup_features(club, self.summer if values == "summer" else self.latest)

    def _lineup_features(self, club: int, value: np.ndarray) -> dict[str, float]:
        games = self.lineups.get(club, [])[-USUAL_MATCHES:]
        if len(games) < 2 * LAST_MATCHES:
            return {}
        player, starts = np.unique(np.concatenate(games), return_counts=True)
        usual = player[np.lexsort([-value[player], -starts])[:11]]
        worth = value[usual] + 1.0
        started = np.mean([np.isin(usual, g) for g in games[-LAST_MATCHES:]], axis=0)
        last = games[-STABLE_MATCHES:]
        kept = [len(np.intersect1d(a, b)) / 11 for a, b in zip(last, last[1:], strict=False)]
        return {
            "availability": float((started * worth).sum() / worth.sum()),
            "stability": float(np.mean(kept)),
        }


def squad_table(
    tables: SquadTables, club_days: pd.DataFrame, values: str = "summer"
) -> pd.DataFrame:
    """Profiles for every (club, date) row of `club_days`, clubs being our team ids."""
    theirs = {team: tm for tm, team in club_ids().items()}
    tracker = SquadTracker(tables)
    rows = []
    for day, g in club_days.drop_duplicates().groupby("date", sort=True):
        tracker.advance(day)
        for club in g["club"]:
            if club in theirs:
                rows.append(
                    {"club": club, "date": day, **tracker.profile(theirs[club], None, values)}
                )
    return pd.DataFrame(rows)
