"""Squad features on a small made-up world: two clubs, a transfer, and a knockout match."""

import numpy as np
import pandas as pd
import pytest

from ucl_forecaster.sources.transfermarkt import club_ids, domestic_matches
from ucl_forecaster.squads import FEATURES, SquadTables, SquadTracker, squad_table

ARSENAL, CHELSEA = 11, 631
TODAY = pd.Timestamp("2024-12-12")


def make_tables(seed: int = 0) -> SquadTables:
    """20 players per club. Player ids: Arsenal 100-119, Chelsea 200-219. Player 100 moves."""
    rng = np.random.default_rng(seed)
    squads = {ARSENAL: np.arange(100, 120), CHELSEA: np.arange(200, 220)}
    games, apps, lineups, values = [], [], [], []
    days = pd.date_range("2024-02-01", "2025-05-30", freq="14D")
    for k, day in enumerate(days):
        ko = k == 2  # one knockout match in March 2024
        games.append([k, "CL" if ko else "GB1", 2023, "last 16 1st leg" if ko else "10. Matchday",
                      day, ARSENAL, CHELSEA, 1, 0])  # fmt: skip
        for club, players in squads.items():
            eleven = rng.choice(players, 11, replace=False)
            for p in players:
                lineups.append(
                    [k, day, p, club, "starting_lineup" if p in eleven else "substitutes"]
                )
            apps += [[k, p, club, day, "CL" if ko else "GB1", 90] for p in eleven]
    for club, players in squads.items():
        for p in players:
            for day in ("2023-12-20", "2024-05-28", "2024-10-10", "2025-05-28"):
                values.append([p, pd.Timestamp(day), rng.integers(1, 90) * 1e6, club])
    ids = np.concatenate(list(squads.values()))
    return SquadTables(
        games=pd.DataFrame(games, columns=["game_id", "competition_id", "season", "round", "date",
            "home_club_id", "away_club_id", "home_club_goals", "away_club_goals"]),
        appearances=pd.DataFrame(apps, columns=["game_id", "player_id", "player_club_id", "date",
            "competition_id", "minutes_played"]),
        player_valuations=pd.DataFrame(values, columns=["player_id", "date", "market_value_in_eur",
            "current_club_id"]),
        transfers=pd.DataFrame({"player_id": [100], "transfer_date": [pd.Timestamp("2025-06-15")],
            "to_club_id": [CHELSEA]}),
        players=pd.DataFrame({"player_id": ids, "name": "x",
            "date_of_birth": pd.Timestamp("2000-01-01")}),
        game_lineups=pd.DataFrame(lineups, columns=["game_id", "date", "player_id", "club_id",
            "type"]),
    )  # fmt: skip


def at(t: SquadTables, day: pd.Timestamp, club: int = ARSENAL, values: str = "summer") -> dict:
    tracker = SquadTracker(t)
    tracker.advance(day)
    return tracker.profile(club, None, values)


def scramble_future(t: SquadTables, day: pd.Timestamp) -> SquadTables:
    """Same past, absurd future: from `day` on every number is wrong and everyone changes club."""
    out = {}
    for name, df in vars(t).items():
        df = df.copy()
        for c in ("date", "transfer_date"):
            if c in df:
                later = df[c] >= day
                assert later.any(), f"{name} has no future rows, so this test would prove nothing"
                for col in df.select_dtypes("number"):
                    if col not in ("game_id", "player_id"):
                        df[col] = df[col].astype(float).where(~later, 7.0)
                if "player_id" in df:
                    df.loc[later, "player_id"] = 219
        out[name] = df
    return SquadTables(**out)


@pytest.mark.parametrize("values", ["summer", "latest"])
def test_nothing_from_after_the_forecast_date_is_used(values):
    t = make_tables()
    before = at(t, TODAY, values=values)
    assert all(np.isfinite(before[f]) for f in FEATURES)
    assert at(scramble_future(t, TODAY), TODAY, values=values) == before


def test_the_match_being_forecast_is_not_used():
    t = make_tables()
    day = t.games["date"].iloc[20]
    assert at(scramble_future(t, day), day) == at(t, day)


def test_summer_values_are_frozen_on_1_july():
    t = make_tables()
    v = t.player_valuations
    may = v[(v["date"] == "2024-05-28") & (v["current_club_id"] == ARSENAL)]
    best = np.sort(may["market_value_in_eur"])[-11:].sum()
    assert at(t, TODAY)["top11_eur"] == best
    assert at(t, TODAY, values="latest")["top11_eur"] != best


def test_squad_follows_transfers():
    t = make_tables()
    tracker = SquadTracker(t)
    tracker.advance(pd.Timestamp("2025-06-15"))  # the transfer is known from the day after
    assert 100 in tracker.ids[tracker.members(ARSENAL)]
    tracker.advance(pd.Timestamp("2025-06-16"))
    assert 100 in tracker.ids[tracker.members(CHELSEA)]
    assert 100 not in tracker.ids[tracker.members(ARSENAL)]


def test_only_champions_league_knockout_minutes_count():
    t = make_tables()
    tracker = SquadTracker(t)
    tracker.advance(TODAY)
    assert tracker.knockout.sum() == 2 * 11 * 90


def test_given_squad_replaces_the_derived_one():
    tracker = SquadTracker(make_tables())
    tracker.advance(TODAY)
    swapped = tracker.profile(ARSENAL, np.arange(200, 220))
    assert swapped["top11_eur"] == tracker.profile(CHELSEA)["top11_eur"]


def test_time_only_moves_forward():
    tracker = SquadTracker(make_tables())
    tracker.advance(TODAY)
    with pytest.raises(ValueError, match="forward"):
        tracker.advance(TODAY - pd.Timedelta(days=1))


def test_too_few_known_players_gives_no_profile():
    tracker = SquadTracker(make_tables())
    tracker.advance(TODAY)
    assert np.isnan(tracker.profile(ARSENAL, np.arange(100, 105))["value"])


def test_squad_table_uses_our_ids():
    days = pd.DataFrame({"club": ["arsenal", "chelsea", "mans"], "date": TODAY})
    out = squad_table(make_tables(), days)
    assert out["club"].tolist() == ["arsenal", "chelsea"]  # Le Mans has no Transfermarkt id


def test_club_ids_are_unique_and_league_games_translate():
    ids = club_ids()
    assert len(set(ids.values())) == len(ids) > 290
    games = make_tables().games
    out = list(domestic_matches(games, 2023, 2023))
    assert len(out) == len(games) - 1  # not the Champions League match
    assert (out[0].home_team, out[0].away_team, out[0].season) == ("arsenal", "chelsea", "2023-24")
