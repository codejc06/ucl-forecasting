"""The old format, snapshots of past seasons, scoring of title forecasts, and similar teams."""

import numpy as np
import pandas as pd
import pytest
from test_tournament import flat_draws

from ucl_forecaster.current import match_players
from ucl_forecaster.group_format import (
    draw_round_of_16,
    groups_from_matches,
    rank_groups,
    simulate_groups,
)
from ucl_forecaster.seasons import analogs, score, snapshot_day, stage_reached
from ucl_forecaster.simulation import save_history


def old_season(season: str = "2018-19") -> pd.DataFrame:
    """Eight groups; within a group the lower number wins 1-0 at home and away."""
    pairs = [[(0, 1), (2, 3)], [(1, 2), (3, 0)], [(0, 2), (1, 3)]]
    rounds = pairs + [[(b, a) for a, b in r] for r in pairs]
    rows = []
    for g in range(8):
        for md, games in enumerate(rounds):
            for h, a in games:
                rows.append(
                    {"season": season, "stage": "Group", "home": f"{g}{h}", "away": f"{g}{a}",
                     "date": pd.Timestamp("2018-09-18") + pd.Timedelta(days=14 * md + g % 2),
                     "home_country": f"C{h}{g % 4}", "away_country": f"C{a}{g % 4}",
                     "home_goals": int(h < a), "away_goals": int(a < h)}
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_groups_are_read_from_the_fixtures_and_ranked():
    s = groups_from_matches(old_season())
    assert s.groups.shape == (8, 4) and s.away_goals
    assert not groups_from_matches(old_season("2021-22")).away_goals
    table = rank_groups(s, s.goals[None, :, 0], s.goals[None, :, 1], np.random.default_rng(0))
    names = np.array(s.teams)[table[0]]
    assert [n[1] for n in names[0]] == ["0", "1", "2", "3"]


def test_level_on_points_the_matches_between_them_decide():
    raw = old_season()
    g = raw["home"].str[0] == "0"
    # 02 beats 00 twice, and loses the rest heavily: 00 and 01 stay level only on some counts.
    raw.loc[g, ["home_goals", "away_goals"]] = 0
    raw = raw.astype({"home_goals": int, "away_goals": int})

    def result(h, a, x, y):
        raw.loc[(raw["home"] == h) & (raw["away"] == a), ["home_goals", "away_goals"]] = x, y

    result("00", "03", 9, 0)  # great goal difference, but
    result("01", "00", 1, 0)  # 01 won the match between them
    s = groups_from_matches(raw)
    order = rank_groups(s, s.goals[None, :, 0], s.goals[None, :, 1], np.random.default_rng(0))
    first = next(o for o in np.array(s.teams)[order[0]] if o[0][0] == "0")
    assert list(first[:2]) == ["01", "00"]


def test_draw_keeps_groups_and_countries_apart():
    rng = np.random.default_rng(0)
    first, second = np.tile(np.arange(8), (500, 1)), np.tile(np.arange(8, 16), (500, 1))
    country = np.r_[[0, 0, 0, 1, 2, 3, 4, 5], [6, 0, 1, 0, 7, 8, 2, 9]]
    drawn = draw_round_of_16(first, second, country, rng)
    assert (np.sort(drawn, axis=1) == second).all()
    assert (country[drawn] != country[first]).all()
    assert (drawn - 8 != first).all()


def test_simulated_groups_give_sensible_chances():
    s = groups_from_matches(old_season(), pd.Timestamp("2018-11-13"))
    assert len(s.remaining) == 32  # match days 5 and 6
    p = simulate_groups(s, flat_draws(2000, clubs=32), np.random.default_rng(0))
    assert [round(p[r].sum(), 6) for r in p] == [16, 8, 4, 2, 1]


def test_snapshot_is_the_day_after_the_fifth_match():
    raw = old_season()
    day = snapshot_day(raw)
    done = raw[raw["date"] < day]
    counts = pd.concat([done["home"], done["away"]]).value_counts()
    assert (counts == 5).all()


def test_the_winner_is_found_after_penalties():
    raw = old_season()
    extra = ["home_goals_aet", "away_goals_aet", "home_pens", "away_pens"]
    raw[extra] = np.nan
    final = {**raw.iloc[0].to_dict(), "stage": "Final", "home": "00", "away": "10",
             "home_goals": 1, "away_goals": 1, "home_goals_aet": 1, "away_goals_aet": 1,
             "home_pens": 3, "away_pens": 4}  # fmt: skip
    got = stage_reached(pd.concat([raw, pd.DataFrame([final])], ignore_index=True))
    assert (got["10"], got["00"], got["20"]) == ("win", "final", "out")


def test_title_score_is_the_log_of_the_winners_chance():
    rows = []
    for season, chance in (("a", 0.5), ("b", 0.25)):
        for model in ("elo", "adjusted"):
            for club, p, stage in (("x", chance, "win"), ("y", 1 - chance, "final")):
                rows.append({"season": season, "model": model, "club": club, "win": p, "qf": 1.0,
                             "stage": stage})  # fmt: skip
    out = score(pd.DataFrame(rows))
    assert out["adjusted"]["winner_log_loss"] == pytest.approx(
        -np.log([0.5, 0.25]).mean(), abs=1e-3
    )
    assert out["adjusted"]["vs"]["elo"]["diff"] == 0
    assert out["adjusted"]["favourite_won"] == 1


def test_similar_teams_come_back_closest_first():
    cols = ["z_rating", "z_value", "z_experience", "z_form", "z_points"]
    past = pd.DataFrame(np.array([[2.0] * 5, [1.0] * 5, [np.nan] * 5, [-1.0] * 5]), columns=cols)
    past["club"] = ["far", "near", "unknown", "opposite"]
    out = analogs(pd.Series(dict.fromkeys(cols, 1.1)), past, 3)
    assert out["club"].tolist() == ["near", "far", "opposite"]
    assert out["distance"].iloc[0] == pytest.approx(0.1)


def test_players_match_on_birthday_and_name():
    born = pd.Timestamp("2000-05-05")
    players = pd.DataFrame(
        {"player_id": [1, 2, 3], "name": ["Vinicius Junior", "Someone Else", "João Pedro"],
         "date_of_birth": [born, born, pd.Timestamp("2001-01-01")]}
    )  # fmt: skip
    squad = pd.DataFrame(
        {"player": ["Vinícius Júnior", "Nobody Known", "Joao Pedro", "Vinicius Junior"],
         "born": [born, born, pd.Timestamp("2001-01-01"), pd.NaT]}
    )  # fmt: skip
    got = match_players(squad, players)
    assert (
        got.iloc[0] == 1 and got.iloc[2] == 3 and got.isna().tolist() == [False, True, False, True]
    )


def test_a_live_forecast_is_never_replaced_by_a_replayed_one(tmp_path):
    def day(kind, win, date="2027-01-19"):
        return pd.DataFrame({"date": [date], "kind": [kind], "club": ["x"], "win": [win]})

    path = tmp_path / "h.csv"
    save_history(path, day("replay", 0.1, "2026-12-10"))
    save_history(path, day("live", 0.2))
    save_history(path, day("live", 0.3))  # a second run on the same day
    out = save_history(path, day("replay", 0.9))
    assert out[["date", "win"]].to_numpy().tolist() == [["2026-12-10", 0.1], ["2027-01-19", 0.3]]
