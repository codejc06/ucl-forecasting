import numpy as np
import pandas as pd
import pytest

from ucl_forecaster.forecast.elo import EloModel, EloParams, mov_multiplier, ordered_logit


def make_matches(rows):
    df = pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = "2025-26"
    df["competition"] = "UCL"
    df["stage"] = "League"
    df["home_country"] = "AAA"
    df["away_country"] = "AAA"
    df["neutral"] = False
    return df


def test_mov_multiplier():
    assert [mov_multiplier(g) for g in (0, 1, -2, 3, 5)] == [1, 1, 1.5, 14 / 8, 16 / 8]


def test_ordered_logit_is_valid_and_symmetric():
    d = np.array([-300, 0, 300.0])
    p = ordered_logit(d, 0.006, 0.6)
    assert np.allclose(p.sum(axis=1), 1)
    assert p[1, 0] == pytest.approx(p[1, 2])  # level teams, neutral: symmetric
    assert p[0, 2] == pytest.approx(p[2, 0])
    assert p[2, 0] > p[1, 0] > p[0, 0]


def test_update_is_zero_sum_and_winner_gains():
    m = EloModel(EloParams(prior_strength=0))
    hist = make_matches([("2025-09-01", "A", "B", 2, 0)])
    m.fit(hist, pd.Timestamp("2025-09-02"))
    assert m.ratings["A"] > 1500 > m.ratings["B"]
    assert m.ratings["A"] + m.ratings["B"] == pytest.approx(3000)


def test_home_draw_costs_home_side():
    m = EloModel(EloParams(prior_strength=0, home_adv=100))
    m.fit(make_matches([("2025-09-01", "A", "B", 1, 1)]), pd.Timestamp("2025-09-02"))
    assert m.ratings["A"] < m.ratings["B"]  # A was expected to win at home


def test_new_team_gets_country_prior():
    m = EloModel(EloParams(prior_strength=0))
    m.ratings, m.country = {"X": 1700.0, "Y": 1600.0}, {"X": "ENG", "Y": "ENG"}
    assert m._prior("ENG") == pytest.approx(1650)
    assert m._prior("SMR") == 1500


def test_predict_does_not_mutate():
    m = EloModel()
    hist = make_matches([("2025-09-01", "A", "B", 3, 0)])
    m.fit(hist, pd.Timestamp("2025-09-02"))
    before = dict(m.ratings)
    m.predict_proba(make_matches([("2025-09-03", "A", "C", 0, 0)]))
    assert m.ratings == before
