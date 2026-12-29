import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chisquare

from ucl_forecaster.forecast.dixon_coles import (
    DixonColesModel,
    DixonColesParams,
    StrengthDraws,
    score_grid,
)
from ucl_forecaster.tournament import (
    ROUNDS,
    Season,
    _Knockout,
    rank_table,
    sample_scores,
    season_from_matches,
    simulate,
)


def fixtures_36():
    """144 matches, 8 per club, 4 of them at home."""
    return np.array([(i, (i + d) % 36) for i in range(36) for d in (1, 2, 3, 4)])


def flat_draws(n, attack=None, clubs=36):
    att = np.zeros(clubs) if attack is None else attack
    return StrengthDraws(np.full(n, 0.2), np.full(n, 0.25), np.full(n, -0.05),
                         np.tile(att, (n, 1)), np.zeros((n, clubs)))  # fmt: skip


def season(goals=None, **kw):
    goals = np.full((144, 2), -1) if goals is None else goals
    return Season([f"T{i}" for i in range(36)], ["X"] * 36, fixtures_36(), goals, **kw)


def test_sampled_scores_follow_the_dixon_coles_grid():
    n = 200_000
    x, y = sample_scores(np.full(n, 1.4), np.full(n, 0.9), np.full(n, -0.12),
                         np.random.default_rng(0))  # fmt: skip
    want = score_grid(1.4, 0.9, -0.12)[:4, :4]
    got = np.array([[np.sum((x == i) & (y == j)) for j in range(4)] for i in range(4)])
    want = want / want.sum() * got.sum()
    assert chisquare(got.ravel(), want.ravel()).pvalue > 0.001


def test_every_round_has_the_right_number_of_clubs():
    r = simulate(season(), flat_draws(400), np.random.default_rng(0))
    sizes = dict(zip(ROUNDS, [8, 16, 12, 16, 8, 4, 2, 1], strict=True))
    assert {k: v.sum() / r.n for k, v in r.counts.items()} == sizes
    assert (r.position.sum(axis=0) == r.n).all() and (r.position.sum(axis=1) == r.n).all()


def test_equal_clubs_have_equal_chances():
    r = simulate(season(), flat_draws(20_000), np.random.default_rng(0))
    assert np.abs(r.counts["win"] / r.n - 1 / 36).max() < 0.006


def test_stronger_club_wins_more():
    attack = np.zeros(36)
    attack[7] = 1.0
    r = simulate(season(), flat_draws(500, attack), np.random.default_rng(0))
    assert r.counts["win"].argmax() == 7 and r.counts["win"][7] / r.n > 0.3


def table_of(rows, clubs):
    f = np.array([r[:2] for r in rows])
    g = np.array([r[2:] for r in rows])
    rng = np.random.default_rng(0)
    return rank_table(f, g[None, :, 0], g[None, :, 1], rng, clubs)[0].tolist()


def test_tie_breakers_in_order():
    # 0 and 1 both win once. Equal goal difference, but 1 scored more.
    assert table_of([(0, 2, 1, 0), (1, 3, 3, 2)], 4)[:2] == [1, 0]
    # Same score, but 1 did it away: more away goals.
    assert table_of([(0, 2, 2, 1), (3, 1, 1, 2)], 4)[:2] == [1, 0]
    # Points come before goal difference.
    assert table_of([(0, 1, 1, 0), (2, 3, 9, 9)], 4)[0] == 0


def test_opponents_points_break_a_full_tie():
    # 0 and 1 have identical results; 0's victim (2) also won a match, 1's victim (3) lost one.
    rows = [(0, 2, 1, 0), (1, 3, 1, 0), (2, 4, 1, 0), (5, 3, 1, 0)]
    order = table_of(rows, 6)
    assert order.index(0) < order.index(1)


def test_bracket_only_allows_real_pairings():
    n = 300
    ko = _Knockout(season(), flat_draws(n), np.random.default_rng(1))
    table = np.tile(np.arange(36), (n, 1))  # club i finished in place i + 1
    rounds = ko.run(table)
    allowed = {0: {14, 15, 16, 17}, 2: {12, 13, 18, 19}, 4: {10, 11, 20, 21}, 6: {8, 9, 22, 23}}
    hosts, guests = rounds["r16"][:, :8], rounds["r16"][:, 8:]
    for h, g in zip(hosts.ravel(), guests.ravel(), strict=True):
        assert g in allowed[h - h % 2]
    # 1st and 2nd are in opposite halves: they can only meet in the final.
    for sf, final in zip(rounds["sf"], rounds["final"], strict=True):
        if {0, 1} <= set(sf):
            assert not {0, 1} <= {sf[0], sf[2]} and not {0, 1} <= {sf[1], sf[3]}
        assert set(final) <= set(sf)


def test_known_results_are_never_simulated():
    goals = np.random.default_rng(3).poisson(3, (144, 2))  # varied enough to leave no full ties
    s = season(goals)
    order = rank_table(s.fixtures, goals[None, :, 0], goals[None, :, 1], np.random.default_rng(0))
    ninth, last = int(order[0, 8]), int(order[0, 23])
    pair = frozenset((ninth, last))
    s.drawn = {"playoff": {pair}}
    s.legs = {(last, ninth): (5, 0), (ninth, last): (0, 0)}
    s.winners = {("playoff", pair): last}
    r = simulate(s, flat_draws(500), np.random.default_rng(0))
    assert r.counts["r16"][last] == r.n and r.counts["r16"][ninth] == 0
    assert r.counts["top8"].max() == r.n  # the table is final


def ucl_rows(ko):
    f = fixtures_36()
    rows = [
        {"date": "2025-10-01", "stage": "League, Matchday 1", "home": f"T{h:02d}",
         "away": f"T{a:02d}", "home_goals": 1, "away_goals": 0}
        for h, a in f
    ]  # fmt: skip
    df = pd.DataFrame(rows + ko)
    for c in ("home_goals_aet", "away_goals_aet", "home_pens", "away_pens"):
        if c not in df:
            df[c] = np.nan
    df["home_country"] = df["away_country"] = "X"
    return df.assign(date=pd.to_datetime(df["date"]))


def test_season_reads_ties_settled_after_extra_time_and_penalties():
    ko = [
        dict(date="2026-02-17", stage="Playoffs, Matchday 1", home="T01", away="T02",
             home_goals=2, away_goals=0),
        dict(date="2026-02-25", stage="Playoffs, Matchday 2", home="T02", away="T01",
             home_goals=2, away_goals=0, home_goals_aet=3, away_goals_aet=0),
        dict(date="2026-03-10", stage="Finals, Round of 16", home="T03", away="T04",
             home_goals=1, away_goals=1),
        dict(date="2026-03-17", stage="Finals, Round of 16", home="T04", away="T03",
             home_goals=0, away_goals=0, home_goals_aet=0, away_goals_aet=0,
             home_pens=2, away_pens=4),
        dict(date="2026-04-07", stage="Finals, Quarterfinals", home="T05", away="T06",
             home_goals=1, away_goals=0),
    ]  # fmt: skip
    s = season_from_matches(ucl_rows(ko))
    assert s.winners == {
        ("playoff", frozenset((1, 2))): 2,
        ("r16", frozenset((3, 4))): 3,
    }
    assert s.drawn["qf"] == {frozenset((5, 6))}


def test_as_of_hides_results_and_pairings():
    ko = [dict(date="2026-02-17", stage="Playoffs, Matchday 1", home="T01", away="T02",
               home_goals=2, away_goals=0)]  # fmt: skip
    s = season_from_matches(ucl_rows(ko), pd.Timestamp("2025-10-01"))
    assert len(s.remaining) == 144 and not s.drawn and not s.legs


def test_season_rejects_a_broken_fixture_list():
    with pytest.raises(ValueError, match="144"):
        season_from_matches(ucl_rows([]).iloc[1:])


def test_parameter_draws_match_the_fit_and_shrink_with_data(matches):
    m = DixonColesModel(DixonColesParams(sigma_team=0.4))
    spread = []
    for data in (matches[matches["date"] < "2024-11-01"], matches):
        m.fit(data, pd.Timestamp("2025-12-01"))
        clubs = [("arsenal", "ENG"), ("psg", "FRA"), ("nobody", "ZZZ")]
        d = m.strength_draws(clubs, 20_000, np.random.default_rng(0))
        assert d.attack[:, 0].mean() == pytest.approx(m.attack["arsenal"], abs=0.02)
        assert d.attack[:, 2].std() > d.attack[:, 0].std()  # an unknown club is least certain
        spread.append(d.attack[:, 0].std())
    assert spread[1] < spread[0]


def test_laplace_covariance_matches_a_known_answer():
    """Many matches between two clubs: the spread should be close to the textbook 1/sqrt(goals)."""
    rng = np.random.default_rng(0)
    rows = [
        {"date": pd.Timestamp("2025-01-01"), "home": h, "away": a, "competition": "UCL",
         "home_country": "X", "away_country": "X", "neutral": True,
         "home_goals": rng.poisson(1.5), "away_goals": rng.poisson(1.5)}
        for h, a in itertools.islice(itertools.cycle([("A", "B"), ("B", "A")]), 2000)
    ]  # fmt: skip
    m = DixonColesModel(DixonColesParams(half_life_days=1e9, use_rho=False))
    m.fit(pd.DataFrame(rows), pd.Timestamp("2025-01-02"))
    d = m.strength_draws([("A", "X"), ("B", "X")], 40_000, rng)
    log_rate = d.mu + d.attack[:, 0] - d.defence[:, 1]  # A's scoring rate against B
    goals = sum(r["home_goals"] if r["home"] == "A" else r["away_goals"] for r in rows)
    assert log_rate.std() == pytest.approx(1 / np.sqrt(goals), rel=0.1)


def test_real_2025_26_season():
    """The real table, bracket and winner come out of the real results."""
    path = Path(__file__).parent / "fixtures" / "ucl_2025_26.csv"
    raw = pd.read_csv(path, parse_dates=["date"])
    s = season_from_matches(raw)
    rng = np.random.default_rng(0)
    order = rank_table(s.fixtures, s.goals[None, :, 0], s.goals[None, :, 1], rng)[0]
    names = [s.teams[i] for i in order]
    assert names[:4] == ["arsenal", "bayern-munchen", "liverpool", "tottenham-hotspur"]
    assert names[8] == "real-madrid" and names[23:25] == ["benfica", "marseille"]

    r = simulate(s, flat_draws(200), rng)
    assert r.counts["win"][s.teams.index("psg")] == r.n
    # After the first semi-final leg, only the four real semi-finalists can still win, and the
    # code keeps PSG and Bayern in the same tie.
    s = season_from_matches(raw, pd.Timestamp("2026-04-29"))
    r = simulate(s, flat_draws(400), rng)
    alive = {s.teams[i] for i in np.flatnonzero(r.counts["win"])}
    assert alive == {"arsenal", "bayern-munchen", "psg", "atletico-madrid"}
    pair = [s.teams.index("psg"), s.teams.index("bayern-munchen")]
    assert r.counts["final"][pair].sum() == r.n  # exactly one of them reaches the final
