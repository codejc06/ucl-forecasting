import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from ucl_forecaster.forecast.dixon_coles import (
    DixonColesModel,
    DixonColesParams,
    _Data,
    neg_log_posterior,
    score_grid,
)


def make_matches(rows, country="AAA", competition="UCL"):
    df = pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])
    df["date"] = pd.to_datetime(df["date"])
    return df.assign(
        season="2025-26",
        competition=competition,
        stage="League",
        home_country=country,
        away_country=country,
        neutral=False,
    )


def simulate(n_teams=12, rounds=16, mu=0.2, home=0.25, seed=0):
    rng = np.random.default_rng(seed)
    att, dfn = rng.normal(0, 0.35, n_teams), rng.normal(0, 0.35, n_teams)
    rows = []
    for _ in range(rounds):
        for i in range(n_teams):
            for j in range(n_teams):
                if i != j:
                    x = rng.poisson(np.exp(mu + home + att[i] - dfn[j]))
                    y = rng.poisson(np.exp(mu + att[j] - dfn[i]))
                    rows.append(("2025-09-01", f"T{i}", f"T{j}", x, y))
    return make_matches(rows), att, dfn


def test_score_grid_sums_to_one_and_rho_moves_low_scores():
    plain, dc = score_grid(1.4, 1.1, 0.0), score_grid(1.4, 1.1, -0.1)
    assert plain.sum() == pytest.approx(1) and dc.sum() == pytest.approx(1)
    assert plain[2, 1] == pytest.approx(np.exp(-2.5) * 1.4**2 / 2 * 1.1, rel=1e-6)
    assert dc[0, 0] > plain[0, 0] and dc[1, 1] > plain[1, 1]  # more draws
    assert dc[1, 0] < plain[1, 0] and dc[0, 1] < plain[0, 1]
    assert dc[3, 2] == pytest.approx(plain[3, 2])


def test_analytic_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    n, nt, nc = 80, 6, 3
    home = rng.integers(0, nt, n)
    d = _Data(
        home=home,
        away=(home + rng.integers(1, nt, n)) % nt,
        country=np.array([0, 0, 1, 1, 2, 2]),
        dom=rng.integers(0, 2, n),
        at_home=rng.integers(0, 2, n).astype(float),
        x=rng.integers(0, 4, n).astype(float),
        y=rng.integers(0, 4, n).astype(float),
        w=rng.uniform(0.2, 1, n),
    )
    theta = np.concatenate([[0.2, 0.3, 0.2, 0.1, -0.05], rng.normal(0, 0.2, 2 * nt + 2 * nc)])
    p = DixonColesParams()
    err = check_grad(
        lambda t: neg_log_posterior(t, d, nc, p)[0],
        lambda t: neg_log_posterior(t, d, nc, p)[1],
        theta,
    )
    assert err < 1e-3


def test_recovers_known_strengths():
    df, att, dfn = simulate()
    m = DixonColesModel(DixonColesParams(sigma_team=1.0))
    m.fit(df, pd.Timestamp("2025-09-02"))
    est_a = np.array([m.attack[f"T{i}"] for i in range(len(att))])
    est_d = np.array([m.defence[f"T{i}"] for i in range(len(dfn))])
    assert np.corrcoef(est_a, att)[0, 1] > 0.95
    assert np.corrcoef(est_d, dfn)[0, 1] > 0.95
    assert m.home_adv == pytest.approx(0.25, abs=0.08)
    assert abs(m.rho) < 0.06  # simulated without a low-score correction


def test_recent_form_outweighs_old_results():
    rows = [("2020-09-01", "A", "B", 4, 0)] * 10 + [("2025-09-01", "A", "B", 0, 4)] * 10
    m = DixonColesModel(DixonColesParams(half_life_days=365))
    m.fit(make_matches(rows), pd.Timestamp("2025-09-02"))
    assert m.attack["B"] > m.attack["A"]


def test_unseen_club_gets_its_country_level():
    strong = make_matches([("2025-09-01", "A", "B", 3, 3)] * 10, country="ENG")
    european = make_matches([("2025-09-01", "A", "Z", 4, 0)] * 10).assign(
        home_country="ENG", away_country="SMR"
    )
    m = DixonColesModel()
    m.fit(pd.concat([strong, european]), pd.Timestamp("2025-09-02"))
    new = make_matches([("2025-09-03", "NewEng", "NewSmr", 0, 0)]).assign(
        home_country="ENG", away_country="SMR", neutral=True
    )
    p = m.predict_proba(new)[0]
    assert p.sum() == pytest.approx(1)
    assert p[0] > p[2]


def test_neutral_match_between_equals_is_symmetric():
    df, *_ = simulate(n_teams=4, rounds=2)
    m = DixonColesModel()
    m.fit(df, pd.Timestamp("2025-09-02"))
    f = make_matches([("2025-09-03", "New1", "New2", 0, 0)]).assign(neutral=True)
    p = m.predict_proba(f)[0]
    assert p[0] == pytest.approx(p[2])
