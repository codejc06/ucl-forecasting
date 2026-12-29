"""The model that adds form and squad to Dixon-Coles, and the table it learns from."""

import numpy as np
import pandas as pd
import pytest

from ucl_forecaster.backtest import forecasts, outcome_probs, squad_rates
from ucl_forecaster.evidence import _season_rows, add_squads
from ucl_forecaster.experiment import Experiment, Seasons
from ucl_forecaster.forecast import AdjustedModel, AdjustmentParams, DixonColesModel
from ucl_forecaster.forecast.adjusted import fit_weights
from ucl_forecaster.forecast.recent import recent_form

CFG = Experiment(Seasons(["2023-24"], ["2024-25"]))
DAY = pd.Timestamp("2025-06-01")


def made_up_evidence(n: int = 3000, weight: float = 0.2) -> pd.DataFrame:
    """Matches where one unit more form really is worth `weight` log goals."""
    rng = np.random.default_rng(1)
    h, a = rng.normal(size=(2, n))
    lam, mu = 1.6 * np.exp(weight * (h - a)), 1.2 * np.exp(-weight * (h - a))
    return pd.DataFrame(
        {"date": pd.date_range("2012-09-01", periods=n), "dc_home": 1.6, "dc_away": 1.2,
         "season": np.where(np.arange(n) < n // 2, "2023-24", "2024-25"), "rho": -0.05,
         "form_home": h, "form_away": a, "home_goals": rng.poisson(lam),
         "away_goals": rng.poisson(mu), "elo_H": 0.5, "elo_D": 0.25, "elo_A": 0.25}
    )  # fmt: skip


def test_weights_find_a_real_effect_and_the_prior_shrinks_it():
    e = made_up_evidence()
    gap = (e["form_home"] - e["form_away"]).to_numpy()[:, None]
    rates = e[["dc_home", "dc_away"]].to_numpy()
    goals = e[["home_goals", "away_goals"]].to_numpy(float)
    b, cov = fit_weights(gap, rates, goals, prior_sd=1.0)
    assert b[0] == pytest.approx(0.2, abs=3 * cov[0, 0] ** 0.5)
    assert abs(fit_weights(gap, rates, goals, prior_sd=0.005)[0][0]) < abs(b[0])


def test_forecasts_do_not_depend_on_later_matches():
    e = made_up_evidence()
    later = e["date"] >= e["date"].iloc[2000]
    changed = e.copy()
    changed.loc[later, ["home_goals", "away_goals"]] = 9, 0
    a = squad_rates(e, ["form"], 0.1, ["2024-25"])
    b = squad_rates(changed, ["form"], 0.1, ["2024-25"])
    until = 2000 - 1500 + 1  # the first changed match is itself forecast before it is played
    assert np.array_equal(a[:until], b[:until]) and not np.array_equal(a, b)


def test_outcome_probs_agree_with_the_model(matches):
    m = DixonColesModel()
    m.fit(matches, DAY)
    f = matches[matches["competition"] == "UCL"]
    fast = outcome_probs(m.rates(f), np.full(len(f), m.rho))
    assert np.allclose(fast, m.predict_proba(f), atol=1e-9)


def test_table_rows_only_use_earlier_matches(matches):
    """Same past, absurd future: every column except the results themselves must stay the same."""
    matches = matches.copy()
    matches.loc[matches.index < len(matches) // 3, "season"] = "2023-24"
    whole = _season_rows((CFG, matches, "2024-25"))
    cut = sorted(whole["date"].unique())[6]
    changed = matches.copy()
    changed.loc[changed["date"] >= cut, ["home_goals", "away_goals"]] = 9, 0
    again = _season_rows((CFG, changed, "2024-25"))
    keep = [c for c in whole if c not in ("home_goals", "away_goals")]
    upto = whole["date"] <= cut
    pd.testing.assert_frame_equal(whole.loc[upto, keep], again.loc[upto, keep])


def test_form_rewards_beating_expectations_and_ignores_the_future(matches):
    day = matches["date"].iloc[len(matches) // 2]
    history = matches[matches["date"] < day]
    m = DixonColesModel()
    m.fit(history, day)
    form = recent_form(m.rates, history, day)
    assert recent_form(m.rates, matches, day) == form
    better = history.copy()
    last = better["home"].eq("arsenal")
    better.loc[better.index[last][-1], ["home_goals", "away_goals"]] = 8, 0
    assert recent_form(m.rates, better, day)["arsenal"] > form["arsenal"]
    assert recent_form(m.rates, history, day + pd.Timedelta(days=365)) == {}


def adjusted(matches, squads=None, features=("form",)) -> AdjustedModel:
    evidence = made_up_evidence()
    evidence[["value_home", "value_away"]] = evidence[["form_home", "form_away"]]
    m = AdjustedModel(evidence, None, AdjustmentParams(list(features)), squads)
    m.fit(matches, evidence["date"].max())
    return m


def test_a_better_squad_raises_the_chance_and_an_unknown_one_changes_nothing(matches):
    f = matches[matches["competition"] == "UCL"].head(1)
    home = f["home"].iloc[0]

    def p(squads):
        return adjusted(matches, squads, ["value"]).predict_proba(f)[0, 0]

    plain = DixonColesModel()
    plain.fit(matches, made_up_evidence()["date"].max())
    assert p(lambda c, d: {}) == pytest.approx(plain.predict_proba(f)[0, 0])
    assert p(lambda c, d: {"value": 2.0 if c == home else 0.0}) > plain.predict_proba(f)[0, 0]


def test_strengths_for_the_simulator_give_the_same_goals_as_rates(matches):
    clubs = [(c, "") for c in sorted(set(matches["home"]))]
    m = adjusted(matches)
    m.form = {c: i / 10 for i, (c, _) in enumerate(clubs)}
    f = matches[matches["competition"] == "UCL"].head(5)
    att, dfn = m.point_strengths(clubs)
    at = {c: i for i, (c, _) in enumerate(clubs)}
    h, a = f["home"].map(at), f["away"].map(at)
    lam = np.exp(m.mu + m.home_adv + att[h] - dfn[a])
    assert np.allclose(lam, m.rates(f)[:, 0])


def test_unknown_squads_leave_the_match_in_the_table():
    rows = pd.DataFrame({"home": ["a"], "away": ["b"], "date": [DAY]})
    out = add_squads(rows, pd.DataFrame({"club": ["a"], "date": [DAY], "value": [1.0]}))
    assert out["value_home"].iloc[0] == 1.0 and np.isnan(out["value_away"].iloc[0])


def test_backtest_scores_every_variant_on_the_same_matches():
    test, p, y = forecasts(made_up_evidence(), ["2024-25"], {"form": ["form"]}, 0.1)
    assert set(p) == {"elo", "dixon_coles", "form"}
    assert all(q.shape == (len(test), 3) and np.allclose(q.sum(1), 1) for q in p.values())
    assert len(y) == 1500
