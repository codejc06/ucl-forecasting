"""Elo ratings with home advantage, goal-margin scaling, season regression,
and an ordered-logit layer that turns a rating gap into home/draw/away probabilities.

Plain Elo only gives an expected score (P(win) + 0.5 * P(draw)), so it has no
opinion on draws. We map the pre-match rating gap d to three probabilities with

    P(home) = sigmoid(a * d - c)
    P(away) = sigmoid(-a * d - c)
    P(draw) = 1 - P(home) - P(away)

and fit (a, c) by maximum likelihood on past matches only, every time `fit` is called.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .base import MatchModel


@dataclass
class EloParams:
    # Defaults picked by `ucl-backtest tune-elo` on 2021-22..2023-24 (UCL matches only).
    # The optimum is flat: everything with k in 50-80 and home_adv in 100-125 is within
    # 0.001 log loss, so we take a round value in the middle rather than the grid corner.
    k: float = 60.0  # update size (high: clubs play only ~8-15 European games a season)
    home_adv: float = 100.0  # Elo points added to the home side (0 at neutral venues)
    mov: bool = True  # scale updates by goal margin (World Football Elo style)
    season_regress: float = (
        0.0  # fraction pulled back toward the prior between seasons (tuned to 0)
    )
    base_rating: float = 1500.0  # prior for a club from a country we have never seen
    prior_strength: float = (
        1.0  # how many "virtual clubs" at base_rating to mix into the country mean
    )
    calib_warmup: int = 300  # skip the first N matches when fitting (a, c): ratings are uninformed


def mov_multiplier(goal_diff: int) -> float:
    n = abs(goal_diff)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    return (11 + n) / 8


def ordered_logit(d: np.ndarray, a: float, c: float) -> np.ndarray:
    ph = expit(a * d - c)
    pa = expit(-a * d - c)
    pd_ = np.clip(1 - ph - pa, 1e-6, 1)
    p = np.column_stack([ph, pd_, pa])
    return p / p.sum(axis=1, keepdims=True)


def fit_ordered_logit(d: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Max-likelihood (a, c). c is parametrised as exp(log_c) so the draw band stays positive."""

    def nll(theta):
        a, c = theta[0], np.exp(theta[1])
        p = ordered_logit(d, a, c)
        return -np.log(p[np.arange(len(y)), y]).mean()

    res = minimize(
        nll,
        x0=[np.log(10) / 400, np.log(0.5)],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000},
    )
    return float(res.x[0]), float(np.exp(res.x[1]))


class EloModel(MatchModel):
    name = "elo"

    def __init__(self, params: EloParams | None = None):
        self.p = params or EloParams()
        self.ratings: dict[str, float] = {}
        self.country: dict[str, str] = {}
        self.last_season: dict[str, str] = {}
        self._n_seen = 0
        self._diffs: list[float] = []  # pre-match rating gap for each processed match
        self._outcomes: list[int] = []
        self.a, self.c = float(np.log(10)) / 400, 0.5

    # --- ratings -------------------------------------------------------------
    def _prior(self, country: str, exclude: str | None = None) -> float:
        vals = [
            r for t, r in self.ratings.items() if self.country.get(t) == country and t != exclude
        ]
        n, k = len(vals), self.p.prior_strength
        if n == 0:
            return self.p.base_rating
        return (sum(vals) + k * self.p.base_rating) / (n + k)

    def _rating(self, team: str, country: str, season: str) -> float:
        if team not in self.ratings:
            self.ratings[team] = self._prior(country)
            self.country[team] = country
        elif self.last_season.get(team) != season:
            # New season: shrink toward the country prior (squads change between seasons).
            prior = self._prior(self.country[team], exclude=team)
            r = self.ratings[team]
            self.ratings[team] = prior + (1 - self.p.season_regress) * (r - prior)
        self.last_season[team] = season
        return self.ratings[team]

    def _gap(self, rh: float, ra: float, neutral: bool) -> float:
        return rh - ra + (0.0 if neutral else self.p.home_adv)

    def _update(self, row) -> None:
        rh = self._rating(row.home, row.home_country, row.season)
        ra = self._rating(row.away, row.away_country, row.season)
        d = self._gap(rh, ra, row.neutral)
        expected = 1 / (1 + 10 ** (-d / 400))
        gd = row.home_goals - row.away_goals
        actual = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
        k = self.p.k * (mov_multiplier(gd) if self.p.mov else 1.0)
        delta = k * (actual - expected)
        self.ratings[row.home] = rh + delta
        self.ratings[row.away] = ra - delta
        self._diffs.append(d)
        self._outcomes.append(0 if gd > 0 else 1 if gd == 0 else 2)

    # --- MatchModel ----------------------------------------------------------
    def update(self, history: pd.DataFrame) -> None:
        """Bring the ratings up to date without refitting the probability layer."""
        if len(history) < self._n_seen:
            raise ValueError(
                "EloModel.fit expects a growing history; create a new model to restart"
            )
        for row in history.iloc[self._n_seen :].itertuples(index=False):
            self._update(row)
        self._n_seen = len(history)

    def fit(self, history: pd.DataFrame, as_of: pd.Timestamp) -> None:
        self.update(history)
        w = self.p.calib_warmup
        if len(self._diffs) - w >= 50:
            self.a, self.c = fit_ordered_logit(
                np.array(self._diffs[w:]), np.array(self._outcomes[w:])
            )

    def rating_gaps(self, fixtures: pd.DataFrame) -> np.ndarray:
        """Home rating minus away rating (plus home advantage) before each fixture."""
        d = np.empty(len(fixtures))
        for i, row in enumerate(fixtures.itertuples(index=False)):
            # Peek without mutating state: season regression is applied as if the match were played.
            rh = self._peek(row.home, row.home_country, row.season)
            ra = self._peek(row.away, row.away_country, row.season)
            d[i] = self._gap(rh, ra, row.neutral)
        return d

    def predict_proba(self, fixtures: pd.DataFrame) -> np.ndarray:
        return ordered_logit(self.rating_gaps(fixtures), self.a, self.c)

    def _peek(self, team: str, country: str, season: str) -> float:
        if team not in self.ratings:
            return self._prior(country)
        r = self.ratings[team]
        if self.last_season.get(team) != season:
            prior = self._prior(self.country[team], exclude=team)
            r = prior + (1 - self.p.season_regress) * (r - prior)
        return r

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "team": list(self.ratings),
                "rating": list(self.ratings.values()),
                "country": [self.country[t] for t in self.ratings],
            }
        ).sort_values("rating", ascending=False, ignore_index=True)
