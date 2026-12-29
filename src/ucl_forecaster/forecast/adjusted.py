"""Dixon-Coles, then an adjustment for recent form (and, as a tested option, the squad).

Dixon-Coles averages over years of results, so a club that has just become much better or bought a
new team looks the same to it. This model asks past Champions League matches a simple question:
when one club was in better form than the other, by how much did it beat what Dixon-Coles expected?
The answer is one weight per feature, in log goals:

    log(home goals) = Dixon-Coles + sum over features of weight * (home - away)
    log(away goals) = Dixon-Coles - the same sum

Each weight has a prior centred on zero, so a feature has to earn its place, and all of them are
refitted before every match day on earlier matches only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .dixon_coles import DixonColesModel, DixonColesParams, StrengthDraws
from .recent import recent_form


@dataclass(frozen=True)
class AdjustmentParams:
    features: list[str] = field(default_factory=lambda: ["value", "depth", "experience", "form"])
    prior_sd: float = 0.1  # a typical gap in one feature moves goals by up to about 10-20%


def gaps(evidence: pd.DataFrame, features: list[str]) -> np.ndarray:
    """(matches, features): home minus away. Unknown for either club counts as no gap, which
    leaves the Dixon-Coles forecast as it is."""
    diff = [evidence[f"{f}_home"] - evidence[f"{f}_away"] for f in features]
    return np.nan_to_num(np.column_stack(diff).astype(float))


def fit_weights(
    gap: np.ndarray, rates: np.ndarray, goals: np.ndarray, prior_sd: float
) -> tuple[np.ndarray, np.ndarray]:
    """Best weights and their covariance: a Poisson regression on top of the Dixon-Coles rates,
    by Newton's method. `gap` must be scaled so that 1 is a typical size."""
    k = gap.shape[1]
    b, prior = np.zeros(k), np.eye(k) / prior_sd**2
    for _ in range(50):
        shift = np.exp(gap @ b)
        lam, mu = rates[:, 0] * shift, rates[:, 1] / shift
        slope = gap.T @ (goals[:, 0] - lam - goals[:, 1] + mu) - prior @ b
        curve = (gap * (lam + mu)[:, None]).T @ gap + prior
        step = np.linalg.solve(curve, slope)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b, np.linalg.inv(curve)


class AdjustedModel(DixonColesModel):
    """`evidence`: the table of past matches (evidence.py). `squads(club, day)`: a club's squad
    profile on a day; only needed if `features` has squad features."""

    name = "adjusted"

    def __init__(
        self,
        evidence: pd.DataFrame,
        params: DixonColesParams | None = None,
        adjustment: AdjustmentParams | None = None,
        squads: Callable[[str, pd.Timestamp], dict[str, float]] | None = None,
    ):
        super().__init__(params)
        adjustment = adjustment or AdjustmentParams()
        self.features, self.prior_sd = adjustment.features, adjustment.prior_sd
        self.squads = squads
        self._evidence = evidence.sort_values("date", kind="stable")
        self._gap = gaps(self._evidence, self.features)

    def fit(self, history: pd.DataFrame, as_of: pd.Timestamp) -> None:
        super().fit(history, as_of)
        self.as_of = as_of
        self.form = recent_form(super().rates, history, as_of)
        self.fit_adjustment(as_of)

    def fit_adjustment(self, as_of: pd.Timestamp) -> None:
        past = (self._evidence["date"] < as_of).to_numpy()
        e, gap = self._evidence[past], self._gap[past]
        k = len(self.features)
        if len(e) < 50:  # too little to learn from: stay with Dixon-Coles
            self.scale, self.weights, self.cov = np.ones(k), np.zeros(k), np.zeros((k, k))
            return
        self.scale = np.where(gap.std(axis=0) > 1e-9, gap.std(axis=0), 1.0)
        self.weights, self.cov = fit_weights(
            gap / self.scale,
            e[["dc_home", "dc_away"]].to_numpy(),
            e[["home_goals", "away_goals"]].to_numpy(float),
            self.prior_sd,
        )

    def _values(self, club: str) -> list[float]:
        known = self.squads(club, self.as_of) if self.squads else {}
        known = {**known, "form": self.form.get(club, np.nan)}
        return [known.get(f, np.nan) for f in self.features]

    def profile(self, clubs: list[str]) -> np.ndarray:
        """(clubs, features) on the forecast day, relative to the average of `clubs` and in the
        units of the weights. Unknown means average, so no adjustment."""
        x = np.array([self._values(c) for c in clubs], dtype=float)
        known = ~np.isnan(x)
        mean = np.where(known, x, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
        return np.where(known, x - mean, 0.0) / self.scale

    def contributions(self, clubs: list[str]) -> np.ndarray:
        """(clubs, features): what each feature adds to a club's strength, in log goals."""
        return self.profile(clubs) * self.weights

    def rates(self, fixtures: pd.DataFrame) -> np.ndarray:
        base = super().rates(fixtures)
        x = np.zeros((len(fixtures), len(self.features)))
        for i, r in enumerate(fixtures.itertuples(index=False)):
            if getattr(r, "competition", "UCL") == "UCL":
                x[i] = np.subtract(self._values(r.home), self._values(r.away))
        shift = np.exp(np.nan_to_num(x) / self.scale @ self.weights)
        return base * np.column_stack([shift, 1 / shift])

    # The home rate has home attack - away defence, and the away rate the reverse. Moving a club's
    # attack and defence by its own adjustment therefore gives exactly the formula at the top.
    def point_strengths(self, clubs: list[tuple[str, str]]) -> np.ndarray:
        return super().point_strengths(clubs) + self.contributions([c for c, _ in clubs]).sum(1)

    def strength_draws(
        self, clubs: list[tuple[str, str]], n: int, rng: np.random.Generator
    ) -> StrengthDraws:
        d = super().strength_draws(clubs, n, rng)
        weights = rng.multivariate_normal(self.weights, self.cov, size=n)
        shift = weights @ self.profile([c for c, _ in clubs]).T
        return StrengthDraws(d.mu, d.home_adv, d.rho, d.attack + shift, d.defence + shift)
