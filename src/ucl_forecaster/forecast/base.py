"""The interface every match model implements, so the backtests can treat
Elo, Dixon-Coles and the adjusted model the same way.

Contract
--------
* `fit(history, as_of)` gets every match played strictly before `as_of`, sorted by date.
  It may be called many times with a growing history (walk-forward). Online models
  (Elo) can process only the new rows; batch models (Dixon-Coles) refit from scratch
  and can use `as_of` for time-decay weights.
* `predict_proba(fixtures)` returns an (n, 3) array of [home win, draw, away win]
  probabilities for the 90-minute result. Rows must sum to 1.

Columns a model can rely on: date, season, competition, stage, home, away,
home_country, away_country, home_goals, away_goals, neutral.
`fixtures` has the same columns, but models must not read the goal columns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

OUTCOMES = ("H", "D", "A")


def outcome_index(home_goals, away_goals) -> np.ndarray:
    """0 = home win, 1 = draw, 2 = away win."""
    hg = np.asarray(home_goals)
    ag = np.asarray(away_goals)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


class MatchModel(ABC):
    name: str = "model"

    @abstractmethod
    def fit(self, history: pd.DataFrame, as_of: pd.Timestamp) -> None: ...

    @abstractmethod
    def predict_proba(self, fixtures: pd.DataFrame) -> np.ndarray: ...
