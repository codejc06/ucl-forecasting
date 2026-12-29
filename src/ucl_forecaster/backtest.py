"""Walk-forward scoring of the match models on the evidence table.

Every row of the table was made using only earlier matches (see evidence.py), and the squad
weights are refitted before each match day on the rows before it. So each forecast here is one
that could really have been made that morning. All models are scored on the same matches.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .forecast.adjusted import fit_weights, gaps
from .forecast.base import outcome_index
from .forecast.dixon_coles import tau
from .metrics import calibration_table, paired_bootstrap, per_match_log_loss, score_all


def outcome_probs(rates: np.ndarray, rho: np.ndarray, max_goals: int = 12) -> np.ndarray:
    """(matches, 3) home/draw/away probabilities from expected goals, all matches at once."""
    g = np.arange(max_goals + 1)
    lam, mu = rates[:, :1], rates[:, 1:]
    ph = np.exp(g * np.log(lam) - lam - gammaln(g + 1))
    pa = np.exp(g * np.log(mu) - mu - gammaln(g + 1))
    grid = ph[:, :, None] * pa[:, None, :]
    grid *= tau(g[:, None], g[None, :], lam[:, :, None], mu[:, :, None], rho[:, None, None])
    grid = np.clip(grid, 0, None)
    grid /= grid.sum(axis=(1, 2), keepdims=True)
    home, draw = np.tril(grid, -1).sum(axis=(1, 2)), np.trace(grid, axis1=1, axis2=2)
    return np.column_stack([home, draw, 1 - home - draw])


def squad_rates(
    e: pd.DataFrame, features: Sequence[str], prior_sd: float, seasons: Sequence[str]
) -> np.ndarray:
    """Expected goals of the squad model for the matches of `seasons`, walking forward."""
    e = e.sort_values("date", kind="stable")
    gap, rates = gaps(e, list(features)), e[["dc_home", "dc_away"]].to_numpy()
    goals, date = e[["home_goals", "away_goals"]].to_numpy(float), e["date"].to_numpy()
    wanted = e["season"].isin(seasons).to_numpy()
    out = rates.copy()
    for day in np.unique(date[wanted]):
        past, today = date < day, wanted & (date == day)
        scale = np.where(gap[past].std(axis=0) > 1e-9, gap[past].std(axis=0), 1.0)
        b, _ = fit_weights(gap[past] / scale, rates[past], goals[past], prior_sd)
        shift = np.exp(gap[today] / scale @ b)
        out[today] *= np.column_stack([shift, 1 / shift])
    return out[wanted]


def forecasts(
    e: pd.DataFrame, seasons: Sequence[str], variants: dict[str, list[str]], prior_sd: float
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """The matches of `seasons`, each model's probabilities, and the outcomes."""
    e = e.sort_values("date", kind="stable").reset_index(drop=True)
    test = e[e["season"].isin(seasons)].reset_index(drop=True)
    rho = test["rho"].to_numpy()
    p = {
        "elo": test[["elo_H", "elo_D", "elo_A"]].to_numpy(),
        "dixon_coles": outcome_probs(test[["dc_home", "dc_away"]].to_numpy(), rho),
    }
    for name, features in variants.items():
        p[name] = outcome_probs(squad_rates(e, features, prior_sd, seasons), rho)
    return test, p, outcome_index(test["home_goals"], test["away_goals"])


def report(
    test: pd.DataFrame, p: dict[str, np.ndarray], y: np.ndarray, references: Sequence[str]
) -> dict[str, Any]:
    """Scores overall and per season, calibration, and the difference to each reference model
    with a paired bootstrap interval."""
    loss = {name: per_match_log_loss(q, y) for name, q in p.items()}
    out: dict[str, Any] = {}
    for name, q in p.items():
        out[name] = {
            "overall": score_all(q, y),
            "by_season": {
                s: round(float(loss[name][(test["season"] == s).to_numpy()].mean()), 4)
                for s in test["season"].unique()
            },
            "calibration": calibration_table(q, y),
        }
        for r in references:
            if r != name and r in p:
                out[name][f"vs_{r}"] = paired_bootstrap(loss[name], loss[r])
    return out
