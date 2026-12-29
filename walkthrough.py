"""One match, step by step: from the raw results to a forecast. Start reading the project here.

Run it with `python walkthrough.py`, or put a breakpoint anywhere (click left of a line number)
and press F5 in VS Code. Then hover over a variable to see what is inside.

The example is the 2026 final, PSG v Arsenal. Change DATE, HOME and AWAY to follow another match;
team ids are in data/processed/teams.csv.
"""

import numpy as np
import pandas as pd

from ucl_forecaster.backtest import outcome_probs
from ucl_forecaster.config import load_settings
from ucl_forecaster.evidence import load_evidence
from ucl_forecaster.experiment import load_experiment
from ucl_forecaster.forecast import DixonColesModel, EloModel
from ucl_forecaster.forecast.adjusted import fit_weights, gaps
from ucl_forecaster.forecast.data import load_matches
from ucl_forecaster.metrics import log_loss

DATE, HOME, AWAY = pd.Timestamp("2026-05-30"), "psg", "arsenal"


def step(title: str) -> None:
    print(f"\n--- {title} " + "-" * max(0, 80 - len(title)))


step("1. Load every match, in one format")
matches = load_matches(competitions=None)
print(f"{len(matches):,} played matches, {matches['competition'].nunique()} competitions")
print(matches[["date", "competition", "home", "away", "home_goals", "away_goals"]].tail(3))

step("2. Hide the future: keep only matches before the one we forecast")
history = matches[matches["date"] < DATE]
row = matches[(matches["date"] == DATE) & (matches["home"] == HOME) & (matches["away"] == AWAY)]
if row.empty:
    raise SystemExit(f"no match {HOME} v {AWAY} on {DATE.date()}: check the date and team ids")
fixture = row.drop(columns=["home_goals", "away_goals"])  # the model never gets the score
print(f"{len(history):,} matches left, the last one on {history['date'].max().date()}")

settings = load_experiment()  # reads config.yaml

step("3. Elo: one rating per club")
elo = EloModel(settings.elo)
elo.fit(history, as_of=DATE)
print(f"{HOME} {elo.ratings[HOME]:.0f}, {AWAY} {elo.ratings[AWAY]:.0f}")
print("home / draw / away:", elo.predict_proba(fixture)[0].round(3))

step("4. Dixon-Coles: an attack and a defence per club")
dc = DixonColesModel(settings.dixon_coles)
dc.fit(history, as_of=DATE)
for club in (HOME, AWAY):
    print(f"{club}: attack {dc.attack[club]:+.2f}, defence {dc.defence[club]:+.2f}")
expected_home, expected_away = dc.rates(fixture)[0]
print(f"expected goals: {expected_home:.2f} - {expected_away:.2f}")

step("5. Expected goals become a chance for every scoreline")
grid = dc.predict_grids(fixture)[0]  # grid[2, 1] is the chance of 2-1
print(pd.DataFrame(100 * grid[:5, :5]).round(1).to_string())
print(f"rows: {HOME} goals, columns: {AWAY} goals, in percent")

step("6. Add up the grid: below the diagonal, on it, above it")
forecast = np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])
print("home / draw / away:", forecast.round(3))

step("7. Adjust for form and squad, by what they were worth in earlier matches")
features = settings.adjustment.features
evidence = load_evidence(settings, matches, load_settings().cache_dir)  # what was known each day
earlier = evidence[evidence["date"] < DATE]
gap = gaps(earlier, features)
scale = gap.std(axis=0)
weights, _ = fit_weights(
    gap / scale,
    earlier[["dc_home", "dc_away"]].to_numpy(),
    earlier[["home_goals", "away_goals"]].to_numpy(float),
    settings.adjustment.prior_sd,
)
today = evidence[(evidence["date"] == DATE) & (evidence["home"] == HOME)]
push = gaps(today, features)[0] / scale * weights
for name, value in zip(features, push, strict=True):
    print(f"{name:11} moves {HOME}'s expected goals by {np.expm1(value):+.1%}")
expected_home *= np.exp(push.sum())
expected_away /= np.exp(push.sum())
print(f"expected goals: {expected_home:.2f} - {expected_away:.2f}")
forecast = outcome_probs(np.array([[expected_home, expected_away]]), np.array([dc.rho]))[0]
print("home / draw / away:", forecast.round(3))

step("8. Now look at the result, and score the forecast")
home_goals, away_goals = row[["home_goals", "away_goals"]].iloc[0]
result = 0 if home_goals > away_goals else 1 if home_goals == away_goals else 2
print(f"after 90 minutes: {home_goals}-{away_goals}, so we gave this result {forecast[result]:.1%}")
print(f"log loss {log_loss(forecast[None], np.array([result])):.3f} (guessing 1/3 each: 1.099)")
