"""Shared test data. Numerical libraries get one thread each: the arrays here are tiny, and
threads fighting over cores make the tests several times slower."""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

TEAMS = {"arsenal": "ENG", "chelsea": "ENG", "liverpool": "ENG", "real-madrid": "ESP",
         "barcelona": "ESP", "sevilla": "ESP", "psg": "FRA", "lyon": "FRA"}  # fmt: skip


@pytest.fixture(scope="module")
def matches():
    """Two seasons-worth of weekly rounds: league games plus a UCL round every third week."""
    rng = np.random.default_rng(0)
    rows, teams = [], list(TEAMS)
    for week in range(60):
        order = rng.permutation(teams)
        ucl = week % 3 == 0
        for h, a in zip(order[::2], order[1::2], strict=True):
            rows.append(
                {
                    "date": pd.Timestamp("2024-08-10") + pd.Timedelta(days=7 * week),
                    "season": "2024-25",
                    "competition": "UCL" if ucl else "ENG1",
                    "stage": "League, Matchday 1" if ucl else "Matchday 1",
                    "home": h,
                    "away": a,
                    "home_country": TEAMS[h],
                    "away_country": TEAMS[a],
                    "home_goals": int(rng.poisson(1.6)),
                    "away_goals": int(rng.poisson(1.1)),
                    "neutral": False,
                }
            )
    return pd.DataFrame(rows)
