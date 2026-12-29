"""Recent form: how much better than its rating has a club done lately?

A 3-0 win over a weak side says less than a 1-1 draw at a strong one, so each result is compared
with what the ratings expected. Form is the average surprise in goal difference over the last
matches in every competition we have, the newest counting most. 0 means "as good as its rating".
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

MATCHES = 10  # how far back to look
HALF_LIFE = 5.0  # a match this many games ago counts half
MAX_AGE_DAYS = 120  # nothing older: that was before the summer


def recent_form(
    rates: Callable[[pd.DataFrame], np.ndarray], history: pd.DataFrame, as_of: pd.Timestamp
) -> dict[str, float]:
    """Club -> average surprise, in goals per match. Clubs with no recent match are left out.
    `rates` gives the expected goals of the matches, from ratings fitted before `as_of`."""
    h = history[
        (history["date"] < as_of) & (history["date"] >= as_of - pd.Timedelta(days=MAX_AGE_DAYS))
    ]
    if h.empty:
        return {}
    expected = rates(h)
    surprise = (h["home_goals"] - h["away_goals"]).to_numpy() - (expected[:, 0] - expected[:, 1])
    long = pd.DataFrame(
        {
            "club": np.concatenate([h["home"], h["away"]]),
            "date": np.concatenate([h["date"], h["date"]]),
            "surprise": np.concatenate([surprise, -surprise]),
        }
    ).sort_values("date", ascending=False, kind="stable")
    ago = long.groupby("club").cumcount()
    long, ago = long[ago < MATCHES], ago[ago < MATCHES]
    w = 0.5 ** (ago / HALF_LIFE)
    total = (long["surprise"] * w).groupby(long["club"]).sum()
    # Dividing by the full weight pulls clubs with only a few matches toward 0.
    full = float((0.5 ** (np.arange(MATCHES) / HALF_LIFE)).sum())
    return (total / full).to_dict()
