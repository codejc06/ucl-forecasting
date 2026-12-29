"""The Champions League as it was from 2011-12 to 2023-24, to replay past seasons.

32 clubs in eight groups of four, six matches each. Two per group go to the round of 16, where
group winners are drawn against runners-up of another group and another country and host the second
leg. From the quarter-finals the draw is free. Until 2020-21 away goals decided level ties.

Clubs level on points are ranked by the matches between them first. What we leave out: re-ranking
when that splits a three-way tie only in part, and the single-leg rounds of August 2020, which
nobody could have known about in November 2019.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .forecast.dixon_coles import StrengthDraws
from .tournament import CHUNK, Season, _Knockout, sample_scores

GROUP_ROUNDS = ["r16", "qf", "sf", "final", "win"]


@dataclass
class GroupSeason(Season):
    groups: np.ndarray = field(default_factory=lambda: np.empty((8, 4), dtype=int))
    away_goals: bool = False


def groups_from_matches(ucl: pd.DataFrame, as_of: pd.Timestamp | None = None) -> GroupSeason:
    """`ucl`: the group matches of one season. Results from `as_of` onwards are hidden. Groups are
    read from who plays whom, because not every file names them."""
    m = ucl.sort_values("date", kind="stable")
    clubs = pd.concat(
        [m[[s, f"{s}_country"]].set_axis(["id", "country"], axis=1) for s in ("home", "away")]
    )
    clubs = clubs.drop_duplicates("id").sort_values("id")
    teams = clubs["id"].tolist()
    if len(teams) != 32 or len(m) != 96:
        raise ValueError(f"expected 32 clubs and 96 matches, got {len(teams)} and {len(m)}")
    at = {t: i for i, t in enumerate(teams)}
    fixtures = np.column_stack([m["home"].map(at), m["away"].map(at)]).astype(int)
    met = np.eye(32, dtype=bool)
    met[fixtures[:, 0], fixtures[:, 1]] = met[fixtures[:, 1], fixtures[:, 0]] = True
    groups = np.unique([tuple(np.flatnonzero(row)) for row in met], axis=0)
    if groups.shape != (8, 4):
        raise ValueError("the matches do not form eight groups of four")
    known = m["date"] < as_of if as_of is not None else pd.Series(True, index=m.index)
    goals = m[["home_goals", "away_goals"]].where(known, -1).to_numpy(int)
    return GroupSeason(
        teams,
        clubs["country"].tolist(),
        fixtures,
        goals,
        groups=groups,
        away_goals=m["season"].iloc[0] <= "2020-21",
    )


def rank_groups(
    s: GroupSeason, hg: np.ndarray, ag: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """(n, 8, 4) club numbers from first to last in each group, for (n, 96) scores."""
    n = len(hg)
    out = np.empty((n, 8, 4), dtype=int)
    for g, clubs in enumerate(s.groups):
        gf = np.zeros((n, 4, 4))  # goals of row club against column club, over both matches
        away = np.zeros((n, 4, 4))
        pts = np.zeros((n, 4, 4))
        at = {c: i for i, c in enumerate(clubs)}
        for f, (h, a) in enumerate(s.fixtures):
            if h not in at:
                continue
            i, j, x, y = at[h], at[a], hg[:, f], ag[:, f]
            gf[:, i, j] += x
            gf[:, j, i] += y
            away[:, j, i] += y
            pts[:, i, j] += np.where(x > y, 3, x == y)
            pts[:, j, i] += np.where(y > x, 3, x == y)
        total = pts.sum(2)
        tied = total[:, :, None] == total[:, None, :]
        diff = gf - gf.transpose(0, 2, 1)
        keys = [total, *((k * tied).sum(2) for k in (pts, diff, gf))]
        if s.away_goals:
            keys.append((away * tied).sum(2))
        keys += [diff.sum(2), gf.sum(2)]
        order = np.lexsort([rng.random((n, 4)), *(-k for k in reversed(keys))], axis=-1)
        out[:, g] = clubs[order]
    return out


def draw_round_of_16(
    first: np.ndarray, second: np.ndarray, country: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Runners-up in the order of the group winners they meet: (n, 8) for (n, 8) inputs. Random
    among the draws that keep apart clubs of one group or country."""
    n = len(first)
    order = np.argsort(rng.random((n, 8)), axis=1)
    redo = np.arange(n)
    for _ in range(2000):
        other = np.take_along_axis(second[redo], order[redo], axis=1)
        bad = (order[redo] == np.arange(8)) | (country[first[redo]] == country[other])
        redo = redo[bad.any(axis=1)]
        if not len(redo):
            break
        order[redo] = np.argsort(rng.random((len(redo), 8)), axis=1)
    return np.take_along_axis(second, order, axis=1)


def simulate_groups(
    s: GroupSeason, draws: StrengthDraws, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Share of simulations in which each club takes part in each round, and wins."""
    n, k = len(draws), len(s.teams)
    counts = {r: np.zeros(k) for r in GROUP_ROUNDS}
    todo = s.remaining
    home, away = s.fixtures[todo].T
    country = np.unique(s.countries, return_inverse=True)[1]
    for start in range(0, n, CHUNK):
        d = draws[start : start + CHUNK]
        size = len(d)
        hg, ag = (np.tile(s.goals[:, i], (size, 1)) for i in (0, 1))
        if len(todo):
            base = d.mu[:, None]
            lam = np.exp(base + d.home_adv[:, None] + d.attack[:, home] - d.defence[:, away])
            mu = np.exp(base + d.attack[:, away] - d.defence[:, home])
            hg[:, todo], ag[:, todo] = sample_scores(lam, mu, d.rho[:, None], rng)
        table = rank_groups(s, hg, ag, rng)
        first, second = table[:, :, 0], table[:, :, 1]
        ko = _Knockout(s, d, rng, s.away_goals)
        alive = np.concatenate([first, second], axis=1)
        counts["r16"] += np.bincount(alive.ravel(), minlength=k)
        alive = ko.tie("r16", draw_round_of_16(first, second, country, rng), first)
        for name, following in (("qf", "sf"), ("sf", "final"), ("final", "win")):
            counts[name] += np.bincount(alive.ravel(), minlength=k)
            alive = rng.permuted(alive, axis=1)
            half = alive.shape[1] // 2
            alive = ko.tie(name, alive[:, :half], alive[:, half:])
            if following == "win":
                counts["win"] += np.bincount(alive.ravel(), minlength=k)
    return {r: c / n for r, c in counts.items()}
