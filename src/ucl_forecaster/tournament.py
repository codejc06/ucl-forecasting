"""Play out the rest of a Champions League season many times.

Format (since 2024-25): 36 clubs in one table, 8 matches each. Places 1-8 go to the round of 16,
9-24 to the knockout play-offs, 25-36 are out. The bracket is seeded by table position:

    play-offs     9/10 v 23/24    11/12 v 21/22    13/14 v 19/20    15/16 v 17/18
    round of 16   7/8 v that      5/6 v that       3/4 v that       1/2 v that
    quarter-final 1/2's tie v 7/8's tie, and 3/4's tie v 5/6's tie
    semi-final    the two quarter-finals of the same half

"9/10 v 23/24" means a draw decides which of the two meets which. 1 and 2 are in opposite halves,
and so are 3 and 4, 5 and 6, 7 and 8. Two legs in every round before the final. The better-placed
side hosts the second leg, and a club that knocks out a higher seed takes over that seed's place
(the rule since 2025-26). Level after two legs: extra time, then penalties. Away goals don't count.

Every simulated season uses its own draw of the model's parameters, so the results include doubt
about how good the clubs are, and not just luck on the night.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .forecast.dixon_coles import StrengthDraws, tau

ROUNDS = ["top8", "playoff", "out", "r16", "qf", "sf", "final", "win"]
EXTRA_TIME = 1 / 3  # 30 minutes of goals at the 90-minute rate
CHUNK = 5000  # simulations per batch, to bound memory

# Play-off group i: seeds (by position) that meet, and the pair of seeds that awaits the winners.
PLAYOFF_GROUPS = [
    ((8, 9), (22, 23)),
    ((10, 11), (20, 21)),
    ((12, 13), (18, 19)),
    ((14, 15), (16, 17)),
]
R16_HOSTS = [(6, 7), (4, 5), (2, 3), (0, 1)]


@dataclass
class Season:
    """What is known about one season so far. Clubs are numbered in the order of `teams`."""

    teams: list[str]
    countries: list[str]
    fixtures: np.ndarray  # (144, 2) league-phase home and away club numbers
    goals: np.ndarray  # (144, 2) 90-minute scores, -1 where not played
    # Knockout legs already played: {(home, away): (home goals, away goals)}
    legs: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    # Pairs already drawn, per round, and decided ties: {frozenset({a, b}): winner}
    drawn: dict[str, set[frozenset[int]]] = field(default_factory=dict)
    winners: dict[tuple[str, frozenset[int]], int] = field(default_factory=dict)

    @property
    def remaining(self) -> np.ndarray:
        return np.flatnonzero(self.goals[:, 0] < 0)


_ROUND_NAMES = [
    ("playoff", "playoff"),
    ("round of 16", "r16"),
    ("quarterfinal", "qf"),
    ("semifinal", "sf"),
]


def _round(stage: str) -> str:
    s = stage.lower()
    for text, name in _ROUND_NAMES:
        if text in s:
            return name
    return "final" if s.split(",")[-1].strip() == "final" else "league"


def season_from_matches(matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> Season:
    """Build a Season from one season of UCL rows of matches.csv (with team ids and `date`).

    With `as_of`, results from that day onwards are hidden, and so are knockout pairings, which
    would give away who qualified. League-phase fixtures stay: they are known from August.
    """
    m = matches.sort_values("date", kind="stable")
    rnd = m["stage"].map(_round)
    known = m["home_goals"].notna()
    if as_of is not None:
        known &= m["date"] < as_of
    league = m[rnd == "league"]
    clubs = pd.concat(
        [
            league[["home", "home_country"]].set_axis(["id", "country"], axis=1),
            league[["away", "away_country"]].set_axis(["id", "country"], axis=1),
        ]
    ).drop_duplicates("id")
    clubs = clubs.sort_values("id")
    teams = clubs["id"].tolist()
    if len(teams) != 36 or len(league) != 144:
        raise ValueError(f"expected 36 clubs and 144 matches, got {len(teams)} and {len(league)}")
    at = {t: i for i, t in enumerate(teams)}
    fixtures = np.column_stack([league["home"].map(at), league["away"].map(at)]).astype(int)
    if (np.bincount(fixtures.ravel(), minlength=36) != 8).any():
        raise ValueError("every club must have exactly 8 league-phase matches")
    goals = league[["home_goals", "away_goals"]].where(known[league.index], -1).to_numpy(int)
    s = Season(teams, clubs["country"].tolist(), fixtures, goals)

    ko = m[(rnd != "league") & m["home"].isin(at) & m["away"].isin(at)]
    if as_of is not None:
        ko = ko[ko["date"] < as_of]
    for r in ko.itertuples():
        name, h, a = rnd[r.Index], at[r.home], at[r.away]
        pair = frozenset((h, a))
        s.drawn.setdefault(name, set()).add(pair)
        if not known[r.Index]:
            continue
        first = s.legs.get((a, h)) if name != "final" else (0, 0)
        s.legs[h, a] = (int(r.home_goals), int(r.away_goals))
        if first is None:
            continue
        hg, ag = r.home_goals, r.away_goals
        if pd.notna(r.home_goals_aet):
            hg, ag = r.home_goals_aet, r.away_goals_aet
        margin = (hg + first[1]) - (ag + first[0])
        if margin == 0 and pd.notna(r.home_pens):
            margin = r.home_pens - r.away_pens
        if margin != 0:
            s.winners[name, pair] = h if margin > 0 else a
    return s


def sample_scores(
    lam: np.ndarray, mu: np.ndarray, rho: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random scorelines from Dixon-Coles. Draw two Poisson counts and keep them with probability
    tau / max(tau), otherwise draw again: that gives exactly the corrected distribution."""
    lam, mu, rho = np.broadcast_arrays(lam, mu, rho)
    x, y = rng.poisson(lam), rng.poisson(mu)
    top = np.maximum.reduce(
        [np.ones(lam.shape), 1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho]
    )
    redo = np.flatnonzero(rng.random(lam.shape) * top > tau(x, y, lam, mu, rho))
    lf, mf, rf, tf, xf, yf = (a.ravel() for a in (lam, mu, rho, top, x, y))
    xf, yf = xf.copy(), yf.copy()
    while len(redo):
        xf[redo], yf[redo] = rng.poisson(lf[redo]), rng.poisson(mf[redo])
        t = tau(xf[redo], yf[redo], lf[redo], mf[redo], rf[redo])
        redo = redo[rng.random(len(redo)) * tf[redo] > t]
    return xf.reshape(lam.shape), yf.reshape(lam.shape)


def rank_table(
    fixtures: np.ndarray,
    hg: np.ndarray,
    ag: np.ndarray,
    rng: np.random.Generator,
    clubs: int = 36,
) -> np.ndarray:
    """(n, 36) club numbers from 1st to 36th, for (n, 144) simulated scores.

    Tie-breakers in UEFA's order: points, goal difference, goals, away goals, wins, away wins,
    then opponents' points, goal difference and goals. UEFA goes on to disciplinary points and club
    coefficient, which we don't have, so whatever is still level is drawn at random.
    """
    n, k = hg.shape[0], clubs
    home, away = np.eye(k)[fixtures[:, 0]], np.eye(k)[fixtures[:, 1]]  # (144, clubs)
    hg, ag = hg.astype(float), ag.astype(float)
    hw, aw = (hg > ag).astype(float), (ag > hg).astype(float)
    draw = 1 - hw - aw
    pts = (3 * hw + draw) @ home + (3 * aw + draw) @ away
    gd = (hg - ag) @ home + (ag - hg) @ away
    gf = hg @ home + ag @ away
    met = home.T @ away + away.T @ home  # who played whom
    keys = [pts, gd, gf, ag @ away, hw @ home + aw @ away, aw @ away, pts @ met, gd @ met, gf @ met]
    return np.lexsort([rng.random((n, k)), *(-key for key in reversed(keys))], axis=-1)


class _Knockout:
    """One batch of simulated knockout phases, `n` seasons at a time."""

    def __init__(
        self,
        season: Season,
        d: StrengthDraws,
        rng: np.random.Generator,
        away_goals: bool = False,  # the away-goals rule, used until 2020-21
    ):
        self.s, self.d, self.rng, self.away_goals = season, d, rng, away_goals
        self.n = len(d)
        k = len(season.teams)
        self.leg = np.full((k, k, 2), -1)
        for (h, a), g in season.legs.items():
            self.leg[h, a] = g
        self.rows = np.arange(self.n)[:, None]

    def _rates(self, home: np.ndarray, away: np.ndarray, neutral: bool = False):
        d, r = self.d, self.rows
        adv = 0.0 if neutral else d.home_adv[:, None]
        lam = np.exp(d.mu[:, None] + adv + d.attack[r, home] - d.defence[r, away])
        mu = np.exp(d.mu[:, None] + d.attack[r, away] - d.defence[r, home])
        return lam, mu

    def _leg(self, home: np.ndarray, away: np.ndarray, neutral: bool = False):
        lam, mu = self._rates(home, away, neutral)
        x, y = sample_scores(lam, mu, self.d.rho[:, None], self.rng)
        known = self.leg[home, away]
        played = known[..., 0] >= 0
        return np.where(played, known[..., 0], x), np.where(played, known[..., 1], y), lam, mu

    def tie(self, name: str, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """Winners of the ties low v high, (n, ties). `high` hosts the second leg."""
        final = name == "final"
        away = np.zeros(high.shape, dtype=int)
        if final:
            x, y, lam, mu = self._leg(high, low, neutral=True)
            margin = x - y
        else:
            y1, x1, _, _ = self._leg(low, high)
            x, y, lam, mu = self._leg(high, low)
            margin = x + x1 - y - y1
            if self.away_goals:
                away = np.sign(x1 - y)
        margin = np.where(margin == 0, away, margin)
        extra_high, extra_low = (self.rng.poisson(r * EXTRA_TIME) for r in (lam, mu))
        extra = extra_high - extra_low
        if self.away_goals and not final:  # level after extra time: the visitors' goals decide
            extra = np.where((extra == 0) & (extra_low > 0), -1, extra)
        margin = np.where(margin == 0, extra, margin)
        margin = np.where(margin == 0, self.rng.choice([-1, 1], size=margin.shape), margin)
        won = np.where(margin > 0, high, low)
        for (rnd, pair), w in self.s.winners.items():
            if rnd == name:
                a, b = tuple(pair)
                won = np.where(((high == a) & (low == b)) | ((high == b) & (low == a)), w, won)
        return won

    def draw(self, name: str, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`a` and `b` are (n, 2). Pair them straight or crossed at random, or as really drawn."""
        cross = self.rng.random(self.n) < 0.5
        for pair in self.s.drawn.get(name, ()):
            for i in range(2):
                for j in range(2):
                    match = (np.minimum(a[:, i], b[:, j]) == min(pair)) & (
                        np.maximum(a[:, i], b[:, j]) == max(pair)
                    )
                    cross = np.where(match, i != j, cross)
        return a, np.where(cross[:, None], b[:, ::-1], b)

    def run(self, table: np.ndarray) -> dict[str, np.ndarray]:
        """Club numbers that take part in each round, plus the winner."""
        hosts, guests = [], []
        for (strong, weak), seeds in zip(PLAYOFF_GROUPS, R16_HOSTS, strict=True):
            high, low = self.draw("playoff", table[:, strong], table[:, weak])
            through = self.tie("playoff", low, high)
            h, g = self.draw("r16", table[:, seeds], through)
            hosts.append(h)
            guests.append(g)
        r16 = np.concatenate([*hosts, *guests], axis=1)
        # Each r16 winner takes over the host's seed. Columns: seeds 7/8, 5/6, 3/4, 1/2.
        w = [self.tie("r16", g, h) for h, g in zip(hosts, guests, strict=True)]
        # Halves: 1's side is column 0. A draw decides which of 7/8 joins it, and so on.
        top, w78 = self.draw("qf", w[3], w[0])
        w34, w56 = self.draw("qf", w[2], w[1])
        qf = np.concatenate([top, w78, w34, w56], axis=1)
        upper = self.tie("qf", w78, top)
        lower = self.tie("qf", w56, w34)
        upper, lower = self.draw("sf", upper, lower)
        sf = np.concatenate([upper, lower], axis=1)
        finalists = self.tie("sf", lower, upper)  # 1/2's place outranks 3/4's
        win = self.tie("final", finalists[:, :1], finalists[:, 1:])
        return {"r16": r16, "qf": qf, "sf": sf, "final": finalists, "win": win}


@dataclass
class SimulationResult:
    n: int
    counts: dict[str, np.ndarray]  # outcome -> how many simulations, per club
    position: np.ndarray  # (clubs, 36) how often each club finished in each place
    points: np.ndarray  # average league-phase points
    champion: np.ndarray  # (n,) the winner of every simulation

    def table(self, teams: list[str]) -> pd.DataFrame:
        df = pd.DataFrame({k: v / self.n for k, v in self.counts.items()})
        df.insert(0, "team", teams)
        df.insert(1, "points", self.points)
        return df.sort_values(["win", "top8", "points"], ascending=False, ignore_index=True)

    def max_error(self) -> float:
        """Largest 95% Monte Carlo error of any probability: how much another run could differ."""
        p = np.concatenate(list(self.counts.values())) / self.n
        return float(1.96 * np.sqrt(p * (1 - p) / self.n).max())


def simulate(season: Season, draws: StrengthDraws, rng: np.random.Generator) -> SimulationResult:
    """One simulated season per row of `draws`."""
    n, k = len(draws), len(season.teams)
    counts = {r: np.zeros(k, dtype=int) for r in ROUNDS}
    position, points = np.zeros((k, k), dtype=int), np.zeros(k)
    champion = np.empty(n, dtype=int)
    todo = season.remaining
    home, away = season.fixtures[todo].T
    for start in range(0, n, CHUNK):
        d = draws[start : start + CHUNK]
        size = len(d)
        hg = np.tile(season.goals[:, 0], (size, 1))
        ag = np.tile(season.goals[:, 1], (size, 1))
        if len(todo):
            lam = np.exp(
                d.mu[:, None] + d.home_adv[:, None] + d.attack[:, home] - d.defence[:, away]
            )
            mu = np.exp(d.mu[:, None] + d.attack[:, away] - d.defence[:, home])
            hg[:, todo], ag[:, todo] = sample_scores(lam, mu, d.rho[:, None], rng)
        table = rank_table(season.fixtures, hg, ag, rng)
        for pos in range(k):
            position[:, pos] += np.bincount(table[:, pos], minlength=k)
        for f, (h, a) in enumerate(season.fixtures):
            points[h] += np.where(hg[:, f] > ag[:, f], 3, hg[:, f] == ag[:, f]).sum()
            points[a] += np.where(ag[:, f] > hg[:, f], 3, hg[:, f] == ag[:, f]).sum()
        counts["top8"] += np.bincount(table[:, :8].ravel(), minlength=k)
        counts["playoff"] += np.bincount(table[:, 8:24].ravel(), minlength=k)
        counts["out"] += np.bincount(table[:, 24:].ravel(), minlength=k)
        for name, clubs in _Knockout(season, d, rng).run(table).items():
            counts[name] += np.bincount(clubs.ravel(), minlength=k)
            if name == "win":
                champion[start : start + CHUNK] = clubs[:, 0]
    return SimulationResult(n, counts, position, points / n, champion)
