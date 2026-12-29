"""Dixon-Coles goal model with time decay and partial pooling by country.

Each club i has an attack a_i and a defence d_i. The expected 90-minute goals are

    log(home rate) = mu + home_adv + a_home - d_away
    log(away rate) = mu            + a_away - d_home

and goals are Poisson with those rates, except that the four lowest scorelines are
re-weighted by the Dixon-Coles factor tau, controlled by one parameter rho. Independent
Poissons get 0-0, 1-0, 0-1 and 1-1 slightly wrong, which matters for draws.

Three things make this work for the Champions League:

* Time decay: a match played t days ago has weight 0.5 ** (t / half_life_days).
* Country pooling: a_i = country_a + club_a, both with zero-mean Gaussian priors. A club with
  few European matches is pulled toward its country's level, and a club never seen before
  gets exactly that level. (Same for defence.)
* Domestic matches count too (`domestic_weight`, 0 to drop them). They separate clubs within a
  country; only European matches say how countries compare. Domestic matches get their own
  mu and home_adv, so league scoring levels don't distort the European ones.

Everything is fitted jointly by penalised maximum likelihood (a MAP estimate), using the
analytic gradient. Reference: Dixon & Coles (1997), "Modelling Association Football Scores
and Inefficiencies in the Football Betting Market".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from .base import MatchModel

RHO_BOUND = 0.2  # keeps tau positive for every realistic pair of rates
N_GLOBAL = 5  # mu_ucl, mu_dom, home_ucl, home_dom, rho


@dataclass
class DixonColesParams:
    # Defaults picked by `ucl-backtest tune-dc --with-domestic` on 2021-22..2023-24. The optimum
    # is flat: sigma_team 0.4-0.7 and domestic_weight 0.5-1.0 are all within 0.001 log loss.
    half_life_days: float = 1460.0  # a match this old counts half as much as one today
    sigma_team: float = 0.4  # prior sd of a club around its country's level (log goals)
    sigma_country: float = 0.2  # prior sd of a country around the overall average
    domestic_weight: float = 1.0  # weight of a domestic match relative to a UCL match
    max_goals: int = 12  # size of the scoreline grid
    use_rho: bool = True  # False = independent Poisson goals (only for the ablation)


def tau(x, y, lam, mu, rho):
    """Dixon-Coles correction factor for the scoreline x-y with rates lam and mu."""
    x, y, lam, mu = np.broadcast_arrays(x, y, lam, mu)
    out = np.ones(lam.shape)
    out = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, out)
    out = np.where((x == 0) & (y == 1), 1 + lam * rho, out)
    out = np.where((x == 1) & (y == 0), 1 + mu * rho, out)
    return np.where((x == 1) & (y == 1), 1 - rho, out)


def score_grid(lam: float, mu: float, rho: float, max_goals: int = 12) -> np.ndarray:
    """P(home scores x, away scores y) as a (max_goals+1, max_goals+1) array that sums to 1."""
    g = np.arange(max_goals + 1)
    ph = np.exp(g * np.log(lam) - lam - gammaln(g + 1))
    pa = np.exp(g * np.log(mu) - mu - gammaln(g + 1))
    grid = np.outer(ph, pa) * tau(g[:, None], g[None, :], lam, mu, rho)
    grid = np.clip(grid, 0, None)
    return grid / grid.sum()


@dataclass
class _Data:
    """History as integer arrays, ready for the likelihood."""

    home: np.ndarray
    away: np.ndarray
    country: np.ndarray  # country index of each club
    dom: np.ndarray  # 1 for a domestic match, 0 for UCL
    at_home: np.ndarray  # 0 at neutral venues
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray

    @property
    def n_teams(self) -> int:
        return len(self.country)


def neg_log_posterior(
    theta: np.ndarray, d: _Data, n_countries: int, p: DixonColesParams
) -> tuple[float, np.ndarray]:
    """Weighted negative log likelihood plus Gaussian penalties, and its gradient."""
    nt, nc = d.n_teams, n_countries
    mu_k, home_k, rho = theta[0:2], theta[2:4], theta[4]
    ta, td, ca, cd = np.split(theta[N_GLOBAL:], [nt, 2 * nt, 2 * nt + nc])
    att, dfn = ta + ca[d.country], td + cd[d.country]

    log_lam = mu_k[d.dom] + home_k[d.dom] * d.at_home + att[d.home] - dfn[d.away]
    log_mu = mu_k[d.dom] + att[d.away] - dfn[d.home]
    lam, mu = np.exp(log_lam), np.exp(log_mu)

    t = np.clip(tau(d.x, d.y, lam, mu, rho), 1e-10, None)
    ll = d.x * log_lam - lam + d.y * log_mu - mu + np.log(t)  # constants dropped

    # d(log tau) / d(log lam), d(log mu), d(rho)
    s00 = ((d.x == 0) & (d.y == 0)).astype(float)
    s01 = ((d.x == 0) & (d.y == 1)).astype(float)
    s10 = ((d.x == 1) & (d.y == 0)).astype(float)
    s11 = ((d.x == 1) & (d.y == 1)).astype(float)
    t_lam = (-s00 * lam * mu * rho + s01 * lam * rho) / t
    t_mu = (-s00 * lam * mu * rho + s10 * mu * rho) / t
    t_rho = (-s00 * lam * mu + s01 * lam + s10 * mu - s11) / t

    g_lam = d.w * (d.x - lam + t_lam)
    g_mu = d.w * (d.y - mu + t_mu)
    g_att = np.bincount(d.home, g_lam, nt) + np.bincount(d.away, g_mu, nt)
    g_def = -np.bincount(d.away, g_lam, nt) - np.bincount(d.home, g_mu, nt)

    grad = np.concatenate(
        [
            np.bincount(d.dom, g_lam + g_mu, 2),
            np.bincount(d.dom, g_lam * d.at_home, 2),
            [np.sum(d.w * t_rho)],
            g_att,
            g_def,
            np.bincount(d.country, g_att, nc),
            np.bincount(d.country, g_def, nc),
        ]
    )
    # Weak priors keep mu/home_adv defined when there are no domestic (or no UCL) matches.
    prec = np.concatenate(
        [
            np.full(2, 1e-2),
            np.full(2, 1.0),
            [0.0],
            np.full(2 * nt, p.sigma_team**-2),
            np.full(2 * nc, p.sigma_country**-2),
        ]
    )
    value = -np.sum(d.w * ll) + 0.5 * np.sum(prec * theta**2)
    return float(value), -grad + prec * theta


@dataclass
class StrengthDraws:
    """Plausible parameter sets for a list of clubs. Row i of every array is one set."""

    mu: np.ndarray  # (n,)
    home_adv: np.ndarray  # (n,)
    rho: np.ndarray  # (n,)
    attack: np.ndarray  # (n, clubs)
    defence: np.ndarray  # (n, clubs)

    def __len__(self) -> int:
        return len(self.mu)

    def __getitem__(self, part: slice | np.ndarray) -> StrengthDraws:
        return StrengthDraws(
            self.mu[part], self.home_adv[part], self.rho[part],
            self.attack[part], self.defence[part],
        )  # fmt: skip


class DixonColesModel(MatchModel):
    name = "dixon_coles"

    def __init__(self, params: DixonColesParams | None = None):
        self.p = params or DixonColesParams()
        self.mu = self.home_adv = self.rho = 0.0
        self.attack: dict[str, float] = {}
        self.defence: dict[str, float] = {}
        self.country_attack: dict[str, float] = {}
        self.country_defence: dict[str, float] = {}
        self._globals = np.array([0.3, 0.3, 0.2, 0.2, -0.05])

    # --- fitting -------------------------------------------------------------
    def _start(self, teams: pd.Index, countries: pd.Index, country_of: np.ndarray) -> np.ndarray:
        """Warm start from the previous fit: walk-forward refits barely move."""
        ca = np.array([self.country_attack.get(c, 0.0) for c in countries])
        cd = np.array([self.country_defence.get(c, 0.0) for c in countries])
        ta = np.array([self.attack.get(t, ca[c]) for t, c in zip(teams, country_of, strict=True)])
        td = np.array([self.defence.get(t, cd[c]) for t, c in zip(teams, country_of, strict=True)])
        return np.concatenate([self._globals, ta - ca[country_of], td - cd[country_of], ca, cd])

    def fit(self, history: pd.DataFrame, as_of: pd.Timestamp) -> None:
        dom = (history["competition"] != "UCL").to_numpy()
        age = (as_of - history["date"]).dt.days.to_numpy()
        w = 0.5 ** (age / self.p.half_life_days) * np.where(dom, self.p.domestic_weight, 1.0)
        keep = w > 1e-4
        h, dom, w = history[keep], dom[keep], w[keep]
        if h.empty:
            raise ValueError("DixonColesModel needs at least one past match")

        codes, teams = pd.factorize(pd.concat([h["home"], h["away"]], ignore_index=True))
        club_country = pd.concat([h["home_country"], h["away_country"]], ignore_index=True)
        # Monaco is listed as both FRA and MCO, so take each club's most common country.
        seen = pd.DataFrame({"club": codes, "country": club_country.to_numpy()}).value_counts()
        main = seen.reset_index().drop_duplicates("club").sort_values("club")["country"].to_numpy()
        country_of, countries = pd.factorize(main)

        d = _Data(
            home=codes[: len(h)],
            away=codes[len(h) :],
            country=country_of,
            dom=dom.astype(int),
            at_home=1.0 - h["neutral"].to_numpy(dtype=float),
            x=h["home_goals"].to_numpy(dtype=float),
            y=h["away_goals"].to_numpy(dtype=float),
            w=w,
        )
        x0 = self._start(teams, countries, country_of)
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * len(x0)
        bounds[4] = (-RHO_BOUND, RHO_BOUND) if self.p.use_rho else (0.0, 0.0)
        x0[4] = np.clip(x0[4], *bounds[4])
        res = minimize(
            neg_log_posterior,
            x0,
            args=(d, len(countries), self.p),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-4},
        )
        if not res.success:
            raise RuntimeError(f"Dixon-Coles fit did not converge: {res.message}")

        self._fitted = (d, res.x, list(teams), list(countries))
        nt, nc = len(teams), len(countries)
        self._globals = res.x[:N_GLOBAL]
        self.mu, self.home_adv, self.rho = (float(res.x[i]) for i in (0, 2, 4))
        ta, td, ca, cd = np.split(res.x[N_GLOBAL:], [nt, 2 * nt, 2 * nt + nc])
        self.country_attack = dict(zip(countries, ca.tolist(), strict=True))
        self.country_defence = dict(zip(countries, cd.tolist(), strict=True))
        self.attack = dict(zip(teams, (ta + ca[country_of]).tolist(), strict=True))
        self.defence = dict(zip(teams, (td + cd[country_of]).tolist(), strict=True))
        self._country_of = dict(zip(teams, main, strict=True))

    # --- predicting ----------------------------------------------------------
    def _strength(self, team: str, country: str) -> tuple[float, float]:
        if team in self.attack:
            return self.attack[team], self.defence[team]
        return self.country_attack.get(country, 0.0), self.country_defence.get(country, 0.0)

    def rates(self, fixtures: pd.DataFrame) -> np.ndarray:
        """(n, 2) expected 90-minute goals for the home and away side. Domestic fixtures use the
        domestic scoring level and home advantage, all others the UCL ones."""
        out = np.empty((len(fixtures), 2))
        mu, home_adv = self._globals[0:2], self._globals[2:4]
        for i, r in enumerate(fixtures.itertuples(index=False)):
            dom = int(getattr(r, "competition", "UCL") != "UCL")
            ah, dh = self._strength(r.home, r.home_country)
            aa, da = self._strength(r.away, r.away_country)
            home = 0.0 if r.neutral else home_adv[dom]
            out[i] = mu[dom] + home + ah - da, mu[dom] + aa - dh
        return np.exp(out)

    def predict_grids(self, fixtures: pd.DataFrame) -> np.ndarray:
        """(n, G+1, G+1) scoreline probabilities, home goals on the first axis."""
        g = self.p.max_goals
        grids = [score_grid(lam, mu, self.rho, g) for lam, mu in self.rates(fixtures)]
        return np.array(grids).reshape(-1, g + 1, g + 1)

    def predict_proba(self, fixtures: pd.DataFrame) -> np.ndarray:
        grids = self.predict_grids(fixtures)
        home = np.tril(grids, -1).sum(axis=(1, 2))
        draw = np.trace(grids, axis1=1, axis2=2)
        return np.column_stack([home, draw, 1 - home - draw])

    def point_strengths(self, clubs: list[tuple[str, str]]) -> np.ndarray:
        """(2, clubs): best estimate of attack and defence for (club, country) pairs."""
        return np.array([self._strength(*c) for c in clubs]).T

    # --- uncertainty -----------------------------------------------------------
    def _covariance_root(self) -> np.ndarray:
        """Matrix R with R @ R.T = the covariance of the parameters around the fit.

        Laplace approximation: near its peak the posterior is treated as a normal distribution
        whose covariance is the inverse of the curvature (Hessian). A sharp peak means the data
        pin a parameter down, a flat one means many values fit about as well.
        """
        d, theta, _, countries = self._fitted
        n, eps = len(theta), 1e-4
        hess = np.empty((n, n))
        for j in range(n):  # differences of the analytic gradient
            step = np.zeros(n)
            step[j] = eps
            up = neg_log_posterior(theta + step, d, len(countries), self.p)[1]
            down = neg_log_posterior(theta - step, d, len(countries), self.p)[1]
            hess[:, j] = (up - down) / (2 * eps)
        if not self.p.use_rho:
            hess[4, :] = hess[:, 4] = 0.0
            hess[4, 4] = 1e12
        chol = np.linalg.cholesky((hess + hess.T) / 2)
        return np.linalg.inv(chol).T

    def strength_draws(
        self, clubs: list[tuple[str, str]], n: int, rng: np.random.Generator
    ) -> StrengthDraws:
        """`n` plausible parameter sets for (club, country) pairs, for UCL matches."""
        d, theta, teams, countries = self._fitted
        nt, nc = len(teams), len(countries)
        z = rng.standard_normal((n, len(theta)))
        draws = theta + z @ self._covariance_root().T
        ta, td, ca, cd = np.split(draws[:, N_GLOBAL:], [nt, 2 * nt, 2 * nt + nc], axis=1)
        attack, defence = np.empty((n, len(clubs))), np.empty((n, len(clubs)))
        team_at = {t: i for i, t in enumerate(teams)}
        country_at = {c: i for i, c in enumerate(countries)}
        for j, (club, country) in enumerate(clubs):
            i = team_at.get(club)
            c = d.country[i] if i is not None else country_at.get(country)
            for out, own, shared in ((attack, ta, ca), (defence, td, cd)):
                # Anything never seen is as uncertain as the prior says.
                level = shared[:, c] if c is not None else rng.normal(0, self.p.sigma_country, n)
                extra = own[:, i] if i is not None else rng.normal(0, self.p.sigma_team, n)
                out[:, j] = level + extra
        rho = np.clip(draws[:, 4], -RHO_BOUND, RHO_BOUND)
        return StrengthDraws(draws[:, 0], draws[:, 2], rho, attack, defence)

    def table(self) -> pd.DataFrame:
        """Club strengths. `overall` = attack + defence, the log-goal gap to an average club."""
        df = pd.DataFrame(
            {
                "team": list(self.attack),
                "country": [self._country_of[t] for t in self.attack],
                "attack": list(self.attack.values()),
                "defence": list(self.defence.values()),
            }
        )
        df["overall"] = df["attack"] + df["defence"]
        return df.sort_values("overall", ascending=False, ignore_index=True)
