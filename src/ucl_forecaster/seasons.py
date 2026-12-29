"""Replay every past season from the point we are at now, and find past teams like today's.

    ucl-seasons   # title forecasts for 2011-12..2025-26 -> reports/season_backtest.json

The snapshot is the day after every club has played matchday 6 of the league phase, or matchday 5
of the old group stage: one or two matches to go before the knockout rounds. For each season the
models are fitted on what was known that day, the rest is simulated, and the title probabilities
are compared with who really won. Settings were fixed before this was first run, and nothing is
chosen from its results: 15 seasons means 15 winners, too few to choose anything.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import load_settings
from .evidence import load_evidence
from .experiment import Experiment, load_experiment
from .forecast.adjusted import AdjustedModel
from .forecast.data import load_matches
from .forecast.dixon_coles import DixonColesModel, StrengthDraws
from .forecast.elo import EloModel
from .group_format import groups_from_matches, simulate_groups
from .squads import SquadTables, squad_table
from .tournament import _round, season_from_matches, simulate

SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(2011, 2026)]
NEW_FORMAT = "2024-25"
STAGES = ["out", "r16", "qf", "sf", "final", "win"]  # how far a club got, worst to best
MODELS = ["elo", "dixon_coles", "adjusted"]
PROFILE = ["rating", "value", "experience", "form", "points"]  # what makes two teams alike


class SeasonMissing(SystemExit):
    """The season is not in matches.csv, usually because there is no football-data.org key."""


def load_season(season: str, path: Path | None = None) -> pd.DataFrame:
    """Every Champions League match of one season, played or not."""
    path = path or load_settings().processed_dir / "matches.csv"
    df = pd.read_csv(
        path, dtype={"season": str, "kickoff": str}, keep_default_na=False, na_values=[""]
    )
    df = df[(df["competition"] == "UCL") & (df["season"] == season)]
    if df.empty:
        raise SeasonMissing(f"no UCL matches for {season}: run `ucl-data all` first")
    df = df.rename(columns={"home_id": "home", "away_id": "away"})
    return df.assign(date=pd.to_datetime(df["date"])).reset_index(drop=True)


def first_stage(raw: pd.DataFrame) -> pd.DataFrame:
    return raw[raw["stage"].map(_round) == "league"]


def snapshot_day(raw: pd.DataFrame) -> pd.Timestamp:
    """The day after every club has played matchday 6 (new format) or 5 (old)."""
    wanted = 6 if raw["season"].iloc[0] >= NEW_FORMAT else 5
    m = first_stage(raw)
    long = pd.concat([m[["home", "date"]].set_axis(["club", "date"], axis=1),
                      m[["away", "date"]].set_axis(["club", "date"], axis=1)])  # fmt: skip
    nth = long.sort_values("date").groupby("club")["date"].nth(wanted - 1)
    return nth.max() + pd.Timedelta(days=1)


def stage_reached(raw: pd.DataFrame) -> dict[str, str]:
    """How far every club of a finished season got."""
    clubs = pd.unique(first_stage(raw)[["home", "away"]].to_numpy().ravel())
    got = dict.fromkeys(clubs, "out")
    rounds = raw["stage"].map(_round)
    for name in ("r16", "qf", "sf", "final"):
        for club in raw.loc[rounds == name, ["home", "away"]].to_numpy().ravel():
            got[club] = name
    f = raw[rounds == "final"].iloc[0]
    for h, a in (("home_goals", "away_goals"), ("home_goals_aet", "away_goals_aet"),
                 ("home_pens", "away_pens")):  # fmt: skip
        if pd.notna(f[h]) and f[h] != f[a]:
            got[f["home"] if f[h] > f[a] else f["away"]] = "win"
            break
    return got


def table_so_far(raw: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Played, points and goal difference per match for every club, before `as_of`."""
    m = first_stage(raw)
    m = m[(m["date"] < as_of) & m["home_goals"].notna()]
    gd = (m["home_goals"] - m["away_goals"]).astype(int).to_numpy()
    long = pd.DataFrame({"club": np.r_[m["home"], m["away"]], "gd": np.r_[gd, -gd]})
    long["pts"] = np.where(long["gd"] > 0, 3, np.where(long["gd"] == 0, 1, 0))
    return long.groupby("club").agg(
        played=("gd", "size"), points=("pts", "mean"), goal_diff=("gd", "mean")
    )


# --- models as inputs for the simulator -------------------------------------------------------


def elo_draws(elo: EloModel, history: pd.DataFrame, clubs: list[tuple[str, str]], n: int):
    """Elo has no goals. Past matches say how many goals a rating gap is worth:
    log(home goals) = m + b * gap and log(away goals) = m - b * gap."""
    warm = min(elo.p.calib_warmup, len(history) // 4)  # early matches: ratings mean little yet
    d = np.array(elo._diffs[warm:]) / 400
    x, y = history[["home_goals", "away_goals"]].to_numpy(float)[warm:].T

    def loss(t: np.ndarray) -> float:
        lam, mu = t[0] + t[1] * d, t[0] - t[1] * d
        return float((np.exp(lam) - x * lam + np.exp(mu) - y * mu).mean())

    m, b = minimize(loss, [0.2, 0.5], method="BFGS").x
    home = b * elo.p.home_adv / 400
    r = np.array([elo.ratings.get(c, elo._prior(k)) for c, k in clubs]) - elo.p.base_rating
    s = np.tile(b * r / 400, (n, 1))
    return StrengthDraws(np.full(n, m - home), np.full(n, 2 * home), np.zeros(n), s, s)


def fit_adjusted(
    cfg: Experiment, history: pd.DataFrame, evidence: pd.DataFrame, profiles: pd.DataFrame,
    as_of: pd.Timestamp,
) -> AdjustedModel:  # fmt: skip
    known = profiles[profiles["date"] == as_of].set_index("club").to_dict("index")
    model = AdjustedModel(
        evidence, cfg.dixon_coles, cfg.adjustment, lambda club, _day: known.get(club, {})
    )
    model.fit(history, as_of)
    return model


def club_profiles(
    model: AdjustedModel, raw: pd.DataFrame, clubs: list[tuple[str, str]], profiles: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:  # fmt: skip
    """One row per club: rating, squad, form and results so far. `z_` columns compare it with the
    other clubs of the same season, which is what makes seasons comparable."""
    names = [c for c, _ in clubs]
    df = pd.DataFrame({"club": names})
    df["rating"] = DixonColesModel.point_strengths(model, clubs).sum(0)
    df["form"] = df["club"].map(model.form)
    df = df.merge(profiles[profiles["date"] == as_of].drop(columns="date"), on="club", how="left")
    df = df.merge(table_so_far(raw, as_of), left_on="club", right_index=True, how="left")
    ahead = df["points"] * 100 + df["goal_diff"]
    df["place"] = ahead.rank(ascending=False, method="min")
    for c in [*PROFILE, "depth", "age"]:
        df[f"z_{c}"] = (df[c] - df[c].mean()) / df[c].std(ddof=0)
    return df


# --- one season ------------------------------------------------------------------------------


def _replay(job: tuple) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    cfg, season, raw, matches, evidence, profiles, n = job
    as_of = snapshot_day(raw)
    history = matches[matches["date"] < as_of]
    if season >= NEW_FORMAT:
        s: Any = season_from_matches(raw, as_of)
    else:
        s = groups_from_matches(first_stage(raw), as_of)
    clubs = list(zip(s.teams, s.countries, strict=True))
    elo, dc = EloModel(cfg.elo), DixonColesModel(cfg.dixon_coles)
    elo.fit(history, as_of)
    dc.fit(history, as_of)
    adjusted = fit_adjusted(cfg, history, evidence, profiles, as_of)
    got = stage_reached(raw)
    rows = []
    for name in MODELS:
        rng = np.random.default_rng(cfg.simulation.seed)
        if name == "elo":
            draws = elo_draws(elo, history, clubs, n)
        else:
            draws = (dc if name == "dixon_coles" else adjusted).strength_draws(clubs, n, rng)
        if season >= NEW_FORMAT:
            res = simulate(s, draws, rng)
            p = {r: res.counts[r] / n for r in ("r16", "qf", "sf", "final", "win")}
        else:
            p = simulate_groups(s, draws, rng)
        for i, club in enumerate(s.teams):
            rows.append(
                {"season": season, "as_of": as_of.date().isoformat(), "model": name, "club": club,
                 "stage": got[club], **{r: float(v[i]) for r, v in p.items()}}
            )  # fmt: skip
    prof = club_profiles(adjusted, raw, clubs, profiles, as_of)
    return rows, prof.assign(season=season, stage=prof["club"].map(got))


def replay_all(cfg: Experiment, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = load_settings()
    matches = load_matches(competitions=None)
    raws = {x: load_season(x) for x in SEASONS}
    evidence = load_evidence(cfg, matches, s.cache_dir)
    days = pd.concat(
        [
            pd.DataFrame({"club": list(stage_reached(r)), "date": snapshot_day(r)})
            for r in raws.values()
        ]
    )
    profiles = squad_table(SquadTables.load(s.cache_dir), days)
    jobs = [(cfg, x, r, matches, evidence, profiles, n) for x, r in raws.items()]
    with ProcessPoolExecutor() as ex:
        done = list(ex.map(_replay, jobs))
    return pd.DataFrame([r for rows, _ in done for r in rows]), pd.concat([p for _, p in done])


# --- scoring ----------------------------------------------------------------------------------


def _interval(diff: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
    return [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]


def by_season(p: pd.DataFrame) -> list[dict[str, Any]]:
    """Per past season: the winner, the chance and rank it was given, and the favourite."""
    rows = []
    for season, g in p.groupby("season"):
        row: dict[str, Any] = {"season": season, "as_of": g["as_of"].iloc[0]}
        for name, m in g.groupby("model"):
            m = m.sort_values("win", ascending=False, ignore_index=True)
            i = int(m.index[m["stage"] == "win"][0])
            row["winner"] = m.loc[i, "club"]
            row[str(name)] = {
                "chance": round(float(m.loc[i, "win"]), 4),
                "rank": i + 1,
                "favourite": m.loc[0, "club"],
                "favourite_chance": round(float(m.loc[0, "win"]), 4),
                "favourite_stage": m.loc[0, "stage"],
            }
        rows.append(row)
    return rows


def score(p: pd.DataFrame) -> dict[str, Any]:
    """How good the title forecasts were, per model. The winner's log loss is -log of the chance
    given to the club that won; guessing blindly among 32 scores 3.47."""
    out: dict[str, Any] = {}
    losses = {}
    for name, g in p.groupby("model"):
        g = g.assign(rank=g.groupby("season")["win"].rank(ascending=False, method="min"))
        won = g[g["stage"] == "win"].set_index("season").sort_index()
        loss = -np.log(won["win"].clip(lower=1e-5))
        losses[name] = loss.to_numpy()
        top = g[g["rank"] == 1].drop_duplicates("season")
        out[str(name)] = {
            "winner_log_loss": round(float(loss.mean()), 3),
            "mean_winner_chance": round(float(won["win"].mean()), 3),
            "median_winner_rank": float(won["rank"].median()),
            "winner_in_top3": int((won["rank"] <= 3).sum()),
            "winner_in_top5": int((won["rank"] <= 5).sum()),
            "favourite_won": int((top["stage"] == "win").sum()),
            "favourite_expected": round(float(top["win"].sum()), 1),
            "brier": round(float(((g["win"] - (g["stage"] == "win")) ** 2).sum() / len(won)), 3),
            "calibration": calibration(g),
        }
    blind = np.log(p[p["model"] == "elo"].groupby("season").size().to_numpy())
    for name, loss in losses.items():
        others = {"blind_guess": blind, **{m: v for m, v in losses.items() if m != name}}
        out[name]["vs"] = {
            m: {"diff": round(float((loss - v).mean()), 3), "ci95": _interval(loss - v)}
            for m, v in others.items()
        }
    out["blind_guess"] = {"winner_log_loss": round(float(blind.mean()), 3)}
    return out


CALIBRATION_BINS = (
    ("win", [0, 0.02, 0.05, 0.1, 0.2, 1]),
    ("qf", [0, 0.1, 0.25, 0.5, 0.75, 1]),
)


def calibration(g: pd.DataFrame) -> dict[str, list[dict[str, float]]]:
    """Forecast against what happened, all clubs and seasons together. For the title there are only
    15 events, so the same check on reaching the quarter-finals (120 events) says more."""
    out = {}
    for event, edges in CALIBRATION_BINS:
        hit = g["stage"].map(STAGES.index) >= STAGES.index(event)
        group = np.clip(np.digitize(g[event], edges) - 1, 0, len(edges) - 2)
        rows = []
        for b in np.unique(group):
            q = group == b
            rows.append(
                {"from": edges[b], "to": edges[b + 1], "clubs": int(q.sum()),
                 "expected": round(float(g.loc[q, event].sum()), 1), "happened": int(hit[q].sum())}
            )  # fmt: skip
        out[event] = rows
    return out


# --- teams like this one ----------------------------------------------------------------------


def analogs(profile: pd.Series, past: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The `n` past teams closest to `profile`. Each trait counts the same and is measured against
    the field of its own season. `distance` is the average gap in standard deviations."""
    cols = [f"z_{c}" for c in PROFILE]
    pool = past.dropna(subset=cols)
    gap = pool[cols].to_numpy(float) - profile[cols].to_numpy(float)
    pool = pool.assign(distance=np.sqrt(np.nanmean(gap**2, axis=1)))
    return pool.nsmallest(n, "distance")


def check_analogs(profiles: pd.DataFrame, p: pd.DataFrame, n: int = 10) -> dict[str, float]:
    """Do similar teams share a fate? For every past club, forecast "reaches the quarter-finals"
    from its `n` closest teams of other seasons, and compare with the simulator (Brier score,
    lower is better)."""
    q = p[p["model"] == "adjusted"].set_index(["season", "club"])["qf"]
    rows = []
    good = {"qf", "sf", "final", "win"}
    base = 8 / 32
    for _, r in profiles.dropna(subset=[f"z_{c}" for c in PROFILE]).iterrows():
        like = analogs(r, profiles[profiles["season"] != r["season"]], n)
        rows.append((like["stage"].isin(good).mean(), q[r["season"], r["club"]], base,
                     r["stage"] in good))  # fmt: skip
    a = np.array(rows, dtype=float)
    b = ((a[:, :3] - a[:, 3:]) ** 2).mean(0).round(4)
    return {"analogs": b[0], "simulator": b[1], "same_for_all": b[2], "clubs": len(a)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="ucl-seasons",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args(argv)
    cfg = load_experiment(args.config)
    forecasts, profiles = replay_all(cfg, cfg.simulation.n)
    args.out.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.out / "season_forecasts.csv", index=False, float_format="%.5f")
    profiles.to_csv(args.out / "past_profiles.csv", index=False, float_format="%.4f")
    unused = forecasts[~forecasts["season"].isin(cfg.seasons.validation)]
    report: dict[str, Any] = {
        "models": score(forecasts),
        # Seasons that played no part in choosing the match model: the stricter test.
        "unused_seasons": {
            "seasons": sorted(unused["season"].unique()),
            "winner_log_loss": {m: v["winner_log_loss"] for m, v in score(unused).items()},
        },
        "by_season": by_season(forecasts),
        "analog_check": check_analogs(profiles, forecasts),
    }
    (args.out / "season_backtest.json").write_text(json.dumps(report, indent=2))
    for name, m in report["models"].items():
        print(name, {k: v for k, v in m.items() if k != "calibration"})
    print(report["unused_seasons"], report["analog_check"])


if __name__ == "__main__":
    main()
