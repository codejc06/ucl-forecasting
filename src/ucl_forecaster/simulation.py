"""Forecast the current season: who wins it, how sure are we, and why.

    ucl-simulate            # today's forecast -> reports/simulation.json, reports/title_history.csv
    ucl-simulate --replay   # also fill in what the forecast would have been after each match day

Every simulated season uses its own plausible set of ratings, so the title chances include doubt
about how good the clubs are. The range next to each chance answers a different question: if we
knew the ratings exactly, how far could the chance move? It is the middle 80% of the title chances
over many plausible sets of ratings.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_settings
from .current import current_profiles
from .evidence import load_evidence
from .experiment import Experiment, load_experiment
from .forecast.adjusted import AdjustedModel
from .forecast.data import load_matches
from .forecast.dixon_coles import DixonColesModel, StrengthDraws
from .names import short_name
from .seasons import SeasonMissing, analogs, club_profiles, fit_adjusted, load_season
from .squads import SquadTables
from .tournament import ROUNDS, Season, SimulationResult, rank_table, season_from_matches, simulate

CONTENDERS = 8
RUNS_PER_DRAW = 1000
# What a contender is compared on: column of the profile, label, how to print the value.
TRAITS = [
    ("attack", "Attack", "{:.2f}x the average club's goals"),
    ("defence", "Defence", "concedes {:.2f}x the average"),
    ("form", "Recent form", "{:+.2f} goals a match against expectation"),
    ("points", "Results in this competition", "{:.1f} points a match"),
    ("top11_eur", "Best eleven", "€{:.0f}m"),
    ("depth_eur", "Depth, players 12 to 18", "€{:.0f}m"),
    ("knockout_minutes", "Knockout experience", "{:.0f} minutes a player"),
]


def title_range(
    season: Season, draws: StrengthDraws, sets: int, rng: np.random.Generator
) -> np.ndarray:
    """(2, clubs): 10th and 90th percentile of the title chance over `sets` sets of ratings."""
    repeated = draws[np.repeat(np.arange(sets), RUNS_PER_DRAW)]
    champion = simulate(season, repeated, rng).champion.reshape(sets, RUNS_PER_DRAW)
    k = len(season.teams)
    chance = np.array([np.bincount(row, minlength=k) for row in champion]) / RUNS_PER_DRAW
    return np.percentile(chance, [10, 90], axis=0)


def describe(profile: pd.DataFrame, clubs: list[str], n: int = 3) -> dict[str, dict[str, Any]]:
    """Each club's strengths and weaknesses: where it ranks among all clubs of the season. A trait
    is a strength from 8th place up and a weakness from 9th place down."""
    out: dict[str, dict[str, Any]] = {}
    rank = {c: profile[c].rank(ascending=False, method="min") for c, *_ in TRAITS}
    rows = profile.reset_index(drop=True)
    for i, club in enumerate(rows["club"]):
        if club not in clubs:
            continue
        facts: list[dict[str, Any]] = []
        for column, label, text in TRAITS:
            value = rows.at[i, column]
            if pd.isna(value):
                continue
            shown = 1 / value if column == "defence" else value
            facts.append(
                {"trait": label, "value": text.format(shown), "rank": int(rank[column].iloc[i])}
            )
        facts.sort(key=lambda f: f["rank"])
        out[club] = {
            "strengths": [f for f in facts if f["rank"] <= 8][:n],
            "weaknesses": [f for f in reversed(facts) if f["rank"] >= 9][:n],
        }
    return out


def similar_teams(profile: pd.DataFrame, clubs: list[str], past: pd.DataFrame) -> dict[str, Any]:
    out = {}
    for club in clubs:
        row = profile.set_index("club").loc[club]
        out[club] = [
            {"club": short_name(r.club), "season": r.season, "stage": r.stage,
             "distance": round(r.distance, 2)}
            for r in analogs(row, past).itertuples()
        ]  # fmt: skip
    return out


def export(
    season: Season,
    label: str,
    as_of: pd.Timestamp,
    result: SimulationResult,
    draws: StrengthDraws,
    dates: list[str],
    browser_draws: int,
    extra: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compact JSON for the report. `browser` holds what a page needs to re-simulate: the
    fixtures with their scores, and a sample of parameter sets. `extra`: more facts by club."""
    g = season.goals
    rng = np.random.default_rng(0)
    played = np.where(g < 0, 0, g)
    done = g[:, 0] >= 0
    table = _current_table(season, played, done, rng)
    d = slice(0, browser_draws)
    clubs = []
    for i, team in enumerate(season.teams):
        p = {r: round(float(result.counts[r][i] / result.n), 4) for r in ROUNDS}
        clubs.append(
            {
                "id": team,
                "name": short_name(team),
                "country": season.countries[i],
                "attack": round(float(draws.attack[:, i].mean()), 3),
                "defence": round(float(draws.defence[:, i].mean()), 3),
                **table[i],
                "expected_points": round(float(result.points[i]), 2),
                "p": p,
                **(extra or {}).get(team, {}),
            }
        )
    return {
        "season": label,
        "as_of": as_of.date().isoformat(),
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "simulations": result.n,
        "max_error": round(result.max_error(), 4),
        "teams": clubs,
        "fixtures": [
            [int(h), int(a), dates[i], *([int(x) for x in g[i]] if done[i] else [])]
            for i, (h, a) in enumerate(season.fixtures)
        ],
        "browser": {
            "mu": np.round(draws.mu[d], 3).tolist(),
            "home_adv": np.round(draws.home_adv[d], 3).tolist(),
            "rho": np.round(draws.rho[d], 3).tolist(),
            "attack": np.round(draws.attack[d], 3).tolist(),
            "defence": np.round(draws.defence[d], 3).tolist(),
        },
        "knockout": {
            "legs": [[h, a, *score] for (h, a), score in season.legs.items()],
            "drawn": {r: [sorted(p) for p in pairs] for r, pairs in season.drawn.items()},
            "winners": [[r, *sorted(p), w] for (r, p), w in season.winners.items()],
        },
    }


def _current_table(season: Season, played, done, rng) -> list[dict[str, int]]:
    rows = [{"played": 0, "points": 0, "gf": 0, "ga": 0} for _ in season.teams]
    for (h, a), (x, y), ok in zip(season.fixtures, played, done, strict=True):
        if not ok:
            continue
        for i, gf, ga in ((h, x, y), (a, y, x)):
            rows[i]["played"] += 1
            rows[i]["points"] += 3 if gf > ga else int(gf == ga)
            rows[i]["gf"] += int(gf)
            rows[i]["ga"] += int(ga)
    if done.any():
        f, s = season.fixtures[done], played[done]
        order = rank_table(f, s[None, :, 0], s[None, :, 1], rng, len(season.teams))[0]
        for pos, i in enumerate(order, 1):
            rows[i]["position"] = pos
    return rows


class Forecaster:
    """Everything that stays the same between two forecast days of the current season."""

    def __init__(self, cfg: Experiment):
        self.cfg, s = cfg, load_settings()
        self.raw = load_season(cfg.simulation.season)
        self.matches = load_matches(competitions=None)
        self.evidence = load_evidence(cfg, self.matches, s.cache_dir)
        self.tables = SquadTables.load(s.cache_dir)
        self.squads = s.processed_dir / "squads_current.csv"
        self.names = pd.read_csv(
            s.processed_dir / "team_names.csv", keep_default_na=False, na_values=[""]
        )

    def on(
        self, day: pd.Timestamp, n: int, hide: bool = False
    ) -> tuple[Season, AdjustedModel, pd.DataFrame, StrengthDraws, SimulationResult]:
        """The forecast on the morning of `day`. `hide`: pretend later results don't exist yet."""
        season = season_from_matches(self.raw, day if hide else None)
        profiles = current_profiles(self.squads, self.names, self.tables, day)
        history = self.matches[self.matches["date"] < day]
        model = fit_adjusted(self.cfg, history, self.evidence, profiles, day)
        rng = np.random.default_rng(self.cfg.simulation.seed)
        draws = model.strength_draws(list(zip(season.teams, season.countries, strict=True)), n, rng)
        return season, model, profiles, draws, simulate(season, draws, rng)


def history_rows(
    season: Season, result: SimulationResult, day: pd.Timestamp, kind: str
) -> pd.DataFrame:
    p = pd.DataFrame({r: result.counts[r] / result.n for r in ROUNDS}).round(4)
    p.insert(0, "club", season.teams)
    p.insert(0, "kind", kind)
    p.insert(0, "date", day.date().isoformat())
    return p.sort_values("win", ascending=False)


def save_history(path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Add one day's forecast. A forecast made on the day itself ("live") is never replaced by a
    replayed one, and a second run on the same day replaces the first."""
    if path.exists():
        old = pd.read_csv(path)
        for (day, kind), _ in rows.groupby(["date", "kind"]):
            same = old["date"] == day
            if kind == "replay" and (same & (old["kind"] == "live")).any():
                rows = rows[rows["date"] != day]
            else:
                old = old[~same]
        rows = pd.concat([old, rows]) if len(rows) else old
    rows = rows.sort_values(["date", "win"], ascending=[True, False], kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)
    return rows


def replay_days(raw: pd.DataFrame, today: pd.Timestamp) -> list[pd.Timestamp]:
    """Before the first match, and the day after each match day so far."""
    league = raw[raw["stage"].str.lower().str.startswith("league")]
    last = league.groupby("stage")["date"].max() + pd.Timedelta(days=1)
    return [league["date"].min(), *sorted(d for d in last if d < today)]


def run(cfg: Experiment, today: pd.Timestamp, out: Path, replay: bool) -> dict[str, Any]:
    sim, f = cfg.simulation, Forecaster(cfg)
    history = out / "title_history.csv"
    if replay:
        for day in replay_days(f.raw, today):
            season, *_, result = f.on(day, sim.n, hide=True)
            save_history(history, history_rows(season, result, day, "replay"))
    season, model, profiles, draws, result = f.on(today, sim.n)
    save_history(history, history_rows(season, result, today, "live"))

    clubs = list(zip(season.teams, season.countries, strict=True))
    rng = np.random.default_rng(sim.seed + 1)
    low, high = title_range(season, draws, sim.range_draws, rng)
    # The same forecast from results alone, to show what form and squads change.
    base = simulate(season, DixonColesModel.strength_draws(model, clubs, sim.n, rng), rng)

    profile = club_profiles(model, f.raw, clubs, profiles, today)
    strength = model.point_strengths(clubs)
    profile["attack"], profile["defence"] = np.exp(strength[0]), np.exp(strength[1])
    profile["top11_eur"] /= 1e6
    profile["depth_eur"] = np.exp(profile["depth"]) / 1e6
    profile["knockout_minutes"] = np.expm1(profile["experience"])
    order = np.argsort(-result.counts["win"])
    top = [season.teams[i] for i in order[:CONTENDERS]]
    why = describe(profile, top)
    past = pd.read_csv(out / "past_profiles.csv")
    alike = similar_teams(profile, top, past)
    # What form and squad add to a club's strength, as a change in the goals it scores.
    adds = pd.DataFrame(model.contributions(season.teams), columns=model.features)
    form = adds["form"] if "form" in adds else adds.sum(axis=1) * 0
    squad = adds.sum(axis=1) - form
    extra: dict[str, dict[str, Any]] = {}
    for i, team in enumerate(season.teams):
        extra[team] = {
            "range": [round(float(low[i]), 3), round(float(high[i]), 3)],
            "win_results_only": round(float(base.counts["win"][i] / sim.n), 4),
            "adds": {
                "form": round(float(np.expm1(form[i])), 3),
                "squad": round(float(np.expm1(squad[i])), 3),
            },
        }
        if team in why:
            extra[team] |= {**why[team], "similar": alike[team]}

    league = f.raw[f.raw["stage"].str.lower().str.startswith("league")]
    dates = league.sort_values("date", kind="stable")["date"].dt.strftime("%Y-%m-%d").tolist()
    data = export(season, sim.season, today, result, draws, dates, sim.browser_draws, extra)
    data["weights"] = {
        name: {"weight": round(float(w), 4), "sd": round(float(v) ** 0.5, 4)}
        for name, w, v in zip(model.features, model.weights, np.diag(model.cov), strict=True)
    }
    data["squads"] = {
        "players": int(profiles["players"].sum()),
        "matched": int(profiles["matched"].sum()),
        "fallback": [short_name(c) for c in profiles.loc[profiles["matched"] < 14, "club"]],
    }
    (out / "simulation.json").write_text(
        json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )
    return data


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="ucl-simulate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--replay", action="store_true", help="also forecast from earlier match days")
    p.add_argument("--skip-missing", action="store_true", help="no data for the season: do nothing")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    try:
        data = run(load_experiment(args.config), today, args.out, args.replay)
    except SeasonMissing as e:
        if not args.skip_missing:
            raise
        print(f"skipped: {e}")
        return
    for t in sorted(data["teams"], key=lambda t: -t["p"]["win"])[:CONTENDERS]:
        lo, hi = t["range"]
        print(f"{t['name']:16} {100 * t['p']['win']:5.1f}%  ({100 * lo:.0f} to {100 * hi:.0f}%)")


if __name__ == "__main__":
    main()
