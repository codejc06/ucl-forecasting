"""One row per Champions League match with everything the models knew just before it.

Walking through the seasons day by day, this fits Dixon-Coles and Elo on all earlier matches and
notes, for both clubs, the expected goals, the Elo gap, recent form and the squad profile. The
squad model learns from this table how much each feature adds, and the backtests score with it.
Building it takes a minute, so it is cached in data/cache/ under a name that depends on the data
and the settings.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .experiment import Experiment
from .forecast.dixon_coles import DixonColesModel
from .forecast.elo import EloModel
from .forecast.recent import recent_form
from .squads import SquadTables, squad_table

FIRST_SEASON = "2012-13"  # squads are known from here; 2011-12 only feeds the ratings


def _season_rows(job: tuple[Experiment, pd.DataFrame, str]) -> pd.DataFrame:
    cfg, matches, season = job
    model, elo = DixonColesModel(cfg.dixon_coles), EloModel(cfg.elo)
    mask = (matches["season"] == season) & (matches["competition"] == "UCL")
    out = []
    for day, today in matches[mask].groupby("date", sort=True):
        history = matches[matches["date"] < day]
        model.fit(history, day)
        elo.fit(history, day)
        form = recent_form(model.rates, history, day)
        rows = today.copy()
        rows[["dc_home", "dc_away"]] = model.rates(today)
        rows["rho"] = model.rho
        rows["elo_gap"] = elo.rating_gaps(today)
        rows[["elo_H", "elo_D", "elo_A"]] = elo.predict_proba(today)
        for side in ("home", "away"):
            rows[f"form_{side}"] = today[side].map(form)
        out.append(rows)
    return pd.concat(out)


def club_days(matches: pd.DataFrame) -> pd.DataFrame:
    """Every (club, date) with a Champions League match."""
    ucl = matches[matches["competition"] == "UCL"]
    return pd.concat(
        [ucl[[s, "date"]].set_axis(["club", "date"], axis=1) for s in ("home", "away")],
        ignore_index=True,
    ).drop_duplicates()


def add_squads(rows: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    for side in ("home", "away"):
        p = profiles.rename(columns={"club": side})
        p = p.rename(columns={c: f"{c}_{side}" for c in p if c not in (side, "date")})
        rows = rows.merge(p, on=[side, "date"], how="left", validate="many_to_one")
    return rows


def build(cfg: Experiment, matches: pd.DataFrame, last: str) -> pd.DataFrame:
    """Rating columns for FIRST_SEASON..last. Seasons run in parallel: each starts from scratch,
    so no result depends on the order."""
    seasons = sorted(s for s in matches["season"].unique() if FIRST_SEASON <= s <= last)
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_season_rows, [(cfg, matches, s) for s in seasons]))
    return pd.concat(parts, ignore_index=True)


def load_evidence(
    cfg: Experiment,
    matches: pd.DataFrame,
    cache_dir: Path,
    lineups: bool = False,
    values: str = "summer",
) -> pd.DataFrame:
    """The table for every finished season (through the last test season)."""
    last = max(cfg.seasons.test)
    past = matches[matches["season"] <= last].reset_index(drop=True)
    digest = hashlib.sha256(pd.util.hash_pandas_object(past).to_numpy().tobytes())
    digest.update(repr((asdict(cfg.elo), asdict(cfg.dixon_coles))).encode())
    path = cache_dir / f"evidence-{digest.hexdigest()[:12]}.csv"
    if path.exists():
        rows = pd.read_csv(path, parse_dates=["date"], keep_default_na=False, na_values=[""])
    else:
        rows = build(cfg, past, last)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, index=False)
    tables = SquadTables.load(cache_dir, lineups)
    return add_squads(rows, squad_table(tables, club_days(rows), values))
