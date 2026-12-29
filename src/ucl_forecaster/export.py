"""Collect the results into the files the report page reads (site/data/).

    ucl-export

`simulation.json` and `history.json` change every day. `report.json` holds how the method did on
past seasons and only changes when the models do.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from .experiment import Experiment, load_experiment
from .forecast.data import load_matches
from .names import short_name
from .simulation import RUNS_PER_DRAW

SCORES = ["log_loss", "brier", "rps", "accuracy", "ece"]


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


def data_summary(history: pd.DataFrame) -> dict[str, int]:
    return {
        "matches": len(history),
        "ucl": int((history["competition"] == "UCL").sum()),
        "clubs": len(set(history["home"]) | set(history["away"])),
        "seasons": history["season"].nunique(),
    }


def settings(cfg: Experiment) -> dict[str, float]:
    """The settings quoted in the page's methods section, so that text can't go out of date."""
    dc, sim = cfg.dixon_coles, cfg.simulation
    return {
        "half_life_days": dc.half_life_days, "sigma_team": dc.sigma_team,
        "sigma_country": dc.sigma_country, "domestic_weight": dc.domestic_weight,
        "prior_sd": cfg.adjustment.prior_sd, "elo_k": cfg.elo.k, "elo_home": cfg.elo.home_adv,
        "runs": sim.n, "range_draws": sim.range_draws, "runs_per_draw": RUNS_PER_DRAW,
    }  # fmt: skip


def build_report(reports: Path, history: pd.DataFrame, cfg: Experiment) -> dict[str, Any]:
    backtest = json.loads((reports / "backtest.json").read_text())
    seasons = json.loads((reports / "season_backtest.json").read_text())
    for row in seasons["by_season"]:
        row["winner"] = short_name(row["winner"])
        for model in ("elo", "dixon_coles", "adjusted"):
            row[model]["favourite"] = short_name(row[model]["favourite"])
    matches = {
        "chosen": backtest["chosen"],
        **{
            split: {
                "seasons": backtest[split]["seasons"],
                "models": {
                    name: {**{k: round(m["overall"][k], 4) for k in SCORES}, "n": m["overall"]["n"],
                           "vs_dixon_coles": m.get("vs_dixon_coles"), "vs_form": m.get("vs_form")}
                    for name, m in backtest[split]["models"].items()
                },
            }
            for split in ("validation", "test")
        },
    }  # fmt: skip
    return {
        "matches": matches,
        "seasons": seasons,
        "data": data_summary(history),
        "settings": settings(cfg),
    }


def build_history(path: Path) -> list[dict[str, Any]]:
    """One entry per forecast day: the title chance of every club that ever had 1% or more."""
    h = pd.read_csv(path)
    shown = h.groupby("club")["win"].max().loc[lambda s: s >= 0.01].index
    return [
        {"date": date, "kind": kind,
         "win": {short_name(c): w for c, w in zip(g["club"], g["win"], strict=True) if c in shown}}
        for (date, kind), g in h.groupby(["date", "kind"])
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="ucl-export", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("site/data"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    history = load_matches(competitions=None)
    report = build_report(args.reports, history, load_experiment(args.config))
    _write(args.out / "report.json", report)
    _write(args.out / "history.json", build_history(args.reports / "title_history.csv"))
    shutil.copyfile(args.reports / "simulation.json", args.out / "simulation.json")


if __name__ == "__main__":
    main()
