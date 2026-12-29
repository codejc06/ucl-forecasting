"""Load the pipeline's `data/processed/matches.csv` into the frame the models expect.

Models identify clubs by `home`/`away`, which here are the pipeline's team ids (so
"Real Madrid" and "Real Madrid CF" are one club). Only played matches are kept.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import load_settings

COLUMNS = [
    "date", "season", "competition", "stage", "home", "away",
    "home_country", "away_country", "home_goals", "away_goals", "neutral",
]  # fmt: skip


def load_matches(
    path: Path | None = None, competitions: tuple[str, ...] | None = ("UCL",)
) -> pd.DataFrame:
    """`competitions=None` keeps everything, including domestic leagues."""
    path = path or load_settings().processed_dir / "matches.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `ucl-data history` and `ucl-data teams` first")
    df = pd.read_csv(
        path, dtype={"season": str, "kickoff": str}, keep_default_na=False, na_values=[""]
    )
    df = df.dropna(subset=["home_goals", "away_goals"])
    if competitions is not None:
        df = df[df["competition"].isin(competitions)]
    missing = (df["home_id"] == "") | df["home_id"].isna() | df["away_id"].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} matches have no team id: re-run `ucl-data teams`")
    df = df.rename(columns={"home_id": "home", "away_id": "away"})
    df["date"] = pd.to_datetime(df["date"])
    df["neutral"] = df["neutral"].astype(str).str.lower().eq("true")
    df[["home_goals", "away_goals"]] = df[["home_goals", "away_goals"]].astype(int)
    df["home_country"] = df["home_country"].fillna("")
    df["away_country"] = df["away_country"].fillna("")
    return df[COLUMNS].sort_values("date", kind="stable").reset_index(drop=True)
