"""Checks on matches.csv that stop the pipeline before bad data reaches a model.

pandera describes what a correct table looks like and reports every row that breaks a rule, all
at once. Each rule here is a mistake that would otherwise change forecasts without any error.
"""

from __future__ import annotations

import csv
from importlib import resources
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

MAX_GOALS = 20  # the record in our data is 13


class DataValidationError(ValueError):
    pass


def known_clubs() -> set[str]:
    """Clubs a person has looked at: everything in clubs.csv."""
    text = resources.files("ucl_forecaster").joinpath("data/clubs.csv").read_text("utf-8")
    return {r["team_id"] for r in csv.DictReader(text.splitlines())}


def _round_key(df: pd.DataFrame) -> pd.Series:
    """Clubs can meet twice at the same ground in one UCL season (league phase, then knockout),
    but not in the same round."""
    stage = df["stage"].fillna("").str.replace(r",? ?Matchday \d+", "", regex=True)
    return stage.where(df["competition"] == "UCL", "league")


def _no_duplicates(df: pd.DataFrame) -> pd.Series:
    keys = df[["competition", "season", "home_id", "away_id"]].assign(round=_round_key(df))
    undecided = df["home_id"].isna() | df["away_id"].isna()  # "TBD v TBD" may repeat
    return ~keys.duplicated(keep=False) | undecided


def _date_in_season(df: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(df["season"].str[:4] + "-07-01", errors="coerce")
    end = start + pd.DateOffset(months=14)  # 2019-20 ran into late August
    return df["date"].isna() | ((df["date"] >= start) & (df["date"] <= end))


def _named(df: pd.DataFrame, side: str) -> pd.Series:
    return df[f"{side}_id"].notna() | (df[f"{side}_team"] == "TBD")


def _score() -> pa.Column:
    return pa.Column("Int64", pa.Check.in_range(0, MAX_GOALS), nullable=True)


def schema(clubs: set[str]) -> pa.DataFrameSchema:
    club = pa.Check(lambda s: s.isin(clubs), name="club is in clubs.csv")

    def check(fn, name: str) -> pa.Check:
        return pa.Check(fn, name=name)

    return pa.DataFrameSchema(
        {
            "competition": pa.Column(str),
            "season": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}$")),
            "date": pa.Column("datetime64[ns]", nullable=False),
            "home_id": pa.Column(str, club, nullable=True),
            "away_id": pa.Column(str, club, nullable=True),
            "home_goals": _score(),
            "away_goals": _score(),
            "home_goals_ht": _score(),
            "away_goals_ht": _score(),
            "home_goals_aet": _score(),
            "away_goals_aet": _score(),
        },
        checks=[
            check(_no_duplicates, "no match appears twice"),
            check(_date_in_season, "date is inside the season"),
            check(lambda d: _named(d, "home") & _named(d, "away"), "every team name has an id"),
            check(
                lambda d: d["home_id"].isna() | (d["home_id"] != d["away_id"]),
                "a club cannot play itself",
            ),
            check(
                lambda d: d["home_goals"].isna() == d["away_goals"].isna(),
                "a score has both halves or neither",
            ),
            *(
                check(
                    lambda d, s=side: (d[f"{s}_goals_ht"] <= d[f"{s}_goals"]).fillna(True),
                    f"{side} half-time goals are not above full time",
                )
                for side in ("home", "away")
            ),
            *(
                check(
                    lambda d, s=side: (d[f"{s}_goals_aet"] >= d[f"{s}_goals"]).fillna(True),
                    f"{side} goals after extra time are not below 90 minutes",
                )
                for side in ("home", "away")
            ),
        ],
    )


def validate(df: pd.DataFrame, clubs: set[str] | None = None) -> pd.DataFrame:
    """Return the table if it is correct, otherwise raise with a readable list of problems."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").astype("datetime64[ns]")
    for c in [c for c in df.columns if "_goals" in c]:
        df[c] = pd.to_numeric(df[c]).astype("Int64")  # text in a score raises here
    try:
        return schema(known_clubs() if clubs is None else clubs).validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        lines = []
        cases = e.failure_cases
        # Rules on whole rows are reported once per column: keep one entry per rule.
        cases["column"] = cases["column"].where(cases["schema_context"] == "Column", "row")
        for (column, rule), rows in cases.groupby(["column", "check"], dropna=False):
            where = rows["index"].dropna().unique()
            examples = [_describe(df.loc[i]) for i in where[:3]]
            lines.append(f"- {column}: {rule} ({len(where)} rows)\n    " + "\n    ".join(examples))
        hint = "New clubs: check the name was matched correctly, then add them to clubs.csv."
        raise DataValidationError(
            f"matches.csv failed {len(lines)} checks:\n" + "\n".join(lines) + f"\n{hint}"
        ) from None


def _describe(r: pd.Series) -> str:
    d = "no date" if pd.isna(r["date"]) else r["date"].date()
    return (
        f"{r['competition']} {d}: {r['home_team']} [{r['home_id']}] v {r['away_team']} "
        f"[{r['away_id']}] {r['home_goals']}-{r['away_goals']}"
    )


def validate_file(path: Path) -> int:
    df = pd.read_csv(
        path, dtype={"season": str, "kickoff": str}, keep_default_na=False, na_values=[""]
    )
    return len(validate(df))
