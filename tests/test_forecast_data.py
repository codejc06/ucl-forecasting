import pandas as pd
import pytest

from ucl_forecaster.forecast.data import load_matches

HEADER = (
    "home_id,away_id,source,competition,season,stage,date,home_team,away_team,home_country,"
    "away_country,home_goals,away_goals,home_goals_ht,away_goals_ht,home_goals_aet,"
    "away_goals_aet,home_pens,away_pens,neutral,source_id\n"
)


def test_load_matches(tmp_path):
    f = tmp_path / "matches.csv"
    f.write_text(
        HEADER
        + "real-madrid,inter,openfootball,UCL,2025-26,Finals Final,2026-05-30,Real Madrid CF,"
        "Inter,ESP,ITA,1,1,0,0,2,1,,,True,\n"
        + "arsenal,chelsea,openfootball,ENG1,2025-26,Matchday 1,2025-08-16,Arsenal FC,Chelsea FC,"
        "ENG,ENG,2,0,,,,,,,False,\n"
        + "arsenal,psv,football-data,UCL,2026-27,League,2026-12-09,Arsenal FC,PSV,ENG,NED,,,,,,,,,"
        "False,123\n",
        encoding="utf-8",
    )
    ucl = load_matches(f)
    assert len(ucl) == 1  # domestic dropped, unplayed dropped
    row = ucl.iloc[0]
    assert (row.home, row.away, row.home_goals, row.away_goals) == ("real-madrid", "inter", 1, 1)
    assert bool(row.neutral) and row.season == "2025-26"
    assert isinstance(row.date, pd.Timestamp)
    assert len(load_matches(f, competitions=None)) == 2


def test_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        load_matches(tmp_path / "nope.csv")
