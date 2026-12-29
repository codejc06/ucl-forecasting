import pandas as pd
import pytest

from ucl_forecaster.validate import DataValidationError, validate

CLUBS = {"psg", "arsenal", "inter"}


def table(**changes):
    rows = [
        dict(competition="UCL", season="2025-26", stage="League, Matchday 1", date="2025-09-16",
             home_id="psg", away_id="arsenal", home_team="PSG", away_team="Arsenal",
             home_goals=2, away_goals=1, home_goals_ht=1, away_goals_ht=1),
        dict(competition="UCL", season="2025-26", stage="Finals, Round of 16", date="2026-03-10",
             home_id="psg", away_id="arsenal", home_team="PSG", away_team="Arsenal",
             home_goals=1, away_goals=1, home_goals_aet=2, away_goals_aet=1),
        dict(competition="UCL", season="2025-26", stage="Final", date="2026-05-30",
             home_id=None, away_id=None, home_team="TBD", away_team="TBD"),
    ]  # fmt: skip
    df = pd.DataFrame(rows)
    for column, value in changes.items():
        df[column] = df[column].astype(object)
        df.loc[0, column] = value
    return df


def test_good_data_passes():
    # Includes a knockout rematch at the same ground and an undecided final.
    assert len(validate(table(), CLUBS)) == 3


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"home_goals": 45}, "home_goals"),
        ({"home_goals": -1}, "home_goals"),
        ({"home_goals": None}, "both halves or neither"),
        ({"home_goals": 0}, "half-time"),
        ({"date": None}, "date"),
        ({"date": "2023-09-16"}, "inside the season"),
        ({"home_id": None}, "every team name has an id"),
        ({"home_id": "psg-2"}, "clubs.csv"),
        ({"away_id": "psg"}, "play itself"),
    ],
)
def test_bad_data_stops_the_pipeline(changes, message):
    with pytest.raises(DataValidationError, match=message):
        validate(table(**changes), CLUBS)


def test_duplicates_are_found_even_on_another_date():
    df = pd.concat([table(), table(date="2025-09-17").iloc[:1]], ignore_index=True)
    with pytest.raises(DataValidationError, match="appears twice"):
        validate(df, CLUBS)


def test_all_problems_are_reported_together():
    with pytest.raises(DataValidationError) as e:
        validate(table(home_goals=99, date=None), CLUBS)
    assert "home_goals" in str(e.value) and "date" in str(e.value)


def test_each_broken_rule_is_listed_once():
    with pytest.raises(DataValidationError) as e:
        validate(table(away_id="psg"), CLUBS)
    assert str(e.value).count("play itself") == 1
