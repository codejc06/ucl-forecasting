from datetime import date
from pathlib import Path

import pytest

from ucl_forecaster.sources.openfootball import (
    ParseError,
    parse_cl_txt,
    parse_football_json,
    parse_score,
    split_team,
)

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2-1 (1-0)", dict(home=2, away=1, home_ht=1, away_ht=0, home_aet=None)),
        ("0-0", dict(home=0, away=0, home_ht=None)),
        (
            "3-2 a.e.t. (3-0, 1-0)",
            dict(home=3, away=0, home_ht=1, away_ht=0, home_aet=3, away_aet=2, home_pens=None),
        ),
        (
            "4-3 pen. 1-1 a.e.t. (1-1, 0-1)",
            dict(
                home=1,
                away=1,
                home_ht=0,
                away_ht=1,
                home_aet=1,
                away_aet=1,
                home_pens=4,
                away_pens=3,
            ),
        ),
        (
            "8-7 pen. 0-0 a.e.t. (0-0)",
            dict(home=0, away=0, home_ht=None, home_aet=0, home_pens=8, away_pens=7),
        ),
    ],
)
def test_parse_score_keeps_90_minute_score(text, expected):
    s = parse_score(text)
    for k, v in expected.items():
        assert getattr(s, k) == v, k


@pytest.mark.parametrize("bad", ["2:1", "3-2 a.e.t.", "abc"])
def test_parse_score_rejects_bad_input(bad):
    with pytest.raises(ParseError):
        parse_score(bad)


def test_split_team():
    assert split_team("Real Madrid CF (ESP)") == ("Real Madrid CF", "ESP")
    assert split_team("FK Bodø/Glimt (NOR)") == ("FK Bodø/Glimt", "NOR")
    assert split_team("No Country") == ("No Country", None)


def test_parse_cl_txt_sample():
    res = parse_cl_txt((FIX / "cl_sample.txt").read_text(encoding="utf-8"), strict=True)
    ms = res.matches
    assert len(ms) == 6 and not res.skipped_lines
    assert ms[0].season == "2025-26"
    assert (ms[0].home_team, ms[0].away_team, ms[0].home_goals, ms[0].away_goals) == (
        "Athletic Club",
        "Arsenal FC",
        0,
        2,
    )
    assert ms[2].date == date(2025, 9, 17)  # line with no kick-off time
    assert ms[3].date == date(2026, 2, 25)  # year rolls over without being written
    assert (ms[3].home_goals, ms[3].away_goals, ms[3].home_goals_aet) == (3, 0, 3)
    final = ms[-1]
    assert final.neutral and not ms[0].neutral
    assert (final.home_goals, final.away_goals, final.home_pens, final.away_pens) == (1, 1, 4, 3)


def test_group_files_restart_in_september():
    """Old files list each group Sep->Dec, then the next group starts in Sep again."""
    ms = parse_cl_txt((FIX / "cl_groups_2019.txt").read_text(encoding="utf-8"), strict=True).matches
    assert [m.date for m in ms] == [
        date(2019, 9, 18),
        date(2019, 12, 11),
        date(2019, 9, 17),
        date(2020, 2, 18),
        date(2020, 8, 12),
        date(2020, 8, 23),
    ]
    # 2019-20 finished as a one-venue tournament in Lisbon from the quarter-finals.
    assert [m.neutral for m in ms] == [False, False, False, False, True, True]


def test_strict_mode_raises_on_unknown_line():
    with pytest.raises(ParseError):
        parse_cl_txt(
            "= UEFA Champions League 2025/26\n  Tue Sep 16 2025\n  ??? garbage\n", strict=True
        )


def test_parse_football_json_shapes():
    data = {
        "matches": [
            {
                "round": "Matchday 1",
                "date": "2025-08-15",
                "team1": "Liverpool FC",
                "team2": "AFC Bournemouth",
                "score": {"ft": [4, 2], "ht": [1, 0]},
            },
            {
                "round": "Matchday 1",
                "date": "2025-08-16",
                "team1": "Aston Villa FC",
                "team2": "Newcastle United FC",
                "score": [0, 0],
            },  # bare list, seen for 0-0s
            {
                "round": "Matchday 9",
                "date": "2026-10-20",
                "team1": "A",
                "team2": "B",
                "score": None,
            },  # not played yet
        ]
    }
    a, b, c = parse_football_json(data, "en.1", "2025-26")
    assert (a.competition, a.home_country, a.home_goals, a.away_goals, a.home_goals_ht) == (
        "ENG1",
        "ENG",
        4,
        2,
        1,
    )
    assert (b.home_goals, b.away_goals, b.home_goals_ht) == (0, 0, None)
    assert not c.played
