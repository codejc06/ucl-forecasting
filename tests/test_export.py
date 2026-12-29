import json

import numpy as np
import pandas as pd

from ucl_forecaster.export import build_history
from ucl_forecaster.simulation import TRAITS, describe, export, title_range
from ucl_forecaster.tournament import Season, simulate


def test_simulation_export_is_complete_and_small():
    from test_tournament import fixtures_36, flat_draws

    rng = np.random.default_rng(0)
    goals = np.full((144, 2), -1)
    goals[:100] = rng.poisson(1.4, (100, 2))
    s = Season([f"T{i}" for i in range(36)], ["X"] * 36, fixtures_36(), goals)
    draws = flat_draws(500)
    result = simulate(s, draws, rng)
    data = export(s, "2026-27", pd.Timestamp("2026-12-23"), result, draws,
                  ["2026-09-16"] * 144, browser_draws=50)  # fmt: skip
    text = json.dumps(data)
    assert len(text) < 120_000
    assert data["teams"][0]["name"] == "T0"
    assert sorted(t["position"] for t in data["teams"]) == list(range(1, 37))
    assert sum(t["points"] for t in data["teams"]) == sum(
        2 if a == b else 3 for a, b in goals[:100]
    )
    assert [len(f) for f in data["fixtures"]] == [5] * 100 + [3] * 44
    assert np.shape(data["browser"]["attack"]) == (50, 36)


def test_history_keeps_only_clubs_that_mattered(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text(
        "date,kind,club,win\n2026-12-10,replay,psg,0.2\n2026-12-10,replay,lask-linz,0.0\n"
        "2027-01-19,live,psg,0.3\n"
    )
    first, second = build_history(path)
    assert first == {"date": "2026-12-10", "kind": "replay", "win": {"PSG": 0.2}}
    assert second["kind"] == "live"


def test_strengths_and_weaknesses_follow_the_ranking():
    profile = pd.DataFrame({c: np.linspace(10, 1, 12) for c, *_ in TRAITS})
    profile["club"] = [f"c{i}" for i in range(12)]
    profile["form"] = profile["form"][::-1].to_numpy()  # the best club has the worst form
    out = describe(profile, ["c0"])["c0"]
    assert [f["rank"] for f in out["strengths"]] == [1, 1, 1]
    assert [(f["trait"], f["rank"]) for f in out["weaknesses"]] == [("Recent form", 12)]


def test_title_range_brackets_the_chance():
    from test_tournament import flat_draws, season

    draws = flat_draws(50, attack=np.linspace(0.8, -0.8, 36))
    low, high = title_range(season(), draws, 20, np.random.default_rng(0))
    assert low.shape == (36,) and (low <= high).all()
    assert low[0] > high[-1]
