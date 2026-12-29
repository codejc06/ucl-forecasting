"""The page re-runs the season in JavaScript. It must give the same answers as Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ucl_forecaster.simulation import export
from ucl_forecaster.tournament import Season, simulate

SCRIPT = Path(__file__).parent / "js" / "parity.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_simulator_matches_python(tmp_path):
    from test_tournament import fixtures_36, flat_draws

    rng = np.random.default_rng(0)
    goals = np.full((144, 2), -1)
    goals[:100] = rng.poisson(1.4, (100, 2))
    s = Season([f"T{i}" for i in range(36)], ["X"] * 36, fixtures_36(), goals)
    draws = flat_draws(20_000, attack=np.linspace(-0.6, 0.6, 36))
    result = simulate(s, draws, rng)
    data = export(s, "2026-27", pd.Timestamp("2026-12-23"), result, draws,
                  ["2027-01-20"] * 144, browser_draws=200)  # fmt: skip
    file = tmp_path / "simulation.json"
    file.write_text(json.dumps(data))
    run = subprocess.run(["node", SCRIPT, file], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
