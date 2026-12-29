import numpy as np
import pytest

from ucl_forecaster import metrics


def test_uniform_scores():
    p = np.full((3, 3), 1 / 3)
    y = np.array([0, 1, 2])
    assert metrics.log_loss(p, y) == pytest.approx(np.log(3))
    assert metrics.brier(p, y) == pytest.approx(2 / 3)


def test_perfect_forecast():
    y = np.array([0, 1, 2])
    p = np.eye(3)[y]
    assert metrics.log_loss(p, y) == pytest.approx(0, abs=1e-12)
    assert metrics.brier(p, y) == 0
    assert metrics.rps(p, y) == 0
    assert metrics.accuracy(p, y) == 1


def test_rps_rewards_near_misses():
    y = np.array([0])  # home win
    draw_call = np.array([[0, 1, 0]])
    away_call = np.array([[0, 0, 1]])
    assert metrics.rps(draw_call, y) < metrics.rps(away_call, y)
    assert metrics.brier(draw_call, y) == metrics.brier(away_call, y)


def test_bootstrap_sign():
    rng = np.random.default_rng(1)
    a = rng.random(500)
    res = metrics.paired_bootstrap(a, a + 0.1)
    assert res["mean_diff"] == pytest.approx(-0.1)
    assert res["ci95"][1] < 0 and res["p_a_better"] == 1


def test_calibration_counts():
    p = np.array([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]])
    rows = metrics.calibration_table(p, np.array([0, 2]))
    assert sum(r["n"] for r in rows) == 6
