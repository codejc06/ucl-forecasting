"""Scoring rules for 3-way (home/draw/away) probability forecasts. Lower is better for all
except accuracy. `y` holds outcome indices (0 = home, 1 = draw, 2 = away)."""

from __future__ import annotations

import numpy as np

EPS = 1e-15


def _onehot(y: np.ndarray) -> np.ndarray:
    return np.eye(3)[np.asarray(y)]


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log probability of what happened. Uniform guessing scores ln 3 = 1.0986."""
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean over matches of sum over outcomes of (p - o)^2. Range 0..2."""
    return float(((p - _onehot(y)) ** 2).sum(axis=1).mean())


def rps(p: np.ndarray, y: np.ndarray) -> float:
    """Ranked probability score. Treats H > D > A as ordered, so calling a draw when the
    home side wins is less wrong than calling an away win. Standard in football forecasting."""
    cp = np.cumsum(p, axis=1)[:, :2]
    co = np.cumsum(_onehot(y), axis=1)[:, :2]
    return float(((cp - co) ** 2).sum(axis=1).mean() / 2)


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float((p.argmax(axis=1) == y).mean())


def score_all(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": log_loss(p, y),
        "brier": brier(p, y),
        "rps": rps(p, y),
        "accuracy": accuracy(p, y),
        "ece": expected_calibration_error(p, y),
        "n": int(len(y)),
    }


def per_match_log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))


def paired_bootstrap(
    loss_a: np.ndarray, loss_b: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> dict:
    """95% interval for mean(loss_a - loss_b). Negative means model A is better."""
    rng = np.random.default_rng(seed)
    diff = loss_a - loss_b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "p_a_better": float((means < 0).mean()),
    }


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    """Pool all three outcome probabilities, bin them, compare predicted vs observed rates."""
    probs = p.ravel()
    hits = _onehot(y).ravel()
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(probs, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = which == b
        if m.any():
            rows.append(
                {
                    "bin_lo": float(edges[b]),
                    "bin_hi": float(edges[b + 1]),
                    "n": int(m.sum()),
                    "mean_pred": float(probs[m].mean()),
                    "observed": float(hits[m].mean()),
                }
            )
    return rows


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Average gap between what was forecast and how often it happened, over the bins of
    `calibration_table`, weighted by bin size. 0.02 means forecasts are off by 2 points on
    average. It never reaches 0 on real data: small bins are off by luck alone."""
    rows = calibration_table(p, y, bins)
    gaps = sum(r["n"] * abs(r["mean_pred"] - r["observed"]) for r in rows)
    return float(gaps / sum(r["n"] for r in rows))
