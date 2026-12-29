"""Test the match models on past Champions League seasons -> reports/backtest.json

    ucl-backtest

Two groups of seasons, set in config.yaml. Every choice is made on the validation seasons. The
test seasons are only scored. The table has one row per variant that was considered, so a reader
can see what was tried and not only what won.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .backtest import forecasts, report
from .config import load_settings
from .evidence import load_evidence
from .experiment import load_experiment
from .forecast.data import load_matches

SQUAD = ["value", "depth", "experience"]
VARIANTS: dict[str, list[str]] = {
    "form": ["form"],
    "value": ["value"],
    "depth": ["depth"],
    "experience": ["experience"],
    "age": ["age"],
    "availability": ["availability"],
    "stability": ["stability"],
    "squad": SQUAD,
    "form + value": ["form", "value"],
    "form + squad": [*SQUAD, "form"],
    "form + squad + age": [*SQUAD, "age", "form"],
    "everything": [*SQUAD, "squad_value", "age", "availability", "stability", "form"],
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="ucl-backtest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args(argv)
    cfg = load_experiment(args.config)
    evidence = load_evidence(
        cfg, load_matches(competitions=None), load_settings().cache_dir, lineups=True
    )
    chosen = next(n for n, f in VARIANTS.items() if set(f) == set(cfg.adjustment.features))
    out: dict[str, Any] = {"chosen": chosen, "variants": VARIANTS}
    for split in ("validation", "test"):
        seasons = getattr(cfg.seasons, split)
        known = evidence[evidence["season"] <= max(seasons)]  # nothing later is even loaded
        result = forecasts(known, seasons, VARIANTS, cfg.adjustment.prior_sd)
        out[split] = {"seasons": seasons, "models": report(*result, ["dixon_coles", "elo", "form"])}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "backtest.json").write_text(json.dumps(out, indent=1))

    print(f"model used: {chosen}\n")
    print("| model | validation | test | test v Dixon-Coles (95% interval) |\n|---|---|---|---|")
    for name in out["test"]["models"]:
        v, t = (out[s]["models"][name] for s in ("validation", "test"))
        d = t.get("vs_dixon_coles")
        gap = f"{d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else ""
        print(
            f"| {name} | {v['overall']['log_loss']:.4f} | {t['overall']['log_loss']:.4f} | {gap} |"
        )


if __name__ == "__main__":
    main()
