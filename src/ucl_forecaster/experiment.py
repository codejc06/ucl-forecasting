"""Load config.yaml into typed settings. (config.py is for secrets and folders; this file is for
everything that changes the results.)"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .forecast.adjusted import AdjustmentParams
from .forecast.dixon_coles import DixonColesParams
from .forecast.elo import EloParams


@dataclass(frozen=True)
class Seasons:
    validation: list[str]
    test: list[str]

    def __post_init__(self) -> None:
        if not self.validation or not self.test:
            raise ValueError("config: need at least one validation and one test season")
        if max(self.validation) >= min(self.test):
            raise ValueError("config: every validation season must come before every test season")


@dataclass(frozen=True)
class SimulationConfig:
    season: str = "2026-27"
    n: int = 20000
    seed: int = 0
    browser_draws: int = 200
    range_draws: int = 200


@dataclass(frozen=True)
class Experiment:
    seasons: Seasons
    elo: EloParams = field(default_factory=EloParams)
    dixon_coles: DixonColesParams = field(default_factory=DixonColesParams)
    adjustment: AdjustmentParams = field(default_factory=AdjustmentParams)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, section: str, values: dict[str, Any]) -> Any:
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"config: unknown setting in '{section}': {', '.join(sorted(unknown))}")
    return cls(**values)


def load_experiment(path: Path | str = "config.yaml") -> Experiment:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    classes = {
        "seasons": Seasons,
        "elo": EloParams,
        "dixon_coles": DixonColesParams,
        "adjustment": AdjustmentParams,
        "simulation": SimulationConfig,
    }
    unknown = set(raw) - set(classes)
    if unknown:
        raise ValueError(f"config: unknown section: {', '.join(sorted(unknown))}")
    parts = {name: _build(cls, name, raw.get(name) or {}) for name, cls in classes.items()}
    return Experiment(**parts)
