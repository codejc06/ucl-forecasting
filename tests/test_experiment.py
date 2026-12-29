from pathlib import Path

import pytest

from ucl_forecaster.evaluate import VARIANTS
from ucl_forecaster.experiment import load_experiment

CONFIG = Path(__file__).parents[1] / "config.yaml"


def write(tmp_path, old, new):
    p = tmp_path / "config.yaml"
    text = CONFIG.read_text()
    assert old in text
    p.write_text(text.replace(old, new))
    return p


def test_repo_config_loads_and_the_model_in_use_is_one_that_was_tested():
    cfg = load_experiment(CONFIG)
    assert not set(cfg.seasons.validation) & set(cfg.seasons.test)
    assert set(cfg.adjustment.features) in [set(f) for f in VARIANTS.values()]


def test_typos_are_errors(tmp_path):
    with pytest.raises(ValueError, match="prior_sdd"):
        load_experiment(write(tmp_path, "prior_sd:", "prior_sdd:"))
    with pytest.raises(ValueError, match="adjustmnt"):
        load_experiment(write(tmp_path, "adjustment:", "adjustmnt:"))


def test_validation_must_come_before_test(tmp_path):
    with pytest.raises(ValueError, match="before every test"):
        load_experiment(write(tmp_path, '"2023-24"]', '"2023-24", "2024-25"]'))
