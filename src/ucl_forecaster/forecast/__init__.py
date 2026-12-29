"""Match models behind one interface (`MatchModel`), so the backtests can compare them."""

from .adjusted import AdjustedModel, AdjustmentParams
from .base import OUTCOMES, MatchModel, outcome_index
from .dixon_coles import DixonColesModel, DixonColesParams
from .elo import EloModel, EloParams

__all__ = [
    "OUTCOMES",
    "AdjustedModel",
    "AdjustmentParams",
    "DixonColesModel",
    "DixonColesParams",
    "EloModel",
    "EloParams",
    "MatchModel",
    "outcome_index",
]
