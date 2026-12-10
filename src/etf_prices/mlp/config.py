from dataclasses import dataclass
from datetime import date

from ..config import FUNDS

SYMBOLS = tuple(FUNDS)
SNAPSHOT_START = date(2008, 1, 1)
TEST_START = date(2018, 1, 1)
TEST_END = date(2022, 12, 30)
SOURCE_END = date(2022, 12, 31)  # yfinance end is exclusive
LAG_COUNT = 25
HORIZON = 25
SEED = 42
VALIDATION_YEARS = (2015, 2016, 2017)
MIN_TRAIN_OBSERVATIONS = 100
MIN_VALIDATION_OBSERVATIONS = 20
SELECTION_TIE_TOLERANCE = 1e-12
OUTPUT_DIR = "data/mlp"


@dataclass(frozen=True)
class MLPConfig:
    hidden_layer_sizes: tuple[int, ...] = (32,)
    activation: str = "relu"
    solver: str = "adam"
    max_iter: int = 500
    early_stopping: bool = False
    random_state: int = SEED
    tol: float = 1e-4
    selection_tie_tolerance: float = SELECTION_TIE_TOLERANCE

    def as_dict(self):
        return {
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "activation": self.activation,
            "solver": self.solver,
            "max_iter": self.max_iter,
            "early_stopping": self.early_stopping,
            "random_state": self.random_state,
            "tol": self.tol,
            "selection_tie_tolerance": self.selection_tie_tolerance,
        }
