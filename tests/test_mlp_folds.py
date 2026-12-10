from datetime import date

import pandas as pd
import pytest

from etf_prices.mlp.config import SYMBOLS
from etf_prices.mlp.dataset import make_observations
from etf_prices.mlp.folds import build_folds
from etf_prices.mlp.snapshot import expected_sessions


def dev_observations():
    sessions = expected_sessions(date(2014, 1, 1), date(2018, 3, 30))
    rows = []
    for symbol in SYMBOLS:
        for i, d in enumerate(sessions):
            rows.append({"date": d, "symbol": symbol, "adjusted_close": 100 + i * .1})
    observations, _ = make_observations(pd.DataFrame(rows))
    return observations.loc[observations.symbol == "SPY"]


def test_folds_expand_and_purge_by_target_before_validation_origin():
    folds = build_folds(dev_observations(), min_train=100, min_validation=20)
    assert [fold["year"] for fold in folds] == [2015, 2016, 2017]
    prior_train_count = 0
    for fold in folds:
        train, validation = fold["train"], fold["validation"]
        cutoff = validation.origin_date.min()
        assert (train.target_date < cutoff).all()
        assert (validation.target_date < pd.Timestamp("2018-01-01")).all()
        assert len(train) >= prior_train_count
        prior_train_count = len(train)
        assert fold["metadata"]["purged_training_origins"] > 0


def test_too_small_validation_fold_is_rejected():
    with pytest.raises(ValueError, match="too small"):
        build_folds(dev_observations(), years=(2017,), min_train=10_000, min_validation=1)
