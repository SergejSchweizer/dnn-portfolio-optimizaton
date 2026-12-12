from datetime import date

import numpy as np
import pandas as pd

from etf_prices.mlp.config import SYMBOLS
from etf_prices.mlp.dataset import make_observations
import etf_prices.mlp.dataset as dataset_module


def sessions(start, end):
    return [stamp.date() for stamp in pd.date_range(start, end, freq="B")]


def snapshot(monkeypatch):
    dates = sessions("2014-01-01", "2019-12-31")
    monkeypatch.setattr(dataset_module, "expected_sessions", lambda start, end: sessions(start, end))
    rows = []
    for si, symbol in enumerate(SYMBOLS):
        for i, day in enumerate(dates):
            close = 90 + si * 8 + i * 0.015 + np.sin(i / 11)
            rows.append({"symbol": symbol, "date": day, "adjusted_close": close,
                         "adjusted_open": close - 0.1, "adjusted_high": close + 0.5,
                         "adjusted_low": close - 0.5})
    return pd.DataFrame(rows)


def test_future_prices_and_ohlc_do_not_change_features_at_or_before_origin(monkeypatch):
    original = snapshot(monkeypatch)
    cutoff = pd.Timestamp("2017-06-30")
    changed = original.copy()
    future = pd.to_datetime(changed.date) > cutoff
    changed.loc[future, "adjusted_close"] *= 1.15
    changed.loc[future, "adjusted_open"] *= 1.15
    changed.loc[future, "adjusted_high"] *= 1.15
    changed.loc[future, "adjusted_low"] *= 1.15
    left, _ = make_observations(original, include_features=True)
    right, _ = make_observations(changed, include_features=True)
    feature_columns = [column for column in left if column.startswith("lag_") or column not in {
        "symbol", "origin_date", "target_date", "target", "split"}]
    left = left.loc[left.origin_date <= cutoff].sort_values(["symbol", "origin_date"])
    right = right.loc[right.origin_date <= cutoff].sort_values(["symbol", "origin_date"])
    key_columns = ["symbol", "origin_date"]
    assert left[key_columns].reset_index(drop=True).equals(right[key_columns].reset_index(drop=True))
    assert np.allclose(left[feature_columns], right[feature_columns], equal_nan=True)
    # Future targets may change, which proves the changed values actually reached
    # target construction without contaminating features at their origins.
    assert not np.allclose(left.target, right.target)
