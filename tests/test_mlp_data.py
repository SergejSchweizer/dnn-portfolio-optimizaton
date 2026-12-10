from datetime import date

import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.config import SYMBOLS
from etf_prices.mlp.dataset import make_observations
from etf_prices.mlp.snapshot import expected_sessions


def toy_snapshot(sessions):
    return pd.DataFrame([
        {"snapshot_id": "s", "date": d, "symbol": symbol, "adjusted_close": float(100 + index * 0.1 + sidx * 10)}
        for sidx, symbol in enumerate(SYMBOLS) for index, d in enumerate(sessions)
    ])


def test_known_lags_target_dates_and_boundary_exclusions():
    sessions = expected_sessions(date(2017, 9, 1), date(2018, 5, 30))
    frame = toy_snapshot(sessions)
    observations, exclusions = make_observations(frame)
    symbol_rows = observations.loc[observations.symbol == "SPY"].sort_values("origin_date")
    first = symbol_rows.iloc[0]
    origin_index = sessions.index(pd.Timestamp(first.origin_date).date())
    assert origin_index >= 26
    prices = frame.loc[frame.symbol == "SPY"].sort_values("date").adjusted_close.to_numpy()
    assert first["lag_1"] == pytest.approx(np.log(prices[origin_index - 1] / prices[origin_index - 2]))
    assert first["lag_25"] == pytest.approx(np.log(prices[origin_index - 25] / prices[origin_index - 26]))
    assert first["target"] == pytest.approx(np.log(prices[origin_index + 25] / prices[origin_index]))
    assert (pd.Timestamp(first.target_date) - pd.Timestamp(first.origin_date)).days >= 25
    assert first.target_date == pd.Timestamp(sessions[origin_index + 25])
    assert set(observations.split) == {"development", "test"}
    assert "target_overlaps_test_boundary" in set(exclusions.reason)
    assert (exclusions.reason == "insufficient_lag_history").sum() == 26 * len(SYMBOLS)


def test_missing_trading_session_is_rejected_not_bridged():
    sessions = expected_sessions(date(2017, 9, 1), date(2018, 5, 30))
    frame = toy_snapshot(sessions)
    frame = frame.loc[frame.date != sessions[10]]
    with pytest.raises(ValueError, match="omits an expected trading session"):
        make_observations(frame)


def test_snapshot_duplicate_or_invalid_prices_are_rejected():
    sessions = expected_sessions(date(2017, 9, 1), date(2018, 5, 30))
    frame = toy_snapshot(sessions)
    with pytest.raises(ValueError, match="duplicate"):
        make_observations(pd.concat([frame, frame.iloc[[0]]]))
    frame.loc[0, "adjusted_close"] = 0
    with pytest.raises(ValueError, match="finite and positive"):
        make_observations(frame)
