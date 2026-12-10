"""Leakage-safe ETF-specific lag and 25-session target observations."""
import math

import numpy as np
import pandas as pd

from .config import HORIZON, LAG_COUNT, SYMBOLS, TEST_END, TEST_START
from .snapshot import expected_sessions

LAG_COLUMNS = [f"lag_{lag}" for lag in range(1, LAG_COUNT + 1)]


def make_observations(snapshot):
    """Return development/test rows and explicit exclusions from a validated snapshot frame."""
    required = {"date", "symbol", "adjusted_close"}
    if not required.issubset(snapshot.columns):
        raise ValueError(f"Snapshot missing columns: {sorted(required - set(snapshot.columns))}")
    frame = snapshot.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["adjusted_close"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
    if frame["date"].isna().any() or frame["adjusted_close"].isna().any():
        raise ValueError("Snapshot has missing or invalid dates/prices")
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("Snapshot contains duplicate symbol/date rows")
    if not np.isfinite(frame["adjusted_close"]).all() or (frame["adjusted_close"] <= 0).any():
        raise ValueError("Snapshot prices must be finite and positive")
    wide = frame.pivot(index="date", columns="symbol", values="adjusted_close").sort_index().reindex(columns=list(SYMBOLS))
    if list(wide.columns) != list(SYMBOLS) or wide.isna().any().any():
        raise ValueError("Snapshot must contain aligned complete price histories for all five ETFs")
    expected_dates = expected_sessions(wide.index.min().date(), wide.index.max().date())
    if list(wide.index.date) != expected_dates:
        raise ValueError("Snapshot omits an expected trading session; refusing to bridge a price gap")
    if len(wide) < LAG_COUNT + HORIZON + 2:
        raise ValueError("Insufficient history for 25 lags and 25-session targets")
    records, exclusions = [], []
    for symbol in SYMBOLS:
        series = wide[symbol].to_numpy(dtype=float)
        dates = list(wide.index)
        for origin_idx in range(len(dates)):
            if origin_idx < LAG_COUNT + 1:
                exclusions.append({"symbol": symbol, "origin_date": dates[origin_idx].date().isoformat(), "reason": "insufficient_lag_history"})
                continue
            target_idx = origin_idx + HORIZON
            if target_idx >= len(dates):
                exclusions.append({"symbol": symbol, "origin_date": dates[origin_idx].date().isoformat(), "reason": "future_target_unavailable"})
                continue
            origin, target_date = dates[origin_idx], dates[target_idx]
            row = {"symbol": symbol, "origin_date": origin, "target_date": target_date,
                   "target": math.log(series[target_idx] / series[origin_idx])}
            for lag in range(1, LAG_COUNT + 1):
                row[f"lag_{lag}"] = math.log(series[origin_idx - lag] / series[origin_idx - lag - 1])
            if origin < pd.Timestamp(TEST_START):
                if target_date < pd.Timestamp(TEST_START):
                    row["split"] = "development"
                    records.append(row)
                else:
                    exclusions.append({"symbol": symbol, "origin_date": origin.date().isoformat(), "reason": "target_overlaps_test_boundary"})
            elif origin.date() >= TEST_START and target_date.date() <= TEST_END:
                row["split"] = "test"
                records.append(row)
            else:
                exclusions.append({"symbol": symbol, "origin_date": origin.date().isoformat(), "reason": "origin_or_target_outside_test_period"})
    observations = pd.DataFrame(records)
    if observations.duplicated(["symbol", "origin_date"]).any():
        raise ValueError("Duplicate forecast symbol/origin observations")
    for _, row in observations.iterrows():
        if not (row["origin_date"] < row["target_date"]):
            raise ValueError("Forecast target must occur after its origin")
    if observations.empty or set(observations["split"]) != {"development", "test"}:
        raise ValueError("Snapshot did not produce both development and test observations")
    return observations, pd.DataFrame(exclusions)
