"""Leakage-safe ETF-specific lag and 25-session target observations."""
import numpy as np
import pandas as pd

from .config import HORIZON, LAG_COUNT, SYMBOLS, TEST_END, TEST_START
from .features import build_features, candidate_registry
from .snapshot import expected_sessions

LAG_COLUMNS = [f"lag_{lag}" for lag in range(1, LAG_COUNT + 1)]


def make_observations(snapshot, *, include_features=False, feature_ids=None):
    """Return model observations and exclusions from a validated price snapshot.

    With ``include_features=True``, add the causal feature registry and retain
    only origins complete across that ETF's whole available candidate set. The
    resulting rows can be shared by extended and lag-only selection. The default
    preserves the historic lag-only observation contract.
    """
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
        raise ValueError("Insufficient history for 30 lags and 25-session targets")
    records, exclusions = [], []
    feature_ids_by_symbol = {}
    for symbol in SYMBOLS:
        series = wide[symbol].to_numpy(dtype=float)
        dates = list(wide.index)
        feature_frame = None
        active_feature_ids = ()
        if include_features:
            symbol_frame = frame.loc[frame["symbol"] == symbol].copy()
            symbol_frame = symbol_frame.set_index("date").reindex(wide.index)
            development_mask = wide.index < pd.Timestamp(TEST_START)
            ohlc_values, ohlc_reason = _validated_ohlc(
                symbol_frame, wide.index, frame.columns, development_mask=development_mask)
            ohlc_available = ohlc_values is not None
            if not ohlc_available and any(name in frame.columns for name in
                                          ("adjusted_open", "adjusted_high", "adjusted_low", "open", "high", "low")):
                exclusions.append({"symbol": symbol, "origin_date": None,
                                   "reason": "ohlc_candidate_family_unavailable",
                                   "feature_id": "OHLC", "scope": "candidate",
                                   "detail": ohlc_reason})
            definitions = candidate_registry(ohlc_available=ohlc_available)
            active_feature_ids = tuple(item.feature_id for item in definitions if item.family != "return_lag")
            feature_ids_by_symbol[symbol] = active_feature_ids
            if feature_ids is not None:
                requested_ids = tuple(feature_ids)
                unknown = sorted(set(requested_ids) - set(active_feature_ids))
                ohlc_ids = {item.feature_id for item in candidate_registry(ohlc_available=True)
                            if item.requires_ohlc}
                unexpected = sorted(set(unknown) - ohlc_ids)
                if unexpected:
                    raise ValueError(f"Requested features are unavailable for {symbol}: {unexpected}")
                if unknown:
                    exclusions.append({"symbol": symbol, "origin_date": None,
                                       "reason": "ohlc_candidate_family_unavailable",
                                       "feature_id": "|".join(unknown), "scope": "candidate",
                                       "detail": ohlc_reason or "OHLC data unavailable"})
                active_feature_ids = tuple(feature_id for feature_id in requested_ids
                                           if feature_id in set(active_feature_ids))
            built = build_features(pd.Series(series, index=wide.index), **(ohlc_values or {}))
            feature_frame = built.loc[:, list(active_feature_ids)]
        for origin_idx in range(len(dates)):
            if origin_idx < LAG_COUNT:
                exclusions.append({"symbol": symbol, "origin_date": dates[origin_idx].date().isoformat(), "reason": "insufficient_lag_history"})
                continue
            target_idx = origin_idx + HORIZON
            if target_idx >= len(dates):
                exclusions.append({"symbol": symbol, "origin_date": dates[origin_idx].date().isoformat(), "reason": "future_target_unavailable"})
                continue
            origin, target_date = dates[origin_idx], dates[target_idx]
            row = {"symbol": symbol, "origin_date": origin, "target_date": target_date,
                   "target": series[target_idx] / series[origin_idx] - 1.0}
            for lag in range(1, LAG_COUNT + 1):
                # The rolling compounded simple return includes the return at
                # the forecast origin: prod(1 + Ret/100) - 1 = P[t]/P[t-n] - 1.
                row[f"lag_{lag}"] = series[origin_idx] / series[origin_idx - lag] - 1.0
            if feature_frame is not None:
                feature_values = feature_frame.iloc[origin_idx]
                invalid_features = feature_values.index[~np.isfinite(feature_values.to_numpy(dtype=float))]
                if len(invalid_features):
                    reason = ("missing_test_candidate_feature" if origin.date() >= TEST_START
                              else "missing_common_candidate_feature")
                    exclusions.append({"symbol": symbol, "origin_date": origin.date().isoformat(),
                                       "reason": reason,
                                       "feature_id": "|".join(invalid_features), "scope": "observation"})
                    continue
                row.update(feature_values.to_dict())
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
    observations.attrs["feature_ids_by_symbol"] = feature_ids_by_symbol
    return observations, pd.DataFrame(exclusions)


def _ohlc_columns(columns):
    """Return the supported adjusted OHLC column names, or an empty tuple."""
    for names in (("adjusted_open", "adjusted_high", "adjusted_low"),
                  ("open", "high", "low")):
        if set(names) <= set(columns):
            return names
    return ()


def _validated_ohlc(symbol_frame, session_index, columns, *, development_mask=None):
    """Keep OHLC candidates if development has valid data; preserve gaps as NaN.

    Candidate availability is decided from the development period only. Invalid
    rows are not filled; their rolling-feature warm-up remains missing and the
    shared observation filter excludes affected origins.
    """
    names = _ohlc_columns(columns)
    if not names:
        return None, "adjusted OHLC fields are absent"
    candidate = symbol_frame.loc[:, list(names)].apply(pd.to_numeric, errors="coerce")
    if not candidate.index.equals(session_index):
        candidate = candidate.reindex(session_index)
    close_values = pd.to_numeric(symbol_frame["adjusted_close"], errors="coerce").reindex(session_index).to_numpy(dtype=float)
    o, h, l = (candidate[column].to_numpy(dtype=float) for column in names)
    valid = (np.isfinite(o) & np.isfinite(h) & np.isfinite(l)
             & np.isfinite(close_values) & (o > 0) & (h > 0) & (l > 0)
             & (l <= np.minimum(o, close_values))
             & (np.maximum(o, close_values) <= h))
    if development_mask is None:
        development_mask = np.ones(len(session_index), dtype=bool)
    development_mask = np.asarray(development_mask, dtype=bool)
    if development_mask.shape != valid.shape:
        raise ValueError("Development mask does not align with OHLC sessions")
    if not valid[development_mask].any():
        return None, "No valid OHLC observations are available during development"
    # Invalid bars, in development or test, propagate NaNs through causal
    # indicators. The shared sample filter then excludes affected origins.
    values = {name: pd.Series(np.where(valid, array, np.nan), index=session_index)
              for name, array in zip(("open", "high", "low"), (o, h, l))}
    return values, None
