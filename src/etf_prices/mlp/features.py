"""Causal price and OHLC features used by the ETF study.

Every rolling window is measured in trading observations and includes its
right-hand endpoint.  The caller is responsible for aligning these columns
with forecast origins and for deciding whether the optional OHLC data is
available for the whole candidate run.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureDefinition:
    """Stable candidate metadata; duplicate formulas retain separate IDs."""

    feature_id: str
    family: str
    parameters: tuple[int, ...] = ()
    requires_ohlc: bool = False


LOG_RETURN_WINDOWS = (1, 2, 3, 4, 5, 8, 10, 20)
GEOMETRIC_RETURN_WINDOWS = (4, 5, 8, 10, 16, 20, 50)
MEAN_RETURN_WINDOWS = (5, 10, 20)
VOLATILITY_WINDOWS = (5, 8, 10, 20, 32, 40, 96)
SMA_PAIRS = ((5, 15), (5, 20), (10, 20), (10, 40))
RSI_WINDOWS = (3, 5, 7, 14)
ROC_WINDOWS = (1, 2, 3, 4, 5, 8, 10, 20)
DRAWDOWN_WINDOWS = (20, 32, 60, 96)
LEVEL_AUTOCORR = ((1, 60), (5, 60), (20, 120))
RETURN_AUTOCORR = ((1, 96), (4, 96), (8, 192))
OHLC_WINDOWS = (1, 5)


def feature_registry(ohlc_available=False):
    """Return the canonical candidate definitions in deterministic order."""
    items = [FeatureDefinition("log_level", "level")]
    items += [FeatureDefinition(f"log_return_{n}obs", "log_return", (n,)) for n in LOG_RETURN_WINDOWS]
    items += [FeatureDefinition(f"return_geom_{n}obs_pct", "geometric_return", (n,)) for n in GEOMETRIC_RETURN_WINDOWS]
    items += [FeatureDefinition(f"return_mean_{n}obs", "mean_return", (n,)) for n in MEAN_RETURN_WINDOWS]
    items += [FeatureDefinition(f"volatility_{n}obs", "volatility", (n,)) for n in VOLATILITY_WINDOWS]
    items += [FeatureDefinition(f"sma_ratio_{s}_{l}", "sma_ratio", (s, l)) for s, l in SMA_PAIRS]
    items += [FeatureDefinition(f"rsi_{n}obs", "rsi", (n,)) for n in RSI_WINDOWS]
    items += [FeatureDefinition(f"roc_{n}obs", "roc", (n,)) for n in ROC_WINDOWS]
    items += [FeatureDefinition(f"drawdown_{n}obs", "drawdown", (n,)) for n in DRAWDOWN_WINDOWS]
    items += [FeatureDefinition("level_zscore_96", "level_zscore", (96,))]
    items += [FeatureDefinition("volatility_zscore_96", "volatility_zscore", (8, 96))]
    items += [FeatureDefinition("roc_acceleration_4_8", "roc_acceleration", (4, 8))]
    items += [FeatureDefinition(f"ema{n}_distance", "ema_distance", (n,)) for n in (5, 9, 21)]
    items += [
        FeatureDefinition("ema5_ema21_spread", "ema_spread", (5, 21)),
        FeatureDefinition("ema9_slope_3", "ema_slope", (9, 3)),
        FeatureDefinition("ema5_ema9_cross", "ema_cross", (5, 9)),
        FeatureDefinition("macd_line_relative", "macd_line", (12, 26)),
        FeatureDefinition("macd_hist_relative", "macd_histogram", (12, 26, 9)),
        FeatureDefinition("macd_hist_delta_3", "macd_histogram_delta", (3,)),
        FeatureDefinition("rsi_ratio_5_15", "rsi_ratio", (5, 15)),
        FeatureDefinition("rsi5_slope_3", "rsi_slope", (5, 3)),
        FeatureDefinition("rsi5_delta_1", "rsi_delta", (5, 1)),
    ]
    items += [FeatureDefinition(f"momentum_autocorr_{lag}_{window}obs", "level_autocorrelation", (lag, window))
              for lag, window in LEVEL_AUTOCORR]
    items += [FeatureDefinition(f"momentum_autocorr_lag{lag}_window{window}", "return_autocorrelation", (lag, window))
              for lag, window in RETURN_AUTOCORR]
    if ohlc_available:
        items += [FeatureDefinition(f"high_low_range_{n}obs", "high_low_range", (n,), True) for n in OHLC_WINDOWS]
        items += [FeatureDefinition(f"intraday_return_{n}obs", "intraday_return", (n,), True) for n in OHLC_WINDOWS]
        items += [FeatureDefinition(f"overnight_gap_{n}obs", "overnight_gap", (n,), True) for n in OHLC_WINDOWS]
        items += [
            FeatureDefinition("stoch_k_5", "stochastic_k", (5,), True),
            FeatureDefinition("stoch_d_5_3", "stochastic_d", (5, 3), True),
            FeatureDefinition("stoch_k_14", "stochastic_k", (14,), True),
            FeatureDefinition("stoch_d_14_3", "stochastic_d", (14, 3), True),
            FeatureDefinition("stoch_kd_spread_5", "stochastic_spread", (5, 3), True),
            FeatureDefinition("stoch_k_slope_3", "stochastic_slope", (5, 3), True),
            FeatureDefinition("donchian_breakout_up", "donchian_up", (20,), True),
            FeatureDefinition("donchian_breakout_down", "donchian_down", (20,), True),
        ]
    return tuple(items)


def candidate_registry(ohlc_available=False, lag_count=30):
    """Return existing lag candidates followed by added features.

    Lags retain their established numeric ordering and identifiers so callers
    can migrate selection code without changing old lag-only artifacts.
    """
    if isinstance(lag_count, bool) or not isinstance(lag_count, int) or lag_count < 1:
        raise ValueError("lag_count must be a positive integer")
    lags = tuple(FeatureDefinition(f"lag_{n}", "return_lag", (n,)) for n in range(1, lag_count + 1))
    return lags + feature_registry(ohlc_available=ohlc_available)


def _series(values, name):
    if isinstance(values, pd.Series):
        result = pd.to_numeric(values, errors="coerce").astype(float).copy()
        result.name = name
        return result
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence")
    return pd.Series(array, name=name, dtype=float)


def _ema(values, window, positive_only=False):
    """SMA-seeded EMA, restarting its warm-up after invalid observations."""
    source = np.asarray(values, dtype=float)
    valid = np.isfinite(source) & ((source > 0) if positive_only else True)
    result = np.full(len(source), np.nan, dtype=float)
    alpha = 2.0 / (window + 1)
    run = []
    current = np.nan
    for i, value in enumerate(source):
        if not valid[i]:
            run.clear()
            current = np.nan
            continue
        if not np.isfinite(current):
            run.append(value)
            if len(run) == window:
                current = float(np.mean(run))
                result[i] = current
        else:
            current = alpha * value + (1 - alpha) * current
            result[i] = current
    return pd.Series(result, index=values.index)


def _wilder_rsi(close, window):
    values = close.to_numpy(dtype=float)
    result = np.full(len(values), np.nan, dtype=float)
    gains, losses = [], []
    avg_gain = avg_loss = np.nan
    previous = np.nan
    for i, value in enumerate(values):
        if not np.isfinite(value) or value <= 0:
            previous = np.nan
            gains.clear()
            losses.clear()
            avg_gain = avg_loss = np.nan
            continue
        if not np.isfinite(previous):
            previous = value
            continue
        delta = value - previous
        previous = value
        gain, loss = max(delta, 0.0), max(-delta, 0.0)
        if not np.isfinite(avg_gain):
            gains.append(gain)
            losses.append(loss)
            if len(gains) < window:
                continue
            avg_gain, avg_loss = float(np.mean(gains)), float(np.mean(losses))
        else:
            avg_gain = ((window - 1) * avg_gain + gain) / window
            avg_loss = ((window - 1) * avg_loss + loss) / window
        if avg_gain == 0 and avg_loss == 0:
            result[i] = np.nan
        elif avg_loss == 0:
            result[i] = 100.0
        elif avg_gain == 0:
            result[i] = 0.0
        else:
            result[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return pd.Series(result, index=close.index)


def _rolling_corr(left, right, window):
    return left.rolling(window, min_periods=window).corr(right)


def build_features(close, *, open=None, high=None, low=None):
    """Build all close features and OHLC features when all four fields exist.

    Inputs may be one-dimensional arrays or pandas Series. Series indexes are
    preserved, and all returned columns are aligned to the original rows.
    Nonpositive/invalid closes propagate as missing feature values.
    """
    close = _series(close, "close")
    close = close.where(np.isfinite(close) & (close > 0))
    has_any_ohlc = any(value is not None for value in (open, high, low))
    if has_any_ohlc and any(value is None for value in (open, high, low)):
        raise ValueError("OHLC features require open, high, and low together")
    ohlc = None
    if has_any_ohlc:
        o, h, l = (_series(value, name) for value, name in ((open, "open"), (high, "high"), (low, "low")))
        if not (o.index.equals(close.index) and h.index.equals(close.index) and l.index.equals(close.index)):
            raise ValueError("OHLC inputs must have the same index and length as close")
        valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & (o > 0) & (h > 0) & (l > 0)
        valid &= (l <= np.minimum(o, close)) & (np.maximum(o, close) <= h)
        o, h, l = (v.where(valid) for v in (o, h, l))
        ohlc = (o, h, l)

    out = {}
    log_close = np.log(close)
    log_return = log_close.diff()
    out["log_level"] = log_close
    for n in LOG_RETURN_WINDOWS:
        out[f"log_return_{n}obs"] = log_close - log_close.shift(n)
    for n in GEOMETRIC_RETURN_WINDOWS:
        # Equivalent to product(1 + simple_return) - 1 for positive closes.
        out[f"return_geom_{n}obs_pct"] = np.expm1(log_return.rolling(n, min_periods=n).sum())
    for n in MEAN_RETURN_WINDOWS:
        out[f"return_mean_{n}obs"] = log_return.rolling(n, min_periods=n).mean()
    for n in VOLATILITY_WINDOWS:
        out[f"volatility_{n}obs"] = log_return.rolling(n, min_periods=n).std(ddof=1)
    for short, long in SMA_PAIRS:
        out[f"sma_ratio_{short}_{long}"] = (
            close.rolling(short, min_periods=short).mean()
            / close.rolling(long, min_periods=long).mean()
        )
    rsi_cache = {n: _wilder_rsi(close, n) for n in set(RSI_WINDOWS) | {5, 15}}
    for n in RSI_WINDOWS:
        out[f"rsi_{n}obs"] = rsi_cache[n]
    for n in ROC_WINDOWS:
        out[f"roc_{n}obs"] = close / close.shift(n) - 1.0
    for n in DRAWDOWN_WINDOWS:
        out[f"drawdown_{n}obs"] = close / close.rolling(n, min_periods=n).max() - 1.0
    level_mean = close.rolling(96, min_periods=96).mean()
    level_std = close.rolling(96, min_periods=96).std(ddof=1)
    out["level_zscore_96"] = ((close - level_mean) / level_std).where(level_std > 0)
    vol8 = out["volatility_8obs"]
    vol_mean = vol8.rolling(96, min_periods=96).mean()
    vol_std = vol8.rolling(96, min_periods=96).std(ddof=1)
    out["volatility_zscore_96"] = ((vol8 - vol_mean) / vol_std).where(vol_std > 0)
    out["roc_acceleration_4_8"] = out["roc_4obs"] - out["roc_8obs"]

    ema_cache = {n: _ema(close, n, positive_only=True) for n in (5, 9, 12, 21, 26)}
    for n in (5, 9, 21):
        out[f"ema{n}_distance"] = close / ema_cache[n] - 1.0
    out["ema5_ema21_spread"] = (ema_cache[5] - ema_cache[21]) / close
    out["ema9_slope_3"] = (ema_cache[9] - ema_cache[9].shift(3)) / (3 * close)
    fast, slow = ema_cache[5], ema_cache[9]
    cross = pd.Series(np.nan, index=close.index, dtype=float)
    ready = fast.notna() & slow.notna() & fast.shift(1).notna() & slow.shift(1).notna()
    cross.loc[ready] = 0.0
    cross.loc[ready & (fast > slow) & (fast.shift(1) <= slow.shift(1))] = 1.0
    cross.loc[ready & (fast < slow) & (fast.shift(1) >= slow.shift(1))] = -1.0
    out["ema5_ema9_cross"] = cross
    macd = ema_cache[12] - ema_cache[26]
    signal = _ema(macd, 9)
    out["macd_line_relative"] = macd / close
    histogram = (macd - signal) / close
    out["macd_hist_relative"] = histogram
    out["macd_hist_delta_3"] = histogram - histogram.shift(3)

    out["rsi_ratio_5_15"] = rsi_cache[5] / rsi_cache[15]
    out["rsi5_slope_3"] = (rsi_cache[5] - rsi_cache[5].shift(3)) / 3.0
    out["rsi5_delta_1"] = rsi_cache[5] - rsi_cache[5].shift(1)
    level_diff = close.diff()
    for lag, window in LEVEL_AUTOCORR:
        corr = _rolling_corr(level_diff, level_diff.shift(lag), window)
        out[f"momentum_autocorr_{lag}_{window}obs"] = corr.clip(lower=0)
    for lag, window in RETURN_AUTOCORR:
        out[f"momentum_autocorr_lag{lag}_window{window}"] = _rolling_corr(log_return, log_return.shift(lag), window)

    if ohlc is not None:
        o, h, l = ohlc
        for n in OHLC_WINDOWS:
            out[f"high_low_range_{n}obs"] = ((h - l) / close).rolling(n, min_periods=n).mean()
            out[f"intraday_return_{n}obs"] = ((close - o) / o).rolling(n, min_periods=n).mean()
            gap = o / close.shift(1) - 1.0
            out[f"overnight_gap_{n}obs"] = gap.rolling(n, min_periods=n).mean()
        stochastic = {}
        for n in (5, 14):
            lowest = l.rolling(n, min_periods=n).min()
            highest = h.rolling(n, min_periods=n).max()
            denominator = highest - lowest
            stochastic[n] = (100.0 * (close - lowest) / denominator).where(denominator > 0)
            out[f"stoch_k_{n}"] = stochastic[n]
            out[f"stoch_d_{n}_3"] = stochastic[n].rolling(3, min_periods=3).mean()
        out["stoch_kd_spread_5"] = stochastic[5] - out["stoch_d_5_3"]
        out["stoch_k_slope_3"] = (stochastic[5] - stochastic[5].shift(3)) / 3.0
        prev_high = h.shift(1).rolling(20, min_periods=20).max()
        prev_low = l.shift(1).rolling(20, min_periods=20).min()
        out["donchian_breakout_up"] = (h > prev_high).where(prev_high.notna()).astype(float)
        out["donchian_breakout_down"] = (l < prev_low).where(prev_low.notna()).astype(float)

    result = pd.DataFrame(out, index=close.index)
    # Keep only catalogued features; this assertion prevents silent registry drift.
    expected = {item.feature_id for item in feature_registry(ohlc_available=ohlc is not None)}
    if set(result.columns) != expected:
        raise AssertionError(f"Feature registry/calculation mismatch: missing={sorted(expected - set(result.columns))}, extra={sorted(set(result.columns) - expected)}")
    return result
