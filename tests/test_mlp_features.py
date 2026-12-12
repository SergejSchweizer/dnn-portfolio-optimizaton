import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.features import build_features


def test_close_feature_formulas_and_warmup_are_causal():
    close = pd.Series(100 * np.cumprod(1 + np.tile([0.01, -0.003, 0.006, -0.002, 0.004], 60)), index=pd.RangeIndex(300))
    got = build_features(close)
    t = 150
    assert got.loc[t, "log_level"] == pytest.approx(np.log(close[t]))
    assert got.loc[t, "log_return_4obs"] == pytest.approx(np.log(close[t] / close[t - 4]))
    assert got.loc[t, "return_geom_4obs_pct"] == pytest.approx(close[t] / close[t - 4] - 1)
    for window in (10, 50):
        pct_returns = 100 * (close.iloc[1:].to_numpy() / close.iloc[:-1].to_numpy() - 1)
        expected = np.prod(1 + pct_returns[t - window:t] / 100) - 1
        assert got.loc[t, f"return_geom_{window}obs_pct"] == pytest.approx(expected)
    assert np.isnan(got.loc[49, "return_geom_50obs_pct"])
    assert got.loc[50, "return_geom_50obs_pct"] == pytest.approx(close[50] / close[0] - 1)
    assert got.loc[t, "roc_4obs"] == pytest.approx(close[t] / close[t - 4] - 1)
    one_period = np.log(close.iloc[1:].to_numpy() / close.iloc[:-1].to_numpy())
    assert got.loc[t, "return_mean_5obs"] == pytest.approx(one_period[t - 5:t].mean())
    assert got.loc[t, "volatility_5obs"] == pytest.approx(np.std(one_period[t - 5:t], ddof=1))
    assert got.loc[0, "log_level"] == pytest.approx(np.log(close[0]))
    assert got.loc[0, "log_return_1obs"] != got.loc[1, "log_return_1obs"]
    # Altering future inputs cannot change values already available at t.
    changed = close.copy()
    changed.iloc[t + 1:] *= 100
    altered = build_features(changed)
    pd.testing.assert_frame_equal(got.loc[:t], altered.loc[:t])


def test_rsi_wilder_edge_cases_and_invalid_close_handling():
    increasing = pd.Series(np.arange(1.0, 30.0))
    result = build_features(increasing)
    assert result.loc[3, "rsi_3obs"] == pytest.approx(100.0)
    assert np.isnan(result.loc[2, "rsi_3obs"])
    decreasing = build_features(pd.Series(np.arange(30.0, 1.0, -1.0)))
    assert decreasing.loc[3, "rsi_3obs"] == pytest.approx(0.0)
    flat = build_features(pd.Series(np.ones(40)))
    assert np.isnan(flat["rsi_3obs"].dropna()).all()
    invalid = build_features(pd.Series([1., 2., np.nan, 4., 5., 6., 7., 8.]))
    assert np.isnan(invalid.loc[2, "log_level"])
    assert np.isnan(invalid.loc[3, "log_return_1obs"])


def test_ema_seed_macd_and_zero_variance_scores():
    close = pd.Series(np.arange(1.0, 400.0))
    got = build_features(close)
    ema5 = close.iloc[:5].mean()
    assert got.loc[4, "ema5_distance"] == pytest.approx(close[4] / ema5 - 1)
    # Histogram difference is the change over three observations, not a slope.
    assert got.loc[200, "macd_hist_delta_3"] == pytest.approx(
        got.loc[200, "macd_hist_relative"] - got.loc[197, "macd_hist_relative"]
    )
    flat = build_features(pd.Series(np.ones(180)))
    assert np.isnan(flat["level_zscore_96"].dropna()).all()
    assert np.isnan(flat["volatility_zscore_96"].dropna()).all()


def test_ohlc_features_match_formulas_and_reject_partial_or_misaligned_inputs():
    index = pd.RangeIndex(80)
    close = pd.Series(np.linspace(10, 20, len(index)), index=index)
    open_ = close * 0.99
    high = close * 1.02
    low = close * 0.97
    got = build_features(close, open=open_, high=high, low=low)
    assert len(got.columns) == 81
    assert got.loc[30, "high_low_range_1obs"] == pytest.approx((high[30] - low[30]) / close[30])
    assert got.loc[30, "intraday_return_1obs"] == pytest.approx((close[30] - open_[30]) / open_[30])
    assert got.loc[30, "overnight_gap_1obs"] == pytest.approx(open_[30] / close[29] - 1)
    lowest, highest = low.iloc[26:31].min(), high.iloc[26:31].max()
    assert got.loc[30, "stoch_k_5"] == pytest.approx(100 * (close[30] - lowest) / (highest - lowest))
    with pytest.raises(ValueError, match="together"):
        build_features(close, high=high)
    with pytest.raises(ValueError, match="same index"):
        build_features(close, open=pd.Series(open_.to_numpy(), index=index + 1), high=high, low=low)


def test_donchian_compares_with_prior_window_and_ohlc_validation_masks_bad_rows():
    close = pd.Series(np.full(30, 10.0))
    high = pd.Series(np.full(30, 11.0))
    low = pd.Series(np.full(30, 9.0))
    open_ = close.copy()
    high.iloc[25] = 12.0
    got = build_features(close, open=open_, high=high, low=low)
    assert np.isnan(got.loc[19, "donchian_breakout_up"])
    assert got.loc[25, "donchian_breakout_up"] == 1.0
    assert got.loc[26, "donchian_breakout_up"] == 0.0
    bad_high = high.copy()
    bad_high.iloc[10] = 8.0
    invalid = build_features(close, open=open_, high=bad_high, low=low)
    assert np.isnan(invalid.loc[10, "high_low_range_1obs"])
