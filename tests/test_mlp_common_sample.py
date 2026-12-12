from datetime import date

import numpy as np
import pandas as pd
import pytest

from etf_prices.mlp.config import SYMBOLS
from etf_prices.mlp.dataset import make_observations
from etf_prices.mlp.folds import build_folds
import etf_prices.mlp.dataset as dataset_module


def sessions(start, end):
    return [stamp.date() for stamp in pd.date_range(start, end, freq="B")]


def price_snapshot(monkeypatch, with_ohlc=True, partial_ohlc=False, end="2019-12-31", start="2014-01-01"):
    dates = sessions(start, end)
    monkeypatch.setattr(dataset_module, "expected_sessions", lambda start, end: sessions(start, end))
    rows = []
    for symbol_index, symbol in enumerate(SYMBOLS):
        for index, day in enumerate(dates):
            close = 80 + symbol_index * 10 + index * 0.02 + np.sin(index / 8)
            row = {"symbol": symbol, "date": day, "adjusted_close": close}
            if with_ohlc:
                row.update(adjusted_open=close - 0.1, adjusted_high=close + 0.5,
                           adjusted_low=close - 0.5)
                if partial_ohlc and index == 220:
                    row["adjusted_open"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def test_feature_mode_builds_shared_finite_rows_for_extended_and_lag_only(monkeypatch):
    frame = price_snapshot(monkeypatch)
    extended, exclusions = make_observations(frame, include_features=True)
    assert {"lag_1", "lag_30", "log_level", "macd_hist_delta_3"} <= set(extended.columns)
    assert extended.select_dtypes(include=["number"]).apply(np.isfinite).all().all()
    spy = extended.loc[extended.symbol == "SPY"].copy()
    folds = build_folds(spy, years=(2015, 2016, 2017), min_train=30, min_validation=10)
    assert [fold["year"] for fold in folds] == [2015, 2016, 2017]
    for fold in folds:
        assert (fold["train"].target_date < fold["validation"].origin_date.min()).all()
        assert (fold["validation"].target_date < pd.Timestamp("2018-01-01")).all()
    # The same rows/folds supply an extended and lag-only selector: lag columns
    # are already present, and dropping other columns leaves identical identities.
    lag_columns = [column for column in extended if column.startswith("lag_")]
    lag_only = spy[["symbol", "origin_date", "target_date", "target", "split", *lag_columns]]
    lag_folds = build_folds(lag_only, years=(2015, 2016, 2017), min_train=30, min_validation=10)
    for left, right in zip(folds, lag_folds):
        for key in ("train", "validation"):
            assert left[key][["symbol", "origin_date"]].reset_index(drop=True).equals(
                right[key][["symbol", "origin_date"]].reset_index(drop=True))
    assert not exclusions.empty


def test_partial_development_ohlc_gaps_retain_candidates_and_create_common_sample(monkeypatch):
    frame = price_snapshot(monkeypatch, partial_ohlc=True, start="2010-01-01")
    # TLT and SHY-like histories have isolated invalid OHLC sessions. Their
    # candidates stay active, while gap and rolling warm-up origins are dropped.
    frame.loc[(frame.symbol == "TLT") & (frame.date == sessions("2010-01-01", "2019-12-31")[220]),
              "adjusted_high"] = np.nan
    frame.loc[(frame.symbol == "SHY") & (frame.date == sessions("2010-01-01", "2019-12-31")[310]),
              "adjusted_low"] = np.nan
    observations, exclusions = make_observations(frame, include_features=True)
    active = observations.attrs["feature_ids_by_symbol"]
    assert all("stoch_k_5" in active[symbol] for symbol in SYMBOLS)
    assert not (exclusions.reason == "ohlc_candidate_family_unavailable").any()
    assert observations.select_dtypes(include=["number"]).apply(np.isfinite).all().all()
    assert {"missing_common_candidate_feature"} <= set(exclusions.reason)
    for symbol in SYMBOLS:
        rows = observations.loc[observations.symbol == symbol]
        folds = build_folds(rows, years=(2015, 2016, 2017), min_train=30, min_validation=10)
        assert [fold["year"] for fold in folds] == [2015, 2016, 2017]


def test_test_period_ohlc_gap_does_not_change_candidates_or_development_folds(monkeypatch):
    baseline = price_snapshot(monkeypatch, end="2023-12-29")
    altered = baseline.copy()
    mask = ((altered["symbol"] == "SPY")
            & (pd.to_datetime(altered["date"]) == pd.Timestamp("2022-06-01")))
    altered.loc[mask, "adjusted_open"] = np.nan

    baseline_rows, _ = make_observations(baseline, include_features=True)
    altered_rows, exclusions = make_observations(altered, include_features=True)
    assert baseline_rows.attrs["feature_ids_by_symbol"] == altered_rows.attrs["feature_ids_by_symbol"]
    baseline_dev = baseline_rows.loc[baseline_rows.symbol == "SPY"]
    altered_dev = altered_rows.loc[altered_rows.symbol == "SPY"]
    for folds_left, folds_right in zip(
        build_folds(baseline_dev, years=(2015, 2016, 2017), min_train=30, min_validation=10),
        build_folds(altered_dev, years=(2015, 2016, 2017), min_train=30, min_validation=10),
    ):
        for key in ("train", "validation"):
            assert folds_left[key][["symbol", "origin_date"]].reset_index(drop=True).equals(
                folds_right[key][["symbol", "origin_date"]].reset_index(drop=True))
    assert "missing_test_candidate_feature" in set(exclusions["reason"])


def test_fold_rejects_missing_or_nonfinite_feature_and_duplicate_origins():
    observations = pd.DataFrame({
        "symbol": ["SPY", "SPY"], "origin_date": pd.to_datetime(["2015-01-01", "2015-01-02"]),
        "target_date": pd.to_datetime(["2015-02-01", "2015-02-02"]), "target": [0.1, 0.2],
        "split": ["development", "development"], "lag_1": [0.1, np.inf],
    })
    with pytest.raises(ValueError, match="missing or non-finite"):
        build_folds(observations, years=(2015,), min_train=1, min_validation=1)
    observations.loc[1, "origin_date"] = observations.loc[0, "origin_date"]
    with pytest.raises(ValueError, match="duplicate"):
        build_folds(observations, years=(2015,), min_train=1, min_validation=1)
