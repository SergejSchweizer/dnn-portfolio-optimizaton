import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd
import pytest

from etf_prices import study


def _prices():
    sessions = pd.to_datetime(study.expected_sessions(
        pd.Timestamp("2020-01-02").date(), pd.Timestamp("2020-07-01").date()))
    steps = np.arange(len(sessions), dtype=float)
    return pd.DataFrame({symbol: (50.0 + 10 * i) * np.exp(.0003 * steps + .002 * np.sin(.13 * steps + i))
                         for i, symbol in enumerate(study.SYMBOLS)}, index=sessions)


def test_forward_target_uses_25_xnys_session_simple_price_ratio_and_drops_tail(monkeypatch):
    prices = _prices()
    monkeypatch.setattr(study.np.random, "default_rng",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no simulation")))
    summary, figure = study.plot_forward_target_returns(prices)
    try:
        targets = summary["target_simple_returns"]
        symbol = "SPY"
        assert summary["target_horizon_xnys_sessions"] == 25
        assert targets.loc[prices.index[0], symbol] == pytest.approx(
            prices[symbol].iloc[25] / prices[symbol].iloc[0] - 1)
        assert targets.iloc[-25:][symbol].isna().all()
        assert summary["target_summary_by_symbol"][symbol]["valid_target_count"] == len(prices) - 25
        assert summary["target_summary_by_symbol"][symbol]["unavailable_future_origins_at_end"] == 25
        assert "decimal simple return" in summary["target_definition"]
        assert len(figure.axes) == 1
        assert "compounded simple return (%)" in figure.axes[0].get_ylabel().lower()
        bodies = [item for item in figure.axes[0].collections if isinstance(item, PolyCollection)]
        assert len(bodies) == len(study.SYMBOLS)
        for body, symbol in zip(bodies, study.SYMBOLS):
            expected = tuple(int(study.etf_color(symbol)[i:i + 2], 16) / 255 for i in (1, 3, 5))
            assert tuple(body.get_facecolor()[0, :3]) == pytest.approx(expected)
        assert figure.axes[0].get_title() == "Forward Target Returns"
        assert "simulation" not in summary
    finally:
        plt.close(figure)


def test_missing_price_invalidates_every_overlapping_target_window_without_fill():
    prices = _prices()
    missing_index = 45
    prices.iloc[missing_index, prices.columns.get_loc("TLT")] = np.nan
    summary, figure = study.plot_forward_target_returns(prices)
    try:
        targets = summary["target_simple_returns"]["TLT"]
        # A missing close invalidates origins whose inclusive [t, t+25] path contains it.
        assert targets.iloc[missing_index - 25:missing_index + 1].isna().all()
        assert pd.notna(targets.iloc[missing_index - 26])
        assert pd.notna(targets.iloc[missing_index + 1])
        assert summary["target_summary_by_symbol"]["TLT"]["missing_price_path_origins"] == 26
    finally:
        plt.close(figure)


def test_plot_rejects_a_horizon_different_from_the_forecasting_target():
    with pytest.raises(ValueError, match="fixed at the forecasting target of 25"):
        study.plot_forward_target_returns(_prices(), horizon=52)
