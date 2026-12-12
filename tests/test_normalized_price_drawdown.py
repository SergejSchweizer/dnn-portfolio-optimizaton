import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.ticker import PercentFormatter

from etf_prices import study


def _prices():
    dates = pd.to_datetime(study.expected_sessions(pd.Timestamp("2020-01-01").date(),
                                                    pd.Timestamp("2020-01-13").date()))
    return pd.DataFrame({
        "SPY": [100, 110, 99, 121, 120, 122, 118, 125],
        "TLT": [50, 55, 50, 45, np.nan, 52, 48, 53],
        "SHY": [np.nan, 20, 18, 21, 22, 23, 22, 24],
        "GLD": [80, 80, 88, 84, 92, 90, 93, 94],
        "DBO": [30, 33, 30, 31, 32, 29, 34, 33],
    }, index=dates)


def test_common_normalization_and_drawdowns_use_valid_shared_start_and_running_high():
    prices = _prices()
    metadata, figure = study.plot_normalized_price_and_drawdowns(prices)
    try:
        assert metadata["common_start_date"] == prices.index[1].date().isoformat()
        assert metadata["normalized_start_value"] == 100
        assert metadata["baseline_adjusted_close"] == {
            "SPY": 110.0, "TLT": 55.0, "SHY": 20.0, "GLD": 80.0, "DBO": 33.0,
        }
        assert len(figure.axes) == 2
        price_axis, drawdown_axis = figure.axes
        assert len(price_axis.lines) == 6  # five ETF paths and the 100 baseline
        for line, symbol in zip(price_axis.lines[:5], study.SYMBOLS):
            assert line.get_label() == symbol
            assert line.get_color() == study.ETF_COLORS[symbol]
            assert line.get_xdata()[0] == prices.index[1]
            assert line.get_ydata()[0] == pytest.approx(100.0)
        assert len(drawdown_axis.lines) == 6  # five ETFs and the zero baseline
        for line, symbol in zip(drawdown_axis.lines[:5], study.SYMBOLS):
            assert line.get_label() == symbol
            assert line.get_color() == study.ETF_COLORS[symbol]
        assert drawdown_axis.lines[0].get_ydata()[1] == pytest.approx(-10.0)
        assert drawdown_axis.lines[0].get_ydata()[0] == pytest.approx(0.0)
        assert drawdown_axis.get_ylabel() == "Drawdown from running high\n(since common start, %)"
        assert isinstance(drawdown_axis.yaxis.get_major_formatter(), PercentFormatter)
        # A missing adjusted close remains a gap; it is not interpolated.
        assert np.isnan(drawdown_axis.lines[1].get_ydata()[3])
        assert price_axis.get_shared_x_axes().joined(price_axis, drawdown_axis)
        assert isinstance(drawdown_axis.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
        legend = price_axis.get_legend()
        assert legend is not None and [text.get_text() for text in legend.get_texts()] == list(study.SYMBOLS)
        assert legend._loc == 6
        assert figure._suptitle.get_text() == "Normalized Prices and Drawdowns"
    finally:
        plt.close(figure)


def test_no_common_valid_xnys_session_fails_clearly():
    prices = _prices().drop(columns="DBO")
    with pytest.raises(ValueError, match="No common XNYS session"):
        study.plot_normalized_price_and_drawdowns(prices)


def test_render_descriptive_section_uses_shared_comparison_and_keeps_return_analyses(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy

    calls = []
    rendered = []
    prices = _prices().dropna(how="all")
    returns = np.log(prices / prices.shift(1)).iloc[1:]
    paper = NotebookStudy.__new__(NotebookStudy)
    paper.inputs = {}
    paper.prices = prices
    paper.returns = returns

    monkeypatch.setattr(study, "plot_forward_target_returns",
                        lambda _prices: (calls.append("forward_targets") or
                            {"target_origin_start": prices.index[0].date().isoformat(),
                             "target_origin_end": prices.index[-1].date().isoformat(),
                             "target_summary_by_symbol": {symbol: {"valid_target_count": 1,
                                 "first_valid_origin": "2020-01-02", "last_valid_origin": "2020-01-03"}
                                 for symbol in study.SYMBOLS},
                             "target_simple_returns": pd.DataFrame([[0.01] * len(study.SYMBOLS)],
                                                                   columns=study.SYMBOLS)}, plt.figure()))

    def normalized(_prices):
        calls.append("normalized")
        figure, axes = plt.subplots(2, 1)
        for symbol in study.SYMBOLS:
            valid = prices[symbol].dropna()
            normalized_values = valid / valid.iloc[0] * 100
            axes[0].plot(normalized_values.index, normalized_values, label=symbol)
            axes[1].plot(valid.index, (valid / valid.cummax() - 1) * 100, label=symbol)
        return {"common_start_date": prices.index[0].date().isoformat()}, figure

    def risk_growth(_prices):
        calls.append("risk_growth")
        return {"common_start_date": prices.index[1].date().isoformat(),
                "common_end_date": prices.index[-1].date().isoformat(),
                "elapsed_calendar_days": 10,
                "summary": pd.DataFrame({"Annualized volatility (%)": np.arange(5, dtype=float),
                                         "CAGR (%)": np.zeros(5)}, index=study.SYMBOLS)}, plt.figure()

    monkeypatch.setattr(study, "plot_normalized_price_and_drawdowns", normalized)
    monkeypatch.setattr(study, "plot_return_distribution_risk_growth", risk_growth)
    monkeypatch.setattr(study, "plot_price_and_return_series",
                        lambda _prices, _returns: calls.append("existing instrument panels") or [plt.figure()])
    monkeypatch.setattr(study, "plot_rolling_volatility_and_spy_correlations",
                        lambda _prices: (calls.append("rolling_volatility_correlation") or
                                         {"volatility_window_sessions": 25,
                                          "correlation_window_sessions": 25,
                                          "annualized_volatility": pd.DataFrame(columns=study.SYMBOLS, dtype=float),
                                          "spy_correlations": pd.DataFrame(columns=study.SYMBOLS[1:], dtype=float)}, plt.figure()))
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    paper._show_figures = lambda figures, captions: rendered.extend(figures)
    paper.render_descriptive_statistics()
    assert calls == ["normalized", "risk_growth", "rolling_volatility_correlation", "forward_targets"]
    assert len(rendered) == 6  # two summary tables and four figures
    for item in rendered[1:]:
        if isinstance(item, plt.Figure):
            plt.close(item)
