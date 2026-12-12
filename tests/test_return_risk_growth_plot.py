import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PolyCollection

from etf_prices import study


def _price_panel():
    sessions = pd.to_datetime(study.expected_sessions(pd.Timestamp("2020-01-01").date(),
                                                      pd.Timestamp("2020-01-13").date()))
    return pd.DataFrame({
        "SPY": [100, 103, 99, 104, 101, 105, 108, 106],
        "TLT": [50, 51, 52, 50, 53, 54, 53, 55],
        "SHY": [20, 20.1, 20.2, 20.15, 20.3, 20.35, 20.4, 20.45],
        "GLD": [80, 82, 81, 83, 82, 85, 84, 87],
        "DBO": [30, 29, 31, 32, 30, 33, 34, 32],
    }, index=sessions)


def test_combined_violin_and_risk_growth_metrics_use_same_actual_calendar_interval():
    prices = _price_panel()
    metadata, figure = study.plot_return_distribution_risk_growth(prices)
    try:
        assert metadata["common_start_date"] == prices.index[0].date().isoformat()
        assert metadata["common_end_date"] == prices.index[-1].date().isoformat()
        assert metadata["elapsed_calendar_days"] == (prices.index[-1] - prices.index[0]).days
        assert metadata["daily_return_definition"].endswith("no fill")
        assert "sample standard deviation" in metadata["annualized_volatility_definition"]
        assert "elapsed_calendar_days" in metadata["cagr_definition"]
        assert "Internal missing prices are not filled" in metadata["missing_data_note"]
        summary = metadata["summary"]
        returns = prices.pct_change(fill_method=None) * 100
        expected_volatility = returns.std(ddof=1) * np.sqrt(252)
        np.testing.assert_allclose(summary["Annualized volatility (%)"], expected_volatility)
        for symbol in study.SYMBOLS:
            expected_cagr = ((prices[symbol].iloc[-1] / prices[symbol].iloc[0]) **
                             (365.25 / metadata["elapsed_calendar_days"]) - 1) * 100
            assert summary.loc[symbol, "CAGR (%)"] == pytest.approx(expected_cagr)
            assert summary.loc[symbol, "Daily return observations"] == len(prices) - 1

        assert len(figure.axes) == 2
        violin_axis, scatter_axis = figure.axes
        assert violin_axis.get_ylabel() == "Daily simple return (%)"
        assert violin_axis.get_xlabel() == "ETF"
        assert len([item for item in violin_axis.collections if isinstance(item, PolyCollection)]) == 5
        assert scatter_axis.get_xlabel() == "Annualized volatility (sample SD × √252, %)"
        assert scatter_axis.get_ylabel() == "CAGR (%)"
        assert len(scatter_axis.collections) == 5
        assert all(scatter_axis.collections[index].get_facecolors()[0, :3] == pytest.approx(
            tuple(int(study.ETF_COLORS[symbol][i:i + 2], 16) / 255 for i in (1, 3, 5)))
                   for index, symbol in enumerate(study.SYMBOLS))
        assert [text.get_text() for text in scatter_axis.texts] == list(study.SYMBOLS)
        assert figure.legends and figure.legends[0]._loc == 8  # external bottom-center legend
        assert figure._suptitle.get_text() == "Daily Returns and Risk"
    finally:
        plt.close(figure)


def test_internal_price_gaps_are_not_filled_and_reduce_valid_daily_return_count():
    prices = _price_panel()
    full_metadata, full_figure = study.plot_return_distribution_risk_growth(prices)
    plt.close(full_figure)
    prices.loc[prices.index[3], "TLT"] = np.nan
    metadata, figure = study.plot_return_distribution_risk_growth(prices)
    try:
        assert metadata["common_start_date"] == full_metadata["common_start_date"]
        assert metadata["common_end_date"] == full_metadata["common_end_date"]
        assert metadata["summary"].loc["SPY", "Daily return observations"] == len(prices) - 1
        # pct_change(fill_method=None) leaves both returns adjacent to a missing price unavailable.
        assert metadata["summary"].loc["TLT", "Daily return observations"] == len(prices) - 3
    finally:
        plt.close(figure)


def test_risk_growth_plot_requires_a_shared_multiday_price_window():
    with pytest.raises(ValueError, match="No common XNYS session"):
        study.plot_return_distribution_risk_growth(_price_panel().drop(columns="DBO"))
    with pytest.raises(ValueError, match="At least two common calendar dates"):
        study.plot_return_distribution_risk_growth(_price_panel().iloc[:1])


def test_identical_daily_returns_are_shown_as_points_with_sample_count():
    sessions = _price_panel().index
    prices = pd.DataFrame({symbol: (100 + index) * 1.01 ** np.arange(len(sessions))
                           for index, symbol in enumerate(study.SYMBOLS)}, index=sessions)
    metadata, figure = study.plot_return_distribution_risk_growth(prices)
    try:
        violin_axis = figure.axes[0]
        assert not any(isinstance(item, PolyCollection) for item in violin_axis.collections)
        assert [text.get_text() for text in violin_axis.texts] == ["N=7"] * len(study.SYMBOLS)
        assert (metadata["summary"]["Daily return observations"] == 7).all()
    finally:
        plt.close(figure)


def test_descriptive_renderer_places_risk_growth_after_normalized_price_plot(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy

    prices = _price_panel()
    paper = NotebookStudy.__new__(NotebookStudy)
    paper.inputs = {}
    paper.prices = prices
    paper.returns = np.log(prices / prices.shift(1)).iloc[1:]
    calls, rendered, captions = [], [], []

    def targets(_prices):
        calls.append("forward_targets")
        return {"target_origin_start": prices.index[0].date().isoformat(),
                "target_origin_end": prices.index[-1].date().isoformat(),
                "target_summary_by_symbol": {symbol: {"valid_target_count": 1,
                    "first_valid_origin": "2020-01-02", "last_valid_origin": "2020-01-03"}
                    for symbol in study.SYMBOLS},
                "target_simple_returns": pd.DataFrame([[0.01] * len(study.SYMBOLS)], columns=study.SYMBOLS)}, plt.figure()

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
        return {"common_start_date": prices.index[0].date().isoformat(),
                "common_end_date": prices.index[-1].date().isoformat(),
                "elapsed_calendar_days": 10,
                "summary": pd.DataFrame({"Annualized volatility (%)": np.arange(5, dtype=float),
                                         "CAGR (%)": np.zeros(5)}, index=study.SYMBOLS)}, plt.figure()

    monkeypatch.setattr(study, "plot_forward_target_returns", targets)
    monkeypatch.setattr(study, "plot_normalized_price_and_drawdowns", normalized)
    monkeypatch.setattr(study, "plot_return_distribution_risk_growth", risk_growth)
    monkeypatch.setattr(study, "plot_price_and_return_series",
                        lambda _prices, _returns: calls.append("instrument_panels") or [plt.figure()])
    def rolling(_prices):
        calls.append("rolling")
        return {"volatility_window_sessions": 25, "correlation_window_sessions": 25,
                "annualized_volatility": pd.DataFrame(columns=study.SYMBOLS, dtype=float),
                "spy_correlations": pd.DataFrame(columns=study.SYMBOLS[1:], dtype=float)}, plt.figure()

    monkeypatch.setattr(study, "plot_rolling_volatility_and_spy_correlations", rolling)
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    paper._show_figures = lambda figures, specs: (rendered.extend(figures), captions.extend(specs))
    paper.render_descriptive_statistics()
    assert calls == ["normalized", "risk_growth", "rolling", "forward_targets"]
    assert len(rendered) == 6  # two summary tables and four figures
    target_title, target_description = captions[-1]
    assert target_title == "Forward 25-Session Returns"
    assert "Cached price period" in target_description
    assert "valid origin ranges and counts are listed above" in target_description
    assert "simulation" not in target_description.lower() and "acf" not in target_description.lower()
    for item in rendered:
        if isinstance(item, plt.Figure):
            plt.close(item)
