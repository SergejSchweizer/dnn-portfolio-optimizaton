import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from etf_prices import study


def _prices(count=190):
    sessions = pd.to_datetime(study.expected_sessions(
        pd.Timestamp("2020-01-01").date(), pd.Timestamp("2021-01-01").date()))[:count]
    t = np.arange(len(sessions) - 1, dtype=float)
    spy_return = .0012 * np.sin(.17 * t) + .0002 * np.cos(.071 * t)
    daily = {
        "SPY": spy_return,
        "TLT": .7 * spy_return + .0008 * np.cos(.11 * t),
        "SHY": .15 * spy_return + .0002 * np.sin(.23 * t),
        "GLD": -.25 * spy_return + .0007 * np.cos(.08 * t),
        "DBO": .45 * spy_return + .0009 * np.sin(.13 * t),
    }
    values = {symbol: 100.0 * np.r_[1.0, np.cumprod(1 + returns)]
              for symbol, returns in daily.items()}
    return pd.DataFrame(values, index=sessions)


def test_25_session_windows_require_full_simple_return_windows():
    prices = _prices()
    metadata, figure = study.plot_rolling_volatility_and_spy_correlations(prices)
    try:
        assert metadata["volatility_window_sessions"] == 25
        assert metadata["correlation_window_sessions"] == 25
        assert metadata["common_start_date"] == prices.index[0].date().isoformat()
        assert metadata["common_end_date"] == prices.index[-1].date().isoformat()
        daily = prices.pct_change(fill_method=None) * 100
        expected_vol = daily.iloc[1:26, 0].std(ddof=1) * np.sqrt(252)
        assert metadata["annualized_volatility"].iloc[25, 0] == pytest.approx(expected_vol)
        assert metadata["annualized_volatility"].iloc[:25].isna().all().all()
        expected_corr = daily.iloc[1:26]["SPY"].corr(daily.iloc[1:26]["TLT"])
        assert metadata["spy_correlations"].loc[prices.index[25], "TLT"] == pytest.approx(expected_corr)
        assert metadata["spy_correlations"].iloc[:25].isna().all().all()
        assert len(figure.axes) == 2
        vol_axis, corr_axis = figure.axes
        assert len(vol_axis.lines) == 5
        assert [line.get_label() for line in vol_axis.lines] == list(study.SYMBOLS)
        assert [line.get_color() for line in vol_axis.lines] == [study.ETF_COLORS[s] for s in study.SYMBOLS]
        assert len(corr_axis.lines) == 5  # four pairs and the zero reference
        assert [line.get_label() for line in corr_axis.lines[:-1]] == [
            f"SPY–{symbol}" for symbol in study.SYMBOLS if symbol != "SPY"]
        assert [line.get_color() for line in corr_axis.lines[:-1]] == [
            study.etf_color(symbol) for symbol in study.SYMBOLS if symbol != "SPY"]
        assert corr_axis.get_legend().get_title().get_text() == "Pair (color by peer ETF)"
        assert [line.get_color() for line in corr_axis.lines[:-1]] == [
            study.etf_color(symbol) for symbol in study.SYMBOLS if symbol != "SPY"]
        assert corr_axis.get_legend().get_title().get_text() == "Pair (color by peer ETF)"
        assert vol_axis.get_ylabel() == "Annualized volatility (25-session SD × √252, %)"
        assert corr_axis.get_ylabel() == "Pearson r (25-session window)"
        assert corr_axis.get_ylim() == (-1.05, 1.05)
        assert vol_axis.get_shared_x_axes().joined(vol_axis, corr_axis)
        assert corr_axis.get_xlim() == pytest.approx((mdates.date2num(prices.index[0]),
                                                      mdates.date2num(prices.index[-1])))
        assert isinstance(corr_axis.xaxis.get_major_formatter(), mdates.DateFormatter)
        np.testing.assert_allclose(corr_axis.get_xticks()[0], mdates.date2num(prices.index[0]))
        assert corr_axis.get_xticklabels()[0].get_text() == str(prices.index[0].year)
        assert vol_axis.get_legend() is not None and corr_axis.get_legend() is not None
        assert figure._suptitle.get_text() == "Rolling Risk"
        assert vol_axis.get_title() == "25-Session Volatility"
        assert corr_axis.get_title() == "25-Session SPY Correlation"
        assert metadata["daily_return_definition"].endswith("no fill")
    finally:
        plt.close(figure)


def test_internal_price_gap_invalidates_windows_without_filling():
    prices = _prices()
    prices.iloc[50, prices.columns.get_loc("TLT")] = np.nan
    metadata, figure = study.plot_rolling_volatility_and_spy_correlations(prices)
    try:
        assert metadata["simple_returns"].loc[prices.index[50:52], "TLT"].isna().all()
        assert metadata["annualized_volatility"].loc[prices.index[50:76], "TLT"].isna().all()
        assert pd.notna(metadata["annualized_volatility"].loc[prices.index[76], "TLT"])
        assert metadata["spy_correlations"].loc[prices.index[50:76], "TLT"].isna().all()
        assert pd.notna(metadata["spy_correlations"].loc[prices.index[76], "TLT"])
    finally:
        plt.close(figure)


def test_constant_return_windows_are_safe_and_correlation_is_undefined():
    dates = _prices(count=160).index
    prices = pd.DataFrame({symbol: 100.0 for symbol in study.SYMBOLS}, index=dates)
    metadata, figure = study.plot_rolling_volatility_and_spy_correlations(prices)
    try:
        assert metadata["annualized_volatility"].iloc[25:].to_numpy() == pytest.approx(0.0)
        assert metadata["spy_correlations"].isna().all().all()
        assert metadata["spy_correlations"].isna().all().all()
    finally:
        plt.close(figure)


def test_combined_rolling_figure_is_rendered_before_legacy_instrument_panels(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy

    prices = _prices()
    paper = NotebookStudy.__new__(NotebookStudy)
    paper.inputs = {}
    paper.prices = prices
    paper.returns = np.log(prices / prices.shift(1)).iloc[1:]
    calls = []

    def normalized(_prices):
        calls.append("normalized")
        figure, axes = plt.subplots(2, 1)
        for symbol in study.SYMBOLS:
            valid = prices[symbol].dropna()
            normalized_values = valid / valid.iloc[0] * 100
            axes[0].plot(normalized_values.index, normalized_values, label=symbol)
            axes[1].plot(valid.index, (valid / valid.cummax() - 1) * 100, label=symbol)
        return {"common_start_date": prices.index[0].date().isoformat()}, figure

    def risk(_prices):
        calls.append("risk")
        return {"common_start_date": prices.index[0].date().isoformat(),
                "common_end_date": prices.index[-1].date().isoformat(),
                "elapsed_calendar_days": 200,
                "summary": pd.DataFrame({"Annualized volatility (%)": np.arange(5, dtype=float),
                                         "CAGR (%)": np.zeros(5)}, index=study.SYMBOLS)}, plt.figure()

    def rolling(_prices):
        calls.append("rolling")
        return {"volatility_window_sessions": 25,
                "correlation_window_sessions": 25,
                "annualized_volatility": pd.DataFrame(columns=study.SYMBOLS, dtype=float),
                "spy_correlations": pd.DataFrame(columns=study.SYMBOLS[1:], dtype=float)}, plt.figure()

    monkeypatch.setattr(study, "plot_normalized_price_and_drawdowns", normalized)
    monkeypatch.setattr(study, "plot_return_distribution_risk_growth", risk)
    monkeypatch.setattr(study, "plot_rolling_volatility_and_spy_correlations", rolling)
    monkeypatch.setattr(study, "plot_price_and_return_series",
                        lambda _prices, _returns: calls.append("instrument panels") or [plt.figure()])
    monkeypatch.setattr(study, "plot_rolling_return_volatility",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("obsolete 21-session plot called")))
    monkeypatch.setattr(study, "plot_return_distributions",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("not part of this section")))
    monkeypatch.setattr(study, "plot_rolling_volatility_and_spy_correlations", rolling)
    paper._show_figures = lambda figures, captions: [plt.close(figure) for figure in figures]
    monkeypatch.setattr("etf_prices.notebook_sections.display", lambda *_args, **_kwargs: None)
    paper.render_descriptive_statistics()
    assert calls == ["normalized", "risk", "rolling"]
