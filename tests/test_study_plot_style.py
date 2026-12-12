import matplotlib.dates as mdates
from matplotlib.container import BarContainer
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from etf_prices import study


def test_etf_palette_helper_is_deterministic_and_unknown_symbols_are_neutral():
    assert [study.etf_color(symbol) for symbol in study.SYMBOLS] == [study.ETF_COLORS[s] for s in study.SYMBOLS]
    assert study.etf_color("UNKNOWN") == study._UNKNOWN_ETF
    assert study.etf_color("UNKNOWN") not in study.ETF_COLORS.values()
    assert set(study.FORECAST_COLORS.values()).isdisjoint(study.ETF_COLORS.values())
    assert set(study.SIMULATION_COLORS.values()).isdisjoint(study.ETF_COLORS.values())


def test_study_plots_share_etf_palette_and_concise_date_axes():
    dates = pd.date_range("2020-01-01", periods=35, freq="B")
    prices = pd.DataFrame(
        {symbol: np.linspace(100 + index, 110 + index, len(dates))
         for index, symbol in enumerate(study.SYMBOLS)}, index=dates
    )
    returns = np.log(prices / prices.shift(1)).dropna()

    figures = study.plot_price_and_return_series(prices, returns)
    volatility, volatility_figure = study.plot_rolling_return_volatility(returns)
    figures.append(volatility_figure)
    monthly_figure = study.monthly_seasonality(returns)[2]
    weekday_figure = study.weekday_seasonality(returns)[2]
    daily_figure = study.daily_return_analysis(returns)
    rng = np.random.default_rng(42)
    distribution_returns = pd.DataFrame(rng.normal(size=(80, len(study.SYMBOLS))),
                                        columns=study.SYMBOLS, index=pd.date_range("2020-01-01", periods=80))
    distribution_figure = study.plot_return_distributions(distribution_returns)[0]
    figures.extend((monthly_figure, weekday_figure, daily_figure, distribution_figure))
    try:
        price_axis = figures[0].axes[0]
        drawdown_axis = figures[0].axes[1]
        assert price_axis.lines[0].get_color() == study.ETF_COLORS[study.SYMBOLS[0]]
        assert drawdown_axis.lines[0].get_color() == study.ETF_COLORS[study.SYMBOLS[0]]
        assert isinstance(price_axis.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
        for index, symbol in enumerate(study.SYMBOLS):
            for axis in figures[0].axes[index * 3:index * 3 + 3]:
                assert symbol in axis.get_ylabel()
                assert axis.lines[0].get_color() == study.ETF_COLORS[symbol]
        assert price_axis.get_ylabel() == "SPY\nPrice (USD/share)"
        assert drawdown_axis.get_ylabel() == "SPY\nDrawdown (%)"
        assert volatility.shape == returns.shape
        volatility_axis = volatility_figure.axes[0]
        assert len(volatility_figure.axes) == 1
        assert len(volatility_axis.lines) == len(study.SYMBOLS)
        assert [line.get_label() for line in volatility_axis.lines] == list(study.SYMBOLS)
        assert [line.get_color() for line in volatility_axis.lines] == [study.ETF_COLORS[s] for s in study.SYMBOLS]
        assert [text.get_text() for text in volatility_axis.get_legend().get_texts()] == list(study.SYMBOLS)
        assert volatility_axis.get_ylabel() == "Annualized volatility (log-return units × √252)"
        assert figures[0].axes[2].get_ylabel() == "SPY\nLog return"
        for figure in (monthly_figure, weekday_figure):
            axis = figure.axes[0]
            assert all(isinstance(container, BarContainer) for container in axis.containers)
            assert {container.get_label() for container in axis.containers} == set(study.SYMBOLS)
            for container in axis.containers:
                symbol = container.get_label()
                assert container.patches[0].get_facecolor()[:3] == tuple(
                    int(study.ETF_COLORS[symbol][i:i + 2], 16) / 255 for i in (1, 3, 5)
                )
        assert len(daily_figure.axes) == len(study.SYMBOLS)
        for axis, symbol in zip(daily_figure.axes, study.SYMBOLS):
            assert len(axis.containers) == 1 and isinstance(axis.containers[0], BarContainer)
            assert axis.containers[0].get_label() == symbol
            assert len(axis.containers[0].patches) == len(returns)
            assert axis.containers[0].patches[0].get_facecolor()[:3] == tuple(
                int(study.ETF_COLORS[symbol][i:i + 2], 16) / 255 for i in (1, 3, 5)
            )
            np.testing.assert_allclose(
                [patch.get_height() for patch in axis.containers[0].patches], returns[symbol].to_numpy()
            )
            assert isinstance(axis.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
        for axis, symbol in zip(distribution_figure.axes, study.SYMBOLS):
            expected = tuple(int(study.etf_color(symbol)[i:i + 2], 16) / 255 for i in (1, 3, 5))
            assert tuple(axis.patches[0].get_facecolor()[:3]) == expected
            assert axis.lines[0].get_color() == study.etf_color(symbol)
    finally:
        for figure in figures:
            study.plt.close(figure)


def test_annualized_21_session_volatility_requires_full_sample_window():
    dates = pd.date_range("2020-01-01", periods=25, freq="B")
    returns = pd.DataFrame({symbol: np.arange(25, dtype=float) / (1000 + index)
                            for index, symbol in enumerate(study.SYMBOLS)}, index=dates)
    volatility, figure = study.plot_rolling_return_volatility(returns, window=21)
    try:
        assert volatility.shape == returns.shape
        assert volatility.iloc[:20].isna().all().all()
        expected = returns.iloc[0:21].std(ddof=1) * np.sqrt(252)
        np.testing.assert_allclose(volatility.iloc[20].to_numpy(), expected.to_numpy())
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        assert len(axis.lines) == 5
        assert [line.get_label() for line in axis.lines] == list(study.SYMBOLS)
        assert [line.get_color() for line in axis.lines] == [study.ETF_COLORS[s] for s in study.SYMBOLS]
        assert [text.get_text() for text in axis.get_legend().get_texts()] == list(study.SYMBOLS)
        assert "Annualized" in axis.get_ylabel()
    finally:
        study.plt.close(figure)


def test_joint_return_matrix_uses_pairwise_finite_data_and_separate_density_axes():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, np.nan, np.inf],
        "TLT": [0.03, np.nan, 0.04, 0.05],
        "SHY": [-0.01, 0.01, 0.02, 0.03],
        "GLD": [0.04, 0.02, -0.02, 0.01],
        "DBO": [0.0, 0.0, 0.0, 0.0],
    })
    summary, figure = study.plot_return_joint_matrix(returns)
    try:
        axes = figure._etf_matrix_axes
        stats_axes = figure._etf_diagonal_stats_axes
        assert summary.loc["SPY", "N"] == 2
        assert summary.loc["SPY", "mean"] == pytest.approx(1.5)
        spy_stats = stats_axes["SPY"].texts[0].get_text()
        assert "N: 2" in spy_stats and "Mean: 1.5%" in spy_stats
        assert "Median: 1.5%" in spy_stats and "Sample SD: 0.707%" in spy_stats
        assert "Skewness: n/a" in spy_stats and "Excess kurtosis: n/a" in spy_stats
        dbo_stats = stats_axes["DBO"].texts[0].get_text()
        assert "N: 4" in dbo_stats and "Mean: 0%" in dbo_stats
        assert "Median: 0%" in dbo_stats and "Sample SD: 0%" in dbo_stats
        assert "Skewness: n/a" in dbo_stats and "Excess kurtosis: n/a" in dbo_stats
        assert len(axes[1, 0].collections[0].get_offsets()) == 1
        assert axes[1, 0].collections[0].get_facecolors()[0][:3] == pytest.approx(
            to_rgba(study.etf_color("TLT"))[:3])
        assert len(axes[0, 0].patches) == 100
        assert not axes[4, 4].lines  # constant DBO: retain histogram, skip KDE
        assert len(axes[4, 4].patches) == 100
        assert not axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[1, 0])
        assert all(any(label.get_visible() for label in axis.get_yticklabels())
                   for axis in (axes[i, i] for i in range(5)))
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for symbol in study.SYMBOLS:
            stats_extent = stats_axes[symbol].get_window_extent(renderer)
            density_axis = axes[study.SYMBOLS.index(symbol), study.SYMBOLS.index(symbol)]
            density_extent = density_axis.get_window_extent(renderer)
            assert stats_extent.y0 > density_extent.y1
            for other_axis in axes.flat:
                if other_axis is density_axis:
                    continue
                other_extent = other_axis.get_window_extent(renderer)
                overlaps = (stats_extent.x0 < other_extent.x1 and stats_extent.x1 > other_extent.x0
                            and stats_extent.y0 < other_extent.y1 and stats_extent.y1 > other_extent.y0)
                assert not overlaps
        assert axes[0, 0].get_ylabel() == "Density per percentage point"
        assert axes[4, 4].get_ylabel() == "Density per percentage point"
        assert axes[1, 0].get_ylabel() == "TLT (%)"
    finally:
        study.plt.close(figure)


def test_joint_heatmaps_keep_pairwise_complete_estimates_when_an_etf_is_degenerate():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, 0.03, 0.04],
        "TLT": [0.02, np.nan, 0.01, 0.03],
        "SHY": [0.0, 0.0, 0.0, 0.0],
        "GLD": [np.nan, np.nan, np.nan, np.nan],
        "DBO": [0.01, -0.02, 0.04, -0.01],
    })
    result, figures, insights = study.return_joint_analysis(returns)
    try:
        assert result["correlation"].loc["SPY", "TLT"] == pytest.approx(
            pd.Series([0.01, 0.03, 0.04]).corr(pd.Series([0.02, 0.01, 0.03])))
        assert result["observation_count"] == 0  # no row is complete across all five ETFs
        assert len(figures) == 1  # matrix is rendered separately only once
        assert len(figures[0].axes) == 3  # two heatmaps plus shared colorbar
        assert len(insights) == 2
    finally:
        for figure in figures:
            study.plt.close(figure)

    constant = pd.DataFrame({symbol: np.ones(3) for symbol in study.SYMBOLS})
    _, constant_figures, constant_insights = study.return_joint_analysis(constant)
    try:
        assert all("unavailable" in insight for insight in constant_insights)
    finally:
        for figure in constant_figures:
            study.plt.close(figure)
