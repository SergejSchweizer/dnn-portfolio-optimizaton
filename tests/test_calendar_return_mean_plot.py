import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from etf_prices import study


def _observed_returns():
    sessions = pd.to_datetime(study.expected_sessions(
        pd.Timestamp("2021-01-04").date(), pd.Timestamp("2021-02-28").date()))
    base = np.arange(len(sessions), dtype=float)
    frame = pd.DataFrame({symbol: (base + index * 10) / 1000
                          for index, symbol in enumerate(study.SYMBOLS)}, index=sessions)
    return frame


def test_calendar_group_means_use_actual_dates_and_empty_days_are_missing_not_zero():
    returns = _observed_returns()
    weekend = pd.Timestamp("2021-01-09")
    returns.loc[weekend] = 100.0  # must not be interpreted as a trading-session return
    missing = pd.Timestamp("2021-01-15")
    returns.loc[missing, "SPY"] = np.nan
    metadata, figure = study.plot_calendar_return_means(returns)
    try:
        expected = returns.loc[returns.index.isin(pd.to_datetime(study.expected_sessions(
            returns.index.min().date(), returns.index.max().date()))), "SPY"].dropna()
        weekday = expected.groupby(expected.index.day_of_week).mean() * 100
        assert metadata["group_means_percent"]["weekday"].loc[0, "SPY"] == pytest.approx(weekday.loc[0])
        assert metadata["group_observation_counts"]["weekday"].loc[4, "SPY"] == int(
            (expected.index.day_of_week == 4).sum())
        assert metadata["group_means_percent"]["month"].loc[2, "SPY"] == pytest.approx(
            expected.loc[expected.index.month == 2].mean() * 100)
        assert metadata["group_observation_counts"]["month"].loc[3].eq(0).all()
        assert metadata["group_means_percent"]["month"].loc[3].isna().all()
        assert metadata["group_observation_counts"]["weekday"].loc[4, "SPY"] < \
            metadata["group_observation_counts"]["weekday"].loc[4, "TLT"]
        assert len(figure.axes) == 3
        assert [axis.get_title() for axis in figure.axes] == [
            "Weekday Means", "Day-of-Month Means", "Monthly Means"]
        assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == [
            "Mon", "Tue", "Wed", "Thu", "Fri"]
        assert figure.axes[0].get_ylabel() == "Mean daily log return (%)"
        assert not figure.axes[0].get_shared_y_axes().joined(figure.axes[0], figure.axes[1])
        assert not figure.axes[0].get_shared_y_axes().joined(figure.axes[0], figure.axes[2])
        for axis in figure.axes:
            low, high = axis.get_ylim()
            assert low <= 0 <= high
        weekday, day, month = (axis.get_position() for axis in figure.axes)
        assert weekday.y0 == pytest.approx(month.y0)
        assert weekday.x1 < month.x0
        assert day.y1 < weekday.y0
        assert day.x0 == pytest.approx(weekday.x0) and day.x1 == pytest.approx(month.x1)
        assert all(len(axis.containers) == len(study.SYMBOLS) for axis in figure.axes)
        for axis in figure.axes:
            for container, symbol in zip(axis.containers, study.SYMBOLS):
                assert container.get_label() == symbol
                expected_color = tuple(int(study.etf_color(symbol)[i:i + 2], 16) / 255
                                       for i in (1, 3, 5))
                if container.patches:
                    assert tuple(container.patches[0].get_facecolor()[:3]) == pytest.approx(expected_color)
        assert all(len(container.patches) == 2 for container in figure.axes[2].containers)
        assert figure.legends and [text.get_text() for text in figure.legends[0].get_texts()] == list(study.SYMBOLS)
        assert figure.legends[0]._loc == 8
        for handle, symbol in zip(figure.legends[0].legend_handles, study.SYMBOLS):
            expected_color = tuple(int(study.etf_color(symbol)[i:i + 2], 16) / 255
                                   for i in (1, 3, 5))
            assert tuple(handle.get_facecolor()[:3]) == pytest.approx(expected_color)
        assert "descriptive" in metadata["interpretation"].lower()
    finally:
        plt.close(figure)


def test_calendar_grouping_rejects_duplicate_or_no_finite_observations():
    returns = _observed_returns()
    with pytest.raises(ValueError, match="unique dates"):
        study.plot_calendar_return_means(pd.concat([returns, returns.iloc[[0]]]))
    returns.loc[:, :] = np.nan
    with pytest.raises(ValueError, match="no finite observations"):
        study.plot_calendar_return_means(returns)


def test_notebook_renders_one_combined_calendar_figure_instead_of_two_separate_plots(monkeypatch):
    from etf_prices.notebook_sections import NotebookStudy

    returns = _observed_returns()
    calls = []
    rendered = []
    paper = NotebookStudy.__new__(NotebookStudy)
    paper.returns = returns

    def combined(_returns):
        calls.append("combined")
        groups = ["weekday", "day_of_month", "month"]
        means = {group: pd.DataFrame(0.0, index=[1], columns=study.SYMBOLS) for group in groups}
        counts = {group: pd.DataFrame(1, index=[1], columns=study.SYMBOLS) for group in groups}
        return {"observed_date_start": "2021-01-04", "observed_date_end": "2021-02-26",
                "sample_summary": pd.DataFrame(index=study.SYMBOLS),
                "group_means_percent": means,
                "group_observation_counts": counts}, plt.figure()

    monkeypatch.setattr(study, "plot_calendar_return_means", combined)
    monkeypatch.setattr(study, "weekday_seasonality",
                        lambda *_: (_ for _ in ()).throw(AssertionError("old weekday plot called")))
    monkeypatch.setattr(study, "monthly_seasonality",
                        lambda *_: (_ for _ in ()).throw(AssertionError("old monthly plot called")))
    monkeypatch.setattr("etf_prices.notebook_sections.display", rendered.append)
    paper._show_figures = lambda figures, captions: rendered.extend(figures)
    paper.render_calendar_return_means()
    assert calls == ["combined"]
    assert len(rendered) == 2 and isinstance(rendered[0], pd.DataFrame)
    assert isinstance(rendered[1], plt.Figure)
    plt.close(rendered[1])
