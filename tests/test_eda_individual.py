import numpy as np
import pandas as pd
import pytest

from etf_prices.config import FUNDS
from etf_prices.eda_data import calculate_log_returns, load_sample, resolve_project_root
from etf_prices.eda_individual import adf_diagnostics, monthly_seasonality, summary_statistics, weekday_seasonality


def prices(values):
    return pd.DataFrame(values, index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]), columns=list(FUNDS))


def test_known_log_returns_and_first_session_excluded():
    frame = prices({symbol: [10., 20., 10.] for symbol in FUNDS})
    returns = calculate_log_returns(frame)
    assert len(returns) == 2
    assert returns.index[0] == pd.Timestamp("2020-01-03")
    assert np.allclose(returns["SPY"], [np.log(2), np.log(.5)])


def test_log_returns_reject_invalid_or_gapped_prices():
    frame = prices({symbol: [10., 20., 10.] for symbol in FUNDS})
    frame.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite and positive"):
        calculate_log_returns(frame)


def test_loader_rejects_noncomplete_sample(monkeypatch, tmp_path):
    from etf_prices import eda_data
    monkeypatch.setattr(eda_data, "read_complete_sample", lambda _: ([], {"status": "incomplete"}))
    with pytest.raises((ValueError, KeyError)):
        load_sample(tmp_path)


def test_root_resolution_works_from_notebook_directory(tmp_path):
    root = tmp_path / "project"
    (root / "data/test").mkdir(parents=True)
    (root / "pyproject.toml").touch()
    (root / "notebooks").mkdir()
    assert resolve_project_root(root / "notebooks") == root


def test_statistics_and_monthly_counts():
    frame = prices({symbol: [1., 2., 3.] for symbol in FUNDS})
    stats = summary_statistics(frame)
    assert set(stats.index) == set(FUNDS)
    assert stats.loc["SPY", "count"] == 3
    assert stats.loc["SPY", "std_sample"] == pytest.approx(1.0)
    returns = calculate_log_returns(frame)
    monthly = monthly_seasonality(returns)
    assert set(monthly["month"]) == {1}
    assert set(monthly["observation_count"]) == {2}


def test_adf_unavailable_is_reported_without_stationarity_claim(monkeypatch):
    from etf_prices import eda_individual
    def unavailable(*args, **kwargs):
        raise ValueError("sample too short")
    monkeypatch.setattr(eda_individual, "adfuller", unavailable)
    result = adf_diagnostics(prices({symbol: [1., 2., 3.] for symbol in FUNDS}).diff().dropna())
    assert set(result["outcome"]) == {"unavailable"}
    assert result.loc["SPY", "error"].startswith("ValueError")
    assert "no stationarity conclusion" in result.loc["SPY", "interpretation"].lower()


@pytest.mark.parametrize(
    "statistic,p_value,error_fragment",
    [(float("nan"), 0.2, "non-finite test statistic"),
     (-3.0, float("nan"), "p-value"),
     (-3.0, 1.1, "p-value")],
)
def test_adf_nonfinite_or_invalid_results_are_unavailable(monkeypatch, statistic, p_value, error_fragment):
    from etf_prices import eda_individual
    monkeypatch.setattr(eda_individual, "adfuller", lambda *a, **k: (statistic, p_value, 1, 5, {"1%": -3.4, "5%": -2.8, "10%": -2.5}, None))
    frame = pd.DataFrame({symbol: np.linspace(-.01, .01, 8) for symbol in FUNDS})
    result = adf_diagnostics(frame)
    assert set(result["outcome"]) == {"unavailable"}
    assert result.loc["SPY", "error"] is not None
    assert error_fragment in result.loc["SPY", "error"]
    assert result.loc["SPY", "p_value"] is None


def test_weekday_seasonality_reports_per_fund_means_and_counts():
    frame = prices({symbol: [10., 12., 9.] for symbol in FUNDS})
    returns = calculate_log_returns(frame)
    weekdays = weekday_seasonality(returns)
    assert set(weekdays["weekday_name"]) == {"Friday", "Monday"}
    assert set(weekdays["symbol"]) == set(FUNDS)
    assert set(weekdays["observation_count"]) == {1}
    friday = weekdays[weekdays["weekday_name"] == "Friday"]
    assert np.allclose(friday["mean_daily_log_return"], np.log(1.2))
