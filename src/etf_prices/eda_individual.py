"""Individual ETF statistics, seasonality and unit-root diagnostics."""
import warnings
import math

import pandas as pd
from statsmodels.tsa.stattools import adfuller

ADF_REGRESSION = "c"
ADF_AUTOLAG = "AIC"
ADF_ALPHA = 0.05


def summary_statistics(frame):
    rows = []
    for symbol in frame.columns:
        values = frame[symbol].dropna()
        rows.append({
            "symbol": symbol,
            "count": int(values.count()),
            "mean": values.mean(),
            "median": values.median(),
            "std_sample": values.std(ddof=1),
            "min": values.min(),
            "p05": values.quantile(0.05),
            "p95": values.quantile(0.95),
            "max": values.max(),
        })
    return pd.DataFrame(rows).set_index("symbol")


def monthly_seasonality(returns):
    long = returns.rename_axis("date").stack().rename("log_return").reset_index()
    long.columns = ["date", "symbol", "log_return"]
    long["month"] = long["date"].dt.month
    return long.groupby(["month", "symbol"], observed=True).agg(
        mean_daily_log_return=("log_return", "mean"), observation_count=("log_return", "count")
    ).reset_index()


def weekday_seasonality(returns):
    """Mean daily log return and observation count by pandas weekday (Monday=0)."""
    long = returns.rename_axis("date").stack().rename("log_return").reset_index()
    long.columns = ["date", "symbol", "log_return"]
    long["weekday"] = long["date"].dt.day_of_week
    long["weekday_name"] = long["date"].dt.day_name()
    return long.groupby(["weekday", "weekday_name", "symbol"], observed=True).agg(
        mean_daily_log_return=("log_return", "mean"), observation_count=("log_return", "count")
    ).reset_index()


def adf_diagnostics(returns):
    records = []
    for symbol in returns.columns:
        series = returns[symbol].dropna()
        base = {
            "symbol": symbol,
            "observation_count": int(len(series)),
            "regression": ADF_REGRESSION,
            "autolag": ADF_AUTOLAG,
            "significance_threshold": ADF_ALPHA,
            "statistic": None,
            "p_value": None,
            "used_lag": None,
            "effective_observations": None,
            "critical_values": None,
            "outcome": "unavailable",
            "interpretation": "ADF unavailable; no stationarity conclusion can be drawn.",
            "error": None,
        }
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                statistic, p_value, used_lag, nobs, critical, *_ = adfuller(
                    series.to_numpy(), regression=ADF_REGRESSION, autolag=ADF_AUTOLAG
                )
            statistic = float(statistic)
            p_value = float(p_value)
            if not math.isfinite(statistic):
                raise ValueError("ADF returned a non-finite test statistic")
            if not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0:
                raise ValueError("ADF returned a non-finite or out-of-range p-value")
            critical_values = {str(k): float(v) for k, v in critical.items()}
            if not critical_values or not all(math.isfinite(value) for value in critical_values.values()):
                raise ValueError("ADF returned non-finite or missing critical values")
            outcome = "reject_unit_root" if p_value < ADF_ALPHA else "do_not_reject"
            base.update({
                "statistic": float(statistic), "p_value": float(p_value),
                "used_lag": int(used_lag), "effective_observations": int(nobs),
                "critical_values": critical_values,
                "outcome": outcome,
                "interpretation": ("Evidence against the unit-root null at 5%; this does not prove full stationarity."
                                   if outcome == "reject_unit_root" else
                                   "The unit-root null was not rejected at 5%; this is not proof of a unit root."),
            })
        except Exception as exc:
            base["error"] = f"{type(exc).__name__}: {exc}"
        records.append(base)
    return pd.DataFrame(records).set_index("symbol")
