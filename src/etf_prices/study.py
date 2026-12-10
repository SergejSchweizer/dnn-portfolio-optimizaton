"""Data loading, exploratory analysis and MLP study workflow for etf_study.ipynb.

The notebook presents the research narrative and calls these reusable, tested
steps. Cached results are the default; setting ``full_rerun=True`` downloads
both source panels and performs the complete five-ETF backward selection.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import uuid
import warnings

import exchange_calendars as xcals
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import statsmodels
import yfinance as yf
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller

SYMBOLS = ("SPY", "TLT", "SHY", "GLD", "DBO")
EDA_START, EDA_END = date(2018, 1, 1), date(2022, 12, 30)
HISTORY_START, HISTORY_END = date(2008, 1, 1), date(2022, 12, 30)
HORIZON, LAG_COUNT = 25, 25
VALIDATION_YEARS = (2015, 2016, 2017)
TEST_START = pd.Timestamp("2018-01-01")
TEST_END = pd.Timestamp("2022-12-30")
SELECTION_TIE_TOLERANCE = 1e-12
MODEL_SETTINGS = {"hidden_layer_sizes": (32,), "activation": "relu", "solver": "adam",
                  "max_iter": 500, "early_stopping": False, "random_state": 42, "tol": 1e-4}
ADF_REGRESSION, ADF_AUTOLAG, ADF_ALPHA = "c", "AIC", 0.05
LAG_COLUMNS = [f"lag_{lag}" for lag in range(1, LAG_COUNT + 1)]


def locate_project_root(start_dir=None):
    """Use a project ancestor when present; otherwise use the current directory."""
    start = Path(start_dir or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return start


def expected_sessions(start, end):
    """Return XNYS sessions in an inclusive date interval."""
    return [ts.date() for ts in xcals.get_calendar("XNYS").sessions_in_range(
        start.isoformat(), end.isoformat())]


def validate_price_panel(long_prices, start, end, symbols=SYMBOLS):
    """Require exactly one finite positive adjusted close for each expected session."""
    frame = long_prices[["date", "symbol", "adjusted_close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["adjusted_close"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
    if frame.isna().any().any() or not np.isfinite(frame["adjusted_close"]).all():
        raise ValueError("Price panel contains missing, nonnumeric or non-finite fields.")
    if (frame["adjusted_close"] <= 0).any():
        raise ValueError("Adjusted closes must be positive.")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Price panel contains duplicate ETF/session observations.")
    if set(frame["symbol"]) != set(symbols):
        raise ValueError(f"Expected exactly the ETF symbols {symbols}.")
    sessions = expected_sessions(start, end)
    expected = {(pd.Timestamp(day), symbol) for day in sessions for symbol in symbols}
    actual = set(zip(frame["date"], frame["symbol"]))
    if actual != expected:
        missing, extra = expected - actual, actual - expected
        raise ValueError(f"Price panel calendar mismatch: {len(missing)} missing and {len(extra)} unexpected rows.")
    return frame.sort_values(["date", "symbol"]).reset_index(drop=True)


def download_price_panel(start, end, symbols=SYMBOLS):
    """Download auto-adjusted daily closes from Yahoo Finance with an exclusive end."""
    retrieved = datetime.now(timezone.utc).isoformat()
    records = []
    for symbol in symbols:
        raw = yf.download(symbol, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                          interval="1d", auto_adjust=True, keepna=True,
                          multi_level_index=False, progress=False, threads=False)
        if raw.empty or "Close" not in raw:
            raise ValueError(f"Yahoo Finance returned no adjusted closes for {symbol}.")
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        for timestamp, value in close.items():
            stamp = pd.Timestamp(timestamp)
            if stamp.tzinfo is not None:
                stamp = stamp.tz_localize(None)
            records.append({"date": stamp.normalize(), "symbol": symbol,
                            "adjusted_close": float(value)})
    return validate_price_panel(pd.DataFrame(records), start, end, symbols), {
        "source": "Yahoo Finance via yfinance", "source_version": yf.__version__,
        "price_convention": "auto_adjust=True; adjusted close",
        "retrieved_at_utc": retrieved, "start_date": start.isoformat(),
        "end_date": end.isoformat(), "symbols": list(symbols),
    }


def wide_prices(long_prices):
    return (long_prices.pivot(index="date", columns="symbol", values="adjusted_close")
            .sort_index().reindex(columns=list(SYMBOLS)))


def load_cached_inputs(data_dir, mlp_data_dir, eda_interval=(EDA_START, EDA_END),
                       history_interval=(HISTORY_START, HISTORY_END)):
    """Load a coherent saved EDA/MLP input pair and validate each snapshot identity and hash."""
    pointer_path = mlp_data_dir / "study_latest.json"
    study_manifest = json.loads(pointer_path.read_text()) if pointer_path.is_file() else None
    if study_manifest:
        eda_csv = mlp_data_dir / study_manifest["eda_snapshot_path"]
        eda_report_path = mlp_data_dir / study_manifest["eda_report_path"]
        if not eda_csv.is_file() or not eda_report_path.is_file():
            raise FileNotFoundError("The saved study manifest points to missing EDA inputs; set FULL_RERUN=True to download both samples.")
        provenance = json.loads(eda_report_path.read_text())
        eda_bytes = eda_csv.read_bytes()
        if hashlib.sha256(eda_bytes).hexdigest() != study_manifest.get("eda_snapshot_sha256"):
            raise ValueError("Cached EDA snapshot failed the study-manifest SHA-256 integrity check.")
        if provenance.get("run_id") != study_manifest.get("eda_run_id"):
            raise ValueError("Cached EDA snapshot and study manifest run IDs do not match.")
        version_dir = mlp_data_dir / "snapshots" / study_manifest["mlp_snapshot_id"]
        mlp_snapshot_report = json.loads((version_dir / "snapshot_report.json").read_text())
        if mlp_snapshot_report.get("snapshot_id") != study_manifest.get("mlp_snapshot_id"):
            raise ValueError("Cached MLP snapshot and study manifest IDs do not match.")
    else:
        # Legacy cache assembled from the original EDA test sample and MLP history.
        eda_csv = data_dir / "test" / "etf_adjusted_close.csv"
        eda_report_path = data_dir / "test" / "etf_collection_report.json"
        if not eda_csv.is_file() or not eda_report_path.is_file():
            raise FileNotFoundError(f"Cached EDA sample is missing under {data_dir / 'test'}; set FULL_RERUN=True to download both samples.")
        provenance = json.loads(eda_report_path.read_text())
        latest_path = mlp_data_dir / "snapshot_report.json"
        if not latest_path.is_file():
            raise FileNotFoundError(f"Cached MLP history is missing under {mlp_data_dir}; set FULL_RERUN=True to download both samples.")
        latest = json.loads(latest_path.read_text())
        if latest.get("quality_status") != "complete":
            raise ValueError("Cached MLP history is not complete.")
        version_dir = mlp_data_dir / latest["versioned_directory"]
        mlp_snapshot_report = json.loads((version_dir / "snapshot_report.json").read_text())
    if provenance.get("status") != "complete" or provenance.get("sample_role") != "test":
        raise ValueError("Cached EDA sample is not a complete designated test sample.")
    eda_raw = pd.read_csv(eda_csv)
    eda_id_column = "run_id" if "run_id" in eda_raw.columns else "snapshot_id"
    if (eda_id_column not in eda_raw.columns or eda_raw[eda_id_column].isna().any()
            or set(eda_raw[eda_id_column]) != {provenance.get("run_id")}):
        raise ValueError("Cached EDA CSV run_id is missing or does not match its provenance report.")
    eda_long = validate_price_panel(eda_raw, *eda_interval)
    history_path = version_dir / "historical_snapshot.csv"
    history_bytes = history_path.read_bytes()
    if hashlib.sha256(history_bytes).hexdigest() != mlp_snapshot_report.get("snapshot_sha256"):
        raise ValueError("Cached MLP history failed the SHA-256 integrity check.")
    mlp_raw = pd.read_csv(history_path, parse_dates=["date"])
    if ("snapshot_id" not in mlp_raw or mlp_raw["snapshot_id"].isna().any()
            or set(mlp_raw["snapshot_id"]) != {mlp_snapshot_report.get("snapshot_id")}):
        raise ValueError("Cached MLP CSV snapshot_id is missing or does not match its provenance report.")
    mlp_long = validate_price_panel(mlp_raw, *history_interval)
    mlp_long["snapshot_id"] = mlp_snapshot_report["snapshot_id"]
    return wide_prices(eda_long), provenance, mlp_long, mlp_snapshot_report, version_dir, study_manifest


def load_study_inputs(full_rerun=False, start_dir=None):
    """Acquire both samples for full mode or load a validated coherent cache pair."""
    root = locate_project_root(start_dir)
    data_dir, mlp_data_dir = root / "data", root / "data" / "mlp"
    if full_rerun:
        mlp_data_dir.mkdir(parents=True, exist_ok=True)
        eda_long, eda_source = download_price_panel(EDA_START, EDA_END)
        provenance = {"run_id": str(uuid.uuid4()), "status": "complete", "sample_role": "test",
                      "requested_interval": {"start": EDA_START.isoformat(), "end_inclusive": EDA_END.isoformat()},
                      **eda_source}
        eda_long["run_id"] = provenance["run_id"]
        mlp_snapshot, mlp_source = download_price_panel(HISTORY_START, HISTORY_END)
        snapshot_id = str(uuid.uuid4())
        mlp_snapshot["snapshot_id"] = snapshot_id
        mlp_snapshot_report = {"snapshot_id": snapshot_id, "quality_status": "complete",
                               "session_count": len(expected_sessions(HISTORY_START, HISTORY_END)),
                               "row_count": len(mlp_snapshot), **mlp_source}
        version_dir = mlp_data_dir / "snapshots" / snapshot_id
        version_dir.mkdir(parents=True, exist_ok=False)
        snapshot_bytes = mlp_snapshot.to_csv(index=False, date_format="%Y-%m-%d").encode()
        (version_dir / "historical_snapshot.csv").write_bytes(snapshot_bytes)
        mlp_snapshot_report["snapshot_sha256"] = hashlib.sha256(snapshot_bytes).hexdigest()
        mlp_snapshot_report["versioned_directory"] = str(version_dir.relative_to(mlp_data_dir))
        (version_dir / "snapshot_report.json").write_text(json.dumps(mlp_snapshot_report, indent=2) + "\n")
        study_manifest = None
        study_run_id = str(uuid.uuid4())
    else:
        prices, provenance, mlp_snapshot, mlp_snapshot_report, version_dir, study_manifest = load_cached_inputs(data_dir, mlp_data_dir)
        eda_long = prices.stack().rename("adjusted_close").reset_index()
        eda_long.columns = ["date", "symbol", "adjusted_close"]
        eda_long["run_id"] = provenance["run_id"]
        study_run_id = study_manifest.get("study_run_id") if study_manifest else None
    prices = wide_prices(eda_long)
    returns = np.log(prices / prices.shift(1)).iloc[1:]
    returns.index.name = "date"
    if prices.isna().any().any() or returns.isna().any().any():
        raise ValueError("Aligned prices or returns contain gaps; no imputation is permitted.")
    mlp_wide = wide_prices(mlp_snapshot)
    return {"root": root, "data_dir": data_dir, "mlp_data_dir": mlp_data_dir,
            "prices": prices, "returns": returns, "provenance": provenance,
            "eda_long": eda_long, "mlp_snapshot": mlp_snapshot,
            "mlp_wide": mlp_wide, "mlp_snapshot_report": mlp_snapshot_report,
            "version_dir": version_dir, "study_manifest": study_manifest,
            "study_run_id": study_run_id, "full_rerun": full_rerun}


def summary_statistics(frame):
    rows = []
    for symbol in frame.columns:
        values = frame[symbol].dropna()
        rows.append({"symbol": symbol, "count": int(values.count()), "mean": values.mean(),
                     "median": values.median(), "std_sample": values.std(ddof=1),
                     "min": values.min(), "p05": values.quantile(.05),
                     "p95": values.quantile(.95), "max": values.max()})
    return pd.DataFrame(rows).set_index("symbol")


def plot_price_and_return_series(prices, returns):
    figures = []
    fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 12), sharex=True)
    for ax, symbol in zip(axes, SYMBOLS):
        ax.plot(prices.index, prices[symbol], linewidth=.8)
        ax.set_ylabel(f"{symbol} USD/share"); ax.grid(alpha=.2)
    axes[-1].set_xlabel("Trading date"); fig.suptitle("Adjusted closing prices by ETF")
    fig.tight_layout(); figures.append(fig)
    ax = returns.plot(figsize=(12, 5), linewidth=.55, alpha=.8)
    ax.set_title("Daily log returns by ETF"); ax.set_ylabel("Daily log return (dimensionless)")
    ax.set_xlabel("Trading date"); ax.grid(alpha=.2); plt.tight_layout(); figures.append(ax.figure)
    return figures


def plot_marginal_distributions(prices, returns):
    figures = []
    for frame, title, xlabel, bins, color in [
        (prices, "Adjusted-price distributions", "Adjusted close (USD/share)", 35, "#4477AA"),
        (returns, "Daily log-return distributions", "Daily log return", 40, "#228833")]:
        fig, axes = plt.subplots(1, len(SYMBOLS), figsize=(17, 3.5))
        for ax, symbol in zip(axes, SYMBOLS):
            ax.hist(frame[symbol], bins=bins, color=color, alpha=.85)
            ax.set_title(symbol); ax.set_xlabel(xlabel)
        fig.suptitle(title); fig.tight_layout(); figures.append(fig)
    return figures


def monthly_seasonality(returns):
    long = returns.rename_axis("date").stack().rename("log_return").reset_index()
    long.columns = ["date", "symbol", "log_return"]
    long["month"] = long["date"].dt.month
    table = long.groupby(["month", "symbol"], observed=True).agg(
        mean_daily_log_return=("log_return", "mean"), observation_count=("log_return", "count")).reset_index()
    means = table.pivot(index="month", columns="symbol", values="mean_daily_log_return").reindex(range(1, 13))
    counts = table.pivot(index="month", columns="symbol", values="observation_count").reindex(range(1, 13))
    fig, ax = plt.subplots(figsize=(11, 5)); means.plot(marker="o", ax=ax)
    ax.set_xticks(range(1, 13)); ax.set_xlabel("Calendar month"); ax.set_ylabel("Mean daily log return")
    ax.set_title("Descriptive monthly mean daily log return"); ax.grid(alpha=.25); fig.tight_layout()
    average = table.groupby("month").mean_daily_log_return.mean()
    insight = (f"The largest mean across ETF monthly averages occurred in month {average.idxmax()} "
               f"({average.max():.5f}); the smallest in month {average.idxmin()} ({average.min():.5f}). "
               "These are sample summaries, not evidence of recurrence.")
    return means, counts, fig, insight


def weekday_seasonality(returns):
    long = returns.rename_axis("date").stack().rename("log_return").reset_index()
    long.columns = ["date", "symbol", "log_return"]
    long["weekday"] = long["date"].dt.day_of_week
    long["weekday_name"] = long["date"].dt.day_name()
    table = long.groupby(["weekday", "weekday_name", "symbol"], observed=True).agg(
        mean_daily_log_return=("log_return", "mean"), observation_count=("log_return", "count")).reset_index()
    means = table.pivot(index="weekday", columns="symbol", values="mean_daily_log_return").reindex(range(5))
    counts = table.pivot(index="weekday", columns="symbol", values="observation_count").reindex(range(5))
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    means.index = names; counts.index = names
    fig, ax = plt.subplots(figsize=(10, 5)); means.plot(marker="o", ax=ax)
    ax.set_xlabel("Weekday"); ax.set_ylabel("Mean daily log return")
    ax.set_title("Descriptive weekday mean daily log return by ETF"); ax.grid(alpha=.25); fig.tight_layout()
    pooled = means.mean(axis=1)
    insight = (f"Across the five ETFs, mean weekday averages range from {pooled.min():.6f} on {pooled.idxmin()} "
               f"to {pooled.max():.6f} on {pooled.idxmax()}. Counts are shown above; this finite-sample "
               "difference is descriptive and does not show a stable or causal weekday effect.")
    return means, counts, fig, insight


def adf_diagnostics(return_panel, test_function=adfuller):
    """Run constant/AIC ADF tests; non-finite statistics and invalid p-values are unavailable."""
    records = []
    for symbol in return_panel.columns:
        series = return_panel[symbol].dropna().to_numpy(dtype=float)
        base = {"symbol": symbol, "observation_count": len(series), "regression": ADF_REGRESSION,
                "autolag": ADF_AUTOLAG, "significance_threshold": ADF_ALPHA}
        try:
            statistic, p_value, used_lag, effective_n, critical, *_ = test_function(
                series, regression=ADF_REGRESSION, autolag=ADF_AUTOLAG)
            statistic, p_value = float(statistic), float(p_value)
            critical = {str(k): float(v) for k, v in critical.items()}
            if not math.isfinite(statistic):
                raise ValueError("ADF returned a non-finite statistic")
            if not math.isfinite(p_value) or not 0 <= p_value <= 1:
                raise ValueError("ADF returned a non-finite or out-of-range p-value")
            if not critical or not all(math.isfinite(value) for value in critical.values()):
                raise ValueError("ADF returned missing or non-finite critical values")
            outcome = "reject_unit_root" if p_value < ADF_ALPHA else "do_not_reject"
            interpretation = ("Evidence against the unit-root null at 5%; this does not prove full stationarity."
                              if outcome == "reject_unit_root" else
                              "The unit-root null was not rejected at 5%; this is not proof of a unit root.")
            records.append({**base, "statistic": statistic, "p_value": p_value,
                "used_lag": int(used_lag), "effective_observations": int(effective_n),
                "critical_values": critical, "outcome": outcome,
                "interpretation": interpretation, "error": None})
        except Exception as exc:
            records.append({**base, "statistic": None, "p_value": None, "used_lag": None,
                "effective_observations": None, "critical_values": None, "outcome": "unavailable",
                "interpretation": "ADF unavailable; no stationarity conclusion can be drawn.",
                "error": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(records).set_index("symbol")


def joint_statistics(frame):
    if frame.empty or frame.isna().any().any():
        raise ValueError("Joint statistics require nonempty, fully aligned observations.")
    return {"correlation": frame.corr(method="pearson"),
            "spearman_correlation": frame.corr(method="spearman"),
            "covariance": frame.cov(ddof=1), "observation_count": len(frame)}


def joint_analysis(prices, returns):
    price_joint, return_joint = joint_statistics(prices), joint_statistics(returns)
    figures = []
    for frame, title, color in [(prices, "Joint distribution of adjusted price levels (USD/share)", "#4477AA"),
                                (returns, "Joint distribution of aligned daily log returns", "#228833")]:
        pd.plotting.scatter_matrix(frame, figsize=(12, 12), diagonal="hist", alpha=.18, s=5, color=color)
        fig = plt.gcf(); fig.suptitle(title, y=1.01); fig.tight_layout(); figures.append(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    heatmaps = [(price_joint["correlation"], "Prices · Pearson (linear)"),
                (price_joint["spearman_correlation"], "Prices · Spearman (rank/monotonic)"),
                (return_joint["correlation"], "Daily log returns · Pearson (linear)"),
                (return_joint["spearman_correlation"], "Daily log returns · Spearman (rank/monotonic)")]
    for ax, (matrix, title) in zip(axes.flat, heatmaps):
        image = ax.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(SYMBOLS)), labels=SYMBOLS, rotation=35, ha="right")
        ax.set_yticks(range(len(SYMBOLS)), labels=SYMBOLS); ax.set_title(title)
        for row in range(len(SYMBOLS)):
            for col in range(len(SYMBOLS)):
                ax.text(col, row, f"{matrix.iloc[row,col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.82, label="Correlation coefficient (−1 to 1)")
    fig.suptitle("Pearson and Spearman correlations: prices and daily log returns"); figures.append(fig)
    insights = []
    for label, summary in [("price levels", price_joint), ("daily log returns", return_joint)]:
        delta = (summary["correlation"] - summary["spearman_correlation"]).abs().where(
            np.triu(np.ones(summary["correlation"].shape, dtype=bool), k=1))
        pair = delta.stack().idxmax()
        pearson = summary["correlation"].loc[pair[0], pair[1]]
        spearman = summary["spearman_correlation"].loc[pair[0], pair[1]]
        insights.append(f"Pearson and Spearman differ most for {label} pair {pair[0]}–{pair[1]}: "
                        f"Pearson={pearson:.3f}, Spearman={spearman:.3f}. Pearson describes linear association; "
                        "Spearman describes monotonic rank association.")
        upper = summary["correlation"].where(np.triu(np.ones(summary["correlation"].shape, dtype=bool), k=1)).stack()
        insights.append(f"Data-driven reading: {label} correlations range {upper.min():.3f} to {upper.max():.3f}.")
    return price_joint, return_joint, figures, insights


def compare_price_snapshots(eda_prices, mlp_snapshot):
    historical = mlp_snapshot.pivot(index="date", columns="symbol", values="adjusted_close").sort_index()
    dates = eda_prices.index.intersection(historical.index)
    symbols = [symbol for symbol in SYMBOLS if symbol in historical.columns]
    left, right = eda_prices.loc[dates, symbols].astype(float), historical.loc[dates, symbols].astype(float)
    delta = (right - left).abs(); relative = delta / left.abs()
    return {"overlap_count": int(delta.size), "tolerance": 1e-8,
            "changed_count_abs_gt_tolerance": int((delta > 1e-8).to_numpy().sum()),
            "max_absolute_difference": float(delta.to_numpy().max()),
            "max_relative_difference": float(relative.to_numpy().max()),
            "first_overlap": dates.min().date().isoformat(), "last_overlap": dates.max().date().isoformat()}


def load_saved_experiment(study):
    """Load the complete report/predictions and verify run, source and archive identities."""
    mlp_data_dir = study["mlp_data_dir"]
    report_path = mlp_data_dir / "experiment_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Saved MLP report is missing at {report_path}; set FULL_RERUN=True to acquire data and train models.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError("Saved MLP run is incomplete; refusing to present partial results.")
    result_directory = mlp_data_dir / report["result_directory"]
    saved_results = json.loads((result_directory / "experiment_results.json").read_text(encoding="utf-8"))
    if saved_results.get("run_id") != report.get("run_id") or saved_results.get("status") != "complete":
        raise ValueError("Saved MLP manifest and versioned result disagree.")
    if (report.get("selection_fit_count") != 4875 or report.get("final_fit_count") != 5
            or report.get("total_mlp_fit_count") != 4880):
        raise ValueError("Saved experiment is missing required fits.")
    archive_path = result_directory / report["snapshot_archive"]["path"]
    archive_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if archive_digest != report["snapshot_archive"]["sha256"]:
        raise ValueError("Experiment's archived snapshot failed its SHA-256 check.")
    source_digest = hashlib.sha256((study["version_dir"] / "historical_snapshot.csv").read_bytes()).hexdigest()
    if source_digest != archive_digest or source_digest != study["mlp_snapshot_report"].get("snapshot_sha256"):
        raise ValueError("Loaded MLP snapshot bytes differ from the experiment archive or source report.")
    if report["snapshot_archive"]["snapshot_id"] != study["mlp_snapshot_report"]["snapshot_id"]:
        raise ValueError("Saved experiment and forecast snapshot IDs do not match.")
    manifest = study["study_manifest"]
    if manifest and report.get("eda_run_id") != study["provenance"].get("run_id"):
        raise ValueError("Loaded EDA snapshot and completed run refer to different study inputs.")
    if manifest and report.get("run_id") != manifest.get("study_run_id"):
        raise ValueError("Cached study input manifest and MLP report run IDs do not match.")
    predictions = pd.read_csv(result_directory / "predictions.csv")
    if set(predictions["symbol"]) != set(SYMBOLS) or set(predictions["split"]) != {"train", "test"}:
        raise ValueError("Saved predictions do not contain the expected symbols and splits.")
    return report, predictions, result_directory


def make_forecast_observations(snapshot_wide):
    """Build 25 daily-return lags and 25-session log-return targets without bridging gaps."""
    if snapshot_wide.isna().any().any() or list(snapshot_wide.columns) != list(SYMBOLS):
        raise ValueError("Forecast input must contain all aligned, complete ETF price series.")
    dates = list(snapshot_wide.index); rows, dropped = [], []
    for symbol in SYMBOLS:
        values = snapshot_wide[symbol].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid price for {symbol}.")
        for origin_idx, origin in enumerate(dates):
            if origin_idx < LAG_COUNT + 1:
                dropped.append({"symbol": symbol, "origin_date": origin, "reason": "insufficient_lag_history"}); continue
            target_idx = origin_idx + HORIZON
            if target_idx >= len(dates):
                dropped.append({"symbol": symbol, "origin_date": origin, "reason": "future_target_unavailable"}); continue
            target_date = dates[target_idx]
            row = {"symbol": symbol, "origin_date": origin, "target_date": target_date,
                   "target": math.log(values[target_idx] / values[origin_idx])}
            for lag in range(1, LAG_COUNT + 1):
                row[f"lag_{lag}"] = math.log(values[origin_idx-lag] / values[origin_idx-lag-1])
            if origin < TEST_START:
                if target_date < TEST_START:
                    row["split"] = "development"; rows.append(row)
                else:
                    dropped.append({"symbol": symbol, "origin_date": origin, "reason": "target_overlaps_test_boundary"})
            elif origin >= TEST_START and target_date <= TEST_END:
                row["split"] = "test"; rows.append(row)
            else:
                dropped.append({"symbol": symbol, "origin_date": origin, "reason": "origin_or_target_outside_test_period"})
    result = pd.DataFrame(rows)
    if result.duplicated(["symbol", "origin_date"]).any():
        raise ValueError("Forecast origins must be unique within ETF.")
    return result, pd.DataFrame(dropped)


def build_purged_expanding_folds(rows, years=VALIDATION_YEARS, minimum_train=100, minimum_valid=20):
    """Build expanding validation folds; train targets must end before valid origins."""
    development = rows.loc[rows.split == "development"].copy(); folds = []
    for year in years:
        valid = development.loc[pd.to_datetime(development.origin_date).dt.year == year].sort_values("origin_date")
        if valid.empty:
            raise ValueError(f"Validation year {year} has no observations.")
        first_valid_origin = pd.to_datetime(valid.origin_date).min()
        train = development.loc[pd.to_datetime(development.target_date) < first_valid_origin].sort_values("origin_date")
        if len(train) < minimum_train or len(valid) < minimum_valid:
            raise ValueError(f"Fold {year} is too small: {len(train)} train, {len(valid)} validation rows.")
        if not (pd.to_datetime(train.target_date) < first_valid_origin).all():
            raise AssertionError("Fold training targets overlap validation origins.")
        if not (pd.to_datetime(valid.target_date) < TEST_START).all():
            raise ValueError("A validation target enters the test period.")
        folds.append({"year": year, "train": train, "validation": valid,
                      "metadata": {"fold": year, "train_target_end": pd.to_datetime(train.target_date).max().date().isoformat(),
                                   "validation_origin_start": pd.to_datetime(valid.origin_date).min().date().isoformat(),
                                   "validation_target_end": pd.to_datetime(valid.target_date).max().date().isoformat(),
                                   "training_observations": len(train), "validation_observations": len(valid),
                                   "purged_training_origins": int(((pd.to_datetime(development.target_date) >= first_valid_origin) & (pd.to_datetime(development.origin_date) < first_valid_origin)).sum())}})
    return folds


def folds_by_symbol(observations):
    return {symbol: build_purged_expanding_folds(observations[observations.symbol == symbol]) for symbol in SYMBOLS}


def make_mlp():
    """Create a fresh fold-local StandardScaler + deterministic one-hidden-layer MLP."""
    return make_pipeline(StandardScaler(), MLPRegressor(**MODEL_SETTINGS))


def fit_mlp(features, target):
    model = make_mlp()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning); model.fit(features, target)
    messages = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    return model, messages


def evaluate_lag_set(folds, lags):
    fold_mse, counts, warning_messages, warning_fits = [], [], [], 0
    columns = [f"lag_{lag}" for lag in lags]
    for fold in folds:
        train, valid = fold["train"], fold["validation"]
        model, messages = fit_mlp(train[columns], train.target.to_numpy(dtype=float))
        prediction = model.predict(valid[columns])
        fold_mse.append(float(np.mean((valid.target.to_numpy(dtype=float) - prediction) ** 2)))
        counts.append(len(valid)); warning_messages.extend(messages); warning_fits += bool(messages)
    pooled = float(sum(value * count for value, count in zip(fold_mse, counts)) / sum(counts))
    return {"lags": list(lags), "fold_mse": fold_mse, "pooled_mse": pooled,
            "fold_validation_counts": counts, "warnings": sorted(set(warning_messages)),
            "warning_fit_count": int(warning_fits)}


def backward_select(folds, lag_columns=LAG_COLUMNS, tie_tolerance=SELECTION_TIE_TOLERANCE, progress=None):
    """Evaluate every set; follow the greedy path and choose among its 25 visited sizes."""
    evaluations, elimination = [], []
    full = tuple(range(1, len(lag_columns) + 1)); expected_set_count = len(full) * (len(full) + 1) // 2
    def evaluate(lags):
        result = evaluate_lag_set(folds, lags); evaluations.append(result)
        if progress and (len(evaluations) == 1 or len(evaluations) % 25 == 0):
            progress(len(evaluations), expected_set_count, len(evaluations) * len(folds))
        return result
    evaluate(full); current = list(full); visited = [list(full)]
    while len(current) > 1:
        candidates = []
        for removed_lag in current:
            candidate = tuple(lag for lag in current if lag != removed_lag)
            candidates.append({"removed_lag": removed_lag, **evaluate(candidate)})
        best = min(item["pooled_mse"] for item in candidates)
        ties = [item for item in candidates if item["pooled_mse"] <= best + tie_tolerance]
        winner = min(ties, key=lambda item: item["removed_lag"])
        elimination.append({"starting_lags": current.copy(), "candidates": candidates,
            "selected_removed_lag": winner["removed_lag"], "selected_lags": winner["lags"],
            "selected_pooled_mse": winner["pooled_mse"], "tie_count": len(ties),
            "tie_rule": "absolute 1e-12; smallest removed lag"})
        current = winner["lags"]; visited.append(current.copy())
    path_results = [next(item for item in evaluations if item["lags"] == lags) for lags in visited]
    minimum = min(item["pooled_mse"] for item in path_results)
    ties = [item for item in path_results if item["pooled_mse"] <= minimum + tie_tolerance]
    chosen = min(ties, key=lambda item: (len(item["lags"]), tuple(item["lags"])))
    if len(evaluations) != expected_set_count:
        raise AssertionError(f"Backward selection incomplete: expected {expected_set_count} sets.")
    return {"selected_lags": chosen["lags"], "selected_pooled_mse": chosen["pooled_mse"],
        "selected_fold_mse": chosen["fold_mse"], "selected_set_size": len(chosen["lags"]),
        "tie_tolerance": tie_tolerance, "final_tie_rule": "visited path only; fewest lags then lexicographic list",
        "final_candidate_lags": visited, "elimination": elimination, "evaluations": evaluations,
        "set_count": len(evaluations), "fit_count": len(evaluations) * len(folds),
        "convergence_warnings": sorted({warning for item in evaluations for warning in item["warnings"]}),
        "convergence_warning_fit_count": sum(item["warning_fit_count"] for item in evaluations),
        "configuration": {**MODEL_SETTINGS, "selection_tie_tolerance": tie_tolerance}}


def calculate_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    r2 = float(r2_score(actual, predicted)) if len(actual) >= 2 and not np.all(actual == actual[0]) else None
    return {"count": len(actual), "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))), "r2": r2,
            "r2_unavailable_reason": None if r2 is not None else "R² undefined for fewer than two or constant targets"}


def run_full_experiment(study, observations, folds_for_symbols):
    """Perform every ETF fit, save model/results and publish a coherent next cache."""
    mlp_data_dir = study["mlp_data_dir"]; symbols = SYMBOLS
    mlp_snapshot_report = study["mlp_snapshot_report"]; mlp_snapshot = study["mlp_snapshot"]
    version_dir = study["version_dir"]; provenance = study["provenance"]
    eda_long = study["eda_long"]; model_settings = MODEL_SETTINGS
    run_id = str(uuid.uuid4()); started = time.monotonic()
    output = mlp_data_dir / f"inline_experiment-{run_id}"
    (output / "models").mkdir(parents=True, exist_ok=False)
    prediction_frames, symbol_results = [], {}; selection_fit_count = 0
    for symbol in symbols:
        print(f"[{symbol}] starting complete 325-set backward selection", flush=True)
        folds = folds_for_symbols[symbol]
        selection = backward_select(folds, progress=lambda done, total, fit_count:
            print(f"[{symbol}] {done}/{total} sets, {fit_count}/{total*len(folds)} fits", flush=True))
        selection_fit_count += selection["fit_count"]
        rows = observations.loc[(observations.symbol == symbol) & (observations.split == "development")].copy()
        test = observations.loc[(observations.symbol == symbol) & (observations.split == "test")].copy()
        features = [f"lag_{lag}" for lag in selection["selected_lags"]]
        final_model, final_warnings = fit_mlp(rows[features], rows.target.to_numpy(dtype=float))
        train_prediction = final_model.predict(rows[features]); test_prediction = final_model.predict(test[features])
        train_table = rows[["symbol", "origin_date", "target_date", "target"]].copy()
        train_table["split"] = "train"; train_table["actual_target"] = train_table.target
        train_table["predicted_target"] = train_prediction; train_table["baseline_prediction"] = 0.0
        test_table = test[["symbol", "origin_date", "target_date", "target"]].copy()
        test_table["split"] = "test"; test_table["actual_target"] = test_table.target
        test_table["predicted_target"] = test_prediction; test_table["baseline_prediction"] = 0.0
        prediction_frames.extend([train_table, test_table])
        symbol_results[symbol] = {"selection": selection,
            "training": {"selected_lags": selection["selected_lags"], "training_observations": len(rows)},
            "in_sample_metrics": calculate_metrics(rows.target, train_prediction),
            "test_metrics": calculate_metrics(test.target, test_prediction),
            "zero_baseline_test_metrics": calculate_metrics(test.target, np.zeros(len(test))),
            "final_convergence_warnings": final_warnings, "test_observations": len(test)}
        joblib.dump(final_model, output / "models" / f"{symbol}.joblib")
        (output / f"{symbol}_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    if selection_fit_count != 4875:
        raise AssertionError(f"Expected 4875 selection fits; observed {selection_fit_count}.")
    report = {"run_id": run_id, "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started, "snapshot_id": mlp_snapshot_report["snapshot_id"],
        "eda_run_id": provenance["run_id"], "selection_fit_count": selection_fit_count,
        "final_fit_count": len(symbols), "total_mlp_fit_count": selection_fit_count + len(symbols),
        "symbols": symbol_results, "result_directory": output.name, "configuration": model_settings}
    source_snapshot_bytes = (version_dir / "historical_snapshot.csv").read_bytes()
    report["snapshot_archive"] = {"path": "historical_snapshot.csv",
        "snapshot_id": mlp_snapshot_report["snapshot_id"],
        "sha256": hashlib.sha256(source_snapshot_bytes).hexdigest()}
    (output / "historical_snapshot.csv").write_bytes(source_snapshot_bytes)
    (output / "experiment_results.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    (output / "experiment_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    eda_long.to_csv(output / "eda_snapshot.csv", index=False)
    (output / "eda_report.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    (mlp_data_dir / "historical_snapshot.csv").write_bytes(source_snapshot_bytes)
    (mlp_data_dir / "snapshot_report.json").write_text(json.dumps(mlp_snapshot_report, indent=2) + "\n")
    study_pointer = {"study_run_id": run_id, "eda_run_id": provenance["run_id"],
        "eda_snapshot_path": str((output / "eda_snapshot.csv").relative_to(mlp_data_dir)),
        "eda_snapshot_sha256": hashlib.sha256((output / "eda_snapshot.csv").read_bytes()).hexdigest(),
        "eda_report_path": str((output / "eda_report.json").relative_to(mlp_data_dir)),
        "mlp_snapshot_id": mlp_snapshot_report["snapshot_id"]}
    temp_pointer = mlp_data_dir / ".study_latest.inline.tmp"
    temp_pointer.write_text(json.dumps(study_pointer, indent=2) + "\n")
    os.replace(temp_pointer, mlp_data_dir / "study_latest.json")
    temp_report = mlp_data_dir / ".experiment_report.inline.tmp"
    temp_report.write_text(json.dumps(report, indent=2, default=str) + "\n")
    os.replace(temp_report, mlp_data_dir / "experiment_report.json")
    return report, predictions, output


def selection_summary(report):
    rows, path_rows = [], []
    for symbol in SYMBOLS:
        entry = report["symbols"][symbol]; selection = entry["selection"]; train = entry["in_sample_metrics"]
        rows.append({"symbol": symbol, "selected_lags": entry["training"]["selected_lags"],
            "candidate_sets": selection["set_count"], "selection_fits": selection["fit_count"],
            "selected_validation_mse": selection["selected_pooled_mse"], "train_count": train["count"],
            "train_mae": train["mae"], "train_rmse": train["rmse"], "train_r2": train["r2"],
            "final_warnings": len(entry["final_convergence_warnings"])})
        for step_number, step in enumerate(selection["elimination"], start=1):
            path_rows.append({"symbol": symbol, "step": step_number,
                "removed_lag": step["selected_removed_lag"], "remaining_lags": step["selected_lags"],
                "selected_validation_mse": step["selected_pooled_mse"], "tied_candidates": step["tie_count"]})
    summary = pd.DataFrame(rows).set_index("symbol")
    paths = pd.DataFrame(path_rows)
    if len(paths) != 120:
        raise AssertionError(f"Expected 120 selected removal steps, found {len(paths)}.")
    return summary, paths


def plot_training_metrics(summary):
    ax = summary[["train_rmse"]].plot(kind="bar", figsize=(9, 4), legend=False,
        title="Final-model in-sample RMSE (25-session log return)")
    ax.set_ylabel("RMSE (log-return units)"); ax.set_xlabel("ETF"); plt.tight_layout()
    return ax.figure


def test_summary_and_figures(report, predictions):
    rows = []
    for symbol in SYMBOLS:
        entry = report["symbols"][symbol]; mlp = entry["test_metrics"]; zero = entry["zero_baseline_test_metrics"]
        rows.append({"symbol": symbol, "test_count": mlp["count"], "MLP_MAE": mlp["mae"],
            "zero_MAE": zero["mae"], "MLP_RMSE": mlp["rmse"], "zero_RMSE": zero["rmse"],
            "MLP_R2": mlp["r2"], "zero_R2": zero["r2"]})
    summary = pd.DataFrame(rows).set_index("symbol")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    summary[["MLP_MAE", "zero_MAE"]].plot(kind="bar", ax=axes[0], title="Test MAE")
    summary[["MLP_RMSE", "zero_RMSE"]].plot(kind="bar", ax=axes[1], title="Test RMSE")
    for ax in axes: ax.set_ylabel("25-session log-return units"); ax.set_xlabel("ETF")
    fig.tight_layout()
    paths_fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 12), sharex=True)
    for ax, symbol in zip(axes, SYMBOLS):
        rows = predictions[(predictions.symbol == symbol) & (predictions.split == "test")]
        ax.plot(pd.to_datetime(rows.target_date), rows.actual_target, label="Actual", linewidth=.8)
        ax.plot(pd.to_datetime(rows.target_date), rows.predicted_target, label="MLP", linewidth=.8)
        ax.axhline(0, color="black", linewidth=.6, linestyle="--", label="Zero baseline")
        ax.set_ylabel(symbol); ax.grid(alpha=.2)
    axes[0].legend(ncol=3); axes[-1].set_xlabel("Target date")
    paths_fig.suptitle("25-session target returns: actual, MLP and zero baseline")
    paths_fig.tight_layout()
    return summary, [fig, paths_fig]


def interpret_results(test_summary, report, eda_provenance, mlp_report, price_comparison):
    lines = ["### Saved forecast results"]; improved_mae, improved_rmse, improved_both = [], [], []
    for symbol, row in test_summary.iterrows():
        mae_better = float(row["MLP_MAE"]) < float(row["zero_MAE"])
        rmse_better = float(row["MLP_RMSE"]) < float(row["zero_RMSE"])
        if mae_better: improved_mae.append(symbol)
        if rmse_better: improved_rmse.append(symbol)
        if mae_better and rmse_better: improved_both.append(symbol)
        lines.append(f"- **{symbol}:** MLP MAE {row['MLP_MAE']:.5f} vs zero {row['zero_MAE']:.5f} "
            f"({'lower' if mae_better else 'higher or equal'}); MLP RMSE {row['MLP_RMSE']:.5f} vs zero {row['zero_RMSE']:.5f} "
            f"({'lower' if rmse_better else 'higher or equal'}).")
    names = lambda values: ", ".join(values) if values else "none"
    lines.append(f"Across the ETFs, MLP MAE is lower for {names(improved_mae)}; RMSE is lower for "
                 f"{names(improved_rmse)}; both are lower for {names(improved_both)}. These are descriptive comparisons.")
    warnings_count = sum(int(item["selection"].get("convergence_warning_fit_count", 0))
                         + len(item.get("final_convergence_warnings", [])) for item in report["symbols"].values())
    lines.extend(["", "### Saved run and source provenance",
        f"Run `{report['run_id']}` completed at {report['finished_at_utc']} in {float(report['elapsed_seconds']):.1f} seconds, "
        f"with {report['selection_fit_count']} selection fits, {report['final_fit_count']} final fits and {warnings_count} convergence-warning fits.",
        f"EDA sample `{eda_provenance.get('run_id')}` retrieved at {eda_provenance.get('retrieved_at_utc')}; forecast snapshot "
        f"`{mlp_report['snapshot_id']}` retrieved at {mlp_report['retrieved_at_utc']}. Sources: {eda_provenance['source']} and {mlp_report['source']}."])
    lines.append(f"Across {price_comparison['overlap_count']} overlapping ETF/session prices "
        f"({price_comparison['first_overlap']} to {price_comparison['last_overlap']}), "
        f"{price_comparison['changed_count_abs_gt_tolerance']} differed by more than {price_comparison['tolerance']:.0e}; "
        f"maximum relative difference {price_comparison['max_relative_difference']:.6%}, maximum absolute difference "
        f"{price_comparison['max_absolute_difference']:.6g} USD/share (relative denominator: EDA close). "
        "Differences can reflect vendor revisions or adjusted-price recalculations; this comparison does not establish which retrieval is more accurate.")
    return "\n".join(lines)
