"""Data loading, exploratory analysis and SFFS/MLP workflow for etf_study.ipynb.

The notebook presents the research narrative and calls these reusable, tested
steps. Cached results are the default; setting ``full_rerun=True`` downloads
both source panels and performs the complete five-ETF SFFS selection.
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

import exchange_calendars as xcals
import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from cycler import cycler
import numpy as np
import pandas as pd
import sklearn
import statsmodels
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller
from .mlp.config import MLPConfig, RETURN_DEFINITION
from .mlp.selection import select_lags
from .mlp.warning_capture import capture_convergence_warnings

SYMBOLS = ("SPY", "TLT", "SHY", "GLD", "DBO")
EDA_START, EDA_END = date(2018, 1, 1), date(2022, 12, 30)
HISTORY_START, HISTORY_END = date(2008, 1, 1), date(2022, 12, 30)
HORIZON, LAG_COUNT = 25, 30
VALIDATION_YEARS = (2015, 2016, 2017)
TEST_START = pd.Timestamp("2018-01-01")
TEST_END = pd.Timestamp("2022-12-30")
SELECTION_TIE_TOLERANCE = 1e-12
MODEL_SETTINGS = {"hidden_layer_sizes": (32,), "activation": "relu", "solver": "adam",
                  "max_iter": 500, "early_stopping": False, "random_state": 42, "tol": 1e-4}
ADF_REGRESSION, ADF_AUTOLAG, ADF_ALPHA = "c", "AIC", 0.05
LAG_COLUMNS = [f"lag_{lag}" for lag in range(1, LAG_COUNT + 1)]
SELECTION_METHOD = "Sequential Forward Floating Selection (SFFS)"

# One stable, color-blind friendly palette is used for every ETF plot.
ETF_COLORS = dict(zip(SYMBOLS, ("#3B6FB6", "#D28E2B", "#4C956C", "#9B6AA8", "#C45A67")))
_NEUTRAL = "#536273"
_UNKNOWN_ETF = "#7A8691"
SIMULATION_COLORS = {"overlapping_log_sums": "#34495E",
                     "iid_daily_log_returns": "#7A8691",
                     "additive_overlap_theory": "#111111"}
FORECAST_COLORS = {"actual": "#1F2937", "extended": "#006D77",
                   "lag_only": "#8C564B", "baseline": "#A7B0BA"}
EDA_COLORS = {"price_observations": "#667085", "return_observations": "#98A2B3"}


def etf_color(symbol):
    """Return the one shared plotting color assigned to an ETF symbol."""
    return ETF_COLORS.get(symbol, _UNKNOWN_ETF)


def _style_figure(fig, *, date_axes=True):
    """Apply the shared typography, palette, grid and date-axis treatment."""
    fig.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("#FFFFFF")
        ax.set_prop_cycle(cycler(color=list(ETF_COLORS.values())))
        ax.grid(True, color="#DCE3EA", linewidth=.65, alpha=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=_NEUTRAL, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#C9D2DC")
        ax.xaxis.label.set_color(_NEUTRAL)
        ax.yaxis.label.set_color(_NEUTRAL)
        ax.title.set_color("#243447")
        if date_axes and len(ax.lines):
            xdata = ax.lines[0].get_xdata()
            if len(xdata) and isinstance(xdata[0], (pd.Timestamp, np.datetime64)):
                locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        legend = ax.get_legend()
        if legend:
            legend.get_frame().set_facecolor("white")
            legend.get_frame().set_edgecolor("#DCE3EA")
            legend.get_frame().set_alpha(.95)
    if fig._suptitle:
        fig._suptitle.set_color("#1D2D3D")
        fig._suptitle.set_fontweight("bold")


def _atomic_json_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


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


def plot_data_availability(snapshot, snapshot_report=None, *, symbols=SYMBOLS):
    """Show actual close records, XNYS-session gaps and pre-first-record time.

    No listing dates are inferred. Missingness is evaluated only on XNYS
    sessions; weekends and exchange holidays are not treated as data gaps.
    Returns the figure and a compact count table for review/testing.
    """
    required = {"date", "symbol", "adjusted_close"}
    if not required.issubset(snapshot.columns):
        raise ValueError(f"Snapshot must contain {sorted(required)}")
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be a non-empty sequence without duplicates")
    frame = snapshot.loc[:, ["date", "symbol", "adjusted_close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    frame["adjusted_close"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Availability snapshot contains duplicate instrument/date records")
    report = snapshot_report or {}
    start = pd.Timestamp(report.get("start_date", frame["date"].min() if not frame.empty else pd.NaT))
    end = pd.Timestamp(report.get("end_date", frame["date"].max() if not frame.empty else pd.NaT))
    if pd.isna(start) or pd.isna(end):
        raise ValueError("Snapshot interval is unavailable: report dates or at least one dated row are required")
    start, end = start.normalize(), end.normalize()
    if start > end:
        raise ValueError("Snapshot start date must not follow its end date")
    sessions = pd.DatetimeIndex(pd.to_datetime(expected_sessions(start.date(), end.date())))
    session_set = set(sessions)
    valid = frame.loc[frame["symbol"].isin(symbols) & frame["adjusted_close"].gt(0)
                      & np.isfinite(frame["adjusted_close"])
                      & frame["date"].isin(session_set)]

    summary = []
    fig, axis = plt.subplots(figsize=(15, max(4.0, .8 * len(symbols) + 1.8)))
    axis.set_xlim(start, end + pd.Timedelta(days=1))
    axis.set_ylim(-.7, len(symbols) - .3)
    for row, symbol in enumerate(symbols):
        y = len(symbols) - row - 1
        present = pd.DatetimeIndex(valid.loc[valid["symbol"] == symbol, "date"].sort_values().unique())
        if len(present):
            first, last = present[0], present[-1]
            pre = sessions[sessions < first]
            missing = sessions[(sessions >= first) & (sessions <= end) & ~sessions.isin(present)]
            if len(pre):
                axis.broken_barh([(mdates.date2num(start),
                                   max(.15, mdates.date2num(first) - mdates.date2num(start)))],
                                 (y - .22, .44), facecolors="#E3E8EE", edgecolors="#C4CDD6",
                                 hatch="///", linewidth=.4, zorder=1)
            axis.hlines(y, first, last, color=etf_color(symbol),
                        linewidth=8, alpha=.92, zorder=2)
            axis.scatter([first, last], [y, y], marker="|", s=45,
                         color=etf_color(symbol), zorder=3)
            if len(missing):
                axis.scatter(missing, np.full(len(missing), y), marker="|", s=42,
                             color="#C74343", linewidths=1.5, zorder=4)
            summary.append({"Instrument": symbol, "Expected XNYS sessions": len(sessions),
                            "Valid close records": len(present),
                            "Missing expected sessions": len(missing),
                            "Sessions before first observation": len(pre),
                            "First observed date": first.date().isoformat(),
                            "Last observed date": last.date().isoformat(),
                            "Availability": "observations recorded"})
        else:
            axis.broken_barh([(mdates.date2num(start),
                               max(.15, mdates.date2num(end + pd.Timedelta(days=1)) - mdates.date2num(start)))],
                             (y - .22, .44), facecolors="#F1F3F5", edgecolors="#9AA5B1",
                             hatch="xx", linewidth=.5, zorder=1)
            axis.text(start + (end - start) / 2, y, "No valid close records in this snapshot",
                      ha="center", va="center", color="#59636E", fontsize=8, zorder=2)
            summary.append({"Instrument": symbol, "Expected XNYS sessions": len(sessions),
                            "Valid close records": 0,
                            "Missing expected sessions": len(sessions),
                            "Sessions before first observation": pd.NA,
                            "First observed date": pd.NA, "Last observed date": pd.NA,
                            "Availability": "no valid observations"})

    axis.set_yticks(range(len(symbols)), list(reversed(symbols)))
    axis.set_ylabel("ETF")
    axis.set_xlabel("Calendar date (gaps counted on XNYS trading sessions)")
    axis.xaxis.set_major_locator(mdates.YearLocator(base=2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=etf_color(symbol), linewidth=7, label=symbol)
               for symbol in symbols]
    handles.extend([
        Line2D([], [], color="#C74343", marker="|", linestyle="none", markersize=11,
               label="Expected XNYS session with no valid close"),
        Patch(facecolor="#E3E8EE", edgecolor="#C4CDD6", hatch="///",
              label="Before first observation (listing history unknown)"),
        Patch(facecolor="#F1F3F5", edgecolor="#9AA5B1", hatch="xx",
              label="No valid observations in snapshot"),
    ])
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.70, .5),
               frameon=True, title="ETF color / record status", fontsize=8, handlelength=2.2)
    fig.suptitle("ETF Data Coverage", y=.98, fontweight="bold")
    fig.subplots_adjust(left=.1, right=.68, top=.88, bottom=.12)
    _style_figure(fig)
    return pd.DataFrame(summary).set_index("Instrument"), fig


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
    in_progress_path = mlp_data_dir / "sffs_in_progress.json"
    if in_progress_path.is_file():
        return _load_in_progress_inputs(root, in_progress_path)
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


def _load_in_progress_inputs(root, manifest_path):
    """Resume only from the exact immutable input pair recorded by the run pointer."""
    data_dir, mlp_data_dir = root / "data", root / "data" / "mlp"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "in_progress" or manifest.get("selection_method") != SELECTION_METHOD:
        raise ValueError(f"Invalid or unsupported SFFS resume pointer at {manifest_path}.")
    relative = Path(manifest.get("result_directory", ""))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("SFFS resume pointer contains an unsafe result directory.")
    output = (mlp_data_dir / relative).resolve()
    if mlp_data_dir.resolve() not in output.parents or not output.is_dir():
        raise FileNotFoundError("SFFS resume result directory is missing or outside data/mlp.")
    eda_path, eda_report_path = output / "eda_snapshot.csv", output / "eda_report.json"
    history_path, snapshot_report_path = output / "historical_snapshot.csv", output / "snapshot_report.json"
    for path in (eda_path, eda_report_path, history_path, snapshot_report_path):
        if not path.is_file():
            raise FileNotFoundError(f"SFFS resume source artifact is missing: {path}")
    if hashlib.sha256(eda_path.read_bytes()).hexdigest() != manifest.get("eda_snapshot_sha256"):
        raise ValueError("SFFS resume EDA snapshot failed its SHA-256 integrity check.")
    if hashlib.sha256(history_path.read_bytes()).hexdigest() != manifest.get("mlp_snapshot_sha256"):
        raise ValueError("SFFS resume MLP snapshot failed its SHA-256 integrity check.")
    provenance = json.loads(eda_report_path.read_text(encoding="utf-8"))
    snapshot_report = json.loads(snapshot_report_path.read_text(encoding="utf-8"))
    if (provenance.get("run_id") != manifest.get("eda_run_id")
            or snapshot_report.get("snapshot_id") != manifest.get("snapshot_id")
            or snapshot_report.get("snapshot_sha256") != manifest.get("mlp_snapshot_sha256")):
        raise ValueError("SFFS resume source IDs do not match the in-progress pointer.")
    eda_long = validate_price_panel(pd.read_csv(eda_path), EDA_START, EDA_END)
    eda_long["run_id"] = provenance["run_id"]
    history_raw = pd.read_csv(history_path, parse_dates=["date"])
    if ("snapshot_id" not in history_raw or history_raw["snapshot_id"].isna().any()
            or set(history_raw["snapshot_id"]) != {manifest["snapshot_id"]}):
        raise ValueError("SFFS resume historical CSV has missing or mismatched snapshot IDs.")
    history = validate_price_panel(history_raw, HISTORY_START, HISTORY_END)
    history["snapshot_id"] = manifest["snapshot_id"]
    prices = wide_prices(eda_long)
    returns = np.log(prices / prices.shift(1)).iloc[1:]
    mlp_wide = wide_prices(history)
    if prices.isna().any().any() or returns.isna().any().any() or mlp_wide.isna().any().any():
        raise ValueError("SFFS resume source panels contain gaps; refusing to continue.")
    return {"root": root, "data_dir": data_dir, "mlp_data_dir": mlp_data_dir,
            "prices": prices, "returns": returns, "provenance": provenance,
            "eda_long": eda_long, "mlp_snapshot": history, "mlp_wide": mlp_wide,
            "mlp_snapshot_report": snapshot_report, "version_dir": output,
            "study_manifest": None, "study_run_id": manifest["run_id"],
            "full_rerun": True, "resume_output_directory": output,
            "resume_run_id": manifest["run_id"],
            "resume_eda_snapshot_sha256": manifest["eda_snapshot_sha256"]}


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
    fig, axes = plt.subplots(len(SYMBOLS) * 3, 1, figsize=(12, 27), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1] * len(SYMBOLS)})
    for index, symbol in enumerate(SYMBOLS):
        price_axis, drawdown_axis, return_axis = axes[3 * index:3 * index + 3]
        series = pd.to_numeric(prices[symbol], errors="coerce")
        price_axis.plot(prices.index, series, linewidth=1.25, color=etf_color(symbol), label=symbol)
        price_axis.set_ylabel(f"{symbol}\nPrice (USD/share)")
        running_peak = series.cummax()
        drawdown = series.div(running_peak).sub(1.0)
        drawdown_axis.plot(prices.index, drawdown, linewidth=1.15, color=etf_color(symbol), label=symbol)
        drawdown_axis.axhline(0, color=_NEUTRAL, linewidth=.8)
        drawdown_axis.set_ylabel(f"{symbol}\nDrawdown (%)")
        drawdown_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        return_axis.plot(returns.index, returns[symbol], linewidth=.75,
                         color=etf_color(symbol), label=symbol)
        return_axis.axhline(0, color=_NEUTRAL, linewidth=.8)
        return_axis.set_ylabel(f"{symbol}\nLog return")
    axes[-1].set_xlabel("Trading date")
    fig.suptitle("Prices, Drawdowns, Returns")
    _style_figure(fig); fig.tight_layout(rect=(0, 0, 1, .975)); figures.append(fig)
    return figures


def plot_normalized_price_and_drawdowns(prices, *, symbols=SYMBOLS):
    """Plot normalized ETF prices above one shared panel of ETF drawdowns.

    Prices are rebased to 100 on the first XNYS session with a finite,
    positive adjusted close for every requested instrument. Missing values
    remain gaps. Drawdowns use each instrument's running high over the input
    history from the common plotting start. Drawdowns therefore begin at zero
    on the shared baseline date and compare subsequent highs within the plotted
    common-period window.
    """
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be a non-empty sequence without duplicates")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must have a DatetimeIndex")
    if prices.index.has_duplicates:
        raise ValueError("prices must not contain duplicate dates")
    frame = prices.reindex(columns=list(symbols)).copy()
    frame.index = pd.to_datetime(frame.index, errors="coerce", utc=True).tz_localize(None).normalize()
    if frame.empty or frame.index.isna().any():
        raise ValueError("prices contain invalid dates")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("prices contain duplicate trading dates after normalization")
    for symbol in symbols:
        frame[symbol] = pd.to_numeric(frame[symbol], errors="coerce")
        frame.loc[~np.isfinite(frame[symbol]) | (frame[symbol] <= 0), symbol] = np.nan
    sessions = pd.DatetimeIndex(pd.to_datetime(expected_sessions(frame.index.min().date(),
                                                                 frame.index.max().date())))
    frame = frame.reindex(sessions)
    common = frame.notna().all(axis=1)
    if not common.any():
        raise ValueError("No common XNYS session has a valid positive close for every ETF")
    common_start = common[common].index[0]
    baseline = frame.loc[common_start]
    normalized = frame.div(baseline, axis="columns") * 100.0
    plot_dates = frame.index[frame.index >= common_start]
    plot_frame = frame.loc[plot_dates]
    drawdown = plot_frame.div(plot_frame.cummax()).sub(1.0) * 100.0

    fig = plt.figure(figsize=(14, 7.5))
    grid = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.15], hspace=.12)
    price_axis = fig.add_subplot(grid[0])
    drawdown_axis = fig.add_subplot(grid[1], sharex=price_axis)
    for symbol in symbols:
        price_axis.plot(plot_dates, normalized.loc[plot_dates, symbol],
                        color=etf_color(symbol), linewidth=1.5,
                        label=symbol)
        drawdown_axis.plot(plot_dates, drawdown[symbol],
                           color=etf_color(symbol), linewidth=1.15,
                           label=symbol)
    price_axis.set_ylabel("Adjusted close\n(common start = 100)")
    price_axis.axhline(100, color=_NEUTRAL, linewidth=.7, linestyle="--", alpha=.6)
    price_axis.legend(title="ETF", loc="center left", bbox_to_anchor=(1.01, .5),
                      frameon=True)
    drawdown_axis.set_ylabel("Drawdown from running high\n(since common start, %)")
    drawdown_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    drawdown_axis.axhline(0, color=_NEUTRAL, linewidth=.7, alpha=.7)
    drawdown_axis.set_xlim(common_start, plot_dates[-1])
    drawdown_axis.set_xlabel("XNYS trading date")
    price_axis.tick_params(axis="x", labelbottom=False)
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    drawdown_axis.xaxis.set_major_locator(locator)
    drawdown_axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.suptitle("Normalized Prices and Drawdowns", y=.99, fontweight="bold")
    fig.subplots_adjust(left=.1, right=.83, top=.92, bottom=.08)
    _style_figure(fig)
    metadata = {
        "common_start_date": common_start.date().isoformat(),
        "baseline_adjusted_close": {symbol: float(baseline[symbol]) for symbol in symbols},
        "normalized_start_value": 100.0,
        "common_start_observation_count": int(common.sum()),
        "plotted_session_count": len(plot_dates),
    }
    return metadata, fig


def plot_return_distribution_risk_growth(prices, *, symbols=SYMBOLS):
    """Plot daily simple-return violins and annualized volatility versus CAGR.

    All metrics use the same common interval: first and last XNYS sessions with
    finite positive adjusted closes for every ETF. Internal gaps stay missing.
    Volatility is sample SD of daily simple returns times sqrt(252); CAGR uses
    the common endpoint prices and actual elapsed calendar days.
    """
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be a non-empty sequence without duplicates")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must have a DatetimeIndex")
    if prices.empty or prices.index.has_duplicates:
        raise ValueError("prices must be non-empty with unique dates")
    frame = prices.reindex(columns=list(symbols)).copy()
    frame.index = pd.to_datetime(frame.index, errors="coerce", utc=True).tz_localize(None).normalize()
    if frame.index.isna().any():
        raise ValueError("prices contain invalid dates")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("prices contain duplicate trading dates after normalization")
    for symbol in symbols:
        frame[symbol] = pd.to_numeric(frame[symbol], errors="coerce")
        frame.loc[~np.isfinite(frame[symbol]) | (frame[symbol] <= 0), symbol] = np.nan
    sessions = pd.DatetimeIndex(pd.to_datetime(expected_sessions(frame.index.min().date(),
                                                                 frame.index.max().date())))
    frame = frame.reindex(sessions)
    common = frame.notna().all(axis=1)
    if not common.any():
        raise ValueError("No common XNYS session has a valid positive close for every ETF")
    common_start, common_end = common[common].index[[0, -1]]
    elapsed_days = int((common_end - common_start).days)
    if elapsed_days <= 0:
        raise ValueError("At least two common calendar dates are required to calculate CAGR")
    common_prices = frame.loc[common_start:common_end]
    daily_simple_returns = common_prices.pct_change(fill_method=None) * 100.0
    records = []
    distributions = {}
    for symbol in symbols:
        returns = pd.to_numeric(daily_simple_returns[symbol], errors="coerce")
        returns = returns[np.isfinite(returns.to_numpy(dtype=float))]
        start_price = float(common_prices.loc[common_start, symbol])
        end_price = float(common_prices.loc[common_end, symbol])
        cagr_pct = (float(np.expm1(np.log(end_price / start_price) * 365.25 / elapsed_days) * 100)
                    if start_price > 0 and end_price > 0 else np.nan)
        volatility_pct = (float(returns.std(ddof=1) * np.sqrt(252))
                          if len(returns) >= 2 else np.nan)
        distributions[symbol] = returns.to_numpy(dtype=float)
        records.append({"Instrument": symbol, "Daily return observations": int(len(returns)),
                        "Annualized volatility (%)": volatility_pct,
                        "CAGR (%)": cagr_pct,
                        "Common start adjusted close": start_price,
                        "Common end adjusted close": end_price})
    summary = pd.DataFrame(records).set_index("Instrument")

    fig, (violin_axis, scatter_axis) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    positions = np.arange(1, len(symbols) + 1)
    for position, symbol in zip(positions, symbols):
        values = distributions[symbol]
        color = etf_color(symbol)
        if len(values) >= 2 and not np.allclose(values, values[0], rtol=1e-10, atol=1e-12):
            violin = violin_axis.violinplot(values, positions=[position], widths=.75,
                                            showmedians=True, showextrema=True)
            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(.58)
            for key in ("cmedians", "cmins", "cmaxes", "cbars"):
                if key in violin:
                    violin[key].set_color(color)
                    violin[key].set_linewidth(1.0)
        elif len(values):
            violin_axis.scatter([position], [values[0]], color=color, s=30,
                                 marker="D" if len(values) > 1 else "o", zorder=3)
            violin_axis.annotate(f"N={len(values)}", (position, values[0]),
                                 xytext=(0, 7), textcoords="offset points",
                                 ha="center", color=color, fontsize=8)
        else:
            violin_axis.text(position, 0, "n/a", ha="center", va="center",
                             color=color, fontsize=8)
    violin_axis.axhline(0, color=_NEUTRAL, linewidth=.7, alpha=.7)
    violin_axis.set_xticks(positions, symbols)
    violin_axis.set_xlabel("ETF")
    violin_axis.set_ylabel("Daily simple return (%)")
    violin_axis.set_title("Return Distributions")

    for symbol in symbols:
        x = summary.loc[symbol, "Annualized volatility (%)"]
        y = summary.loc[symbol, "CAGR (%)"]
        if np.isfinite(x) and np.isfinite(y):
            color = etf_color(symbol)
            scatter_axis.scatter([x], [y], color=color, s=58, edgecolor="white",
                                 linewidth=.7, zorder=3)
            scatter_axis.annotate(symbol, (x, y), xytext=(5, 5),
                                  textcoords="offset points", color=color,
                                  fontsize=9, weight="bold")
    scatter_axis.set_xlabel("Annualized volatility (sample SD × √252, %)")
    scatter_axis.set_ylabel("CAGR (%)")
    scatter_axis.set_title("Volatility and CAGR")
    scatter_axis.axhline(0, color=_NEUTRAL, linewidth=.7, alpha=.55)
    handles = [Line2D([], [], marker="o", linestyle="none", color=etf_color(symbol),
                      label=symbol) for symbol in symbols]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, -.01),
               ncol=len(symbols), frameon=False, title="ETF color")
    fig.suptitle("Daily Returns and Risk", y=1.02, fontweight="bold")
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.22, wspace=.28)
    _style_figure(fig, date_axes=False)
    metadata = {"common_start_date": common_start.date().isoformat(),
                "common_end_date": common_end.date().isoformat(),
                "elapsed_calendar_days": elapsed_days,
                "daily_return_definition": "100 * (adjusted_close[t] / adjusted_close[t-1] - 1); no fill",
                "annualized_volatility_definition": "sample standard deviation of daily simple returns * sqrt(252)",
                "cagr_definition": "100 * ((common_end_close / common_start_close) ** (365.25 / elapsed_calendar_days) - 1)",
                "missing_data_note": "Internal missing prices are not filled; daily return counts can differ by ETF even though CAGR endpoints use the same common interval.",
                "summary": summary}
    return metadata, fig


def plot_forward_target_returns(prices, *, symbols=SYMBOLS, horizon=25):
    """Plot cached forward compounded-simple returns over the forecast horizon.

    Observed targets use adjusted-close ratios across ``horizon`` XNYS sessions.
    A target is omitted when any close from its origin through its target session
    is unavailable.
    """
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be a non-empty sequence without duplicates")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon != HORIZON:
        raise ValueError(f"horizon is fixed at the forecasting target of {HORIZON} XNYS sessions")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.empty or prices.index.has_duplicates:
        raise ValueError("prices must have a non-empty DatetimeIndex with unique dates")
    frame = prices.reindex(columns=list(symbols)).copy()
    frame.index = pd.to_datetime(frame.index, errors="coerce", utc=True).tz_localize(None).normalize()
    if frame.index.isna().any():
        raise ValueError("prices contain invalid dates")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("prices contain duplicate trading dates after normalization")
    for symbol in symbols:
        frame[symbol] = pd.to_numeric(frame[symbol], errors="coerce")
        frame.loc[~np.isfinite(frame[symbol]) | (frame[symbol] <= 0), symbol] = np.nan
    sessions = pd.DatetimeIndex(pd.to_datetime(expected_sessions(frame.index.min().date(),
                                                                 frame.index.max().date())))
    frame = frame.reindex(sessions)

    targets = pd.DataFrame(index=frame.index, columns=symbols, dtype=float)
    target_summary = {}
    for symbol in symbols:
        close = frame[symbol]
        full_path = close.notna().astype(int).rolling(horizon + 1, min_periods=horizon + 1).sum().shift(-horizon)
        target = close.shift(-horizon).div(close).sub(1.0)
        target = target.where(full_path.eq(horizon + 1) & np.isfinite(target))
        targets[symbol] = target
        valid = target.dropna()
        future_unavailable = min(horizon, len(frame))
        eligible_origins = max(0, len(frame) - horizon)
        target_summary[symbol] = {
            "valid_target_count": int(len(valid)),
            "first_valid_origin": valid.index[0].date().isoformat() if len(valid) else None,
            "last_valid_origin": valid.index[-1].date().isoformat() if len(valid) else None,
            "unavailable_future_origins_at_end": int(future_unavailable),
            "missing_price_path_origins": int(eligible_origins - len(valid)),
        }

    fig, target_axis = plt.subplots(figsize=(13.5, 6.2))
    positions = np.arange(1, len(symbols) + 1)
    for position, symbol in zip(positions, symbols):
        values = targets[symbol].dropna().to_numpy(dtype=float) * 100.0
        color = etf_color(symbol)
        if len(values) >= 2 and not np.allclose(values, values[0], rtol=1e-10, atol=1e-12):
            violin = target_axis.violinplot(values, positions=[position], widths=.72,
                                            showmedians=True, showextrema=True)
            for body in violin["bodies"]:
                body.set_facecolor(color); body.set_edgecolor(color); body.set_alpha(.58)
            for key in ("cmedians", "cmins", "cmaxes", "cbars"):
                if key in violin:
                    violin[key].set_color(color); violin[key].set_linewidth(1.0)
        elif len(values):
            target_axis.scatter([position], [values[0]], color=color, s=30, zorder=3)
            target_axis.annotate(f"N={len(values)}", (position, values[0]), xytext=(0, 7),
                                 textcoords="offset points", ha="center", color=color, fontsize=8)
        else:
            target_axis.text(position, 0, "n/a", ha="center", va="center", color=color, fontsize=8)
    target_axis.axhline(0, color=_NEUTRAL, linewidth=.7, alpha=.7)
    target_axis.set_xticks(positions, symbols)
    target_axis.set_xlabel("ETF")
    target_axis.set_ylabel(f"Forward {horizon}-session compounded simple return (%)")
    target_axis.set_title("Forward Target Returns")
    fig.subplots_adjust(left=.09, right=.98, top=.9, bottom=.14)
    _style_figure(fig, date_axes=False)
    summary = {"target_definition": f"adjusted_close[t+{horizon}] / adjusted_close[t] - 1; decimal simple return",
               "target_horizon_xnys_sessions": horizon,
               "target_origin_start": frame.index[0].date().isoformat(),
               "target_origin_end": frame.index[-1].date().isoformat(),
               "target_summary_by_symbol": target_summary,
               "target_simple_returns": targets,
               "target_missing_data_rule": "No imputation; every close from origin through target session must be valid; final origins without future XNYS targets are unavailable."}
    return summary, fig


def plot_return_distributions(returns):
    """Plot return histograms with density scaling and Gaussian kernel estimates."""
    from scipy.stats import gaussian_kde

    fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 17), squeeze=False)
    for ax, symbol in zip(axes[:, 0], SYMBOLS):
        values = pd.to_numeric(returns[symbol], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values):
            ax.hist(values, bins=100, density=True, color=etf_color(symbol), alpha=.42,
                    label="Return density")
        if len(values) >= 2 and np.ptp(values) > 0:
            try:
                kernel = gaussian_kde(values)
                grid = np.linspace(values.min(), values.max(), 1024)
                ax.plot(grid, kernel(grid), color=etf_color(symbol), linewidth=1.8,
                        label="Gaussian kernel density")
            except (ValueError, np.linalg.LinAlgError):
                pass
        ax.set_title(symbol)
        ax.set_xlabel("Daily log return")
        ax.set_ylabel("Density")
        if len(values) and np.ptp(values) > 0 and values.min() <= 0 <= values.max():
            ax.axvline(0, color=_NEUTRAL, linewidth=.8, linestyle="--", alpha=.75)
        series = pd.Series(values, dtype=float)
        statistics = [
            ("N", len(values)),
            ("Mean", series.mean()),
            ("Median", series.median()),
            ("Std (sample)", series.std(ddof=1)),
            ("Skewness", series.skew()),
            ("Excess kurtosis", series.kurt()),
        ]
        handles, labels = ax.get_legend_handles_labels()
        for name, value in statistics:
            handles.append(Line2D([], [], linestyle="none"))
            labels.append(f"{name}: {value:.5g}" if np.isfinite(value) else f"{name}: n/a")
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1),
                  borderaxespad=0, fontsize=8, frameon=True,
                  handlelength=1, handletextpad=.5, borderpad=.5, labelspacing=.3)
    fig.suptitle("Daily Return Densities")
    _style_figure(fig, date_axes=False)
    fig.subplots_adjust(left=.09, right=.78, bottom=.05, top=.95, hspace=.65)
    return [fig]


def plot_marginal_distributions(prices, returns):
    """Retain the legacy price/return histogram helper for external callers."""
    figures = []
    for frame, title, xlabel, bins in [
        (prices, "Adjusted-price distributions", "Adjusted close (USD/share)", 35),
        (returns, "Daily log-return distributions", "Daily log return", 40)]:
        fig, axes = plt.subplots(1, len(SYMBOLS), figsize=(17, 3.5))
        for ax, symbol in zip(axes, SYMBOLS):
            ax.hist(frame[symbol], bins=bins, color=etf_color(symbol), alpha=.75)
            ax.set_title(symbol); ax.set_xlabel(xlabel)
        fig.suptitle(title); _style_figure(fig, date_axes=False); fig.tight_layout(rect=(0, 0, 1, .92)); figures.append(fig)
    return figures


def rolling_return_volatility(returns, window=21):
    """Annualized rolling sample standard deviation of daily log returns."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer of at least two trading sessions")
    return returns.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(252)


def plot_rolling_return_volatility(returns, window=21):
    volatility = rolling_return_volatility(returns, window=window)
    fig, ax = plt.subplots(figsize=(12, 5))
    for symbol in SYMBOLS:
        ax.plot(volatility.index, volatility[symbol], linewidth=1.25,
                color=etf_color(symbol), label=symbol)
    ax.set_ylabel("Annualized volatility (log-return units × √252)")
    ax.set_xlabel("Trading date")
    ax.legend(title="ETF", ncol=len(SYMBOLS), loc="upper left")
    fig.suptitle("Rolling Volatility")
    _style_figure(fig); fig.tight_layout(rect=(0, 0, 1, .96))
    return volatility, fig


def plot_rolling_volatility_and_spy_correlations(prices, *, symbols=SYMBOLS,
                                                volatility_window=25,
                                                correlation_window=25):
    """Plot rolling volatility and full-window SPY correlations.

    Daily simple returns are calculated from adjusted closes with
    ``pct_change(fill_method=None)`` on the XNYS calendar. No price or return
    values are filled; any window with fewer than its full requested count is
    NaN. Volatility uses sample SD times sqrt(252), in percent units.
    """
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols) or "SPY" not in symbols:
        raise ValueError("symbols must be unique, non-empty and include SPY")
    for name, value in (("volatility_window", volatility_window),
                        ("correlation_window", correlation_window)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer of at least two sessions")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.empty or prices.index.has_duplicates:
        raise ValueError("prices must have a non-empty DatetimeIndex with unique dates")
    frame = prices.reindex(columns=list(symbols)).copy()
    frame.index = pd.to_datetime(frame.index, errors="coerce", utc=True).tz_localize(None).normalize()
    if frame.index.isna().any():
        raise ValueError("prices contain invalid dates")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("prices contain duplicate trading dates after normalization")
    for symbol in symbols:
        frame[symbol] = pd.to_numeric(frame[symbol], errors="coerce")
        frame.loc[~np.isfinite(frame[symbol]) | (frame[symbol] <= 0), symbol] = np.nan
    sessions = pd.DatetimeIndex(pd.to_datetime(expected_sessions(frame.index.min().date(),
                                                                 frame.index.max().date())))
    frame = frame.reindex(sessions)
    common = frame.notna().all(axis=1)
    if not common.any():
        raise ValueError("No common XNYS session has a valid positive close for every ETF")
    start, end = common[common].index[[0, -1]]
    common_prices = frame.loc[start:end]
    simple_returns = common_prices.pct_change(fill_method=None) * 100.0
    volatility = simple_returns.rolling(volatility_window, min_periods=volatility_window).std(ddof=1) * np.sqrt(252)
    correlations = pd.DataFrame(index=simple_returns.index)
    for symbol in symbols:
        if symbol == "SPY":
            continue
        correlations[symbol] = simple_returns[symbol].rolling(
            correlation_window, min_periods=correlation_window).corr(simple_returns["SPY"])

    fig, (volatility_axis, correlation_axis) = plt.subplots(
        2, 1, figsize=(13.5, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1]})
    for symbol in symbols:
        volatility_axis.plot(volatility.index, volatility[symbol],
                             color=etf_color(symbol),
                             linewidth=1.15, label=symbol)
    for symbol in symbols:
        if symbol != "SPY":
            correlation_axis.plot(correlations.index, correlations[symbol],
                                  color=etf_color(symbol),
                                  linewidth=1.15, label=f"SPY–{symbol}")
    volatility_axis.set_ylabel(f"Annualized volatility ({volatility_window}-session SD × √252, %)")
    volatility_axis.set_title(f"{volatility_window}-Session Volatility")
    volatility_axis.legend(title="ETF", loc="center left", bbox_to_anchor=(1.01, .5), frameon=True)
    correlation_axis.axhline(0, color=_NEUTRAL, linewidth=.7, alpha=.7)
    correlation_axis.set_ylim(-1.05, 1.05)
    correlation_axis.set_ylabel(f"Pearson r ({correlation_window}-session window)")
    correlation_axis.set_title(f"{correlation_window}-Session SPY Correlation")
    correlation_axis.legend(title="Pair (color by peer ETF)", loc="center left",
                            bbox_to_anchor=(1.01, .5), frameon=True)
    correlation_axis.set_xlabel("XNYS trading date")
    year_ticks = [start]
    for year in range(start.year + 1, end.year + 1):
        year_sessions = frame.index[(frame.index.year == year) & (frame.index <= end)]
        if len(year_sessions):
            year_ticks.append(year_sessions[0])
    correlation_axis.set_xticks(year_ticks)
    correlation_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    correlation_axis.set_xlim(start, end)
    fig.suptitle("Rolling Risk", y=.99, fontweight="bold")
    fig.subplots_adjust(left=.12, right=.78, top=.86, bottom=.1, hspace=.36)
    _style_figure(fig, date_axes=False)
    metadata = {"common_start_date": start.date().isoformat(),
                "common_end_date": end.date().isoformat(),
                "daily_return_definition": "100 * (adjusted_close[t] / adjusted_close[t-1] - 1); no fill",
                "volatility_window_sessions": volatility_window,
                "volatility_definition": "rolling sample standard deviation * sqrt(252), percent units",
                "correlation_window_sessions": correlation_window,
                "correlation_definition": "rolling Pearson correlation of daily simple returns with SPY; full paired windows only",
                "simple_returns": simple_returns,
                "annualized_volatility": volatility,
                "spy_correlations": correlations}
    return metadata, fig


def monthly_seasonality(returns):
    long = returns.rename_axis("date").stack().rename("log_return").reset_index()
    long.columns = ["date", "symbol", "log_return"]
    long["month"] = long["date"].dt.month
    table = long.groupby(["month", "symbol"], observed=True).agg(
        mean_daily_log_return=("log_return", "mean"), observation_count=("log_return", "count")).reset_index()
    means = table.pivot(index="month", columns="symbol", values="mean_daily_log_return").reindex(range(1, 13))
    counts = table.pivot(index="month", columns="symbol", values="observation_count").reindex(range(1, 13))
    fig, ax = plt.subplots(figsize=(11, 5)); means.plot(
        kind="bar", ax=ax,
        color=[etf_color(symbol) for symbol in means.columns])
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], rotation=0)
    ax.set_xlabel("Calendar month"); ax.set_ylabel("Mean daily log return (log-return units)")
    ax.set_title("Monthly Means"); _style_figure(fig, date_axes=False); fig.tight_layout()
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
    fig, ax = plt.subplots(figsize=(10, 5)); means.plot(
        kind="bar", ax=ax,
        color=[etf_color(symbol) for symbol in means.columns])
    ax.set_xlabel("Weekday"); ax.set_ylabel("Mean daily log return (log-return units)")
    ax.set_title("Weekday Means"); _style_figure(fig, date_axes=False); fig.tight_layout()
    pooled = means.mean(axis=1)
    insight = (f"Across the five ETFs, mean weekday averages range from {pooled.min():.6f} on {pooled.idxmin()} "
               f"to {pooled.max():.6f} on {pooled.idxmax()}. This finite-sample "
               "difference is descriptive and does not show a stable or causal weekday effect.")
    return means, counts, fig, insight


def plot_calendar_return_means(returns, *, symbols=SYMBOLS):
    """Plot mean daily log returns grouped by weekday, day of month and month.

    Only observed return rows contribute. Missing dates and empty calendar
    groups remain missing rather than being represented as zero returns.
    Values are shown in percent units for readability.
    """
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be a non-empty sequence without duplicates")
    if not isinstance(returns.index, pd.DatetimeIndex) or returns.empty or returns.index.has_duplicates:
        raise ValueError("returns must have a non-empty DatetimeIndex with unique dates")
    frame = returns.reindex(columns=list(symbols)).copy()
    frame.index = pd.to_datetime(frame.index, errors="coerce", utc=True).tz_localize(None).normalize()
    if frame.index.isna().any():
        raise ValueError("returns contain invalid dates")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("returns contain duplicate dates after normalization")
    sessions = pd.DatetimeIndex(pd.to_datetime(expected_sessions(frame.index.min().date(),
                                                                 frame.index.max().date())))
    frame = frame.reindex(sessions)
    for symbol in symbols:
        frame[symbol] = pd.to_numeric(frame[symbol], errors="coerce")
        frame.loc[~np.isfinite(frame[symbol]), symbol] = np.nan

    valid_rows = frame.notna().any(axis=1)
    observed = frame.loc[valid_rows]
    if observed.empty:
        raise ValueError("returns contain no finite observations")
    grouping = {
        "weekday": (observed.index.day_of_week, pd.Index(range(5), name="weekday"),
                    ["Mon", "Tue", "Wed", "Thu", "Fri"]),
        "day_of_month": (observed.index.day, pd.Index(range(1, 32), name="day_of_month"),
                         list(range(1, 32))),
        "month": (observed.index.month, pd.Index(range(1, 13), name="month"),
                  ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]),
    }
    means, counts = {}, {}
    for key, (group_labels, full_index, _) in grouping.items():
        grouped = observed.groupby(group_labels)
        means[key] = grouped.mean().reindex(full_index) * 100.0
        counts[key] = grouped.count().reindex(full_index, fill_value=0).astype(int)

    summary_rows = []
    for symbol in symbols:
        row = {"Instrument": symbol,
               "Observed daily returns": int(observed[symbol].count())}
        for key in grouping:
            nonempty = counts[key][symbol].loc[counts[key][symbol].gt(0)]
            row[f"{key} group count range"] = (
                f"{int(nonempty.min())}–{int(nonempty.max())}" if len(nonempty) else "n/a")
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).set_index("Instrument")

    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 2)
    weekday_axis = fig.add_subplot(grid[0, 0])
    day_axis = fig.add_subplot(grid[1, :])
    month_axis = fig.add_subplot(grid[0, 1])
    axes = [weekday_axis, day_axis, month_axis]
    axes_spec = [
        ("weekday", "Weekday Means", grouping["weekday"][2], None),
        ("day_of_month", "Day-of-Month Means", grouping["day_of_month"][2],
         [1, 5, 10, 15, 20, 25, 31]),
        ("month", "Monthly Means", grouping["month"][2], None),
    ]
    for axis, (key, title, labels, ticks) in zip(axes, axes_spec):
        x = np.arange(len(labels))
        bar_width = .82 / len(symbols)
        for symbol_index, symbol in enumerate(symbols):
            offset = (symbol_index - (len(symbols) - 1) / 2) * bar_width
            values = means[key][symbol].to_numpy(dtype=float)
            valid = np.isfinite(values)
            axis.bar(x[valid] + offset, values[valid], width=bar_width,
                     color=etf_color(symbol), label=symbol, linewidth=0)
        axis.set_title(title)
        axis.set_xticks(x if ticks is None else [value - 1 for value in ticks],
                        labels if ticks is None else ticks)
        if key == "day_of_month":
            axis.tick_params(axis="x", labelsize=8)
        axis.set_xlabel("Weekday" if key == "weekday" else
                        "Day of month" if key == "day_of_month" else "Calendar month")
        axis.axhline(0, color=_NEUTRAL, linewidth=.7, alpha=.7)
    for axis in axes:
        axis.set_ylabel("Mean daily log return (%)")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=etf_color(symbol), edgecolor="none", label=symbol)
               for symbol in symbols]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=len(symbols), frameon=False, title="ETF")
    fig.suptitle("Calendar Return Means", y=.98, fontweight="bold")
    fig.subplots_adjust(left=.09, right=.98, top=.89, bottom=.11, hspace=.5)
    _style_figure(fig, date_axes=False)
    metadata = {"group_means_percent": means,
                "group_observation_counts": counts,
                "sample_summary": summary,
                "observed_date_start": observed.index.min().date().isoformat(),
                "observed_date_end": observed.index.max().date().isoformat(),
                "units": "mean daily log return in percent",
                "grouping_rule": "Group only observed finite daily log-return rows by their actual date; missing calendar groups remain NaN and are not zero-filled.",
                "interpretation": "Descriptive sample means; group sizes vary, and no seasonal effect or recurrence is inferred.",
                "empty_group_display": "No bar is drawn for an empty calendar group; empty groups are NaN, not zero."}
    return metadata, fig


def daily_return_analysis(returns):
    """Plot each ETF's observed daily log returns as a date-indexed bar series."""
    symbols = [symbol for symbol in SYMBOLS if symbol in returns.columns]
    if not symbols:
        raise ValueError("returns must contain at least one recognized ETF column")
    fig, axes = plt.subplots(len(symbols), 1, figsize=(13, max(7, 1.8 * len(symbols))),
                             sharex=True, squeeze=False)
    for ax, symbol in zip(axes[:, 0], symbols):
        values = pd.to_numeric(returns[symbol], errors="coerce").replace([np.inf, -np.inf], np.nan)
        ax.bar(returns.index, values, width=0.8, color=etf_color(symbol), label=symbol,
               linewidth=0, align="center")
        ax.axhline(0, color=_NEUTRAL, linewidth=.7)
        ax.set_ylabel(f"{symbol}\nDaily log return")
        ax.legend(title="ETF", loc="upper right", frameon=False)
    axes[-1, 0].set_xlabel("Trading date")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.suptitle("Daily Log Returns")
    _style_figure(fig)
    fig.tight_layout(rect=(0, 0, 1, .97))
    return fig


def adf_diagnostics(return_panel, test_function=adfuller):
    """Run constant/AIC ADF tests; non-finite statistics and invalid p-values are unavailable."""
    records = []
    for symbol in return_panel.columns:
        series = return_panel[symbol].dropna().to_numpy(dtype=float)
        finite_series = series[np.isfinite(series)]
        series = finite_series
        if len(finite_series):
            return_stats = {
                "return_mean": float(np.mean(finite_series)),
                "return_std": float(np.std(finite_series, ddof=1)) if len(finite_series) >= 2 else None,
                "return_skewness": float(pd.Series(finite_series).skew()) if len(finite_series) >= 3 else None,
                "return_excess_kurtosis": float(pd.Series(finite_series).kurt()) if len(finite_series) >= 4 else None,
            }
            return_stats = {key: value if value is not None and math.isfinite(value) else None
                            for key, value in return_stats.items()}
        else:
            return_stats = {"return_mean": None, "return_std": None,
                            "return_skewness": None, "return_excess_kurtosis": None}
        base = {"symbol": symbol, "observation_count": len(series), "regression": ADF_REGRESSION,
                "autolag": ADF_AUTOLAG, "significance_threshold": ADF_ALPHA,
                **return_stats}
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
    numeric = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    complete = numeric.dropna(how="any")
    if not np.isfinite(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Joint statistics require at least one finite return observation.")
    return {"correlation": numeric.corr(method="pearson"),
            "spearman_correlation": numeric.corr(method="spearman"),
            "covariance": numeric.cov(ddof=1), "observation_count": len(complete)}


def plot_return_joint_matrix(returns):
    """Plot marginal densities and pairwise finite daily log-return scatterplots.

    Each diagonal subplot has its own compact statistics strip directly above
    its density plot. Diagonal density axes are not y-shared with scatter axes.
    """
    from scipy.stats import gaussian_kde
    from matplotlib.ticker import PercentFormatter

    numeric = returns.reindex(columns=SYMBOLS).apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    summary = pd.DataFrame(index=SYMBOLS, columns=["N", "mean", "median", "sample_std",
                                                   "skewness", "excess_kurtosis"])
    fig = plt.figure(figsize=(18, 17))
    grid = fig.add_gridspec(5, 5, left=.07, right=.98, bottom=.085, top=.92,
                            wspace=.16, hspace=.17)
    axes = np.empty((len(SYMBOLS), len(SYMBOLS)), dtype=object)
    diagonal_stats_axes = {}
    for row, y_symbol in enumerate(SYMBOLS):
        for col, x_symbol in enumerate(SYMBOLS):
            sharex = axes[0, col] if row else None
            if row == col:
                diagonal_grid = grid[row, col].subgridspec(
                    2, 1, height_ratios=[.58, 1.42], hspace=.025)
                stats_axis = fig.add_subplot(diagonal_grid[0])
                stats_axis.axis("off")
                diagonal_stats_axes[y_symbol] = stats_axis
                ax = fig.add_subplot(diagonal_grid[1], sharex=sharex)
            else:
                ax = fig.add_subplot(grid[row, col], sharex=sharex)
            axes[row, col] = ax
            x = numeric[x_symbol].to_numpy(dtype=float) * 100.0
            if row == col:
                values = x[np.isfinite(x)]
                series = pd.Series(values, dtype=float)
                summary.loc[y_symbol] = [len(values), series.mean(), series.median(),
                                         series.std(ddof=1), series.skew(), series.kurt()]
                def stat(value):
                    return f"{value:.3g}" if np.isfinite(value) else "n/a"
                stats_axis.text(
                    .5, .5,
                    f"N: {int(len(values))}  |  Mean: {stat(series.mean())}%\n"
                    f"Median: {stat(series.median())}%  |  Sample SD: {stat(series.std(ddof=1))}%\n"
                    f"Skewness: {stat(series.skew())}  |  Excess kurtosis: {stat(series.kurt())}",
                    ha="center", va="center", color=etf_color(y_symbol),
                    fontsize=7.0, linespacing=1.35)
                if len(values):
                    ax.hist(values, bins=100, density=True, color=etf_color(y_symbol),
                            alpha=.45, edgecolor="white", linewidth=.25)
                if len(values) >= 2 and np.ptp(values) > 0:
                    try:
                        kde = gaussian_kde(values)
                        support = np.linspace(values.min(), values.max(), 512)
                        ax.plot(support, kde(support), color=etf_color(y_symbol), linewidth=1.5)
                    except (ValueError, np.linalg.LinAlgError):
                        pass
                ax.set_title(y_symbol, color=etf_color(y_symbol), fontsize=9, fontweight="bold")
                ax.set_ylabel("Density per percentage point", fontsize=7)
            else:
                y = numeric[y_symbol].to_numpy(dtype=float) * 100.0
                finite = np.isfinite(x) & np.isfinite(y)
                ax.scatter(x[finite], y[finite], s=4, alpha=.16, linewidths=0,
                           color=etf_color(y_symbol), rasterized=True)
                ax.set_ylabel(f"{y_symbol} (%)", fontsize=7)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
            ax.tick_params(axis="both", labelsize=6, length=2)
            if row == len(SYMBOLS) - 1:
                ax.set_xlabel(f"{x_symbol} (%)", fontsize=7)
            else:
                ax.tick_params(labelbottom=False)
            if col > 0:
                if row == col:
                    ax.set_ylabel("Density per percentage point", fontsize=7)
                else:
                    ax.tick_params(labelleft=False)
                    ax.set_ylabel("")
            ax.grid(alpha=.12, linewidth=.4)

    fig.suptitle("Return Distributions and Dependence", y=.975, fontsize=14, fontweight="bold")
    fig.text(.5, .025, "Daily log return = ln(adjusted closeₜ / adjusted closeₜ₋₁); no missing values are imputed. "
             "Off-diagonal pairs use their shared finite dates; pair counts may vary.",
             ha="center", fontsize=8)
    _style_figure(fig, date_axes=False)
    fig._etf_matrix_axes = axes
    fig._etf_diagonal_stats_axes = diagonal_stats_axes
    return summary, fig


def return_joint_analysis(returns):
    """Describe dependence in returns only; nominal price-level statistics are omitted."""
    return_joint = joint_statistics(returns)
    figures = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    heatmaps = [(return_joint["correlation"], "Pearson"),
                (return_joint["spearman_correlation"], "Spearman")]
    for ax, (matrix, title) in zip(axes, heatmaps):
        image = ax.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(SYMBOLS)), labels=SYMBOLS, rotation=35, ha="right")
        ax.set_yticks(range(len(SYMBOLS)), labels=SYMBOLS); ax.set_title(title)
        for row in range(len(SYMBOLS)):
            for col in range(len(SYMBOLS)):
                ax.text(col, row, f"{matrix.iloc[row,col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.82, label="Correlation coefficient (−1 to 1)")
    fig.suptitle("Return Correlations"); _style_figure(fig, date_axes=False); figures.append(fig)
    insights = []
    for label, summary in [("daily log returns", return_joint)]:
        delta = (summary["correlation"] - summary["spearman_correlation"]).abs().where(
            np.triu(np.ones(summary["correlation"].shape, dtype=bool), k=1))
        delta_values = delta.stack().dropna()
        if not delta_values.empty:
            pair = delta_values.idxmax()
            pearson = summary["correlation"].loc[pair[0], pair[1]]
            spearman = summary["spearman_correlation"].loc[pair[0], pair[1]]
            insights.append(f"Pearson and Spearman differ most for {label} pair {pair[0]}–{pair[1]}: "
                            f"Pearson={pearson:.3f}, Spearman={spearman:.3f}. Pearson describes linear association; "
                            "Spearman describes monotonic rank association.")
        else:
            insights.append(f"Pearson/Spearman comparison is unavailable for {label}: at least two nonconstant, "
                            "complete series are required.")
        upper = summary["correlation"].where(np.triu(np.ones(summary["correlation"].shape, dtype=bool), k=1)).stack()
        upper = upper.dropna()
        if not upper.empty:
            insights.append(f"Data-driven reading: {label} correlations range {upper.min():.3f} to {upper.max():.3f}.")
        else:
            insights.append(f"Correlation range is unavailable for {label} because no finite pairwise coefficient could be estimated.")
    return return_joint, figures, insights


def joint_analysis(prices, returns):
    """Legacy price/return dependence helper; the current Step 1 uses returns only."""
    price_joint, return_joint = joint_statistics(prices), joint_statistics(returns)
    figures = []
    for frame, title, color in [(prices, "Joint distribution of adjusted price levels (USD/share)", EDA_COLORS["price_observations"]),
                                (returns, "Joint distribution of aligned daily log returns", EDA_COLORS["return_observations"])]:
        pd.plotting.scatter_matrix(frame, figsize=(12, 12), diagonal="hist", alpha=.18, s=5, color=color)
        fig = plt.gcf(); fig.suptitle(title, y=1.01); _style_figure(fig, date_axes=False); fig.tight_layout(rect=(0, 0, 1, .97)); figures.append(fig)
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
    fig.suptitle("Price and Return Correlations"); _style_figure(fig, date_axes=False); figures.append(fig)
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


def _paired_snapshot_directory(mlp_data_dir, value, *, expected_pair_id=None):
    """Resolve only an archived paired-snapshot directory beneath data/mlp."""
    root = Path(mlp_data_dir).resolve()
    raw = Path(value)
    candidate = raw if raw.is_absolute() else root / raw
    resolved = candidate.resolve()
    paired_root = (root / "paired_snapshots").resolve()
    try:
        relative = resolved.relative_to(paired_root)
    except ValueError as exc:
        raise ValueError("Extended run snapshot_dir must be inside data/mlp/paired_snapshots.") from exc
    if len(relative.parts) != 1 or not resolved.is_dir():
        raise ValueError("Extended run snapshot_dir must name one existing paired snapshot archive.")
    pair_report_path = resolved / "paired_snapshot_report.json"
    if not pair_report_path.is_file():
        raise FileNotFoundError("Paired snapshot report is missing from the extended run input directory.")
    pair_report = json.loads(pair_report_path.read_text(encoding="utf-8"))
    pair_id = pair_report.get("pair_id")
    if (not isinstance(pair_id, str) or not pair_id or relative.name != pair_id
            or (expected_pair_id is not None and pair_id != expected_pair_id)
            or pair_report.get("close_snapshot_id") != pair_id
            or pair_report.get("ohlc_snapshot_id") != pair_id):
        raise ValueError("Paired snapshot directory and provenance report IDs do not match.")
    return resolved, pair_report


def _latest_paired_snapshot_directory(mlp_data_dir):
    """Return the newest intact pair, if one is already archived locally."""
    root = Path(mlp_data_dir).resolve() / "paired_snapshots"
    if not root.is_dir():
        return None
    candidates = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        try:
            resolved, pair_report = _paired_snapshot_directory(mlp_data_dir, child)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        candidates.append((str(pair_report.get("retrieved_at_utc", "")), resolved))
    return max(candidates, default=(None, None))[1]


def load_saved_experiment(study, *, extended=False):
    """Load one completed report, preserving a separately selectable legacy run."""
    mlp_data_dir = study["mlp_data_dir"]
    if extended:
        report_path = mlp_data_dir / "extended_experiment_report.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"Saved extended SFFS report is missing at {report_path}; run the extended experiment first.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        validate_completed_experiment(report, extended=True)
        result_directory, predictions = _load_verified_extended_artifacts(mlp_data_dir, report)
        from .mlp.snapshot import load_ohlc_snapshot, load_snapshot
        require_pit = report.get("data_mode") == "verified_point_in_time"
        snapshot_dir = report.get("snapshot_dir")
        if snapshot_dir:
            resolved_snapshot_dir = Path(snapshot_dir)
            if not resolved_snapshot_dir.is_absolute():
                resolved_snapshot_dir = Path(mlp_data_dir) / resolved_snapshot_dir
            if "paired_snapshots" in resolved_snapshot_dir.parts:
                snapshot_dir, pair_report = _paired_snapshot_directory(mlp_data_dir, snapshot_dir)
                if (pair_report.get("close_sha256") != report.get("input_fingerprints", {}).get("close_snapshot_sha256")
                        or pair_report.get("ohlc_sha256") != report.get("input_fingerprints", {}).get("ohlc_snapshot_sha256")):
                    raise ValueError("Saved extended report hashes do not match its paired snapshot provenance.")
            elif resolved_snapshot_dir.resolve() != Path(mlp_data_dir).resolve():
                raise ValueError("Saved extended report points outside the approved snapshot locations.")
            else:
                snapshot_dir = mlp_data_dir
        else:
            # Compatibility for completed extended reports created before
            # immutable paired inputs were introduced.
            snapshot_dir = mlp_data_dir
        _, close_report = load_snapshot(
            snapshot_dir, require_point_in_time=require_pit,
            trusted_public_keys=trusted_point_in_time_keys() if require_pit else None)
        # A cache read is strictly read-only: it may inspect signed or unsigned
        # OHLC already on disk, but must never trigger acquisition or writes.
        try:
            _, ohlc_report = load_ohlc_snapshot(
                snapshot_dir, require_point_in_time=require_pit,
                trusted_public_keys=trusted_point_in_time_keys() if require_pit else None)
        except (OSError, ValueError, KeyError):
            if require_pit:
                try:
                    _, ohlc_report = load_ohlc_snapshot(
                        snapshot_dir, require_point_in_time=False)
                except (OSError, ValueError, KeyError):
                    ohlc_report = {"snapshot_id": None}
            else:
                ohlc_report = {"snapshot_id": None}
        fingerprints = report.get("input_fingerprints", {})
        if (fingerprints.get("close_snapshot_id") != close_report.get("snapshot_id")
                or fingerprints.get("ohlc_snapshot_id") != ohlc_report.get("snapshot_id")
                or fingerprints.get("close_snapshot_sha256") != close_report.get("snapshot_sha256")
                or fingerprints.get("ohlc_snapshot_sha256") != ohlc_report.get("snapshot_sha256")):
            raise ValueError("Saved extended report does not match the currently validated input snapshots.")
        return report, predictions, result_directory

    report_path = mlp_data_dir / "experiment_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Saved SFFS report is missing at {report_path}; set RETRAIN_SFFS=True or FULL_RERUN=True.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError("Saved MLP run is incomplete; refusing to present partial results.")
    result_directory = mlp_data_dir / report["result_directory"]
    saved_results = json.loads((result_directory / "experiment_results.json").read_text(encoding="utf-8"))
    if (saved_results.get("run_id") != report.get("run_id") or saved_results.get("status") != "complete"
            or saved_results.get("selection_method") != SELECTION_METHOD
            or saved_results.get("selection_fit_count") != report.get("selection_fit_count")):
        raise ValueError("Saved MLP manifest and versioned result disagree.")
    if report.get("selection_method") != SELECTION_METHOD or report.get("selection_feature_count") != LAG_COUNT:
        raise ValueError("Saved experiment predates the 30-lag SFFS method; set RETRAIN_SFFS=True or FULL_RERUN=True.")
    minimum_fit_count = (LAG_COUNT * (LAG_COUNT + 1) // 2) * 3 * len(SYMBOLS)
    subset_counts = report.get("selection_subset_count_by_symbol", {})
    if (report.get("selection_fit_count", 0) < minimum_fit_count
            or any(subset_counts.get(symbol, 0) < LAG_COUNT * (LAG_COUNT + 1) // 2 for symbol in SYMBOLS)):
        raise ValueError("Saved SFFS experiment has an incomplete candidate search.")
    if (report.get("final_fit_count") != len(SYMBOLS)
            or report.get("total_mlp_fit_count") != report.get("selection_fit_count", -1) + len(SYMBOLS)):
        raise ValueError("Saved SFFS experiment has incomplete or inconsistent fit counts.")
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


def load_partial_extended_selections(study):
    """Replay only fully completed ETF SFFS pairs from an active checkpoint.

    This read-only view is deliberately separate from completed experiment
    reports. Each shown ETF must have both selection modes cached and the next
    ETF's extended checkpoint present, which proves that the pipeline moved on
    from the preceding ETF. Any cache miss during replay fails closed.
    """
    from .mlp import pipeline
    from .mlp.config import (MLPConfig, MIN_TRAIN_OBSERVATIONS,
                             MIN_VALIDATION_OBSERVATIONS, SEED, SYMBOLS,
                             RETURN_DEFINITION, RETURN_DEFINITION_METADATA,
                             VALIDATION_YEARS)
    from .mlp.dataset import LAG_COLUMNS, make_observations
    from .mlp.features import candidate_registry
    from .mlp.folds import build_folds
    from .mlp.selection import select_features

    mlp_data_dir = Path(study["mlp_data_dir"]).resolve()
    status_path = mlp_data_dir / "extended_run_status.json"
    if not status_path.is_file():
        return {"status": "unavailable", "reason": "No active extended SFFS run."}

    def read_atomic_json(path):
        before = path.stat()
        payload = path.read_bytes()
        after = path.stat()
        if (before.st_ino != after.st_ino or before.st_size != after.st_size
                or len(payload) != after.st_size):
            raise ValueError(f"File changed during atomic read: {path.name}")
        return json.loads(payload)

    try:
        marker = read_atomic_json(status_path)
        if marker.get("status") != "in_progress":
            return {"status": "unavailable", "reason": "No active extended SFFS run."}
        checkpoint_path = Path(marker.get("checkpoint_path", "")).resolve()
        checkpoint_root = (mlp_data_dir / "extended_checkpoints").resolve()
        if checkpoint_path.parent != checkpoint_root or not checkpoint_path.is_file():
            raise ValueError("Active run checkpoint path is missing or outside the checkpoint directory.")
        checkpoint = read_atomic_json(checkpoint_path)
        if (checkpoint.get("schema") != "extended-sffs-checkpoint-v2"
                or checkpoint.get("status") != "in_progress"
                or checkpoint.get("run_id") != marker.get("run_id")):
            raise ValueError("Active status and checkpoint run IDs or states do not match.")
        fingerprint = checkpoint.get("fingerprint")
        if marker.get("run_fingerprint") != fingerprint:
            raise ValueError("Active status and checkpoint fingerprints do not match.")

        snapshot_dir, pair_report = _paired_snapshot_directory(
            mlp_data_dir, marker.get("snapshot_dir"))
        snapshot, close_report, ohlc_report, _ = pipeline._extended_snapshot_pair(
            snapshot_dir, trusted_point_in_time_keys(), allow_ohlc_fetch=False)
        observations, _ = make_observations(snapshot, include_features=True)
        close_path = snapshot_dir / close_report["versioned_directory"] / "historical_snapshot.csv"
        ohlc_path = snapshot_dir / ohlc_report["versioned_directory"] / "ohlc_snapshot.csv"
        input_fingerprints = {
            "close_snapshot_sha256": hashlib.sha256(close_path.read_bytes()).hexdigest(),
            "ohlc_snapshot_sha256": hashlib.sha256(ohlc_path.read_bytes()).hexdigest(),
            "close_snapshot_id": close_report["snapshot_id"],
            "ohlc_snapshot_id": ohlc_report.get("snapshot_id"),
        }
        if (pair_report.get("close_sha256") != input_fingerprints["close_snapshot_sha256"]
                or pair_report.get("ohlc_sha256") != input_fingerprints["ohlc_snapshot_sha256"]
                or pair_report.get("close_snapshot_id") != input_fingerprints["close_snapshot_id"]
                or pair_report.get("ohlc_snapshot_id") != input_fingerprints["ohlc_snapshot_id"]):
            raise ValueError("Paired snapshot provenance does not match the checkpoint inputs.")

        feature_ids_by_symbol = observations.attrs.get("feature_ids_by_symbol", {})
        all_folds, fold_info, candidate_ids = {}, {}, {}
        for symbol in SYMBOLS:
            feature_ids = tuple(feature_ids_by_symbol.get(symbol, ()))
            columns = tuple(LAG_COLUMNS) + feature_ids
            rows = observations.loc[observations["symbol"] == symbol]
            folds = build_folds(rows.loc[:, ["symbol", "origin_date", "target_date",
                                             "target", "split", *columns]],
                                years=VALIDATION_YEARS,
                                min_train=MIN_TRAIN_OBSERVATIONS,
                                min_validation=MIN_VALIDATION_OBSERVATIONS)
            all_folds[symbol] = folds
            fold_info[symbol] = [fold["metadata"] for fold in folds]
            candidate_ids[symbol] = list(columns)

        close_verified = close_report.get("verified_point_in_time_evidence", {}).get("verified") is True
        ohlc_verified = ohlc_report.get("verified_point_in_time_evidence", {}).get("verified") is True
        uses_ohlc = any(definition.requires_ohlc and any(
            definition.feature_id in feature_ids_by_symbol.get(symbol, ()) for symbol in SYMBOLS)
                        for definition in candidate_registry(ohlc_available=True))
        data_mode = "verified_point_in_time" if close_verified and (ohlc_verified or not uses_ohlc) else "exploratory_unverified"
        config = MLPConfig()
        fingerprint_components = {
            "schema": "extended-sffs-run-v1", "inputs": input_fingerprints,
            "return_definition": RETURN_DEFINITION,
            "return_definition_metadata": RETURN_DEFINITION_METADATA,
            "point_in_time_validation": {"data_mode": data_mode,
                                         "close_verified": close_verified,
                                         "ohlc_verified": ohlc_verified,
                                         "ohlc_features_used": uses_ohlc},
            "candidates": candidate_ids,
            "feature_definitions": {item.feature_id: {"family": item.family,
                                                       "parameters": list(item.parameters),
                                                       "requires_ohlc": item.requires_ohlc}
                                    for item in candidate_registry(ohlc_available=True)},
            "implementation_sha256": pipeline._implementation_fingerprints(),
            "fit_callable": pipeline._callable_fingerprint(pipeline.fit_model),
            "folds": {symbol: pipeline._fold_fingerprint(folds)
                      for symbol, folds in all_folds.items()},
            "configuration": config.as_dict(), "seed": SEED,
            "selection_years": list(VALIDATION_YEARS),
            "min_train": MIN_TRAIN_OBSERVATIONS,
            "min_validation": MIN_VALIDATION_OBSERVATIONS,
            "selection_algorithm": "sffs-feature-id-v1",
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "yfinance": yf.__version__,
        }
        serialized = json.dumps(fingerprint_components, sort_keys=True,
                                separators=(",", ":"), default=pipeline._json_default).encode()
        expected_fingerprint = hashlib.sha256(serialized).hexdigest()
        if (checkpoint.get("fingerprint_components") != fingerprint_components
                or fingerprint != expected_fingerprint
                or checkpoint_path.stem != fingerprint):
            raise ValueError("Checkpoint fingerprint does not match current inputs, code, folds, or configuration.")
        cached_by_key = checkpoint.get("evaluations")
        if not isinstance(cached_by_key, dict):
            raise ValueError("Checkpoint evaluation map is invalid.")

        selections = []
        for index, symbol in enumerate(SYMBOLS[:-1]):
            # The next symbol's extended evaluations are only persisted after
            # both selection modes and final fits for this symbol have ended.
            if f"{SYMBOLS[index + 1]}:extended" not in cached_by_key:
                continue
            folds = all_folds[symbol]
            for mode, columns in (("extended", candidate_ids[symbol]),
                                  ("lag_only", list(LAG_COLUMNS))):
                key = f"{symbol}:{mode}"
                cached = cached_by_key.get(key)
                if not isinstance(cached, list) or not cached:
                    raise ValueError(f"Completed checkpoint entry is missing: {key}")
                expected_fold_counts = [len(fold["validation"]) for fold in folds]
                for item in cached:
                    fold_mse = item.get("fold_mse", [])
                    fold_counts = item.get("fold_validation_counts", [])
                    pooled_mse = item.get("pooled_mse")
                    if (len(fold_mse) != len(folds) or fold_counts != expected_fold_counts
                            or any(not math.isfinite(float(value)) or float(value) < 0
                                   for value in fold_mse)
                            or not math.isfinite(float(pooled_mse)) or float(pooled_mse) < 0):
                        raise ValueError(f"Invalid fold metrics in completed checkpoint entry: {key}")
                    pooled_from_folds = float(np.average(fold_mse, weights=fold_counts))
                    if not math.isclose(float(pooled_mse), pooled_from_folds,
                                        rel_tol=1e-9, abs_tol=1e-15):
                        raise ValueError(f"Inconsistent pooled MSE in completed checkpoint entry: {key}")

                def fail_if_fit(*_args, **_kwargs):
                    raise RuntimeError(f"Cache miss during read-only replay: {key}")

                result = select_features(
                    folds, columns, config=config, fit_fn=fail_if_fit,
                    feature_order=(lambda feature_id: int(feature_id.removeprefix("lag_")))
                    if mode == "lag_only" else None,
                    cached_evaluations=cached, parallel_workers=1)
                if result["set_count"] != len(cached):
                    raise ValueError(f"Incomplete checkpoint replay for {key}.")
                selections.append({"symbol": symbol, "mode": mode,
                                   "features": result["selected_features"],
                                   "pooled_validation_mse": result["selected_pooled_mse"],
                                   "fold_validation_mse": result["selected_fold_mse"],
                                   "subset_count": result["set_count"]})
        return {"status": "in_progress", "run_id": marker["run_id"],
                "fingerprint": fingerprint, "data_mode": data_mode,
                "point_in_time_validated": data_mode == "verified_point_in_time",
                "selections": selections}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError,
            json.JSONDecodeError) as exc:
        return {"status": "unavailable", "reason": f"Partial SFFS selections withheld: {exc}"}


def _load_verified_extended_artifacts(mlp_data_dir, pointer_report):
    """Verify report pointers, archived report, prediction digest, and all documented groups."""
    mlp_data_dir = Path(mlp_data_dir).resolve()
    result_name = pointer_report.get("result_directory")
    if not isinstance(result_name, str) or Path(result_name).name != result_name:
        raise ValueError("Saved extended report has an unsafe result directory.")
    result_directory = (mlp_data_dir / result_name).resolve()
    if result_directory.parent != mlp_data_dir or not result_directory.is_dir():
        raise ValueError("Saved extended result directory is missing or outside the MLP data directory.")
    root_results_path = mlp_data_dir / "extended_experiment_results.json"
    latest_report_path = mlp_data_dir / "extended_experiment_report.json"
    archived_report_path = result_directory / "extended_experiment_results.json"
    if not root_results_path.is_file() or not latest_report_path.is_file() or not archived_report_path.is_file():
        raise FileNotFoundError("Saved extended pointer or archived result report is missing.")
    latest_report = json.loads(latest_report_path.read_text(encoding="utf-8"))
    root_results = json.loads(root_results_path.read_text(encoding="utf-8"))
    archived_report = json.loads(archived_report_path.read_text(encoding="utf-8"))
    if latest_report != pointer_report or root_results != pointer_report or archived_report != pointer_report:
        raise ValueError("Saved extended pointer, latest result and archived report disagree.")

    artifact = (pointer_report.get("artifacts") or {}).get("predictions")
    if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
        raise ValueError("Extended report has no prediction artifact manifest.")
    artifact_relpath = Path(artifact["path"])
    if artifact_relpath.is_absolute() or ".." in artifact_relpath.parts:
        raise ValueError("Extended prediction artifact path is unsafe.")
    predictions_path = (result_directory / artifact_relpath).resolve()
    if result_directory not in predictions_path.parents or not predictions_path.is_file():
        raise FileNotFoundError("Extended prediction artifact is missing or outside its result directory.")
    digest = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    if digest != artifact.get("sha256"):
        raise ValueError("Extended prediction artifact failed its SHA-256 integrity check.")
    predictions = pd.read_csv(predictions_path, parse_dates=["origin_date", "target_date"])
    documented_count = artifact.get("row_count")
    if isinstance(documented_count, bool) or not isinstance(documented_count, int) or documented_count != len(predictions):
        raise ValueError("Extended prediction row count does not match its artifact manifest.")
    required = {"symbol", "model", "split", "origin_date", "target_date", "actual_target",
                "predicted_target", "baseline_prediction"}
    if not required.issubset(predictions.columns):
        raise ValueError("Extended predictions are missing required model, split, or target columns.")
    if predictions[list(required)].isna().any().any():
        raise ValueError("Extended predictions contain missing required values.")
    if (set(predictions["symbol"]) != set(SYMBOLS)
            or set(predictions["model"]) != {"extended", "lag_only"}
            or set(predictions["split"]) != {"train", "test"}):
        raise ValueError("Saved extended predictions do not contain both complete model runs.")
    if predictions.duplicated(["symbol", "model", "split", "origin_date"]).any():
        raise ValueError("Extended predictions contain duplicate symbol/model/split origins.")

    expected_groups = {}
    symbols = pointer_report.get("symbols", {})
    for symbol in SYMBOLS:
        sample = symbols[symbol].get("sample", {})
        development_count, test_count = sample.get("development"), sample.get("test")
        for split, expected in (("train", development_count), ("test", test_count)):
            if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
                raise ValueError(f"Extended report has no positive documented {split} count for {symbol}.")
            for model in ("extended", "lag_only"):
                expected_groups[(symbol, model, split)] = expected
        for model in ("extended", "lag_only"):
            train_metrics = symbols[symbol].get(f"{model}_in_sample_metrics", {})
            test_metrics = symbols[symbol].get(f"{model}_test_metrics", {})
            if train_metrics.get("count") != development_count or test_metrics.get("count") != test_count:
                raise ValueError(f"Extended metric counts disagree with documented samples for {symbol}/{model}.")
        if symbols[symbol].get("zero_baseline_test_metrics", {}).get("count") != test_count:
            raise ValueError(f"Extended baseline count disagrees with documented test sample for {symbol}.")
    observed_groups = predictions.groupby(["symbol", "model", "split"], dropna=False).size().to_dict()
    if observed_groups != expected_groups:
        raise ValueError("Extended predictions are missing or have extra ETF/model/split observations.")
    return result_directory, predictions


def run_extended_full_experiment(study, progress=print, **kwargs):
    """Run extended SFFS from one immutable paired Yahoo snapshot archive."""
    from .mlp.pipeline import run_extended_experiment
    from .mlp.snapshot import fetch_paired_snapshot, expected_sessions as mlp_expected_sessions

    mlp_data_dir = Path(study["mlp_data_dir"]).resolve()
    keys = kwargs.setdefault("trusted_public_keys", trusted_point_in_time_keys())
    status_path = mlp_data_dir / "extended_run_status.json"
    resume_pair = None
    if kwargs.get("resume", True) and status_path.is_file():
        previous = json.loads(status_path.read_text(encoding="utf-8"))
        if previous.get("status") in {"in_progress", "incomplete"} and previous.get("snapshot_dir"):
            prior_path = Path(previous["snapshot_dir"])
            if "paired_snapshots" in prior_path.parts:
                resume_pair, _ = _paired_snapshot_directory(
                    mlp_data_dir, previous["snapshot_dir"])
    if resume_pair is None:
        explicit_dir = kwargs.pop("snapshot_dir", None)
        if explicit_dir is not None:
            resume_pair, _ = _paired_snapshot_directory(mlp_data_dir, explicit_dir)
    if resume_pair is None:
        resume_pair = _latest_paired_snapshot_directory(mlp_data_dir)
    if resume_pair is None:
        sessions = mlp_expected_sessions(HISTORY_START, HISTORY_END)
        _, _, pair_report = fetch_paired_snapshot(
            output_dir=mlp_data_dir, sessions=sessions,
            trusted_public_keys=keys)
        resume_pair, _ = _paired_snapshot_directory(
            mlp_data_dir, pair_report["directory"], expected_pair_id=pair_report["pair_id"])
    else:
        kwargs.pop("snapshot_dir", None)
    report, predictions, result_directory = run_extended_experiment(
        snapshot_dir=resume_pair, output_root=mlp_data_dir,
        progress=progress, **kwargs)
    validate_completed_experiment(report, extended=True)
    return report, predictions, result_directory


def trusted_point_in_time_keys():
    """Load trusted signing keys from ETF_POINT_IN_TIME_PUBLIC_KEYS JSON."""
    raw = os.environ.get("ETF_POINT_IN_TIME_PUBLIC_KEYS")
    if not raw:
        return {}
    try:
        keys = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("ETF_POINT_IN_TIME_PUBLIC_KEYS must contain a JSON object of key IDs to PEM values.") from error
    if not isinstance(keys, dict) or not keys or any(not isinstance(key, str) or not isinstance(value, str)
                                                      for key, value in keys.items()):
        raise ValueError("ETF_POINT_IN_TIME_PUBLIC_KEYS must be a non-empty JSON object of key IDs to PEM values.")
    return keys


def validate_completed_experiment(report, *, extended=False):
    """Fail closed on partial results and distinguish PIT evidence from exploration."""
    if report.get("status") != "complete":
        raise ValueError("Saved MLP run is incomplete; refusing to present partial results.")
    if not extended:
        return True
    if report.get("return_definition") != RETURN_DEFINITION:
        raise ValueError("Extended experiment uses a missing or unsupported return definition.")
    data_mode = report.get("data_mode")
    evidence = report.get("point_in_time_evidence") or {}
    if data_mode == "verified_point_in_time":
        close_evidence = evidence.get("close", {})
        if (report.get("point_in_time_validated") is not True
                or close_evidence.get("verified") is not True
                or close_evidence.get("status") != "verified"):
            raise ValueError("Extended experiment claims verified PIT mode without verified close evidence.")
    elif data_mode == "exploratory_unverified":
        if (report.get("point_in_time_validated") is not False
                or not isinstance(report.get("point_in_time_limitation"), str)
                or not report["point_in_time_limitation"].strip()):
            raise ValueError("Exploratory results must state that point-in-time availability is unverified.")
        # A source can carry valid evidence independently even when the overall
        # run is exploratory (for example, verified close plus unsigned OHLC).
        # Only the global point-in-time claim is prohibited in this mode.
    else:
        raise ValueError("Extended experiment has no recognized point-in-time data mode.")
    symbols = report.get("symbols")
    if not isinstance(symbols, dict) or set(symbols) != set(SYMBOLS):
        raise ValueError("Extended experiment does not contain completed results for all five ETFs.")
    selection_fits = 0
    for symbol in SYMBOLS:
        entry = symbols[symbol]
        for key in ("extended_selection", "lag_only_selection"):
            selection = entry.get(key)
            if not isinstance(selection, dict):
                raise ValueError(f"Extended experiment is missing {key} for {symbol}.")
            feature_count, set_count, fit_count = (selection.get("feature_count"),
                                                    selection.get("set_count"),
                                                    selection.get("fit_count"))
            if (not isinstance(feature_count, int) or feature_count < 1
                    or not isinstance(set_count, int) or set_count < feature_count * (feature_count + 1) // 2
                    or not isinstance(fit_count, int) or fit_count != set_count * len(report.get("validation_years", VALIDATION_YEARS))
                    or len(selection.get("selected_features", [])) < 1
                    or len(selection.get("final_candidate_features", [])) != feature_count
                    or len(selection.get("steps", [])) < feature_count):
                raise ValueError(f"Extended experiment has an incomplete {key} search for {symbol}.")
            selection_fits += fit_count
        for key in ("extended_test_metrics", "lag_only_test_metrics", "zero_baseline_test_metrics"):
            if not isinstance(entry.get(key), dict) or not entry[key].get("count", 0):
                raise ValueError(f"Extended experiment is missing {key} for {symbol}.")
    if report.get("total_selection_fit_count") != selection_fits:
        raise ValueError("Extended experiment selection fit total does not match ETF results.")
    if report.get("final_fit_count") != len(SYMBOLS) * 2:
        raise ValueError("Extended experiment is missing final fits for one or more ETF models.")
    return True


def make_forecast_observations(snapshot_wide):
    """Build trailing compounded-return features and a forward compounded-return target."""
    if snapshot_wide.isna().any().any() or list(snapshot_wide.columns) != list(SYMBOLS):
        raise ValueError("Forecast input must contain all aligned, complete ETF price series.")
    dates = list(snapshot_wide.index); rows, dropped = [], []
    for symbol in SYMBOLS:
        values = snapshot_wide[symbol].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid price for {symbol}.")
        for origin_idx, origin in enumerate(dates):
            if origin_idx < LAG_COUNT:
                dropped.append({"symbol": symbol, "origin_date": origin, "reason": "insufficient_lag_history"}); continue
            target_idx = origin_idx + HORIZON
            if target_idx >= len(dates):
                dropped.append({"symbol": symbol, "origin_date": origin, "reason": "future_target_unavailable"}); continue
            target_date = dates[target_idx]
            row = {"symbol": symbol, "origin_date": origin, "target_date": target_date,
                   "target": values[target_idx] / values[origin_idx] - 1}
            for lag in range(1, LAG_COUNT + 1):
                row[f"lag_{lag}"] = values[origin_idx] / values[origin_idx-lag] - 1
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
    with capture_convergence_warnings() as messages:
        model.fit(features, target)
    return model, messages


def _fit_study_model(features, target, _config):
    """Picklable adapter used by the process-parallel SFFS workers."""
    return fit_mlp(features, target)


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


def sffs_select(folds, lag_columns=LAG_COLUMNS, tie_tolerance=SELECTION_TIE_TOLERANCE, progress=None,
                cached_evaluations=None, checkpoint=None):
    """Use shared SFFS implementation with this study's fixed MLP settings."""
    config = MLPConfig(**MODEL_SETTINGS, selection_tie_tolerance=tie_tolerance)
    return select_lags(folds, config=config, fit_fn=_fit_study_model,
                       progress=progress, feature_names=lag_columns,
                       cached_evaluations=cached_evaluations, checkpoint=checkpoint)


def calculate_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    r2 = float(r2_score(actual, predicted)) if len(actual) >= 2 and not np.all(actual == actual[0]) else None
    return {"count": len(actual), "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))), "r2": r2,
            "r2_unavailable_reason": None if r2 is not None else "R² undefined for fewer than two or constant targets"}


def run_full_experiment(study, observations, folds_for_symbols):
    """Run SFFS and final fits, checkpointing subsets and completed ETFs atomically."""
    mlp_data_dir, symbols = study["mlp_data_dir"], SYMBOLS
    mlp_report, version_dir = study["mlp_snapshot_report"], study["version_dir"]
    provenance, eda_long = study["provenance"], study["eda_long"]
    source_snapshot_bytes = (version_dir / "historical_snapshot.csv").read_bytes()
    snapshot_digest = hashlib.sha256(source_snapshot_bytes).hexdigest()
    if snapshot_digest != mlp_report.get("snapshot_sha256"):
        raise ValueError("MLP source snapshot failed SHA-256 validation before SFFS.")
    resume_output = study.get("resume_output_directory")
    if resume_output:
        output, run_id = Path(resume_output), study["resume_run_id"]
        # Reuse the already validated archived bytes. Re-serializing a parsed
        # float panel can change CSV formatting and falsely invalidate a
        # checkpoint that was created from the original serialization.
        eda_bytes = (output / "eda_snapshot.csv").read_bytes()
        eda_digest = hashlib.sha256(eda_bytes).hexdigest()
        if eda_digest != study.get("resume_eda_snapshot_sha256", eda_digest):
            raise ValueError("SFFS resume EDA snapshot failed SHA-256 validation before training.")
    else:
        eda_bytes = eda_long.to_csv(index=False, date_format="%Y-%m-%d").encode()
        eda_digest = hashlib.sha256(eda_bytes).hexdigest()
        run_id = str(uuid.uuid4())
        output = mlp_data_dir / f"sffs_experiment-{run_id}"
        output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output / "historical_snapshot.csv").write_bytes(source_snapshot_bytes)
    (output / "snapshot_report.json").write_text(json.dumps(mlp_report, indent=2) + "\n", encoding="utf-8")
    (output / "eda_snapshot.csv").write_bytes(eda_bytes)
    (output / "eda_report.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n", encoding="utf-8")

    run_identity = {"schema_version": 1, "status": "in_progress", "run_id": run_id,
        "result_directory": output.name, "selection_method": SELECTION_METHOD,
        "selection_feature_count": LAG_COUNT, "snapshot_id": mlp_report["snapshot_id"],
        "mlp_snapshot_sha256": snapshot_digest, "eda_run_id": provenance["run_id"],
        "eda_snapshot_sha256": eda_digest, "configuration": MLPConfig(**MODEL_SETTINGS).as_dict()}
    in_progress_path = mlp_data_dir / "sffs_in_progress.json"
    _atomic_json_write(in_progress_path, run_identity)
    state_path = output / "run_checkpoint.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        identity_keys = ("run_id", "snapshot_id", "mlp_snapshot_sha256", "eda_run_id",
                         "selection_method", "configuration")
        mismatched = [key for key in identity_keys if state.get(key) != run_identity.get(key)]
        if mismatched:
            raise ValueError(f"SFFS run checkpoint does not match current inputs ({mismatched[0]}).")
        if state.get("eda_snapshot_sha256") != run_identity["eda_snapshot_sha256"]:
            # An earlier interrupted resume reserialized the already validated
            # EDA CSV before checking this state file. The stable EDA run ID,
            # cached pointer hash and archived bytes were validated above; only
            # that representation hash can differ. Carry it forward before fits.
            state["eda_snapshot_sha256"] = run_identity["eda_snapshot_sha256"]
            _atomic_json_write(state_path, state)
    else:
        state = {**run_identity, "completed_symbols": [], "symbols": {},
                 "started_at_utc": datetime.now(timezone.utc).isoformat()}
        _atomic_json_write(state_path, state)

    symbol_results = dict(state.get("symbols", {}))
    prediction_frames = []
    for symbol in symbols:
        symbol_prediction_path = output / f"predictions_{symbol}.csv"
        if symbol in state.get("completed_symbols", []):
            if not symbol_prediction_path.is_file() or not (output / "models" / f"{symbol}.joblib").is_file():
                raise FileNotFoundError(f"Completed SFFS checkpoint for {symbol} is missing a prediction or model artifact.")
            prediction_frames.append(pd.read_csv(symbol_prediction_path, parse_dates=["origin_date", "target_date"]))
            print(f"[{symbol}] resumed completed ETF from checkpoint", flush=True)
            continue

        folds = folds_for_symbols[symbol]
        fold_signature = hashlib.sha256(json.dumps([fold["metadata"] for fold in folds], sort_keys=True).encode()).hexdigest()
        checkpoint_path = output / "checkpoints" / f"{symbol}.json"
        cached_evaluations = []
        if checkpoint_path.is_file():
            checkpoint_data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            for key, value in {"run_id": run_id, "symbol": symbol, "snapshot_id": mlp_report["snapshot_id"],
                               "eda_run_id": provenance["run_id"], "fold_signature": fold_signature,
                               "configuration": run_identity["configuration"]}.items():
                if checkpoint_data.get(key) != value:
                    raise ValueError(f"SFFS candidate checkpoint for {symbol} does not match current inputs ({key}).")
            cached_evaluations = checkpoint_data.get("evaluations", [])
            print(f"[{symbol}] resuming {len(cached_evaluations)} evaluated subsets", flush=True)

        def save_candidate_checkpoint(evaluations):
            _atomic_json_write(checkpoint_path, {"run_id": run_id, "symbol": symbol,
                "snapshot_id": mlp_report["snapshot_id"], "eda_run_id": provenance["run_id"],
                "fold_signature": fold_signature, "configuration": run_identity["configuration"],
                "evaluations": evaluations})

        print(f"[{symbol}] starting SFFS with {LAG_COUNT} candidate lags", flush=True)
        selection = sffs_select(folds, progress=lambda done, total, fit_count:
            print(f"[{symbol}] {done} unique subsets evaluated; {fit_count} fold fits", flush=True),
            cached_evaluations=cached_evaluations, checkpoint=save_candidate_checkpoint)
        minimum_expected_subsets = len(LAG_COLUMNS) * (len(LAG_COLUMNS) + 1) // 2
        if selection["set_count"] < minimum_expected_subsets or selection["feature_count"] != LAG_COUNT:
            raise AssertionError(f"Incomplete SFFS search for {symbol}: {selection['set_count']} unique subsets.")
        rows = observations.loc[(observations.symbol == symbol) & (observations.split == "development")].copy()
        test = observations.loc[(observations.symbol == symbol) & (observations.split == "test")].copy()
        features = [f"lag_{lag}" for lag in selection["selected_lags"]]
        final_model, final_warnings = fit_mlp(rows[features], rows.target.to_numpy(dtype=float))
        train_prediction, test_prediction = final_model.predict(rows[features]), final_model.predict(test[features])
        train_table = rows[["symbol", "origin_date", "target_date", "target"]].copy()
        train_table["split"] = "train"; train_table["actual_target"] = train_table.target
        train_table["predicted_target"] = train_prediction; train_table["baseline_prediction"] = 0.0
        test_table = test[["symbol", "origin_date", "target_date", "target"]].copy()
        test_table["split"] = "test"; test_table["actual_target"] = test_table.target
        test_table["predicted_target"] = test_prediction; test_table["baseline_prediction"] = 0.0
        symbol_predictions = pd.concat([train_table, test_table], ignore_index=True)
        symbol_predictions.to_csv(symbol_prediction_path, index=False)
        prediction_frames.append(symbol_predictions)
        symbol_results[symbol] = {"selection": selection,
            "training": {"selected_lags": selection["selected_lags"], "training_observations": len(rows)},
            "in_sample_metrics": calculate_metrics(rows.target, train_prediction),
            "test_metrics": calculate_metrics(test.target, test_prediction),
            "zero_baseline_test_metrics": calculate_metrics(test.target, np.zeros(len(test))),
            "final_convergence_warnings": final_warnings, "test_observations": len(test)}
        joblib.dump(final_model, output / "models" / f"{symbol}.joblib")
        _atomic_json_write(output / f"{symbol}_selection.json", selection)
        state["symbols"] = symbol_results
        state["completed_symbols"] = [*state.get("completed_symbols", []), symbol]
        state["selection_fit_count"] = sum(item["selection"]["fit_count"] for item in symbol_results.values())
        _atomic_json_write(state_path, state)
        print(f"[{symbol}] completed SFFS: {selection['set_count']} subsets, {selection['fit_count']} fold fits; selected {selection['selected_lags']}", flush=True)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    selection_fit_count = sum(item["selection"]["fit_count"] for item in symbol_results.values())
    finished_at = datetime.now(timezone.utc)
    started_at = datetime.fromisoformat(state["started_at_utc"])
    report = {"run_id": run_id, "status": "complete", "finished_at_utc": finished_at.isoformat(),
        "elapsed_seconds": max(0.0, (finished_at - started_at).total_seconds()), "snapshot_id": mlp_report["snapshot_id"],
        "eda_run_id": provenance["run_id"], "selection_fit_count": selection_fit_count,
        "selection_method": SELECTION_METHOD, "selection_feature_count": LAG_COUNT,
        "selection_subset_count_by_symbol": {symbol: symbol_results[symbol]["selection"]["set_count"] for symbol in symbols},
        "selection_subset_count_by_symbol": {symbol: symbol_results[symbol]["selection"]["set_count"] for symbol in symbols},
        "final_fit_count": len(symbols), "total_mlp_fit_count": selection_fit_count + len(symbols),
        "symbols": symbol_results, "result_directory": output.name, "configuration": MODEL_SETTINGS}
    report["snapshot_archive"] = {"path": "historical_snapshot.csv", "snapshot_id": mlp_report["snapshot_id"],
        "sha256": snapshot_digest}
    _atomic_json_write(output / "experiment_results.json", report)
    _atomic_json_write(output / "experiment_report.json", report)
    (mlp_data_dir / "historical_snapshot.csv").write_bytes(source_snapshot_bytes)
    _atomic_json_write(mlp_data_dir / "snapshot_report.json", mlp_report)
    study_pointer = {"study_run_id": run_id, "eda_run_id": provenance["run_id"],
        "eda_snapshot_path": str((output / "eda_snapshot.csv").relative_to(mlp_data_dir)),
        "eda_snapshot_sha256": eda_digest,
        "eda_report_path": str((output / "eda_report.json").relative_to(mlp_data_dir)),
        "mlp_snapshot_id": mlp_report["snapshot_id"]}
    _atomic_json_write(mlp_data_dir / "study_latest.json", study_pointer)
    _atomic_json_write(mlp_data_dir / "experiment_report.json", report)
    state["status"] = "complete"
    _atomic_json_write(state_path, state)
    try:
        in_progress_path.unlink()
    except FileNotFoundError:
        pass
    return report, predictions, output

def selection_summary(report):
    if report.get("symbols") and all("extended_selection" in report["symbols"].get(symbol, {})
                                      for symbol in SYMBOLS):
        validate_completed_experiment(report, extended=True)
        rows, path_rows = [], []
        for symbol in SYMBOLS:
            entry = report["symbols"][symbol]
            extended = entry["extended_selection"]
            lag_only = entry["lag_only_selection"]
            rows.append({
                "symbol": symbol,
                "extended_features": extended["selected_features"],
                "extended_feature_count": len(extended["selected_features"]),
                "extended_candidate_sets": extended["set_count"],
                "extended_selection_fits": extended["fit_count"],
                "extended_validation_mse": extended["selected_pooled_mse"],
                "lag_only_features": lag_only["selected_features"],
                "lag_only_candidate_sets": lag_only["set_count"],
                "lag_only_selection_fits": lag_only["fit_count"],
                "lag_only_validation_mse": lag_only["selected_pooled_mse"],
                "extended_train_rmse": entry["extended_in_sample_metrics"]["rmse"],
                "lag_only_train_rmse": entry["lag_only_in_sample_metrics"]["rmse"],
                "extended_test_rmse": entry["extended_test_metrics"]["rmse"],
                "lag_only_test_rmse": entry["lag_only_test_metrics"]["rmse"],
                "zero_test_rmse": entry["zero_baseline_test_metrics"]["rmse"],
                "test_count": entry["extended_test_metrics"]["count"],
            })
            for label, selection in (("extended", extended), ("lag_only", lag_only)):
                for step in selection["steps"]:
                    path_rows.append({
                        "symbol": symbol, "model": label, "stage": step["stage"],
                        "forward_added_feature": step["forward_selected_added_feature"],
                        "forward_features": step["forward_selected_features"],
                        "floating_exclusions": step["conditional_exclusions"],
                        "best_features_at_forward_size": selection["final_candidate_features"][step["subset_size_after_forward"] - 1],
                        "best_mse_at_forward_size": selection["best_pooled_mse_by_size"][step["subset_size_after_forward"] - 1],
                        "forward_validation_mse": step["forward_selected_pooled_mse"],
                    })
        return pd.DataFrame(rows).set_index("symbol"), pd.DataFrame(path_rows)

    rows, path_rows = [], []
    for symbol in SYMBOLS:
        entry = report["symbols"][symbol]; selection = entry["selection"]; train = entry["in_sample_metrics"]
        rows.append({"symbol": symbol, "selected_lags": entry["training"]["selected_lags"],
            "candidate_sets": selection["set_count"], "selection_fits": selection["fit_count"],
            "selected_validation_mse": selection["selected_pooled_mse"], "train_count": train["count"],
            "train_mae": train["mae"], "train_rmse": train["rmse"], "train_r2": train["r2"],
            "final_warnings": len(entry["final_convergence_warnings"])})
        for step in selection["steps"]:
            path_rows.append({"symbol": symbol, "stage": step["stage"],
                "forward_added_lag": step["forward_selected_added_lag"],
                "forward_lags": step["forward_selected_lags"],
                "floating_exclusions": step["conditional_exclusions"],
                "best_lags_at_forward_size": selection["final_candidate_lags"][step["subset_size_after_forward"] - 1],
                "best_mse_at_forward_size": selection["best_pooled_mse_by_size"][step["subset_size_after_forward"] - 1],
                "forward_validation_mse": step["forward_selected_pooled_mse"]})
    summary = pd.DataFrame(rows).set_index("symbol")
    paths = pd.DataFrame(path_rows)
    expected_stages = sum(len(report["symbols"][symbol]["selection"]["steps"]) for symbol in SYMBOLS)
    if len(paths) != expected_stages:
        raise AssertionError(f"Expected {expected_stages} SFFS history rows, found {len(paths)}.")
    return summary, paths


def plot_training_metrics(summary):
    if {"extended_train_rmse", "lag_only_train_rmse"} <= set(summary.columns):
        ax = summary[["extended_train_rmse", "lag_only_train_rmse"]].plot(
            kind="bar", figsize=(9, 4),
            color=[FORECAST_COLORS["extended"], FORECAST_COLORS["lag_only"]],
            title="Training RMSE")
        ax.set_ylabel("RMSE (decimal-return units)"); ax.set_xlabel("ETF"); _style_figure(ax.figure, date_axes=False); plt.tight_layout()
        return ax.figure
    ax = summary[["train_rmse"]].plot(kind="bar", figsize=(9, 4), legend=False,
        color=[FORECAST_COLORS["extended"]],
        title="Training RMSE")
    ax.set_ylabel("RMSE (decimal-return units)"); ax.set_xlabel("ETF"); _style_figure(ax.figure, date_axes=False); plt.tight_layout()
    return ax.figure


def test_summary_and_figures(report, predictions):
    if report.get("symbols") and all("extended_selection" in report["symbols"].get(symbol, {})
                                      for symbol in SYMBOLS):
        validate_completed_experiment(report, extended=True)
        rows = []
        for symbol in SYMBOLS:
            entry = report["symbols"][symbol]
            extended = entry["extended_test_metrics"]
            lag_only = entry["lag_only_test_metrics"]
            zero = entry["zero_baseline_test_metrics"]
            rows.append({"symbol": symbol, "test_count": extended["count"],
                         "extended_MAE": extended["mae"], "lag_only_MAE": lag_only["mae"],
                         "zero_MAE": zero["mae"], "extended_RMSE": extended["rmse"],
                         "lag_only_RMSE": lag_only["rmse"], "zero_RMSE": zero["rmse"],
                         "extended_R2": extended.get("r2"), "lag_only_R2": lag_only.get("r2"),
                         "zero_R2": zero.get("r2")})
        summary = pd.DataFrame(rows).set_index("symbol")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        summary[["extended_MAE", "lag_only_MAE", "zero_MAE"]].plot(
            kind="bar", ax=axes[0], color=[FORECAST_COLORS["extended"],
                FORECAST_COLORS["lag_only"], FORECAST_COLORS["baseline"]],
            title="Test MAE")
        summary[["extended_RMSE", "lag_only_RMSE", "zero_RMSE"]].plot(
            kind="bar", ax=axes[1], color=[FORECAST_COLORS["extended"],
                FORECAST_COLORS["lag_only"], FORECAST_COLORS["baseline"]],
            title="Test RMSE")
        for ax in axes:
            ax.set_ylabel("25-session compounded simple return (decimal)"); ax.set_xlabel("ETF")
        _style_figure(fig, date_axes=False); fig.tight_layout()
        paths_fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 12), sharex=True)
        for ax, symbol in zip(axes, SYMBOLS):
            rows_for_symbol = predictions[(predictions.symbol == symbol) & (predictions.split == "test")]
            if "model" not in rows_for_symbol or not {"extended", "lag_only"} <= set(rows_for_symbol.model):
                raise ValueError(f"Saved predictions are missing extended or lag-only rows for {symbol}.")
            ax.plot(pd.to_datetime(rows_for_symbol.target_date), rows_for_symbol.actual_target,
                    label="Actual", linewidth=1.3, color=FORECAST_COLORS["actual"])
            for model_name, label, color in (("extended", "Extended", FORECAST_COLORS["extended"]),
                                             ("lag_only", "Lag-only", FORECAST_COLORS["lag_only"])):
                subset = rows_for_symbol[rows_for_symbol.model == model_name]
                ax.plot(pd.to_datetime(subset.target_date), subset.predicted_target,
                        label=label, linewidth=1, color=color)
            ax.axhline(0, color=FORECAST_COLORS["baseline"], linewidth=.75, linestyle="--", label="Zero baseline")
            ax.set_ylabel(f"{symbol}\nCompounded simple return (decimal)")
        axes[0].legend(ncol=4); axes[-1].set_xlabel("Target date")
        paths_fig.suptitle("Target Returns")
        _style_figure(paths_fig); paths_fig.tight_layout(rect=(0, 0, 1, .97))
        return summary, [fig, paths_fig]

    rows = []
    for symbol in SYMBOLS:
        entry = report["symbols"][symbol]; mlp = entry["test_metrics"]; zero = entry["zero_baseline_test_metrics"]
        rows.append({"symbol": symbol, "test_count": mlp["count"], "MLP_MAE": mlp["mae"],
            "zero_MAE": zero["mae"], "MLP_RMSE": mlp["rmse"], "zero_RMSE": zero["rmse"],
            "MLP_R2": mlp["r2"], "zero_R2": zero["r2"]})
    summary = pd.DataFrame(rows).set_index("symbol")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    summary[["MLP_MAE", "zero_MAE"]].plot(kind="bar", ax=axes[0],
        color=[FORECAST_COLORS["extended"], FORECAST_COLORS["baseline"]], title="Test MAE")
    summary[["MLP_RMSE", "zero_RMSE"]].plot(kind="bar", ax=axes[1],
        color=[FORECAST_COLORS["extended"], FORECAST_COLORS["baseline"]], title="Test RMSE")
    for ax in axes: ax.set_ylabel("25-session compounded simple return (decimal)"); ax.set_xlabel("ETF")
    _style_figure(fig, date_axes=False); fig.tight_layout()
    paths_fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(12, 12), sharex=True)
    for ax, symbol in zip(axes, SYMBOLS):
        rows = predictions[(predictions.symbol == symbol) & (predictions.split == "test")]
        ax.plot(pd.to_datetime(rows.target_date), rows.actual_target, label="Actual", linewidth=1.3, color=FORECAST_COLORS["actual"])
        ax.plot(pd.to_datetime(rows.target_date), rows.predicted_target, label="MLP", linewidth=1, color=FORECAST_COLORS["extended"])
        ax.axhline(0, color=FORECAST_COLORS["baseline"], linewidth=.75, linestyle="--", label="Zero baseline")
        ax.set_ylabel(f"{symbol}\nCompounded simple return (decimal)")
    axes[0].legend(ncol=3); axes[-1].set_xlabel("Target date")
    paths_fig.suptitle("Target Returns")
    _style_figure(paths_fig); paths_fig.tight_layout(rect=(0, 0, 1, .97))
    return summary, [fig, paths_fig]


def interpret_results(test_summary, report, eda_provenance, mlp_report, price_comparison):
    if "extended_MAE" in test_summary.columns:
        lines = ["### Saved forecast results"]
        for symbol, row in test_summary.iterrows():
            lines.append(f"- **{symbol}:** MAE extended {row['extended_MAE']:.5f}, lag-only "
                         f"{row['lag_only_MAE']:.5f}, zero {row['zero_MAE']:.5f}; RMSE extended "
                         f"{row['extended_RMSE']:.5f}, lag-only {row['lag_only_RMSE']:.5f}, "
                         f"zero {row['zero_RMSE']:.5f}.")
        warning_count = 0
        for entry in report["symbols"].values():
            warning_count += int(entry["extended_selection"].get("convergence_warning_fit_count", 0))
            warning_count += int(entry["lag_only_selection"].get("convergence_warning_fit_count", 0))
        lines.extend(["", "### Saved run and point-in-time provenance",
            f"Run `{report['run_id']}` completed at {report['finished_at_utc']} in "
            f"{float(report['elapsed_seconds']):.1f} seconds, with {report['total_selection_fit_count']} "
            f"selection fits, {report['final_fit_count']} final fits and {warning_count} selection-warning fits."])
        if report.get("data_mode") == "verified_point_in_time":
            evidence = report.get("point_in_time_evidence", {})
            close = evidence.get("close", {})
            ohlc = evidence.get("ohlc", {})
            source_line = (f"Verified point-in-time evidence: close `{close.get('source_id', 'verified')}`")
            if ohlc.get("verified") is True:
                source_line += f"; OHLC `{ohlc.get('source_id', 'verified')}`"
            else:
                source_line += "; OHLC evidence unavailable or unverified"
            lines.append(source_line + ".")
        else:
            lines.append(f"**Exploratory only; not point-in-time validated.** {report['point_in_time_limitation']}")
        lines.extend([
            f"EDA sample `{eda_provenance.get('run_id')}` and forecast snapshot `{mlp_report['snapshot_id']}`; "
            f"sources: {eda_provenance['source']} and {mlp_report['source']}."])
        limitation_note = ("historical adjusted prices; evidence is limited to the verified signed snapshots."
                           if report.get("data_mode") == "verified_point_in_time"
                           else "historical adjusted prices; Yahoo historical data does not establish when each value first became available.")
        lines.append(f"Across {price_comparison['overlap_count']} overlapping ETF/session prices "
            f"({price_comparison['first_overlap']} to {price_comparison['last_overlap']}), "
            f"{price_comparison['changed_count_abs_gt_tolerance']} differed by more than "
            f"{price_comparison['tolerance']:.0e}; maximum relative difference "
            f"{price_comparison['max_relative_difference']:.6%}, maximum absolute difference "
            f"{price_comparison['max_absolute_difference']:.6g} USD/share. Vendor revisions can affect {limitation_note}")
        return "\n".join(lines)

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
