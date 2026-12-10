"""Validated input loading and aligned log-return transformations."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import END_DATE, FUNDS, START_DATE
from .output import read_complete_sample


def resolve_project_root(start_dir=None):
    """Find the repository from the current/notebook working directory or a child path."""
    start = Path(start_dir or Path.cwd()).resolve()
    candidates = [start, *start.parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() and (candidate / "data/test").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find project root above working directory {start}")


def resolve_input_paths(start_dir=None):
    root = resolve_project_root(start_dir)
    csv_path = root / "data/test/etf_adjusted_close.csv"
    report_path = root / "data/test/etf_collection_report.json"
    if not csv_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"ETF sample files are missing under {root / 'data/test'}")
    return root, csv_path, report_path


def load_sample(data_dir=None):
    if data_dir is None:
        _, csv_path, _ = resolve_input_paths()
        data_dir = csv_path.parent
    rows, report = read_complete_sample(data_dir)
    if report.get("status") != "complete":
        raise ValueError("ETF sample report must have status=complete")
    if report.get("sample_role") != "test":
        raise ValueError("Input is not designated as the test sample")
    if report.get("requested_interval") != {"start": START_DATE.isoformat(), "end_inclusive": END_DATE.isoformat()}:
        raise ValueError("Input report interval does not match the requested test sample")
    if report.get("source") != "Yahoo Finance via yfinance" or not report.get("retrieved_at_utc"):
        raise ValueError("Input report is missing expected source provenance")
    if report.get("adjustment_convention") != "auto_adjust=True; adjusted close":
        raise ValueError("Input does not use the required adjusted-close convention")
    frame = pd.DataFrame(rows)
    required_symbols = list(FUNDS)
    if set(frame["symbol"]) != set(required_symbols):
        raise ValueError(f"Input must contain exactly these ETFs: {required_symbols}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["adjusted_close"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
    if frame["date"].isna().any() or frame["adjusted_close"].isna().any():
        raise ValueError("Input has a missing or invalid date/adjusted close")
    if not np.isfinite(frame["adjusted_close"]).all() or (frame["adjusted_close"] <= 0).any():
        raise ValueError("Input prices must be finite and positive")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Input has duplicate ETF/date observations")
    if frame["date"].min().date().isoformat() < START_DATE.isoformat() or frame["date"].max().date().isoformat() > END_DATE.isoformat():
        raise ValueError("Input dates are outside the requested interval")
    prices = frame.pivot(index="date", columns="symbol", values="adjusted_close").sort_index()
    prices = prices.reindex(columns=required_symbols)
    if prices.isna().any().any():
        raise ValueError("Input has missing ETF prices; no returns will be calculated")
    if len(prices.index) < 2:
        raise ValueError("At least two common price dates are required")
    return prices, report


def calculate_log_returns(prices):
    """Compute aligned close-to-close log returns with no gap filling."""
    expected = list(FUNDS)
    if list(prices.columns) != expected:
        raise ValueError(f"Price columns must be ordered as {expected}")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Price dates must be unique and strictly increasing")
    if len(prices.index) < 2:
        raise ValueError("At least two price dates are required for returns")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite and positive")
    returns = np.log(prices / prices.shift(1)).iloc[1:]
    if returns.isna().any().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns contain gaps or invalid values")
    returns.index.name = "date"
    return returns
