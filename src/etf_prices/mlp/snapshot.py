"""Separate validated 2008–2022 historical ETF snapshot."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

import exchange_calendars as xcals
import pandas as pd
import yfinance as yf

from ..download import _close_column
from ..config import CALENDAR
from .config import OUTPUT_DIR, SNAPSHOT_START, SOURCE_END, SYMBOLS, TEST_END

SNAPSHOT_NAME = "historical_snapshot.csv"
REPORT_NAME = "snapshot_report.json"


def expected_sessions(start=SNAPSHOT_START, end=TEST_END):
    calendar = xcals.get_calendar(CALENDAR)
    return [ts.date() for ts in calendar.sessions_in_range(start.isoformat(), end.isoformat())]


def validate_snapshot(raw_by_symbol, sessions, symbols=SYMBOLS, snapshot_id="test-snapshot"):
    """Normalize provider observations to exactly one positive close per expected session."""
    expected = set(sessions)
    output = []
    issues = []
    for symbol in symbols:
        grouped = {}
        raw = raw_by_symbol.get(symbol)
        if raw is None:
            issues.append({"symbol": symbol, "category": "download_error", "message": "Source request failed"})
            raw = []
        if not raw:
            issues.append({"symbol": symbol, "category": "empty_response", "message": "No historical observations returned"})
        for item in raw:
            d = item["date"]
            if d not in expected:
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "unexpected_date", "message": "Observation is outside the expected XNYS snapshot sessions"})
                continue
            grouped.setdefault(d, []).append(item.get("adjusted_close"))
        for d in sessions:
            values = grouped.get(d, [])
            if len(values) != 1:
                if len(values) > 1:
                    issues.append({"symbol": symbol, "date": d.isoformat(), "category": "duplicate", "message": "Multiple observations for symbol/session"})
                else:
                    issues.append({"symbol": symbol, "date": d.isoformat(), "category": "missing_session", "message": "No observation for expected session"})
                continue
            try:
                value = float(values[0])
                valid = math.isfinite(value) and value > 0
            except (TypeError, ValueError):
                valid = False
                value = None
            if not valid:
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "invalid_price", "message": "Adjusted close must be finite and positive"})
                continue
            output.append({"snapshot_id": snapshot_id, "date": d, "symbol": symbol, "adjusted_close": value})
    return pd.DataFrame(output, columns=["snapshot_id", "date", "symbol", "adjusted_close"]), issues


def _download_history(symbols):
    result = {}
    issues = []
    for symbol in symbols:
        try:
            frame = yf.download(
                symbol, start=SNAPSHOT_START.isoformat(), end=SOURCE_END.isoformat(),
                interval="1d", auto_adjust=True, keepna=True,
                multi_level_index=False, progress=False, threads=False,
            )
        except Exception as exc:
            result[symbol] = None
            issues.append({"symbol": symbol, "category": "download_error", "message": f"{type(exc).__name__}: {exc}"})
            continue
        close = _close_column(frame, symbol)
        if close is None:
            result[symbol] = []
            continue
        values = []
        for index, value in close.items():
            timestamp = pd.Timestamp(index)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_localize(None)
            values.append({"date": timestamp.date(), "adjusted_close": value})
        result[symbol] = values
    return result, issues


def compare_existing_test(snapshot, test_csv="data/test/etf_adjusted_close.csv"):
    """Report observed source revisions versus the earlier separate sample; never alter it."""
    path = Path(test_csv)
    if not path.is_file():
        return {"status": "unavailable", "reason": f"Existing test CSV not found: {path}"}
    baseline = pd.read_csv(path, parse_dates=["date"])
    if "adjusted_close" not in baseline.columns:
        return {"status": "unavailable", "reason": "Existing test CSV has no adjusted_close column"}
    current = snapshot.copy()
    current["date"] = pd.to_datetime(current["date"])
    merged = baseline.merge(current, on=["date", "symbol"], suffixes=("_existing", "_new"), how="inner")
    if merged.empty:
        return {"status": "unavailable", "reason": "No overlapping symbol/date observations"}
    delta = (merged["adjusted_close_existing"] - merged["adjusted_close_new"]).abs()
    relative = delta / merged["adjusted_close_existing"].abs()
    changed = delta > 1e-8
    return {
        "status": "compared",
        "overlap_count": int(len(merged)),
        "changed_count_abs_gt_1e-8": int(changed.sum()),
        "max_absolute_difference": float(delta.max()),
        "max_relative_difference": float(relative.max()),
        "earliest_overlap": merged["date"].min().date().isoformat(),
        "latest_overlap": merged["date"].max().date().isoformat(),
        "note": "Differences can reflect later source revisions; the existing test files were read only.",
    }


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, default=str)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise


def _atomic_snapshot(path, snapshot):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        serial = snapshot.copy()
        serial["date"] = pd.to_datetime(serial["date"]).dt.strftime("%Y-%m-%d")
        serial.to_csv(temp, index=False)
        with open(temp, "rb") as file:
            os.fsync(file.fileno())
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise


def fetch_snapshot(output_dir=OUTPUT_DIR, test_csv="data/test/etf_adjusted_close.csv"):
    """Fetch, validate and publish a new snapshot without touching the old test sample."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    report_path = output_dir / REPORT_NAME
    marker = {
        "snapshot_id": run_id, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance via yfinance", "source_version": yf.__version__,
        "price_convention": "auto_adjust=True; adjusted close", "start_date": SNAPSHOT_START.isoformat(),
        "end_date": TEST_END.isoformat(), "source_end_exclusive": SOURCE_END.isoformat(),
        "symbols": list(SYMBOLS), "quality_status": "in_progress", "comparison": None,
    }
    _atomic_json(report_path, marker)
    raw, download_issues = _download_history(SYMBOLS)
    sessions = expected_sessions()
    snapshot, issues = validate_snapshot(raw, sessions, SYMBOLS, run_id)
    issues.extend(download_issues)
    comparison = compare_existing_test(snapshot, test_csv)
    report = {**marker, "quality_status": "complete" if not issues else "incomplete",
              "session_count": len(sessions), "row_count": len(snapshot),
              "issues": issues, "comparison": comparison}
    if issues:
        _atomic_json(report_path, report)
        raise ValueError(f"Historical snapshot is incomplete: {len(issues)} issues; see {report_path}")
    # Preserve every validated retrieval under its immutable ID. The root-level
    # files remain a convenient latest-snapshot alias for existing callers.
    versioned_dir = output_dir / "snapshots" / run_id
    versioned_dir.mkdir(parents=True, exist_ok=False)
    versioned_csv = versioned_dir / SNAPSHOT_NAME
    _atomic_snapshot(versioned_csv, snapshot)
    report["versioned_directory"] = str(versioned_dir.relative_to(output_dir))
    report["snapshot_sha256"] = hashlib.sha256(versioned_csv.read_bytes()).hexdigest()
    _atomic_json(versioned_dir / REPORT_NAME, report)
    _atomic_snapshot(output_dir / SNAPSHOT_NAME, snapshot)
    _atomic_json(report_path, report)
    return snapshot, report


def load_snapshot(output_dir=OUTPUT_DIR, sessions=None):
    output_dir = Path(output_dir)
    report = json.loads((output_dir / REPORT_NAME).read_text(encoding="utf-8"))
    if report.get("quality_status") != "complete":
        raise ValueError("Historical MLP snapshot is not complete")
    referenced_snapshot = (output_dir / report["versioned_directory"] / SNAPSHOT_NAME
                           if report.get("versioned_directory") else None)
    snapshot_path = referenced_snapshot if referenced_snapshot and referenced_snapshot.is_file() else output_dir / SNAPSHOT_NAME
    raw_bytes = snapshot_path.read_bytes()
    if report.get("snapshot_sha256") and hashlib.sha256(raw_bytes).hexdigest() != report["snapshot_sha256"]:
        raise ValueError("Historical MLP snapshot hash does not match its report")
    snapshot = pd.read_csv(snapshot_path, parse_dates=["date"])
    if snapshot["snapshot_id"].nunique() != 1 or snapshot["snapshot_id"].iloc[0] != report.get("snapshot_id"):
        raise ValueError("Snapshot CSV and report IDs do not match")
    expected = sessions if sessions is not None else expected_sessions()
    expected_pairs = {(symbol, d) for symbol in SYMBOLS for d in expected}
    actual_pairs = set(zip(snapshot["symbol"], snapshot["date"].dt.date))
    if snapshot.duplicated(["symbol", "date"]).any() or actual_pairs != expected_pairs:
        raise ValueError("Snapshot does not contain exactly one row per expected ETF session")
    prices = snapshot["adjusted_close"].to_numpy(dtype=float)
    if not all(math.isfinite(x) and x > 0 for x in prices):
        raise ValueError("Snapshot contains non-finite or non-positive prices")
    return snapshot, report
