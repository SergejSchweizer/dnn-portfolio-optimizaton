"""Separate validated 2008–2022 historical ETF snapshot."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import base64
import subprocess
import tempfile
import uuid

import exchange_calendars as xcals
import numpy as np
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


def validate_ohlc_snapshot(raw_by_symbol, sessions, symbols=SYMBOLS, snapshot_id="test-snapshot",
                           close_snapshot=None):
    """Normalize adjusted OHLC rows, retaining missing sessions as exclusions.

    Invalid/missing OHLC does not invalidate an otherwise usable close-only
    history. When `close_snapshot` is supplied, OHLC Close must match that
    snapshot's adjusted close within a small serialization tolerance.
    """
    expected = set(sessions)
    close_by_pair = {}
    if close_snapshot is not None:
        required = {"symbol", "date", "adjusted_close"}
        if not required.issubset(close_snapshot.columns):
            raise ValueError(f"close_snapshot missing columns: {sorted(required - set(close_snapshot.columns))}")
        for row in close_snapshot.itertuples(index=False):
            close_by_pair[(row.symbol, pd.Timestamp(row.date).date())] = float(row.adjusted_close)
    output, issues = [], []
    fields = ("adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close")
    for symbol in symbols:
        grouped = {}
        raw = raw_by_symbol.get(symbol)
        if raw is None:
            issues.append({"symbol": symbol, "category": "ohlc_download_error", "message": "OHLC source request failed"})
            raw = []
        if not raw:
            issues.append({"symbol": symbol, "category": "ohlc_empty_response", "message": "No OHLC observations returned"})
        for item in raw:
            day = pd.Timestamp(item["date"]).date()
            if day not in expected:
                issues.append({"symbol": symbol, "date": day.isoformat(), "category": "ohlc_unexpected_date", "message": "OHLC observation is outside expected sessions"})
                continue
            grouped.setdefault(day, []).append(item)
        for day in sessions:
            values = grouped.get(day, [])
            if len(values) != 1:
                category = "ohlc_duplicate" if len(values) > 1 else "ohlc_missing_session"
                issues.append({"symbol": symbol, "date": day.isoformat(), "category": category,
                               "message": "Multiple OHLC observations" if len(values) > 1 else "No OHLC observation for expected session"})
                continue
            item = values[0]
            try:
                prices = {field: float(item[field]) for field in fields}
                valid = all(math.isfinite(value) and value > 0 for value in prices.values())
                valid = valid and prices["adjusted_low"] <= min(prices["adjusted_open"], prices["adjusted_close"])
                valid = valid and max(prices["adjusted_open"], prices["adjusted_close"]) <= prices["adjusted_high"]
            except (KeyError, TypeError, ValueError):
                valid, prices = False, {}
            if not valid:
                issues.append({"symbol": symbol, "date": day.isoformat(), "category": "ohlc_invalid_values",
                               "message": "OHLC values must be finite, positive, and satisfy low ≤ open/close ≤ high"})
                continue
            reference = close_by_pair.get((symbol, day))
            if reference is not None and not math.isclose(prices["adjusted_close"], reference, rel_tol=1e-8, abs_tol=1e-10):
                issues.append({"symbol": symbol, "date": day.isoformat(), "category": "ohlc_close_mismatch",
                               "message": "OHLC Close does not match the paired adjusted-close snapshot"})
                continue
            output.append({"snapshot_id": snapshot_id, "date": day, "symbol": symbol, **prices})
    return pd.DataFrame(output, columns=["snapshot_id", "date", "symbol", *fields]), issues


def _evidence_payload(evidence):
    """Canonical signed bytes; signature is excluded from the signed object."""
    signed = {key: value for key, value in evidence.items() if key != "signature_b64"}
    return json.dumps(signed, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def verify_point_in_time_evidence(snapshot_path, evidence, trusted_public_keys):
    """Verify provider-signed, row-level historical availability evidence.

    The manifest must be signed with Ed25519 by a key explicitly trusted by
    the caller and bind the exact snapshot SHA-256 plus every symbol/session
    row to an availability timestamp no later than that session's close.
    A boolean claim or unsigned timestamp is never accepted as evidence.
    """
    if not isinstance(evidence, dict) or evidence.get("schema") != "etf-pit-evidence/v1":
        raise ValueError("Missing or unsupported point-in-time evidence manifest")
    key_id = evidence.get("key_id")
    public_key = (trusted_public_keys or {}).get(key_id)
    if not public_key:
        raise ValueError("Point-in-time evidence signing key is not trusted")
    digest = hashlib.sha256(Path(snapshot_path).read_bytes()).hexdigest()
    if evidence.get("snapshot_sha256") != digest:
        raise ValueError("Point-in-time evidence does not bind this snapshot hash")
    signature_text = evidence.get("signature_b64")
    try:
        signature = base64.b64decode(signature_text, validate=True)
    except (TypeError, ValueError):
        raise ValueError("Point-in-time evidence has an invalid signature encoding") from None
    with tempfile.TemporaryDirectory(prefix="etf-pit-verify-") as temp_dir:
        root = Path(temp_dir)
        key_path, payload_path, signature_path = root / "trusted.pem", root / "manifest.json", root / "signature.bin"
        key_path.write_text(str(public_key), encoding="utf-8")
        payload_path.write_bytes(_evidence_payload(evidence))
        signature_path.write_bytes(signature)
        try:
            result = subprocess.run(
                ["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(key_path), "-rawin",
                 "-in", str(payload_path), "-sigfile", str(signature_path)],
                check=False, capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"Cannot verify point-in-time evidence signature: {exc}") from None
    if result.returncode != 0:
        raise ValueError("Point-in-time evidence signature verification failed")
    rows = evidence.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Point-in-time evidence has no signed observation rows")
    seen = set()
    calendar = xcals.get_calendar(CALENDAR)
    for item in rows:
        try:
            symbol = item["symbol"]
            day = pd.Timestamp(item["date"]).date()
            available_at = pd.Timestamp(item["available_at_utc"])
            row_hash = item["row_sha256"]
            if available_at.tzinfo is None or len(row_hash) != 64:
                raise ValueError
            key = (symbol, day)
            deadline = calendar.session_close(pd.Timestamp(day))
            if available_at.tz_convert("UTC") > deadline.tz_convert("UTC"):
                raise ValueError
            if key in seen:
                raise ValueError
            seen.add(key)
        except (KeyError, TypeError, ValueError):
            raise ValueError("Point-in-time evidence contains an invalid, duplicate, or late row") from None
    snapshot = pd.read_csv(snapshot_path, parse_dates=["date"])
    required = {"symbol", "date"}
    if not required.issubset(snapshot.columns):
        raise ValueError("Snapshot lacks symbol/date columns required by point-in-time evidence")
    expected = set(zip(snapshot["symbol"], snapshot["date"].dt.date))
    if seen != expected:
        raise ValueError("Point-in-time evidence does not cover exactly every snapshot observation")
    indexed_rows = {(item.get("symbol"), pd.Timestamp(item.get("date")).date()): item for item in rows}
    for row in snapshot.to_dict("records"):
        key = (row["symbol"], pd.Timestamp(row["date"]).date())
        item = indexed_rows[key]
        row_digest = point_in_time_row_hash(row)
        if item["row_sha256"] != row_digest:
            raise ValueError("Point-in-time evidence row hash does not match snapshot data")
    return {"status": "verified", "verified": True, "key_id": key_id,
            "snapshot_sha256": digest, "row_count": len(rows)}


def point_in_time_row_hash(row):
    """Return canonical hash for a snapshot row, excluding its local snapshot ID."""
    row_payload = {name: (pd.Timestamp(value).date().isoformat() if name == "date" else value)
                   for name, value in row.items() if name != "snapshot_id"}
    canonical = json.dumps(row_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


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


def _download_ohlc_history(symbols):
    """Download adjusted daily OHLC fields from the same provider convention."""
    result, issues = {}, []
    for symbol in symbols:
        try:
            frame = yf.download(
                symbol, start=SNAPSHOT_START.isoformat(), end=SOURCE_END.isoformat(),
                interval="1d", auto_adjust=True, keepna=True,
                multi_level_index=False, progress=False, threads=False,
            )
        except Exception as exc:
            result[symbol] = None
            issues.append({"symbol": symbol, "category": "ohlc_download_error", "message": f"{type(exc).__name__}: {exc}"})
            continue
        def find_column(name):
            if isinstance(frame.columns, pd.MultiIndex):
                matches = [column for column in frame.columns
                           if str(column[0]).lower() == name.lower() and
                           (len(column) == 1 or str(column[-1]).upper() == symbol)]
                if not matches:
                    matches = [column for column in frame.columns
                               if str(column[-1]).lower() == name.lower() and
                               (len(column) == 1 or str(column[0]).upper() == symbol)]
                return frame[matches[0]] if matches else None
            return frame[name] if name in frame.columns else None
        columns = {name: find_column(name.title()) for name in ("open", "high", "low", "close")}
        if any(value is None for value in columns.values()):
            result[symbol] = []
            issues.append({"symbol": symbol, "category": "ohlc_missing_columns", "message": "Provider response lacks one or more OHLC columns"})
            continue
        rows = []
        for index in frame.index:
            timestamp = pd.Timestamp(index)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_localize(None)
            rows.append({"date": timestamp.date(),
                         "adjusted_open": columns["open"].loc[index],
                         "adjusted_high": columns["high"].loc[index],
                         "adjusted_low": columns["low"].loc[index],
                         "adjusted_close": columns["close"].loc[index]})
        result[symbol] = rows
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


def fetch_snapshot(output_dir=OUTPUT_DIR, test_csv="data/test/etf_adjusted_close.csv",
                   evidence=None, trusted_public_keys=None):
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
    # Yahoo Finance does not supply a trusted, signed historical availability
    # archive. Preserve fetched data for inspection but keep it ineligible for
    # training unless a separately trusted row-level attestation is provided.
    report["point_in_time_evidence"] = evidence
    report["training_eligibility"] = "blocked"
    if evidence is not None:
        try:
            report["verified_point_in_time_evidence"] = verify_point_in_time_evidence(
                versioned_csv, evidence, trusted_public_keys or {})
            report["training_eligibility"] = "eligible"
        except ValueError as exc:
            report["training_eligibility_reason"] = str(exc)
    else:
        report["training_eligibility_reason"] = "No provider-signed point-in-time availability manifest was supplied."
    _atomic_json(versioned_dir / REPORT_NAME, report)
    _atomic_snapshot(output_dir / SNAPSHOT_NAME, snapshot)
    _atomic_json(report_path, report)
    return snapshot, report


def fetch_ohlc_snapshot(output_dir=OUTPUT_DIR, close_snapshot=None, evidence=None,
                        trusted_public_keys=None, sessions=None):
    """Fetch, validate and archive adjusted OHLC data as a separate version.

    OHLC data can be archived without point-in-time proof for inspection, but
    its report remains training-ineligible until a trusted signed manifest is
    verified. Missing/invalid OHLC rows are retained as explicit issues so the
    caller can omit affected OHLC candidates while using close-only features.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    sessions = list(sessions if sessions is not None else expected_sessions())
    raw, download_issues = _download_ohlc_history(SYMBOLS)
    snapshot, issues = validate_ohlc_snapshot(raw, sessions, SYMBOLS, run_id, close_snapshot)
    issues.extend(download_issues)
    report = {
        "snapshot_id": run_id,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance via yfinance",
        "source_version": yf.__version__,
        "price_convention": "auto_adjust=True; adjusted OHLC",
        "start_date": min(sessions).isoformat() if sessions else None,
        "end_date": max(sessions).isoformat() if sessions else None,
        "symbols": list(SYMBOLS),
        "quality_status": "complete" if not issues else "partial",
        "session_count": len(sessions),
        "row_count": len(snapshot),
        "issues": issues,
        "point_in_time_evidence": evidence,
        "training_eligibility": "blocked",
    }
    versioned_dir = output_dir / "ohlc_snapshots" / run_id
    versioned_dir.mkdir(parents=True, exist_ok=False)
    csv_path = versioned_dir / "ohlc_snapshot.csv"
    _atomic_snapshot(csv_path, snapshot)
    report["snapshot_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if evidence is not None:
        try:
            report["verified_point_in_time_evidence"] = verify_point_in_time_evidence(
                csv_path, evidence, trusted_public_keys or {})
            report["training_eligibility"] = "eligible"
        except ValueError as exc:
            report["training_eligibility_reason"] = str(exc)
    else:
        report["training_eligibility_reason"] = "No provider-signed point-in-time availability manifest was supplied."
    report["versioned_directory"] = str(versioned_dir.relative_to(output_dir))
    _atomic_json(versioned_dir / "ohlc_snapshot_report.json", report)
    _atomic_json(output_dir / "ohlc_snapshot_report.json", report)
    return snapshot, report


def fetch_paired_snapshot(output_dir=OUTPUT_DIR, sessions=None, evidence=None,
                          trusted_public_keys=None):
    """Fetch one adjusted OHLC response and archive its close and OHLC views.

    Both CSVs are derived from the exact same provider response, avoiding
    false per-row adjustment mismatches caused by separate Yahoo revisions.
    This creates a new immutable archive under ``paired_snapshots/`` and does
    not replace the legacy close or OHLC pointers. Missing/invalid OHLC values
    omit only those OHLC rows; a separately valid close remains available.
    Yahoo responses without a trusted attestation are explicitly exploratory.
    """
    output_dir = Path(output_dir)
    sessions = list(sessions if sessions is not None else expected_sessions())
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_id = str(uuid.uuid4())

    raw_ohlc, download_issues = _download_ohlc_history(SYMBOLS)
    raw_close = {}
    for symbol in SYMBOLS:
        rows = raw_ohlc.get(symbol)
        if rows is None:
            raw_close[symbol] = None
        else:
            # A close-only row remains useful even when one or more OHLC
            # fields are missing or invalid; never synthesize those fields.
            raw_close[symbol] = [
                {"date": item["date"], "adjusted_close": item.get("adjusted_close")}
                for item in rows
            ]

    close_snapshot, close_issues = validate_snapshot(
        raw_close, sessions, SYMBOLS, pair_id)
    ohlc_snapshot, ohlc_issues = validate_ohlc_snapshot(
        raw_ohlc, sessions, SYMBOLS, pair_id, close_snapshot)
    close_issues.extend(download_issues)
    ohlc_issues.extend(download_issues)

    retrieved_at = datetime.now(timezone.utc).isoformat()
    close_report = {
        "snapshot_id": pair_id,
        "retrieved_at_utc": retrieved_at,
        "source": "Yahoo Finance via yfinance",
        "source_version": yf.__version__,
        "price_convention": "auto_adjust=True; adjusted close from paired OHLC response",
        "start_date": min(sessions).isoformat() if sessions else None,
        "end_date": max(sessions).isoformat() if sessions else None,
        "symbols": list(SYMBOLS),
        "quality_status": "complete" if not close_issues else "incomplete",
        "session_count": len(sessions),
        "row_count": len(close_snapshot),
        "issues": close_issues,
        "point_in_time_evidence": evidence,
        "training_eligibility": "blocked",
        "data_mode": "exploratory_unverified",
        "pair_id": pair_id,
    }
    ohlc_report = {
        "snapshot_id": pair_id,
        "retrieved_at_utc": retrieved_at,
        "source": "Yahoo Finance via yfinance",
        "source_version": yf.__version__,
        "price_convention": "auto_adjust=True; adjusted OHLC from one paired response",
        "start_date": min(sessions).isoformat() if sessions else None,
        "end_date": max(sessions).isoformat() if sessions else None,
        "symbols": list(SYMBOLS),
        "quality_status": "complete" if not ohlc_issues else "partial",
        "session_count": len(sessions),
        "row_count": len(ohlc_snapshot),
        "issues": ohlc_issues,
        "point_in_time_evidence": evidence,
        "training_eligibility": "blocked",
        "data_mode": "exploratory_unverified",
        "pair_id": pair_id,
    }

    # Validate an optional attestation against each exact CSV independently;
    # absent Yahoo evidence is never represented as PIT-verified.
    archive = output_dir / "paired_snapshots" / pair_id
    archive.mkdir(parents=True, exist_ok=False)
    close_path = archive / SNAPSHOT_NAME
    ohlc_path = archive / "ohlc_snapshot.csv"
    _atomic_snapshot(close_path, close_snapshot)
    _atomic_snapshot(ohlc_path, ohlc_snapshot)
    close_report["versioned_directory"] = "."
    close_report["snapshot_sha256"] = hashlib.sha256(close_path.read_bytes()).hexdigest()
    ohlc_report["versioned_directory"] = "."
    ohlc_report["snapshot_sha256"] = hashlib.sha256(ohlc_path.read_bytes()).hexdigest()
    if evidence is not None:
        try:
            close_report["verified_point_in_time_evidence"] = verify_point_in_time_evidence(
                close_path, evidence, trusted_public_keys or {})
            if not close_issues:
                close_report["training_eligibility"] = "eligible"
                close_report["data_mode"] = "verified_point_in_time"
        except ValueError as exc:
            close_report["training_eligibility_reason"] = str(exc)
        try:
            ohlc_report["verified_point_in_time_evidence"] = verify_point_in_time_evidence(
                ohlc_path, evidence, trusted_public_keys or {})
            if not ohlc_issues:
                ohlc_report["training_eligibility"] = "eligible"
                ohlc_report["data_mode"] = "verified_point_in_time"
        except ValueError as exc:
            ohlc_report["training_eligibility_reason"] = str(exc)
    else:
        reason = "No provider-signed point-in-time availability manifest was supplied."
        close_report["training_eligibility_reason"] = reason
        ohlc_report["training_eligibility_reason"] = reason

    _atomic_json(archive / REPORT_NAME, close_report)
    _atomic_json(archive / "ohlc_snapshot_report.json", ohlc_report)
    pair_report = {
        "pair_id": pair_id,
        "retrieved_at_utc": retrieved_at,
        "source": "Yahoo Finance via yfinance",
        "source_version": yf.__version__,
        "directory": str(archive.relative_to(output_dir)),
        "close_snapshot_id": pair_id,
        "ohlc_snapshot_id": pair_id,
        "close_sha256": close_report["snapshot_sha256"],
        "ohlc_sha256": ohlc_report["snapshot_sha256"],
        "close_quality_status": close_report["quality_status"],
        "ohlc_quality_status": ohlc_report["quality_status"],
        "data_mode": ("verified_point_in_time"
                      if close_report["data_mode"] == "verified_point_in_time"
                      and ohlc_report["data_mode"] == "verified_point_in_time"
                      else "exploratory_unverified"),
    }
    _atomic_json(archive / "paired_snapshot_report.json", pair_report)
    if close_report["quality_status"] != "complete":
        raise ValueError(f"Paired Yahoo snapshot has unusable close history; see {archive / REPORT_NAME}")
    return close_snapshot, ohlc_snapshot, pair_report


def load_ohlc_snapshot(output_dir=OUTPUT_DIR, sessions=None, *, require_point_in_time=True,
                       trusted_public_keys=None):
    """Load the latest OHLC archive and require signed evidence for training."""
    output_dir = Path(output_dir)
    report_path = output_dir / "ohlc_snapshot_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("quality_status") not in {"complete", "partial"}:
        raise ValueError("ETF OHLC snapshot has an invalid quality status")
    versioned_dir = report.get("versioned_directory")
    if not versioned_dir:
        raise ValueError("ETF OHLC snapshot report lacks a versioned archive")
    snapshot_path = output_dir / versioned_dir / "ohlc_snapshot.csv"
    raw_bytes = snapshot_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != report.get("snapshot_sha256"):
        raise ValueError("ETF OHLC snapshot hash does not match its report")
    snapshot = pd.read_csv(snapshot_path, parse_dates=["date"])
    required = {"snapshot_id", "date", "symbol", "adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close"}
    if not required.issubset(snapshot.columns):
        raise ValueError(f"ETF OHLC snapshot missing columns: {sorted(required - set(snapshot.columns))}")
    if snapshot.empty or snapshot.duplicated(["symbol", "date"]).any():
        raise ValueError("ETF OHLC snapshot is empty or contains duplicate symbol/session rows")
    if set(snapshot["snapshot_id"]) != {report.get("snapshot_id")}:
        raise ValueError("ETF OHLC snapshot IDs do not match its report")
    numeric = snapshot[["adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("ETF OHLC snapshot contains non-finite or non-positive values")
    if ((snapshot["adjusted_low"] > snapshot[["adjusted_open", "adjusted_close"]].min(axis=1)) |
            (snapshot[["adjusted_open", "adjusted_close"]].max(axis=1) > snapshot["adjusted_high"])).any():
        raise ValueError("ETF OHLC snapshot violates low ≤ open/close ≤ high")
    expected = sessions if sessions is not None else expected_sessions()
    unexpected = set(snapshot["date"].dt.date) - set(expected)
    if unexpected:
        raise ValueError("ETF OHLC snapshot includes dates outside the expected session set")
    if require_point_in_time:
        evidence = report.get("point_in_time_evidence")
        if evidence is None:
            raise ValueError("Training blocked: ETF OHLC snapshot has no signed point-in-time evidence")
        verify_point_in_time_evidence(snapshot_path, evidence, trusted_public_keys or {})
        if report.get("training_eligibility") != "eligible":
            raise ValueError("Training blocked: ETF OHLC report does not record verified eligibility")
    return snapshot, report


def load_snapshot(output_dir=OUTPUT_DIR, sessions=None, *, require_point_in_time=False,
                  trusted_public_keys=None):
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
    if require_point_in_time:
        evidence = report.get("point_in_time_evidence")
        if evidence is None:
            raise ValueError("Training blocked: snapshot has no signed point-in-time availability evidence")
        verify_point_in_time_evidence(snapshot_path, evidence, trusted_public_keys or {})
        if report.get("training_eligibility") != "eligible":
            raise ValueError("Training blocked: snapshot report does not record verified point-in-time eligibility")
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
