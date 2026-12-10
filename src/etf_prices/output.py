import csv
import json
import os
import tempfile
import copy
import math
from datetime import date
from pathlib import Path

CSV_NAME = "etf_adjusted_close.csv"
REPORT_NAME = "etf_collection_report.json"


def _json_default(value):
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def write_report_marker(output_dir, report):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_text(output_dir / REPORT_NAME, json.dumps(report, indent=2, default=_json_default) + "\n")


def _atomic_text(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            f.write(contents)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise


def write_run(output_dir, rows, report):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_NAME
    report_path = output_dir / REPORT_NAME
    fd, temp_csv = tempfile.mkstemp(prefix=f".{CSV_NAME}.", suffix=".tmp", dir=output_dir)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["run_id", "date", "symbol", "adjusted_close"])
            writer.writeheader()
            for row in rows:
                writer.writerow({"run_id": report["run_id"], "date": row["date"].isoformat(), "symbol": row["symbol"], "adjusted_close": "" if row["adjusted_close"] is None else row["adjusted_close"]})
            f.flush()
            os.fsync(f.fileno())
        # Publish an incomplete/current marker before replacing the CSV; consumers fail closed.
        marker = copy.deepcopy(report)
        marker["status"] = "incomplete"
        marker["issues"] = list(marker.get("issues", [])) + [{"symbol": None, "category": "output_in_progress", "message": "Artifacts are being replaced"}]
        write_report_marker(output_dir, marker)
        os.replace(temp_csv, csv_path)
        temp_csv = None
        _atomic_text(report_path, json.dumps(report, indent=2, default=_json_default) + "\n")
    finally:
        if temp_csv:
            try:
                os.unlink(temp_csv)
            except FileNotFoundError:
                pass


def read_complete_sample(output_dir):
    """Read artifacts only when report and CSV form one completed run."""
    output_dir = Path(output_dir)
    report = json.loads((output_dir / REPORT_NAME).read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError("Latest collection is incomplete")
    with (output_dir / CSV_NAME).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(row.get("run_id") != report.get("run_id") for row in rows):
        raise ValueError("CSV and report run identifiers do not match or CSV is empty")
    from .calendar import expected_sessions
    from .config import FUNDS
    expected = {(d.isoformat(), symbol) for d in expected_sessions() for symbol in FUNDS}
    actual = {(row.get("date"), row.get("symbol")) for row in rows}
    if len(actual) != len(rows) or actual != expected:
        raise ValueError("CSV does not contain exactly one row per expected ETF session")
    for row in rows:
        try:
            value = float(row["adjusted_close"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Completed CSV contains a missing or invalid adjusted close") from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Completed CSV contains a missing or invalid adjusted close")
    return rows, report
