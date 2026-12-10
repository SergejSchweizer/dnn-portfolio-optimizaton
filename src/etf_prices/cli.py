import json
from datetime import date
from pathlib import Path
import sys
import uuid

from .calendar import expected_sessions
from .config import END_DATE, FUNDS, START_DATE
from .download import download_prices
from .output import write_report_marker, write_run
from .validation import make_report, validate_prices

OUTPUT_DIR = Path("data/test")


def collect():
    run_id = str(uuid.uuid4())
    marker_issue = [{"symbol": None, "category": "collection_in_progress", "message": "Collection has started; do not use until this report is complete"}]
    marker = make_report(run_id, marker_issue, {}, "incomplete")
    try:
        write_report_marker(OUTPUT_DIR, marker)
    except OSError as exc:
        print(f"Cannot publish current collection marker: {exc}", file=sys.stderr)
        return 1
    try:
        sessions = expected_sessions()
        downloaded, download_issues = download_prices(list(FUNDS))
        rows, issues = validate_prices(downloaded, list(FUNDS), sessions, download_issues)
        counts = {s: sum(1 for r in rows if r["symbol"] == s and r["adjusted_close"] is not None) for s in FUNDS}
        report = make_report(run_id, issues, counts)
        for row in rows:
            row["run_id"] = run_id
        write_run(OUTPUT_DIR, rows, report)
    except Exception as exc:
        failure = [{"symbol": None, "category": "collection_error", "message": str(exc)}]
        try:
            write_report_marker(OUTPUT_DIR, make_report(run_id, failure, {}, "incomplete"))
        except OSError as marker_exc:
            print(f"Collection failed ({exc}); unable to update failure marker ({marker_exc})", file=sys.stderr)
        else:
            print(f"Collection failed: {exc}", file=sys.stderr)
        return 1
    if report["status"] != "complete":
        affected = sorted({str(i.get("symbol") or "collection") for i in issues})
        print(f"Incomplete collection for: {', '.join(affected)}. See {OUTPUT_DIR / 'etf_collection_report.json'}", file=sys.stderr)
        return 1
    print(json.dumps({"status": "complete", "csv": str(OUTPUT_DIR / "etf_adjusted_close.csv"), "report": str(OUTPUT_DIR / "etf_collection_report.json")}))
    return 0


def main():
    return collect()


if __name__ == "__main__":
    raise SystemExit(main())
