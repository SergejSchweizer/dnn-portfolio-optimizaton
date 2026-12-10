import json
from datetime import date

import pytest

from etf_prices.cli import collect
from etf_prices.config import FUNDS


def test_incomplete_report_is_published_before_download_and_failure_nonzero(tmp_path, monkeypatch):
    from etf_prices import cli
    monkeypatch.setattr(cli, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cli, "expected_sessions", lambda: [date(2018,1,2)])
    monkeypatch.setattr(cli, "download_prices", lambda symbols: ({s: [] for s in symbols}, [{"symbol": "SPY", "category": "download_error", "message": "offline"}]))
    assert collect() == 1
    report = json.loads((tmp_path / "etf_collection_report.json").read_text())
    assert report["status"] == "incomplete"
    assert report["run_id"]
    assert {r["symbol"] for r in __import__("csv").DictReader((tmp_path / "etf_adjusted_close.csv").open())} == set(FUNDS)


def test_write_failure_leaves_non_success_report(tmp_path, monkeypatch):
    from etf_prices import cli
    monkeypatch.setattr(cli, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cli, "expected_sessions", lambda: [])
    monkeypatch.setattr(cli, "download_prices", lambda symbols: ({s: [] for s in symbols}, []))
    monkeypatch.setattr(cli, "write_run", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    assert collect() == 1
    report = json.loads((tmp_path / "etf_collection_report.json").read_text())
    assert report["status"] == "incomplete"


def test_reader_rejects_mismatched_run_ids(tmp_path):
    from etf_prices.output import read_complete_sample
    (tmp_path / "etf_collection_report.json").write_text(json.dumps({"status": "complete", "run_id": "new"}))
    (tmp_path / "etf_adjusted_close.csv").write_text("run_id,date,symbol,adjusted_close\nold,2020-01-02,SPY,10\n")
    with pytest.raises(ValueError, match="identifiers"):
        read_complete_sample(tmp_path)


def test_initial_marker_failure_leaves_previous_artifacts_untouched(tmp_path, monkeypatch):
    from etf_prices import cli
    monkeypatch.setattr(cli, "OUTPUT_DIR", tmp_path)
    csv_path = tmp_path / "etf_adjusted_close.csv"
    report_path = tmp_path / "etf_collection_report.json"
    csv_path.write_text("previous csv")
    report_path.write_text('{"status":"complete","run_id":"previous"}')
    monkeypatch.setattr(cli, "write_report_marker", lambda *a, **k: (_ for _ in ()).throw(OSError("read-only directory")))

    assert cli.collect() == 1
    assert csv_path.read_text() == "previous csv"
    assert json.loads(report_path.read_text()) == {"status": "complete", "run_id": "previous"}
