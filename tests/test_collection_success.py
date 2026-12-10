import json
from datetime import date

from etf_prices.config import FUNDS, START_DATE, END_DATE
from etf_prices.output import write_run
from etf_prices.validation import make_report


def test_successful_outputs_share_run_id_and_provenance(tmp_path):
    rows = [{"run_id": "r1", "date": date(2020,1,2), "symbol": "SPY", "adjusted_close": 10.}]
    report = make_report("r1", [], {"SPY": 1})
    write_run(tmp_path, rows, report)
    report_data = json.loads((tmp_path / "etf_collection_report.json").read_text())
    assert report_data["run_id"] == "r1"
    assert report_data["status"] == "complete"
    assert report_data["requested_interval"] == {"start": START_DATE.isoformat(), "end_inclusive": END_DATE.isoformat()}
    assert report_data["symbols"] == FUNDS
    assert "run_id,date,symbol,adjusted_close" in (tmp_path / "etf_adjusted_close.csv").read_text()


def test_cli_success_writes_all_funds_including_final_requested_date(tmp_path, monkeypatch):
    import csv
    from etf_prices import cli
    from etf_prices.config import FUNDS
    sessions = [date(2018, 1, 2), date(2022, 12, 30)]
    source = {
        symbol: [{"date": d, "adjusted_close": 100.0 + n} for n, d in enumerate(sessions)]
        for symbol in FUNDS
    }
    monkeypatch.setattr(cli, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cli, "expected_sessions", lambda: sessions)
    monkeypatch.setattr(cli, "download_prices", lambda symbols: (source, []))

    assert cli.collect() == 0
    rows = list(csv.DictReader((tmp_path / "etf_adjusted_close.csv").open()))
    report = json.loads((tmp_path / "etf_collection_report.json").read_text())
    assert report["status"] == "complete"
    assert set(report["per_symbol"]) == set(FUNDS)
    assert len(rows) == len(FUNDS) * 2
    assert all(row["run_id"] == report["run_id"] for row in rows)
    assert all(any(row["symbol"] == symbol and row["date"] == "2022-12-30" for row in rows) for symbol in FUNDS)
