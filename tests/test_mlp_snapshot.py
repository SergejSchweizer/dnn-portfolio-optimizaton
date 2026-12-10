import json
from datetime import date

import pandas as pd
import pytest

import etf_prices.mlp.snapshot as snapshot_module
from etf_prices.mlp.snapshot import compare_existing_test, load_snapshot, validate_snapshot


def test_valid_snapshot_has_unique_positive_rows_for_all_expected_sessions():
    sessions = [date(2017, 12, 28), date(2017, 12, 29)]
    raw = {symbol: [{"date": d, "adjusted_close": float(i + 10)} for i, d in enumerate(sessions)] for symbol in ("SPY", "TLT")}
    frame, issues = validate_snapshot(raw, sessions, ("SPY", "TLT"), "snap1")
    assert issues == []
    assert len(frame) == 4
    assert not frame.duplicated(["symbol", "date"]).any()
    assert set(frame.snapshot_id) == {"snap1"}


def test_snapshot_detects_missing_duplicate_invalid_and_unexpected_rows():
    sessions = [date(2017, 12, 28), date(2017, 12, 29)]
    raw = {
        "SPY": [{"date": sessions[0], "adjusted_close": 10.}, {"date": sessions[0], "adjusted_close": 11.}, {"date": date(2018, 1, 2), "adjusted_close": 12.}],
        "TLT": [{"date": sessions[0], "adjusted_close": float("nan")}, {"date": sessions[1], "adjusted_close": 20.}],
    }
    frame, issues = validate_snapshot(raw, sessions, ("SPY", "TLT"))
    assert {issue["category"] for issue in issues} >= {"duplicate", "missing_session", "invalid_price", "unexpected_date"}
    assert len(frame) == 1


def test_missing_or_failed_history_is_incomplete_and_loader_refuses_it(tmp_path):
    sessions = [date(2017, 12, 28)]
    frame, issues = validate_snapshot({"SPY": None}, sessions, ("SPY",))
    assert frame.empty
    assert {issue["category"] for issue in issues} >= {"download_error", "empty_response", "missing_session"}
    tmp_path.joinpath("snapshot_report.json").write_text(json.dumps({"quality_status": "incomplete"}))
    with pytest.raises(ValueError, match="not complete"):
        load_snapshot(tmp_path, sessions)


def test_existing_test_snapshot_comparison_is_read_only(tmp_path):
    path = tmp_path / "existing.csv"
    path.write_text("date,symbol,adjusted_close\n2018-01-02,SPY,10\n")
    before = path.read_bytes()
    frame = pd.DataFrame([{"date": date(2018, 1, 2), "symbol": "SPY", "adjusted_close": 11.}])
    report = compare_existing_test(frame, path)
    assert report["status"] == "compared"
    assert report["changed_count_abs_gt_1e-8"] == 1
    assert path.read_bytes() == before


def test_fetch_preserves_immutable_versions_and_loader_checks_hash(tmp_path, monkeypatch):
    sessions = [date(2018, 1, 2)]
    monkeypatch.setattr(snapshot_module, "expected_sessions", lambda: sessions)
    values = iter([10.0, 11.0])
    def fake_download(symbols):
        value = next(values)
        return ({symbol: [{"date": sessions[0], "adjusted_close": value}] for symbol in symbols}, [])
    monkeypatch.setattr(snapshot_module, "_download_history", fake_download)
    symbols = snapshot_module.SYMBOLS
    monkeypatch.setattr(snapshot_module, "SYMBOLS", symbols[:1])

    first, first_report = snapshot_module.fetch_snapshot(tmp_path, test_csv=tmp_path / "absent.csv")
    first_csv = tmp_path / first_report["versioned_directory"] / "historical_snapshot.csv"
    first_bytes = first_csv.read_bytes()
    second, second_report = snapshot_module.fetch_snapshot(tmp_path, test_csv=tmp_path / "absent.csv")

    assert first_report["snapshot_id"] != second_report["snapshot_id"]
    assert first_csv.read_bytes() == first_bytes
    loaded, loaded_report = load_snapshot(tmp_path, sessions)
    assert loaded_report["snapshot_id"] == second_report["snapshot_id"]
    assert loaded.adjusted_close.tolist() == [11.0]
    archived, archived_report = load_snapshot(tmp_path / first_report["versioned_directory"], sessions)
    assert archived_report["snapshot_id"] == first_report["snapshot_id"]
    assert archived.adjusted_close.tolist() == [10.0]
    current_csv = tmp_path / second_report["versioned_directory"] / "historical_snapshot.csv"
    current_csv.write_bytes(current_csv.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash"):
        load_snapshot(tmp_path, sessions)
