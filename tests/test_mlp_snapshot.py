import json
import base64
import hashlib
import subprocess
from datetime import date

import pandas as pd
import pytest

import etf_prices.mlp.snapshot as snapshot_module
from etf_prices.mlp.snapshot import (
    _evidence_payload,
    _atomic_snapshot,
    compare_existing_test,
    fetch_paired_snapshot,
    fetch_ohlc_snapshot,
    load_snapshot,
    load_ohlc_snapshot,
    point_in_time_row_hash,
    validate_ohlc_snapshot,
    validate_snapshot,
    verify_point_in_time_evidence,
)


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
    with pytest.raises(ValueError, match="Training blocked"):
        load_snapshot(tmp_path, sessions, require_point_in_time=True)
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


def test_ohlc_validation_accepts_consistent_data_and_reports_bad_rows():
    sessions = [date(2020, 1, 2), date(2020, 1, 3)]
    rows = {"SPY": [
        {"date": sessions[0], "adjusted_open": 9., "adjusted_high": 11., "adjusted_low": 8., "adjusted_close": 10.},
        {"date": sessions[1], "adjusted_open": 10., "adjusted_high": 12., "adjusted_low": 9., "adjusted_close": 11.},
    ]}
    close = pd.DataFrame([{"symbol": "SPY", "date": d, "adjusted_close": c}
                          for d, c in zip(sessions, (10., 11.))])
    frame, issues = validate_ohlc_snapshot(rows, sessions, ("SPY",), "ohlc1", close)
    assert issues == []
    assert frame.adjusted_close.tolist() == [10., 11.]
    rows["SPY"][1]["adjusted_low"] = 12.5
    rows["SPY"].append(dict(rows["SPY"][0]))
    frame, issues = validate_ohlc_snapshot(rows, sessions, ("SPY",), "ohlc2", close)
    assert {item["category"] for item in issues} == {"ohlc_invalid_values", "ohlc_duplicate"}
    assert frame.empty


def test_yahoo_ohlc_fetch_is_archived_but_training_blocked_without_signed_proof(tmp_path, monkeypatch):
    sessions = [date(2020, 1, 2)]
    monkeypatch.setattr(snapshot_module, "_download_ohlc_history", lambda symbols: (
        {symbol: [{"date": sessions[0], "adjusted_open": 9., "adjusted_high": 11.,
                   "adjusted_low": 8., "adjusted_close": 10.}]
         for symbol in symbols}, []))
    monkeypatch.setattr(snapshot_module, "SYMBOLS", ("SPY",))
    frame, report = fetch_ohlc_snapshot(tmp_path, sessions=sessions)
    assert len(frame) == 1
    assert report["quality_status"] == "complete"
    assert report["training_eligibility"] == "blocked"
    assert "No provider-signed" in report["training_eligibility_reason"]
    with pytest.raises(ValueError, match="Training blocked"):
        load_ohlc_snapshot(tmp_path, sessions)


def test_paired_snapshot_uses_one_yahoo_response_and_keeps_close_when_ohlc_is_incomplete(
        tmp_path, monkeypatch):
    sessions = [date(2020, 1, 2), date(2020, 1, 3)]
    symbols = ("SPY",)
    monkeypatch.setattr(snapshot_module, "SYMBOLS", symbols)
    calls = []

    def fake_download(requested_symbols):
        calls.append(tuple(requested_symbols))
        return ({"SPY": [
            {"date": sessions[0], "adjusted_open": 9., "adjusted_high": 11.,
             "adjusted_low": 8., "adjusted_close": 10.},
            # Keep the observed Close; do not fabricate the missing High.
            {"date": sessions[1], "adjusted_open": 10., "adjusted_high": None,
             "adjusted_low": 9., "adjusted_close": 11.},
        ]}, [])

    monkeypatch.setattr(snapshot_module, "_download_ohlc_history", fake_download)
    legacy_report_path = tmp_path / snapshot_module.REPORT_NAME
    legacy_report_path.write_text('{"snapshot_id":"legacy-close"}')
    legacy_report_bytes = legacy_report_path.read_bytes()

    close, ohlc, pair_report = fetch_paired_snapshot(tmp_path, sessions=sessions)

    archive = tmp_path / pair_report["directory"]
    loaded_close, close_report = load_snapshot(archive, sessions)
    loaded_ohlc, ohlc_report = load_ohlc_snapshot(
        archive, sessions, require_point_in_time=False)
    assert calls == [symbols]
    assert pair_report["data_mode"] == "exploratory_unverified"
    assert close_report["pair_id"] == ohlc_report["pair_id"] == pair_report["pair_id"]
    assert close.adjusted_close.tolist() == loaded_close.adjusted_close.tolist() == [10., 11.]
    assert len(ohlc) == len(loaded_ohlc) == 1
    assert loaded_ohlc.adjusted_close.tolist() == [10.]
    assert ohlc_report["quality_status"] == "partial"
    assert any(issue["category"] == "ohlc_invalid_values" for issue in ohlc_report["issues"])
    assert legacy_report_path.read_bytes() == legacy_report_bytes


def test_paired_snapshot_archives_distinct_close_and_ohlc_hashes(tmp_path, monkeypatch):
    sessions = [date(2020, 1, 2)]
    monkeypatch.setattr(snapshot_module, "SYMBOLS", ("SPY",))
    monkeypatch.setattr(snapshot_module, "_download_ohlc_history", lambda symbols: (
        {"SPY": [{"date": sessions[0], "adjusted_open": 9., "adjusted_high": 11.,
                  "adjusted_low": 8., "adjusted_close": 10.}]}, []))
    _, _, report = fetch_paired_snapshot(tmp_path, sessions=sessions)
    archive = tmp_path / report["directory"]
    assert report["close_sha256"] != report["ohlc_sha256"]
    assert (archive / "historical_snapshot.csv").is_file()
    assert (archive / "ohlc_snapshot.csv").is_file()
    assert json.loads((archive / "paired_snapshot_report.json").read_text())["pair_id"] == report["pair_id"]


def test_training_gate_rejects_boolean_claim_and_accepts_trusted_signed_manifest(tmp_path):
    sessions = [date(2020, 1, 2)]
    frame = pd.DataFrame([{"snapshot_id": "s1", "date": sessions[0], "symbol": "SPY", "adjusted_close": 10.}])
    snapshot_path = tmp_path / "snapshot.csv"
    _atomic_snapshot(snapshot_path, frame)
    with pytest.raises(ValueError, match="manifest"):
        verify_point_in_time_evidence(snapshot_path, {"point_in_time_verified": True}, {})

    private_key = tmp_path / "private.pem"
    public_key = tmp_path / "public.pem"
    subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(private_key)], check=True)
    subprocess.run(["openssl", "pkey", "-in", str(private_key), "-pubout", "-out", str(public_key)], check=True)
    row = frame.iloc[0].to_dict()
    evidence = {
        "schema": "etf-pit-evidence/v1",
        "key_id": "trusted-test-key",
        "snapshot_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        "rows": [{"symbol": "SPY", "date": "2020-01-02", "available_at_utc": "2020-01-02T20:59:00Z",
                  "row_sha256": point_in_time_row_hash(row)}],
    }
    payload_path, signature_path = tmp_path / "manifest.json", tmp_path / "signature.bin"
    payload_path.write_bytes(_evidence_payload(evidence))
    subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(private_key), "-rawin",
                    "-in", str(payload_path), "-out", str(signature_path)], check=True)
    evidence["signature_b64"] = base64.b64encode(signature_path.read_bytes()).decode("ascii")
    trusted = {"trusted-test-key": public_key.read_text()}
    assert verify_point_in_time_evidence(snapshot_path, evidence, trusted)["status"] == "verified"
    # XNYS closed at 13:00 New York time on this early-close session.
    early_day = date(2020, 11, 27)
    early_frame = pd.DataFrame([{"snapshot_id": "s2", "date": early_day,
                                 "symbol": "SPY", "adjusted_close": 10.}])
    early_path = tmp_path / "early-close.csv"
    _atomic_snapshot(early_path, early_frame)
    early_evidence = {
        "schema": "etf-pit-evidence/v1", "key_id": "trusted-test-key",
        "snapshot_sha256": hashlib.sha256(early_path.read_bytes()).hexdigest(),
        "rows": [{"symbol": "SPY", "date": early_day.isoformat(),
                  "available_at_utc": "2020-11-27T18:01:00Z",
                  "row_sha256": point_in_time_row_hash(early_frame.iloc[0].to_dict())}],
    }
    payload_path.write_bytes(_evidence_payload(early_evidence))
    subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(private_key), "-rawin",
                    "-in", str(payload_path), "-out", str(signature_path)], check=True)
    early_evidence["signature_b64"] = base64.b64encode(signature_path.read_bytes()).decode("ascii")
    with pytest.raises(ValueError, match="late row"):
        verify_point_in_time_evidence(early_path, early_evidence, trusted)
    evidence["rows"][0]["available_at_utc"] = "2020-01-04T02:00:00Z"
    payload_path.write_bytes(_evidence_payload({k: v for k, v in evidence.items() if k != "signature_b64"}))
    with pytest.raises(ValueError, match="signature"):
        verify_point_in_time_evidence(snapshot_path, evidence, trusted)
