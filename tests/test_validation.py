from datetime import date

from etf_prices.validation import validate_prices


def test_detects_missing_sessions_and_keeps_blank_rows():
    sessions = [date(2020, 1, 2), date(2020, 1, 3)]
    data = {"SPY": [{"date": sessions[0], "adjusted_close": 10.}], "TLT": [
        {"date": sessions[0], "adjusted_close": 20.}, {"date": sessions[1], "adjusted_close": 21.}]}
    rows, issues = validate_prices(data, ["SPY", "TLT"], sessions)
    assert len(rows) == 4
    assert [r for r in rows if r["symbol"] == "SPY"][-1]["adjusted_close"] is None
    assert any(i["category"] == "missing_session" and i["symbol"] == "SPY" for i in issues)


def test_reports_empty_duplicate_invalid_and_unexpected():
    sessions = [date(2020, 1, 2), date(2020, 1, 3)]
    data = {"SPY": [], "TLT": [
        {"date": sessions[0], "adjusted_close": 2.},
        {"date": sessions[0], "adjusted_close": 3.},
        {"date": sessions[1], "adjusted_close": 0.},
        {"date": date(2020, 1, 4), "adjusted_close": 5.}]}
    rows, issues = validate_prices(data, ["SPY", "TLT"], sessions)
    cats = {x["category"] for x in issues}
    assert {"empty_response", "duplicate", "invalid_price", "unexpected_session"} <= cats
    assert len(rows) == 4


def test_source_failure_is_issue_and_partial_map_is_handled():
    rows, issues = validate_prices({"SPY": None}, ["SPY"], [date(2020, 1, 2)], [{"symbol": "SPY", "category": "download_error", "message": "offline"}])
    assert rows[0]["adjusted_close"] is None
    assert {x["category"] for x in issues} >= {"download_error", "empty_response", "missing_session"}


def test_price_observation_enforces_data_model_constraints():
    import pytest
    from etf_prices.models import PriceObservation
    with pytest.raises(ValueError, match="outside"):
        PriceObservation("r1", date(2017, 12, 30), "SPY", 10.0)
    with pytest.raises(ValueError, match="positive"):
        PriceObservation("r1", date(2020, 1, 2), "SPY", float("nan"))
    with pytest.raises(ValueError, match="Unknown"):
        PriceObservation("r1", date(2020, 1, 2), "BAD", 10.0)


def test_reports_observation_outside_requested_interval():
    sessions = [date(2020, 1, 2)]
    data = {"SPY": [{"date": date(2023, 1, 3), "adjusted_close": 10.0}]}
    rows, issues = validate_prices(data, ["SPY"], sessions)
    assert rows[0]["adjusted_close"] is None
    assert any(i["category"] == "out_of_range" and i["date"] == "2023-01-03" for i in issues)


def test_common_missing_session_is_reported_for_every_symbol():
    sessions = [date(2020, 1, 2), date(2020, 1, 3)]
    data = {
        "SPY": [{"date": sessions[0], "adjusted_close": 10.0}],
        "TLT": [{"date": sessions[0], "adjusted_close": 20.0}],
    }
    rows, issues = validate_prices(data, ["SPY", "TLT"], sessions)
    missing = {(issue["symbol"], issue["date"]) for issue in issues if issue["category"] == "missing_session"}
    assert missing == {("SPY", "2020-01-03"), ("TLT", "2020-01-03")}
    assert [(r["symbol"], r["date"].isoformat()) for r in rows if r["date"] == sessions[1]] == [
        ("SPY", "2020-01-03"), ("TLT", "2020-01-03")
    ]


def test_xnys_calendar_excludes_new_years_day_and_includes_next_session():
    from etf_prices.calendar import expected_sessions
    sessions = expected_sessions()
    assert date(2018, 1, 1) not in sessions
    assert date(2018, 1, 2) in sessions
