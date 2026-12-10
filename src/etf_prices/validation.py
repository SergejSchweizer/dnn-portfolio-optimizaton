from datetime import datetime, timezone
import math
import platform

import exchange_calendars
import pandas
import yfinance

from .config import CALENDAR, END_DATE, FUNDS, SOURCE_END, START_DATE
from .models import PriceObservation


def validate_prices(data, symbols, sessions, download_issues=None):
    issues = list(download_issues or [])
    by_symbol = {}
    for symbol in symbols:
        src = data.get(symbol)
        if not src:
            issues.append({"symbol": symbol, "category": "empty_response", "message": "No price observations returned"})
            by_symbol[symbol] = {}
            continue
        grouped = {}
        for item in src:
            d = item["date"]
            price = item.get("adjusted_close")
            if d < START_DATE or d > END_DATE:
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "out_of_range", "message": "Observation is outside the requested interval"})
                continue
            if d not in set(sessions):
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "unexpected_session", "message": "Observation is not an XNYS session"})
                continue
            grouped.setdefault(d, []).append(price)
        clean = {}
        for d, vals in grouped.items():
            if len(vals) > 1:
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "duplicate", "message": "More than one source observation for this date"})
                clean[d] = None
                continue
            value = vals[0]
            try:
                value = float(value)
                valid = math.isfinite(value) and value > 0
            except (TypeError, ValueError):
                valid = False
            if not valid:
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "invalid_price", "message": "Adjusted close must be finite and positive"})
                clean[d] = None
            else:
                clean[d] = value
        by_symbol[symbol] = clean
    rows = []
    for symbol in symbols:
        clean = by_symbol.get(symbol, {})
        for d in sessions:
            if d not in clean:
                issues.append({"symbol": symbol, "date": d.isoformat(), "category": "missing_session", "message": "No valid adjusted close for expected XNYS session"})
            rows.append(PriceObservation("pending", d, symbol, clean.get(d)).to_dict())
    return rows, issues


def make_report(run_id, issues, counts, status=None):
    status = status or ("complete" if not issues else "incomplete")
    by_symbol = {s: {"valid_observations": counts.get(s, 0), "issues": [i for i in issues if i.get("symbol") == s]} for s in FUNDS}
    return {
        "run_id": run_id,
        "sample_role": "test",
        "source": "Yahoo Finance via yfinance",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_interval": {"start": START_DATE.isoformat(), "end_inclusive": END_DATE.isoformat()},
        "source_interval": {"start_inclusive": START_DATE.isoformat(), "end_exclusive": SOURCE_END.isoformat()},
        "symbols": FUNDS,
        "price_field": "Close",
        "adjustment_convention": "auto_adjust=True; adjusted close",
        "download_settings": {"interval": "1d", "auto_adjust": True, "keepna": True, "multi_level_index": False},
        "versions": {"python": platform.python_version(), "yfinance": yfinance.__version__, "pandas": pandas.__version__, "exchange_calendars": exchange_calendars.__version__},
        "calendar": CALENDAR,
        "status": status,
        "per_symbol": by_symbol,
        "issues": issues,
        "outputs": {"csv": "data/test/etf_adjusted_close.csv", "report": "data/test/etf_collection_report.json"},
    }
