from datetime import date, datetime
import math

import pandas as pd
import yfinance as yf

from .config import END_DATE, SOURCE_END, START_DATE


def _close_column(frame, symbol):
    if frame is None or frame.empty:
        return None
    if isinstance(frame.columns, pd.MultiIndex):
        matches = [c for c in frame.columns if str(c[0]).lower() == "close" and (len(c) == 1 or str(c[-1]).upper() == symbol)]
        if not matches:
            matches = [c for c in frame.columns if str(c[-1]).lower() == "close" and (len(c) == 1 or str(c[0]).upper() == symbol)]
        return frame[matches[0]] if matches else None
    return frame["Close"] if "Close" in frame.columns else None


def download_prices(symbols):
    """Fetch independently so a single provider failure is attributable."""
    results = {}
    issues = []
    for symbol in symbols:
        try:
            frame = yf.download(
                symbol,
                start=START_DATE.isoformat(),
                end=SOURCE_END.isoformat(),
                interval="1d",
                auto_adjust=True,
                keepna=True,
                multi_level_index=False,
                progress=False,
                threads=False,
            )
        except Exception as exc:  # provider and transport errors vary
            results[symbol] = None
            issues.append({"symbol": symbol, "category": "download_error", "message": str(exc)})
            continue
        close = _close_column(frame, symbol)
        if close is None:
            results[symbol] = []
            continue
        records = []
        for idx, raw in close.items():
            try:
                ts = pd.Timestamp(idx)
                if ts.tzinfo is not None:
                    ts = ts.tz_localize(None)
                d = ts.date()
            except Exception:
                issues.append({"symbol": symbol, "category": "invalid_date", "message": f"Invalid source date: {idx!r}"})
                continue
            try:
                value = float(raw)
                if not math.isfinite(value):
                    value = float("nan")
            except (TypeError, ValueError):
                value = float("nan")
            records.append({"date": d, "adjusted_close": value})
        results[symbol] = records
    return results, issues
