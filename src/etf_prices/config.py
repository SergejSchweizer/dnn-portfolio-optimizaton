from datetime import date

FUNDS = {
    "SPY": "equity",
    "TLT": "long-term Treasury bonds",
    "SHY": "short-term Treasury bonds/cash-like",
    "GLD": "gold",
    "DBO": "crude oil",
}
START_DATE = date(2018, 1, 1)
END_DATE = date(2022, 12, 30)
SOURCE_END = date(2022, 12, 31)  # yfinance end is exclusive
CALENDAR = "XNYS"
