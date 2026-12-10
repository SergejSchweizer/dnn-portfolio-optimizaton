import exchange_calendars as xcals

from .config import CALENDAR, END_DATE, START_DATE


def expected_sessions():
    """Return XNYS sessions as Python dates within the specified inclusive range."""
    cal = xcals.get_calendar(CALENDAR)
    return [ts.date() for ts in cal.sessions_in_range(START_DATE.isoformat(), END_DATE.isoformat())]
