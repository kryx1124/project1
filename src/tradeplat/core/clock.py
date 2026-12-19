"""NYSE calendar helpers (holidays, early closes) via exchange_calendars."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd

NY = "America/New_York"


@lru_cache(maxsize=1)
def calendar() -> xcals.ExchangeCalendar:
    # XNYS history in exchange_calendars starts in 1885-ish depending on version;
    # we clamp requests to what the calendar covers.
    return xcals.get_calendar("XNYS", start="1990-01-01")


def sessions(start: date | str | pd.Timestamp, end: date | str | pd.Timestamp) -> pd.DatetimeIndex:
    """Trading days in [start, end] as tz-naive midnight Timestamps."""
    cal = calendar()
    s = max(pd.Timestamp(start).normalize().tz_localize(None), cal.first_session.tz_localize(None))
    e = min(pd.Timestamp(end).normalize().tz_localize(None), cal.last_session.tz_localize(None))
    if s > e:
        return pd.DatetimeIndex([])
    out = cal.sessions_in_range(s, e)
    return pd.DatetimeIndex(out).tz_localize(None) if out.tz is not None else pd.DatetimeIndex(out)


def session_open_close(day: date | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC open and close for a session (early closes handled)."""
    cal = calendar()
    d = pd.Timestamp(day).normalize()
    return cal.session_open(d), cal.session_close(d)


def is_session(day: date | pd.Timestamp) -> bool:
    return bool(calendar().is_session(pd.Timestamp(day).normalize()))


def today_ny() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY).normalize().tz_localize(None)
