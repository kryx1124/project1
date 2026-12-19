"""Make bars from any source look the same: tz-naive session-date index, float OHLCV."""

from __future__ import annotations

from datetime import date

import pandas as pd

from tradeplat.core.errors import DataError
from tradeplat.core.models import BAR_COLUMNS

NY = "America/New_York"


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=BAR_COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)


def to_session_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Any timestamp index -> New York session date (tz-naive midnight)."""
    di = pd.DatetimeIndex(idx)
    if di.tz is not None:
        di = di.tz_convert(NY).tz_localize(None)
    return di.normalize().astype("datetime64[ns]").rename("date")


def clean_daily(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Sort, de-duplicate, enforce columns and sanity-check prices. Raises on bad data."""
    if df is None or df.empty:
        return empty_bars()
    df = df.rename(columns=str.lower)
    dupes = df.columns[df.columns.duplicated()].tolist()
    if dupes:
        raise DataError(f"{symbol}: duplicate columns {dupes} from provider")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    missing = set(BAR_COLUMNS) - set(df.columns)
    if missing:
        raise DataError(f"{symbol}: bars missing columns {sorted(missing)}")
    df = df[BAR_COLUMNS].astype(float)
    df.index = to_session_index(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    px = df[["open", "high", "low", "close"]]
    bad = (px <= 0).any(axis=1) | px.isna().any(axis=1)
    if bad.any():
        first = df.index[bad.argmax()].date()
        raise DataError(f"{symbol}: {int(bad.sum())} bars with missing/non-positive prices (first {first})")
    df["volume"] = df["volume"].fillna(0.0)
    return df


def clip(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
