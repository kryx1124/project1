"""Tiingo end-of-day prices (official API, free tier with a free key). Adjusted OHLCV.

Set TIINGO_API_KEY in .env. Covers US stocks, ETFs and mutual funds, back to the 1990s
for older tickers. Check your plan's request limits at https://www.tiingo.com/about/pricing.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

from tradeplat.core.errors import ConfigError, DataError
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data import http
from tradeplat.data.normalize import clean_daily, empty_bars

URL = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"


@register_data("tiingo")
class TiingoData(DataProvider):
    def _key(self) -> str:
        from tradeplat.core.config import Secrets

        k = Secrets().tiingo_api_key
        if not k:
            raise ConfigError("TIINGO_API_KEY not set in .env (free key: https://www.tiingo.com)")
        return k.get_secret_value()

    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        headers = {"Authorization": f"Token {self._key()}", "Content-Type": "application/json"}
        out: dict[str, BarFrame] = {}
        for sym in symbols:
            r = http.get(
                URL.format(symbol=sym.lower().replace(".", "-")),
                params={"startDate": str(start), "endDate": str(end), "format": "json"},
                headers=headers,
            )
            rows = r.json()
            if not isinstance(rows, list):
                raise DataError(f"tiingo: unexpected response for {sym}: {str(rows)[:200]}")
            if not rows:
                out[sym] = empty_bars()
                continue
            raw = pd.DataFrame(rows)
            # Tiingo returns raw (open, close, ...) AND adjusted (adjOpen, adjClose, ...) columns.
            # Use only the adjusted ones; renaming in place would create duplicate column names.
            adj = {"adjOpen": "open", "adjHigh": "high", "adjLow": "low", "adjClose": "close", "adjVolume": "volume"}
            missing = set(adj) - set(raw.columns)
            if missing:
                raise DataError(f"tiingo: {sym} response missing {sorted(missing)}")
            df = raw[list(adj)].rename(columns=adj)
            df.index = pd.to_datetime(raw["date"], utc=True).dt.tz_localize(None)
            out[sym] = clean_daily(df, sym)
        return out
