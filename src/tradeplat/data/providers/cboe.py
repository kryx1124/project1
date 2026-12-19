"""CBOE volatility index history (VIX, VIX3M, VIX9D, VVIX, ...). Free CSVs from cboe.com.

Index levels, not tradable. Use symbols like VIX, VIX3M, VVIX.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import date

import pandas as pd

from tradeplat.core.errors import DataError
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data import http
from tradeplat.data.normalize import clean_daily, clip

URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"


@register_data("cboe")
class CboeIndexData(DataProvider):
    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        out = {}
        for sym in symbols:
            r = http.get(URL.format(symbol=sym.upper()))
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [c.strip().lower() for c in df.columns]
            if "date" not in df.columns:
                raise DataError(f"cboe {sym}: no DATE column")
            df = df.set_index(pd.to_datetime(df.pop("date"), format="mixed"))
            if "close" not in df.columns:  # single-value files, e.g. VVIX
                val = df.columns[0]
                df = pd.DataFrame({k: df[val] for k in ("open", "high", "low", "close")})
            out[sym] = clip(clean_daily(df, sym), start, end)
        return out
