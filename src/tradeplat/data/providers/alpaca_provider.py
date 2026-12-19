"""Alpaca daily bars (free plan = IEX feed, history from 2016). Split+dividend adjusted.

This is the source paper/live trading uses for "today". For long backtests use tiingo.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import pandas as pd

from tradeplat.core.errors import ConfigError, DataError
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data.normalize import clean_daily, clip, empty_bars


@register_data("alpaca")
class AlpacaData(DataProvider):
    """params: feed ('iex' free | 'sip' paid)."""

    def __init__(self, **params):  # type: ignore[no-untyped-def]
        super().__init__(**params)
        self._client = None

    def _get_client(self):  # type: ignore[no-untyped-def]
        if self._client is None:
            try:
                from alpaca.data.historical import StockHistoricalDataClient
            except ImportError as e:
                raise ConfigError("alpaca-py not installed: pip install -e '.[alpaca]'") from e
            from tradeplat.core.config import Secrets

            s = Secrets()
            if not (s.alpaca_paper_api_key and s.alpaca_paper_secret_key):
                raise ConfigError("ALPACA_PAPER_API_KEY / ALPACA_PAPER_SECRET_KEY not set in .env")
            self._client = StockHistoricalDataClient(
                s.alpaca_paper_api_key.get_secret_value(), s.alpaca_paper_secret_key.get_secret_value()
            )
        return self._client

    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        req = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            timeframe=TimeFrame.Day,
            start=pd.Timestamp(start).to_pydatetime(),
            end=pd.Timestamp(end + timedelta(days=1)).to_pydatetime(),
            adjustment=Adjustment.ALL,
            feed=DataFeed(self.params.get("feed", "iex")),
        )
        try:
            df = self._get_client().get_stock_bars(req).df
        except Exception as e:
            raise DataError(f"Alpaca bars request failed: {e}") from e
        out: dict[str, BarFrame] = {}
        for sym in symbols:
            if df.empty or sym not in df.index.get_level_values(0):
                out[sym] = empty_bars()
            else:
                out[sym] = clip(clean_daily(df.xs(sym, level=0), sym), start, end)
        return out
