"""Yahoo Finance via yfinance. RESEARCH ONLY: unofficial, can change or break without notice.

Never used for paper/live decisions (``research_only = True``) and never for options.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

from tradeplat.core.errors import ConfigError, DataError
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data.normalize import clean_daily, clip


@register_data("yfinance")
class YFinanceData(DataProvider):
    research_only = True

    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        try:
            import yfinance as yf
        except ImportError as e:
            raise ConfigError("yfinance not installed: pip install -e '.[research]'") from e
        out = {}
        for sym in symbols:
            try:
                df = yf.Ticker(sym.replace(".", "-")).history(
                    start=str(start),
                    end=str(end + timedelta(days=1)),
                    interval="1d",
                    auto_adjust=True,
                    actions=False,
                )
            except Exception as e:
                raise DataError(f"yfinance failed for {sym}: {e}") from e
            out[sym] = clip(clean_daily(df, sym), start, end)
        return out
