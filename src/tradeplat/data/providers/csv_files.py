"""Daily bars from CSV files: <folder>/<SYMBOL>.csv with date,open,high,low,close[,volume]."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from tradeplat.core.errors import DataError
from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data.normalize import clean_daily, clip


@register_data("csv")
class CsvData(DataProvider):
    """params: folder (path). Prices must already be split/dividend adjusted."""

    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        folder = Path(self.params.get("folder", "data/csv"))
        out = {}
        for sym in symbols:
            path = folder / f"{sym}.csv"
            if not path.exists():
                raise DataError(f"no CSV for {sym} at {path}")
            df = pd.read_csv(path)
            col = "date" if "date" in df.columns else df.columns[0]
            df = df.set_index(pd.to_datetime(df.pop(col)))
            out[sym] = clip(clean_daily(df, sym), start, end)
        return out
