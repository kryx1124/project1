"""FRED macro series (rates, Fed balance sheet...). Free; FRED_API_KEY optional.

Exposed as single-column "bars" (open=high=low=close=value) so the same cache and
DataView work for macro series. Use the FRED series id as the symbol, e.g. DGS10.
Point-in-time note: FRED serves the latest revision. Rates/yields are not revised;
revised series (GDP etc.) would need ALFRED vintages and are not used here.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import date

import pandas as pd

from tradeplat.core.interfaces import DataProvider
from tradeplat.core.models import BarFrame
from tradeplat.core.registry import register_data
from tradeplat.data import http
from tradeplat.data.normalize import clip, empty_bars

API = "https://api.stlouisfed.org/fred/series/observations"
CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _as_bars(s: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[s > -1e9]
    df = pd.DataFrame({"open": s, "high": s, "low": s, "close": s, "volume": 0.0})
    df.index = pd.DatetimeIndex(df.index).normalize().rename("date")
    return df


@register_data("fred")
class FredData(DataProvider):
    def daily_bars(self, symbols: Sequence[str], start: date, end: date) -> dict[str, BarFrame]:
        from tradeplat.core.config import Secrets

        key = Secrets().fred_api_key
        out = {}
        for sid in symbols:
            if key:
                r = http.get(
                    API,
                    params={
                        "series_id": sid,
                        "api_key": key.get_secret_value(),
                        "file_type": "json",
                        "observation_start": str(start),
                        "observation_end": str(end),
                    },
                )
                obs = r.json().get("observations", [])
                s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs}, dtype=object)
                s = s.replace(".", None)
            else:
                r = http.get(CSV, params={"id": sid, "cosd": str(start), "coed": str(end)})
                df = pd.read_csv(io.StringIO(r.text))
                s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]))
            out[sid] = clip(_as_bars(s), start, end) if len(s) else empty_bars()
        return out
